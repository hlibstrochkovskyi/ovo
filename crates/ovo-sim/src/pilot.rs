use crate::collision::{SimView, forklift_front_obb};
use crate::engine::ideal_dock_pose;
use crate::kinematics::{ControlCmd, integrate_arc};
use crate::state::DockPhase;
use crate::traffic::RoutePlan;
use crate::traits::MotionPilot;
use crate::wms::{Task, TaskKind, TaskStatus};
use ovo_schema::geom::{
    Pose2D, Vec2, angle_diff, atan_f32, atan2_f32, sincos_f32, sqrt_f32, tan_f32, wrap_angle,
};
use ovo_schema::spec::{PalletSpec, VehicleSpec};
use ovo_schema::topology::NodeKind;
use ovo_schema::world::CompiledWorld;
use rustc_hash::FxHashMap;
use std::cmp::Ordering;
use std::collections::BinaryHeap;

#[derive(Clone, Copy, Debug)]
pub struct LocalWaypoint {
    pub pose: Pose2D,
    pub reverse: bool,
    pub steer_rad: f32,
}

pub fn follow_pose_rear_steer(
    spec: &VehicleSpec,
    pose: Pose2D,
    target_pos: Vec2,
    target_speed_mps: f32,
    allow_reverse: bool,
) -> (f32, f32) {
    let local = pose.to_local(target_pos);
    let dist = local.norm();
    if dist < 0.05 {
        return (0.0, 0.0);
    }

    let reverse = allow_reverse && local.x < -0.15;
    let ld = dist.clamp(0.8, 3.2);
    let kappa = (2.0 * local.y) / (ld * ld);
    let max_steer = spec.max_steer_rad();
    let steer = atan_f32(-kappa * spec.wheelbase_m).clamp(-max_steer, max_steer);

    let turn_slowdown = 1.0 / (1.0 + 1.4 * steer.abs());
    let stop_slowdown = (dist / 1.4).clamp(0.22, 1.0);
    let v_mag = target_speed_mps * turn_slowdown * stop_slowdown;
    let v_rear = if reverse {
        -v_mag.min(spec.max_reverse_speed_mps)
    } else {
        v_mag
    };
    (v_rear, steer)
}

pub(crate) fn park_in_bay(
    spec: &VehicleSpec,
    pose: Pose2D,
    bay: Pose2D,
    current_steer: f32,
    crowded: bool,
) -> (f32, f32) {
    let err = bay.to_local(pose.position());
    if err.x < 0.0 {
        return follow_pose_rear_steer(spec, pose, bay.position(), 1.0, true);
    }
    let yaw_err = angle_diff(bay.yaw, pose.yaw);
    let heading_err = wrap_angle(yaw_err + atan2_f32(err.y, err.x));
    if heading_err.abs() > 0.45 {
        let steer = heading_err.signum() * spec.max_steer_rad();
        return if (current_steer - steer).abs() < 0.15 {
            (if crowded { -0.55 } else { -1.0 }, steer)
        } else {
            (0.0, steer)
        };
    }
    let remaining = err.x.max(0.35);
    let curvature = if crowded {
        (8.0 * err.y / remaining + 4.5 * yaw_err) / remaining
    } else {
        (6.0 * err.y / remaining + 4.0 * yaw_err) / remaining
    };
    let steer =
        atan_f32(curvature * spec.wheelbase_m).clamp(-spec.max_steer_rad(), spec.max_steer_rad());
    let cap = if crowded && (err.y.abs() > 0.10 || yaw_err.abs() > 0.10) {
        -0.45
    } else {
        -1.4
    };
    let v = if (steer - current_steer).abs() > 0.25 {
        0.0
    } else {
        (-err.x * 1.4).max(cap)
    };
    (v, steer)
}

fn leaving_crowded_bay(
    world: &CompiledWorld,
    spec: &VehicleSpec,
    pose: Pose2D,
    target: Vec2,
) -> Option<f32> {
    let clear =
        spec.wheelbase_m + spec.rear_overhang_m + spec.front_overhang_m + spec.fork_length_m + 0.35;
    let p = pose.position();
    let bay = world.parking_bays.iter().find(|b| {
        let d = p - b.pose.position();
        if d.dot(d) > clear * clear {
            return false;
        }
        let local = b.pose.to_local(p);
        local.x > 0.0
            && local.x < clear
            && local.y.abs() < 0.35
            && angle_diff(pose.yaw, b.pose.yaw).abs() < 0.35
            && b.pose.to_local(target).x > local.x + 0.15
    })?;
    crowded_bay(world, spec, bay.pose.position())
        .then(|| bay.pose.to_local(target).x - bay.pose.to_local(p).x)
}

fn crowded_bay(world: &CompiledWorld, spec: &VehicleSpec, bay: Vec2) -> bool {
    let tight = spec.chassis_width_m.max(spec.counterweight_width_m) + 1.0;
    world
        .parking_bays
        .iter()
        .map(|b| b.pose.position())
        .chain(world.chargers.iter().map(|c| c.pose.position()))
        .any(|p| {
            let d = p.distance(bay);
            d > 0.01 && d < tight
        })
}

pub fn follow_corridor(
    world: &CompiledWorld,
    spec: &VehicleSpec,
    pose: Pose2D,
    route: &RoutePlan,
    loaded: bool,
    current_steer: f32,
) -> (f32, f32) {
    if route.nodes.is_empty() || route.is_finished() {
        return (0.0, 0.0);
    }

    let max_idx = route.base_len.saturating_sub(1).min(route.nodes.len() - 1);
    if max_idx <= route.cursor {
        return (0.0, 0.0);
    }

    let next = &world.topology.nodes[route.nodes[route.cursor + 1].index()];
    let cur_n = &world.topology.nodes[route.nodes[route.cursor].index()];
    if matches!(
        next.kind,
        NodeKind::ParkingApproach | NodeKind::ChargerApproach
    ) && next.has_yaw_hint
    {
        let bay = Pose2D::new(next.pos.x, next.pos.y, next.yaw_hint);
        let lane = bay.to_local(cur_n.pos).x;
        if lane > 0.0 {
            let crowded = crowded_bay(world, spec, bay.position());
            let local = bay.to_local(pose.position());
            let entry = bay.to_world(Vec2::new(lane, 0.0));
            if pose.to_local(entry).x > 0.1
                && current_steer.abs() < spec.max_steer_rad() - 0.15
                && local.x > lane - 0.5
                && angle_diff(pose.yaw, bay.yaw).abs() > 1.0
                && crowded
            {
                return follow_pose_rear_steer(spec, pose, entry, 0.8, false);
            }
            return park_in_bay(spec, pose, bay, current_steer, crowded);
        }
    }

    let base_end = world.topology.nodes[route.nodes[max_idx].index()].pos;
    let dist_to_stop = pose.position().distance(base_end);

    if matches!(
        cur_n.kind,
        NodeKind::ParkingApproach | NodeKind::ChargerApproach
    ) && cur_n.has_yaw_hint
    {
        let (s, c) = sincos_f32(cur_n.yaw_hint);
        let stall_dir = Vec2::new(c, s);
        let along = (pose.position() - cur_n.pos).dot(stall_dir);
        if (next.pos - cur_n.pos).dot(stall_dir) > 0.0 && along < 1.8 {
            return (1.6, 0.0);
        }
    }
    if let Some(remaining) = leaving_crowded_bay(world, spec, pose, next.pos) {
        let brake = sqrt_f32(2.0 * spec.max_decel_mps2 * 0.7 * remaining.max(0.0));
        return (brake.clamp(0.25, 1.6), 0.0);
    }

    let target = next.pos;
    let speed_limit = if route.cursor < route.edges.len() {
        world.topology.edges[route.edges[route.cursor].index()].speed_limit_mps
    } else {
        spec.max_speed_empty_mps
    };
    let vehicle_cap = if loaded {
        spec.max_speed_loaded_mps
    } else {
        spec.max_speed_empty_mps
    };
    let max_v = speed_limit.min(vehicle_cap);

    let incoming = target - cur_n.pos;
    let turning = route.nodes.get(route.cursor + 2).is_some_and(|id| {
        let outgoing = world.topology.nodes[id.index()].pos - target;
        incoming.dot(outgoing) < 0.92 * incoming.norm() * outgoing.norm()
    });
    let approaching_hold = route.base_len < route.nodes.len() && max_idx == route.cursor + 2;
    let brake_distance = if turning || approaching_hold {
        (pose.position().distance(target) - 0.9).max(0.0)
    } else {
        dist_to_stop
    };
    let brake_v = sqrt_f32(2.0 * spec.max_decel_mps2 * 0.7 * brake_distance);
    let desired_v = max_v.min(brake_v.max(0.25));

    let local = pose.to_local(target);
    let angle_err = atan2_f32(local.y, local.x);
    if angle_err.abs() > 2.2 {
        return follow_pose_rear_steer(spec, pose, target, desired_v.min(1.2), true);
    }

    if angle_err.abs() > 0.45 || (current_steer.abs() > 1.3 && angle_err.abs() > 0.13) {
        let steer = -angle_err.signum() * spec.max_steer_rad();
        let speed = if (current_steer - steer).abs() < 0.15 {
            (angle_err.abs() * 2.0).min(1.0)
        } else {
            0.0
        };
        return (speed, steer);
    }
    let ld = local.norm().clamp(0.9, 3.2);
    let kappa = (2.0 * local.y) / (ld * ld);
    let max_steer = spec.max_steer_rad();
    let steer = atan_f32(-kappa * spec.wheelbase_m).clamp(-max_steer, max_steer);
    if (steer - current_steer).abs() > 0.3 {
        return (0.0, steer);
    }
    let curve_cap = desired_v / (1.0 + 1.5 * steer.abs());
    (curve_cap, steer)
}

#[derive(Clone, Copy)]
struct HaNode {
    f: f32,
    g: f32,
    idx: u32,
}

impl PartialEq for HaNode {
    fn eq(&self, other: &Self) -> bool {
        self.f.to_bits() == other.f.to_bits() && self.idx == other.idx
    }
}
impl Eq for HaNode {}

impl Ord for HaNode {
    fn cmp(&self, other: &Self) -> Ordering {
        other
            .f
            .total_cmp(&self.f)
            .then_with(|| other.idx.cmp(&self.idx))
    }
}
impl PartialOrd for HaNode {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

#[derive(Clone, Copy)]
struct HaRecord {
    pose: Pose2D,
    parent: u32,
    reverse: bool,
    steer_rad: f32,
    g: f32,
}

pub fn local_hybrid_astar(
    world: &CompiledWorld,
    spec: &VehicleSpec,
    carried: Option<&PalletSpec>,
    start: Pose2D,
    goal: Pose2D,
    max_expansions: usize,
) -> Option<Vec<LocalWaypoint>> {
    let max_steer = spec.max_steer_rad().min(1.38);
    let prim_steers = [
        -max_steer,
        -0.5 * max_steer,
        0.0,
        0.5 * max_steer,
        max_steer,
    ];
    let prim_speeds = [1.0f32, -0.85f32];
    let step_dt = 0.45f32;
    let xy_res = 0.25f32;
    let yaw_bins = 24.0f32;
    let center = start.position().add_vec(goal.position()).scale(0.5);
    let window_r = (start.position().distance(goal.position()) * 0.75 + 6.0).max(9.0);

    let key_of = |p: Pose2D| -> (i32, i32, i32) {
        let gx = (p.x / xy_res).round() as i32;
        let gy = (p.y / xy_res).round() as i32;
        let gyaw = (((wrap_angle(p.yaw) + std::f32::consts::PI) / std::f32::consts::TAU) * yaw_bins)
            .floor() as i32
            % (yaw_bins as i32);
        (gx, gy, gyaw)
    };

    let heuristic = |p: Pose2D| -> f32 {
        let d = p.position().distance(goal.position());
        let yaw_pen = angle_diff(goal.yaw, p.yaw).abs() * 0.6;
        d + yaw_pen
    };

    let mut records = Vec::with_capacity(max_expansions.min(1024));
    let mut visited: FxHashMap<(i32, i32, i32), f32> = FxHashMap::default();
    let mut heap = BinaryHeap::with_capacity(256);

    records.push(HaRecord {
        pose: start,
        parent: u32::MAX,
        reverse: false,
        steer_rad: 0.0,
        g: 0.0,
    });
    visited.insert(key_of(start), 0.0);
    heap.push(HaNode {
        f: heuristic(start),
        g: 0.0,
        idx: 0,
    });

    let mut goal_idx: Option<u32> = None;
    let mut expansions = 0usize;

    while let Some(HaNode { idx, g, .. }) = heap.pop() {
        let rec = records[idx as usize];
        if g > rec.g + 1e-4 {
            continue;
        }
        let d_goal = rec.pose.position().distance(goal.position());
        let y_goal = angle_diff(goal.yaw, rec.pose.yaw).abs();
        if d_goal <= 0.35 && y_goal <= 0.14 {
            goal_idx = Some(idx);
            break;
        }

        if expansions.is_multiple_of(8)
            && d_goal < 4.5
            && let Some(mut shot) =
                try_analytical_rear_steer_shot(world, spec, carried, rec.pose, goal)
        {
            let mut path = reconstruct_ha_path(&records, idx);
            path.append(&mut shot);
            return Some(path);
        }

        expansions += 1;
        if expansions >= max_expansions {
            break;
        }

        for &v_r in &prim_speeds {
            let reverse = v_r < 0.0;
            for &steer in &prim_steers {
                let (sd, cd) = sincos_f32(steer);
                let v_f = v_r * cd;
                let omega = -(v_r * sd) / spec.wheelbase_m.max(0.2);
                let (dx, dy, dth) = integrate_arc(rec.pose.yaw, v_f, omega, step_dt);
                let np = Pose2D::new(
                    rec.pose.x + dx,
                    rec.pose.y + dy,
                    wrap_angle(rec.pose.yaw + dth),
                );
                if np.position().distance(center) > window_r {
                    continue;
                }
                if !pose_clear_sdf(world, spec, carried, np, 0.04) {
                    continue;
                }
                let step_cost = v_r.abs() * step_dt * if reverse { 1.25 } else { 1.0 }
                    + if reverse != rec.reverse && idx != 0 {
                        0.6
                    } else {
                        0.0
                    }
                    + (steer - rec.steer_rad).abs() * 0.12;
                let ng = rec.g + step_cost;
                let k = key_of(np);
                if visited.get(&k).is_some_and(|&old| old <= ng + 1e-4) {
                    continue;
                }
                visited.insert(k, ng);
                let nidx = records.len() as u32;
                records.push(HaRecord {
                    pose: np,
                    parent: idx,
                    reverse,
                    steer_rad: steer,
                    g: ng,
                });
                heap.push(HaNode {
                    f: ng + heuristic(np),
                    g: ng,
                    idx: nidx,
                });
            }
        }
    }

    let end_idx = goal_idx?;
    Some(reconstruct_ha_path(&records, end_idx))
}

fn reconstruct_ha_path(records: &[HaRecord], mut idx: u32) -> Vec<LocalWaypoint> {
    let mut out = Vec::new();
    while idx != u32::MAX {
        let r = records[idx as usize];
        out.push(LocalWaypoint {
            pose: r.pose,
            reverse: r.reverse,
            steer_rad: r.steer_rad,
        });
        idx = r.parent;
    }
    out.reverse();
    out
}

fn try_analytical_rear_steer_shot(
    world: &CompiledWorld,
    spec: &VehicleSpec,
    carried: Option<&PalletSpec>,
    start: Pose2D,
    goal: Pose2D,
) -> Option<Vec<LocalWaypoint>> {
    let mut cur = start;
    let mut pts = Vec::with_capacity(24);
    let dt = 0.20f32;
    let max_steer = spec.max_steer_rad().min(1.38);
    for _ in 0..24 {
        let dist = cur.position().distance(goal.position());
        let yaw_err = angle_diff(goal.yaw, cur.yaw);
        if dist < 0.15 && yaw_err.abs() < 0.08 {
            return Some(pts);
        }
        let local = cur.to_local(goal.position());
        let reverse = local.x < -0.05;
        let ld = dist.clamp(0.6, 2.5);
        let kappa = (2.0 * local.y) / (ld * ld) + 0.35 * yaw_err;
        let steer = atan_f32(-kappa * spec.wheelbase_m).clamp(-max_steer, max_steer);
        let v_r = if reverse { -0.9 } else { 0.9 };
        let (sd, cd) = sincos_f32(steer);
        let v_f = v_r * cd;
        let omega = -(v_r * sd) / spec.wheelbase_m.max(0.2);
        let (dx, dy, dth) = integrate_arc(cur.yaw, v_f, omega, dt);
        cur = Pose2D::new(cur.x + dx, cur.y + dy, wrap_angle(cur.yaw + dth));
        if !pose_clear_sdf(world, spec, carried, cur, 0.03) {
            return None;
        }
        pts.push(LocalWaypoint {
            pose: cur,
            reverse,
            steer_rad: steer,
        });
    }
    None
}

#[inline]
fn pose_clear_sdf(
    world: &CompiledWorld,
    spec: &VehicleSpec,
    carried: Option<&PalletSpec>,
    pose: Pose2D,
    margin: f32,
) -> bool {
    let c = spec.chassis_obb(pose);
    if world.static_clearance_obb(c) < margin {
        return false;
    }
    let f = forklift_front_obb(spec, pose, carried);
    world.static_clearance_obb(f) >= margin
}

pub(crate) fn transfer_height(
    world: &CompiledWorld,
    spec: &VehicleSpec,
    slot: ovo_schema::ids::SlotId,
    pallet: &PalletSpec,
    lift: f32,
) -> f32 {
    let i = slot.index();
    let z = world.slots.pos_z[i];
    let mut ceiling = (z + world.slots.clearance_h[i]).min(world.ceiling_height_m);
    if let Some(bay) = world.bays.get(world.slots.bay_id[i].index()) {
        let start = bay.slot_start as usize;
        for &above in &world.slots.pos_z[start..start + bay.slot_count as usize] {
            if above > z {
                ceiling = ceiling.min(above - bay.beam_height_m);
            }
        }
    }
    (z + lift)
        .min((ceiling - pallet.height_m - 0.01).max(z))
        .min(spec.max_lift_height_m)
}

pub struct DeterministicPilot;

impl MotionPilot for DeterministicPilot {
    fn name(&self) -> &'static str {
        "deterministic_rear_steer_pilot"
    }

    fn compute_command(
        &self,
        view: SimView<'_>,
        agent_idx: usize,
        route: Option<&RoutePlan>,
        active_task: Option<&Task>,
        _dt: f32,
    ) -> ControlCmd {
        let world = view.world;
        let forklifts = view.forklifts;
        let spec = &world.vehicles[forklifts.archetype_idx[agent_idx] as usize];
        let pose = forklifts.pose(agent_idx);
        let loaded = forklifts.carried_pallet[agent_idx].is_valid();
        let phase = forklifts.dock_phase[agent_idx];

        let Some(task) = active_task else {
            return ControlCmd {
                target_v_rear: 0.0,
                target_steer_rad: 0.0,
                target_mast_h: 0.15,
                target_tilt_deg: -2.0,
                emergency_stop: false,
            };
        };

        if matches!(task.kind, TaskKind::Charge | TaskKind::EvacuateToParking) {
            let (v, s) = match route {
                Some(r) if !r.is_finished() => {
                    follow_corridor(world, spec, pose, r, false, forklifts.steer[agent_idx])
                }
                Some(r) => {
                    let goal = if task.kind == TaskKind::Charge {
                        world.chargers[task.charger_id.index()].approach_node
                    } else {
                        world.parking_bays[task.parking_bay_id.index()].approach_node
                    };
                    if r.current_node() != Some(goal) {
                        (0.0, 0.0)
                    } else if task.kind == TaskKind::EvacuateToParking {
                        let bay = world.parking_bays[task.parking_bay_id.index()].pose;
                        park_in_bay(
                            spec,
                            pose,
                            bay,
                            forklifts.steer[agent_idx],
                            crowded_bay(world, spec, bay.position()),
                        )
                    } else {
                        follow_pose_rear_steer(
                            spec,
                            pose,
                            world.topology.nodes[goal.index()].pos,
                            1.4,
                            true,
                        )
                    }
                }
                _ => (0.0, 0.0),
            };
            return ControlCmd {
                target_v_rear: v,
                target_steer_rad: s,
                target_mast_h: 0.15,
                target_tilt_deg: -2.0,
                emergency_stop: false,
            };
        }

        let target_slot = match task.status {
            TaskStatus::Assigned | TaskStatus::PickingUp => task.source_slot,
            _ => task.target_slot,
        };

        let transfer = |lift| {
            let record = &view.pallets.records[task.pallet_id.index()];
            transfer_height(
                world,
                spec,
                target_slot,
                &world.pallets[record.archetype_idx as usize],
                lift,
            )
        };
        match phase {
            DockPhase::Transit => {
                let (v, s) = match route {
                    Some(r) if !r.is_finished() => {
                        follow_corridor(world, spec, pose, r, loaded, forklifts.steer[agent_idx])
                    }
                    _ => (0.0, 0.0),
                };
                ControlCmd {
                    target_v_rear: v,
                    target_steer_rad: s,
                    target_mast_h: 0.15,
                    target_tilt_deg: if loaded { -3.5 } else { -1.5 },
                    emergency_stop: false,
                }
            }
            DockPhase::ApproachAlign => {
                let pallet = &world.pallets
                    [view.pallets.records[task.pallet_id.index()].archetype_idx as usize];
                let dock = ideal_dock_pose(world, spec, target_slot, pallet.length_m);
                let pre = pre_insertion_point(world, spec, target_slot, pallet);
                let slot_z = world.slots.pos_z[target_slot.index()];
                let steer_now = forklifts.steer[agent_idx];
                let in_aisle = world.slots.aisle_id[target_slot.index()].is_valid();
                let (v, s) = if in_aisle {
                    let aisle =
                        &world.topology.aisles[world.slots.aisle_id[target_slot.index()].index()];
                    let (nose, tail) = rack_pivot_envelope(spec, pallet);
                    let tolerance = (0.25 * (aisle.width_m - nose - tail)).clamp(0.03, 0.12);
                    approach_rack(
                        spec,
                        tolerance,
                        pose,
                        dock,
                        pre,
                        steer_now,
                        forklifts.v_rear[agent_idx],
                    )
                } else {
                    align_for_insertion(spec, pose, dock, pre, steer_now)
                };
                let squared = angle_diff(dock.yaw, pose.yaw).abs() < 0.1;
                ControlCmd {
                    target_v_rear: v,
                    target_steer_rad: s,
                    target_mast_h: if squared || !in_aisle {
                        slot_z
                    } else {
                        0.15f32.min(spec.max_lift_height_m)
                    },
                    target_tilt_deg: 0.0,
                    emergency_stop: false,
                }
            }
            DockPhase::InsertForks | DockPhase::DropPosition => {
                let p_len = world.pallets
                    [view.pallets.records[task.pallet_id.index()].archetype_idx as usize]
                    .length_m;
                let dock = ideal_dock_pose(world, spec, target_slot, p_len);
                let slot_z = world.slots.pos_z[target_slot.index()];
                let (v, steer) = insert_forks(spec, pose, dock, forklifts.steer[agent_idx]);
                ControlCmd {
                    target_v_rear: v,
                    target_steer_rad: steer,
                    target_mast_h: if phase == DockPhase::DropPosition {
                        transfer(0.04)
                    } else {
                        slot_z
                    },
                    target_tilt_deg: 0.0,
                    emergency_stop: false,
                }
            }
            DockPhase::LiftAndTilt => ControlCmd {
                target_v_rear: 0.0,
                target_steer_rad: 0.0,
                target_mast_h: transfer(0.14),
                target_tilt_deg: -3.5,
                emergency_stop: false,
            },
            DockPhase::DropLowerAndLevel => {
                let slot_z = world.slots.pos_z[target_slot.index()];
                ControlCmd {
                    target_v_rear: 0.0,
                    target_steer_rad: 0.0,
                    target_mast_h: slot_z,
                    target_tilt_deg: 0.0,
                    emergency_stop: false,
                }
            }
            DockPhase::ExtractReverse | DockPhase::RetractReverse => {
                let slot_z = world.slots.pos_z[target_slot.index()];
                let hold_h = if phase == DockPhase::ExtractReverse {
                    transfer(0.14)
                } else {
                    slot_z
                };
                ControlCmd {
                    target_v_rear: -0.75,
                    target_steer_rad: 0.0,
                    target_mast_h: hold_h,
                    target_tilt_deg: if loaded { -3.5 } else { 0.0 },
                    emergency_stop: false,
                }
            }
            DockPhase::LowerToTravel => ControlCmd {
                target_v_rear: 0.0,
                target_steer_rad: 0.0,
                target_mast_h: 0.15,
                target_tilt_deg: if loaded { -3.5 } else { -1.5 },
                emergency_stop: false,
            },
        }
    }
}

pub fn pivot_radius_m(spec: &VehicleSpec) -> f32 {
    spec.wheelbase_m / tan_f32(spec.max_steer_rad()).abs().max(1e-3)
}

fn rack_pivot_envelope(spec: &VehicleSpec, pallet: &PalletSpec) -> (f32, f32) {
    let r = pivot_radius_m(spec);
    let half = 0.5 * spec.chassis_width_m.max(spec.counterweight_width_m);
    let rear = spec.wheelbase_m + spec.rear_overhang_m;
    let tail = sqrt_f32(rear * rear + (half + r) * (half + r));
    let reach = spec.front_overhang_m + spec.fork_length_m.max(pallet.length_m);
    let nose_half = 0.5 * pallet.width_m.max(spec.fork_spacing_m + spec.fork_width_m);
    let nose = sqrt_f32(reach * reach + (nose_half + r) * (nose_half + r));
    (nose, tail)
}

pub fn pre_insertion_point(
    world: &CompiledWorld,
    spec: &VehicleSpec,
    slot: ovo_schema::ids::SlotId,
    pallet: &PalletSpec,
) -> Vec2 {
    let dock = ideal_dock_pose(world, spec, slot, pallet.length_m);
    let fallback = dock.to_world(Vec2::new(-(pallet.length_m + 0.45), 0.0));
    let Some(aisle) = world
        .topology
        .aisles
        .get(world.slots.aisle_id[slot.index()].index())
    else {
        return fallback;
    };
    let (nose, tail) = rack_pivot_envelope(spec, pallet);
    let hi = aisle.width_m - tail;
    let from_face = if nose <= hi { 0.5 * (nose + hi) } else { hi };
    let (sn, cs) = sincos_f32(dock.yaw);
    let toward = Vec2::new(cs, sn);
    let normal = aisle.axis_dir.perp();
    let offset = (dock.position() - aisle.start_pos).dot(normal);
    let to_center = (normal * offset).dot(toward).abs();
    let back = to_center - 0.5 * aisle.width_m + from_face;
    if !back.is_finite() || back <= 0.2 {
        return fallback;
    }
    dock.to_world(Vec2::new(-back, 0.0))
}

fn approach_rack(
    spec: &VehicleSpec,
    tolerance: f32,
    pose: Pose2D,
    dock: Pose2D,
    pre: Vec2,
    current_steer: f32,
    current_v: f32,
) -> (f32, f32) {
    let err = angle_diff(dock.yaw, pose.yaw);
    let (dn, dc) = sincos_f32(dock.yaw);
    let toward = Vec2::new(dc, dn);
    let axis = toward.perp();
    if err.abs() < 0.008 && (pose.position() - pre).dot(axis).abs() < 0.05 {
        let (v, steer) = follow_pose_rear_steer(spec, pose, pre, 0.6, true);
        return if (steer - current_steer).abs() > 0.3 {
            (0.0, steer)
        } else {
            (v, steer)
        };
    }
    let turn = -err.signum() * spec.max_steer_rad();
    let settle = |cap: f32| (err.abs() * 2.0).clamp(0.06, cap);
    let pivot = |speed: f32| {
        if (current_steer - turn).abs() < 0.1 {
            (speed, turn)
        } else {
            (0.0, turn)
        }
    };
    if err.abs() < 0.03 && (pose.position() - pre).dot(axis).abs() < 0.05 {
        return pivot(0.04);
    }
    let opposite_turn = err.abs() > 2.2
        || (err.abs() > 1.85 && current_v >= -0.01 && (current_steer - turn).abs() < 0.25);
    if opposite_turn
        && (pose.position() - pre).dot(toward).abs() < 1.2
        && (pose.position() - pre).dot(axis).abs() < 2.2
    {
        return pivot(settle(0.35));
    }
    let r = pivot_radius_m(spec);
    let (sn, cs) = sincos_f32(pose.yaw);
    let heading = Vec2::new(cs, sn);
    let along = if heading.dot(axis) >= 0.0 {
        axis
    } else {
        -axis
    };
    let start = pre - along * r - toward * r;
    let offset = pose.position() - start;
    let ahead = -offset.dot(along);
    let lateral = offset.dot(toward);
    let skew = angle_diff(atan2_f32(along.y, along.x), pose.yaw);
    let at_start = ahead.abs() < 0.25 && lateral.abs() < 0.3;
    if err.abs() < 1.45 && at_start && (current_steer - turn).abs() < 0.3 {
        return pivot(settle(0.8));
    }
    let committed = (current_steer - turn).abs() < 0.3 && ahead.abs() < 0.2;
    if ahead.abs() <= 0.006 || committed {
        return pivot(settle(0.6));
    }
    let misaligned = lateral.abs() > tolerance || skew.abs() > 0.12;
    let backing = current_v < -0.01;
    if misaligned && (ahead < 0.5 || (backing && ahead < 1.5)) {
        if skew.abs() > 0.7 {
            let reverse_pivot = if current_v.abs() > 0.05 {
                current_v < 0.0
            } else {
                heading.dot(toward) * (pose.position() - pre).dot(toward) > 0.1
            };
            let pv = if reverse_pivot { -0.35 } else { 0.35 };
            let ps = if reverse_pivot {
                skew.signum() * spec.max_steer_rad()
            } else {
                -skew.signum() * spec.max_steer_rad()
            };
            return if (current_steer - ps).abs() < 0.15 {
                (pv, ps)
            } else {
                (0.0, ps)
            };
        }
        let back_steer = (skew * 1.5).clamp(-0.5, 0.5);
        return if (current_steer - back_steer).abs() > 0.15 {
            (0.0, back_steer)
        } else {
            (-0.5, back_steer)
        };
    }
    let foot = start - along * ahead;
    let steer = if ahead > 0.0 {
        follow_pose_rear_steer(spec, pose, foot + along * ahead.clamp(0.9, 2.0), 1.0, false).1
    } else {
        0.0
    };
    if (steer - current_steer).abs() > 0.3 {
        return (0.0, steer);
    }
    let speed = (ahead * 1.5).clamp(-0.5, 0.9);
    (speed.signum() * speed.abs().max(0.04), steer)
}

pub(crate) fn align_for_insertion(
    spec: &VehicleSpec,
    pose: Pose2D,
    dock: Pose2D,
    pre: Vec2,
    current_steer: f32,
) -> (f32, f32) {
    let yaw_err = angle_diff(dock.yaw, pose.yaw);
    let dist = pose.position().distance(pre);
    if (dist < 0.18 || (dist < 0.65 && current_steer.abs() > 0.8 * spec.max_steer_rad()))
        && yaw_err.abs() > 0.007
    {
        let turn = spec.max_steer_rad();
        let radius = spec.inner_pivot_offset_m();
        let (sn, cs) = sincos_f32(yaw_err);
        let arc = Vec2::new(sn, 1.0 - cs).scale(radius * yaw_err.signum());
        let to_pre = pose.to_local(pre);

        let direction = if current_steer.abs() > 0.8 * turn {
            -(current_steer * yaw_err).signum()
        } else if to_pre.dot(arc) < -0.01 {
            -1.0
        } else {
            1.0
        };
        let steer = -direction * yaw_err.signum() * turn;
        let aligned = (current_steer - steer).abs() < 0.12;
        let speed = if aligned {
            direction * (yaw_err.abs() * 2.8).min(1.0)
        } else {
            0.0
        };
        (speed, steer)
    } else {
        follow_pose_rear_steer(spec, pose, pre, 1.0, true)
    }
}

pub(crate) fn insert_forks(
    spec: &VehicleSpec,
    pose: Pose2D,
    dock: Pose2D,
    current_steer: f32,
) -> (f32, f32) {
    let err = dock.to_local(pose.position());
    let yaw_err = angle_diff(dock.yaw, pose.yaw);
    let remaining = (-err.x).max(0.35);
    let curvature = (6.0 * err.y / remaining - 4.0 * yaw_err) / remaining;
    let steer =
        atan_f32(curvature * spec.wheelbase_m).clamp(-spec.max_steer_rad(), spec.max_steer_rad());
    let v = if (steer - current_steer).abs() > 0.25 {
        0.0
    } else {
        (-err.x * 1.4).clamp(-0.5, 0.65)
    };

    (v, steer)
}
