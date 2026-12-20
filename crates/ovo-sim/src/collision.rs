use crate::kinematics::compute_mast_stages;
use crate::spatial::DynamicSpatialHash;
use crate::state::{ForkliftStateSoA, PalletStore, SlotOccupancy, SlotStateSoA};
use ovo_schema::geom::{Aabb2, Obb2, Pose2D, Vec2, sincos_f32};
use ovo_schema::ids::{ForkliftId, PalletId, SlotId};
use ovo_schema::spec::{PalletSpec, VehicleSpec};
use ovo_schema::world::CompiledWorld;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum CollisionKind {
    None = 0,
    StaticWallOrPillar = 1,
    RackUpright = 2,
    RackBeam = 3,
    NeighborPallet = 4,
    Forklift = 5,
    Obstacle = 6,
}

#[derive(Clone, Copy, Debug)]
pub struct CollisionCheckResult {
    pub kind: CollisionKind,
    pub min_static_clearance_m: f32,
    pub other_forklift: ForkliftId,
    pub other_slot: SlotId,
}

impl Default for CollisionCheckResult {
    fn default() -> Self {
        Self {
            kind: CollisionKind::None,
            min_static_clearance_m: f32::INFINITY,
            other_forklift: ForkliftId::INVALID,
            other_slot: SlotId::INVALID,
        }
    }
}

#[inline]
pub fn forklift_front_obb(spec: &VehicleSpec, pose: Pose2D, carried: Option<&PalletSpec>) -> Obb2 {
    match carried {
        Some(p) => spec.pallet_obb(pose, p),
        None => spec.forks_obb(pose),
    }
}

#[derive(Clone, Copy)]
pub struct SimView<'a> {
    pub world: &'a CompiledWorld,
    pub forklifts: &'a ForkliftStateSoA,
    pub slots: &'a SlotStateSoA,
    pub pallets: &'a PalletStore,
    pub spatial: &'a DynamicSpatialHash,
    pub obstacles: &'a [Obb2],
}

pub fn obb_separation(a: Obb2, b: Obb2) -> f32 {
    let delta = b.center - a.center;
    let radius = |obb: Obb2, axis: Vec2| {
        obb.half_extents.x * axis.dot(obb.axis_x()).abs()
            + obb.half_extents.y * axis.dot(obb.axis_y()).abs()
    };
    [a.axis_x(), a.axis_y(), b.axis_x(), b.axis_y()]
        .into_iter()
        .map(|axis| delta.dot(axis).abs() - radius(a, axis) - radius(b, axis))
        .fold(f32::NEG_INFINITY, f32::max)
}

pub fn obstacle_clearance(obstacles: &[Obb2], body: Obb2) -> f32 {
    obstacles
        .iter()
        .map(|&o| obb_separation(body, o))
        .fold(f32::INFINITY, f32::min)
}

#[derive(Clone, Copy, Debug)]
pub struct CollisionQuery {
    pub agent_idx: usize,
    pub pose: Pose2D,
    pub mast_h: f32,
    pub carried_pallet_id: PalletId,
    pub target_slot: SlotId,
}

pub fn check_forklift_collision(view: SimView<'_>, query: CollisionQuery) -> CollisionCheckResult {
    let world = view.world;
    let forklifts = view.forklifts;
    let slots = view.slots;
    let pallets = view.pallets;
    let spatial = view.spatial;
    let agent_idx = query.agent_idx;
    let pose = query.pose;
    let mast_h = query.mast_h;
    let carried_pallet_id = query.carried_pallet_id;
    let target_slot = query.target_slot;
    let spec = &world.vehicles[forklifts.archetype_idx[agent_idx] as usize];
    let carried_spec = pallets
        .get(carried_pallet_id)
        .map(|r| &world.pallets[r.archetype_idx as usize]);

    let chassis = spec.chassis_obb(pose);
    let front = forklift_front_obb(spec, pose, carried_spec);

    let chassis_sdf = world.static_clearance_obb(chassis);
    let front_sdf = world.static_clearance_obb(front);
    let obstacle_clr =
        obstacle_clearance(view.obstacles, chassis).min(obstacle_clearance(view.obstacles, front));
    if obstacle_clr <= 0.0 {
        return CollisionCheckResult {
            kind: CollisionKind::Obstacle,
            min_static_clearance_m: obstacle_clr,
            other_forklift: ForkliftId::INVALID,
            other_slot: SlotId::INVALID,
        };
    }
    let min_sdf = chassis_sdf.min(front_sdf).min(obstacle_clr);

    if min_sdf <= 0.12 {
        let mut hit_upright = false;
        let query_box = chassis.aabb();
        world.upright_grid.query_aabb(query_box, |uid| {
            if !hit_upright && chassis.intersects_obb(world.uprights[uid as usize]) {
                hit_upright = true;
            }
        });
        if !hit_upright {
            world.upright_grid.query_aabb(front.aabb(), |uid| {
                if !hit_upright && front.intersects_obb(world.uprights[uid as usize]) {
                    hit_upright = true;
                }
            });
        }
        if hit_upright {
            return CollisionCheckResult {
                kind: CollisionKind::RackUpright,
                min_static_clearance_m: min_sdf,
                other_forklift: ForkliftId::INVALID,
                other_slot: SlotId::INVALID,
            };
        }
        if min_sdf <= 0.0 {
            return CollisionCheckResult {
                kind: CollisionKind::StaticWallOrPillar,
                min_static_clearance_m: min_sdf,
                other_forklift: ForkliftId::INVALID,
                other_slot: SlotId::INVALID,
            };
        }
    }

    let (bay_hit, hit_slot) = rack_contact(
        world,
        slots,
        pallets,
        spec,
        chassis,
        front,
        mast_h,
        carried_spec,
        target_slot,
    );

    if bay_hit != CollisionKind::None {
        return CollisionCheckResult {
            kind: bay_hit,
            min_static_clearance_m: min_sdf,
            other_forklift: ForkliftId::INVALID,
            other_slot: hit_slot,
        };
    }

    let r_self = spec.max_bounding_radius_m(carried_spec);
    let mut hit_other = ForkliftId::INVALID;
    spatial.query_radius(pose.position(), r_self + 3.6, |other_raw| {
        if hit_other.is_valid() || other_raw as usize == agent_idx {
            return;
        }
        let oi = other_raw as usize;
        let o_pose = forklifts.pose(oi);
        let o_spec = &world.vehicles[forklifts.archetype_idx[oi] as usize];
        let o_carried = pallets
            .get(forklifts.carried_pallet[oi])
            .map(|r| &world.pallets[r.archetype_idx as usize]);
        let r_sum = r_self + o_spec.max_bounding_radius_m(o_carried);
        if pose.position().distance_sq(o_pose.position()) > r_sum * r_sum {
            return;
        }
        let o_chassis = o_spec.chassis_obb(o_pose);
        let o_front = forklift_front_obb(o_spec, o_pose, o_carried);
        if chassis.intersects_obb(o_chassis)
            || chassis.intersects_obb(o_front)
            || front.intersects_obb(o_chassis)
            || front.intersects_obb(o_front)
        {
            hit_other = ForkliftId::new(other_raw);
        }
    });

    if hit_other.is_valid() {
        return CollisionCheckResult {
            kind: CollisionKind::Forklift,
            min_static_clearance_m: min_sdf,
            other_forklift: hit_other,
            other_slot: SlotId::INVALID,
        };
    }

    CollisionCheckResult {
        kind: CollisionKind::None,
        min_static_clearance_m: min_sdf,
        other_forklift: ForkliftId::INVALID,
        other_slot: SlotId::INVALID,
    }
}

#[inline]
pub fn slot_pallet_obb(
    world: &CompiledWorld,
    slot_idx: usize,
    pallet: Option<&PalletSpec>,
) -> Obb2 {
    let cx = world.slots.pos_x[slot_idx];
    let cy = world.slots.pos_y[slot_idx];
    let yaw = world.slots.approach_yaw[slot_idx];
    let (half_l, half_w) = match pallet {
        Some(p) => (0.5 * p.length_m, 0.5 * p.width_m),
        None => (
            0.5 * world.slots.depth_m[slot_idx],
            0.5 * world.slots.width_m[slot_idx] - 0.04,
        ),
    };
    Obb2::new(Vec2::new(cx, cy), Vec2::new(half_l, half_w.max(0.2)), yaw)
}

#[inline]
pub fn ray_obb_distance(origin: Vec2, dir: Vec2, obb: Obb2, max_dist: f32) -> Option<f32> {
    let rel = origin - obb.center;
    let ox = rel.x * obb.cos + rel.y * obb.sin;
    let oy = -rel.x * obb.sin + rel.y * obb.cos;
    let dx = dir.x * obb.cos + dir.y * obb.sin;
    let dy = -dir.x * obb.sin + dir.y * obb.cos;

    let mut tmin = 0.0f32;
    let mut tmax = max_dist;

    if dx.abs() < 1e-7 {
        if ox.abs() > obb.half_extents.x {
            return None;
        }
    } else {
        let inv = 1.0 / dx;
        let mut t1 = (-obb.half_extents.x - ox) * inv;
        let mut t2 = (obb.half_extents.x - ox) * inv;
        if t1 > t2 {
            std::mem::swap(&mut t1, &mut t2);
        }
        tmin = tmin.max(t1);
        tmax = tmax.min(t2);
        if tmin > tmax {
            return None;
        }
    }

    if dy.abs() < 1e-7 {
        if oy.abs() > obb.half_extents.y {
            return None;
        }
    } else {
        let inv = 1.0 / dy;
        let mut t1 = (-obb.half_extents.y - oy) * inv;
        let mut t2 = (obb.half_extents.y - oy) * inv;
        if t1 > t2 {
            std::mem::swap(&mut t1, &mut t2);
        }
        tmin = tmin.max(t1);
        tmax = tmax.min(t2);
        if tmin > tmax {
            return None;
        }
    }

    if tmin >= 0.0 && tmin <= max_dist {
        Some(tmin)
    } else {
        None
    }
}

pub const LIDAR_HEIGHT_M: f32 = 0.4;
pub const LIDAR_RANGE_M: f32 = 12.0;
pub const LIDAR_RAYS: usize = 32;

pub fn lidar_scan(view: SimView<'_>, agent_idx: usize) -> [f32; LIDAR_RAYS] {
    cast_virtual_lidar(view, agent_idx, LIDAR_RANGE_M)
}

// Horizontal slice through the load or forks, tilted about the mast base.
fn lidar_front_slice(view: SimView<'_>, i: usize) -> Option<Obb2> {
    let f = view.forklifts;
    let spec = &view.world.vehicles[f.archetype_idx[i] as usize];
    let (length, width, height) = match view.pallets.get(f.carried_pallet[i]) {
        Some(record) => {
            let p = &view.world.pallets[record.archetype_idx as usize];
            (p.length_m, p.width_m, p.height_m)
        }
        None => (
            spec.fork_length_m,
            spec.fork_spacing_m + spec.fork_width_m,
            spec.fork_thickness_m,
        ),
    };
    let (s, c) = sincos_f32(f.mast_tilt_deg[i].to_radians());
    // At local distance u along the forks, local height is (scan_z + u sin θ) / cos θ.
    let bottom = f.mast_h[i] * c - LIDAR_HEIGHT_M;
    let top = bottom + height * c;
    let (near, far) = if s.abs() < 1e-7 {
        if bottom > 0.0 || top < 0.0 {
            return None;
        }
        (0.0, length)
    } else {
        let a = bottom / s;
        let b = top / s;
        (a.min(b).max(0.0), a.max(b).min(length))
    };
    if near >= far {
        return None;
    }
    let along = |u| spec.front_overhang_m + (u + LIDAR_HEIGHT_M * s) / c;
    Some(Obb2::from_local_box(
        f.pose(i),
        along(near),
        along(far),
        -width * 0.5,
        width * 0.5,
    ))
}

pub fn cast_virtual_lidar<const RAYS: usize>(
    view: SimView<'_>,
    agent_idx: usize,
    max_range_m: f32,
) -> [f32; RAYS] {
    let world = view.world;
    let forklifts = view.forklifts;
    let pallets = view.pallets;
    let spatial = view.spatial;
    let pose = forklifts.pose(agent_idx);
    let origin = pose.position();
    let mut ranges = [max_range_m; RAYS];

    let mut nearby = smallvec::SmallVec::<[Obb2; 32]>::new();
    // Mask the sensor's own chassis, but a low carried load occludes forward rays.
    if forklifts.carried_pallet[agent_idx].is_valid() {
        nearby.extend(lidar_front_slice(view, agent_idx));
    }
    spatial.query_radius(origin, max_range_m + 3.5, |other_raw| {
        let oi = other_raw as usize;
        if oi == agent_idx {
            return;
        }
        let spec = &world.vehicles[forklifts.archetype_idx[oi] as usize];
        nearby.push(spec.chassis_obb(forklifts.pose(oi)));
        nearby.extend(lidar_front_slice(view, oi));
    });

    // A pallet can protrude into the scan even when its center is outside the range.
    let margin = world
        .pallets
        .iter()
        .map(|p| 0.5 * Vec2::new(p.length_m, p.width_m).norm())
        .fold(0.0, f32::max);
    let radius = max_range_m + margin;
    let search = Aabb2::from_center_half(origin, Vec2::new(radius, radius));
    world.slot_center_grid.query_aabb(search, |raw| {
        let i = raw as usize;
        let z = world.slots.pos_z[i];
        if z > LIDAR_HEIGHT_M
            || !matches!(
                view.slots.occupancy[i],
                SlotOccupancy::Occupied | SlotOccupancy::ReservedOutbound
            )
        {
            return;
        }
        let Some(record) = pallets.get(view.slots.pallet_id[i]) else {
            return;
        };
        let p = &world.pallets[record.archetype_idx as usize];
        if z + p.height_m >= LIDAR_HEIGHT_M {
            let body = slot_pallet_obb(world, i, Some(p));
            if body.center.distance_sq(origin) <= radius * radius {
                nearby.push(body);
            }
        }
    });
    nearby.extend(
        view.obstacles
            .iter()
            .copied()
            .filter(|o| o.center.distance(origin) < max_range_m + o.half_extents.norm()),
    );

    let step = std::f32::consts::TAU / RAYS as f32;
    for (k, out) in ranges.iter_mut().enumerate() {
        let angle = pose.yaw + k as f32 * step;
        let (s, c) = sincos_f32(angle);
        let dir = Vec2::new(c, s);
        let mut best = world.static_sdf.raycast(origin, dir, max_range_m);
        for &obb in &nearby {
            if let Some(d) = ray_obb_distance(origin, dir, obb, best)
                && d < best
            {
                best = d;
            }
        }
        *out = best;
    }

    ranges
}

#[allow(clippy::too_many_arguments)]
pub fn rack_contact(
    world: &CompiledWorld,
    slots: &SlotStateSoA,
    pallets: &PalletStore,
    spec: &VehicleSpec,
    chassis: Obb2,
    front: Obb2,
    mast_h: f32,
    carried_spec: Option<&PalletSpec>,
    target_slot: SlotId,
) -> (CollisionKind, SlotId) {
    let stages = compute_mast_stages(spec, mast_h);
    let front_z0 = mast_h;
    let front_z1 = match carried_spec {
        Some(p) => mast_h + p.height_m,
        None => mast_h + spec.fork_thickness_m,
    };

    let mut bay_hit = CollisionKind::None;
    let mut hit_slot = SlotId::INVALID;
    let mut search_aabb = chassis.aabb();
    search_aabb.include_aabb(front.aabb());

    world.bay_grid.query_aabb(search_aabb, |bay_idx| {
        if bay_hit != CollisionKind::None {
            return;
        }
        let bay = &world.bays[bay_idx as usize];
        let chassis_in_bay = chassis.intersects_obb(bay.obb);
        let front_in_bay = front.intersects_obb(bay.obb);
        if !chassis_in_bay && !front_in_bay {
            return;
        }
        if chassis_in_bay {
            bay_hit = CollisionKind::RackBeam;
            return;
        }
        let s_start = bay.slot_start as usize;
        let s_end = s_start + bay.slot_count as usize;
        for si in s_start..s_end {
            let sz = world.slots.pos_z[si];
            if sz > 0.05 {
                let beam_lo = sz - bay.beam_height_m;
                let beam_hi = sz;
                if front_z0 < beam_hi - 0.01 && front_z1 > beam_lo + 0.01 {
                    let s_obb = slot_pallet_obb(world, si, None);
                    if front.intersects_obb(s_obb) {
                        bay_hit = CollisionKind::RackBeam;
                        hit_slot = SlotId::new(si as u32);
                        return;
                    }
                }
            }
            if matches!(
                slots.occupancy[si],
                SlotOccupancy::Occupied | SlotOccupancy::ReservedOutbound
            ) {
                let occ_pid = slots.pallet_id[si];
                let Some(occ_rec) = pallets.get(occ_pid) else {
                    continue;
                };
                let occ_spec = &world.pallets[occ_rec.archetype_idx as usize];
                let p_lo = sz;
                let p_hi = sz + occ_spec.height_m;
                let is_target_pocket = carried_spec.is_none()
                    && target_slot.is_valid()
                    && target_slot.index() == si
                    && front_z0 >= p_lo - 0.02
                    && front_z1 <= p_lo + occ_spec.pocket_height_m + 0.02;
                if is_target_pocket {
                    continue;
                }
                if front_z0 < p_hi - 0.01 && front_z1 > p_lo + 0.01 {
                    let p_obb = slot_pallet_obb(world, si, Some(occ_spec));
                    if front.intersects_obb(p_obb) {
                        bay_hit = CollisionKind::NeighborPallet;
                        hit_slot = SlotId::new(si as u32);
                        return;
                    }
                }
            }
            if stages.mast_top_z > sz && sz > 0.05 && chassis_in_bay {
                bay_hit = CollisionKind::RackBeam;
                return;
            }
        }
    });

    (bay_hit, hit_slot)
}
