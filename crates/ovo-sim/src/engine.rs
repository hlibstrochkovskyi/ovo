use crate::collision::{
    CollisionCheckResult, CollisionKind, CollisionQuery, SimView, check_forklift_collision,
    forklift_front_obb,
};
use crate::kinematics::{ControlCmd, KinematicState, KinematicStepOut, step_kinematics};
use crate::shield::{SafetyShieldConfig, ShieldOutcome, filter_command};
use crate::spatial::DynamicSpatialHash;
use crate::state::{
    ForkliftStateSoA, PalletLocation, PalletStore, SlotOccupancy, SlotStateSoA, status_flags,
};
use crate::trace::{DecisionLayer, DecisionTrace, TraceLog, TraceSeverity, reason};
use ovo_schema::geom::{Obb2, Pose2D, Vec2, angle_diff};
use ovo_schema::ids::{ForkliftId, PalletId, SlotId};
use ovo_schema::world::CompiledWorld;
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use std::sync::Arc;

#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
pub struct EngagementTolerances {
    pub max_lateral_err_m: f32,
    pub min_insert_ratio: f32,
    pub max_insert_ratio: f32,
    pub max_yaw_err_rad: f32,
    pub max_z_err_m: f32,
    pub max_tilt_deg: f32,
}

impl Default for EngagementTolerances {
    fn default() -> Self {
        Self {
            max_lateral_err_m: 0.085,
            min_insert_ratio: 0.78,
            max_insert_ratio: 1.15,
            max_yaw_err_rad: 3.8f32.to_radians(),
            max_z_err_m: 0.05,
            max_tilt_deg: 2.0,
        }
    }
}

#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
pub struct SimConfig {
    pub dt: f32,
    pub seed: u64,
    pub parallel: bool,
    pub shield: SafetyShieldConfig,
    pub tolerances: EngagementTolerances,
    pub trace_capacity: usize,
}

impl Default for SimConfig {
    fn default() -> Self {
        Self {
            dt: 0.05,
            seed: 42,
            parallel: true,
            shield: SafetyShieldConfig::default(),
            tolerances: EngagementTolerances::default(),
            trace_capacity: 65_536,
        }
    }
}

#[derive(Clone, Copy, Debug, Default)]
struct AgentStepScratch {
    kin: KinematicStepOut,
    shield_intervened: bool,
    shield_reason: u16,
    blocked_by: Option<ForkliftId>,
    collision: CollisionCheckResult,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum EngagementOutcome {
    Success,
    InvalidSlotOrState,
    Misaligned,
    OutOfHeightRange,
    Obstructed,
}

pub struct SimEngine {
    pub world: Arc<CompiledWorld>,
    pub config: SimConfig,
    pub tick: u64,
    pub forklifts: ForkliftStateSoA,
    pub slots: SlotStateSoA,
    pub pallets: PalletStore,
    pub spatial: DynamicSpatialHash,
    pub traces: TraceLog,
    pub total_collisions: u64,
    pub total_shield_interventions: u64,
    pub obstacles: Vec<Obstacle>,
    pub obstacle_bodies: Vec<Obb2>,
    scratch: Vec<AgentStepScratch>,
}

#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct Obstacle {
    pub id: u32,
    pub body: Obb2,
    pub until_tick: Option<u64>,
}

impl SimEngine {
    pub fn new(world: Arc<CompiledWorld>, config: SimConfig) -> Self {
        let forklifts = ForkliftStateSoA::from_world(&world);
        let slots = SlotStateSoA::new(world.slots.len());
        let mut spatial = DynamicSpatialHash::new(world.bounds, 4.0, forklifts.len());
        spatial.rebuild(&forklifts.x, &forklifts.y);
        let n = forklifts.len();
        Self {
            world,
            traces: TraceLog::with_capacity(config.trace_capacity),
            config,
            tick: 0,
            forklifts,
            slots,
            pallets: PalletStore::default(),
            spatial,
            total_collisions: 0,
            total_shield_interventions: 0,
            obstacles: Vec::new(),
            obstacle_bodies: Vec::new(),
            scratch: vec![AgentStepScratch::default(); n],
        }
    }

    pub fn set_obstacles(&mut self, obstacles: Vec<Obstacle>) {
        self.obstacle_bodies = obstacles.iter().map(|o| o.body).collect();
        self.obstacles = obstacles;
    }

    pub fn step_physics(&mut self, cmds: &[ControlCmd]) {
        let n = self.forklifts.len();
        debug_assert_eq!(cmds.len(), n);
        if self.scratch.len() != n {
            self.scratch.resize(n, AgentStepScratch::default());
        }

        let view = SimView {
            world: &self.world,
            forklifts: &self.forklifts,
            slots: &self.slots,
            pallets: &self.pallets,
            spatial: &self.spatial,
            obstacles: &self.obstacle_bodies,
        };
        let cfg = &self.config;
        let tick = self.tick;

        let compute_one = |i: usize, out: &mut AgentStepScratch| {
            let forklifts = view.forklifts;
            let world = view.world;
            let pallets = view.pallets;
            let faulted = forklifts.is_faulted(i, tick);
            let charging = (forklifts.status_flags[i] & status_flags::CHARGING) != 0;
            let spec = &world.vehicles[forklifts.archetype_idx[i] as usize];
            let load_mass = pallets
                .get(forklifts.carried_pallet[i])
                .map_or(0.0, |r| r.mass_kg);

            let cur_state = KinematicState {
                pose: forklifts.pose(i),
                v_rear: forklifts.v_rear[i],
                v_front: forklifts.v_front[i],
                omega: forklifts.omega[i],
                steer: forklifts.steer[i],
                mast_h: forklifts.mast_h[i],
                mast_tilt_deg: forklifts.mast_tilt_deg[i],
                battery_wh: forklifts.battery_wh[i] as f32,
            };

            let raw_cmd = if faulted || charging {
                ControlCmd::stop(cur_state)
            } else {
                cmds[i]
            };

            let ShieldOutcome {
                safe_cmd,
                intervened,
                reason_code,
                blocked_by,
                ..
            } = filter_command(&cfg.shield, view, i, cur_state, raw_cmd, load_mass, cfg.dt);

            let kin = step_kinematics(spec, cur_state, safe_cmd, load_mass, cfg.dt);
            let collision = check_forklift_collision(
                view,
                CollisionQuery {
                    agent_idx: i,
                    pose: kin.next.pose,
                    mast_h: kin.next.mast_h,
                    carried_pallet_id: forklifts.carried_pallet[i],
                    target_slot: forklifts.target_slot[i],
                },
            );

            *out = AgentStepScratch {
                kin,
                shield_intervened: intervened,
                shield_reason: reason_code,
                blocked_by,
                collision,
            };
        };

        if self.config.parallel && n >= 16 {
            self.scratch
                .par_iter_mut()
                .enumerate()
                .for_each(|(i, slot)| compute_one(i, slot));
        } else {
            for (i, slot) in self.scratch.iter_mut().enumerate() {
                compute_one(i, slot);
            }
        }

        if n > 1 {
            self.resolve_simultaneous_moves();
        }

        let dt = self.config.dt;
        for i in 0..n {
            let sc = self.scratch[i];
            let fid = ForkliftId::new(i as u32);
            self.forklifts.status_flags[i] &=
                !(status_flags::SHIELD_ACTIVE | status_flags::COLLIDED_THIS_TICK);

            if sc.shield_intervened {
                self.forklifts.status_flags[i] |= status_flags::SHIELD_ACTIVE;
                self.total_shield_interventions += 1;
                self.traces.push(DecisionTrace::simple(
                    self.tick,
                    fid,
                    DecisionLayer::SafetyShield,
                    TraceSeverity::ShieldIntervention,
                    sc.shield_reason,
                    sc.blocked_by.map_or(0, |id| id.0),
                ));
            }

            if sc.collision.kind != CollisionKind::None {
                self.forklifts.status_flags[i] |= status_flags::COLLIDED_THIS_TICK;
                self.forklifts.v_rear[i] = 0.0;
                self.forklifts.v_front[i] = 0.0;
                self.forklifts.omega[i] = 0.0;
                self.total_collisions += 1;
                let code = match sc.collision.kind {
                    CollisionKind::StaticWallOrPillar => reason::COLLISION_STATIC,
                    CollisionKind::RackUpright => reason::COLLISION_UPRIGHT,
                    CollisionKind::RackBeam => reason::COLLISION_BEAM_OVERHEAD,
                    CollisionKind::NeighborPallet => reason::COLLISION_NEIGHBOR_PALLET,
                    CollisionKind::Forklift => reason::COLLISION_FORKLIFT,
                    CollisionKind::Obstacle => reason::COLLISION_OBSTACLE,
                    CollisionKind::None => reason::NONE,
                };
                self.traces.push(DecisionTrace::simple(
                    self.tick,
                    fid,
                    DecisionLayer::Physics,
                    TraceSeverity::Collision,
                    code,
                    if sc.collision.other_forklift.is_valid() {
                        sc.collision.other_forklift.0
                    } else {
                        sc.collision.other_slot.0
                    },
                ));
            } else {
                self.forklifts.x[i] = sc.kin.next.pose.x;
                self.forklifts.y[i] = sc.kin.next.pose.y;
                self.forklifts.yaw[i] = sc.kin.next.pose.yaw;
                self.forklifts.v_rear[i] = sc.kin.next.v_rear;
                self.forklifts.v_front[i] = sc.kin.next.v_front;
                self.forklifts.omega[i] = sc.kin.next.omega;
                self.forklifts.steer[i] = sc.kin.next.steer;
                self.forklifts.mast_h[i] = sc.kin.next.mast_h;
                self.forklifts.mast_tilt_deg[i] = sc.kin.next.mast_tilt_deg;
                let used = f64::from(sc.kin.energy_delta_wh).min(self.forklifts.battery_wh[i]);
                self.forklifts.battery_wh[i] -= used;
                self.forklifts.energy_consumed_wh[i] += used;

                if self.forklifts.carried_pallet[i].is_valid() {
                    self.forklifts.odometer_loaded_m[i] += sc.kin.distance_traveled_m;
                } else {
                    self.forklifts.odometer_empty_m[i] += sc.kin.distance_traveled_m;
                }
            }

            if (self.forklifts.status_flags[i] & status_flags::CHARGING) != 0
                && let Some(charger) = self
                    .world
                    .chargers
                    .get(self.forklifts.connected_charger[i].index())
            {
                let spec = &self.world.vehicles[self.forklifts.archetype_idx[i] as usize];
                let power = charger.power_w.min(spec.charge_rate_w);
                let free = f64::from(spec.battery_capacity_wh) - self.forklifts.battery_wh[i];
                let supplied = (f64::from(power) * f64::from(dt) / 3600.0).min(free.max(0.0));
                self.forklifts.battery_wh[i] += supplied;
                self.forklifts.energy_supplied_wh[i] += supplied;
            }
            if self.forklifts.fault_until_tick[i] == tick + 1 {
                self.clear_fault(fid, tick + 1);
            }
        }

        self.spatial.rebuild(&self.forklifts.x, &self.forklifts.y);
        self.tick += 1;
    }

    pub(crate) fn clear_fault(&mut self, agent: ForkliftId, tick: u64) {
        self.forklifts.fault_until_tick[agent.index()] = 0;
        self.forklifts.status_flags[agent.index()] &= !status_flags::FAULTED;
        self.traces.push(DecisionTrace::simple(
            tick,
            agent,
            DecisionLayer::Physics,
            TraceSeverity::Info,
            reason::FAULT_CLEARED,
            0,
        ));
    }

    pub fn stopped_by(&self, i: usize) -> Option<ForkliftId> {
        let blocker = self.scratch.get(i)?.blocked_by?;
        (self.forklifts.v_rear[i] == 0.0).then_some(blocker)
    }

    fn resolve_simultaneous_moves(&mut self) {
        let fleet = &self.forklifts;
        let shapes = |i: usize, pose: Pose2D| {
            let spec = &self.world.vehicles[fleet.archetype_idx[i] as usize];
            let load = self
                .pallets
                .get(fleet.carried_pallet[i])
                .map(|r| &self.world.pallets[r.archetype_idx as usize]);
            [spec.chassis_obb(pose), forklift_front_obb(spec, pose, load)]
        };
        let reach = self
            .scratch
            .iter()
            .enumerate()
            .map(|(i, step)| {
                let spec = &self.world.vehicles[fleet.archetype_idx[i] as usize];
                let load = self
                    .pallets
                    .get(fleet.carried_pallet[i])
                    .map(|r| &self.world.pallets[r.archetype_idx as usize]);
                spec.max_bounding_radius_m(load) + step.kin.distance_traveled_m
            })
            .fold(0.0, f32::max);

        for i in 0..self.scratch.len() {
            if self.scratch[i].collision.kind != CollisionKind::None {
                continue;
            }
            let pose = self.scratch[i].kin.next.pose;
            let bodies = shapes(i, pose);
            self.spatial
                .query_radius(pose.position(), 2.0 * reach, |other| {
                    let j = other as usize;
                    if j <= i || self.scratch[j].collision.kind != CollisionKind::None {
                        return;
                    }
                    let next = self.scratch[j].kin.next.pose;
                    if pose.position().distance_sq(next.position()) > 4.0 * reach * reach {
                        return;
                    }
                    let neighbors = shapes(j, next);
                    if bodies
                        .iter()
                        .any(|a| neighbors.iter().any(|&b| a.intersects_obb(b)))
                    {
                        for (agent, partner) in [(i, j), (j, i)] {
                            self.scratch[agent].collision.kind = CollisionKind::Forklift;
                            self.scratch[agent].collision.other_forklift =
                                ForkliftId::new(partner as u32);
                        }
                    }
                });
        }
    }

    pub fn try_pick_pallet(&mut self, agent_idx: usize, slot: SlotId) -> EngagementOutcome {
        if agent_idx >= self.forklifts.len()
            || self.forklifts.is_faulted(agent_idx, self.tick)
            || slot.index() >= self.slots.occupancy.len()
        {
            return EngagementOutcome::InvalidSlotOrState;
        }
        if self.forklifts.carried_pallet[agent_idx].is_valid() {
            return EngagementOutcome::InvalidSlotOrState;
        }
        if !matches!(
            self.slots.occupancy[slot.index()],
            SlotOccupancy::Occupied | SlotOccupancy::ReservedOutbound
        ) {
            return EngagementOutcome::InvalidSlotOrState;
        }
        if !self.slots.is_accessible(&self.world, slot) {
            return EngagementOutcome::InvalidSlotOrState;
        }

        let pid = self.slots.pallet_id[slot.index()];
        let Some(p_rec) = self.pallets.get(pid) else {
            return EngagementOutcome::InvalidSlotOrState;
        };
        let p_spec = &self.world.pallets[p_rec.archetype_idx as usize];
        let v_spec = &self.world.vehicles[self.forklifts.archetype_idx[agent_idx] as usize];
        let slot_z = self.world.slots.pos_z[slot.index()];
        if p_rec.mass_kg > v_spec.max_payload_kg
            || p_rec.location != PalletLocation::InSlot
            || p_rec.holder_slot != slot
            || p_rec.reserved_by_task != self.slots.reserved_by_task[slot.index()]
        {
            return EngagementOutcome::InvalidSlotOrState;
        }
        if slot_z > v_spec.max_lift_height_m {
            return EngagementOutcome::OutOfHeightRange;
        }

        if !self.check_engagement_alignment(agent_idx, slot, p_spec.length_m, slot_z) {
            self.traces.push(DecisionTrace::simple(
                self.tick,
                ForkliftId::new(agent_idx as u32),
                DecisionLayer::Physics,
                TraceSeverity::Collision,
                reason::DOCK_ALIGNMENT_ERROR,
                slot.0,
            ));
            return EngagementOutcome::Misaligned;
        }
        let loaded = crate::collision::forklift_front_obb(
            v_spec,
            self.forklifts.pose(agent_idx),
            Some(p_spec),
        );
        if self
            .obstacle_bodies
            .iter()
            .any(|&o| crate::collision::obb_separation(o, loaded) <= 0.0)
        {
            return EngagementOutcome::Obstructed;
        }

        let picked = self.slots.commit_pick(slot);
        self.forklifts.carried_pallet[agent_idx] = picked;
        if let Some(rec) = self.pallets.get_mut(picked) {
            rec.location = PalletLocation::Carried;
            rec.holder_slot = SlotId::INVALID;
            rec.holder_forklift = ForkliftId::new(agent_idx as u32);
        }
        self.traces.push(DecisionTrace::simple(
            self.tick,
            ForkliftId::new(agent_idx as u32),
            DecisionLayer::Physics,
            TraceSeverity::Info,
            reason::PALLET_PICKED,
            picked.0,
        ));
        EngagementOutcome::Success
    }

    pub fn try_drop_pallet(&mut self, agent_idx: usize, slot: SlotId) -> EngagementOutcome {
        if agent_idx >= self.forklifts.len()
            || self.forklifts.is_faulted(agent_idx, self.tick)
            || slot.index() >= self.slots.occupancy.len()
        {
            return EngagementOutcome::InvalidSlotOrState;
        }
        let pid = self.forklifts.carried_pallet[agent_idx];
        if !pid.is_valid() {
            return EngagementOutcome::InvalidSlotOrState;
        }
        if !matches!(
            self.slots.occupancy[slot.index()],
            SlotOccupancy::Empty | SlotOccupancy::ReservedInbound
        ) {
            return EngagementOutcome::InvalidSlotOrState;
        }
        if !self.slots.is_accessible(&self.world, slot) {
            return EngagementOutcome::InvalidSlotOrState;
        }

        let Some(p_rec) = self.pallets.get(pid) else {
            return EngagementOutcome::InvalidSlotOrState;
        };
        let p_spec = &self.world.pallets[p_rec.archetype_idx as usize];
        let v_spec = &self.world.vehicles[self.forklifts.archetype_idx[agent_idx] as usize];
        let slot_z = self.world.slots.pos_z[slot.index()];
        if p_rec.location != PalletLocation::Carried
            || p_rec.holder_forklift.index() != agent_idx
            || p_rec.reserved_by_task != self.slots.reserved_by_task[slot.index()]
        {
            return EngagementOutcome::InvalidSlotOrState;
        }
        if slot_z > v_spec.max_lift_height_m {
            return EngagementOutcome::OutOfHeightRange;
        }

        if !self.check_engagement_alignment(agent_idx, slot, p_spec.length_m, slot_z) {
            self.traces.push(DecisionTrace::simple(
                self.tick,
                ForkliftId::new(agent_idx as u32),
                DecisionLayer::Physics,
                TraceSeverity::Collision,
                reason::DOCK_ALIGNMENT_ERROR,
                slot.0,
            ));
            return EngagementOutcome::Misaligned;
        }

        self.slots.commit_place(slot, pid);
        self.forklifts.carried_pallet[agent_idx] = PalletId::INVALID;
        if let Some(rec) = self.pallets.get_mut(pid) {
            rec.location = PalletLocation::InSlot;
            rec.holder_slot = slot;
            rec.holder_forklift = ForkliftId::INVALID;
        }
        self.traces.push(DecisionTrace::simple(
            self.tick,
            ForkliftId::new(agent_idx as u32),
            DecisionLayer::Physics,
            TraceSeverity::Info,
            reason::PALLET_PLACED,
            slot.0,
        ));
        EngagementOutcome::Success
    }

    pub fn check_engagement_alignment(
        &self,
        agent_idx: usize,
        slot: SlotId,
        pallet_length_m: f32,
        slot_z: f32,
    ) -> bool {
        let tol = &self.config.tolerances;
        let v_spec = &self.world.vehicles[self.forklifts.archetype_idx[agent_idx] as usize];
        let pose = self.forklifts.pose(agent_idx);
        let s_pose = self.world.slots.pose(slot);

        if angle_diff(s_pose.yaw, pose.yaw).abs() > tol.max_yaw_err_rad {
            return false;
        }
        if (self.forklifts.mast_h[agent_idx] - slot_z).abs() > tol.max_z_err_m {
            return false;
        }
        if self.forklifts.mast_tilt_deg[agent_idx].abs() > tol.max_tilt_deg {
            return false;
        }

        let fork_center = pose.to_world(Vec2::new(
            v_spec.front_overhang_m + 0.5 * pallet_length_m,
            0.0,
        ));
        let local_err = s_pose.to_local(fork_center);
        if local_err.y.abs() > tol.max_lateral_err_m {
            return false;
        }
        let insertion_depth = pallet_length_m + local_err.x;
        let ratio = insertion_depth / pallet_length_m.max(0.2);
        ratio >= tol.min_insert_ratio && ratio <= tol.max_insert_ratio
    }

    pub fn state_hash(&self) -> u64 {
        let mut h: u64 = 0xcbf29ce484222325;
        let mut mix = |bytes: &[u8]| {
            for &b in bytes {
                h ^= b as u64;
                h = h.wrapping_mul(0x100000001b3);
            }
        };
        mix(&self.tick.to_le_bytes());
        mix(&self.total_collisions.to_le_bytes());
        mix(&self.total_shield_interventions.to_le_bytes());
        let fleet = &self.forklifts;
        mix(&(fleet.len() as u64).to_le_bytes());
        for i in 0..fleet.len() {
            for field in [
                fleet.x[i],
                fleet.y[i],
                fleet.yaw[i],
                fleet.v_rear[i],
                fleet.v_front[i],
                fleet.omega[i],
                fleet.steer[i],
                fleet.mast_h[i],
                fleet.mast_tilt_deg[i],
                fleet.odometer_loaded_m[i],
                fleet.odometer_empty_m[i],
            ] {
                mix(&field.to_le_bytes());
            }
            mix(&fleet.battery_wh[i].to_le_bytes());
            mix(&fleet.connected_charger[i].0.to_le_bytes());
            mix(&fleet.energy_consumed_wh[i].to_le_bytes());
            mix(&fleet.energy_supplied_wh[i].to_le_bytes());
            mix(&fleet.archetype_idx[i].to_le_bytes());
            mix(&fleet.carried_pallet[i].0.to_le_bytes());
            mix(&fleet.target_slot[i].0.to_le_bytes());
            mix(&[fleet.dock_phase[i] as u8]);
            mix(&fleet.status_flags[i].to_le_bytes());
            mix(&fleet.fault_until_tick[i].to_le_bytes());
        }
        mix(&(self.obstacles.len() as u64).to_le_bytes());
        for o in &self.obstacles {
            mix(&o.id.to_le_bytes());
            mix(bytemuck::bytes_of(&o.body));
            mix(&o.until_tick.unwrap_or(u64::MAX).to_le_bytes());
        }
        mix(&(self.slots.occupancy.len() as u64).to_le_bytes());
        for (i, &occ) in self.slots.occupancy.iter().enumerate() {
            mix(&[occ as u8]);
            mix(&self.slots.pallet_id[i].0.to_le_bytes());
            mix(&self.slots.reserved_by_task[i].0.to_le_bytes());
        }
        mix(&(self.pallets.records.len() as u64).to_le_bytes());
        for pallet in &self.pallets.records {
            mix(&pallet.id.0.to_le_bytes());
            mix(&pallet.archetype_idx.to_le_bytes());
            mix(&pallet.sku_id.to_le_bytes());
            mix(&pallet.mass_kg.to_le_bytes());
            mix(&[pallet.velocity_class as u8, pallet.location as u8]);
            mix(&pallet.holder_slot.0.to_le_bytes());
            mix(&pallet.holder_forklift.0.to_le_bytes());
            mix(&pallet.reserved_by_task.0.to_le_bytes());
            mix(&pallet.created_tick.to_le_bytes());
        }
        h
    }
}

pub fn ideal_dock_pose(
    world: &CompiledWorld,
    vehicle: &ovo_schema::spec::VehicleSpec,
    slot: SlotId,
    pallet_length_m: f32,
) -> Pose2D {
    let s_pose = world.slots.pose(slot);
    let back = Vec2::new(-(vehicle.front_overhang_m + 0.5 * pallet_length_m), 0.0);
    let p = s_pose.to_world(back);
    Pose2D::new(p.x, p.y, s_pose.yaw)
}
