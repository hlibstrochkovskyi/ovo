use crate::collision::{CollisionKind, CollisionQuery, SimView, check_forklift_collision};
use crate::engine::{EngagementOutcome, SimConfig, SimEngine, ideal_dock_pose};
use crate::kinematics::ControlCmd;
use crate::nn::{MICRO_OBS_DIM, build_micro_observation};
use crate::pilot::{align_for_insertion, insert_forks};
use crate::rng::DeterministicRng;
use crate::state::{DockPhase, status_flags};
use ovo_schema::compiler::compile_layout;
use ovo_schema::generator::driving_school_spec;
use ovo_schema::geom::{Pose2D, Vec2, angle_diff, wrap_angle};
use ovo_schema::ids::{PalletId, SlotId};
use ovo_schema::spec::VelocityClass;
use ovo_schema::world::CompiledWorld;
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use std::sync::Arc;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[repr(u8)]
pub enum CurriculumStage {
    StraightInsertion = 0,
    AngledAlignment = 1,
    RightAngleStacking = 2,
    TightAisleRandom = 3,
    DriveAisle = 4,
    CarryLoad = 5,
    ReverseLoaded = 6,
    Park = 7,
    YieldCrossing = 8,
    SharedCrossing = 9,
}

impl CurriculumStage {
    pub fn crossing(self) -> bool {
        matches!(self, Self::YieldCrossing | Self::SharedCrossing)
    }
    pub fn from_id(id: u8) -> Option<Self> {
        use CurriculumStage::*;
        [
            StraightInsertion,
            AngledAlignment,
            RightAngleStacking,
            TightAisleRandom,
            DriveAisle,
            CarryLoad,
            ReverseLoaded,
            Park,
            YieldCrossing,
            SharedCrossing,
        ]
        .get(id as usize)
        .copied()
    }
    pub fn transit(self) -> bool {
        (self as u8) >= 4
    }
}

#[derive(Clone, Copy, Debug)]
pub struct BcTransition {
    pub obs: [f32; MICRO_OBS_DIM],
    pub action: [f32; 2],
    pub reward: f32,
    pub done: bool,
}

pub struct MicroArena {
    pub engine: SimEngine,
    pub goal_slot: SlotId,
    pub goal_pose: Pose2D,
    pub goal_z: f32,
    pub step_count: u32,
    pub max_steps: u32,
    pub prev_dist: f32,
    pub stage: CurriculumStage,
    pub rng: DeterministicRng,
    pub last_success: bool,
    pub final_observation: Option<[f32; MICRO_OBS_DIM]>,
    pub partner: Option<Arc<crate::nn::MlpModel>>,
    eligible_slots: Vec<SlotId>,
}

fn eval_policy_action(
    model: &crate::nn::MlpModel,
    obs: &[f32; MICRO_OBS_DIM],
    base: impl FnOnce() -> [f32; 2],
) -> Option<[f32; 2]> {
    let mut action = [0.; 2];
    model.forward_stack::<256>(obs, &mut action).ok()?;
    if let Some(scale) = model.residual_scale {
        let nom = base();
        if nom[0].abs() < 1e-4 && nom[1].abs() < 1e-4 {
            return Some([0.0, 0.0]);
        }
        let mut v = if nom[0].abs() < 1e-4 {
            0.0
        } else {
            (nom[0] + scale * action[0].clamp(-1.0, 1.0)).clamp(-1.0, 1.0)
        };
        if nom[0].abs() > 0.03 && v * nom[0] < 0.35 * nom[0] * nom[0] {
            v = 0.35 * nom[0];
        }
        action[0] = v;
        action[1] = (nom[1] + scale * action[1].clamp(-1.0, 1.0)).clamp(-1.0, 1.0);
    }
    Some(action)
}

fn arena_world(mut world: Arc<CompiledWorld>, stage: CurriculumStage) -> Arc<CompiledWorld> {
    let count = if stage.crossing() { 2 } else { 1 };
    if world.fleet_spawns.len() != count {
        let w = Arc::make_mut(&mut world);
        w.fleet_spawns.truncate(1);
        if count == 2 {
            let mut other = w.fleet_spawns[0].clone();
            other.spawn_pose = Pose2D::new(3.0, 2.4, std::f32::consts::FRAC_PI_2);
            w.fleet_spawns.push(other);
        }
    }
    world
}

impl MicroArena {
    pub fn new(
        world: Arc<CompiledWorld>,
        seed: u64,
        env_id: u64,
        stage: CurriculumStage,
        shield: bool,
    ) -> Self {
        let mut cfg = SimConfig {
            parallel: false,
            seed,
            trace_capacity: 64,
            ..SimConfig::default()
        };
        cfg.shield.enabled = shield;
        let eligible_slots = world
            .slots
            .rack_slot_ids
            .iter()
            .copied()
            .filter(|s| world.slots.level_index[s.index()] == 0)
            .collect();
        let world = arena_world(world, stage);
        let engine = SimEngine::new(world, cfg);
        let mut arena = Self {
            engine,
            goal_slot: SlotId::INVALID,
            goal_pose: Pose2D::default(),
            goal_z: 0.0,
            step_count: 0,
            max_steps: 240,
            prev_dist: 0.0,
            stage,
            rng: DeterministicRng::from_key(seed, 901, env_id),
            last_success: false,
            final_observation: None,
            partner: None,
            eligible_slots,
        };
        arena.reset();
        arena
    }

    pub fn reset(&mut self) -> [f32; MICRO_OBS_DIM] {
        if self.stage.transit() {
            return self.reset_drive();
        }
        self.max_steps = 240;
        let slot = self.eligible_slots[self.rng.range_usize(self.eligible_slots.len())];
        if self.goal_slot.is_valid() {
            self.engine.slots.commit_pick(self.goal_slot);
        }
        self.engine.pallets.records.clear();
        let pallet = self
            .engine
            .pallets
            .spawn(0, 1, 650.0, VelocityClass::A, slot, 0);
        self.engine.slots.commit_place(slot, pallet);
        self.engine.forklifts.carried_pallet[0] = PalletId::INVALID;
        self.engine.forklifts.dock_phase[0] = match self.stage {
            CurriculumStage::StraightInsertion | CurriculumStage::AngledAlignment => {
                DockPhase::InsertForks
            }
            _ => DockPhase::ApproachAlign,
        };
        self.engine.forklifts.fault_until_tick[0] = 0;
        self.engine.forklifts.odometer_empty_m[0] = 0.0;
        self.engine.forklifts.odometer_loaded_m[0] = 0.0;
        self.engine.forklifts.energy_consumed_wh[0] = 0.0;
        self.engine.tick = 0;
        self.engine.total_collisions = 0;
        self.engine.total_shield_interventions = 0;
        self.engine.traces.clear();
        self.final_observation = None;
        self.goal_slot = slot;
        self.goal_z = self.engine.world.slots.pos_z[slot.index()];
        let spec = &self.engine.world.vehicles[0];
        let p_len = self.engine.world.pallets[0].length_m;
        self.goal_pose = ideal_dock_pose(&self.engine.world, spec, slot, p_len);

        let aisle_id = self.engine.world.slots.aisle_id[slot.index()];
        let width = self.engine.world.topology.aisles[aisle_id.index()].width_m;
        let rear = spec.wheelbase_m + spec.rear_overhang_m;
        let room = (width - rear - spec.front_overhang_m - 0.2).max(0.0);
        let mut spawn = self.engine.world.fleet_spawns[0].spawn_pose;
        for _ in 0..32 {
            let candidate = match self.stage {
                CurriculumStage::StraightInsertion => {
                    let back = self.rng.range_f32(0.65, 1.0) * room;
                    let lat = self.rng.range_f32(-0.045, 0.045);
                    let p = self.goal_pose.to_world(Vec2::new(-back, lat));
                    Pose2D::new(
                        p.x,
                        p.y,
                        wrap_angle(self.goal_pose.yaw + self.rng.range_f32(-0.035, 0.035)),
                    )
                }
                CurriculumStage::AngledAlignment => {
                    let back = self.rng.range_f32(0.80, 1.0) * room;
                    let lat = self.rng.range_f32(-0.35, 0.35);
                    let p = self.goal_pose.to_world(Vec2::new(-back, lat));
                    Pose2D::new(
                        p.x,
                        p.y,
                        wrap_angle(self.goal_pose.yaw + self.rng.range_f32(-0.45, 0.45)),
                    )
                }
                CurriculumStage::RightAngleStacking | CurriculumStage::TightAisleRandom => {
                    let approach = self.engine.world.topology.nodes
                        [self.engine.world.slots.approach_node[slot.index()].index()]
                    .pos;
                    let side = if self.rng.next_f32() < 0.5 { -1.0 } else { 1.0 };
                    let x_off = side * self.rng.range_f32(2.2, 4.2);
                    let randomized = self.stage == CurriculumStage::TightAisleRandom;
                    let lateral = if randomized { 0.35 } else { 0.12 };
                    let yaw_noise = if randomized { 0.15 } else { 0.045 };
                    let y_off = self.rng.range_f32(-lateral, lateral);
                    let yaw = if side < 0.0 {
                        0.0
                    } else {
                        std::f32::consts::PI
                    };
                    Pose2D::new(
                        (approach.x + x_off).clamp(2.5, 21.5),
                        approach.y + y_off,
                        wrap_angle(yaw + self.rng.range_f32(-yaw_noise, yaw_noise)),
                    )
                }
                _ => unreachable!(),
            };

            let view = SimView {
                world: &self.engine.world,
                forklifts: &self.engine.forklifts,
                slots: &self.engine.slots,
                pallets: &self.engine.pallets,
                spatial: &self.engine.spatial,
                obstacles: &self.engine.obstacle_bodies,
            };
            let result = check_forklift_collision(
                view,
                CollisionQuery {
                    agent_idx: 0,
                    pose: candidate,
                    mast_h: self.goal_z,
                    carried_pallet_id: PalletId::INVALID,
                    target_slot: slot,
                },
            );
            if result.kind == CollisionKind::None && result.min_static_clearance_m > 0.025 {
                spawn = candidate;
                break;
            }
        }
        self.engine.forklifts.x[0] = spawn.x;
        self.engine.forklifts.y[0] = spawn.y;
        self.engine.forklifts.yaw[0] = spawn.yaw;
        self.engine.forklifts.v_rear[0] = 0.0;
        self.engine.forklifts.v_front[0] = 0.0;
        self.engine.forklifts.omega[0] = 0.0;
        self.engine.forklifts.steer[0] = 0.0;
        self.engine.forklifts.mast_h[0] = self.goal_z;
        self.engine.forklifts.mast_tilt_deg[0] = 0.0;
        self.engine.forklifts.battery_wh[0] = f64::from(spec.battery_capacity_wh);
        self.engine.forklifts.status_flags[0] = 0;
        self.engine.forklifts.target_slot[0] = slot;
        self.engine
            .spatial
            .rebuild(&self.engine.forklifts.x, &self.engine.forklifts.y);

        self.step_count = 0;
        self.last_success = false;
        self.prev_dist = spawn.position().distance(self.goal_pose.position());
        self.observe()
    }

    fn reset_drive(&mut self) -> [f32; MICRO_OBS_DIM] {
        use CurriculumStage::*;
        let engine = &mut self.engine;
        if self.goal_slot.is_valid() {
            engine.slots.commit_pick(self.goal_slot);
        }
        self.goal_slot = SlotId::INVALID;
        self.goal_z = 0.15;
        engine.pallets.records.clear();
        engine.tick = 0;
        engine.total_collisions = 0;
        engine.total_shield_interventions = 0;
        engine.traces.clear();
        let f = &mut engine.forklifts;
        let lateral = self.rng.range_f32(-0.25, 0.25);
        let noise = self.rng.range_f32(-0.06, 0.06);
        let x = self.rng.range_f32(9., 13.);
        let (start, goal) = match self.stage {
            DriveAisle | CarryLoad => (
                Pose2D::new(x - 5., 8. + lateral, noise),
                Pose2D::new(19., 8., 0.),
            ),
            ReverseLoaded => (
                Pose2D::new(x + 5., 8. + lateral, noise),
                Pose2D::new(5., 8., 0.),
            ),
            Park => (
                Pose2D::new(x, 2.8 + 3. * lateral, 2. * noise),
                Pose2D::new(3.5, 2.8, 0.),
            ),
            YieldCrossing | SharedCrossing => (
                Pose2D::new(x + 1., 8. + lateral, std::f32::consts::PI + noise),
                Pose2D::new(2.6, 8., std::f32::consts::PI),
            ),
            _ => unreachable!(),
        };
        for i in 0..f.len() {
            let pose = if i == 0 {
                start
            } else {
                engine.world.fleet_spawns[i].spawn_pose
            };
            f.x[i] = pose.x;
            f.y[i] = pose.y;
            f.yaw[i] = pose.yaw;
            f.v_rear[i] = 0.;
            f.v_front[i] = 0.;
            f.omega[i] = 0.;
            f.steer[i] = 0.;
            f.mast_h[i] = self.goal_z;
            f.mast_tilt_deg[i] = 0.;
            f.carried_pallet[i] = PalletId::INVALID;
            f.target_slot[i] = SlotId::INVALID;
            f.status_flags[i] = 0;
            f.dock_phase[i] = DockPhase::Transit;
            f.odometer_empty_m[i] = 0.;
            f.odometer_loaded_m[i] = 0.;
            f.energy_consumed_wh[i] = 0.;
            f.battery_wh[i] = f64::from(engine.world.vehicles[0].battery_capacity_wh);
        }
        if matches!(self.stage, CarryLoad | ReverseLoaded) {
            let id = engine.pallets.spawn(
                0,
                1,
                self.rng.range_f32(350., 1200.),
                VelocityClass::A,
                SlotId::INVALID,
                0,
            );
            let record = &mut engine.pallets.records[id.index()];
            record.location = crate::state::PalletLocation::Carried;
            record.holder_forklift = ovo_schema::ids::ForkliftId::new(0);
            f.carried_pallet[0] = id;
        }
        engine.spatial.rebuild(&f.x, &f.y);
        self.goal_pose = goal;
        self.prev_dist = start.position().distance(goal.position());
        self.max_steps = 400;
        self.step_count = 0;
        self.last_success = false;
        self.final_observation = None;
        self.observe()
    }

    pub fn policy_action(
        &self,
        model: &crate::nn::MlpModel,
        obs: &[f32; MICRO_OBS_DIM],
    ) -> Option<[f32; 2]> {
        if !self.stage.transit() && self.engine.forklifts.dock_phase[0] != DockPhase::InsertForks {
            return None;
        }
        eval_policy_action(model, obs, || self.expert_action())
    }

    pub fn observe(&self) -> [f32; MICRO_OBS_DIM] {
        self.observation(0, self.goal_pose)
    }

    pub fn partner_goal(&self) -> Option<Pose2D> {
        (self.stage == CurriculumStage::SharedCrossing).then_some(Pose2D::new(
            3.,
            13.,
            std::f32::consts::FRAC_PI_2,
        ))
    }

    pub fn partner_sample(&self) -> Option<([f32; MICRO_OBS_DIM], [f32; 2])> {
        let goal = self.partner_goal()?;
        let spec = &self.engine.world.vehicles[0];
        let pose = self.engine.forklifts.pose(1);
        let target = goal.position();
        let d = pose.position().distance(target);
        let (speed, steer) = crate::pilot::follow_pose_rear_steer(spec, pose, target, 1.35, true);
        let action = if d < 0.08 {
            [0., 0.]
        } else {
            [
                speed.min(d * 1.4) / spec.max_speed_empty_mps,
                steer / spec.max_steer_rad(),
            ]
        };
        Some((self.observation(1, goal), action))
    }

    fn observation(&self, agent: usize, goal: Pose2D) -> [f32; MICRO_OBS_DIM] {
        let mut obs = [0.0f32; MICRO_OBS_DIM];
        let view = SimView {
            world: &self.engine.world,
            forklifts: &self.engine.forklifts,
            slots: &self.engine.slots,
            pallets: &self.engine.pallets,
            spatial: &self.engine.spatial,
            obstacles: &self.engine.obstacle_bodies,
        };
        build_micro_observation(view, agent, goal, self.goal_z, &mut obs);
        obs
    }

    pub fn step_action(&mut self, action: [f32; 2]) -> ([f32; MICRO_OBS_DIM], f32, bool, bool) {
        self.advance(action, true)
    }

    pub fn advance(
        &mut self,
        action: [f32; 2],
        auto_reset: bool,
    ) -> ([f32; MICRO_OBS_DIM], f32, bool, bool) {
        let spec = &self.engine.world.vehicles[0];
        let cmd = ControlCmd {
            target_v_rear: action[0].clamp(-1.0, 1.0) * spec.max_speed_empty_mps,
            target_steer_rad: action[1].clamp(-1.0, 1.0) * spec.max_steer_rad(),
            target_mast_h: self.goal_z,
            target_tilt_deg: 0.0,
            emergency_stop: false,
        };
        let prev_steer = self.engine.forklifts.steer[0];
        if let Some((observation, expert)) = self.partner_sample() {
            let action = self
                .partner
                .as_ref()
                .and_then(|m| eval_policy_action(m, &observation, || expert))
                .unwrap_or(expert);
            let peer = ControlCmd {
                target_v_rear: action[0].clamp(-1., 1.) * spec.max_speed_empty_mps,
                target_steer_rad: action[1].clamp(-1., 1.) * spec.max_steer_rad(),
                target_mast_h: self.goal_z,
                ..Default::default()
            };
            self.engine.step_physics(&[cmd, peer]);
        } else if self.stage == CurriculumStage::YieldCrossing {
            let remaining = 13.0 - self.engine.forklifts.y[1];
            let cross = ControlCmd {
                target_v_rear: (remaining * 1.4).clamp(0., 1.35),
                target_mast_h: 0.15,
                ..Default::default()
            };
            self.engine.step_physics(&[cmd, cross]);
        } else {
            self.engine.step_physics(&[cmd]);
        }
        self.step_count += 1;

        let pose = self.engine.forklifts.pose(0);
        let dist = pose.position().distance(self.goal_pose.position());
        let yaw_err = angle_diff(self.goal_pose.yaw, pose.yaw).abs();
        if self.engine.forklifts.dock_phase[0] == DockPhase::ApproachAlign
            && pose.position().distance(self.approach_point()) < 0.35
            && yaw_err < 0.055
        {
            self.engine.forklifts.dock_phase[0] = DockPhase::InsertForks;
        }
        let collided = self
            .engine
            .forklifts
            .status_flags
            .iter()
            .any(|flags| flags & status_flags::COLLIDED_THIS_TICK != 0);
        let peer_arrived = self.partner_goal().is_none_or(|goal| {
            let f = &self.engine.forklifts;
            let pose = f.pose(1);
            pose.position().distance(goal.position()) < 0.18
                && angle_diff(goal.yaw, pose.yaw).abs() < 0.15
                && f.v_rear[1].abs() < 0.22
        });

        let progress = self.prev_dist - dist;
        self.prev_dist = dist;

        let steer_jerk = (self.engine.forklifts.steer[0] - prev_steer).abs();
        let shield_pen = if self.engine.forklifts.status_flags[0] & status_flags::SHIELD_ACTIVE != 0
        {
            0.25
        } else {
            0.0
        };
        let mut reward = 2.0 * progress - 0.02 - 0.05 * steer_jerk - 0.15 * yaw_err - shield_pen;

        let success = if self.stage.transit() {
            !collided
                && peer_arrived
                && dist < 0.18
                && yaw_err < 0.15
                && self.engine.forklifts.v_rear[0].abs() < 0.22
        } else {
            !collided
                && self.engine.forklifts.v_rear[0].abs() < 0.5
                && self.engine.check_engagement_alignment(
                    0,
                    self.goal_slot,
                    self.engine.world.pallets[0].length_m,
                    self.goal_z,
                )
                && self.engine.try_pick_pallet(0, self.goal_slot) == EngagementOutcome::Success
        };
        let truncated = self.step_count >= self.max_steps && !success && !collided;
        let mut terminated = false;

        if collided {
            reward -= 15.0;
            terminated = true;
        } else if success {
            reward += 25.0;
            terminated = true;
        }

        let mut obs = self.observe();
        self.final_observation = None;
        self.last_success = success;
        if auto_reset && (terminated || truncated) {
            let final_obs = obs;
            obs = self.reset();
            self.final_observation = Some(final_obs);
            self.last_success = success;
        }
        (obs, reward, terminated, truncated)
    }

    fn approach_point(&self) -> Vec2 {
        self.goal_pose.to_world(Vec2::new(
            -(self.engine.world.pallets[0].length_m + 0.45),
            0.0,
        ))
    }

    pub fn expert_action(&self) -> [f32; 2] {
        let spec = &self.engine.world.vehicles[0];
        let f = &self.engine.forklifts;
        let (speed, steer) = if self.stage.transit() {
            if matches!(
                self.stage,
                CurriculumStage::ReverseLoaded | CurriculumStage::Park
            ) {
                crate::pilot::park_in_bay(spec, f.pose(0), self.goal_pose, f.steer[0], false)
            } else {
                let target = if self.stage.crossing() && f.y[1] < 10.6 {
                    Vec2::new(6.6, 8.)
                } else {
                    self.goal_pose.position()
                };
                let distance = f.pose(0).position().distance(target);
                let mut control =
                    crate::pilot::follow_pose_rear_steer(spec, f.pose(0), target, 2.3, true);
                control.0 = control.0.min(distance * 1.3);
                if distance < 0.14 { (0., 0.) } else { control }
            }
        } else if f.dock_phase[0] == DockPhase::ApproachAlign {
            align_for_insertion(
                spec,
                f.pose(0),
                self.goal_pose,
                self.approach_point(),
                f.steer[0],
            )
        } else {
            insert_forks(spec, f.pose(0), self.goal_pose, f.steer[0])
        };
        [
            (speed / spec.max_speed_empty_mps).clamp(-1.0, 1.0),
            (steer / spec.max_steer_rad()).clamp(-1.0, 1.0),
        ]
    }
}

pub struct VecMicroEnv {
    pub arenas: Vec<MicroArena>,
}

impl VecMicroEnv {
    pub fn new(
        num_envs: usize,
        seed: u64,
        stage: CurriculumStage,
        aisle_width_m: f32,
        shield: bool,
    ) -> Result<Self, &'static str> {
        if num_envs == 0 || !aisle_width_m.is_finite() || aisle_width_m <= 0.0 {
            return Err("invalid environment count or aisle width");
        }
        let world = Arc::new(
            compile_layout(&driving_school_spec(aisle_width_m))
                .map_err(|_| "invalid driving school layout")?,
        );
        if !world.validation.is_valid() {
            return Err("unreachable driving school layout");
        }
        let world = arena_world(world, stage);
        let arenas = (0..num_envs)
            .map(|i| MicroArena::new(world.clone(), seed, i as u64, stage, shield))
            .collect();
        Ok(Self { arenas })
    }

    pub fn reset_all(&mut self, obs_out: &mut [f32]) -> Result<(), &'static str> {
        if obs_out.len() != self.arenas.len() * MICRO_OBS_DIM {
            return Err("invalid observation length");
        }
        obs_out
            .par_chunks_mut(MICRO_OBS_DIM)
            .zip(self.arenas.par_iter_mut())
            .for_each(|(slot, arena)| {
                let o = arena.reset();
                slot.copy_from_slice(&o);
            });
        Ok(())
    }

    pub fn step_batch(
        &mut self,
        actions: &[f32],
        obs_out: &mut [f32],
        rewards_out: &mut [f32],
        terminated_out: &mut [u8],
        truncated_out: &mut [u8],
    ) -> Result<(), &'static str> {
        let n = self.arenas.len();
        if actions.len() != n * 2
            || obs_out.len() != n * MICRO_OBS_DIM
            || rewards_out.len() != n
            || terminated_out.len() != n
            || truncated_out.len() != n
        {
            return Err("invalid batch lengths");
        }
        if actions.iter().any(|a| !a.is_finite()) {
            return Err("actions must be finite");
        }

        self.arenas
            .par_iter_mut()
            .zip(actions.par_chunks_exact(2))
            .zip(obs_out.par_chunks_exact_mut(MICRO_OBS_DIM))
            .zip(rewards_out.par_iter_mut())
            .zip(terminated_out.par_iter_mut())
            .zip(truncated_out.par_iter_mut())
            .for_each(
                |(((((arena, act), obs_dst), rew_dst), term_dst), trunc_dst)| {
                    let (o, r, term, trunc) = arena.step_action([act[0], act[1]]);
                    obs_dst.copy_from_slice(&o);
                    *rew_dst = r;
                    *term_dst = u8::from(term);
                    *trunc_dst = u8::from(trunc);
                },
            );
        Ok(())
    }

    pub fn record_bc_dataset(
        &mut self,
        steps_per_env: usize,
    ) -> Result<Vec<BcTransition>, &'static str> {
        let total = steps_per_env
            .checked_mul(self.arenas.len())
            .ok_or("dataset size overflow")?;
        let mut out = Vec::new();
        out.try_reserve_exact(total)
            .map_err(|_| "dataset allocation failed")?;
        if total == 0 {
            return Ok(out);
        }
        let mut episode = Vec::new();
        for arena in &mut self.arenas {
            let end = out.len() + steps_per_env;
            let mut obs = arena.reset();
            let mut failures = 0;
            while out.len() < end {
                episode.clear();
                loop {
                    let action = arena.expert_action();
                    let partner = arena.partner_sample();
                    let (next_obs, reward, term, trunc) = arena.step_action(action);
                    if let Some((obs, action)) = partner {
                        episode.push(BcTransition {
                            obs,
                            action,
                            reward,
                            done: term || trunc,
                        });
                    }
                    episode.push(BcTransition {
                        obs,
                        action,
                        reward,
                        done: term || trunc,
                    });
                    obs = next_obs;
                    if term || trunc {
                        break;
                    }
                }
                if arena.last_success {
                    out.extend_from_slice(&episode[..episode.len().min(end - out.len())]);
                    failures = 0;
                } else {
                    failures += 1;
                    if failures >= 32 {
                        return Err("expert failed 32 consecutive episodes");
                    }
                }
            }
        }
        Ok(out)
    }

    pub fn num_envs(&self) -> usize {
        self.arenas.len()
    }

    pub fn set_stage(&mut self, stage: CurriculumStage) {
        let Some(first) = self.arenas.first() else {
            return;
        };
        let world = arena_world(first.engine.world.clone(), stage);
        for a in &mut self.arenas {
            if !Arc::ptr_eq(&world, &a.engine.world) {
                a.engine = SimEngine::new(world.clone(), a.engine.config);
                a.goal_slot = SlotId::INVALID;
            }
            a.partner = None;
            a.stage = stage;
            a.reset();
        }
    }
}

pub fn collision_kind_code(k: CollisionKind) -> u8 {
    k as u8
}
