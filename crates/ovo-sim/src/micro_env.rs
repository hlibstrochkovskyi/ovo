use crate::collision::{CollisionKind, SimView};
use crate::engine::{SimConfig, SimEngine, ideal_dock_pose};
use crate::kinematics::ControlCmd;
use crate::nn::{MICRO_OBS_DIM, build_micro_observation};
use crate::pilot::follow_pose_rear_steer;
use crate::rng::DeterministicRng;
use crate::state::status_flags;
use ovo_schema::compiler::compile_layout;
use ovo_schema::generator::driving_school_spec;
use ovo_schema::geom::{Pose2D, Vec2, angle_diff, wrap_angle};
use ovo_schema::ids::SlotId;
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
}

impl MicroArena {
    pub fn new(world: Arc<CompiledWorld>, seed: u64, env_id: u64, stage: CurriculumStage, shield: bool) -> Self {
        let mut cfg = SimConfig {
            parallel: false,
            seed,
            trace_capacity: 64,
            ..SimConfig::default()
        };
        cfg.shield.enabled = shield;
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
        };
        arena.reset();
        arena
    }

    pub fn reset(&mut self) -> [f32; MICRO_OBS_DIM] {
        let rack_slots = &self.engine.world.slots.rack_slot_ids;
        let pick_idx = self.rng.range_usize(rack_slots.len());
        let mut slot = rack_slots[pick_idx];
        for _ in 0..8 {
            if self.engine.world.slots.level_index[slot.index()] == 0 {
                break;
            }
            slot = rack_slots[self.rng.range_usize(rack_slots.len())];
        }
        self.goal_slot = slot;
        self.goal_z = self.engine.world.slots.pos_z[slot.index()];
        let spec = &self.engine.world.vehicles[0];
        let p_len = self.engine.world.pallets[0].length_m;
        self.goal_pose = ideal_dock_pose(&self.engine.world, spec, slot, p_len);

        let spawn = match self.stage {
            CurriculumStage::StraightInsertion => {
                let back = self.rng.range_f32(1.0, 2.2);
                let lat = self.rng.range_f32(-0.15, 0.15);
                let p = self.goal_pose.to_world(Vec2::new(-back, lat));
                Pose2D::new(p.x, p.y, wrap_angle(self.goal_pose.yaw + self.rng.range_f32(-0.08, 0.08)))
            }
            CurriculumStage::AngledAlignment => {
                let back = self.rng.range_f32(1.8, 3.2);
                let lat = self.rng.range_f32(-0.7, 0.7);
                let p = self.goal_pose.to_world(Vec2::new(-back, lat));
                Pose2D::new(p.x, p.y, wrap_angle(self.goal_pose.yaw + self.rng.range_f32(-0.45, 0.45)))
            }
            CurriculumStage::RightAngleStacking | CurriculumStage::TightAisleRandom => {
                let approach = self.engine.world.topology.nodes
                    [self.engine.world.slots.approach_node[slot.index()].index()]
                .pos;
                let side = if self.rng.next_f32() < 0.5 { -1.0 } else { 1.0 };
                let x_off = side * self.rng.range_f32(2.2, 4.2);
                let y_off = self.rng.range_f32(-0.35, 0.35);
                let yaw = if side < 0.0 { 0.0 } else { std::f32::consts::PI };
                Pose2D::new(
                    (approach.x + x_off).clamp(2.5, 21.5),
                    approach.y + y_off,
                    wrap_angle(yaw + self.rng.range_f32(-0.15, 0.15)),
                )
            }
        };

        self.engine.forklifts.x[0] = spawn.x;
        self.engine.forklifts.y[0] = spawn.y;
        self.engine.forklifts.yaw[0] = spawn.yaw;
        self.engine.forklifts.v_rear[0] = 0.0;
        self.engine.forklifts.v_front[0] = 0.0;
        self.engine.forklifts.omega[0] = 0.0;
        self.engine.forklifts.steer[0] = 0.0;
        self.engine.forklifts.mast_h[0] = self.goal_z;
        self.engine.forklifts.mast_tilt_deg[0] = 0.0;
        self.engine.forklifts.battery_wh[0] = spec.battery_capacity_wh;
        self.engine.forklifts.status_flags[0] = 0;
        self.engine.forklifts.target_slot[0] = slot;
        self.engine.spatial.rebuild(&self.engine.forklifts.x, &self.engine.forklifts.y);

        self.step_count = 0;
        self.last_success = false;
        self.prev_dist = spawn.position().distance(self.goal_pose.position());
        self.observe()
    }

    pub fn observe(&self) -> [f32; MICRO_OBS_DIM] {
        let mut obs = [0.0f32; MICRO_OBS_DIM];
        let view = SimView {
            world: &self.engine.world,
            forklifts: &self.engine.forklifts,
            slots: &self.engine.slots,
            pallets: &self.engine.pallets,
            spatial: &self.engine.spatial,
        };
        build_micro_observation(view, 0, self.goal_pose, self.goal_z, &mut obs);
        obs
    }

    pub fn step_action(&mut self, action: [f32; 2]) -> ([f32; MICRO_OBS_DIM], f32, bool, bool) {
        let spec = &self.engine.world.vehicles[0];
        let cmd = ControlCmd {
            target_v_rear: action[0].clamp(-1.0, 1.0) * spec.max_speed_empty_mps,
            target_steer_rad: action[1].clamp(-1.0, 1.0) * spec.max_steer_rad(),
            target_mast_h: self.goal_z,
            target_tilt_deg: 0.0,
            emergency_stop: false,
        };
        let prev_steer = self.engine.forklifts.steer[0];
        self.engine.step_physics(&[cmd]);
        self.step_count += 1;

        let pose = self.engine.forklifts.pose(0);
        let dist = pose.position().distance(self.goal_pose.position());
        let yaw_err = angle_diff(self.goal_pose.yaw, pose.yaw).abs();
        let collided = (self.engine.forklifts.status_flags[0] & status_flags::COLLIDED_THIS_TICK) != 0;

        let progress = self.prev_dist - dist;
        self.prev_dist = dist;

        let steer_jerk = (self.engine.forklifts.steer[0] - prev_steer).abs();
        let mut reward = 2.0 * progress - 0.02 - 0.05 * steer_jerk - 0.15 * yaw_err;

        let success = dist < 0.18 && yaw_err < 0.08 && self.engine.forklifts.v_rear[0].abs() < 0.5;
        let truncated = self.step_count >= self.max_steps;
        let mut terminated = false;

        if collided {
            reward -= 15.0;
            terminated = true;
        } else if success {
            reward += 25.0;
            terminated = true;
            self.last_success = true;
        }

        let obs = if terminated || truncated {
            self.reset()
        } else {
            self.observe()
        };
        (obs, reward, terminated, truncated)
    }

    pub fn expert_action(&self) -> [f32; 2] {
        let spec = &self.engine.world.vehicles[0];
        let pose = self.engine.forklifts.pose(0);
        let pre = self.goal_pose.to_world(Vec2::new(-1.2, 0.0));
        let d_goal = pose.position().distance(self.goal_pose.position());
        let target = if d_goal > 1.4 { pre } else { self.goal_pose.position() };
        let (v, s) = follow_pose_rear_steer(spec, pose, target, 1.5, true);
        [
            (v / spec.max_speed_empty_mps).clamp(-1.0, 1.0),
            (s / spec.max_steer_rad()).clamp(-1.0, 1.0),
        ]
    }
}

pub struct VecMicroEnv {
    pub arenas: Vec<MicroArena>,
}

impl VecMicroEnv {
    pub fn new(num_envs: usize, seed: u64, stage: CurriculumStage, aisle_width_m: f32, shield: bool) -> Self {
        let world = Arc::new(compile_layout(&driving_school_spec(aisle_width_m)).unwrap());
        let arenas = (0..num_envs)
            .map(|i| MicroArena::new(world.clone(), seed, i as u64, stage, shield))
            .collect();
        Self { arenas }
    }

    pub fn reset_all(&mut self, obs_out: &mut [f32]) {
        debug_assert_eq!(obs_out.len(), self.arenas.len() * MICRO_OBS_DIM);
        obs_out
            .par_chunks_mut(MICRO_OBS_DIM)
            .zip(self.arenas.par_iter_mut())
            .for_each(|(slot, arena)| {
                let o = arena.reset();
                slot.copy_from_slice(&o);
            });
    }

    pub fn step_batch(
        &mut self,
        actions: &[f32],
        obs_out: &mut [f32],
        rewards_out: &mut [f32],
        terminated_out: &mut [u8],
        truncated_out: &mut [u8],
    ) {
        let n = self.arenas.len();
        debug_assert_eq!(actions.len(), n * 2);
        debug_assert_eq!(obs_out.len(), n * MICRO_OBS_DIM);
        debug_assert_eq!(rewards_out.len(), n);
        debug_assert_eq!(terminated_out.len(), n);
        debug_assert_eq!(truncated_out.len(), n);

        self.arenas
            .par_iter_mut()
            .zip(actions.par_chunks_exact(2))
            .zip(obs_out.par_chunks_exact_mut(MICRO_OBS_DIM))
            .zip(rewards_out.par_iter_mut())
            .zip(terminated_out.par_iter_mut())
            .zip(truncated_out.par_iter_mut())
            .for_each(|(((((arena, act), obs_dst), rew_dst), term_dst), trunc_dst)| {
                let (o, r, term, trunc) = arena.step_action([act[0], act[1]]);
                obs_dst.copy_from_slice(&o);
                *rew_dst = r;
                *term_dst = u8::from(term);
                *trunc_dst = u8::from(trunc);
            });
    }

    pub fn record_bc_dataset(&mut self, steps_per_env: usize) -> Vec<BcTransition> {
        let mut out = Vec::with_capacity(self.arenas.len() * steps_per_env);
        for arena in &mut self.arenas {
            let mut obs = arena.reset();
            for _ in 0..steps_per_env {
                let act = arena.expert_action();
                let (next_obs, rew, term, trunc) = arena.step_action(act);
                out.push(BcTransition {
                    obs,
                    action: act,
                    reward: rew,
                    done: term || trunc,
                });
                obs = next_obs;
            }
        }
        out
    }

    pub fn num_envs(&self) -> usize {
        self.arenas.len()
    }

    pub fn set_stage(&mut self, stage: CurriculumStage) {
        for a in &mut self.arenas {
            a.stage = stage;
        }
    }
}

pub fn collision_kind_code(k: CollisionKind) -> u8 {
    k as u8
}
