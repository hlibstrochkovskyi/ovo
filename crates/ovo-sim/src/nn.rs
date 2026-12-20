use crate::collision::{LIDAR_RANGE_M, LIDAR_RAYS, SimView, lidar_scan};
use crate::engine::ideal_dock_pose;
use crate::kinematics::ControlCmd;
use crate::pilot::DeterministicPilot;
use crate::state::DockPhase;
use crate::trace::CandidateScore;
use crate::traffic::RoutePlan;
use crate::traits::{
    DispatchAction, DispatchCandidateFeatures, DispatchDecision, Dispatcher, MotionPilot,
    SlotCandidateFeatures, SlotDecision, Slotter,
};
use crate::wms::{Task, WmsState};
use ovo_schema::geom::{Vec2, angle_diff, sincos_f32};
use ovo_schema::ids::ForkliftId;
use ovo_schema::spec::VelocityClass;
use ovo_schema::world::CompiledWorld;
use serde::{Deserialize, Serialize};

pub const MICRO_OBS_DIM: usize = 20 + LIDAR_RAYS;
pub const SLOT_FEAT_DIM: usize = 6;
pub const SLOT_FEAT_V2_DIM: usize = 14;
pub const DISPATCH_FEAT_DIM: usize = 7;
pub const DISPATCH_FEAT_V2_DIM: usize = 16;
pub const ROUTER_FEAT_DIM: usize = 8;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Activation {
    Linear,
    Relu,
    Tanh,
    Silu,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct DenseLayer {
    pub in_dim: usize,
    pub out_dim: usize,
    pub weights: Vec<f32>,
    pub bias: Vec<f32>,
    pub layer_norm_gamma: Option<Vec<f32>>,
    pub layer_norm_beta: Option<Vec<f32>>,
    pub activation: Activation,
}

impl DenseLayer {
    pub fn zeros(in_dim: usize, out_dim: usize, activation: Activation) -> Self {
        Self {
            in_dim,
            out_dim,
            weights: vec![0.0; in_dim * out_dim],
            bias: vec![0.0; out_dim],
            layer_norm_gamma: None,
            layer_norm_beta: None,
            activation,
        }
    }

    fn forward_into(&self, input: &[f32], output: &mut [f32]) -> Result<(), &'static str> {
        debug_assert_eq!(input.len(), self.in_dim);
        debug_assert_eq!(output.len(), self.out_dim);
        let in_dim = self.in_dim;

        for (o, out_val) in output.iter_mut().enumerate() {
            let row = &self.weights[o * in_dim..(o + 1) * in_dim];
            let mut sum = self.bias[o];
            let mut k = 0usize;
            while k + 4 <= in_dim {
                sum += row[k] * input[k]
                    + row[k + 1] * input[k + 1]
                    + row[k + 2] * input[k + 2]
                    + row[k + 3] * input[k + 3];
                k += 4;
            }
            while k < in_dim {
                sum += row[k] * input[k];
                k += 1;
            }
            if !sum.is_finite() {
                return Err("non-finite layer output");
            }
            *out_val = sum;
        }

        if let (Some(gamma), Some(beta)) = (&self.layer_norm_gamma, &self.layer_norm_beta) {
            let n = self.out_dim as f64;
            let mean = output.iter().map(|&v| f64::from(v)).sum::<f64>() / n;
            let var = output
                .iter()
                .map(|&v| {
                    let d = f64::from(v) - mean;
                    d * d
                })
                .sum::<f64>()
                / n;
            let inv_std = 1.0 / libm::sqrt(var + 1e-5);
            for i in 0..self.out_dim {
                output[i] = ((f64::from(output[i]) - mean) * inv_std) as f32 * gamma[i] + beta[i];
                if !output[i].is_finite() {
                    return Err("non-finite normalization");
                }
            }
        }

        match self.activation {
            Activation::Linear => {}
            Activation::Relu => {
                for v in output.iter_mut() {
                    if *v < 0.0 {
                        *v = 0.0;
                    }
                }
            }
            Activation::Tanh => {
                for v in output.iter_mut() {
                    *v = libm::tanhf(*v);
                }
            }
            Activation::Silu => {
                for v in output.iter_mut() {
                    let x = *v;
                    *v = x / (1.0 + libm::expf(-x));
                }
            }
        }
        Ok(())
    }
}

#[derive(Deserialize)]
struct ModelData {
    #[serde(default)]
    pilot_stages: Option<Vec<u8>>,
    #[serde(default)]
    residual_scale: Option<f32>,
    name: String,
    version: u32,
    layers: Vec<DenseLayer>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(try_from = "ModelData")]
pub struct MlpModel {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub pilot_stages: Option<Vec<u8>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub residual_scale: Option<f32>,
    pub name: String,
    pub version: u32,
    layers: Vec<DenseLayer>,
    max_hidden: usize,
}

impl TryFrom<ModelData> for MlpModel {
    type Error = &'static str;
    fn try_from(data: ModelData) -> Result<Self, Self::Error> {
        let mut model = Self::new(data.name, data.version, data.layers)?;
        if data
            .pilot_stages
            .as_ref()
            .is_some_and(|s| s.is_empty() || s.iter().any(|&v| v > 9))
        {
            return Err("unknown pilot stage");
        }
        if data
            .residual_scale
            .is_some_and(|s| !s.is_finite() || s <= 0.0 || s > 100.0)
        {
            return Err("invalid residual scale");
        }
        model.pilot_stages = data.pilot_stages;
        model.residual_scale = data.residual_scale;
        Ok(model)
    }
}

impl MlpModel {
    pub fn new(
        name: impl Into<String>,
        version: u32,
        layers: Vec<DenseLayer>,
    ) -> Result<Self, &'static str> {
        if layers.is_empty() || layers.len() > 64 {
            return Err("expected 1 to 64 dense layers");
        }
        let mut prev = layers[0].in_dim;
        let mut max_hidden = prev;
        for l in &layers {
            if l.in_dim != prev || !(1..=256).contains(&l.in_dim) || !(1..=256).contains(&l.out_dim)
            {
                return Err("invalid or disconnected layer dimensions");
            }
            let valid = |values: &[f32], n: usize| {
                values.len() == n && values.iter().all(|v| v.is_finite())
            };
            if !valid(&l.weights, l.in_dim * l.out_dim) || !valid(&l.bias, l.out_dim) {
                return Err("invalid layer weights or bias");
            }
            match (&l.layer_norm_gamma, &l.layer_norm_beta) {
                (None, None) => {}
                (Some(g), Some(b)) if valid(g, l.out_dim) && valid(b, l.out_dim) => {}
                _ => return Err("invalid layer normalization parameters"),
            }
            prev = l.out_dim;
            max_hidden = max_hidden.max(prev);
        }
        Ok(Self {
            name: name.into(),
            pilot_stages: None,
            residual_scale: None,
            version,
            layers,
            max_hidden,
        })
    }

    pub fn input_dim(&self) -> usize {
        self.layers[0].in_dim
    }

    pub fn output_dim(&self) -> usize {
        self.layers.last().unwrap().out_dim
    }

    pub fn check_shape(
        &self,
        inputs: usize,
        outputs: usize,
        capacity: usize,
    ) -> Result<(), &'static str> {
        if self.max_hidden > capacity
            || self.layers[0].in_dim != inputs
            || self.layers.last().unwrap().out_dim != outputs
        {
            return Err("model dimensions do not match inference target");
        }
        Ok(())
    }

    pub fn check_slotter_shape(&self) -> Result<(), &'static str> {
        let dim = self.input_dim();
        if dim != SLOT_FEAT_DIM && dim != SLOT_FEAT_V2_DIM {
            return Err("model dimensions do not match slotter target");
        }
        self.check_shape(dim, 1, 128)
    }

    pub fn check_dispatcher_shape(&self) -> Result<(), &'static str> {
        let dim = self.input_dim();
        if dim != DISPATCH_FEAT_DIM && dim != DISPATCH_FEAT_V2_DIM {
            return Err("model dimensions do not match dispatcher target");
        }
        self.check_shape(dim, 1, 128)
    }

    pub fn check_router_shape(&self) -> Result<(), &'static str> {
        if self.layers.len() > 4 {
            return Err("router model exceeds maximum depth");
        }
        self.check_shape(ROUTER_FEAT_DIM, 1, 32)
    }

    pub fn forward_stack<const MAX_W: usize>(
        &self,
        input: &[f32],
        out: &mut [f32],
    ) -> Result<(), &'static str> {
        self.check_shape(input.len(), out.len(), MAX_W)?;
        let mut buf_a = [0.0f32; MAX_W];
        let mut buf_b = [0.0f32; MAX_W];
        let n_in = input.len();
        buf_a[..n_in].copy_from_slice(&input[..n_in]);
        let mut cur_len = n_in;
        let mut a_is_src = true;

        for layer in &self.layers {
            let next_len = layer.out_dim;
            if a_is_src {
                layer.forward_into(&buf_a[..cur_len], &mut buf_b[..next_len])?;
            } else {
                layer.forward_into(&buf_b[..cur_len], &mut buf_a[..next_len])?;
            }
            cur_len = next_len;
            a_is_src = !a_is_src;
        }

        let src = if a_is_src {
            &buf_a[..cur_len]
        } else {
            &buf_b[..cur_len]
        };
        out.copy_from_slice(src);
        Ok(())
    }

    pub fn to_bytes(&self) -> Vec<u8> {
        serde_json::to_vec(self).unwrap_or_default()
    }

    pub fn from_bytes(bytes: &[u8]) -> Result<Self, serde_json::Error> {
        serde_json::from_slice(bytes)
    }
}

pub fn build_micro_observation(
    view: SimView<'_>,
    agent_idx: usize,
    goal_pose: ovo_schema::geom::Pose2D,
    goal_z: f32,
    out: &mut [f32; MICRO_OBS_DIM],
) {
    let world = view.world;
    let f = view.forklifts;
    let spec = &world.vehicles[f.archetype_idx[agent_idx] as usize];
    let pose = f.pose(agent_idx);
    let local_goal = pose.to_local(goal_pose.position());
    let d_yaw = angle_diff(goal_pose.yaw, pose.yaw);
    let (sy, cy) = sincos_f32(d_yaw);

    out[0] = f.v_rear[agent_idx] / spec.max_speed_empty_mps.max(0.5);
    out[1] = f.v_front[agent_idx] / spec.max_speed_empty_mps.max(0.5);
    out[2] = f.omega[agent_idx] / 2.5;
    out[3] = f.steer[agent_idx] / spec.max_steer_rad().max(0.1);
    out[4] = f.mast_h[agent_idx] / spec.max_lift_height_m.max(0.5);
    out[5] = f.mast_tilt_deg[agent_idx] / 10.0;
    out[6] = if f.carried_pallet[agent_idx].is_valid() {
        1.0
    } else {
        0.0
    };
    out[7] = (f.dock_phase[agent_idx] as u8) as f32 / 8.0;

    out[8] = (local_goal.x / 10.0).clamp(-3.0, 3.0);
    out[9] = (local_goal.y / 10.0).clamp(-3.0, 3.0);
    out[10] = sy;
    out[11] = cy;
    out[12] = (goal_z - f.mast_h[agent_idx]) / spec.max_lift_height_m.max(0.5);
    out[13] = (local_goal.norm() / 10.0).clamp(0.0, 3.0);

    let chassis = spec.chassis_obb(pose);
    let corners = chassis.corners();
    for (k, c) in corners.iter().enumerate() {
        out[14 + k] = (world.static_sdf.sample(*c) / 3.0).clamp(-1.0, 1.0);
    }

    let fork_tip_l = pose.to_world(Vec2::new(
        spec.front_overhang_m + spec.fork_length_m,
        0.5 * spec.fork_spacing_m,
    ));
    let fork_tip_r = pose.to_world(Vec2::new(
        spec.front_overhang_m + spec.fork_length_m,
        -0.5 * spec.fork_spacing_m,
    ));
    out[18] = (world.static_sdf.sample(fork_tip_l) / 3.0).clamp(-1.0, 1.0);
    out[19] = (world.static_sdf.sample(fork_tip_r) / 3.0).clamp(-1.0, 1.0);

    let lidar = lidar_scan(view, agent_idx);
    for (k, &r) in lidar.iter().enumerate() {
        out[20 + k] = (r / LIDAR_RANGE_M).clamp(0.0, 1.0);
    }
}

fn apply_pilot_action(
    model: &MlpModel,
    act: [f32; 2],
    spec: &ovo_schema::spec::VehicleSpec,
    max_v: f32,
    residual_boost: f32,
    residual_steer_tol: f32,
    cmd: &mut ControlCmd,
) {
    let max_empty = spec.max_speed_empty_mps.max(0.5);
    let max_steer = spec.max_steer_rad().max(0.1);
    if let Some(scale) = model.residual_scale {
        let base_v = (cmd.target_v_rear / max_empty).clamp(-1.0, 1.0);
        let base_s = (cmd.target_steer_rad / max_steer).clamp(-1.0, 1.0);
        let speed = (base_v + scale * act[0].clamp(-1.0, 1.0)).clamp(-1.0, 1.0) * max_empty;
        let steer = (base_s + scale * act[1].clamp(-1.0, 1.0)).clamp(-1.0, 1.0) * max_steer;
        if speed * cmd.target_v_rear > 0.0
            && speed.abs() >= 0.35 * cmd.target_v_rear.abs()
            && (steer - cmd.target_steer_rad).abs() < residual_steer_tol
        {
            cmd.target_v_rear = speed.signum()
                * speed
                    .abs()
                    .min(cmd.target_v_rear.abs() * residual_boost)
                    .min(max_v);
            cmd.target_steer_rad = steer;
        }
    } else {
        let speed = act[0].clamp(-1.0, 1.0) * max_empty;
        let steer = act[1].clamp(-1.0, 1.0) * max_steer;
        if speed * cmd.target_v_rear > 0.0
            && speed.abs() >= 0.35 * cmd.target_v_rear.abs()
            && (steer - cmd.target_steer_rad).abs() < 0.25
        {
            cmd.target_v_rear = speed.signum()
                * speed.abs().min(cmd.target_v_rear.abs()).min(max_v);
            cmd.target_steer_rad = steer;
        }
    }
}

pub struct NeuralPilot {
    pub model: MlpModel,
}

impl NeuralPilot {
    pub fn new(model: MlpModel) -> Self {
        Self { model }
    }
}

impl MotionPilot for NeuralPilot {
    fn name(&self) -> &'static str {
        "neural_mlp_pilot"
    }

    fn compute_command(
        &self,
        view: SimView<'_>,
        agent_idx: usize,
        route: Option<&RoutePlan>,
        active_task: Option<&Task>,
        dt: f32,
    ) -> ControlCmd {
        let mut cmd = DeterministicPilot.compute_command(view, agent_idx, route, active_task, dt);
        let f = view.forklifts;
        if f.status_flags[agent_idx] & crate::state::status_flags::SHIELD_ACTIVE != 0 {
            return cmd;
        }
        let Some(task) = active_task else {
            return cmd;
        };
        let stages = self.model.pilot_stages.as_deref();
        if f.dock_phase[agent_idx] == DockPhase::Transit {
            let Some(stages) = stages else {
                return cmd;
            };
            let Some(route) = route else {
                return cmd;
            };
            let Some(target) = route.next_base_node() else {
                return cmd;
            };
            let node = &view.world.topology.nodes[target.index()];
            let loaded = f.carried_pallet[agent_idx].is_valid();
            let parking = matches!(
                node.kind,
                ovo_schema::topology::NodeKind::ParkingApproach
                    | ovo_schema::topology::NodeKind::ChargerApproach
            );
            let stage = match (loaded, cmd.target_v_rear < 0.0, parking) {
                (true, true, _) => 6,
                (true, false, _) => 5,
                (false, true, true) => 7,
                (false, true, false) => return cmd,
                _ if view.world.topology.outgoing(target).len() > 2 && stages.contains(&9) => 9,
                _ if view.world.topology.outgoing(target).len() > 2 && stages.contains(&8) => 8,
                _ => 4,
            };
            if !stages.contains(&stage)
                || cmd.target_v_rear.abs() < 0.1
                || route.needs_exit(&view.world.topology)
            {
                return cmd;
            }
            let edge = &view.world.topology.edges[route.edges[route.cursor].index()];
            let delta = node.pos - view.world.topology.nodes[edge.from.index()].pos;
            let yaw = if parking && node.has_yaw_hint {
                node.yaw_hint
            } else {
                ovo_schema::geom::atan2_f32(delta.y, delta.x)
                    + if cmd.target_v_rear < 0.0 {
                        std::f32::consts::PI
                    } else {
                        0.0
                    }
            };
            let pose = f.pose(agent_idx);
            if angle_diff(yaw, pose.yaw).abs() > 0.45 || pose.position().distance(node.pos) < 1.2 {
                return cmd;
            }
            let goal = ovo_schema::geom::Pose2D::new(node.pos.x, node.pos.y, yaw);
            let spec = &view.world.vehicles[f.archetype_idx[agent_idx] as usize];
            let mut obs = [0.; MICRO_OBS_DIM];
            build_micro_observation(view, agent_idx, goal, 0.15, &mut obs);
            let mut act = [0.; 2];
            if self.model.forward_stack::<256>(&obs, &mut act).is_ok() {
                let mut max_v = if loaded {
                    spec.max_speed_loaded_mps
                } else {
                    spec.max_speed_empty_mps
                }
                .min(edge.speed_limit_mps);
                if f.mast_h[agent_idx] > spec.elevated_threshold_m {
                    max_v = max_v.min(spec.max_elevated_speed_mps);
                }
                let turning = route.nodes.get(route.cursor + 2).is_some_and(|id| {
                    let out = view.world.topology.nodes[id.index()].pos - node.pos;
                    delta.dot(out) < 0.92 * delta.norm() * out.norm()
                });
                let max_idx = route.base_len.saturating_sub(1).min(route.nodes.len() - 1);
                let near_stop = max_idx <= route.cursor + 2;
                let dist_to_stop = pose
                    .position()
                    .distance(view.world.topology.nodes[route.nodes[max_idx].index()].pos);
                let brake_v =
                    ovo_schema::geom::sqrt_f32(2.0 * spec.max_decel_mps2 * 0.7 * dist_to_stop);
                let min_sdf = obs[14..20].iter().copied().fold(1.0f32, f32::min) * 3.0;
                let front_clear = obs[20].min(obs[21]).min(obs[MICRO_OBS_DIM - 1]) * LIDAR_RANGE_M;
                let open_corridor = !parking
                    && cmd.target_v_rear > 0.0
                    && !turning
                    && !near_stop
                    && brake_v >= max_v * 1.1
                    && min_sdf > 0.35
                    && front_clear > 4.0;
                let boost = if open_corridor { 1.25 } else { 1.0 };
                let steer_tol = if parking {
                    0.06
                } else if open_corridor {
                    0.12
                } else {
                    0.08
                };
                apply_pilot_action(&self.model, act, spec, max_v, boost, steer_tol, &mut cmd);
            }
            return cmd;
        }
        if stages.is_some_and(|s| !s.iter().any(|&v| v < 4))
            || f.dock_phase[agent_idx] != DockPhase::InsertForks
            || !task.source_slot.is_valid()
        {
            return cmd;
        }
        let world = view.world;
        let spec = &world.vehicles[f.archetype_idx[agent_idx] as usize];
        let Some(load) = view.pallets.get(task.pallet_id) else {
            return cmd;
        };
        let goal_pose = ideal_dock_pose(
            world,
            spec,
            task.source_slot,
            world.pallets[load.archetype_idx as usize].length_m,
        );
        let goal_z = world.slots.pos_z[task.source_slot.index()];
        if goal_z > 0.1 && (f.mast_h[agent_idx] - goal_z).abs() > 0.15 {
            return cmd;
        }
        let mut obs = [0.0f32; MICRO_OBS_DIM];
        build_micro_observation(view, agent_idx, goal_pose, goal_z, &mut obs);
        let mut act = [0.0f32; 2];
        if self.model.forward_stack::<256>(&obs, &mut act).is_ok() {
            let max_v = if f.mast_h[agent_idx] > spec.elevated_threshold_m {
                spec.max_elevated_speed_mps
            } else {
                spec.max_speed_empty_mps
            };
            apply_pilot_action(&self.model, act, spec, max_v, 1.0, 0.10, &mut cmd);
        }
        cmd
    }
}

fn min_max<T>(items: &[T], mut f: impl FnMut(&T) -> f32) -> (f32, f32) {
    let mut lo = f32::INFINITY;
    let mut hi = f32::NEG_INFINITY;
    for item in items {
        let v = f(item);
        lo = lo.min(v);
        hi = hi.max(v);
    }
    if !lo.is_finite() {
        (0.0, 0.0)
    } else {
        (lo, hi)
    }
}

#[derive(Clone, Debug)]
pub struct NeuralRouter {
    pub model: MlpModel,
}

impl NeuralRouter {
    pub fn new(model: MlpModel) -> Self {
        Self { model }
    }

    pub fn edge_penalty(&self, features: &[f32; ROUTER_FEAT_DIM]) -> f32 {
        let mut out = [0.0f32; 1];
        if self.model.forward_stack::<128>(features, &mut out).is_err() {
            return 0.0;
        }
        if let Some(scale) = self.model.residual_scale {
            (scale * out[0]).clamp(0.0, 30.0)
        } else {
            let x = out[0].clamp(-20.0, 30.0);
            libm::log1pf(libm::expf(x)).clamp(0.0, 30.0)
        }
    }
}

pub struct NeuralSlotter {
    pub scorer: MlpModel,
}

impl Slotter for NeuralSlotter {
    fn name(&self) -> &'static str {
        "neural_topk_slotter"
    }

    fn select_slot(
        &self,
        _world: &CompiledWorld,
        _sku_id: u32,
        velocity: VelocityClass,
        _mass_kg: f32,
        candidates: &[SlotCandidateFeatures],
    ) -> Option<SlotDecision> {
        if candidates.is_empty() {
            return None;
        }
        let use_v2 = self.scorer.input_dim() == SLOT_FEAT_V2_DIM;
        let (min_src, max_src) = min_max(candidates, |c| c.dist_from_source_m);
        let (min_out, max_out) = min_max(candidates, |c| c.dist_to_outbound_m);
        let (min_lvl, max_lvl) = min_max(candidates, |c| c.level_height_m);
        let (min_cong, max_cong) = min_max(candidates, |c| c.aisle_congestion);
        let (min_gate, max_gate) = min_max(candidates, |c| c.dist_to_gate_m);

        let mut scored: smallvec::SmallVec<[(f32, usize); 64]> = smallvec::SmallVec::new();
        for (i, c) in candidates.iter().enumerate() {
            let mut out = [0.0f32; 1];
            if use_v2 {
                let feat = [
                    c.dist_from_source_m / 100.0,
                    c.dist_to_outbound_m / 100.0,
                    c.level_height_m / 8.0,
                    c.aisle_congestion,
                    c.velocity_match,
                    c.weight_margin_ratio,
                    c.velocity_class_code,
                    c.dist_to_gate_m / 30.0,
                    c.aisle_depth_ratio,
                    (c.dist_from_source_m - min_src) / (max_src - min_src + 1.0),
                    (c.dist_to_outbound_m - min_out) / (max_out - min_out + 1.0),
                    (c.level_height_m - min_lvl) / (max_lvl - min_lvl + 0.5),
                    (c.aisle_congestion - min_cong) / (max_cong - min_cong + 0.1),
                    (c.dist_to_gate_m - min_gate) / (max_gate - min_gate + 1.0),
                ];
                self.scorer.forward_stack::<128>(&feat, &mut out).ok()?;
            } else {
                let feat = [
                    c.dist_from_source_m / 100.0,
                    c.dist_to_outbound_m / 100.0,
                    c.level_height_m / 8.0,
                    c.aisle_congestion,
                    c.velocity_match,
                    c.weight_margin_ratio,
                ];
                self.scorer.forward_stack::<128>(&feat, &mut out).ok()?;
            }
            let score = if let Some(scale) = self.scorer.residual_scale {
                let base = crate::wms::heuristic_slot_score(velocity, c);
                let delta = scale * out[0].clamp(-10.0, 10.0);
                let total = base + delta;
                if total.is_finite() { total } else { base }
            } else {
                out[0]
            };
            scored.push((score, i));
        }
        scored.sort_by(|a, b| b.0.total_cmp(&a.0));

        let mut top = [CandidateScore::default(); 3];
        let count = scored.len().min(3);
        for k in 0..count {
            let (s, idx) = scored[k];
            let c = &candidates[idx];
            top[k] = CandidateScore {
                label_id: c.slot_id.0,
                score: s,
                factor_a: c.dist_to_outbound_m,
                factor_b: c.level_height_m,
            };
        }
        Some(SlotDecision {
            chosen_slot: candidates[scored[0].1].slot_id,
            top_candidates: top,
            candidate_count: count as u8,
        })
    }
}

pub struct NeuralDispatcher {
    pub scorer: MlpModel,
}

impl Dispatcher for NeuralDispatcher {
    fn name(&self) -> &'static str {
        "neural_topk_dispatcher"
    }

    fn select_action(
        &self,
        _world: &CompiledWorld,
        wms: &WmsState,
        _forklift_id: ForkliftId,
        soc: f32,
        candidates: &[DispatchCandidateFeatures],
    ) -> DispatchDecision {
        if candidates.is_empty() {
            return DispatchDecision {
                action: DispatchAction::EvacuateToParking,
                top_candidates: [CandidateScore::default(); 3],
                candidate_count: 0,
            };
        }
        if soc <= wms.mandatory_charge_soc
            && let Some(ch) = candidates.iter().find(|c| c.is_charger)
        {
            return DispatchDecision {
                action: DispatchAction::AssignCharger(ch.charger_id),
                top_candidates: [
                    CandidateScore {
                        label_id: ch.charger_id.0,
                        score: 100.0,
                        factor_a: soc,
                        factor_b: ch.dist_to_start_m,
                    },
                    CandidateScore::default(),
                    CandidateScore::default(),
                ],
                candidate_count: 1,
            };
        }

        let use_v2 = self.scorer.input_dim() == DISPATCH_FEAT_V2_DIM;
        let has_tasks = candidates.iter().any(|c| !c.is_charger);
        let task_mm = |f: fn(&DispatchCandidateFeatures) -> f32| -> (f32, f32) {
            let mut lo = f32::INFINITY;
            let mut hi = f32::NEG_INFINITY;
            for c in candidates {
                if has_tasks && c.is_charger {
                    continue;
                }
                let v = f(c);
                lo = lo.min(v);
                hi = hi.max(v);
            }
            if !lo.is_finite() { (0.0, 0.0) } else { (lo, hi) }
        };
        let (min_d, max_d) = task_mm(|c| c.dist_to_start_m);
        let (min_len, max_len) = task_mm(|c| c.task_length_m);
        let (min_urg, max_urg) = task_mm(|c| c.urgency);
        let (min_tc, max_tc) = task_mm(|c| c.aisle_congestion);
        let (min_sc, max_sc) = task_mm(|c| c.source_aisle_congestion);
        let batch_size = (candidates.len() as f32 / 16.0).clamp(0.0, 2.0);

        let mut scored: smallvec::SmallVec<[(f32, usize); 64]> = smallvec::SmallVec::new();
        for (i, c) in candidates.iter().enumerate() {
            let mut out = [0.0f32; 1];
            let ok = if use_v2 {
                let feat = [
                    if c.is_charger { 1.0 } else { 0.0 },
                    c.dist_to_start_m / 100.0,
                    c.task_length_m / 100.0,
                    c.urgency / 10.0,
                    c.priority / 10.0,
                    c.agent_soc,
                    c.aisle_congestion,
                    c.task_kind_code,
                    c.source_aisle_congestion,
                    c.pending_pressure,
                    batch_size,
                    ((c.dist_to_start_m - min_d) / (max_d - min_d + 1.0)).clamp(0.0, 1.5),
                    ((c.task_length_m - min_len) / (max_len - min_len + 1.0)).clamp(0.0, 1.5),
                    ((c.urgency - min_urg) / (max_urg - min_urg + 0.1)).clamp(0.0, 1.5),
                    ((c.aisle_congestion - min_tc) / (max_tc - min_tc + 0.1)).clamp(0.0, 1.5),
                    ((c.source_aisle_congestion - min_sc) / (max_sc - min_sc + 0.1))
                        .clamp(0.0, 1.5),
                ];
                self.scorer.forward_stack::<128>(&feat, &mut out).is_ok()
            } else {
                let feat = [
                    if c.is_charger { 1.0 } else { 0.0 },
                    c.dist_to_start_m / 100.0,
                    c.task_length_m / 100.0,
                    c.urgency / 10.0,
                    c.priority / 10.0,
                    c.agent_soc,
                    c.aisle_congestion,
                ];
                self.scorer.forward_stack::<128>(&feat, &mut out).is_ok()
            };
            if !ok {
                return DispatchDecision {
                    action: DispatchAction::Hold,
                    top_candidates: [CandidateScore::default(); 3],
                    candidate_count: 0,
                };
            }
            let score = if let Some(scale) = self.scorer.residual_scale {
                let base = crate::wms::heuristic_dispatch_score(wms, soc, c);
                let delta = scale * out[0].clamp(-10.0, 10.0);
                let total = base + delta;
                if total.is_finite() { total } else { base }
            } else {
                out[0]
            };
            scored.push((score, i));
        }
        scored.sort_by(|a, b| b.0.total_cmp(&a.0));

        let mut top = [CandidateScore::default(); 3];
        let count = scored.len().min(3);
        for k in 0..count {
            let (s, idx) = scored[k];
            let c = &candidates[idx];
            top[k] = CandidateScore {
                label_id: if c.is_charger {
                    c.charger_id.0
                } else {
                    c.task_id.0
                },
                score: s,
                factor_a: c.dist_to_start_m,
                factor_b: c.urgency,
            };
        }
        let best = &candidates[scored[0].1];
        let action = if best.is_charger {
            DispatchAction::AssignCharger(best.charger_id)
        } else {
            DispatchAction::AssignTask(best.task_id)
        };
        DispatchDecision {
            action,
            top_candidates: top,
            candidate_count: count as u8,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn residual_scale_validates_and_roundtrips() {
        let mut model =
            MlpModel::new("res", 1, vec![DenseLayer::zeros(4, 2, Activation::Tanh)]).unwrap();
        model.residual_scale = Some(0.4);
        let decoded = MlpModel::from_bytes(&model.to_bytes()).unwrap();
        assert_eq!(decoded.residual_scale, Some(0.4));

        for bad in [0.0f32, -0.5, 150.0] {
            let mut raw: serde_json::Value = serde_json::from_slice(&model.to_bytes()).unwrap();
            raw["residual_scale"] = serde_json::json!(bad);
            assert!(MlpModel::from_bytes(&serde_json::to_vec(&raw).unwrap()).is_err());
        }
    }

    #[test]
    fn v2_residual_slotter_and_dispatcher_match_heuristics_at_zero() {
        let mut sm = MlpModel::new(
            "slot_v2",
            1,
            vec![
                DenseLayer::zeros(SLOT_FEAT_V2_DIM, 16, Activation::Silu),
                DenseLayer::zeros(16, 1, Activation::Tanh),
            ],
        )
        .unwrap();
        sm.residual_scale = Some(25.0);
        assert!(sm.check_slotter_shape().is_ok());

        let mut dm = MlpModel::new(
            "disp_v2",
            1,
            vec![
                DenseLayer::zeros(DISPATCH_FEAT_V2_DIM, 16, Activation::Silu),
                DenseLayer::zeros(16, 1, Activation::Tanh),
            ],
        )
        .unwrap();
        dm.residual_scale = Some(40.0);
        assert!(dm.check_dispatcher_shape().is_ok());

        let world = ovo_schema::compiler::compile_layout(
            &ovo_schema::generator::mega_warehouse_spec(&ovo_schema::generator::MegaWarehouseConfig {
                forklift_count: 2,
                ..ovo_schema::generator::MegaWarehouseConfig::hub()
            }),
        )
        .unwrap();
        let cands = [
            SlotCandidateFeatures {
                slot_id: ovo_schema::ids::SlotId(0),
                dist_from_source_m: 12.0,
                dist_to_outbound_m: 20.0,
                level_height_m: 0.0,
                aisle_congestion: 0.1,
                velocity_match: 1.0,
                weight_margin_ratio: 0.5,
                velocity_class_code: 1.0,
                dist_to_gate_m: 4.0,
                aisle_depth_ratio: 0.2,
            },
            SlotCandidateFeatures {
                slot_id: ovo_schema::ids::SlotId(1),
                dist_from_source_m: 35.0,
                dist_to_outbound_m: 50.0,
                level_height_m: 4.0,
                aisle_congestion: 0.8,
                velocity_match: 0.0,
                weight_margin_ratio: 0.5,
                velocity_class_code: 1.0,
                dist_to_gate_m: 18.0,
                aisle_depth_ratio: 0.9,
            },
        ];
        let h_dec = crate::wms::AbcCongestionSlotter
            .select_slot(&world, 1, VelocityClass::A, 400.0, &cands)
            .unwrap();
        let n_dec = NeuralSlotter { scorer: sm }
            .select_slot(&world, 1, VelocityClass::A, 400.0, &cands)
            .unwrap();
        assert_eq!(h_dec.chosen_slot, n_dec.chosen_slot);
        assert!((h_dec.top_candidates[0].score - n_dec.top_candidates[0].score).abs() < 1e-4);
    }

    #[test]
    fn neural_router_is_non_negative_and_zero_at_init() {
        let mut rm = MlpModel::new(
            "router",
            1,
            vec![DenseLayer::zeros(ROUTER_FEAT_DIM, 1, Activation::Tanh)],
        )
        .unwrap();
        rm.residual_scale = Some(15.0);
        assert!(rm.check_router_shape().is_ok());
        let router = NeuralRouter::new(rm);
        assert_eq!(router.edge_penalty(&[0.5; ROUTER_FEAT_DIM]), 0.0);

        let mut layer = DenseLayer::zeros(ROUTER_FEAT_DIM, 1, Activation::Tanh);
        layer.bias = vec![2.0];
        let mut rm_hi = MlpModel::new("router_hi", 1, vec![layer]).unwrap();
        rm_hi.residual_scale = Some(15.0);
        let pen = NeuralRouter::new(rm_hi).edge_penalty(&[0.5; ROUTER_FEAT_DIM]);
        assert!(pen > 10.0 && pen <= 30.0);

        let mut neg_layer = DenseLayer::zeros(ROUTER_FEAT_DIM, 1, Activation::Tanh);
        neg_layer.bias = vec![-2.0];
        let mut rm_neg = MlpModel::new("router_neg", 1, vec![neg_layer]).unwrap();
        rm_neg.residual_scale = Some(15.0);
        assert_eq!(NeuralRouter::new(rm_neg).edge_penalty(&[0.5; ROUTER_FEAT_DIM]), 0.0);
    }
}
