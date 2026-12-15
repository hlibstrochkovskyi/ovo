use ovo_schema::geom::{Pose2D, sin_f32, sincos_f32, sqrt_f32, wrap_angle};
use ovo_schema::spec::VehicleSpec;
use serde::{Deserialize, Serialize};

const GRAVITY_MPS2: f32 = 9.81;

#[derive(Clone, Copy, Debug, Default, Serialize, Deserialize)]
pub struct ControlCmd {
    pub target_v_rear: f32,
    pub target_steer_rad: f32,
    pub target_mast_h: f32,
    pub target_tilt_deg: f32,
    pub emergency_stop: bool,
}

impl ControlCmd {
    pub fn is_finite(self) -> bool {
        self.target_v_rear.is_finite()
            && self.target_steer_rad.is_finite()
            && self.target_mast_h.is_finite()
            && self.target_tilt_deg.is_finite()
    }

    pub fn stop(state: KinematicState) -> Self {
        Self {
            target_v_rear: 0.0,
            target_steer_rad: state.steer,
            target_mast_h: state.mast_h,
            target_tilt_deg: state.mast_tilt_deg,
            emergency_stop: true,
        }
    }
}

#[derive(Clone, Copy, Debug, Default)]
pub struct KinematicState {
    pub pose: Pose2D,
    pub v_rear: f32,
    pub v_front: f32,
    pub omega: f32,
    pub steer: f32,
    pub mast_h: f32,
    pub mast_tilt_deg: f32,
    pub battery_wh: f32,
}

#[derive(Clone, Copy, Debug, Default)]
pub struct KinematicStepOut {
    pub next: KinematicState,
    pub distance_traveled_m: f32,
    pub energy_delta_wh: f32,
    pub mast_top_z: f32,
}

#[derive(Clone, Copy, Debug, Default)]
pub struct MastStages {
    pub carriage_local_z: f32,
    pub stage1_z: f32,
    pub stage2_z: f32,
    pub mast_top_z: f32,
}

#[inline]
pub fn compute_mast_stages(spec: &VehicleSpec, mast_h: f32) -> MastStages {
    let h = mast_h.clamp(0.0, spec.max_lift_height_m);
    let free = spec.free_lift_height_m.min(spec.max_lift_height_m);
    if h <= free {
        MastStages {
            carriage_local_z: h,
            stage1_z: 0.0,
            stage2_z: 0.0,
            mast_top_z: spec.collapsed_mast_height_m,
        }
    } else {
        let extra = h - free;
        let stage1 = 0.5 * extra;
        let stage2 = extra;
        MastStages {
            carriage_local_z: free,
            stage1_z: stage1,
            stage2_z: stage2,
            mast_top_z: spec.collapsed_mast_height_m + stage2,
        }
    }
}

#[inline]
pub fn stability_speed_cap(
    spec: &VehicleSpec,
    steer_rad: f32,
    mast_h: f32,
    load_mass_kg: f32,
    reversing: bool,
) -> f32 {
    let loaded = load_mass_kg > 1.0;
    let base_v = if reversing {
        spec.max_reverse_speed_mps
    } else if loaded {
        spec.max_speed_loaded_mps
    } else {
        spec.max_speed_empty_mps
    };

    let elev_v = if mast_h > spec.elevated_threshold_m {
        let excess = (mast_h - spec.elevated_threshold_m)
            / (spec.max_lift_height_m - spec.elevated_threshold_m).max(0.5);
        let factor = (1.0 - 0.5 * excess.clamp(0.0, 1.0)).max(0.45);
        (spec.max_elevated_speed_mps * factor).min(base_v)
    } else {
        base_v
    };

    let load_ratio = (load_mass_kg / spec.max_payload_kg.max(1.0)).clamp(0.0, 1.0);
    let a_lat_max = spec.base_lateral_accel_mps2 / (1.0 + 0.55 * mast_h + 0.35 * load_ratio);
    let sin2d = sin_f32(2.0 * steer_rad.abs().min(std::f32::consts::FRAC_PI_4));
    let lat_v = if sin2d > 1e-4 {
        sqrt_f32((2.0 * spec.wheelbase_m * a_lat_max) / sin2d)
    } else {
        elev_v
    };

    elev_v.min(lat_v)
}

#[inline]
pub fn step_kinematics(
    spec: &VehicleSpec,
    state: KinematicState,
    cmd: ControlCmd,
    load_mass_kg: f32,
    dt: f32,
) -> KinematicStepOut {
    let cmd = if cmd.emergency_stop || !cmd.is_finite() || state.battery_wh <= 0.0 {
        ControlCmd::stop(state)
    } else {
        cmd
    };
    let max_steer = spec.max_steer_rad();
    let target_steer = cmd.target_steer_rad.clamp(-max_steer, max_steer);
    let max_dsteer = spec.max_steer_rate_rad_s * dt;
    let steer = state.steer + (target_steer - state.steer).clamp(-max_dsteer, max_dsteer);

    let desired_v = if cmd.emergency_stop {
        0.0
    } else {
        let cap = stability_speed_cap(
            spec,
            steer,
            state.mast_h,
            load_mass_kg,
            cmd.target_v_rear < 0.0,
        );
        cmd.target_v_rear.clamp(-cap, cap)
    };

    let dv_req = desired_v - state.v_rear;
    let same_dir_accel =
        (state.v_rear >= 0.0 && dv_req > 0.0) || (state.v_rear <= 0.0 && dv_req < 0.0);
    let max_rate = if cmd.emergency_stop {
        spec.max_emergency_decel_mps2
    } else if same_dir_accel {
        spec.max_accel_mps2
    } else {
        spec.max_decel_mps2
    };
    let max_dv = max_rate * dt;
    let v_rear = state.v_rear + dv_req.clamp(-max_dv, max_dv);

    let (sin_d, cos_d) = sincos_f32(steer);
    let v_front = v_rear * cos_d;
    let omega = -(v_rear * sin_d) / spec.wheelbase_m.max(0.2);

    let (dx, dy, dtheta) = integrate_arc(state.pose.yaw, v_front, omega, dt);
    let next_pose = Pose2D::new(
        state.pose.x + dx,
        state.pose.y + dy,
        wrap_angle(state.pose.yaw + dtheta),
    );

    let target_h = cmd.target_mast_h.clamp(0.0, spec.max_lift_height_m);
    let load_ratio = (load_mass_kg / spec.max_payload_kg.max(1.0)).clamp(0.0, 1.0);
    let lift_speed = spec.lift_speed_empty_mps
        + (spec.lift_speed_loaded_mps - spec.lift_speed_empty_mps) * load_ratio;
    let dh_req = target_h - state.mast_h;
    let dh = if dh_req >= 0.0 {
        dh_req.min(lift_speed * dt)
    } else {
        dh_req.max(-spec.lower_speed_mps * dt)
    };
    let mast_h = (state.mast_h + dh).clamp(0.0, spec.max_lift_height_m);

    let max_forward_tilt = if mast_h > spec.elevated_threshold_m {
        0.5f32.min(spec.mast_tilt_max_deg)
    } else {
        spec.mast_tilt_max_deg
    };
    let target_tilt = if cmd.emergency_stop {
        state.mast_tilt_deg
    } else {
        cmd.target_tilt_deg.clamp(
            spec.mast_tilt_min_deg,
            max_forward_tilt.max(spec.mast_tilt_min_deg),
        )
    };
    let max_dtilt = spec.tilt_rate_deg_s * dt;
    let mast_tilt_deg =
        state.mast_tilt_deg + (target_tilt - state.mast_tilt_deg).clamp(-max_dtilt, max_dtilt);

    let m_total = spec.tare_mass_kg + load_mass_kg;
    let a_long = (v_front - state.v_front) / dt.max(1e-4);
    let p_rolling = m_total * GRAVITY_MPS2 * spec.rolling_resistance_coeff * v_front.abs();
    let p_mech = m_total * a_long * v_front;
    let p_traction = if p_mech >= 0.0 {
        (p_mech + p_rolling) / spec.drive_efficiency.max(0.1)
    } else {
        p_rolling / spec.drive_efficiency.max(0.1) + p_mech * spec.regen_efficiency
    };
    let lift_rate = (dh / dt.max(1e-4)).max(0.0);
    let p_hyd = ((spec.carriage_mass_kg + load_mass_kg) * GRAVITY_MPS2 * lift_rate)
        / spec.hydraulic_efficiency.max(0.1);
    let p_total = (spec.idle_power_w + p_traction + p_hyd).max(0.0);
    let energy_used_wh = p_total * dt / 3600.0;
    let battery_wh = (state.battery_wh - energy_used_wh).clamp(0.0, spec.battery_capacity_wh);

    let stages = compute_mast_stages(spec, mast_h);

    KinematicStepOut {
        next: KinematicState {
            pose: next_pose,
            v_rear,
            v_front,
            omega,
            steer,
            mast_h,
            mast_tilt_deg,
            battery_wh,
        },
        distance_traveled_m: v_front.abs() * dt,
        energy_delta_wh: energy_used_wh,
        mast_top_z: stages.mast_top_z,
    }
}

#[inline]
pub fn integrate_arc(yaw: f32, v_front: f32, omega: f32, dt: f32) -> (f32, f32, f32) {
    let dtheta = omega * dt;
    if dtheta.abs() < 1e-6 {
        let (s, c) = sincos_f32(yaw + 0.5 * dtheta);
        let dist = v_front * dt;
        (dist * c, dist * s, dtheta)
    } else {
        let r = v_front / omega;
        let (s0, c0) = sincos_f32(yaw);
        let (s1, c1) = sincos_f32(yaw + dtheta);
        (r * (s1 - s0), r * (c0 - c1), dtheta)
    }
}

#[inline]
pub fn stopping_distance_m(spec: &VehicleSpec, v_rear: f32) -> f32 {
    let v = v_rear.abs();
    (v * v) / (2.0 * spec.max_decel_mps2.max(0.5))
}
