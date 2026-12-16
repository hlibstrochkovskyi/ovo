use crate::collision::{
    CollisionKind, SimView, forklift_front_obb, obstacle_clearance, rack_contact,
};
use crate::kinematics::{ControlCmd, KinematicState, step_kinematics, stopping_distance_m};
use crate::state::DockPhase;
use crate::trace::reason;
use ovo_schema::geom::{Obb2, Vec2};
use ovo_schema::ids::ForkliftId;
use ovo_schema::spec::{PalletSpec, VehicleSpec};
use ovo_schema::world::CompiledWorld;
use serde::{Deserialize, Serialize};

#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
pub struct SafetyShieldConfig {
    pub enabled: bool,
    pub static_margin_m: f32,
    pub docking_margin_m: f32,
    pub dynamic_margin_m: f32,
    pub lookahead_extra_s: f32,
    pub rollout_steps: u8,
}

impl Default for SafetyShieldConfig {
    fn default() -> Self {
        Self {
            enabled: true,
            static_margin_m: 0.08,
            docking_margin_m: 0.02,
            dynamic_margin_m: 0.25,
            lookahead_extra_s: 0.15,
            rollout_steps: 5,
        }
    }
}

#[derive(Clone, Copy, Debug)]
pub struct ShieldOutcome {
    pub safe_cmd: ControlCmd,
    pub intervened: bool,
    pub reason_code: u16,
    pub blocked_by: Option<ForkliftId>,
    pub min_clearance_m: f32,
}

pub fn filter_command(
    cfg: &SafetyShieldConfig,
    view: SimView<'_>,
    agent_idx: usize,
    state: KinematicState,
    proposed: ControlCmd,
    load_mass_kg: f32,
    dt: f32,
) -> ShieldOutcome {
    let world = view.world;
    let forklifts = view.forklifts;
    let pallets = view.pallets;
    let spatial = view.spatial;
    if !proposed.is_finite() {
        return ShieldOutcome {
            safe_cmd: ControlCmd::stop(state),
            intervened: true,
            blocked_by: None,
            reason_code: reason::INVALID_CONTROL,
            min_clearance_m: 0.0,
        };
    }
    if !cfg.enabled || proposed.emergency_stop {
        return ShieldOutcome {
            safe_cmd: proposed,
            intervened: false,
            blocked_by: None,
            reason_code: reason::NONE,
            min_clearance_m: f32::INFINITY,
        };
    }

    let spec = &world.vehicles[forklifts.archetype_idx[agent_idx] as usize];
    let carried_spec = pallets
        .get(forklifts.carried_pallet[agent_idx])
        .map(|r| &world.pallets[r.archetype_idx as usize]);
    let docking = matches!(
        forklifts.dock_phase[agent_idx],
        DockPhase::InsertForks
            | DockPhase::LiftAndTilt
            | DockPhase::DropLowerAndLevel
            | DockPhase::ExtractReverse
            | DockPhase::DropPosition
            | DockPhase::RetractReverse
            | DockPhase::LowerToTravel
    );
    let margin_for = |cmd: &ControlCmd| {
        if docking {
            cfg.docking_margin_m
        } else {
            let speed = state.v_rear.abs().max(cmd.target_v_rear.abs()).min(1.0);
            cfg.docking_margin_m + (cfg.static_margin_m - cfg.docking_margin_m) * speed
        }
    };

    let mut nearby = smallvec::SmallVec::<[(Obb2, Obb2, f32, ForkliftId); 8]>::new();
    let r_query = spec.max_bounding_radius_m(carried_spec)
        + stopping_distance_m(spec, state.v_rear.abs().max(proposed.target_v_rear.abs()))
        + 4.5;
    spatial.query_radius(state.pose.position(), r_query, |other_raw| {
        if other_raw as usize == agent_idx {
            return;
        }
        let oi = other_raw as usize;
        let o_pose = forklifts.pose(oi);
        let o_spec = &world.vehicles[forklifts.archetype_idx[oi] as usize];
        let o_carried = pallets
            .get(forklifts.carried_pallet[oi])
            .map(|r| &world.pallets[r.archetype_idx as usize]);
        nearby.push((
            o_spec.chassis_obb(o_pose),
            forklift_front_obb(o_spec, o_pose, o_carried),
            forklifts.v_rear[oi].abs(),
            ForkliftId::new(other_raw),
        ));
    });

    let target_slot = forklifts.target_slot[agent_idx];
    let rack = |chassis: Obb2, front: Obb2, mast_h: f32, margin: f32| {
        rack_contact(
            world,
            view.slots,
            pallets,
            spec,
            inflate_obb(chassis, margin),
            front,
            mast_h,
            carried_spec,
            target_slot,
        )
        .0 != CollisionKind::None
    };
    let first = evaluate_rollout(
        cfg,
        world,
        spec,
        carried_spec,
        state,
        proposed,
        load_mass_kg,
        dt,
        margin_for(&proposed),
        &nearby,
        view.obstacles,
        &rack,
    );
    let (first_reason, first_clr, blocked_by) = match first {
        Err(blocked) => blocked,
        Ok(clearance) => {
            return ShieldOutcome {
                safe_cmd: proposed,
                intervened: false,
                blocked_by: None,
                reason_code: reason::NONE,
                min_clearance_m: clearance,
            };
        }
    };

    let fallbacks = [
        ControlCmd {
            target_mast_h: state.mast_h,
            ..proposed
        },
        ControlCmd {
            target_v_rear: proposed.target_v_rear * 0.5,
            ..proposed
        },
        ControlCmd {
            target_v_rear: proposed.target_v_rear.clamp(-0.1, 0.1),
            ..proposed
        },
        ControlCmd {
            target_v_rear: proposed.target_v_rear * 0.25,
            target_steer_rad: state.steer * 0.5,
            ..proposed
        },
        ControlCmd {
            target_v_rear: 0.0,
            target_steer_rad: state.steer,
            ..proposed
        },
        ControlCmd {
            target_v_rear: 0.0,
            target_steer_rad: state.steer,
            emergency_stop: true,
            ..proposed
        },
    ];

    for fb in fallbacks {
        if fb.target_v_rear == proposed.target_v_rear
            && fb.target_steer_rad == proposed.target_steer_rad
            && fb.target_mast_h == proposed.target_mast_h
            && fb.emergency_stop == proposed.emergency_stop
        {
            continue;
        }
        if let Ok(clr) = evaluate_rollout(
            cfg,
            world,
            spec,
            carried_spec,
            state,
            fb,
            load_mass_kg,
            dt,
            margin_for(&fb),
            &nearby,
            view.obstacles,
            &rack,
        ) {
            return ShieldOutcome {
                safe_cmd: fb,
                intervened: true,
                reason_code: first_reason,
                blocked_by,
                min_clearance_m: clr,
            };
        }
    }

    ShieldOutcome {
        safe_cmd: fallbacks[5],
        intervened: true,
        reason_code: first_reason,
        blocked_by,
        min_clearance_m: first_clr,
    }
}

#[allow(clippy::too_many_arguments)]
fn evaluate_rollout(
    cfg: &SafetyShieldConfig,
    world: &CompiledWorld,
    spec: &VehicleSpec,
    carried_spec: Option<&PalletSpec>,
    init_state: KinematicState,
    cmd: ControlCmd,
    load_mass_kg: f32,
    dt: f32,
    static_margin: f32,
    nearby: &[(Obb2, Obb2, f32, ForkliftId)],
    obstacles: &[Obb2],
    rack: &dyn Fn(Obb2, Obb2, f32, f32) -> bool,
) -> Result<f32, (u16, f32, Option<ForkliftId>)> {
    let v_max = init_state.v_rear.abs() + spec.max_accel_mps2 * dt;
    let t_stop = (v_max / spec.max_decel_mps2.max(0.5)) + cfg.lookahead_extra_s;
    let steps = (cfg.rollout_steps.max(2) as usize)
        .max(((t_stop / dt.max(0.001)).ceil() as usize).saturating_add(1));

    let mut cur = init_state;
    let mut min_clr = f32::INFINITY;
    let own_speed = init_state.v_rear.abs().max(cmd.target_v_rear.abs());
    let inflated: smallvec::SmallVec<[(Obb2, Obb2); 8]> = nearby
        .iter()
        .map(|&(oc, of, other_speed, _)| {
            let closing = own_speed.max(other_speed).min(1.0);
            let margin =
                cfg.docking_margin_m + (cfg.dynamic_margin_m - cfg.docking_margin_m) * closing;
            (inflate_obb(oc, margin), inflate_obb(of, margin))
        })
        .collect();

    for s in 0..steps {
        let step_cmd = if s == 0 {
            cmd
        } else {
            ControlCmd {
                target_v_rear: 0.0,
                target_steer_rad: cur.steer,
                target_mast_h: cur.mast_h,
                target_tilt_deg: cur.mast_tilt_deg,
                emergency_stop: false,
            }
        };
        let out = step_kinematics(spec, cur, step_cmd, load_mass_kg, dt);
        cur = out.next;

        let chassis = spec.chassis_obb(cur.pose);
        let front = forklift_front_obb(spec, cur.pose, carried_spec);

        let c_clr = world
            .static_clearance_obb(chassis)
            .min(obstacle_clearance(obstacles, chassis));
        let f_clr = world
            .static_clearance_obb(front)
            .min(obstacle_clearance(obstacles, front));
        let step_min = c_clr.min(f_clr);
        if step_min < min_clr {
            min_clr = step_min;
        }
        if c_clr < static_margin {
            let code = if cur.steer.abs() > 0.35 {
                reason::SHIELD_COUNTERWEIGHT_SWING
            } else {
                reason::SHIELD_STATIC_CLEARANCE
            };
            return Err((code, min_clr, None));
        }
        if f_clr < static_margin {
            return Err((reason::SHIELD_STATIC_CLEARANCE, min_clr, None));
        }
        if rack(chassis, front, cur.mast_h, static_margin) {
            return Err((reason::SHIELD_RACK_CONTACT, min_clr, None));
        }

        for (i, &(oc, of)) in inflated.iter().enumerate() {
            if chassis.intersects_obb(oc)
                || chassis.intersects_obb(of)
                || front.intersects_obb(oc)
                || front.intersects_obb(of)
            {
                return Err((reason::SHIELD_DYNAMIC_HEADWAY, 0.0, Some(nearby[i].3)));
            }
        }
        if cur.v_rear == 0.0 || (s > 0 && cur.v_rear.abs() < 1e-5) {
            break;
        }
    }

    Ok(min_clr)
}

#[inline]
pub(crate) fn inflate_obb(obb: Obb2, margin: f32) -> Obb2 {
    Obb2::from_sincos(
        obb.center,
        Vec2::new(obb.half_extents.x + margin, obb.half_extents.y + margin),
        obb.sin,
        obb.cos,
    )
}
