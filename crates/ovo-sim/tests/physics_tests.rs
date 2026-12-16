use ovo_schema::compiler::compile_layout;
use ovo_schema::generator::{MegaWarehouseConfig, driving_school_spec, mega_warehouse_spec};
use ovo_schema::spec::{PalletSpec, VehicleSpec, VelocityClass, WheelConfig};
use ovo_sim::collision::{
    CollisionKind, CollisionQuery, SimView, cast_virtual_lidar, check_forklift_collision,
};
use ovo_sim::engine::{EngagementOutcome, SimConfig, SimEngine, ideal_dock_pose};
use ovo_sim::kinematics::{ControlCmd, KinematicState, compute_mast_stages, step_kinematics};
use ovo_sim::shield::SafetyShieldConfig;
use ovo_sim::trace::TraceSeverity;
use std::sync::Arc;
use std::time::Instant;

#[test]
fn rear_wheel_steering_sign_and_zero_turn_singularity_free() {
    let mut spec = VehicleSpec::default_counterbalance_electric();
    spec.wheels = WheelConfig::ThreeWheel;
    spec.max_steer_deg = 90.0;
    spec.max_steer_rate_rad_s = 100.0;
    spec.max_accel_mps2 = 100.0;

    let init = KinematicState {
        pose: ovo_schema::geom::Pose2D::new(0.0, 0.0, 0.0),
        battery_wh: spec.battery_capacity_wh,
        ..Default::default()
    };

    let out_turn = step_kinematics(
        &spec,
        init,
        ControlCmd {
            target_v_rear: 2.0,
            target_steer_rad: 0.5,
            target_mast_h: 0.15,
            target_tilt_deg: 0.0,
            emergency_stop: false,
        },
        0.0,
        0.05,
    );
    assert!(out_turn.next.v_front > 0.0);
    assert!(out_turn.next.omega < 0.0);
    assert!(out_turn.next.pose.yaw < 0.0);

    let out_90 = step_kinematics(
        &spec,
        init,
        ControlCmd {
            target_v_rear: 1.5,
            target_steer_rad: std::f32::consts::FRAC_PI_2,
            target_mast_h: 0.15,
            target_tilt_deg: 0.0,
            emergency_stop: false,
        },
        0.0,
        0.05,
    );
    assert!(out_90.next.pose.x.is_finite() && out_90.next.pose.y.is_finite());
    assert!(out_90.next.v_front.abs() < 1e-4);
    assert!(out_90.next.omega < -0.5);
}

#[test]
fn elevated_mast_limits_speed_and_hydraulic_lift_draws_energy() {
    let spec = VehicleSpec::default_counterbalance_electric();
    let low_state = KinematicState {
        mast_h: 0.15,
        battery_wh: spec.battery_capacity_wh,
        ..Default::default()
    };
    let high_state = KinematicState {
        mast_h: 4.5,
        battery_wh: spec.battery_capacity_wh,
        ..Default::default()
    };

    let mut s_low = low_state;
    let mut s_high = high_state;
    let cmd = ControlCmd {
        target_v_rear: 4.0,
        target_steer_rad: 0.0,
        target_mast_h: 4.5,
        target_tilt_deg: 0.0,
        emergency_stop: false,
    };
    for _ in 0..40 {
        s_low = step_kinematics(
            &spec,
            s_low,
            ControlCmd {
                target_mast_h: 0.15,
                ..cmd
            },
            1000.0,
            0.05,
        )
        .next;
        s_high = step_kinematics(&spec, s_high, cmd, 1000.0, 0.05).next;
    }
    assert!(s_low.v_front > 2.5);
    assert!(s_high.v_front <= spec.max_elevated_speed_mps + 0.02);

    let lift_loaded = step_kinematics(
        &spec,
        low_state,
        ControlCmd {
            target_v_rear: 0.0,
            target_steer_rad: 0.0,
            target_mast_h: 5.0,
            target_tilt_deg: 0.0,
            emergency_stop: false,
        },
        1200.0,
        0.05,
    );
    let idle_empty = step_kinematics(
        &spec,
        low_state,
        ControlCmd {
            target_v_rear: 0.0,
            target_steer_rad: 0.0,
            target_mast_h: 0.15,
            target_tilt_deg: 0.0,
            emergency_stop: false,
        },
        0.0,
        0.05,
    );
    assert!(lift_loaded.energy_delta_wh > idle_empty.energy_delta_wh * 10.0);

    let stages_low = compute_mast_stages(&spec, 1.0);
    let stages_high = compute_mast_stages(&spec, 5.0);
    assert_eq!(stages_low.stage2_z, 0.0);
    assert!(stages_high.mast_top_z > spec.collapsed_mast_height_m + 3.0);
}

#[test]
fn safety_shield_prevents_wall_collision_when_enabled() {
    let world = Arc::new(compile_layout(&driving_school_spec(4.2)).unwrap());

    let cfg_on = SimConfig {
        shield: SafetyShieldConfig {
            enabled: true,
            ..Default::default()
        },
        ..Default::default()
    };
    let mut eng_on = SimEngine::new(world.clone(), cfg_on);
    let drive_cmd = [ControlCmd {
        target_v_rear: 4.0,
        target_steer_rad: 0.0,
        target_mast_h: 0.15,
        target_tilt_deg: 0.0,
        emergency_stop: false,
    }];
    for _ in 0..200 {
        eng_on.step_physics(&drive_cmd);
    }
    assert_eq!(eng_on.total_collisions, 0);
    assert!(eng_on.total_shield_interventions > 0);
    assert!(
        eng_on
            .traces
            .count_by_severity(TraceSeverity::ShieldIntervention)
            > 0
    );

    let mut cfg_off = SimConfig::default();
    cfg_off.shield.enabled = false;
    let mut eng_off = SimEngine::new(world, cfg_off);
    for _ in 0..200 {
        eng_off.step_physics(&drive_cmd);
    }
    assert!(eng_off.total_collisions > 0);
}

#[test]
fn pallet_engagement_and_two_layer_bay_collision() {
    let world = Arc::new(compile_layout(&driving_school_spec(4.2)).unwrap());
    let mut eng = SimEngine::new(world.clone(), SimConfig::default());

    let target_slot = world
        .slots
        .rack_slot_ids
        .iter()
        .copied()
        .find(|&sid| {
            world.slots.level_index[sid.index()] == 0 && world.slots.slot_in_bay[sid.index()] == 1
        })
        .unwrap();
    let neighbor_slot = world
        .slots
        .rack_slot_ids
        .iter()
        .copied()
        .find(|&sid| {
            world.slots.bay_id[sid.index()] == world.slots.bay_id[target_slot.index()]
                && world.slots.level_index[sid.index()] == 0
                && world.slots.slot_in_bay[sid.index()] == 0
        })
        .unwrap();

    let p_target = eng
        .pallets
        .spawn(0, 101, 650.0, VelocityClass::A, target_slot, 0);
    eng.slots.commit_place(target_slot, p_target);
    let p_neighbor = eng
        .pallets
        .spawn(0, 102, 700.0, VelocityClass::B, neighbor_slot, 0);
    eng.slots.commit_place(neighbor_slot, p_neighbor);

    let v_spec = &world.vehicles[0];
    let p_spec = PalletSpec::eur_pallet();
    let dock_pose = ideal_dock_pose(&world, v_spec, target_slot, p_spec.length_m);

    eng.forklifts.x[0] = dock_pose.x;
    eng.forklifts.y[0] = dock_pose.y;
    eng.forklifts.yaw[0] = dock_pose.yaw;
    eng.forklifts.mast_h[0] = 0.02;
    eng.forklifts.mast_tilt_deg[0] = 0.0;
    eng.forklifts.target_slot[0] = target_slot;

    let view = SimView {
        world: &world,
        forklifts: &eng.forklifts,
        slots: &eng.slots,
        pallets: &eng.pallets,
        spatial: &eng.spatial,
        obstacles: &eng.obstacle_bodies,
    };

    let clean_check = check_forklift_collision(
        view,
        CollisionQuery {
            agent_idx: 0,
            pose: dock_pose,
            mast_h: 0.02,
            carried_pallet_id: ovo_schema::ids::PalletId::INVALID,
            target_slot,
        },
    );
    assert_eq!(clean_check.kind, CollisionKind::None);

    let shifted_pose =
        ovo_schema::geom::Pose2D::new(dock_pose.x - 0.55, dock_pose.y, dock_pose.yaw);
    let neighbor_hit = check_forklift_collision(
        view,
        CollisionQuery {
            agent_idx: 0,
            pose: shifted_pose,
            mast_h: 0.40,
            carried_pallet_id: ovo_schema::ids::PalletId::INVALID,
            target_slot,
        },
    );
    assert_eq!(neighbor_hit.kind, CollisionKind::NeighborPallet);

    eng.forklifts.x[0] = dock_pose.x + 0.30;
    assert_eq!(
        eng.try_pick_pallet(0, target_slot),
        EngagementOutcome::Misaligned
    );

    eng.forklifts.x[0] = dock_pose.x;
    assert_eq!(
        eng.try_pick_pallet(0, target_slot),
        EngagementOutcome::Success
    );
    assert_eq!(eng.forklifts.carried_pallet[0], p_target);

    let view2 = SimView {
        world: &world,
        forklifts: &eng.forklifts,
        slots: &eng.slots,
        pallets: &eng.pallets,
        spatial: &eng.spatial,
        obstacles: &eng.obstacle_bodies,
    };
    let ranges = cast_virtual_lidar::<32>(view2, 0, 15.0);
    assert!(ranges.iter().all(|&r| (0.0..=15.0).contains(&r)));
    assert!(ranges.iter().any(|&r| r < 6.0));
}

#[test]
fn mega_fleet_parallel_and_sequential_are_bit_identical() {
    let cfg = MegaWarehouseConfig {
        width_m: 140.0,
        depth_m: 90.0,
        aisle_width_m: 4.1,
        levels: 4,
        forklift_count: 200,
        inbound_docks: 8,
        outbound_docks: 8,
        charger_count: 24,
        ..MegaWarehouseConfig::default()
    };
    let world = Arc::new(compile_layout(&mega_warehouse_spec(&cfg)).unwrap());

    let mut eng_seq = SimEngine::new(
        world.clone(),
        SimConfig {
            parallel: false,
            ..SimConfig::default()
        },
    );
    let mut eng_par = SimEngine::new(
        world.clone(),
        SimConfig {
            parallel: true,
            ..SimConfig::default()
        },
    );

    let n = eng_seq.forklifts.len();
    let cmds: Vec<ControlCmd> = (0..n)
        .map(|i| ControlCmd {
            target_v_rear: 2.0 + (i % 5) as f32 * 0.2,
            target_steer_rad: ((i as f32 * 0.37).sin()) * 0.6,
            target_mast_h: 0.15 + (i % 3) as f32 * 0.1,
            target_tilt_deg: -2.0,
            emergency_stop: false,
        })
        .collect();

    let t0 = Instant::now();
    for _ in 0..100 {
        eng_par.step_physics(&cmds);
    }
    let par_ms = t0.elapsed().as_secs_f64() * 1000.0;

    for _ in 0..100 {
        eng_seq.step_physics(&cmds);
    }

    assert_eq!(eng_seq.state_hash(), eng_par.state_hash());
    assert_eq!(
        eng_seq.traces.total_written(),
        eng_par.traces.total_written()
    );
    assert_eq!(
        serde_json::to_vec(&eng_seq.traces.iter_chronological().collect::<Vec<_>>()).unwrap(),
        serde_json::to_vec(&eng_par.traces.iter_chronological().collect::<Vec<_>>()).unwrap()
    );
    eprintln!(
        "200 forklifts x 100 ticks parallel: {:.2} ms ({:.3} ms/tick)",
        par_ms,
        par_ms / 100.0
    );
}

#[test]
fn opposing_moves_cannot_commit_overlapping_forks() {
    use ovo_schema::geom::Pose2D;
    let mut spec = driving_school_spec(4.2);
    spec.fleet[0].count = 2;
    spec.fleet[0].explicit_spawns = vec![
        Pose2D::new(8.0, 8.0, 0.0),
        Pose2D::new(11.25, 8.0, std::f32::consts::PI),
    ];
    let world = Arc::new(compile_layout(&spec).unwrap());
    let mut engine = SimEngine::new(world, SimConfig::default());
    engine.config.shield.enabled = false;
    engine.forklifts.v_rear.fill(3.0);
    engine.forklifts.v_front.fill(3.0);
    let initial = engine.forklifts.x.clone();
    engine.step_physics(
        &[ControlCmd {
            target_v_rear: 3.0,
            ..Default::default()
        }; 2],
    );
    assert_eq!(engine.total_collisions, 2);
    assert_eq!(engine.forklifts.x, initial);
}

#[test]
fn high_steer_cannot_increase_the_speed_limit() {
    use ovo_sim::kinematics::stability_speed_cap;
    let spec = VehicleSpec::default_counterbalance_electric();
    let mut previous = f32::INFINITY;
    for angle in 0..=90 {
        let cap = stability_speed_cap(&spec, (angle as f32).to_radians(), 0.15, 850.0, false);
        assert!(cap <= previous);
        previous = cap;
    }
}

#[test]
fn physics_hash_detects_inventory_and_actuator_divergence() {
    use ovo_schema::ids::TaskId;
    let world = Arc::new(compile_layout(&driving_school_spec(4.2)).unwrap());
    let mut engine = SimEngine::new(world, SimConfig::default());
    let slot = engine.world.slots.rack_slot_ids[0];
    let pid = engine.pallets.spawn(0, 7, 300.0, VelocityClass::A, slot, 0);
    assert!(engine.slots.commit_place(slot, pid));
    let original = engine.state_hash();
    engine.forklifts.mast_tilt_deg[0] += 0.1;
    let tilted = engine.state_hash();
    assert_ne!(original, tilted);
    engine.pallets.records[pid.index()].mass_kg += 1.0;
    let heavier = engine.state_hash();
    assert_ne!(heavier, tilted);
    engine.slots.reserved_by_task[slot.index()] = TaskId::new(42);
    assert_ne!(engine.state_hash(), heavier);
}

#[test]
fn invalid_controls_brake_even_without_the_shield() {
    use ovo_sim::trace::reason;
    let world = Arc::new(compile_layout(&driving_school_spec(4.2)).unwrap());
    for enabled in [false, true] {
        let mut engine = SimEngine::new(world.clone(), SimConfig::default());
        engine.config.shield.enabled = enabled;
        let pose = engine.forklifts.pose(0);
        let cmd = ControlCmd {
            target_v_rear: 2.0,
            target_steer_rad: 0.5,
            target_mast_h: 2.0,
            target_tilt_deg: 4.0,
            emergency_stop: false,
        };
        for bad in [
            ControlCmd {
                target_v_rear: f32::NAN,
                ..cmd
            },
            ControlCmd {
                target_steer_rad: f32::INFINITY,
                ..cmd
            },
            ControlCmd {
                target_mast_h: f32::NAN,
                ..cmd
            },
            ControlCmd {
                target_tilt_deg: f32::NEG_INFINITY,
                ..cmd
            },
        ] {
            engine.step_physics(&[bad]);
            assert_eq!(engine.forklifts.pose(0), pose);
            assert_eq!(engine.forklifts.mast_h[0], 0.15);
            assert_eq!(engine.forklifts.steer[0], 0.0);
            assert_eq!(engine.forklifts.mast_tilt_deg[0], -2.0);
            assert!(engine.forklifts.battery_wh[0].is_finite());
        }
        assert_eq!(
            engine
                .traces
                .iter_chronological()
                .filter(|e| e.reason_code == reason::INVALID_CONTROL)
                .count(),
            4
        );
        engine.step_physics(&[ControlCmd {
            emergency_stop: true,
            ..cmd
        }]);
        assert_eq!(engine.forklifts.mast_h[0], 0.15);
        engine.forklifts.battery_wh[0] = 0.0;
        engine.step_physics(&[cmd]);
        assert_eq!(engine.forklifts.mast_h[0], 0.15);
        assert_eq!(engine.forklifts.mast_tilt_deg[0], -2.0);
        assert_eq!(engine.forklifts.steer[0], 0.0);
    }
}

#[test]
fn shift_idle_drain_balances_the_battery_to_a_milliwatt_hour() {
    let world = Arc::new(compile_layout(&driving_school_spec(4.2)).unwrap());
    let mut engine = SimEngine::new(world, Default::default());
    let start = engine.forklifts.battery_wh[0];
    let cmd = ControlCmd {
        target_mast_h: 0.15,
        target_tilt_deg: -2.0,
        ..Default::default()
    };
    for _ in 0..576000 {
        engine.step_physics(&[cmd]);
    }
    let idle = 8.0 * f64::from(engine.world.vehicles[0].idle_power_w);
    assert!((engine.forklifts.energy_consumed_wh[0] - idle).abs() < 0.001);
    assert!((start - engine.forklifts.battery_wh[0] - idle).abs() < 0.001);
    assert_eq!(engine.forklifts.energy_supplied_wh[0], 0.0);
}

#[test]
fn charging_uses_the_lower_of_station_and_vehicle_power_and_disconnects() {
    use ovo_sim::simulation::WarehouseSimulation;
    use ovo_sim::state::status_flags;
    for (power, rate) in [(3000.0, 12000.0), (15000.0, 6000.0)] {
        let mut layout = driving_school_spec(4.2);
        layout.chargers[0].power_w = power;
        layout.vehicle_catalog[0].charge_rate_w = rate;
        layout.fleet[0].initial_soc_min = Some(0.25);
        layout.fleet[0].initial_soc_max = Some(0.25);
        let world = Arc::new(compile_layout(&layout).unwrap());
        let mut sim = WarehouseSimulation::new(world.clone(), Default::default());
        let start = sim.engine.forklifts.battery_wh[0];
        for _ in 0..3000 {
            sim.step();
            if sim.engine.forklifts.status_flags[0] & status_flags::CHARGING != 0 {
                break;
            }
        }
        assert_eq!(
            sim.engine.forklifts.connected_charger[0],
            world.chargers[0].id
        );
        let before = sim.engine.forklifts.energy_supplied_wh[0];
        for _ in 0..1200 {
            sim.step();
        }
        let fleet = &sim.engine.forklifts;
        let supplied = fleet.energy_supplied_wh[0];
        assert!((supplied - before - f64::from(rate.min(power)) / 60.0).abs() < 1e-4);
        assert!(
            (start + supplied - fleet.energy_consumed_wh[0] - fleet.battery_wh[0]).abs() < 1e-6
        );
        sim.wms.charge_release_soc = fleet.soc(&world, 0);
        sim.step();
        assert!(!sim.engine.forklifts.connected_charger[0].is_valid());
        assert!(!sim.wms.charger_reserved_by[0].is_valid());
        assert_eq!(sim.engine.forklifts.energy_supplied_wh[0], supplied);
        assert_eq!(sim.engine.total_collisions, 0);
    }
}

#[test]
fn shield_trace_identifies_the_truck_that_blocks_a_move() {
    use ovo_schema::geom::Pose2D;
    use ovo_schema::ids::ForkliftId;
    use ovo_sim::trace::reason;
    let mut spec = driving_school_spec(4.2);
    spec.fleet[0].count = 2;
    spec.fleet[0].explicit_spawns = vec![
        Pose2D::new(8.0, 8.0, 0.0),
        Pose2D::new(11.25, 8.0, std::f32::consts::PI),
    ];
    let mut engine = SimEngine::new(
        Arc::new(compile_layout(&spec).unwrap()),
        SimConfig::default(),
    );
    let commands = [
        ControlCmd {
            target_v_rear: 2.0,
            ..Default::default()
        },
        ControlCmd::default(),
    ];
    engine.step_physics(&commands);
    let trace = engine.traces.traces_for_agent(ForkliftId::new(0), 1);
    assert_eq!(trace.len(), 1);
    assert_eq!(trace[0].reason_code, reason::SHIELD_DYNAMIC_HEADWAY);
    assert_eq!(trace[0].chosen_id, 1);
    for _ in 0..80 {
        engine.step_physics(&commands);
    }
    assert_eq!(engine.stopped_by(0), Some(ForkliftId::new(1)));
    assert_eq!(engine.stopped_by(1), None);
    engine.step_physics(&[ControlCmd::default(); 2]);
    assert_eq!(engine.stopped_by(0), None);
    assert_eq!(engine.total_collisions, 0);
}
