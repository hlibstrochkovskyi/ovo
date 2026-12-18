use ovo_schema::compiler::compile_layout;
use ovo_schema::generator::{MegaWarehouseConfig, driving_school_spec, mega_warehouse_spec};
use ovo_schema::spec::{VelocityClass, WmsCommand};
use ovo_sim::simulation::WarehouseSimulation;
use ovo_sim::state::{PalletLocation, SlotOccupancy};
use ovo_sim::wms::{CommandAck, TaskStatus};
use std::sync::Arc;

#[test]
fn putaway_reaches_every_driving_school_slot_from_the_inbound_dock() {
    let world = Arc::new(compile_layout(&driving_school_spec(4.2)).unwrap());
    assert_eq!(world.slots.rack_slot_ids.len(), 90);
    for &slot in &world.slots.rack_slot_ids {
        let mut sim = WarehouseSimulation::new(world.clone(), Default::default());
        let address = &world.slots.addresses[slot.index()];
        let command = WmsCommand::Putaway {
            command_id: 1,
            sku_id: 87,
            pallet_spec_id: world.pallets[0].id.clone(),
            mass_kg: 500.0,
            velocity_class: VelocityClass::A,
            source_dock_id: "DS-IN".into(),
            target_address: Some(address.clone()),
        };
        assert!(matches!(
            sim.submit_command(&command),
            CommandAck::Accepted(_)
        ));
        for _ in 0..1800 {
            sim.step();
            if sim.wms.completed_putaways == 1 {
                break;
            }
        }
        let engine = &sim.engine;
        assert_eq!(
            sim.wms.completed_putaways,
            1,
            "{address} stalled at {:?} with {:?} interventions in {:?}",
            engine.forklifts.pose(0),
            engine.total_shield_interventions,
            engine.forklifts.dock_phase[0]
        );
        assert_eq!(engine.total_collisions, 0, "{address}");
        assert_eq!(
            engine.slots.occupancy[slot.index()],
            SlotOccupancy::Occupied
        );
        assert_eq!(
            engine.slots.occupancy[world.slots.inbound_slot_ids[0].index()],
            SlotOccupancy::Empty
        );
        assert!(!engine.forklifts.carried_pallet[0].is_valid());
        assert_eq!(engine.pallets.records.len(), 1);
        let pallet = &engine.pallets.records[0];
        assert_eq!(pallet.location, PalletLocation::InSlot);
        assert_eq!(pallet.holder_slot, slot);
        assert!(!pallet.reserved_by_task.is_valid());
        assert_eq!(pallet.id, engine.slots.pallet_id[slot.index()]);
    }
}

#[test]
fn retrieval_retries_a_failed_handoff_and_ships_exactly_once() {
    use ovo_schema::ids::TaskId;
    use ovo_schema::spec::DockKind;
    use ovo_sim::state::DockPhase;
    let mut spec = driving_school_spec(4.2);
    spec.docks[0].kind = DockKind::Outbound;
    let world = Arc::new(compile_layout(&spec).unwrap());
    for &src in &world.slots.rack_slot_ids {
        let mut sim = WarehouseSimulation::new(world.clone(), Default::default());
        let pid = sim
            .engine
            .pallets
            .spawn(0, 7, 500.0, VelocityClass::A, src, 0);
        sim.engine.slots.commit_place(src, pid);
        sim.wms.slot_index.mark_occupied(src, 7);
        let command = WmsCommand::Retrieve {
            command_id: 1,
            sku_id: 7,
            pallet_id: Some(pid),
            target_dock_id: world.docks[0].spec_id.clone(),
            sequence_index: 1,
            deadline_tick: 3600,
        };
        let CommandAck::Accepted(tid) = sim.submit_command(&command) else {
            panic!("retrieval rejected")
        };
        let dst = sim.wms.tasks[tid.index()].target_slot;
        for _ in 0..3600 {
            sim.step();
            if sim.engine.forklifts.dock_phase[0] == DockPhase::RetractReverse {
                break;
            }
        }
        assert_eq!(
            sim.engine.slots.pallet_id[dst.index()],
            pid,
            "{src:?} {:?} {:?}",
            sim.engine.forklifts.pose(0),
            sim.engine.forklifts.dock_phase[0]
        );
        sim.engine.pallets.get_mut(pid).unwrap().reserved_by_task = TaskId::new(100);
        for _ in 0..150 {
            sim.step();
        }
        assert_eq!(sim.wms.completed_orders, 0);
        assert_eq!(sim.wms.active_task_by_forklift[0], tid);
        assert_eq!(sim.engine.slots.pallet_id[dst.index()], pid);
        assert_eq!(sim.engine.forklifts.dock_phase[0], DockPhase::LowerToTravel);
        sim.engine.pallets.get_mut(pid).unwrap().reserved_by_task = tid;
        for _ in 0..50 {
            sim.step();
        }
        assert_eq!(sim.wms.completed_orders, 1);
        assert_eq!(
            sim.engine.pallets.get(pid).unwrap().location,
            PalletLocation::Shipped
        );
        assert!(
            !sim.engine
                .pallets
                .get(pid)
                .unwrap()
                .reserved_by_task
                .is_valid()
        );
        assert_eq!(
            sim.engine.slots.occupancy[dst.index()],
            SlotOccupancy::Empty
        );
        assert!(!sim.engine.slots.reserved_by_task[dst.index()].is_valid());
        assert_eq!(sim.engine.total_collisions, 0);
    }
}

#[test]
fn shared_junction_deliveries_reach_storage() {
    for (fleet, orders, budget) in [
        (4, 3, 4800),
        (16, 2, 4800),
        (8, 6, 12000),
        (8, 9, 20000),
        (16, 12, 20000),
        (12, 24, 20000),
    ] {
        let cfg = MegaWarehouseConfig {
            width_m: 80.0,
            depth_m: 55.0,
            aisle_width_m: 4.1,
            levels: 3,
            forklift_count: fleet,
            inbound_docks: 3,
            outbound_docks: 3,
            charger_count: 6,
            include_pillars: false,
            ..MegaWarehouseConfig::default()
        };
        let world = Arc::new(compile_layout(&mega_warehouse_spec(&cfg)).unwrap());
        let mut sim = WarehouseSimulation::new(world.clone(), Default::default());
        sim.engine.config.parallel = false;
        let capacity = world.slots.inbound_slot_ids.len();
        assert_eq!(capacity, 9);
        let mut accepted = Vec::new();
        for id in 0..orders {
            let c = WmsCommand::Putaway {
                command_id: id as u64 + 1,
                sku_id: id + 1,
                pallet_spec_id: world.pallets[0].id.clone(),
                mass_kg: 500.0,
                velocity_class: VelocityClass::A,
                source_dock_id: format!("IN-{:02}", id % 3),
                target_address: None,
            };
            let ack = sim.submit_command(&c);
            if id as usize >= capacity {
                assert_eq!(ack, CommandAck::RejectedUnavailable);
            } else if let CommandAck::Accepted(tid) = ack {
                accepted.push(tid);
            } else {
                panic!("fleet={fleet} order={id} unexpected acknowledgement {ack:?}");
            }
        }

        for _ in 0..budget {
            sim.step();
        }
        assert_eq!(
            sim.wms.completed_putaways,
            accepted.len() as u64,
            "fleet={fleet} orders={orders}"
        );
        assert_eq!(sim.engine.total_collisions, 0);
        assert_eq!(sim.engine.pallets.records.len(), accepted.len());
        for tid in accepted {
            let task = &sim.wms.tasks[tid.index()];
            assert_eq!(task.status, TaskStatus::Completed);
            assert_eq!(
                sim.engine.slots.pallet_id[task.target_slot.index()],
                task.pallet_id
            );
            assert_eq!(
                sim.engine.pallets.get(task.pallet_id).unwrap().holder_slot,
                task.target_slot
            );
        }

        // Keep simulating after unloading to catch a blocked return through the charger lane.
        if fleet == 8 {
            for (i, &tid) in sim.wms.active_task_by_forklift.iter().enumerate() {
                if tid.is_valid() {
                    assert_ne!(
                        sim.engine.forklifts.status_flags[i]
                            & ovo_sim::state::status_flags::CHARGING,
                        0,
                        "forklift {i} still in transit"
                    );
                    continue;
                }
                let fid = ovo_schema::ids::ForkliftId::new(i as u32);
                let bay = world
                    .parking_bays
                    .iter()
                    .find(|p| sim.wms.parking_reserved_by[p.id.index()] == fid)
                    .unwrap();
                let pose = sim.engine.forklifts.pose(i);
                assert!(pose.position().distance(bay.pose.position()) < 0.1);
                assert!(ovo_schema::geom::angle_diff(pose.yaw, bay.pose.yaw).abs() < 0.1);
                assert_eq!(
                    sim.traffic.occupied_groups(fid),
                    &[world.topology.nodes[bay.approach_node.index()].conflict_group]
                );
            }
        }
    }
}

#[test]
fn single_forklift_serves_narrow_aisle_racks_without_contact() {
    let cfg = MegaWarehouseConfig {
        width_m: 80.0,
        depth_m: 55.0,
        aisle_width_m: 4.1,
        levels: 3,
        forklift_count: 1,
        inbound_docks: 3,
        outbound_docks: 3,
        charger_count: 6,
        include_pillars: false,
        ..MegaWarehouseConfig::default()
    };
    let world = Arc::new(compile_layout(&mega_warehouse_spec(&cfg)).unwrap());
    for &slot in world.slots.rack_slot_ids.iter().step_by(3) {
        let address = &world.slots.addresses[slot.index()];
        let mut sim = WarehouseSimulation::new(world.clone(), Default::default());
        let command = WmsCommand::Putaway {
            command_id: 1,
            sku_id: 1,
            pallet_spec_id: world.pallets[0].id.clone(),
            mass_kg: 500.0,
            velocity_class: VelocityClass::A,
            source_dock_id: "IN-01".into(),
            target_address: Some(address.clone()),
        };
        assert!(matches!(
            sim.submit_command(&command),
            CommandAck::Accepted(_)
        ));
        for _ in 0..6000 {
            sim.step();
            if sim.wms.completed_putaways == 1 {
                break;
            }
        }
        assert_eq!(sim.wms.completed_putaways, 1, "{address}");
        assert_eq!(sim.engine.total_collisions, 0, "{address}");
        assert_ne!(
            sim.engine.slots.pallet_id[slot.index()],
            ovo_schema::ids::PalletId::INVALID,
            "{address}"
        );
    }
}

#[test]
fn dock_ships_in_sequence_at_its_own_rate_and_retries_a_blocked_load() {
    let mut spec = mega_warehouse_spec(&MegaWarehouseConfig {
        width_m: 80.0,
        depth_m: 55.0,
        aisle_width_m: 4.1,
        levels: 3,
        forklift_count: 1,
        inbound_docks: 3,
        outbound_docks: 3,
        charger_count: 6,
        include_pillars: false,
        ..Default::default()
    });
    spec.docks[3].throughput_pallets_per_hr = 12.0;
    let world = Arc::new(compile_layout(&spec).unwrap());
    let mut sim = WarehouseSimulation::new(world.clone(), Default::default());
    let mut tasks = Vec::new();
    for (i, index) in [2, 0, 1].into_iter().enumerate() {
        let src = world.slots.rack_slot_ids[i * 9];
        let pid = sim
            .engine
            .pallets
            .spawn(0, 7, 500.0, VelocityClass::A, src, 0);
        sim.engine.slots.commit_place(src, pid);
        sim.wms.slot_index.mark_occupied(src, 7);
        let CommandAck::Accepted(tid) = sim.submit_command(&WmsCommand::Retrieve {
            command_id: i as u64,
            sku_id: 7,
            pallet_id: Some(pid),
            target_dock_id: "OUT-00".into(),
            sequence_index: index,
            deadline_tick: if i == 0 { 1 } else { 36000 },
        }) else {
            panic!("task rejected")
        };
        tasks.push(tid);
    }
    let head = &sim.outbound_docks()[0];
    assert_eq!(head.next_task, Some(tasks[1]));
    assert_eq!(head.next_sequence, Some(0));
    assert_eq!(head.reserved, 3);
    for _ in 0..12000 {
        if sim.wms.completed_orders == 1 && sim.awaiting_shipment() == 2 {
            break;
        }
        sim.step();
    }
    assert_eq!(sim.wms.completed_orders, 1);
    assert_eq!(sim.awaiting_shipment(), 2);
    let next = sim.wms.tasks[tasks[2].index()];
    assert_eq!(next.status, TaskStatus::AwaitingShipment);
    let before = sim.wms.tasks[tasks[1].index()].completed_tick;
    assert_eq!(sim.outbound_docks()[0].next_service_tick, before + 6000);
    sim.engine
        .pallets
        .get_mut(next.pallet_id)
        .unwrap()
        .reserved_by_task = tasks[0];
    while sim.engine.tick <= before + 6000 {
        sim.step();
    }
    assert!(sim.outbound_docks()[0].blocked);
    assert_eq!(sim.wms.completed_orders, 1);
    assert_eq!(
        sim.engine.slots.pallet_id[next.target_slot.index()],
        next.pallet_id
    );
    sim.engine
        .pallets
        .get_mut(next.pallet_id)
        .unwrap()
        .reserved_by_task = next.id;
    sim.step();
    assert_eq!(sim.wms.completed_orders, 2);
    assert!(!sim.outbound_docks()[0].blocked);
    for _ in 0..6000 {
        sim.step();
    }
    assert_eq!(sim.wms.completed_orders, 3);
    assert_eq!(sim.wms.late_orders, 1);
    assert_eq!(sim.awaiting_shipment(), 0);
    assert_eq!(sim.outbound_docks()[0].reserved, 0);
    assert_eq!(sim.outbound_docks()[0].completed, 3);
    assert_eq!(sim.engine.total_collisions, 0);
}

#[test]
fn pilot_backs_into_every_crowded_mega_parking_and_charging_bay() {
    use ovo_schema::geom::{Pose2D, Vec2, angle_diff};
    use ovo_sim::kinematics::{ControlCmd, KinematicState, step_kinematics};
    use ovo_sim::pilot::follow_corridor;
    use ovo_sim::traffic::RoutePlan;
    let world = compile_layout(&mega_warehouse_spec(&MegaWarehouseConfig::default())).unwrap();
    let spec = &world.vehicles[0];
    let topology = &world.topology;
    let pitch = world.parking_bays[0]
        .pose
        .position()
        .distance(world.parking_bays[1].pose.position());
    assert!(
        pitch < 2.0,
        "mega parking rows should be crowded, got {pitch}"
    );
    let bays = world
        .parking_bays
        .iter()
        .map(|b| (&b.spec_id, b.pose, b.approach_node))
        .chain(
            world
                .chargers
                .iter()
                .map(|c| (&c.spec_id, c.pose, c.approach_node)),
        );
    for (name, pose, bay_node) in bays {
        let lane_edge = topology
            .incoming(bay_node)
            .iter()
            .copied()
            .find(|e| topology.edges[e.index()].to == bay_node)
            .unwrap();
        let lane_node = topology.edges[lane_edge.index()].from;
        let lane = topology.nodes[lane_node.index()].pos;
        for (start, side) in [(1.5f32, 1.0f32), (0.4, -1.0)] {
            let along = Vec2::new(-pose.yaw.sin(), pose.yaw.cos()) * side;
            let mut state = KinematicState {
                pose: Pose2D::new(
                    lane.x - along.x * start,
                    lane.y - along.y * start,
                    along.y.atan2(along.x),
                ),
                battery_wh: spec.battery_capacity_wh,
                ..KinematicState::default()
            };
            let route = RoutePlan {
                nodes: vec![lane_node, bay_node],
                edges: vec![lane_edge],
                arrival_times_s: vec![0.0; 2],
                departure_times_s: vec![0.0; 2],
                base_len: 2,
                cursor: 0,
                target_dock_dwell_s: 0.0,
                total_est_time_s: 0.0,
            };
            let mut reversals = 0;
            let mut last_sign = 0.0f32;
            for _ in 0..2400 {
                let (v, steer) =
                    follow_corridor(&world, spec, state.pose, &route, false, state.steer);
                if v.abs() > 0.05 && v.signum() != last_sign {
                    reversals += 1;
                    last_sign = v.signum();
                }
                let cmd = ControlCmd {
                    target_v_rear: v,
                    target_steer_rad: steer,
                    target_mast_h: 0.15,
                    target_tilt_deg: 0.0,
                    emergency_stop: false,
                };
                state = step_kinematics(spec, state, cmd, 0.0, 0.05).next;
                let err = pose.to_local(state.pose.position());
                if err.norm() < 0.1 && angle_diff(pose.yaw, state.pose.yaw).abs() < 0.1 {
                    break;
                }
            }
            let err = pose.to_local(state.pose.position());
            assert!(
                err.norm() < 0.1 && angle_diff(pose.yaw, state.pose.yaw).abs() < 0.1,
                "{} from {start} m: ended at {err:?} after {reversals} reversals",
                name
            );
            assert!(reversals < 12, "{} dithered {reversals} times", name);
        }
    }
}

#[test]
fn opposite_rack_turnaround_aligns_without_shield_stall() {
    let world = Arc::new(compile_layout(&mega_warehouse_spec(&MegaWarehouseConfig::hub())).unwrap());
    let mut sim = WarehouseSimulation::new(
        world.clone(),
        ovo_sim::engine::SimConfig {
            parallel: false,
            ..Default::default()
        },
    );
    let slot = world
        .slots
        .rack_slot_ids
        .iter()
        .copied()
        .find(|&s| world.slots.level_index[s.index()] == 0 && world.slots.pos_x[s.index()] > 30.0)
        .unwrap();
    let approach = world.topology.nodes[world.slots.approach_node[slot.index()].index()].pos;
    let target_yaw = world.slots.approach_yaw[slot.index()];
    sim.engine.forklifts.x[0] = approach.x;
    sim.engine.forklifts.y[0] = approach.y;
    sim.engine.forklifts.yaw[0] = ovo_schema::geom::wrap_angle(target_yaw + std::f32::consts::PI);
    let pid = sim
        .engine
        .pallets
        .spawn(0, 99, 500.0, VelocityClass::A, slot, 0);
    sim.engine.slots.commit_place(slot, pid);
    sim.wms.slot_index.mark_occupied(slot, 99);
    let CommandAck::Accepted(_) = sim.submit_command(&WmsCommand::Retrieve {
        command_id: 1,
        sku_id: 99,
        pallet_id: Some(pid),
        target_dock_id: "OUT-00".into(),
        sequence_index: 0,
        deadline_tick: 12000,
    }) else {
        panic!("retrieve rejected");
    };
    for _ in 0..8000 {
        sim.step();
        if sim.wms.completed_orders == 1 {
            break;
        }
    }
    assert_eq!(sim.wms.completed_orders, 1);
    assert_eq!(sim.engine.total_collisions, 0);
}

#[test]
fn loaded_opposite_rack_turnaround_completes_without_collision() {
    let world = Arc::new(compile_layout(&mega_warehouse_spec(&MegaWarehouseConfig::hub())).unwrap());
    let mut sim = WarehouseSimulation::new(
        world.clone(),
        ovo_sim::engine::SimConfig {
            parallel: false,
            ..Default::default()
        },
    );
    let slot = world
        .slots
        .rack_slot_ids
        .iter()
        .copied()
        .find(|&s| world.slots.level_index[s.index()] == 0 && world.slots.pos_x[s.index()] > 30.0)
        .unwrap();
    let approach = world.topology.nodes[world.slots.approach_node[slot.index()].index()].pos;
    let target_yaw = world.slots.approach_yaw[slot.index()];
    sim.engine.forklifts.x[0] = approach.x;
    sim.engine.forklifts.y[0] = approach.y;
    sim.engine.forklifts.yaw[0] = ovo_schema::geom::wrap_angle(target_yaw + std::f32::consts::PI);
    let addr = world.slots.addresses[slot.index()].clone();
    let CommandAck::Accepted(tid) = sim.submit_command(&WmsCommand::Putaway {
        command_id: 1,
        sku_id: 77,
        pallet_spec_id: world.pallets[0].id.clone(),
        mass_kg: 500.0,
        velocity_class: VelocityClass::A,
        source_dock_id: "IN-00".into(),
        target_address: Some(addr),
    }) else {
        panic!("putaway rejected");
    };
    let pid = sim.wms.tasks[tid.index()].pallet_id;
    let src_slot = sim.wms.tasks[tid.index()].source_slot;
    let fid = ovo_schema::ids::ForkliftId::new(0);
    assert!(sim.wms.assign_task(fid, tid, 0));
    sim.engine.slots.commit_pick(src_slot);
    if let Some(rec) = sim.engine.pallets.get_mut(pid) {
        rec.location = ovo_sim::state::PalletLocation::Carried;
        rec.holder_slot = ovo_schema::ids::SlotId::INVALID;
        rec.holder_forklift = fid;
    }
    sim.engine.forklifts.carried_pallet[0] = pid;
    sim.wms.tasks[tid.index()].status = ovo_sim::wms::TaskStatus::InTransitLoaded;
    sim.engine.forklifts.target_slot[0] = slot;
    sim.engine.forklifts.dock_phase[0] = ovo_sim::state::DockPhase::ApproachAlign;
    for _ in 0..4000 {
        sim.step();
        if sim.wms.completed_putaways == 1 {
            break;
        }
    }
    assert_eq!(sim.wms.completed_putaways, 1);
    assert_eq!(sim.engine.total_collisions, 0);
}

#[test]
fn perpendicular_offset_rack_approach_pivots_without_shield_stall() {
    let world = Arc::new(compile_layout(&mega_warehouse_spec(&MegaWarehouseConfig::hub())).unwrap());
    let mut sim = WarehouseSimulation::new(
        world.clone(),
        ovo_sim::engine::SimConfig {
            parallel: false,
            ..Default::default()
        },
    );
    let slot = world
        .slots
        .rack_slot_ids
        .iter()
        .copied()
        .find(|&s| world.slots.level_index[s.index()] == 0 && world.slots.pos_x[s.index()] > 30.0)
        .unwrap();
    let approach = world.topology.nodes[world.slots.approach_node[slot.index()].index()].pos;
    let target_yaw = world.slots.approach_yaw[slot.index()];
    sim.engine.forklifts.x[0] = approach.x + 0.85;
    sim.engine.forklifts.y[0] = approach.y;
    sim.engine.forklifts.yaw[0] = target_yaw;
    let addr = world.slots.addresses[slot.index()].clone();
    let CommandAck::Accepted(tid) = sim.submit_command(&WmsCommand::Putaway {
        command_id: 1,
        sku_id: 88,
        pallet_spec_id: world.pallets[0].id.clone(),
        mass_kg: 500.0,
        velocity_class: VelocityClass::A,
        source_dock_id: "IN-00".into(),
        target_address: Some(addr),
    }) else {
        panic!("putaway rejected");
    };
    let pid = sim.wms.tasks[tid.index()].pallet_id;
    let src_slot = sim.wms.tasks[tid.index()].source_slot;
    let fid = ovo_schema::ids::ForkliftId::new(0);
    assert!(sim.wms.assign_task(fid, tid, 0));
    sim.engine.slots.commit_pick(src_slot);
    if let Some(rec) = sim.engine.pallets.get_mut(pid) {
        rec.location = ovo_sim::state::PalletLocation::Carried;
        rec.holder_slot = ovo_schema::ids::SlotId::INVALID;
        rec.holder_forklift = fid;
    }
    sim.engine.forklifts.carried_pallet[0] = pid;
    sim.wms.tasks[tid.index()].status = ovo_sim::wms::TaskStatus::InTransitLoaded;
    sim.engine.forklifts.target_slot[0] = slot;
    sim.engine.forklifts.dock_phase[0] = ovo_sim::state::DockPhase::ApproachAlign;
    for _ in 0..4000 {
        sim.step();
        if sim.wms.completed_putaways == 1 {
            break;
        }
    }
    assert_eq!(sim.wms.completed_putaways, 1);
    assert_eq!(sim.engine.total_collisions, 0);
    assert_eq!(sim.engine.total_shield_interventions, 0);
}
