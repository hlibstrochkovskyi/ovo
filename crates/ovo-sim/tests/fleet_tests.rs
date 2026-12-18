use ovo_schema::compiler::compile_layout;
use ovo_schema::generator::{MegaWarehouseConfig, driving_school_spec, mega_warehouse_spec};
use ovo_schema::geom::Pose2D;
use ovo_schema::ids::ForkliftId;
use ovo_schema::spec::{VelocityClass, WmsCommand};
use ovo_sim::engine::SimConfig;
use ovo_sim::pilot::{DeterministicPilot, local_hybrid_astar};
use ovo_sim::simulation::WarehouseSimulation;
use ovo_sim::surrogate::SurrogateEngine;
use ovo_sim::traffic::TrafficCoordinator;
use ovo_sim::wms::{AbcCongestionSlotter, CommandAck, HeuristicDispatcher};
use std::sync::Arc;
use std::time::Instant;

#[test]
fn sipp_aisle_split_point_allows_opposite_end_entry() {
    let cfg = MegaWarehouseConfig {
        width_m: 90.0,
        depth_m: 60.0,
        aisle_width_m: 4.1,
        levels: 3,
        forklift_count: 10,
        inbound_docks: 2,
        outbound_docks: 2,
        charger_count: 4,
        include_pillars: false,
        ..MegaWarehouseConfig::default()
    };
    let world = Arc::new(compile_layout(&mega_warehouse_spec(&cfg)).unwrap());
    let mut coord = TrafficCoordinator::from_world(&world);

    let aisle = world
        .topology
        .aisles
        .iter()
        .find(|a| a.is_open_both_ends && a.bay_nodes.len() >= 6)
        .unwrap();
    let bay_low = aisle.bay_nodes[1];
    let bay_high = aisle.bay_nodes[aisle.bay_nodes.len() - 2];

    let p1 = coord
        .plan_sipp_route(
            &world,
            ForkliftId::new(0),
            aisle.gate_south,
            bay_low,
            0.0,
            3.0,
            15.0,
        )
        .unwrap();
    let p2 = coord
        .plan_sipp_route(
            &world,
            ForkliftId::new(1),
            aisle.gate_north,
            bay_high,
            0.0,
            3.0,
            15.0,
        )
        .unwrap();

    assert!(
        p2.arrival_times_s.last().copied().unwrap() < 15.0,
        "opposite-end entry should not wait 15s for bay_low dwell: {:?}",
        p2.arrival_times_s
    );
    assert!(!p1.nodes.is_empty());
}

#[test]
fn deadlock_cycle_detector_breaks_circular_wait() {
    let world = Arc::new(compile_layout(&driving_school_spec(4.2)).unwrap());
    let mut coord = TrafficCoordinator::from_world(&world);
    coord.waiting_on = vec![ForkliftId::new(1), ForkliftId::new(2), ForkliftId::new(0)];
    coord.routes = vec![None, None, None];

    let victims = coord.detect_and_break_deadlocks(&world);
    assert_eq!(victims.len(), 1);
    assert_eq!(coord.deadlocks_broken, 1);
}

#[test]
fn deadlock_victim_keeps_its_route_origin_until_evasion() {
    let mut spec = driving_school_spec(4.2);
    spec.fleet[0].count = 3;
    let world = compile_layout(&spec).unwrap();
    let mut coord = TrafficCoordinator::from_world(&world);
    let starts: Vec<_> = world
        .fleet_spawns
        .iter()
        .map(|spawn| {
            world
                .topology
                .nearest_node(spawn.spawn_pose.position())
                .unwrap()
        })
        .collect();
    for (i, &start) in starts.iter().enumerate() {
        let agent = ForkliftId::new(i as u32);
        coord.routes[i] = coord.plan_sipp_route(&world, agent, start, start, 0.0, 2.0, 0.0);
        coord.waiting_on[i] = ForkliftId::new(((i + 1) % starts.len()) as u32);
    }

    let victims = coord.detect_and_break_deadlocks(&world);
    assert_eq!(victims.len(), 1);
    let victim = victims[0];
    assert!(coord.routes[victim.index()].is_none());
    assert_eq!(
        coord.take_evade_origin(victim),
        Some(starts[victim.index()])
    );
    assert_eq!(coord.take_evade_origin(victim), None);
    assert!(coord.detect_and_break_deadlocks(&world).is_empty());
}

#[test]
fn local_hybrid_astar_plans_rear_steer_90_deg_approach() {
    let world = Arc::new(compile_layout(&driving_school_spec(4.2)).unwrap());
    let spec = &world.vehicles[0];
    let start = Pose2D::new(7.5, 8.0, 0.0);
    let goal = Pose2D::new(11.75, 7.6, -std::f32::consts::FRAC_PI_2);

    let path = local_hybrid_astar(&world, spec, None, start, goal, 3000);
    assert!(path.is_some(), "expected feasible rear-steer path");
    let pts = path.unwrap();
    assert!(pts.len() >= 2);
}

#[test]
fn full_simulation_explicit_commands_and_hot_swap() {
    let cfg = MegaWarehouseConfig {
        width_m: 80.0,
        depth_m: 55.0,
        aisle_width_m: 4.1,
        levels: 3,
        forklift_count: 16,
        inbound_docks: 3,
        outbound_docks: 3,
        charger_count: 6,
        include_pillars: false,
        ..MegaWarehouseConfig::default()
    };
    let world = Arc::new(compile_layout(&mega_warehouse_spec(&cfg)).unwrap());
    let mut sim = WarehouseSimulation::new(world.clone(), SimConfig::default());

    let explicit_addr = world.slots.addresses[world.slots.rack_slot_ids[0].index()].clone();
    let ack1 = sim.submit_command(&WmsCommand::Putaway {
        command_id: 1,
        sku_id: 1422394145,
        pallet_spec_id: world.pallets[0].id.clone(),
        mass_kg: 720.0,
        velocity_class: VelocityClass::A,
        source_dock_id: "IN-00".to_string(),
        target_address: Some(explicit_addr.clone()),
    });
    assert!(matches!(ack1, CommandAck::Accepted(_)));

    let ack_dup = sim.submit_command(&WmsCommand::Putaway {
        command_id: 2,
        sku_id: 999,
        pallet_spec_id: world.pallets[0].id.clone(),
        mass_kg: 500.0,
        velocity_class: VelocityClass::B,
        source_dock_id: "IN-01".to_string(),
        target_address: Some(explicit_addr),
    });
    assert_eq!(ack_dup, CommandAck::QueuedPendingVacancy);

    let ack_auto = sim.submit_command(&WmsCommand::Putaway {
        command_id: 3,
        sku_id: 555,
        pallet_spec_id: world.pallets[0].id.clone(),
        mass_kg: 600.0,
        velocity_class: VelocityClass::B,
        source_dock_id: "IN-02".to_string(),
        target_address: None,
    });
    assert!(matches!(ack_auto, CommandAck::Accepted(_)));

    for _ in 0..50 {
        sim.step();
    }
    sim.swap_dispatcher(Box::new(HeuristicDispatcher));
    sim.swap_slotter(Box::new(AbcCongestionSlotter));
    sim.swap_pilot(Box::new(DeterministicPilot));
    for _ in 0..250 {
        sim.step();
    }

    assert_eq!(sim.engine.tick, 300);
    let odo: f32 = sim.engine.forklifts.odometer_empty_m.iter().sum();
    eprintln!(
        "full_sim: odo={:.2}m collisions={} shields={} tasks_active={}",
        odo,
        sim.engine.total_collisions,
        sim.engine.total_shield_interventions,
        sim.wms
            .active_task_by_forklift
            .iter()
            .filter(|t| t.is_valid())
            .count()
    );
    assert_eq!(sim.engine.total_collisions, 0);
    assert!(
        sim.engine.forklifts.odometer_empty_m[..2]
            .iter()
            .all(|d| *d > 1.0)
    );
    assert!(odo > 5.0);
}

#[test]
fn mode_b_surrogate_runs_8_hour_mega_shift_fast() {
    let cfg = MegaWarehouseConfig {
        width_m: 190.0,
        depth_m: 120.0,
        aisle_width_m: 4.1,
        levels: 5,
        forklift_count: 180,
        inbound_docks: 10,
        outbound_docks: 10,
        charger_count: 36,
        include_pillars: true,
        sdf_resolution_m: 0.20,
        ..MegaWarehouseConfig::default()
    };
    let world = Arc::new(compile_layout(&mega_warehouse_spec(&cfg)).unwrap());
    let mut sur = SurrogateEngine::new(world, 12345, 0.45, 500);
    let disp = HeuristicDispatcher;
    let slot = AbcCongestionSlotter;

    let t0 = Instant::now();
    let metrics = sur.run_shift(8.0 * 3600.0, 2400.0, 500, &disp, &slot);
    let ms = t0.elapsed().as_secs_f64() * 1000.0;

    eprintln!(
        "Mode B 8h mega-shift (180 bots): {:.1} ms | orders={} putaways={} charges={} events={} avg_lift={:.2}m",
        ms,
        metrics.completed_orders,
        metrics.completed_putaways,
        metrics.total_charge_sessions,
        metrics.total_events_processed,
        metrics.avg_lift_height_m
    );
    eprintln!(
        "Mode B arrivals={} rejected={} route_failures={} transfer_failures={}",
        metrics.demand_arrivals,
        metrics.rejected_arrivals,
        metrics.route_failures,
        metrics.transfer_failures
    );
    for inbound in [true, false] {
        let docks: Vec<_> = metrics
            .docks
            .iter()
            .filter(|d| d.inbound == inbound)
            .collect();
        eprintln!(
            "inbound={inbound} arrivals={} admitted={} completed={} waiting={} queue_full={} unavailable={} invalid={}",
            docks.iter().map(|d| d.arrivals).sum::<u64>(),
            docks.iter().map(|d| d.admitted).sum::<u64>(),
            docks.iter().map(|d| d.completed).sum::<u64>(),
            docks.iter().map(|d| d.waiting).sum::<usize>(),
            docks.iter().map(|d| d.queue_full).sum::<u64>(),
            docks.iter().map(|d| d.unavailable).sum::<u64>(),
            docks.iter().map(|d| d.invalid).sum::<u64>()
        );
        for d in docks {
            assert_eq!(d.arrivals, d.admitted + d.waiting as u64 + d.rejected());
            assert!(d.completed <= 45 * 8);
            assert!(d.peak_waiting <= sur.dock_queue_capacity());
        }
    }
    assert_eq!(metrics.demand_arrivals, 19_200);
    assert_eq!(
        metrics.demand_arrivals,
        metrics.rejected_arrivals
            + metrics.waiting_arrivals
            + metrics.in_progress
            + metrics.completed_orders
            + metrics.completed_putaways
    );
    assert_eq!(metrics.transfer_failures, 0);
    assert!(metrics.completed_orders + metrics.completed_putaways > 2000);
    assert_eq!(
        metrics.demand_arrivals - metrics.rejected_arrivals - metrics.waiting_arrivals,
        metrics.completed_orders
            + metrics.completed_putaways
            + sur
                .wms
                .tasks
                .iter()
                .filter(
                    |t| t.pallet_id.is_valid() && t.status != ovo_sim::wms::TaskStatus::Completed
                )
                .count() as u64
    );
    assert!(
        sur.traffic
            .group_active_lock
            .iter()
            .all(|holder| !holder.is_valid())
    );
}

#[test]
fn rejected_putaways_are_atomic_and_queued_orders_retry_after_vacancy() {
    use ovo_schema::ids::PalletId;
    let world = Arc::new(compile_layout(&driving_school_spec(4.2)).unwrap());
    let mut sim = WarehouseSimulation::new(world.clone(), SimConfig::default());
    let target = world.slots.rack_slot_ids[0];
    let put = |slot: ovo_schema::ids::SlotId, mass, spec: &str| WmsCommand::Putaway {
        command_id: 1,
        sku_id: 87,
        pallet_spec_id: spec.to_string(),
        mass_kg: mass,
        velocity_class: VelocityClass::A,
        source_dock_id: "DS-IN".into(),
        target_address: Some(world.slots.addresses[slot.index()].clone()),
    };
    let default = world.pallets[0].id.as_str();
    assert_eq!(
        sim.submit_command(&put(world.slots.inbound_slot_ids[0], 100.0, default)),
        CommandAck::RejectedInvalidAddress
    );
    for command in [
        put(target, -1.0, default),
        put(target, f32::NAN, default),
        put(target, 500.0, "unknown"),
    ] {
        assert_eq!(sim.submit_command(&command), CommandAck::RejectedOutOfSpec);
    }
    assert!(sim.engine.pallets.records.is_empty());
    assert!(sim.wms.tasks.is_empty());
    assert!(
        sim.engine
            .slots
            .pallet_id
            .iter()
            .all(|&p| p == PalletId::INVALID)
    );
    let existing = sim
        .engine
        .pallets
        .spawn(0, 42, 300.0, VelocityClass::B, target, 0);
    sim.engine.slots.commit_place(target, existing);
    sim.wms.slot_index.mark_occupied(target, 42);
    assert_eq!(
        sim.submit_command(&put(target, 200.0, default)),
        CommandAck::QueuedPendingVacancy
    );
    sim.step();
    assert_eq!(sim.wms.waiting_for_vacancy.len(), 1);
    assert_eq!(sim.engine.pallets.records.len(), 1);
    sim.engine.slots.commit_pick(target);
    sim.wms.slot_index.mark_free(target, Some(42));
    sim.step();
    assert!(sim.wms.waiting_for_vacancy.is_empty());
    assert_eq!(sim.wms.tasks.len(), 1);
    assert_eq!(sim.engine.pallets.records.len(), 2);
    assert_eq!(sim.wms.tasks[0].target_slot, target);
}

#[test]
fn reservations_cover_travel_without_claiming_the_wait_and_failed_replans_release_locks() {
    use ovo_schema::topology::EdgeKind;
    use ovo_sim::traffic::TimeInterval;
    let world = compile_layout(&driving_school_spec(4.2)).unwrap();
    let mut traffic = TrafficCoordinator::from_world(&world);
    let agent = ForkliftId::new(0);
    let edge = world
        .topology
        .edges
        .iter()
        .find(|e| e.kind == EdgeKind::ParkingSpur)
        .unwrap();
    let cg = edge.conflict_group.index();
    for i in (0..12).rev() {
        traffic.group_reservations[cg].push(TimeInterval {
            start_s: i as f32,
            end_s: (i + 1) as f32,
            holder: ForkliftId::new(1),
        });
    }
    let route = traffic
        .plan_sipp_route(&world, agent, edge.from, edge.to, 0.0, 2.0, 1.0)
        .unwrap();
    let depart = route.departure_times_s[0];
    assert!(depart >= 12.0);
    let booking = traffic.group_reservations[cg]
        .iter()
        .find(|r| r.holder == agent)
        .unwrap();
    assert_eq!(booking.start_s, depart);
    assert!(booking.end_s >= route.arrival_times_s[1] + 1.0);
    traffic.set_edge_blocked(edge.id, true);
    assert!(
        traffic
            .plan_sipp_route(&world, agent, edge.from, edge.to, 0.0, 2.0, 0.0)
            .is_none()
    );
    assert!(
        traffic.group_reservations[cg]
            .iter()
            .all(|r| r.holder != agent)
    );
    assert!(!traffic.group_active_lock[cg].is_valid());
}

#[test]
fn zero_demand_never_generates_orders() {
    let world = Arc::new(compile_layout(&driving_school_spec(4.2)).unwrap());
    let mut shift = SurrogateEngine::new(world, 123, 0.0, 5);
    let metrics = shift.run_shift(120.0, 0.0, 5, &HeuristicDispatcher, &AbcCongestionSlotter);
    assert_eq!(metrics.completed_orders + metrics.completed_putaways, 0);
    assert!(
        shift
            .wms
            .tasks
            .iter()
            .all(|task| !task.pallet_id.is_valid())
    );
}

#[test]
fn dispatcher_cannot_force_an_overweight_task() {
    use ovo_schema::ids::TaskId;
    use ovo_schema::world::CompiledWorld;
    use ovo_sim::traits::{
        DispatchAction, DispatchCandidateFeatures, DispatchDecision, Dispatcher,
    };
    use ovo_sim::wms::{TaskStatus, WmsState};

    struct ForceFirst;
    impl Dispatcher for ForceFirst {
        fn name(&self) -> &'static str {
            "force_first"
        }
        fn select_action(
            &self,
            _: &CompiledWorld,
            _: &WmsState,
            _: ForkliftId,
            _: f32,
            candidates: &[DispatchCandidateFeatures],
        ) -> DispatchDecision {
            assert!(candidates.is_empty());
            DispatchDecision {
                action: DispatchAction::AssignTask(TaskId::new(0)),
                top_candidates: Default::default(),
                candidate_count: 0,
            }
        }
    }

    let mut world = compile_layout(&driving_school_spec(4.2)).unwrap();
    let mut light = world.vehicles[0].clone();
    light.max_payload_kg = 200.0;
    world.vehicles.push(light);
    let mut sim = WarehouseSimulation::new(Arc::new(world), SimConfig::default());
    let command = WmsCommand::Putaway {
        command_id: 1,
        sku_id: 1,
        pallet_spec_id: sim.engine.world.pallets[0].id.clone(),
        mass_kg: 500.0,
        velocity_class: VelocityClass::A,
        source_dock_id: "DS-IN".into(),
        target_address: None,
    };
    assert!(matches!(
        sim.submit_command(&command),
        CommandAck::Accepted(_)
    ));
    sim.engine.forklifts.archetype_idx[0] = 1;
    sim.swap_dispatcher(Box::new(ForceFirst));
    sim.step();
    assert_eq!(sim.wms.tasks[0].status, TaskStatus::Pending);
    sim.engine.forklifts.archetype_idx[0] = 0;
    sim.swap_dispatcher(Box::new(HeuristicDispatcher));
    sim.step();
    assert_eq!(sim.wms.active_task_by_forklift[0], TaskId::new(0));
}

#[test]
fn standing_forklift_blocks_paths_through_its_junction() {
    use ovo_schema::topology::NodeKind;
    let cfg = MegaWarehouseConfig {
        width_m: 80.0,
        depth_m: 55.0,
        aisle_width_m: 4.1,
        levels: 3,
        forklift_count: 4,
        inbound_docks: 3,
        outbound_docks: 3,
        charger_count: 6,
        include_pillars: false,
        ..MegaWarehouseConfig::default()
    };
    let world = compile_layout(&mega_warehouse_spec(&cfg)).unwrap();
    let g = &world.topology;
    let highway =
        |id: ovo_schema::ids::NodeId| g.nodes[id.index()].kind == NodeKind::HighwayJunction;
    let (a, j, b) = g
        .nodes
        .iter()
        .filter(|n| n.kind == NodeKind::HighwayJunction)
        .find_map(|n| {
            let next: Vec<_> = g
                .outgoing(n.id)
                .iter()
                .map(|e| g.edges[e.index()].to)
                .filter(|&m| highway(m))
                .collect();
            next.iter().find_map(|&a| {
                next.iter()
                    .copied()
                    .find(|&b| {
                        let da = g.nodes[a.index()].pos - n.pos;
                        let db = g.nodes[b.index()].pos - n.pos;
                        da.dot(db) < -0.99 * da.norm() * db.norm()
                    })
                    .map(|b| (a, n.id, b))
            })
        })
        .unwrap();
    let mut traffic = TrafficCoordinator::from_world(&world);
    let (parked, mover) = (ForkliftId::new(0), ForkliftId::new(1));
    traffic.hold_footprint(g, parked, j);
    let plan = traffic
        .plan_sipp_route(&world, mover, a, b, 0.0, 3.0, 0.0)
        .unwrap();
    assert!(plan.nodes.contains(&j));
    assert_eq!(plan.base_len, 1);
    assert_eq!(traffic.waiting_on[mover.index()], parked);
    traffic.clear_agent_reservations(parked);
    let mut plan = plan;
    traffic.extend_base_locks(g, mover, &mut plan);
    assert_eq!(plan.base_len, plan.nodes.len());
    assert!(!traffic.waiting_on[mover.index()].is_valid());
}

#[test]
fn large_generated_fleets_spawn_in_dedicated_bays_off_the_road() {
    for cfg in [
        MegaWarehouseConfig::hub(),
        MegaWarehouseConfig::default(),
        MegaWarehouseConfig {
            width_m: 140.0,
            depth_m: 90.0,
            forklift_count: 200,
            charger_count: 24,
            inbound_docks: 8,
            outbound_docks: 8,
            ..Default::default()
        },
        MegaWarehouseConfig {
            width_m: 140.0,
            depth_m: 100.0,
            forklift_count: 60,
            g_shaped: true,
            ..Default::default()
        },
    ] {
        let world = Arc::new(compile_layout(&mega_warehouse_spec(&cfg)).unwrap());
        let sim = WarehouseSimulation::new(world.clone(), Default::default());
        assert_eq!(world.parking_bays.len(), world.fleet_spawns.len());
        for (i, bay) in world.parking_bays.iter().enumerate() {
            assert_eq!(
                world.fleet_spawns[i].spawn_pose.position(),
                bay.pose.position()
            );
            let fid = ovo_schema::ids::ForkliftId::new(i as u32);
            assert_eq!(
                sim.traffic.occupied_groups(fid),
                &[world.topology.nodes[bay.approach_node.index()].conflict_group],
                "fleet {} bay {i}",
                cfg.forklift_count
            );
        }
    }
}

#[test]
fn an_agent_can_back_out_the_far_end_of_a_long_aisle() {
    let world = compile_layout(&mega_warehouse_spec(&MegaWarehouseConfig::hub())).unwrap();
    let graph = &world.topology;
    let aisle = graph
        .aisles
        .iter()
        .find(|a| a.is_open_both_ends && a.bay_nodes.len() >= 12)
        .unwrap();
    let agent = ForkliftId::new(0);
    let start = aisle.bay_nodes[0];
    let mut traffic = TrafficCoordinator::from_world(&world);
    for &edge in graph.outgoing(start) {
        if graph.edges[edge.index()].to != aisle.bay_nodes[1] {
            traffic.set_edge_blocked(edge, true);
        }
    }
    let escape = traffic.escape_node(graph, agent, start).unwrap();
    assert!(!graph.nodes[escape.index()].aisle_id.is_valid());
    let path = traffic
        .plan_sipp_route(&world, agent, start, escape, 0.0, 2.0, 0.0)
        .unwrap();
    assert!(path.edges.len() > 10);
    assert!(
        path.edges
            .iter()
            .all(|edge| !traffic.edge_blocked[edge.index()])
    );
    for &edge in graph.outgoing(start) {
        traffic.set_edge_blocked(edge, true);
    }
    assert!(traffic.escape_node(graph, agent, start).is_none());
}

#[test]
fn stationary_footprints_reclaim_released_locks_and_follow_load_changes() {
    let world = compile_layout(&mega_warehouse_spec(&MegaWarehouseConfig::hub())).unwrap();
    let graph = &world.topology;
    let spec = &world.vehicles[0];
    let mut traffic = TrafficCoordinator::from_world(&world);
    let agent = ForkliftId::new(0);
    let other = ForkliftId::new(1);
    let bay = &world.parking_bays[0];
    let group = graph.nodes[bay.approach_node.index()].conflict_group;
    let body = [spec.chassis_obb(bay.pose), spec.forks_obb(bay.pose)];
    traffic.hold_footprint(graph, other, bay.approach_node);
    traffic.update_occupancy(graph, agent, &body);
    assert_eq!(traffic.group_active_lock[group.index()], other);
    traffic.clear_agent_reservations(other);
    traffic.update_occupancy(graph, agent, &body);
    assert_eq!(traffic.group_active_lock[group.index()], agent);
    let next = &world.parking_bays[1];
    let next_group = graph.nodes[next.approach_node.index()].conflict_group;
    traffic.update_occupancy(
        graph,
        agent,
        &[body[0], spec.pallet_obb(next.pose, &world.pallets[0])],
    );
    assert!(traffic.occupied_groups(agent).contains(&next_group));
    traffic.update_occupancy(graph, agent, &body);
    assert_eq!(traffic.occupied_groups(agent), &[group]);
    assert!(!traffic.group_active_lock[next_group.index()].is_valid());
}

#[test]
fn approaching_a_partial_reservation_leaves_room_to_stop() {
    use ovo_sim::kinematics::stopping_distance_m;
    use ovo_sim::pilot::follow_corridor;
    let world = compile_layout(&driving_school_spec(4.2)).unwrap();
    let graph = &world.topology;
    let aisle = graph
        .aisles
        .iter()
        .find(|a| a.bay_nodes.len() >= 4)
        .unwrap();
    let mut traffic = TrafficCoordinator::from_world(&world);
    let mut route = traffic
        .plan_sipp_route(
            &world,
            ForkliftId::new(0),
            aisle.bay_nodes[0],
            aisle.bay_nodes[3],
            0.0,
            3.0,
            0.0,
        )
        .unwrap();
    assert_eq!(route.nodes.len(), 4);
    let target = graph.nodes[route.nodes[1].index()].pos;
    let dir = target - graph.nodes[route.nodes[0].index()].pos;
    let p = target - dir * (1.2 / dir.norm());
    let pose = Pose2D::new(p.x, p.y, dir.y.atan2(dir.x));
    let spec = &world.vehicles[0];
    let (cruise, _) = follow_corridor(&world, spec, pose, &route, true, 0.0);
    route.base_len = 3;
    let (approach, _) = follow_corridor(&world, spec, pose, &route, true, 0.0);
    assert!(approach > 0.0 && approach < cruise);
    assert!(stopping_distance_m(spec, approach) < 0.3);
}

#[test]
fn stationary_start_rolls_back_unusable_ahead_locks() {
    let world = compile_layout(&mega_warehouse_spec(&MegaWarehouseConfig::hub())).unwrap();
    let graph = &world.topology;
    let mut traffic = TrafficCoordinator::from_world(&world);
    let bay = &world.parking_bays[0];
    let goal = world.slots.approach_node[world.slots.rack_slot_ids[0].index()];
    let mut route = traffic
        .plan_sipp_route(&world, ForkliftId::new(0), bay.approach_node, goal, 0.0, 3.0, 0.0)
        .unwrap();
    assert!(route.nodes.len() >= 3);
    let first = route.nodes[1];
    let second = route.nodes[2];
    traffic.clear_agent_reservations(ForkliftId::new(0));
    traffic.hold_footprint(graph, ForkliftId::new(0), bay.approach_node);
    traffic.hold_footprint(graph, ForkliftId::new(1), second);
    route.base_len = 1;
    route.cursor = 0;
    traffic.extend_base_locks(graph, ForkliftId::new(0), &mut route);
    assert_eq!(route.base_len, 1);
    assert_eq!(traffic.waiting_on[0], ForkliftId::new(1));
    assert_ne!(
        traffic.group_active_lock[graph.nodes[first.index()].conflict_group.index()],
        ForkliftId::new(0)
    );
    assert_eq!(
        traffic.group_active_lock[graph.nodes[bay.approach_node.index()].conflict_group.index()],
        ForkliftId::new(0)
    );
}

#[test]
fn stationary_start_from_bay_preserves_aisle_lock() {
    let world = compile_layout(&mega_warehouse_spec(&MegaWarehouseConfig::hub())).unwrap();
    let graph = &world.topology;
    let mut traffic = TrafficCoordinator::from_world(&world);
    let start_slot = world.slots.rack_slot_ids[0];
    let start_node = world.slots.approach_node[start_slot.index()];
    let goal = world.docks[0].approach_node;
    let mut route = traffic
        .plan_sipp_route(&world, ForkliftId::new(0), start_node, goal, 0.0, 3.0, 0.0)
        .unwrap();
    let start_cg = graph.nodes[start_node.index()].conflict_group;
    let blocker_idx = route
        .nodes
        .iter()
        .position(|&n| graph.nodes[n.index()].conflict_group != start_cg)
        .unwrap();
    let blocker_node = route.nodes[blocker_idx.max(2)];
    traffic.clear_agent_reservations(ForkliftId::new(0));
    traffic.hold_footprint(graph, ForkliftId::new(0), start_node);
    traffic.hold_footprint(graph, ForkliftId::new(1), blocker_node);
    route.base_len = 1;
    route.cursor = 0;
    traffic.extend_base_locks(graph, ForkliftId::new(0), &mut route);
    assert_eq!(
        traffic.group_active_lock[start_cg.index()],
        ForkliftId::new(0)
    );
}

#[test]
fn dispatch_prefers_nearest_forklift_and_preempts_evacuation() {
    let world = Arc::new(compile_layout(&mega_warehouse_spec(&MegaWarehouseConfig::hub())).unwrap());
    let mut sim = WarehouseSimulation::new(
        world.clone(),
        SimConfig {
            parallel: false,
            ..Default::default()
        },
    );
    let east_dock = world
        .docks
        .iter()
        .find(|d| d.spec_id == "IN-05")
        .unwrap();
    let nearest_idx = world
        .fleet_spawns
        .iter()
        .enumerate()
        .min_by(|(_, a), (_, b)| {
            a.spawn_pose
                .position()
                .distance_sq(east_dock.position)
                .total_cmp(&b.spawn_pose.position().distance_sq(east_dock.position))
        })
        .unwrap()
        .0;
    let ack = sim.submit_command(&WmsCommand::Putaway {
        command_id: 1,
        sku_id: 1,
        pallet_spec_id: world.pallets[0].id.clone(),
        mass_kg: 500.0,
        velocity_class: VelocityClass::A,
        source_dock_id: "IN-05".into(),
        target_address: None,
    });
    let CommandAck::Accepted(tid) = ack else {
        panic!("putaway rejected: {ack:?}");
    };
    sim.step();
    assert_eq!(
        sim.wms.tasks[tid.index()].assigned_forklift,
        ForkliftId::new(nearest_idx as u32)
    );

    let active_idx = (0..world.fleet_spawns.len())
        .find(|&i| !sim.wms.active_task_by_forklift[i].is_valid())
        .unwrap();
    let mid_node = world
        .topology
        .nodes
        .iter()
        .find(|n| {
            n.kind == ovo_schema::topology::NodeKind::HighwayJunction
                && world
                    .parking_bays
                    .iter()
                    .all(|pb| pb.pose.position().distance(n.pos) > 8.0)
        })
        .unwrap()
        .id;
    let mid_pos = world.topology.nodes[mid_node.index()].pos;
    sim.engine.forklifts.x[active_idx] = mid_pos.x;
    sim.engine.forklifts.y[active_idx] = mid_pos.y;
    sim.engine.forklifts.battery_wh[active_idx] = f64::from(world.vehicles[0].battery_capacity_wh);
    sim.wms.release_parking(ForkliftId::new(active_idx as u32));
    sim.step();
    let evac_tid = sim.wms.active_task_by_forklift[active_idx];
    assert!(evac_tid.is_valid());
    assert_eq!(
        sim.wms.tasks[evac_tid.index()].kind,
        ovo_sim::wms::TaskKind::EvacuateToParking
    );
    let CommandAck::Accepted(tid2) = sim.submit_command(&WmsCommand::Putaway {
        command_id: 2,
        sku_id: 2,
        pallet_spec_id: world.pallets[0].id.clone(),
        mass_kg: 500.0,
        velocity_class: VelocityClass::A,
        source_dock_id: "IN-02".into(),
        target_address: None,
    }) else {
        panic!("second putaway rejected");
    };
    for _ in 0..40 {
        sim.step();
        if sim.wms.tasks[tid2.index()].assigned_forklift.is_valid() {
            break;
        }
    }
    assert_eq!(
        sim.wms.tasks[tid2.index()].assigned_forklift,
        ForkliftId::new(active_idx as u32)
    );
    assert_eq!(
        sim.wms.tasks[evac_tid.index()].status,
        ovo_sim::wms::TaskStatus::Cancelled
    );
}

#[test]
fn lookahead_dock_pipeline_overlaps_next_retrieve_when_approaching() {
    let world = Arc::new(compile_layout(&mega_warehouse_spec(&MegaWarehouseConfig::hub())).unwrap());
    let mut sim = WarehouseSimulation::new(
        world.clone(),
        SimConfig {
            parallel: false,
            ..Default::default()
        },
    );
    let slots: Vec<_> = world
        .slots
        .rack_slot_ids
        .iter()
        .copied()
        .filter(|&s| world.slots.level_index[s.index()] == 0)
        .take(2)
        .collect();
    let mut tids = Vec::new();
    for (idx, &slot) in slots.iter().enumerate() {
        let pid = sim
            .engine
            .pallets
            .spawn(0, 500 + idx as u32, 500.0, VelocityClass::A, slot, 0);
        sim.engine.slots.commit_place(slot, pid);
        sim.wms.slot_index.mark_occupied(slot, 500 + idx as u32);
        let CommandAck::Accepted(tid) = sim.submit_command(&WmsCommand::Retrieve {
            command_id: (idx + 1) as u64,
            sku_id: 500 + idx as u32,
            pallet_id: Some(pid),
            target_dock_id: "OUT-00".into(),
            sequence_index: idx as u32,
            deadline_tick: 12000,
        }) else {
            panic!("retrieve rejected");
        };
        tids.push(tid);
    }
    sim.step();
    assert!(sim.wms.tasks[tids[0].index()].assigned_forklift.is_valid());
    assert!(!sim.wms.tasks[tids[1].index()].assigned_forklift.is_valid());

    let f0 = sim.wms.tasks[tids[0].index()].assigned_forklift.index();
    let dock_pos = world
        .docks
        .iter()
        .find(|d| d.spec_id == "OUT-00")
        .unwrap()
        .position;
    sim.wms.tasks[tids[0].index()].status = ovo_sim::wms::TaskStatus::InTransitLoaded;
    sim.engine.forklifts.x[f0] = dock_pos.x;
    sim.engine.forklifts.y[f0] = dock_pos.y + 15.0;
    sim.step();
    assert!(sim.wms.tasks[tids[1].index()].assigned_forklift.is_valid());
}
