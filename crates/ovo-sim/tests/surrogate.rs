use ovo_schema::compiler::compile_layout;
use ovo_schema::generator::driving_school_spec;
use ovo_sim::surrogate::{SurrogateEngine, SurrogateShiftMetrics};
use ovo_sim::wms::{AbcCongestionSlotter, HeuristicDispatcher};
use std::sync::Arc;

fn school() -> SurrogateEngine {
    let world = Arc::new(compile_layout(&driving_school_spec(4.2)).unwrap());
    SurrogateEngine::new(world, 42, 0.0, 5)
}

fn run(sim: &mut SurrogateEngine, seconds: f64, rate: f64) -> SurrogateShiftMetrics {
    sim.run_shift(
        seconds,
        rate,
        5,
        &HeuristicDispatcher,
        &AbcCongestionSlotter,
    )
}

#[test]
fn split_shift_matches_uninterrupted_run() {
    let mut whole = school();
    let mut split = school();
    let expected = run(&mut whole, 3600.0, 90.0);
    assert_eq!(expected.demand_arrivals, 90);
    assert!(expected.completed_putaways > 0);
    assert_eq!(run(&mut split, 0.1, 90.0).demand_arrivals, 1);
    assert_eq!(run(&mut split, 39.9, 90.0).demand_arrivals, 1);
    run(&mut split, 1300.0, 90.0);
    let actual = run(&mut split, 2260.0, 90.0);
    assert_eq!(
        serde_json::to_string(&expected).unwrap(),
        serde_json::to_string(&actual).unwrap()
    );
    assert_eq!(split.agent_nodes, whole.agent_nodes);
    assert_eq!(split.agent_soc, whole.agent_soc);
    assert_eq!(split.slots.pallet_id, whole.slots.pallet_id);
    assert_eq!(split.slots.occupancy, whole.slots.occupancy);
}

#[test]
fn demand_arrives_while_agents_are_busy_and_stops_at_zero_rate() {
    let mut sim = school();
    sim.set_dock_queue_capacity(0);
    let metrics = run(&mut sim, 3.0, 36000.0);
    assert_eq!(metrics.demand_arrivals, 30);
    assert_eq!(metrics.rejected_arrivals, 29);
    assert_eq!(run(&mut sim, 120.0, 0.0).completed_putaways, 1);
    let resumed = run(&mut sim, 1.0, 1.0);
    assert_eq!(resumed.demand_arrivals, 31);
    assert_eq!(sim.now_s, 124.0);
}

#[test]
fn disconnected_routes_keep_the_load_and_resume_when_reopened() {
    use ovo_sim::state::PalletLocation;
    let mut sim = school();
    let start = sim.agent_nodes[0];
    run(&mut sim, 0.1, 1.0);
    assert_eq!(sim.agent_nodes[0], start);
    assert_eq!(sim.empty_distance_m, 0.0);
    assert_eq!(sim.total_energy_wh, 0.0);
    let task = sim.wms.tasks[0];
    let pickup = sim.world.slots.approach_node[task.source_slot.index()];
    let dropoff = sim.world.slots.approach_node[task.target_slot.index()];
    assert_ne!(pickup, dropoff);
    for edge in &sim.world.topology.edges {
        sim.traffic.set_edge_blocked(edge.id, true);
    }
    let blocked = run(&mut sim, 60.0, 0.0);
    assert!(blocked.route_failures > 0);
    assert_eq!(blocked.completed_putaways, 0);
    assert_eq!(blocked.loaded_distance_m, 0.0);
    assert_eq!(sim.agent_nodes[0], pickup);
    assert_eq!(
        sim.pallets.get(task.pallet_id).unwrap().location,
        PalletLocation::Carried
    );
    assert!(
        sim.traffic
            .group_active_lock
            .iter()
            .all(|holder| !holder.is_valid())
    );
    for edge in &sim.world.topology.edges {
        sim.traffic.set_edge_blocked(edge.id, false);
    }
    let recovered = run(&mut sim, 120.0, 0.0);
    assert_eq!(recovered.completed_putaways, 1);
    assert!(recovered.loaded_distance_m > 0.0);
    assert_eq!(
        sim.slots.pallet_id[task.target_slot.index()],
        task.pallet_id
    );
    assert!(
        sim.traffic
            .group_active_lock
            .iter()
            .all(|holder| !holder.is_valid())
    );
}

#[test]
fn failed_transfers_preserve_inventory_and_never_count_as_deliveries() {
    use ovo_schema::ids::TaskId;
    use ovo_sim::state::PalletLocation;
    let mut sim = school();
    run(&mut sim, 0.1, 1.0);
    let task = sim.wms.tasks[0];
    let src = task.source_slot.index();
    let dst = task.target_slot.index();
    sim.slots.reserved_by_task[src] = TaskId::new(77);
    let failed = run(&mut sim, 60.0, 0.0);
    assert!(failed.transfer_failures > 0);
    assert_eq!(failed.completed_putaways, 0);
    assert_eq!(sim.slots.pallet_id[src], task.pallet_id);
    assert_eq!(
        sim.pallets.get(task.pallet_id).unwrap().location,
        PalletLocation::InSlot
    );
    sim.slots.reserved_by_task[src] = task.id;
    run(&mut sim, 3.0, 0.0);
    assert_eq!(
        sim.pallets.get(task.pallet_id).unwrap().location,
        PalletLocation::Carried
    );
    sim.slots.reserved_by_task[dst] = TaskId::new(78);
    let failed_drop = run(&mut sim, 60.0, 0.0);
    assert!(failed_drop.transfer_failures > failed.transfer_failures);
    assert_eq!(failed_drop.completed_putaways, 0);
    assert!(!sim.slots.pallet_id[dst].is_valid());
    assert_eq!(
        sim.pallets.get(task.pallet_id).unwrap().location,
        PalletLocation::Carried
    );
    sim.slots.reserved_by_task[dst] = task.id;
    let done = run(&mut sim, 10.0, 0.0);
    assert_eq!(done.completed_putaways, 1);
    assert_eq!(done.loaded_distance_m, failed_drop.loaded_distance_m);
    assert_eq!(sim.slots.pallet_id[dst], task.pallet_id);
}

#[test]
fn arrival_wakes_a_capable_forklift_in_a_mixed_fleet() {
    use ovo_schema::geom::Pose2D;
    let mut spec = driving_school_spec(4.2);
    let mut light = spec.vehicle_catalog[0].clone();
    light.id = "light".into();
    light.max_payload_kg = 200.0;
    spec.vehicle_catalog.push(light);
    let mut heavy_spawn = spec.fleet[0].clone();
    heavy_spawn.explicit_spawns = vec![Pose2D::new(12.0, 8.0, 0.0)];
    spec.fleet[0].vehicle_id = "light".into();
    spec.fleet.push(heavy_spawn);
    let world = Arc::new(compile_layout(&spec).unwrap());
    let mut sim = SurrogateEngine::new(world, 42, 0.0, 5);
    run(&mut sim, 60.0, 0.0);
    let finished = run(&mut sim, 120.0, 1.0);
    assert_eq!(finished.demand_arrivals, 1);
    assert_eq!(finished.completed_putaways, 1);
    let delivery = sim
        .wms
        .tasks
        .iter()
        .find(|t| t.pallet_id.is_valid())
        .unwrap();
    assert_eq!(delivery.assigned_forklift.index(), 1);
}

#[test]
fn inbound_queue_has_finite_capacity_and_preserves_arrival_times() {
    use ovo_sim::wms::TaskKind;
    let mut sim = school();
    sim.set_dock_queue_capacity(2);
    let burst = run(&mut sim, 4.0, 3600.0);
    assert_eq!(
        (
            burst.in_progress,
            burst.waiting_arrivals,
            burst.rejected_arrivals
        ),
        (1, 2, 1)
    );
    assert_eq!(burst.docks[0].queue_full, 1);
    assert_eq!(sim.pallets.records.len(), 1);
    assert_eq!(run(&mut sim, 56.0, 0.0).docks[0].admitted, 1);
    let next = run(&mut sim, 0.1, 0.0);
    assert_eq!(next.docks[0].admitted, 2);
    assert_eq!(next.docks[0].total_wait_s, 59.0);
    let done = run(&mut sim, 120.0, 0.0);
    assert_eq!(done.completed_putaways, 3);
    assert_eq!(done.waiting_arrivals, 0);
    assert_eq!(done.docks[0].total_wait_s, 177.0);
    let created: Vec<_> = sim
        .wms
        .tasks
        .iter()
        .filter(|t| t.kind == TaskKind::Putaway)
        .map(|t| t.created_tick)
        .collect();
    assert_eq!(created, [0, 20, 40]);
    assert_eq!(sim.pallets.records[2].created_tick, 2400);
}

#[test]
fn outbound_service_owns_the_pallet_until_shipment_and_releases_the_forklift() {
    use ovo_schema::spec::DockKind;
    use ovo_sim::state::{PalletLocation, SlotOccupancy};
    use ovo_sim::wms::TaskStatus;
    let mut spec = driving_school_spec(4.2);
    spec.docks[0].kind = DockKind::Outbound;
    spec.docks[0].throughput_pallets_per_hr = 6.0;
    let world = Arc::new(compile_layout(&spec).unwrap());
    let mut sim = SurrogateEngine::new(world, 42, 0.9, 1);
    let burst = sim.run_shift(2.0, 3600.0, 1, &HeuristicDispatcher, &AbcCongestionSlotter);
    assert_eq!(burst.waiting_arrivals, 1);
    let before = run(&mut sim, 500.0, 0.0);
    assert_eq!(before.completed_orders, 0);
    let task = sim.wms.tasks[0];
    assert_eq!(task.status, TaskStatus::AwaitingShipment);
    assert_ne!(sim.wms.active_task_by_forklift[0], task.id);
    assert_eq!(
        sim.slots.occupancy[task.target_slot.index()],
        SlotOccupancy::ReservedOutbound
    );
    assert_eq!(
        sim.slots.reserved_by_task[task.target_slot.index()],
        task.id
    );
    let after = run(&mut sim, 250.0, 0.0);
    assert_eq!(after.completed_orders, 1);
    assert_eq!(after.late_orders, 1);
    assert_eq!(after.waiting_arrivals, 0);
    assert!(after.avg_order_cycle_s >= 600.0);
    assert_eq!(
        sim.pallets.get(task.pallet_id).unwrap().location,
        PalletLocation::Shipped
    );
    let done = run(&mut sim, 800.0, 0.0);
    assert_eq!(done.completed_orders, 2);
    assert_eq!(done.in_progress, 0);
    assert_eq!(done.late_orders, 2);
    assert_eq!(
        sim.slots.occupancy[task.target_slot.index()],
        SlotOccupancy::Empty
    );
}

#[test]
fn matching_fractional_headways_do_not_reject_on_roundoff() {
    let mut spec = driving_school_spec(4.2);
    spec.docks[0].throughput_pallets_per_hr = 27.0;
    let world = Arc::new(compile_layout(&spec).unwrap());
    let mut sim = SurrogateEngine::new(world, 42, 0.0, 5);
    sim.set_dock_queue_capacity(0);
    run(&mut sim, 800.0, 27.0);
    let hour = run(&mut sim, 2800.0, 27.0);
    assert_eq!(hour.demand_arrivals, 27);
    assert_eq!(hour.completed_arrivals, 27);
    assert_eq!(hour.rejected_arrivals, 0);
}

#[test]
fn manual_work_is_independent_of_generated_demand() {
    use ovo_schema::spec::{VelocityClass, WmsCommand};
    let mut sim = school();
    let command = WmsCommand::Putaway {
        command_id: 99,
        sku_id: 5,
        pallet_spec_id: sim.world.pallets[0].id.clone(),
        mass_kg: 500.0,
        velocity_class: VelocityClass::A,
        source_dock_id: "DS-IN".into(),
        target_address: None,
    };
    let ack = sim.wms.submit_command(
        &sim.world,
        &mut sim.slots,
        &mut sim.pallets,
        &AbcCongestionSlotter,
        &sim.traffic.aisle_congestion,
        &command,
        0,
        &mut Vec::new(),
    );
    assert!(matches!(ack, ovo_sim::wms::CommandAck::Accepted(_)));
    let shift = run(&mut sim, 100.0, 0.0);
    assert_eq!(shift.completed_putaways, 1);
    assert_eq!(shift.completed_arrivals, 0);
    assert_eq!(shift.in_progress, 0);
    assert_eq!(shift.demand_arrivals, 0);
}

#[test]
fn shrinking_the_queue_keeps_the_oldest_requests_and_counts_overflow() {
    let mut sim = school();
    let before = run(&mut sim, 12.0, 3600.0);
    assert_eq!(before.waiting_arrivals, 11);
    sim.set_dock_queue_capacity(2);
    let after = run(&mut sim, 1.0, 0.0);
    assert_eq!(after.rejected_arrivals, 9);
    assert_eq!(after.waiting_arrivals, 2);
    assert_eq!(after.docks[0].oldest_wait_s, 12.0);
}

#[test]
fn corrupt_shipment_is_isolated_and_the_next_slot_can_ship() {
    use ovo_schema::ids::TaskId;
    use ovo_schema::spec::DockKind;
    use ovo_sim::wms::TaskStatus;
    let mut spec = driving_school_spec(4.2);
    spec.docks[0].kind = DockKind::Outbound;
    spec.docks[0].throughput_pallets_per_hr = 6.0;
    spec.docks[0].slot_count = 2;
    let world = Arc::new(compile_layout(&spec).unwrap());
    let mut sim = SurrogateEngine::new(world, 42, 0.9, 1);
    sim.run_shift(2.0, 3600.0, 1, &HeuristicDispatcher, &AbcCongestionSlotter);
    run(&mut sim, 300.0, 0.0);
    let first = sim.wms.tasks[0];
    assert_eq!(first.status, TaskStatus::AwaitingShipment);
    sim.slots.reserved_by_task[first.target_slot.index()] = TaskId::new(42);
    let shift = run(&mut sim, 1500.0, 0.0);
    assert_eq!(shift.transfer_failures, 1);
    assert_eq!(shift.blocked_arrivals, 1);
    assert_eq!(shift.completed_orders, 1);
    assert_eq!(shift.in_progress, 0);
    assert_eq!(
        sim.slots.pallet_id[first.target_slot.index()],
        first.pallet_id
    );
    assert_eq!(sim.wms.tasks[0].status, TaskStatus::ShipmentBlocked);
}
