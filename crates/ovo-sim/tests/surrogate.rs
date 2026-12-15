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
