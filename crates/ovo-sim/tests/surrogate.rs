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
