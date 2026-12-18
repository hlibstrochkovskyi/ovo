use ovo_schema::compiler::compile_layout;
use ovo_schema::generator::{MegaWarehouseConfig, mega_warehouse_spec};
use ovo_sim::kpi::KpiSnapshot;
use ovo_sim::shift::ShiftPlan;
use ovo_sim::simulation::WarehouseSimulation;
use std::sync::Arc;
use std::time::Instant;

fn main() {
    let mut args = std::env::args().skip(1);
    let preset = args.next().unwrap_or_else(|| "hub".into());
    let hours: f32 = args.next().map_or(1.0, |s| s.parse().unwrap());
    let inbound: f32 = args.next().map_or(40.0, |s| s.parse().unwrap());
    let outbound: f32 = args.next().map_or(40.0, |s| s.parse().unwrap());
    let cfg = if preset == "mega" {
        MegaWarehouseConfig::default()
    } else {
        MegaWarehouseConfig::hub()
    };
    let world = Arc::new(compile_layout(&mega_warehouse_spec(&cfg)).unwrap());
    let mut sim = WarehouseSimulation::new(world, Default::default());
    sim.start_shift(ShiftPlan {
        hours,
        inbound_per_hour: inbound,
        outbound_per_hour: outbound,
        start_hour: 9.0,
        seed: 7,
        initial_fill: 0.3,
        skus: 400,
        operations: None,
    })
    .unwrap();
    let started = Instant::now();
    let end = sim.shift.as_ref().unwrap().end_tick;
    let report_every = end / 8;
    while sim.engine.tick < end {
        sim.step();
        if sim.engine.tick.is_multiple_of(report_every) {
            let k = KpiSnapshot::collect(&sim);
            let s = sim.shift.as_ref().unwrap().stats;
            eprintln!(
                "t={:.2}h putaways={} orders={} late={} queued_in={} pending={} shield={} deadlocks={} collisions={} faulted={} requested_in={} rejected_in={} requested_out={} no_stock={} rejected_out={}",
                sim.engine.tick as f32 * 0.05 / 3600.0,
                k.completed_putaways,
                k.completed_orders,
                k.late_orders,
                k.queued_inbound,
                k.pending_tasks,
                k.safety_shield_triggers,
                k.deadlocks_broken,
                k.total_collisions,
                k.faulted_agents,
                s.inbound_requested,
                s.inbound_rejected,
                s.outbound_requested,
                s.outbound_without_stock,
                s.outbound_rejected
            );
        }
    }
    eprintln!(
        "wall {:.1}s for {} ticks ({:.0} ticks/s)",
        started.elapsed().as_secs_f32(),
        end,
        end as f32 / started.elapsed().as_secs_f32()
    );
}
