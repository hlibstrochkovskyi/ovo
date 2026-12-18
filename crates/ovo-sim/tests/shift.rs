use ovo_schema::compiler::compile_layout;
use ovo_schema::generator::{MegaWarehouseConfig, mega_warehouse_spec};
use ovo_sim::engine::SimConfig;
use ovo_sim::shift::ShiftPlan;
use ovo_sim::simulation::WarehouseSimulation;
use std::sync::Arc;

fn plan(hours: f32) -> ShiftPlan {
    ShiftPlan {
        hours,
        inbound_per_hour: 60.0,
        outbound_per_hour: 40.0,
        start_hour: 9.0,
        seed: 3,
        initial_fill: 0.3,
        skus: 200,
        operations: None,
    }
}

fn warehouse(parallel: bool) -> WarehouseSimulation {
    let cfg = MegaWarehouseConfig {
        width_m: 80.0,
        depth_m: 55.0,
        aisle_width_m: 4.1,
        levels: 3,
        forklift_count: 8,
        inbound_docks: 3,
        outbound_docks: 3,
        charger_count: 6,
        include_pillars: false,
        ..MegaWarehouseConfig::default()
    };
    let world = Arc::new(compile_layout(&mega_warehouse_spec(&cfg)).unwrap());
    WarehouseSimulation::new(
        world,
        SimConfig {
            parallel,
            ..SimConfig::default()
        },
    )
}

#[test]
fn a_shift_generates_seeded_mixed_demand_and_stops_on_time() {
    let mut sim = warehouse(false);
    sim.start_shift(plan(0.25)).unwrap();
    assert!(sim.engine.pallets.records.len() > 50);
    assert_eq!(
        sim.start_shift(plan(0.25)),
        Err("a shift is already running")
    );
    let end = sim.shift.as_ref().unwrap().end_tick;
    assert_eq!(end, 18_000);
    while sim.engine.tick < end + 400 {
        sim.step();
    }
    let stats = sim.shift.as_ref().unwrap().stats;
    let expected_in = 60.0 * 0.25 * f64::from(plan(0.25).demand_factor(0.125));
    assert!(
        (stats.inbound_requested as f64 - expected_in).abs() <= 2.0,
        "{stats:?}"
    );
    assert!(stats.outbound_requested >= 8, "{stats:?}");
    assert_eq!(stats.outbound_without_stock, 0);
    assert!(sim.wms.completed_putaways > 0 && sim.wms.completed_orders > 0);
    assert_eq!(sim.engine.total_collisions, 0);
    for a in &sim.diagnostics.agents {
        assert_eq!(
            a.idle_ticks
                + a.wait_ticks
                + a.moving_ticks
                + a.fault_ticks
                + a.docking_ticks
                + a.charging_ticks,
            sim.engine.tick
        );
        assert!(a.longest_wait_ticks <= a.wait_ticks);
    }
    assert_eq!(
        sim.diagnostics
            .cells
            .values()
            .map(|c| c.waiting)
            .sum::<u64>(),
        sim.diagnostics
            .agents
            .iter()
            .map(|a| a.wait_ticks)
            .sum::<u64>()
    );
    assert_eq!(
        u64::from(sim.diagnostics.picks.iter().sum::<u32>()),
        sim.diagnostics.retrieval_count
    );
    assert!(sim.diagnostics.retrieval_count >= sim.wms.completed_orders);
    let after = sim.shift.as_ref().unwrap().stats;
    sim.step();
    assert_eq!(sim.shift.as_ref().unwrap().stats, after);
    sim.start_shift(ShiftPlan {
        initial_fill: 0.0,
        ..plan(0.1)
    })
    .unwrap();
    assert_eq!(sim.stop_shift(), Ok(()));
    assert_eq!(sim.stop_shift(), Err("no shift is running"));
}

#[test]
fn shifts_replay_identically_and_validate_plans() {
    let run = |parallel: bool| {
        let mut sim = warehouse(parallel);
        sim.start_shift(plan(0.05)).unwrap();
        while sim.engine.tick < 4000 {
            sim.step();
        }
        sim.engine.state_hash()
    };
    assert_eq!(run(false), run(false));
    assert_eq!(run(false), run(true));
    let mut sim = warehouse(false);
    for bad in [
        ShiftPlan {
            hours: 0.0,
            ..plan(1.0)
        },
        ShiftPlan {
            hours: f32::NAN,
            ..plan(1.0)
        },
        ShiftPlan {
            inbound_per_hour: -1.0,
            ..plan(1.0)
        },
        ShiftPlan {
            start_hour: 24.0,
            ..plan(1.0)
        },
        ShiftPlan {
            initial_fill: 0.95,
            ..plan(1.0)
        },
        ShiftPlan {
            skus: 0,
            ..plan(1.0)
        },
    ] {
        assert!(sim.start_shift(bad).is_err());
    }
    sim.submit_command(&ovo_schema::spec::WmsCommand::Putaway {
        command_id: 1,
        sku_id: 1,
        pallet_spec_id: sim.engine.world.pallets[0].id.clone(),
        mass_kg: 400.0,
        velocity_class: ovo_schema::spec::VelocityClass::A,
        source_dock_id: "IN-00".into(),
        target_address: None,
    });
    assert_eq!(
        sim.start_shift(plan(1.0)),
        Err("inventory can only be seeded before any work")
    );
    let quiet = plan(1.0);
    assert!(quiet.demand_factor(0.0) < quiet.demand_factor(6.0));
    assert!(quiet.demand_factor(17.0) < quiet.demand_factor(6.0));
}

#[test]
fn plans_reject_unsupported_streams_and_extreme_rates_before_seeding() {
    let world = Arc::new(compile_layout(&ovo_schema::generator::driving_school_spec(4.2)).unwrap());
    let mut sim = WarehouseSimulation::new(world, SimConfig::default());
    let mut request = plan(0.5);
    assert!(sim.start_shift(request.clone()).is_err());
    request.outbound_per_hour = 0.0;
    request.inbound_per_hour = f32::MAX;
    assert!(sim.start_shift(request).is_err());
    assert!(sim.can_seed_inventory());
    assert!(sim.shift.is_none());
}

#[test]
fn high_fill_samples_all_aisles_and_respects_storage_limits() {
    let mut sim = warehouse(false);
    sim.start_shift(ShiftPlan {
        initial_fill: 0.9,
        ..plan(1.0)
    })
    .unwrap();
    let slots = &sim.engine.world.slots;
    let n = slots.rack_slot_ids.len();
    let records = &sim.engine.pallets.records;
    assert_eq!(records.len(), (n as f32 * 0.9) as usize);
    assert!(
        slots.rack_slot_ids[n * 95 / 100..]
            .iter()
            .any(|id| sim.engine.slots.pallet_id[id.index()].is_valid())
    );
    for record in records {
        let i = record.holder_slot.index();
        assert_eq!(sim.engine.slots.pallet_id[i], record.id);
        assert!(record.mass_kg <= slots.max_weight_kg[i]);
        assert!(record.mass_kg <= sim.engine.world.pallets[0].max_mass_kg);
    }
}

#[test]
fn shift_duration_does_not_round_whole_minutes_up_by_one_tick() {
    for minutes in 1..=4320 {
        assert_eq!(
            plan(minutes as f32 / 60.0).duration_ticks(0.05),
            Ok(minutes * 1200)
        );
    }
    assert_eq!(plan(1.025 / 3600.0).duration_ticks(0.05), Ok(21));
}

#[test]
fn charging_departures_are_staggered_but_critical_batteries_take_priority() {
    let mut sim = warehouse(false);
    let fleet = &mut sim.engine.forklifts;
    for i in 0..fleet.len() {
        let v = &sim.engine.world.vehicles[fleet.archetype_idx[i] as usize];
        fleet.battery_wh[i] = f64::from(v.battery_capacity_wh) * if i == 3 { 0.15 } else { 0.4 };
    }
    sim.step();
    let reserved: Vec<_> = sim
        .wms
        .charger_reserved_by
        .iter()
        .filter(|id| id.is_valid())
        .map(|id| id.0)
        .collect();
    assert_eq!(reserved.len(), 2);
    assert!(reserved.contains(&0) && reserved.contains(&3));
    for _ in 0..240 {
        sim.step();
    }
    assert!(
        sim.wms
            .charger_reserved_by
            .iter()
            .filter(|id| id.is_valid())
            .count()
            >= 3
    );
}

use ovo_sim::shift::operations::{OperationsPlan, Program};
use ovo_sim::wms::TaskKind;

fn waves() -> ShiftPlan {
    ShiftPlan {
        initial_fill: 0.45,
        skus: 60,
        inbound_per_hour: 0.,
        outbound_per_hour: 180.,
        operations: Some(OperationsPlan {
            wave_minutes: 5,
            burst_share: 1.,
            replenish: true,
            ..Default::default()
        }),
        ..plan(0.12)
    }
}

#[test]
fn scheduled_demand_is_independent_of_stock_and_policy() {
    let a = Program::compile(&waves(), 0.05).unwrap();
    let mut other = waves();
    other.initial_fill = 0.;
    other.operations.as_mut().unwrap().replenish = false;
    let b = Program::compile(&other, 0.05).unwrap();
    assert_eq!(a.events, b.events);
    assert_eq!(a.fingerprint, b.fingerprint);
    assert_eq!(a.events.first().unwrap().tick, 5999);
    assert_eq!(a.events.last().unwrap().tick, 8639);
    other.seed += 1;
    assert_ne!(
        a.fingerprint,
        Program::compile(&other, 0.05).unwrap().fingerprint
    );
    let mut sim = warehouse(false);
    other.initial_fill = 0.3;
    other.operations.as_mut().unwrap().burst_share = 1.1;
    assert!(sim.start_shift(other).is_err());
    assert!(sim.engine.pallets.records.is_empty());
}

#[test]
fn replenish_before_release_and_drain_the_order_queue() {
    let mut sim = warehouse(false);
    sim.start_shift(waves()).unwrap();
    while sim.engine.tick < 5999 {
        sim.step();
    }
    let stats = sim.shift.as_ref().unwrap().stats;
    assert_eq!(stats.outbound_requested, 0);
    assert!(stats.replenishments > 0, "{stats:?}");
    let levels = &sim.engine.world.slots.level_index;
    for t in sim
        .wms
        .tasks
        .iter()
        .filter(|t| t.kind == TaskKind::Relocate)
    {
        assert!(levels[t.source_slot.index()] > 0);
        assert_eq!(levels[t.target_slot.index()], 0);
    }
    sim.step();
    assert!(sim.orders.pending() > 0);
    while sim.engine.tick < 20000 {
        sim.step();
    }
    let stats = sim.shift.as_ref().unwrap().stats;
    assert_eq!(stats.waves_released, 2);
    assert!(sim.wms.completed_relocations > 0);
    assert!(sim.wms.completed_orders > 0);
    assert_eq!(sim.engine.total_collisions, 0);
    assert_eq!(
        stats.outbound_requested,
        stats.outbound_without_stock
            + sim.orders.expired
            + sim.orders.pending() as u64
            + sim
                .wms
                .tasks
                .iter()
                .filter(|t| t.kind == TaskKind::Retrieve)
                .count() as u64
    );
}

#[test]
fn consolidate_only_overnight_and_reslot_repeated_orders() {
    for start_hour in [2., 10.] {
        let mut sim = warehouse(false);
        sim.start_shift(ShiftPlan {
            start_hour,
            initial_fill: 0.08,
            inbound_per_hour: 0.,
            outbound_per_hour: 0.,
            operations: Some(OperationsPlan {
                night_consolidation: true,
                ..Default::default()
            }),
            ..plan(0.1)
        })
        .unwrap();
        sim.step();
        assert_eq!(
            sim.shift.as_ref().unwrap().stats.consolidations,
            u64::from(start_hour == 2.)
        );
    }
    let mut sim = warehouse(false);
    sim.start_shift(ShiftPlan {
        skus: 2,
        operations: Some(OperationsPlan {
            reslot: true,
            burst_share: 1.,
            wave_minutes: 1,
            ..Default::default()
        }),
        ..waves()
    })
    .unwrap();
    while sim.engine.tick < 3500 {
        sim.step();
    }
    assert!(sim.shift.as_ref().unwrap().stats.reslots > 0);
}

#[test]
fn stage_waves_prefetches_upcoming_wave_into_staging_lanes_and_ships() {
    let mut sim = warehouse(false);
    sim.start_shift(ShiftPlan {
        hours: 0.15,
        inbound_per_hour: 0.0,
        outbound_per_hour: 60.0,
        initial_fill: 0.12,
        skus: 3,
        seed: 11,
        operations: Some(OperationsPlan {
            wave_minutes: 4,
            burst_share: 1.0,
            stage_waves: true,
            ..Default::default()
        }),
        ..plan(0.15)
    })
    .unwrap();
    let mut picked_from_staging = false;
    while sim.engine.tick < 10000 {
        sim.step();
        if !picked_from_staging
            && sim.wms.tasks.iter().any(|t| {
                t.kind == TaskKind::Retrieve
                    && sim.engine.world.slots.lane_id[t.source_slot.index()].is_valid()
            })
        {
            picked_from_staging = true;
        }
    }
    assert!(sim.shift.as_ref().unwrap().stats.staged > 0);
    assert!(picked_from_staging);
    assert!(sim.wms.completed_orders > 0);
    assert_eq!(sim.engine.total_collisions, 0);
}
