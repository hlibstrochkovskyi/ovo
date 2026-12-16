use ovo_schema::compiler::compile_layout;
use ovo_schema::generator::driving_school_spec;
use ovo_schema::ids::ForkliftId;
use ovo_schema::spec::{VelocityClass, WmsCommand};
use ovo_sim::kpi::KpiSnapshot;
use ovo_sim::simulation::WarehouseSimulation;
use ovo_sim::state::{DockPhase, PalletLocation, status_flags};
use std::sync::Arc;

const TRUCK: ForkliftId = ForkliftId::new(0);

fn delivery() -> WarehouseSimulation {
    let world = Arc::new(compile_layout(&driving_school_spec(4.2)).unwrap());
    let mut sim = WarehouseSimulation::new(world.clone(), Default::default());
    sim.enqueue_inbound(&WmsCommand::Putaway {
        command_id: 1,
        sku_id: 1,
        mass_kg: 500.0,
        velocity_class: VelocityClass::A,
        source_dock_id: "DS-IN".into(),
        pallet_spec_id: world.pallets[0].id.clone(),
        target_address: None,
    })
    .unwrap();
    sim
}

fn finish(sim: &mut WarehouseSimulation) {
    for _ in 0..8000 {
        sim.step();
        if sim.wms.completed_putaways == 1 {
            break;
        }
    }
    assert_eq!(
        sim.wms.completed_putaways, 1,
        "phase {:?}",
        sim.engine.forklifts.dock_phase[0]
    );
    assert_eq!(sim.engine.total_collisions, 0);
    assert_eq!(sim.engine.pallets.records.len(), 1);
    let pallet = &sim.engine.pallets.records[0];
    assert_eq!(pallet.location, PalletLocation::InSlot);
    assert_eq!(
        sim.engine.slots.pallet_id[pallet.holder_slot.index()],
        pallet.id
    );
    assert!(!sim.engine.forklifts.carried_pallet[0].is_valid());
}

#[test]
fn idle_fault_expires_at_the_requested_tick_and_refuses_duplicate_events() {
    let mut sim = delivery();
    assert!(sim.fault_forklift(TRUCK, 0).is_err());
    assert!(sim.fault_forklift(ForkliftId::new(1), 5).is_err());
    assert!(sim.repair_forklift(TRUCK).is_err());
    sim.fault_forklift(TRUCK, 7).unwrap();
    assert!(sim.fault_forklift(TRUCK, 20).is_err());
    for _ in 0..7 {
        assert_eq!(KpiSnapshot::collect(&sim).faulted_agents, 1);
        sim.step();
        assert!(!sim.wms.active_task_by_forklift[0].is_valid());
    }
    assert_eq!(KpiSnapshot::collect(&sim).faulted_agents, 0);
    assert_eq!(
        sim.engine.forklifts.status_flags[0] & status_flags::FAULTED,
        0
    );
    sim.step();
    assert!(sim.wms.active_task_by_forklift[0].is_valid());
    finish(&mut sim);
}

#[test]
fn loaded_breakdown_keeps_the_pallet_and_releases_only_future_locks() {
    let mut sim = delivery();
    for _ in 0..4000 {
        sim.step();
        let f = &sim.engine.forklifts;
        if f.carried_pallet[0].is_valid()
            && f.dock_phase[0] == DockPhase::Transit
            && f.v_rear[0].abs() > 1.0
        {
            break;
        }
    }
    let pallet = sim.engine.forklifts.carried_pallet[0];
    assert!(pallet.is_valid());
    let tid = sim.wms.active_task_by_forklift[0];
    assert!(sim.traffic.routes[0].is_some());
    sim.fault_forklift(TRUCK, 200).unwrap();
    for _ in 0..60 {
        sim.step();
    }
    assert!(sim.traffic.routes[0].is_none());
    let footprint = sim.traffic.occupied_groups(TRUCK);
    assert!(!footprint.is_empty());
    assert_eq!(
        sim.traffic
            .group_active_lock
            .iter()
            .filter(|&&id| id == TRUCK)
            .count(),
        footprint.len()
    );
    for group in footprint {
        assert_eq!(sim.traffic.group_active_lock[group.index()], TRUCK);
    }
    let stopped = sim.engine.forklifts.pose(0);
    for _ in 0..40 {
        sim.step();
    }
    assert_eq!(sim.engine.forklifts.pose(0), stopped);
    assert_eq!(sim.engine.forklifts.carried_pallet[0], pallet);
    assert_eq!(sim.wms.active_task_by_forklift[0], tid);
    sim.repair_forklift(TRUCK).unwrap();
    assert_eq!(sim.engine.forklifts.fault_until_tick[0], 0);
    finish(&mut sim);
}

#[test]
fn interrupting_a_transfer_does_not_skip_or_repeat_it() {
    for phase in [
        DockPhase::InsertForks,
        DockPhase::LiftAndTilt,
        DockPhase::DropLowerAndLevel,
        DockPhase::RetractReverse,
        DockPhase::LowerToTravel,
    ] {
        let mut sim = delivery();
        for _ in 0..4000 {
            sim.step();
            if sim.engine.forklifts.dock_phase[0] == phase {
                break;
            }
        }
        assert_eq!(sim.engine.forklifts.dock_phase[0], phase);
        let pallet = sim.engine.forklifts.carried_pallet[0];
        let slots = sim.engine.slots.pallet_id.clone();
        let task = sim.wms.active_task_by_forklift[0];
        sim.fault_forklift(TRUCK, 80).unwrap();
        for _ in 0..80 {
            sim.step();
        }
        assert_eq!(sim.engine.forklifts.dock_phase[0], phase);
        assert_eq!(sim.engine.slots.pallet_id, slots);
        assert_eq!(sim.engine.forklifts.carried_pallet[0], pallet);
        assert_eq!(sim.wms.active_task_by_forklift[0], task);
        finish(&mut sim);
    }
}

#[test]
fn connected_truck_charges_but_does_not_depart_until_repaired() {
    let mut layout = driving_school_spec(4.2);
    layout.fleet[0].initial_soc_min = Some(0.25);
    layout.fleet[0].initial_soc_max = Some(0.25);
    let world = Arc::new(compile_layout(&layout).unwrap());
    let mut sim = WarehouseSimulation::new(world, Default::default());
    for _ in 0..3000 {
        sim.step();
        if sim.engine.forklifts.connected_charger[0].is_valid() {
            break;
        }
    }
    let charger = sim.engine.forklifts.connected_charger[0];
    assert!(charger.is_valid());
    let supplied = sim.engine.forklifts.energy_supplied_wh[0];
    sim.fault_forklift(TRUCK, 100).unwrap();
    sim.wms.charge_release_soc = sim.engine.forklifts.soc(&sim.engine.world, 0);
    for _ in 0..40 {
        sim.step();
    }
    assert!(sim.engine.forklifts.energy_supplied_wh[0] > supplied);
    assert_eq!(sim.engine.forklifts.connected_charger[0], charger);
    sim.repair_forklift(TRUCK).unwrap();
    sim.step();
    assert!(!sim.engine.forklifts.connected_charger[0].is_valid());
    assert_eq!(sim.engine.total_collisions, 0);
}

#[test]
fn a_long_breakdown_hands_an_unstarted_job_to_another_forklift() {
    use ovo_schema::generator::{MegaWarehouseConfig, mega_warehouse_spec};
    use ovo_sim::wms::{CommandAck, TaskStatus};
    let cfg = MegaWarehouseConfig {
        width_m: 80.0,
        depth_m: 55.0,
        aisle_width_m: 4.1,
        levels: 3,
        forklift_count: 3,
        inbound_docks: 3,
        outbound_docks: 3,
        charger_count: 6,
        include_pillars: false,
        ..MegaWarehouseConfig::default()
    };
    let world = Arc::new(compile_layout(&mega_warehouse_spec(&cfg)).unwrap());
    let mut sim = WarehouseSimulation::new(world.clone(), Default::default());
    let CommandAck::Accepted(tid) = sim.submit_command(&WmsCommand::Putaway {
        command_id: 1,
        sku_id: 1,
        mass_kg: 500.0,
        velocity_class: VelocityClass::A,
        source_dock_id: "IN-01".into(),
        pallet_spec_id: world.pallets[0].id.clone(),
        target_address: None,
    }) else {
        panic!("putaway rejected")
    };
    while sim.wms.tasks[tid.index()].status != TaskStatus::Assigned {
        sim.step();
    }
    let first = sim.wms.tasks[tid.index()].assigned_forklift;
    sim.fault_forklift(first, 20_000).unwrap();
    for _ in 0..12_000 {
        sim.step();
        if sim.wms.completed_putaways == 1 {
            break;
        }
    }
    assert_eq!(sim.wms.completed_putaways, 1);
    assert!(
        sim.engine
            .forklifts
            .is_faulted(first.index(), sim.engine.tick)
    );
    assert_ne!(sim.wms.tasks[tid.index()].assigned_forklift, first);
    assert_eq!(sim.engine.total_collisions, 0);

    let mut short = WarehouseSimulation::new(world.clone(), Default::default());
    let CommandAck::Accepted(tid) = short.submit_command(&WmsCommand::Putaway {
        command_id: 1,
        sku_id: 1,
        mass_kg: 500.0,
        velocity_class: VelocityClass::A,
        source_dock_id: "IN-01".into(),
        pallet_spec_id: world.pallets[0].id.clone(),
        target_address: None,
    }) else {
        panic!("putaway rejected")
    };
    while short.wms.tasks[tid.index()].status != TaskStatus::Assigned {
        short.step();
    }
    let keeper = short.wms.tasks[tid.index()].assigned_forklift;
    short.fault_forklift(keeper, 400).unwrap();
    for _ in 0..12_000 {
        short.step();
        if short.wms.completed_putaways == 1 {
            break;
        }
    }
    assert_eq!(short.wms.completed_putaways, 1);
    assert_eq!(short.wms.tasks[tid.index()].assigned_forklift, keeper);
}
