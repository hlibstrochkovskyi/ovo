use ovo_schema::compiler::compile_layout;
use ovo_schema::generator::{MegaWarehouseConfig, driving_school_spec, mega_warehouse_spec};
use ovo_schema::spec::{VelocityClass, WmsCommand};
use ovo_sim::engine::SimConfig;
use ovo_sim::simulation::WarehouseSimulation;
use ovo_sim::simulation::inbound::{InboundError, InboundStatus, MAX_WAITING_PER_DOCK};
use ovo_sim::state::{PalletLocation, SlotOccupancy, status_flags};
use std::collections::HashSet;
use std::sync::Arc;

fn warehouse(fleet: u32) -> WarehouseSimulation {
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
        ..Default::default()
    };
    WarehouseSimulation::new(
        Arc::new(compile_layout(&mega_warehouse_spec(&cfg)).unwrap()),
        SimConfig {
            parallel: false,
            ..Default::default()
        },
    )
}

fn put(sim: &WarehouseSimulation, id: u64, dock: &str) -> WmsCommand {
    WmsCommand::Putaway {
        command_id: id,
        sku_id: id as u32,
        pallet_spec_id: sim.engine.world.pallets[0].id.clone(),
        mass_kg: 500.0,
        velocity_class: VelocityClass::A,
        source_dock_id: dock.into(),
        target_address: None,
    }
}

#[test]
fn a_burst_larger_than_all_docks_drains_exactly_once() {
    let mut sim = warehouse(12);
    for id in 1..=24 {
        let c = put(&sim, id, &format!("IN-{:02}", (id - 1) % 3));
        assert_eq!(sim.enqueue_inbound(&c), Ok(true));
        assert_eq!(sim.enqueue_inbound(&c), Ok(false));
    }
    assert!(sim.engine.pallets.records.is_empty());
    assert_eq!(sim.inbound_waiting(), 24);
    sim.step();
    assert_eq!(sim.inbound_waiting(), 21);
    assert_eq!(sim.engine.pallets.records.len(), 3);
    for _ in 1..36000 {
        if sim.wms.completed_putaways == 24 {
            break;
        }
        sim.step();
    }
    assert_eq!(sim.wms.completed_putaways, 24);
    assert_eq!(sim.engine.total_collisions, 0);
    assert_eq!(sim.inbound_waiting(), 0);
    assert_eq!(sim.engine.pallets.records.len(), 24);
    assert_eq!(
        sim.wms.slot_index.free_rack_count() + 24,
        sim.engine.world.slots.rack_slot_ids.len()
    );
    let mut targets = HashSet::new();
    for (i, dock) in sim.inbound_docks().iter().enumerate() {
        assert_eq!(dock.completed, 8);
        assert!(dock.active_command.is_none());
        let mut next = 0;
        for id in (i as u64 + 1..=24).step_by(3) {
            let r = sim.inbound_receipt(id).unwrap();
            assert_eq!(r.status, InboundStatus::Completed);
            assert!(r.admitted_tick.unwrap() >= next);
            next = (r.admitted_tick.unwrap() + 1600).max(r.completed_tick.unwrap() + 1);
            let task = &sim.wms.tasks[r.task_id.unwrap().index()];
            assert_eq!(task.sku_id, id as u32);
            assert!(targets.insert(task.target_slot));
            assert_eq!(
                sim.engine.slots.pallet_id[task.target_slot.index()],
                task.pallet_id
            );
            let pallet = sim.engine.pallets.get(task.pallet_id).unwrap();
            assert_eq!(pallet.location, PalletLocation::InSlot);
            assert_eq!(pallet.holder_slot, task.target_slot);
            assert!(!pallet.reserved_by_task.is_valid());
        }
    }
    assert_eq!(sim.enqueue_inbound(&put(&sim, 1, "IN-00")), Ok(false));
    assert_eq!(sim.cancel_inbound(1), Err(InboundError::AlreadyAdmitted));
}

#[test]
fn blocked_address_stays_in_one_queue_and_other_docks_progress() {
    let mut sim = warehouse(4);
    let slot = sim.engine.world.slots.rack_slot_ids[0];
    let pid = sim
        .engine
        .pallets
        .spawn(0, 7, 500.0, VelocityClass::A, slot, 0);
    sim.engine.slots.commit_place(slot, pid);
    sim.wms.slot_index.mark_occupied(slot, 7);
    let mut first = put(&sim, 1, "IN-00");
    if let WmsCommand::Putaway { target_address, .. } = &mut first {
        *target_address = Some(sim.engine.world.slots.addresses[slot.index()].clone());
    }
    sim.enqueue_inbound(&first).unwrap();
    sim.enqueue_inbound(&put(&sim, 2, "IN-00")).unwrap();
    sim.enqueue_inbound(&put(&sim, 3, "IN-01")).unwrap();
    for _ in 0..50 {
        sim.step();
    }
    assert_eq!(sim.inbound_waiting(), 2);
    assert_eq!(
        sim.inbound_receipt(3).unwrap().status,
        InboundStatus::Admitted
    );
    assert!(sim.wms.waiting_for_vacancy.is_empty());
    assert_eq!(sim.engine.pallets.records.len(), 2);
    assert_eq!(sim.cancel_inbound(1), Ok(true));
    assert_eq!(sim.cancel_inbound(1), Ok(false));
    sim.step();
    assert_eq!(
        sim.inbound_receipt(1).unwrap().status,
        InboundStatus::Cancelled
    );
    assert_eq!(
        sim.inbound_receipt(2).unwrap().status,
        InboundStatus::Admitted
    );
    assert_eq!(sim.engine.slots.pallet_id[slot.index()], pid);
    assert_eq!(
        sim.engine.slots.occupancy[slot.index()],
        SlotOccupancy::Occupied
    );
    assert_eq!(sim.inbound_waiting(), 0);
}

#[test]
fn invalid_full_and_conflicting_requests_do_not_mutate_inventory() {
    let mut sim = warehouse(4);
    assert_eq!(
        sim.enqueue_inbound(&put(&sim, 1, "OUT-00")),
        Err(InboundError::InvalidAddress)
    );
    let mut invalid = put(&sim, 1, "IN-00");
    if let WmsCommand::Putaway { mass_kg, .. } = &mut invalid {
        *mass_kg = f32::NAN;
    }
    assert_eq!(sim.enqueue_inbound(&invalid), Err(InboundError::OutOfSpec));
    for id in 1..=MAX_WAITING_PER_DOCK as u64 {
        sim.enqueue_inbound(&put(&sim, id, "IN-00")).unwrap();
    }
    assert_eq!(
        sim.enqueue_inbound(&put(&sim, 1, "IN-01")),
        Err(InboundError::IdConflict)
    );
    assert_eq!(
        sim.enqueue_inbound(&put(&sim, 999, "IN-00")),
        Err(InboundError::QueueFull)
    );
    assert!(sim.inbound_receipt(999).is_none());
    assert_eq!(sim.inbound_waiting(), MAX_WAITING_PER_DOCK);
    assert!(sim.engine.pallets.records.is_empty());
    assert!(sim.wms.tasks.is_empty());
    assert!(
        sim.engine
            .slots
            .occupancy
            .iter()
            .all(|&s| s == SlotOccupancy::Empty)
    );
}

#[test]
fn service_interval_uses_simulation_time_even_when_storage_finishes_early() {
    let mut spec = driving_school_spec(4.2);
    spec.docks[0].throughput_pallets_per_hr = 18.0;
    let mut sim =
        WarehouseSimulation::new(Arc::new(compile_layout(&spec).unwrap()), Default::default());
    for id in 1..=2 {
        sim.enqueue_inbound(&put(&sim, id, "DS-IN")).unwrap();
    }
    for _ in 0..4000 {
        sim.step();
    }
    assert_eq!(sim.wms.completed_putaways, 1);
    assert_eq!(
        sim.inbound_receipt(2).unwrap().status,
        InboundStatus::Queued
    );
    sim.step();
    assert_eq!(sim.inbound_receipt(2).unwrap().admitted_tick, Some(4000));
}

fn hub() -> WarehouseSimulation {
    WarehouseSimulation::new(
        Arc::new(compile_layout(&mega_warehouse_spec(&MegaWarehouseConfig::hub())).unwrap()),
        SimConfig {
            parallel: false,
            ..Default::default()
        },
    )
}

#[test]
fn shared_aprons_serve_oldest_requests_and_release_independent_docks() {
    let mut sim = hub();
    for (id, dock) in [(12, "IN-01"), (3, "IN-00"), (1, "IN-02"), (5, "IN-03")] {
        sim.enqueue_inbound(&put(&sim, id, dock)).unwrap();
    }
    sim.step();
    assert_eq!(sim.inbound_waiting(), 2);
    for id in [12, 5] {
        assert_eq!(
            sim.inbound_receipt(id).unwrap().status,
            InboundStatus::Admitted
        );
    }
    for id in [1, 3] {
        assert_eq!(
            sim.inbound_receipt(id).unwrap().status,
            InboundStatus::Queued
        );
    }
}

fn run_until_parked(sim: &mut WarehouseSimulation, orders: u64, limit: u64) {
    for _ in 0..limit {
        sim.step();
        if sim.wms.completed_putaways == orders
            && sim
                .wms
                .active_task_by_forklift
                .iter()
                .enumerate()
                .all(|(i, task)| {
                    !task.is_valid()
                        || sim.engine.forklifts.status_flags[i] & status_flags::CHARGING != 0
                })
        {
            return;
        }
    }
    panic!(
        "stored {}/{} pallets, {} trucks still moving or waiting",
        sim.wms.completed_putaways,
        orders,
        sim.wms
            .active_task_by_forklift
            .iter()
            .enumerate()
            .filter(|(i, task)| task.is_valid()
                && sim.engine.forklifts.status_flags[*i] & status_flags::CHARGING == 0)
            .count()
    );
}

#[test]
#[cfg_attr(debug_assertions, ignore = "long simulation with 180 trucks")]
fn mega_fleet_clears_a_wave_through_tight_aisles() {
    let cfg = MegaWarehouseConfig {
        aisle_width_m: 3.8,
        ..Default::default()
    };
    let mut sim = WarehouseSimulation::new(
        Arc::new(compile_layout(&mega_warehouse_spec(&cfg)).unwrap()),
        SimConfig {
            parallel: false,
            ..Default::default()
        },
    );
    let orders = 4 * u64::from(cfg.inbound_docks);
    for id in 1..=orders {
        let dock = format!("IN-{:02}", (id - 1) % u64::from(cfg.inbound_docks));
        sim.enqueue_inbound(&put(&sim, id, &dock)).unwrap();
    }
    run_until_parked(&mut sim, orders, 90000);
    assert_eq!(sim.engine.total_collisions, 0);
    assert_eq!(sim.inbound_waiting(), 0);
    assert!(
        sim.inbound_docks()
            .iter()
            .all(|d| d.completed == 4 && d.active_command.is_none())
    );
    assert_eq!(
        sim.wms.slot_index.free_rack_count() + orders as usize,
        sim.engine.world.slots.rack_slot_ids.len()
    );
}

#[test]
fn hub_stores_a_burst_clears_the_north_road_and_ships_a_wave() {
    use ovo_schema::ids::ForkliftId;
    let mut sim = hub();
    for id in 1..=24 {
        sim.enqueue_inbound(&put(&sim, id, &format!("IN-{:02}", (id - 1) % 6)))
            .unwrap();
    }
    run_until_parked(&mut sim, 24, 40000);
    assert_eq!(sim.wms.completed_putaways, 24);
    assert_eq!(sim.engine.total_collisions, 0);
    assert!(
        sim.inbound_docks()
            .iter()
            .all(|q| q.completed == 4 && q.active_command.is_none())
    );
    let mut charging = 0;
    for (i, &tid) in sim.wms.active_task_by_forklift.iter().enumerate() {
        let fid = ForkliftId::new(i as u32);
        if tid.is_valid() {
            assert_ne!(
                sim.engine.forklifts.status_flags[i] & status_flags::CHARGING,
                0,
                "agent {i}"
            );
            let charger = &sim.engine.world.chargers[sim.wms.tasks[tid.index()].charger_id.index()];
            let pose = sim.engine.forklifts.pose(i);
            assert!(ovo_schema::geom::angle_diff(pose.yaw, charger.pose.yaw).abs() < 0.1);
            assert_eq!(
                sim.traffic.occupied_groups(fid),
                &[sim.engine.world.topology.nodes[charger.approach_node.index()].conflict_group]
            );
            charging += 1;
        }
    }
    assert!(charging > 0);
    while sim.engine.tick < 36000 {
        sim.step();
    }
    let mut shipments = Vec::new();
    for i in 0..6 {
        let request = WmsCommand::Retrieve {
            command_id: 100 + i as u64,
            sku_id: i + 1,
            pallet_id: None,
            target_dock_id: format!("OUT-{i:02}"),
            sequence_index: i,
            deadline_tick: 56000,
        };
        let ovo_sim::wms::CommandAck::Accepted(tid) = sim.submit_command(&request) else {
            panic!("shipment {i} rejected")
        };
        shipments.push(tid);
    }
    for _ in 0..20000 {
        if sim.wms.completed_orders == 6 {
            break;
        }
        sim.step();
    }
    assert_eq!(sim.wms.completed_orders, 6);
    assert_eq!(sim.engine.total_collisions, 0);
    assert_eq!(
        sim.wms.slot_index.free_rack_count() + 18,
        sim.engine.world.slots.rack_slot_ids.len()
    );
    for tid in shipments {
        let task = &sim.wms.tasks[tid.index()];
        let pallet = sim.engine.pallets.get(task.pallet_id).unwrap();
        assert_eq!(pallet.location, PalletLocation::Shipped);
        assert!(
            !pallet.holder_slot.is_valid()
                && !pallet.holder_forklift.is_valid()
                && !pallet.reserved_by_task.is_valid()
        );
        for slot in [task.source_slot, task.target_slot] {
            assert_eq!(
                sim.engine.slots.occupancy[slot.index()],
                SlotOccupancy::Empty
            );
            assert!(!sim.engine.slots.pallet_id[slot.index()].is_valid());
        }
    }
}
