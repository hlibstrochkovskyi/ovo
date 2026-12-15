use ovo_schema::compiler::compile_layout;
use ovo_schema::generator::{MegaWarehouseConfig, driving_school_spec, mega_warehouse_spec};
use ovo_schema::spec::{VelocityClass, WmsCommand};
use ovo_sim::simulation::WarehouseSimulation;
use ovo_sim::state::{PalletLocation, SlotOccupancy};
use ovo_sim::wms::CommandAck;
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
    for (fleet, orders, budget, floor) in [
        (4, 3, 4800, 3),
        (16, 2, 4800, 2),
        (8, 6, 12000, 5),
        (16, 12, 20000, 8),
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
            assert!(id >= 3 || matches!(ack, CommandAck::Accepted(_)));
        }

        for _ in 0..budget {
            sim.step();
            if sim.wms.completed_putaways == u64::from(orders) {
                break;
            }
        }
        assert!(
            sim.wms.completed_putaways >= floor,
            "fleet={fleet} completed={}",
            sim.wms.completed_putaways
        );
        assert_eq!(sim.engine.total_collisions, 0);
        let done = sim.wms.tasks.iter().filter(|t| {
            t.status == ovo_sim::wms::TaskStatus::Completed && t.target_slot.is_valid()
        });
        for task in done {
            assert_eq!(
                sim.engine.slots.pallet_id[task.target_slot.index()],
                task.pallet_id
            );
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
