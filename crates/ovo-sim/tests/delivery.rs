use ovo_schema::compiler::compile_layout;
use ovo_schema::generator::driving_school_spec;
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
            sim.wms.completed_putaways, 1,
            "{address} stalled in {:?}",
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
