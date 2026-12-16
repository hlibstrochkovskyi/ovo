use ovo_schema::compiler::compile_layout;
use ovo_schema::generator::{MegaWarehouseConfig, mega_warehouse_spec};
use ovo_schema::spec::{VelocityClass, WmsCommand};
use ovo_sim::nn::{MICRO_OBS_DIM, MlpModel, NeuralPilot};
use ovo_sim::simulation::WarehouseSimulation;
use ovo_sim::state::DockPhase;
use ovo_sim::wms::CommandAck;
use std::sync::Arc;

const PILOT: &[u8] = include_bytes!("../../../models/driving_school_pilot.json");

/// The shipped driving-school checkpoint was trained only in the school arena.
/// It must still pick pallets up at warehouse inbound docks, whose open floor
/// looks nothing like the school's rack aisles, and set them down in racks.
#[test]
fn shipped_school_pilot_completes_warehouse_putaways() {
    let model = MlpModel::from_bytes(PILOT).unwrap();
    model.check_shape(MICRO_OBS_DIM, 2, 256).unwrap();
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
    let slots = &world.slots.rack_slot_ids;
    for &slot in [slots[0], slots[slots.len() / 2 + 7], slots[slots.len() - 1]].iter() {
        let mut sim = WarehouseSimulation::new(world.clone(), Default::default());
        sim.engine.config.parallel = false;
        sim.swap_pilot(Box::new(NeuralPilot::new(model.clone())));
        let command = WmsCommand::Putaway {
            command_id: 1,
            sku_id: 1,
            pallet_spec_id: world.pallets[0].id.clone(),
            mass_kg: 500.0,
            velocity_class: VelocityClass::A,
            source_dock_id: "IN-01".into(),
            target_address: Some(world.slots.addresses[slot.index()].clone()),
        };
        assert!(matches!(
            sim.submit_command(&command),
            CommandAck::Accepted(_)
        ));
        let mut insert_ticks = 0;
        for _ in 0..8000 {
            insert_ticks += u32::from(sim.engine.forklifts.dock_phase[0] == DockPhase::InsertForks);
            sim.step();
            if sim.wms.completed_putaways == 1 {
                break;
            }
        }
        let address = &world.slots.addresses[slot.index()];
        assert_eq!(sim.wms.completed_putaways, 1, "{address}");
        assert_eq!(sim.engine.total_collisions, 0, "{address}");
        assert!(
            insert_ticks > 0 && insert_ticks < 400,
            "{address}: {insert_ticks}"
        );
    }
}
