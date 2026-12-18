use ovo_schema::compiler::compile_layout;
use ovo_schema::generator::{MegaWarehouseConfig, mega_warehouse_spec};
use ovo_schema::spec::{VelocityClass, WmsCommand};
use ovo_sim::nn::{MICRO_OBS_DIM, MlpModel, NeuralPilot};
use ovo_sim::simulation::WarehouseSimulation;
use ovo_sim::state::DockPhase;
use ovo_sim::wms::CommandAck;
use std::sync::Arc;

const PILOT: &[u8] = include_bytes!("../../../models/driving_school_pilot.json");
const WAREHOUSE_PILOT: &[u8] = include_bytes!("../../../models/warehouse_pilot.json");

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

#[test]
fn unified_warehouse_pilot_completes_multi_truck_wave_shift() {
    use ovo_sim::shift::ShiftPlan;
    use ovo_sim::shift::operations::OperationsPlan;
    let model = MlpModel::from_bytes(WAREHOUSE_PILOT).unwrap();
    model.check_shape(MICRO_OBS_DIM, 2, 256).unwrap();
    let cfg = MegaWarehouseConfig {
        forklift_count: 8,
        ..MegaWarehouseConfig::hub()
    };
    let world = Arc::new(compile_layout(&mega_warehouse_spec(&cfg)).unwrap());
    let mut sim = WarehouseSimulation::new(world, Default::default());
    sim.engine.config.parallel = false;
    sim.swap_pilot(Box::new(NeuralPilot::new(model)));
    sim.start_shift(ShiftPlan {
        hours: 0.12,
        start_hour: 9.0,
        inbound_per_hour: 40.0,
        outbound_per_hour: 60.0,
        initial_fill: 0.25,
        skus: 40,
        seed: 7,
        operations: Some(OperationsPlan {
            wave_minutes: 3,
            burst_share: 0.6,
            ..Default::default()
        }),
    })
    .unwrap();
    for _ in 0..10000 {
        sim.step();
    }
    assert!(sim.wms.completed_putaways >= 2);
    assert!(sim.wms.completed_orders >= 2);
    assert_eq!(sim.engine.total_collisions, 0);
}
