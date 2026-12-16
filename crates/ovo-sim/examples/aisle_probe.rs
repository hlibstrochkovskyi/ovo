use ovo_schema::compiler::compile_layout;
use ovo_schema::generator::{MegaWarehouseConfig, mega_warehouse_spec};
use ovo_schema::spec::{VelocityClass, WmsCommand};
use ovo_sim::simulation::WarehouseSimulation;
use ovo_sim::wms::CommandAck;
use std::collections::BTreeMap;
use std::sync::Arc;

fn main() {
    let mut args = std::env::args().skip(1);
    let aisle: f32 = args.next().map_or(3.9, |s| s.parse().unwrap());
    let levels: usize = args.next().map_or(5, |s| s.parse().unwrap());
    let stride: usize = args.next().map_or(61, |s| s.parse().unwrap());
    let cfg = MegaWarehouseConfig {
        width_m: 80.0,
        depth_m: 55.0,
        aisle_width_m: aisle,
        levels,
        forklift_count: 1,
        inbound_docks: 3,
        outbound_docks: 3,
        charger_count: 6,
        include_pillars: false,
        ..MegaWarehouseConfig::default()
    };
    let world = Arc::new(compile_layout(&mega_warehouse_spec(&cfg)).unwrap());
    let mut outcomes: BTreeMap<String, u32> = BTreeMap::new();
    let mut ticks = Vec::new();
    for &slot in world.slots.rack_slot_ids.iter().step_by(stride) {
        let mut sim = WarehouseSimulation::new(world.clone(), Default::default());
        sim.engine.config.parallel = false;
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
        let mut t = 0;
        while t < 8000 && sim.wms.completed_putaways == 0 {
            sim.step();
            t += 1;
        }
        let key = if sim.wms.completed_putaways == 1 && sim.engine.total_collisions == 0 {
            ticks.push(t);
            "ok".to_string()
        } else {
            let f = &sim.engine.forklifts;
            eprintln!(
                "FAIL {} level={} phase={:?} shield={} collisions={} pose={:?}",
                world.slots.addresses[slot.index()],
                world.slots.level_index[slot.index()],
                f.dock_phase[0],
                sim.engine.total_shield_interventions,
                sim.engine.total_collisions,
                f.pose(0),
            );
            format!("{:?}", f.dock_phase[0])
        };
        *outcomes.entry(key).or_default() += 1;
    }
    ticks.sort_unstable();
    let median = ticks.get(ticks.len() / 2).copied().unwrap_or(0);
    eprintln!("aisle={aisle} levels={levels} {outcomes:?} median_ticks={median}");
}
