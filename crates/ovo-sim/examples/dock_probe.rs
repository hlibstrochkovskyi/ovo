use ovo_schema::compiler::compile_layout;
use ovo_schema::generator::{MegaWarehouseConfig, mega_warehouse_spec};
use ovo_schema::spec::{VelocityClass, WmsCommand};
use ovo_sim::simulation::WarehouseSimulation;
use ovo_sim::wms::CommandAck;
use std::sync::Arc;
fn main() {
    let stride: usize = std::env::args().nth(1).map_or(7, |s| s.parse().unwrap());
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
    let (mut ok, mut bad) = (0, 0);
    for &slot in world.slots.rack_slot_ids.iter().step_by(stride) {
        let mut sim = WarehouseSimulation::new(world.clone(), Default::default());
        sim.engine.config.parallel = false;
        let c = WmsCommand::Putaway {
            command_id: 1,
            sku_id: 1,
            pallet_spec_id: world.pallets[0].id.clone(),
            mass_kg: 500.0,
            velocity_class: VelocityClass::A,
            source_dock_id: "IN-01".into(),
            target_address: Some(world.slots.addresses[slot.index()].clone()),
        };
        assert!(matches!(sim.submit_command(&c), CommandAck::Accepted(_)));
        let watch = std::env::var("WATCH").ok();
        let mut prev = None;
        for t in 0..6000 {
            sim.step();
            if watch.as_deref() == Some(world.slots.addresses[slot.index()].as_str()) {
                let f = &sim.engine.forklifts;
                let ph = f.dock_phase[0];
                if t > 1000
                    && ph != ovo_sim::state::DockPhase::Transit
                    && (t % 10 == 0 || prev != Some(ph))
                {
                    let dock =
                        ovo_sim::engine::ideal_dock_pose(&world, &world.vehicles[0], slot, 1.2);
                    let tr = sim
                        .engine
                        .traces
                        .traces_for_agent(ovo_schema::ids::ForkliftId::new(0), 1)
                        .iter()
                        .map(|t| (t.tick, t.reason_code))
                        .collect::<Vec<_>>();
                    eprintln!(
                        "t={t} {ph:?} pose=({:.2},{:.2},{:.3}) v={:.2} st={:.2} mast={:.2} dock=({:.2},{:.2},{:.2}) local={:?} tr={tr:?}",
                        f.pose(0).x,
                        f.pose(0).y,
                        f.pose(0).yaw,
                        f.v_rear[0],
                        f.steer[0],
                        f.mast_h[0],
                        dock.x,
                        dock.y,
                        dock.yaw,
                        dock.to_local(f.pose(0).position())
                    );
                    prev = Some(ph);
                }
                if t > 4000 {
                    break;
                }
            }
            if sim.wms.completed_putaways == 1 {
                break;
            }
        }
        if sim.wms.completed_putaways == 1 && sim.engine.total_collisions == 0 {
            ok += 1;
        } else {
            bad += 1;
            let f = &sim.engine.forklifts;
            let tr = sim
                .engine
                .traces
                .traces_for_agent(ovo_schema::ids::ForkliftId::new(0), 2)
                .iter()
                .map(|t| (t.tick, t.reason_code))
                .collect::<Vec<_>>();
            eprintln!(
                "FAIL {} z={:.2} pose={:?} phase={:?} col={} tr={tr:?}",
                world.slots.addresses[slot.index()],
                world.slots.pos_z[slot.index()],
                f.pose(0),
                f.dock_phase[0],
                sim.engine.total_collisions
            );
        }
    }
    eprintln!("ok={ok} bad={bad}");
}
