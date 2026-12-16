//! Compare a trained driving-school pilot with the deterministic pilot on
//! single-forklift putaways in a full warehouse.
//!
//! cargo run --release -p ovo-sim --example neural_probe -- MODEL.json [stride]
//! Set WATCH=1 to print every InsertForks tick of the first failing slot.
use ovo_schema::compiler::compile_layout;
use ovo_schema::generator::{MegaWarehouseConfig, mega_warehouse_spec};
use ovo_schema::spec::{VelocityClass, WmsCommand};
use ovo_sim::collision::SimView;
use ovo_sim::engine::ideal_dock_pose;
use ovo_sim::nn::{MlpModel, NeuralPilot};
use ovo_sim::pilot::DeterministicPilot;
use ovo_sim::simulation::WarehouseSimulation;
use ovo_sim::state::DockPhase;
use ovo_sim::traits::MotionPilot;
use ovo_sim::wms::{CommandAck, TaskStatus};
use std::sync::Arc;

fn main() {
    let mut args = std::env::args().skip(1);
    let model_path = args.next().expect("model path");
    let stride: usize = args.next().map_or(37, |s| s.parse().unwrap());
    let model = MlpModel::from_bytes(&std::fs::read(model_path).unwrap()).unwrap();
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
    let watch = std::env::var("WATCH").is_ok();
    let mut watched = false;
    let (mut ok, mut bad, mut insert_ticks) = (0, 0, 0u64);
    for &slot in world.slots.rack_slot_ids.iter().step_by(stride) {
        let mut sim = WarehouseSimulation::new(world.clone(), Default::default());
        sim.engine.config.parallel = false;
        sim.swap_pilot(Box::new(NeuralPilot::new(model.clone())));
        let neural = NeuralPilot::new(model.clone());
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
        let mut log = Vec::new();
        for _ in 0..8000 {
            if sim.engine.forklifts.dock_phase[0] == DockPhase::InsertForks {
                insert_ticks += 1;
                let tid = sim.wms.active_task_by_forklift[0];
                let task = &sim.wms.tasks[tid.index()];
                let view = SimView {
                    world: &sim.engine.world,
                    forklifts: &sim.engine.forklifts,
                    slots: &sim.engine.slots,
                    pallets: &sim.engine.pallets,
                    spatial: &sim.engine.spatial,
                };
                let route = sim.traffic.routes.first().and_then(|r| r.as_ref());
                let nn = neural.compute_command(view, 0, route, Some(task), 0.05);
                let det = DeterministicPilot.compute_command(view, 0, route, Some(task), 0.05);
                let target = if matches!(task.status, TaskStatus::Assigned | TaskStatus::PickingUp)
                {
                    task.source_slot
                } else {
                    task.target_slot
                };
                let dock = ideal_dock_pose(&world, &world.vehicles[0], target, 1.2);
                if std::env::var("OBS").is_ok() && sim.engine.tick.is_multiple_of(50) {
                    let mut obs = [0.0f32; ovo_sim::nn::MICRO_OBS_DIM];
                    let z = world.slots.pos_z[target.index()];
                    ovo_sim::nn::build_micro_observation(view, 0, dock, z, &mut obs);
                    println!("{}", serde_json::to_string(&obs.to_vec()).unwrap());
                }
                let f = &sim.engine.forklifts;
                log.push(format!(
                    "t={} local={:?} dyaw={:.3} v={:.2} st={:.2} nn=({:.2},{:.2}) det=({:.2},{:.2}) source={}",
                    sim.engine.tick,
                    dock.to_local(f.pose(0).position()),
                    ovo_schema::geom::angle_diff(dock.yaw, f.pose(0).yaw),
                    f.v_rear[0],
                    f.steer[0],
                    nn.target_v_rear,
                    nn.target_steer_rad,
                    det.target_v_rear,
                    det.target_steer_rad,
                    target == task.source_slot,
                ));
            }
            sim.step();
            if sim.wms.completed_putaways == 1 {
                break;
            }
        }
        if sim.wms.completed_putaways == 1 && sim.engine.total_collisions == 0 {
            ok += 1;
            continue;
        }
        bad += 1;
        eprintln!(
            "FAIL {} phase={:?} col={} pose={:?}",
            world.slots.addresses[slot.index()],
            sim.engine.forklifts.dock_phase[0],
            sim.engine.total_collisions,
            sim.engine.forklifts.pose(0),
        );
        if watch && !watched {
            watched = true;
            for line in log.iter().step_by(10).take(60) {
                eprintln!("  {line}");
            }
        }
    }
    eprintln!("ok={ok} bad={bad} insert_ticks={insert_ticks}");
}
