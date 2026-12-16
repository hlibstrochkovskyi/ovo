use ovo_schema::compiler::compile_layout;
use ovo_schema::generator::{MegaWarehouseConfig, mega_warehouse_spec};
use ovo_schema::geom::Vec2;
use ovo_schema::spec::{VelocityClass, WmsCommand};
use ovo_sim::collision::{SimView, cast_virtual_lidar, forklift_front_obb, obstacle_clearance};
use ovo_sim::simulation::WarehouseSimulation;
use ovo_sim::wms::CommandAck;
use std::sync::Arc;

fn small_hub(forklifts: u32) -> WarehouseSimulation {
    let cfg = MegaWarehouseConfig {
        width_m: 80.0,
        depth_m: 55.0,
        aisle_width_m: 4.1,
        levels: 3,
        forklift_count: forklifts,
        inbound_docks: 3,
        outbound_docks: 3,
        charger_count: 6,
        include_pillars: false,
        ..MegaWarehouseConfig::default()
    };
    let world = Arc::new(compile_layout(&mega_warehouse_spec(&cfg)).unwrap());
    let mut sim = WarehouseSimulation::new(world, Default::default());
    sim.engine.config.parallel = false;
    sim
}

fn putaway(sim: &mut WarehouseSimulation, address: &str) {
    let command = WmsCommand::Putaway {
        command_id: 1,
        sku_id: 1,
        pallet_spec_id: sim.engine.world.pallets[0].id.clone(),
        mass_kg: 500.0,
        velocity_class: VelocityClass::A,
        source_dock_id: "IN-01".into(),
        target_address: Some(address.into()),
    };
    assert!(matches!(
        sim.submit_command(&command),
        CommandAck::Accepted(_)
    ));
}

fn closest_to_obstacles(sim: &WarehouseSimulation) -> f32 {
    let world = &sim.engine.world;
    let f = &sim.engine.forklifts;
    (0..f.len())
        .map(|i| {
            let spec = &world.vehicles[f.archetype_idx[i] as usize];
            let pose = f.pose(i);
            let carried = sim
                .engine
                .pallets
                .get(f.carried_pallet[i])
                .map(|r| &world.pallets[r.archetype_idx as usize]);
            obstacle_clearance(&sim.engine.obstacle_bodies, spec.chassis_obb(pose)).min(
                obstacle_clearance(
                    &sim.engine.obstacle_bodies,
                    forklift_front_obb(spec, pose, carried),
                ),
            )
        })
        .fold(f32::INFINITY, f32::min)
}

#[test]
fn forklift_detours_around_a_spill_on_its_route() {
    let mut sim = small_hub(1);
    let target = sim
        .engine
        .world
        .slots
        .rack_slot_ids
        .last()
        .copied()
        .unwrap();
    let address = sim.engine.world.slots.addresses[target.index()].clone();
    putaway(&mut sim, &address);
    let mut placed = None;
    for _ in 0..4000 {
        sim.step();
        if placed.is_none()
            && let Some(route) = &sim.traffic.routes[0]
            && route.cursor + 4 < route.nodes.len()
        {
            let topology = &sim.engine.world.topology;
            let a = topology.nodes[route.nodes[route.cursor + 3].index()].pos;
            let b = topology.nodes[route.nodes[route.cursor + 4].index()].pos;
            let mid = Vec2::new(0.5 * (a.x + b.x), 0.5 * (a.y + b.y));
            if mid.distance(sim.engine.forklifts.pose(0).position()) > 6.0
                && !topology.nodes[route.nodes[route.cursor + 3].index()]
                    .aisle_id
                    .is_valid()
            {
                placed = sim.place_obstacle(mid, Vec2::new(1.2, 1.2), 0.3, None).ok();
            }
        }
        if placed.is_some() {
            assert!(closest_to_obstacles(&sim) > 0.0);
        }
        if sim.wms.completed_putaways == 1 {
            break;
        }
    }
    assert!(placed.is_some(), "no obstacle could be placed on the route");
    assert_eq!(sim.wms.completed_putaways, 1);
    assert_eq!(sim.engine.total_collisions, 0);
    assert_eq!(sim.engine.obstacles.len(), 1);
}

#[test]
fn a_blocked_aisle_holds_its_job_until_the_spill_is_cleared() {
    let mut sim = small_hub(1);
    let world = sim.engine.world.clone();
    let target = world.slots.rack_slot_ids[world.slots.rack_slot_ids.len() / 2];
    let aisle = &world.topology.aisles[world.slots.aisle_id[target.index()].index()];
    putaway(&mut sim, &world.slots.addresses[target.index()]);
    let along = aisle.end_pos - aisle.start_pos;
    let approach = world.topology.nodes[world.slots.approach_node[target.index()].index()].pos;
    let id = sim
        .place_obstacle(
            approach,
            Vec2::new(1.6, aisle.width_m * 0.5),
            along.y.atan2(along.x),
            Some(2500),
        )
        .unwrap();
    assert!(sim.traffic.edge_blocked.iter().any(|&b| b));
    let mut cleared_at = None;
    for _ in 0..12000 {
        sim.step();
        assert!(closest_to_obstacles(&sim) > 0.0 || sim.engine.obstacles.is_empty());
        if cleared_at.is_none() && sim.engine.obstacles.is_empty() {
            cleared_at = Some(sim.engine.tick);
            assert!(sim.traffic.edge_blocked.iter().all(|&b| !b));
            assert_eq!(sim.wms.completed_putaways, 0);
            assert!(
                sim.engine.total_shield_interventions < 100,
                "forklift pushed against the spill {} times",
                sim.engine.total_shield_interventions
            );
        }
        if sim.wms.completed_putaways == 1 {
            break;
        }
    }
    assert_eq!(cleared_at, Some(2501));
    assert_eq!(
        sim.wms.completed_putaways, 1,
        "obstacle {id} never released the job"
    );
    assert_eq!(sim.engine.total_collisions, 0);
}

#[test]
fn obstacles_are_validated_seen_by_lidar_and_cleared_by_id() {
    let mut sim = small_hub(1);
    let pose = sim.engine.forklifts.pose(0);
    let size = Vec2::new(1.0, 1.0);
    assert_eq!(
        sim.place_obstacle(pose.position(), size, 0.0, None),
        Err("obstacle is too close to a forklift")
    );
    let ahead = pose.to_world(Vec2::new(4.0, 0.0));
    for bad in [
        Vec2::new(0.0, 1.0),
        Vec2::new(13.0, 1.0),
        Vec2::new(f32::NAN, 1.0),
    ] {
        assert!(sim.place_obstacle(ahead, bad, 0.0, None).is_err());
    }
    assert!(sim.place_obstacle(ahead, size, 0.0, Some(0)).is_err());
    assert!(
        sim.place_obstacle(Vec2::new(-50.0, -50.0), size, 0.0, None)
            .is_err()
    );
    let hash = sim.engine.state_hash();
    let id = sim.place_obstacle(ahead, size, 0.0, None).unwrap();
    assert_ne!(sim.engine.state_hash(), hash);
    let view = SimView {
        world: &sim.engine.world,
        forklifts: &sim.engine.forklifts,
        slots: &sim.engine.slots,
        pallets: &sim.engine.pallets,
        spatial: &sim.engine.spatial,
        obstacles: &sim.engine.obstacle_bodies,
    };
    let rays = cast_virtual_lidar::<32>(view, 0, 15.0);
    assert!((rays[0] - 3.5).abs() < 0.1, "front ray {}", rays[0]);
    assert_eq!(sim.clear_obstacle(id + 1), Err("unknown obstacle"));
    sim.clear_obstacle(id).unwrap();
    assert!(sim.engine.obstacles.is_empty());
    assert!(sim.traffic.edge_blocked.iter().all(|&b| !b));
    assert_eq!(sim.engine.state_hash(), hash);
}

#[test]
fn hub_traffic_waits_short_of_a_road_closure_and_recovers() {
    let world =
        Arc::new(compile_layout(&mega_warehouse_spec(&MegaWarehouseConfig::hub())).unwrap());
    let mut sim = WarehouseSimulation::new(world.clone(), Default::default());
    for id in 1..=24u64 {
        sim.enqueue_inbound(&WmsCommand::Putaway {
            command_id: id,
            sku_id: id as u32,
            pallet_spec_id: world.pallets[0].id.clone(),
            mass_kg: 500.0,
            velocity_class: VelocityClass::A,
            source_dock_id: format!("IN-{:02}", (id - 1) % 6),
            target_address: None,
        })
        .unwrap();
    }
    while sim.engine.tick < 640 {
        sim.step();
    }
    let id = sim
        .place_obstacle(Vec2::new(40.0, 12.5), Vec2::new(4.0, 2.4), 0.0, None)
        .unwrap();
    let shield_before = sim.engine.total_shield_interventions;
    while sim.engine.tick < 8000 {
        sim.step();
    }
    assert!(
        sim.wms.completed_putaways >= 4,
        "the closure stopped the hub: {} putaways",
        sim.wms.completed_putaways
    );
    let pushed = sim.engine.total_shield_interventions - shield_before;
    assert!(
        pushed < 400,
        "forklifts pushed against the closure {pushed} times"
    );
    assert_eq!(sim.engine.total_collisions, 0);
    sim.clear_obstacle(id).unwrap();
    let stored = sim.wms.completed_putaways;
    while sim.engine.tick < 16000 && sim.wms.completed_putaways < 24 {
        sim.step();
    }
    assert!(
        sim.wms.completed_putaways >= stored + 4,
        "only {stored} -> {} putaways after reopening",
        sim.wms.completed_putaways
    );
    assert_eq!(sim.engine.total_collisions, 0);
}

#[test]
fn a_loaded_pallet_is_reslotted_when_its_cell_is_cut_off() {
    let mut sim = small_hub(1);
    let world = sim.engine.world.clone();
    let command = WmsCommand::Putaway {
        command_id: 1,
        sku_id: 7,
        pallet_spec_id: world.pallets[0].id.clone(),
        mass_kg: 500.0,
        velocity_class: VelocityClass::A,
        source_dock_id: "IN-01".into(),
        target_address: None,
    };
    let CommandAck::Accepted(tid) = sim.submit_command(&command) else {
        panic!("putaway rejected")
    };
    while sim.wms.tasks[tid.index()].status != ovo_sim::wms::TaskStatus::InTransitLoaded {
        sim.step();
        assert!(sim.engine.tick < 4000, "pallet never picked");
    }
    let first = sim.wms.tasks[tid.index()].target_slot;
    let approach = world.topology.nodes[world.slots.approach_node[first.index()].index()].pos;
    sim.place_obstacle(approach, Vec2::new(1.6, 1.6), 0.0, None)
        .unwrap();
    while sim.wms.completed_putaways == 0 {
        sim.step();
        assert!(sim.engine.tick < 12000, "pallet never stored");
    }
    let stored = sim.wms.tasks[tid.index()].target_slot;
    assert_ne!(stored, first);
    assert_eq!(sim.wms.retargeted_putaways, 1);
    assert_eq!(
        sim.engine.slots.occupancy[first.index()],
        ovo_sim::state::SlotOccupancy::Empty
    );
    assert_eq!(
        sim.engine.slots.occupancy[stored.index()],
        ovo_sim::state::SlotOccupancy::Occupied
    );
    assert_eq!(sim.engine.total_collisions, 0);
}

#[test]
fn obstacles_cannot_land_in_racks_or_on_stored_pallets() {
    let mut sim = small_hub(1);
    let world = sim.engine.world.clone();
    assert_eq!(
        sim.place_obstacle(world.bays[0].obb.center, Vec2::new(0.5, 0.5), 0.0, None),
        Err("obstacle overlaps a rack")
    );
    let target = world.slots.rack_slot_ids[0];
    putaway(&mut sim, &world.slots.addresses[target.index()]);
    let source = sim.wms.tasks[0].source_slot;
    assert!(
        sim.place_obstacle(world.slots.position(source), Vec2::new(0.4, 0.4), 0.0, None)
            .is_err()
    );
}

#[test]
fn a_low_battery_forklift_skips_a_cut_off_charger() {
    let mut sim = small_hub(1);
    let world = sim.engine.world.clone();
    let cap = world.vehicles[sim.engine.forklifts.archetype_idx[0] as usize].battery_capacity_wh;
    sim.engine.forklifts.battery_wh[0] = f64::from(cap) * 0.1;
    let pos = sim.engine.forklifts.pose(0).position();
    let nearest = world
        .chargers
        .iter()
        .min_by(|a, b| {
            a.pose
                .position()
                .distance(pos)
                .total_cmp(&b.pose.position().distance(pos))
        })
        .unwrap();
    let approach = world.topology.nodes[nearest.approach_node.index()].pos;
    sim.place_obstacle(approach, Vec2::new(1.0, 1.0), 0.0, None)
        .unwrap();
    for _ in 0..40 {
        sim.step();
    }
    let tid = sim.wms.active_task_by_forklift[0];
    let task = sim.wms.tasks[tid.index()];
    assert_eq!(task.kind, ovo_sim::wms::TaskKind::Charge);
    assert_ne!(task.charger_id, nearest.id);
}

#[test]
fn a_long_breakdown_keeps_a_parking_trip_with_its_forklift() {
    let mut sim = small_hub(1);
    let target = sim.engine.world.slots.rack_slot_ids[0];
    let address = sim.engine.world.slots.addresses[target.index()].clone();
    putaway(&mut sim, &address);
    while sim.wms.completed_putaways == 0 {
        sim.step();
        assert!(sim.engine.tick < 6000, "putaway never finished");
    }
    let parking = loop {
        sim.step();
        let tid = sim.wms.active_task_by_forklift[0];
        if let Some(t) = sim.wms.tasks.get(tid.index())
            && t.kind == ovo_sim::wms::TaskKind::EvacuateToParking
        {
            break tid;
        }
        assert!(sim.engine.tick < 8000, "forklift never headed to parking");
    };
    sim.fault_forklift(ovo_schema::ids::ForkliftId::new(0), 2000)
        .unwrap();
    for _ in 0..40 {
        sim.step();
    }
    assert!(sim.wms.pending_task_ids.is_empty());
    assert_eq!(sim.wms.active_task_by_forklift[0], parking);
}

#[test]
fn a_box_beside_the_cell_reslots_the_pallet_instead_of_trapping_the_truck() {
    let mut sim = small_hub(1);
    let world = sim.engine.world.clone();
    let command = WmsCommand::Putaway {
        command_id: 1,
        sku_id: 7,
        pallet_spec_id: world.pallets[0].id.clone(),
        mass_kg: 500.0,
        velocity_class: VelocityClass::A,
        source_dock_id: "IN-01".into(),
        target_address: None,
    };
    let CommandAck::Accepted(tid) = sim.submit_command(&command) else {
        panic!("putaway rejected")
    };
    while sim.wms.tasks[tid.index()].status != ovo_sim::wms::TaskStatus::InTransitLoaded {
        sim.step();
        assert!(sim.engine.tick < 4000, "pallet never picked");
    }
    let first = sim.wms.tasks[tid.index()].target_slot;
    let approach = world.topology.nodes[world.slots.approach_node[first.index()].index()].pos;
    let toward = (world.slots.position(first) - approach).normalized();
    sim.place_obstacle(
        Vec2::new(approach.x + toward.x, approach.y + toward.y),
        Vec2::new(0.4, 0.4),
        0.0,
        None,
    )
    .unwrap();
    while sim.wms.completed_putaways == 0 {
        sim.step();
        assert!(sim.engine.tick < 12000, "pallet never stored");
    }
    assert_ne!(sim.wms.tasks[tid.index()].target_slot, first);
    assert!(sim.engine.total_shield_interventions < 200);
    assert_eq!(sim.engine.total_collisions, 0);
}

#[test]
fn a_pinned_putaway_waits_while_its_cell_is_cut_off() {
    let mut sim = small_hub(1);
    let world = sim.engine.world.clone();
    let target = world.slots.rack_slot_ids[world.slots.rack_slot_ids.len() / 2];
    let approach = world.topology.nodes[world.slots.approach_node[target.index()].index()].pos;
    let toward = (world.slots.position(target) - approach).normalized();
    let id = sim
        .place_obstacle(
            Vec2::new(approach.x + toward.x, approach.y + toward.y),
            Vec2::new(0.4, 0.4),
            0.0,
            None,
        )
        .unwrap();
    putaway(&mut sim, &world.slots.addresses[target.index()]);
    for _ in 0..400 {
        sim.step();
    }
    assert_eq!(sim.wms.pending_task_ids.len(), 1);
    assert!(!sim.engine.forklifts.carried_pallet[0].is_valid());
    sim.clear_obstacle(id).unwrap();
    while sim.wms.completed_putaways == 0 {
        sim.step();
        assert!(sim.engine.tick < 10000, "pallet never stored");
    }
    assert!(sim.wms.pinned_targets.is_empty());
}
