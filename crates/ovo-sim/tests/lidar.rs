use ovo_schema::compiler::compile_layout;
use ovo_schema::generator::{MegaWarehouseConfig, mega_warehouse_spec};
use ovo_schema::ids::{SlotId, TaskId};
use ovo_schema::spec::VelocityClass;
use ovo_sim::collision::{LIDAR_HEIGHT_M, LIDAR_RANGE_M, SimView, lidar_scan};
use ovo_sim::simulation::WarehouseSimulation;

fn hub() -> WarehouseSimulation {
    let world = compile_layout(&mega_warehouse_spec(&MegaWarehouseConfig::hub())).unwrap();
    let mut sim = WarehouseSimulation::new(world.into(), Default::default());
    // Forklift 016 in the original peak-shift recording, tick 4312.
    let f = &mut sim.engine.forklifts;
    f.x[16] = 79.11261;
    f.y[16] = 11.009165;
    f.yaw[16] = -0.0048899315;
    sim.engine.spatial.rebuild(&f.x, &f.y);
    sim
}

fn scan(sim: &WarehouseSimulation) -> [f32; 32] {
    let e = &sim.engine;
    let view = SimView {
        world: &e.world,
        forklifts: &e.forklifts,
        slots: &e.slots,
        pallets: &e.pallets,
        spatial: &e.spatial,
        obstacles: &e.obstacle_bodies,
    };
    let ranges = lidar_scan(view, 16);
    let mut obs = [0.; ovo_sim::nn::MICRO_OBS_DIM];
    ovo_sim::nn::build_micro_observation(view, 16, e.forklifts.pose(16), 0., &mut obs);
    for (&range, &feature) in ranges.iter().zip(&obs[20..]) {
        assert!((range - feature * LIDAR_RANGE_M).abs() < 1e-5);
    }
    ranges
}

#[test]
fn rack_load_blocks_the_scan_from_placement_until_pickup() {
    let mut sim = hub();
    let slots = &sim.engine.world.slots;
    let low = slots.lookup_address("Z1-A000-B022R-L00-P01").unwrap();
    let high = slots.lookup_address("Z1-A000-B022R-L01-P01").unwrap();
    let clear = scan(&sim)[8];
    assert!(clear > 5.0);
    let upper = sim
        .engine
        .pallets
        .spawn(0, 1, 500., VelocityClass::A, high, 0);
    assert!(sim.engine.slots.commit_place(high, upper));
    assert!(sim.engine.slots.reserve_inbound(low, TaskId::new(1)));
    assert_eq!(scan(&sim)[8], clear);
    let load = sim
        .engine
        .pallets
        .spawn(0, 2, 500., VelocityClass::A, low, 0);
    assert!(sim.engine.slots.commit_place(low, load));
    let hit = scan(&sim)[8];
    assert!((hit - 4.941).abs() < 0.001, "measured {hit} m");
    assert!(sim.engine.slots.reserve_outbound(low, TaskId::new(2)));
    assert_eq!(scan(&sim)[8], hit);
    assert_eq!(sim.engine.slots.commit_pick(low), load);
    assert_eq!(scan(&sim)[8], clear);
}

#[test]
fn own_load_masks_forward_rays_only_at_scan_height() {
    let mut sim = hub();
    let clear = scan(&sim);
    let load = sim
        .engine
        .pallets
        .spawn(0, 1, 500., VelocityClass::A, SlotId::INVALID, 0);
    sim.engine.forklifts.carried_pallet[16] = load;
    sim.engine.forklifts.mast_tilt_deg[16] = -3.5;
    let spec = &sim.engine.world.vehicles[sim.engine.forklifts.archetype_idx[16] as usize];
    let near = spec.front_overhang_m + LIDAR_HEIGHT_M * (-3.5_f32).to_radians().tan();
    let loaded = scan(&sim);
    assert!((loaded[0] - near).abs() < 1e-5);
    assert_eq!(loaded[16], clear[16]);
    sim.engine.forklifts.mast_h[16] = 1.5;
    assert_eq!(scan(&sim), clear);
}

#[test]
fn raising_a_nearby_load_reveals_the_other_chassis() {
    let mut sim = hub();
    let e = &mut sim.engine;
    let f = &mut e.forklifts;
    f.yaw[16] = 0.0;
    f.x[0] = f.x[16] + 5.0;
    f.y[0] = f.y[16];
    f.yaw[0] = std::f32::consts::PI;
    f.mast_tilt_deg[0] = 0.;
    f.carried_pallet[0] = e
        .pallets
        .spawn(0, 1, 500., VelocityClass::A, SlotId::INVALID, 0);
    e.spatial.rebuild(&f.x, &f.y);
    let body = 5.0 - e.world.vehicles[f.archetype_idx[0] as usize].front_overhang_m;
    let load = body - e.world.pallets[0].length_m;
    assert!((scan(&sim)[0] - load).abs() < 1e-5);
    sim.engine.forklifts.mast_h[0] = 2.0;
    assert!((scan(&sim)[0] - body).abs() < 1e-5);
}

#[test]
fn dock_pallet_can_extend_into_range_even_when_its_center_is_outside() {
    let mut sim = hub();
    let e = &mut sim.engine;
    let slots = &e.world.slots;
    let slot = slots.lookup_address("IN-03-S01").unwrap();
    let i = slot.index();
    let f = &mut e.forklifts;
    f.x[16] = slots.pos_x[i];
    f.y[16] = slots.pos_y[i] + LIDAR_RANGE_M + 0.25;
    f.yaw[16] = -std::f32::consts::FRAC_PI_2;
    e.spatial.rebuild(&f.x, &f.y);
    let load = e.pallets.spawn(0, 1, 500., VelocityClass::A, slot, 0);
    assert!(e.slots.commit_place(slot, load));
    let expected = LIDAR_RANGE_M + 0.25 - e.world.pallets[0].length_m * 0.5;
    assert!((scan(&sim)[0] - expected).abs() < 1e-4);
}
