use ovo_schema::compiler::compile_layout;
use ovo_schema::generator::{MegaWarehouseConfig, driving_school_spec, mega_warehouse_spec};
use ovo_schema::geom::{Aabb2, Obb2, Polygon2, Pose2D, Vec2, wrap_angle};
use ovo_schema::sdf::StaticSdf2D;
use ovo_schema::spec::{
    LayoutSpec, PalletSpec, VehicleSpec, VelocityClass, WheelConfig, WmsCommand,
};
use ovo_schema::validator::IssueCode;
use std::time::Instant;

#[test]
fn vdi2198_ast_matches_counterbalance_geometry() {
    let v3 = VehicleSpec::default_counterbalance_electric();
    let p = PalletSpec::eur_pallet();
    let ast3 = v3.vdi2198_ast_m(&p, 0.20);
    assert!(ast3 > 3.2 && ast3 < 4.2, "unexpected 3W Ast: {ast3}");

    let mut v4 = v3.clone();
    v4.wheels = WheelConfig::FourWheel;
    v4.max_steer_deg = 74.0;
    let b13_4 = v4.inner_pivot_offset_m();
    assert!(
        b13_4 > 0.70,
        "4W b13 must include half track width: {b13_4}"
    );
    let ast4 = v4.vdi2198_ast_m(&p, 0.20);
    assert!(ast4 > ast3, "4W Ast ({ast4}) must exceed 3W Ast ({ast3})");
}

#[test]
fn exact_euclidean_sdf_4099_grid_thin_pillar_and_grazing_ray() {
    let w = 4099usize;
    let h = 2usize;
    let res = 0.10f32;
    let mut solid = vec![false; w * h];
    solid[4097] = true;
    solid[4098] = true;
    let bounds = Aabb2::new(Vec2::ZERO, Vec2::new(w as f32 * res, h as f32 * res));
    let sdf = StaticSdf2D::build_from_occupancy(bounds, res, &solid, w, h).unwrap();
    let d = sdf.cell_distance_m(4098, 1);
    assert!(
        d <= 0.04,
        "expected conservative exact distance near 1 cell, got {d}"
    );

    let w2 = 100usize;
    let h2 = 100usize;
    let mut solid2 = vec![false; w2 * h2];
    for y in 49..51 {
        for x in 49..51 {
            solid2[y * w2 + x] = true;
        }
    }
    let sdf2 = StaticSdf2D::build_from_occupancy(
        Aabb2::new(Vec2::ZERO, Vec2::new(10.0, 10.0)),
        0.10,
        &solid2,
        w2,
        h2,
    )
    .unwrap();
    let box_hitting_pillar = Obb2::new(Vec2::new(5.0, 4.5), Vec2::new(1.2, 0.55), 0.0);
    assert!(
        sdf2.min_clearance_obb(box_hitting_pillar) <= 0.05,
        "thin pillar intrusion must be detected"
    );

    let mut solid3 = vec![false; 200 * 40];
    solid3[..200].fill(true);
    for y in 0..40 {
        solid3[y * 200 + 190] = true;
    }
    let sdf3 = StaticSdf2D::build_from_occupancy(
        Aabb2::new(Vec2::ZERO, Vec2::new(20.0, 4.0)),
        0.10,
        &solid3,
        200,
        40,
    )
    .unwrap();
    let hit = sdf3.raycast(Vec2::new(1.0, 0.20), Vec2::new(1.0, 0.0), 30.0);
    assert!(
        hit < 19.0,
        "grazing ray must not miss perpendicular wall: {hit}"
    );
}

#[test]
fn obb_sat_concave_notch_and_wrap_angle_safety() {
    let a = Obb2::new(Vec2::new(0.0, 0.0), Vec2::new(1.0, 0.5), 0.3);
    let b = Obb2::new(Vec2::new(1.5, 0.3), Vec2::new(1.0, 0.5), -0.4);
    let c = Obb2::new(Vec2::new(5.0, 5.0), Vec2::new(1.0, 0.5), 0.0);
    assert!(a.intersects_obb(b));
    assert!(!a.intersects_obb(c));

    let notched = Polygon2::from_arrays(&[
        [0.0, 0.0],
        [10.0, 0.0],
        [10.0, 10.0],
        [6.0, 10.0],
        [6.0, 4.0],
        [4.0, 4.0],
        [4.0, 10.0],
        [0.0, 10.0],
    ])
    .unwrap();
    let spanning = Obb2::new(Vec2::new(5.0, 5.5), Vec2::new(4.0, 4.5), 0.0);
    assert!(!notched.contains_obb(spanning));

    assert_eq!(wrap_angle(f32::INFINITY), 0.0);
    assert_eq!(wrap_angle(f32::NAN), 0.0);
    assert!(wrap_angle(1e12).is_finite());
}

#[test]
fn preflight_rejects_nan_negative_flue_and_bad_steer() {
    let mut bad_nan = driving_school_spec(4.2);
    bad_nan.vehicle_catalog[0].wheelbase_m = f32::NAN;
    assert!(compile_layout(&bad_nan).is_err());

    let mut bad_steer = driving_school_spec(4.2);
    bad_steer.vehicle_catalog[0].max_steer_deg = 120.0;
    assert!(compile_layout(&bad_steer).is_err());

    let mut bad_flue = mega_warehouse_spec(&MegaWarehouseConfig::default());
    bad_flue.zones[0]
        .storage_fill
        .as_mut()
        .unwrap()
        .rack
        .flue_gap_m = -10.0;
    assert!(compile_layout(&bad_flue).is_err());
}

#[test]
fn driving_school_validates_wide_and_rejects_narrow_aisle() {
    let wide = compile_layout(&driving_school_spec(4.2)).unwrap();
    assert!(
        wide.validation.is_valid(),
        "expected valid wide arena, issues: {:?}",
        wide.validation.issues
    );
    for e in &wide.topology.edges {
        assert!(e.conflict_group.index() < wide.topology.conflict_group_count as usize);
    }

    let narrow = compile_layout(&driving_school_spec(2.4)).unwrap();
    assert!(!narrow.validation.is_valid());
    assert!(
        narrow
            .validation
            .issues
            .iter()
            .any(|i| i.code == IssueCode::BaySweptCollision)
    );
}

#[test]
fn mega_warehouse_compiles_fast_clean_and_roundtrips_json() {
    let cfg = MegaWarehouseConfig {
        width_m: 190.0,
        depth_m: 120.0,
        g_shaped: false,
        aisle_width_m: 4.1,
        levels: 5,
        forklift_count: 140,
        inbound_docks: 10,
        outbound_docks: 10,
        charger_count: 32,
        include_pillars: true,
        sdf_resolution_m: 0.10,
    };
    let spec = mega_warehouse_spec(&cfg);
    let t0 = Instant::now();
    let world = compile_layout(&spec).unwrap();
    let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;

    assert!(
        world.validation.is_valid(),
        "{:?}",
        world.validation.issues.first()
    );
    assert!(world.slots.rack_slot_ids.len() > 20_000);
    assert_eq!(world.slots.len(), world.slots.address_index.len());
    assert_eq!(world.fleet_spawns.len(), 140);
    for e in &world.topology.edges {
        assert!(e.conflict_group.index() < world.topology.conflict_group_count as usize);
    }
    for i in 0..world.fleet_spawns.len() {
        for j in (i + 1)..world.fleet_spawns.len() {
            let d = world.fleet_spawns[i]
                .spawn_pose
                .position()
                .distance(world.fleet_spawns[j].spawn_pose.position());
            assert!(d > 1.2, "overlapping fleet spawns {i} and {j}: {d}");
        }
    }

    let g_cfg = MegaWarehouseConfig {
        g_shaped: true,
        width_m: 140.0,
        depth_m: 100.0,
        aisle_width_m: 4.1,
        levels: 4,
        forklift_count: 60,
        ..MegaWarehouseConfig::default()
    };
    let g_world = compile_layout(&mega_warehouse_spec(&g_cfg)).unwrap();
    assert_eq!(g_world.fleet_spawns.len(), 60);

    let ds_world = compile_layout(&driving_school_spec(4.2)).unwrap();
    let ds_json = serde_json::to_string(&ds_world).unwrap();
    let ds_back: ovo_schema::world::CompiledWorld = serde_json::from_str(&ds_json).unwrap();
    assert_eq!(ds_back.slots.len(), ds_world.slots.len());

    eprintln!(
        "mega compile (scanline+f64 EDT): {} rack slots, {} bays, {} nodes, sdf {:.2} MB, time {:.1} ms, errors={}",
        world.slots.rack_slot_ids.len(),
        world.bays.len(),
        world.topology.nodes.len(),
        world.static_sdf.memory_bytes() as f64 / 1e6,
        elapsed_ms,
        world.validation.error_count
    );
}

#[test]
fn layout_and_wms_commands_roundtrip_json_and_yaml() {
    let spec = driving_school_spec(4.0);
    let json = spec.to_json_pretty().unwrap();
    let back_json = LayoutSpec::from_json(&json).unwrap();
    assert_eq!(back_json.name, spec.name);

    let yaml = spec.to_yaml().unwrap();
    let back_yaml = LayoutSpec::from_yaml(&yaml).unwrap();
    assert_eq!(back_yaml.name, spec.name);

    let cmd = WmsCommand::Putaway {
        command_id: 42,
        sku_id: 1422394145,
        pallet_spec_id: "eur_1200x800".to_string(),
        mass_kg: 820.0,
        velocity_class: VelocityClass::A,
        source_dock_id: "IN-00".to_string(),
        target_address: Some("Z1-A000-B005R-L00-P01".to_string()),
    };
    let c_json = serde_json::to_string(&cmd).unwrap();
    let c_back: WmsCommand = serde_json::from_str(&c_json).unwrap();
    match c_back {
        WmsCommand::Putaway {
            sku_id,
            target_address,
            ..
        } => {
            assert_eq!(sku_id, 1422394145);
            assert_eq!(target_address.as_deref(), Some("Z1-A000-B005R-L00-P01"));
        }
        _ => panic!("unexpected variant"),
    }

    let p = Pose2D::new(1.0, 2.0, 0.5);
    let w = p.to_world(Vec2::new(1.0, 0.0));
    let l = p.to_local(w);
    assert!((l.x - 1.0).abs() < 1e-5 && l.y.abs() < 1e-5);
}

#[test]
fn rejects_overlapping_forks_blocked_spawns_and_reversed_charge_bounds() {
    let mut spec = driving_school_spec(4.2);
    spec.fleet[0].count = 2;
    spec.fleet[0]
        .explicit_spawns
        .push(Pose2D::new(6.6, 8.0, std::f32::consts::PI));
    assert!(compile_layout(&spec).is_err());
    spec.fleet[0].count = 1;
    spec.fleet[0].explicit_spawns = vec![Pose2D::new(9.0, 5.3, 0.0)];
    assert!(compile_layout(&spec).is_err());
    spec.fleet[0].explicit_spawns.clear();
    spec.fleet[0].initial_soc_max = Some(0.1);
    assert!(compile_layout(&spec).is_err());
    spec.fleet[0].initial_soc_min = Some(0.05);
    assert_eq!(
        compile_layout(&spec).unwrap().fleet_spawns[0].initial_soc,
        0.1
    );
}

#[test]
fn sdf_detects_interior_cell_away_from_center_and_edges() {
    let mut mask = vec![false; 10000];
    mask[38 * 100 + 57] = true;
    let bounds = Aabb2::new(Vec2::ZERO, Vec2::new(10.0, 10.0));
    assert!(StaticSdf2D::build_from_occupancy(bounds, 0.1, &mask[..90], 100, 100).is_err());
    let grid = StaticSdf2D::build_from_occupancy(bounds, 0.1, &mask, 100, 100).unwrap();
    let body = Obb2::new(Vec2::new(5.0, 5.0), Vec2::new(2.0, 2.0), 0.4);
    assert!(grid.min_clearance_obb(body) <= 0.0);
}

#[test]
fn rejects_invalid_vehicle_power_and_lift_parameters() {
    let mut spec = driving_school_spec(4.2);
    spec.vehicle_catalog[0].charge_rate_w = -10.0;
    assert!(compile_layout(&spec).is_err());
    spec.vehicle_catalog[0].charge_rate_w = 12000.0;
    spec.vehicle_catalog[0].drive_efficiency = 0.0;
    assert!(compile_layout(&spec).is_err());
    spec.vehicle_catalog[0].drive_efficiency = 0.9;
    spec.vehicle_catalog[0].hydraulic_efficiency = 1.1;
    assert!(compile_layout(&spec).is_err());
    spec.vehicle_catalog[0].hydraulic_efficiency = 0.8;
    spec.vehicle_catalog[0].lift_speed_loaded_mps = f32::NAN;
    assert!(compile_layout(&spec).is_err());
}

#[test]
fn rejects_unusable_dock_capacity() {
    let mut spec = driving_school_spec(4.2);
    for rate in [0.0, -1.0, f32::NAN, f32::INFINITY] {
        spec.docks[0].throughput_pallets_per_hr = rate;
        assert!(compile_layout(&spec).is_err());
    }
    spec.docks[0].throughput_pallets_per_hr = 60.0;
    spec.docks[0].slot_count = 0;
    assert!(compile_layout(&spec).is_err());
}

#[test]
fn coarse_raster_preserves_small_gaps_and_detects_contact_with_uprights() {
    let mut spec = driving_school_spec(4.2);
    spec.sdf_resolution_m = 0.2;
    let world = compile_layout(&spec).unwrap();
    let post = world.uprights[0];
    let body = Obb2::from_sincos(
        post.center + post.axis_x().scale(post.half_extents.x + 0.14),
        Vec2::new(0.1, 0.1),
        post.sin,
        post.cos,
    );
    let clearance = world.static_clearance_obb(body);
    assert!((clearance - 0.04).abs() < 0.0001, "{clearance}");
    assert!(world.static_clearance_obb(post) <= 0.0);
    let wall = Obb2::from_sincos(Vec2::new(0.05, 2.0), body.half_extents, 0.0, 1.0);
    assert!(world.static_clearance_obb(wall) <= 0.0);
}

#[test]
fn parametric_aisles_split_at_cross_aisles_and_divide_wide_highways() {
    use ovo_schema::topology::EdgeKind;
    use std::collections::VecDeque;
    let spec = mega_warehouse_spec(&MegaWarehouseConfig::hub());
    let world = compile_layout(&spec).unwrap();
    assert!(world.validation.is_valid(), "{:?}", world.validation.issues);
    assert!(world.topology.aisles.len() >= 18);
    let mut cgs = std::collections::HashSet::new();
    for a in &world.topology.aisles {
        assert!(cgs.insert(a.conflict_group));
    }
    let south = spec.highways.iter().find(|h| h.id == "HW-SOUTH").unwrap();
    let y_mid = south.start[1];
    let south_lanes: Vec<_> = world
        .topology
        .edges
        .iter()
        .filter(|e| {
            e.kind == EdgeKind::Highway
                && e.transit_penalty == 0.0
                && (world.topology.nodes[e.from.index()].pos.y - y_mid).abs() < 3.0
                && (world.topology.nodes[e.to.index()].pos.y - y_mid).abs() < 3.0
        })
        .collect();
    let has_eastbound = south_lanes.iter().any(|e| {
        let a = world.topology.nodes[e.from.index()].pos;
        let b = world.topology.nodes[e.to.index()].pos;
        a.y < y_mid - 1.0 && b.x > a.x
    });
    let has_westbound = south_lanes.iter().any(|e| {
        let a = world.topology.nodes[e.from.index()].pos;
        let b = world.topology.nodes[e.to.index()].pos;
        a.y > y_mid + 1.0 && b.x < a.x
    });
    assert!(has_eastbound && has_westbound);
    assert!(
        world
            .topology
            .edges
            .iter()
            .any(|e| e.kind == EdgeKind::Highway && e.transit_penalty > 0.0)
    );
    assert!(
        world
            .topology
            .edges
            .iter()
            .any(|e| e.kind == EdgeKind::CrossAisle && e.transit_penalty > 0.0)
    );

    let root = world.docks[0].approach_node;
    let n = world.topology.nodes.len();
    let mut fwd = vec![false; n];
    let mut q = VecDeque::from([root]);
    fwd[root.index()] = true;
    while let Some(u) = q.pop_front() {
        for &eid in world.topology.outgoing(u) {
            let v = world.topology.edges[eid.index()].to;
            if !fwd[v.index()] {
                fwd[v.index()] = true;
                q.push_back(v);
            }
        }
    }
    let mut rev = vec![false; n];
    rev[root.index()] = true;
    q.push_back(root);
    while let Some(u) = q.pop_front() {
        for &eid in world.topology.incoming(u) {
            let v = world.topology.edges[eid.index()].from;
            if !rev[v.index()] {
                rev[v.index()] = true;
                q.push_back(v);
            }
        }
    }
    for &sid in &world.slots.rack_slot_ids {
        let node = world.slots.approach_node[sid.index()].index();
        assert!(fwd[node] && rev[node]);
    }
}

#[test]
fn divided_highway_intersections_stay_strongly_connected() {
    use ovo_schema::spec::HighwaySpec;
    use std::collections::VecDeque;
    let mut spec = mega_warehouse_spec(&MegaWarehouseConfig::hub());
    spec.zones.clear();
    spec.building.pillars.clear();
    spec.highways = vec![
        HighwaySpec {
            id: "HW-H".into(),
            start: [10.0, 20.0],
            end: [90.0, 20.0],
            width_m: 6.4,
            speed_limit_mps: 4.5,
            bidirectional: true,
        },
        HighwaySpec {
            id: "HW-V-CROSS".into(),
            start: [50.0, 10.0],
            end: [50.0, 50.0],
            width_m: 6.4,
            speed_limit_mps: 4.5,
            bidirectional: true,
        },
        HighwaySpec {
            id: "HW-L-JOIN".into(),
            start: [10.0, 20.0],
            end: [10.0, 50.0],
            width_m: 4.0,
            speed_limit_mps: 4.5,
            bidirectional: true,
        },
    ];
    let world = compile_layout(&spec).unwrap();
    let g = &world.topology;
    let hw_nodes: Vec<_> = g
        .nodes
        .iter()
        .filter(|n| n.kind == ovo_schema::topology::NodeKind::HighwayJunction)
        .map(|n| n.id)
        .collect();
    assert!(hw_nodes.len() >= 10);
    let root = hw_nodes[0];
    let mut seen = vec![false; g.nodes.len()];
    let mut q = VecDeque::from([root]);
    seen[root.index()] = true;
    while let Some(u) = q.pop_front() {
        for &eid in g.outgoing(u) {
            let v = g.edges[eid.index()].to;
            if !seen[v.index()] {
                seen[v.index()] = true;
                q.push_back(v);
            }
        }
    }
    for &u in &hw_nodes {
        assert!(seen[u.index()]);
    }
    let crossing_junctions = hw_nodes
        .iter()
        .filter(|&&u| {
            let p = g.nodes[u.index()].pos;
            (p.x - 50.0).abs() < 2.2 && (p.y - 20.0).abs() < 2.2 && g.outgoing(u).len() >= 3
        })
        .count();
    assert!(crossing_junctions >= 4);
}

#[test]
fn mega_and_large_pillars_clear_cross_aisles_and_connect_north() {
    use ovo_schema::topology::EdgeKind;
    for cfg in [MegaWarehouseConfig::default(), MegaWarehouseConfig::large()] {
        let world = compile_layout(&mega_warehouse_spec(&cfg)).unwrap();
        assert!(world.validation.is_valid(), "{:?}", world.validation.issues);
        let contra_ca = world
            .topology
            .edges
            .iter()
            .filter(|e| e.kind == EdgeKind::CrossAisle && e.transit_penalty > 0.0)
            .count();
        assert!(contra_ca > 0);
        for e in world
            .topology
            .edges
            .iter()
            .filter(|e| e.kind == EdgeKind::CrossAisle)
        {
            let a = world.topology.nodes[e.from.index()].pos;
            let b = world.topology.nodes[e.to.index()].pos;
            let mid = (a + b) * 0.5;
            assert!(world.static_sdf.sample(mid) > 0.7);
        }
    }
}
