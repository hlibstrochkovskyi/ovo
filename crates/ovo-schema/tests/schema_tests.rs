use ovo_schema::compiler::compile_layout;
use ovo_schema::generator::{MegaWarehouseConfig, driving_school_spec, mega_warehouse_spec};
use ovo_schema::geom::{Aabb2, Obb2, Polygon2, Pose2D, Vec2};
use ovo_schema::sdf::StaticSdf2D;
use ovo_schema::spec::{LayoutSpec, PalletSpec, VehicleSpec, WheelConfig, WmsCommand, VelocityClass};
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
    let ast4 = v4.vdi2198_ast_m(&p, 0.20);
    assert!(ast4 > ast3, "4W Ast ({ast4}) must exceed 3W Ast ({ast3})");
}

#[test]
fn exact_euclidean_sdf_and_raycast_accuracy() {
    let w = 100usize;
    let h = 100usize;
    let res = 0.10f32;
    let mut solid = vec![false; w * h];
    for y in 40..60 {
        for x in 40..60 {
            solid[y * w + x] = true;
        }
    }
    let bounds = Aabb2::new(Vec2::ZERO, Vec2::new(10.0, 10.0));
    let sdf = StaticSdf2D::build_from_occupancy(bounds, res, &solid, w, h).unwrap();

    let d_free = sdf.sample(Vec2::new(2.0, 5.0));
    assert!((d_free - 2.0).abs() < 0.08, "expected ~2.0, got {d_free}");

    let d_in = sdf.sample(Vec2::new(5.0, 5.0));
    assert!(d_in < -0.8, "expected negative inside solid, got {d_in}");

    let (d_diag, grad) = sdf.sample_with_gradient(Vec2::new(2.0, 2.0));
    let expected_diag = (2.0f32 * 2.0 + 2.0 * 2.0).sqrt();
    assert!(
        (d_diag - expected_diag).abs() < 0.12,
        "expected ~{expected_diag}, got {d_diag}"
    );
    assert!(grad.x < -0.5 && grad.y < -0.5, "bad gradient: {grad:?}");

    let hit = sdf.raycast(Vec2::new(1.0, 5.0), Vec2::new(1.0, 0.0), 10.0);
    assert!((hit - 3.0).abs() < 0.12, "expected ray hit ~3.0, got {hit}");
}

#[test]
fn obb_sat_and_polygon_containment() {
    let a = Obb2::new(Vec2::new(0.0, 0.0), Vec2::new(1.0, 0.5), 0.3);
    let b = Obb2::new(Vec2::new(1.5, 0.3), Vec2::new(1.0, 0.5), -0.4);
    let c = Obb2::new(Vec2::new(5.0, 5.0), Vec2::new(1.0, 0.5), 0.0);
    assert!(a.intersects_obb(b));
    assert!(!a.intersects_obb(c));

    let poly = Polygon2::from_arrays(&[[0.0, 0.0], [10.0, 0.0], [10.0, 10.0], [0.0, 10.0]])
        .unwrap();
    assert!(poly.contains_obb(Obb2::new(Vec2::new(5.0, 5.0), Vec2::new(1.0, 1.0), 0.5)));
    assert!(!poly.contains_obb(Obb2::new(Vec2::new(9.5, 5.0), Vec2::new(1.0, 1.0), 0.0)));
}

#[test]
fn driving_school_validates_wide_and_rejects_narrow_aisle() {
    let wide = compile_layout(&driving_school_spec(4.2)).unwrap();
    assert!(
        wide.validation.is_valid(),
        "expected valid wide arena, issues: {:?}",
        wide.validation.issues
    );
    assert_eq!(wide.fleet_spawns.len(), 1);
    assert!(wide.slots.rack_slot_ids.len() >= 90);

    let narrow = compile_layout(&driving_school_spec(2.4)).unwrap();
    assert!(
        !narrow.validation.is_valid(),
        "narrow 2.4m aisle must fail swept clearance"
    );
    assert!(narrow
        .validation
        .issues
        .iter()
        .any(|i| i.code == IssueCode::BaySweptCollision));
}

#[test]
fn mega_warehouse_compiles_fast_with_high_slot_count_and_g_shape() {
    let cfg = MegaWarehouseConfig {
        width_m: 190.0,
        depth_m: 120.0,
        g_shaped: false,
        aisle_width_m: 4.1,
        levels: 6,
        forklift_count: 200,
        inbound_docks: 12,
        outbound_docks: 12,
        charger_count: 36,
        include_pillars: true,
        sdf_resolution_m: 0.10,
    };
    let spec = mega_warehouse_spec(&cfg);
    let t0 = Instant::now();
    let world = compile_layout(&spec).unwrap();
    let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;

    assert!(
        world.slots.rack_slot_ids.len() > 25_000,
        "expected large warehouse slots, got {}",
        world.slots.rack_slot_ids.len()
    );
    assert_eq!(world.slots.len(), world.slots.address_index.len());
    assert_eq!(world.fleet_spawns.len(), 200);
    assert!(world.static_sdf.memory_bytes() < 7_000_000);
    assert!(!world.topology.landmarks.landmark_nodes.is_empty());
    assert!(!world.render_chunks.is_empty());

    let mut lifo_chained = 0usize;
    for &sid in &world.slots.staging_slot_ids {
        if world.slots.blocked_by_slot[sid.index()].is_valid() {
            lifo_chained += 1;
        }
    }
    assert!(lifo_chained > 0);

    let g_cfg = MegaWarehouseConfig {
        g_shaped: true,
        width_m: 140.0,
        depth_m: 100.0,
        aisle_width_m: 4.1,
        levels: 4,
        forklift_count: 80,
        ..MegaWarehouseConfig::default()
    };
    let g_world = compile_layout(&mega_warehouse_spec(&g_cfg)).unwrap();
    assert!(g_world.slots.rack_slot_ids.len() > 5_000);
    assert!(g_world.topology.aisles.len() >= 8);

    eprintln!(
        "mega compile: {} rack slots, {} bays, {} nodes, sdf {:.2} MB, time {:.1} ms, errors={}",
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
        target_address: Some("Z1-A00-B05R-L0-P1".to_string()),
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
            assert_eq!(target_address.as_deref(), Some("Z1-A00-B05R-L0-P1"));
        }
        _ => panic!("unexpected variant"),
    }

    let p = Pose2D::new(1.0, 2.0, 0.5);
    let w = p.to_world(Vec2::new(1.0, 0.0));
    let l = p.to_local(w);
    assert!((l.x - 1.0).abs() < 1e-5 && l.y.abs() < 1e-5);
}
