use axum::{
    Router,
    body::{Body, to_bytes},
    http::{Request, StatusCode},
};
use ovo_schema::generator::driving_school_spec;
use ovo_server::{AppState, build_router, encode_binary_frame};
use ovo_sim::engine::SimConfig;
use ovo_sim::replay::PackedForkliftFrame;
use serde_json::{Value, json};
use tower::ServiceExt;

#[test]
fn packed_binary_frame_layout() {
    let frames = [PackedForkliftFrame {
        x: 1.75,
        ..Default::default()
    }];
    assert_eq!(std::mem::size_of::<PackedForkliftFrame>(), 40);
    let mut bytes = Vec::new();
    encode_binary_frame(20, &frames, &mut bytes);
    assert_eq!(bytes.len(), 56);
    assert_eq!(&bytes[..8], &20u64.to_le_bytes());
    assert_eq!(&bytes[8..12], &1u32.to_le_bytes());
    assert_eq!(&bytes[20..24], &1.75f32.to_le_bytes());
}

async fn call(app: &Router, path: &str, data: Value, expected: StatusCode) -> Value {
    let req = if data.is_null() {
        Request::get(path).body(Body::empty()).unwrap()
    } else {
        Request::post(path)
            .header("content-type", "application/json")
            .body(Body::from(data.to_string()))
            .unwrap()
    };
    let resp = app.clone().oneshot(req).await.unwrap();
    let status = resp.status();
    let body = to_bytes(resp.into_body(), 1 << 20).await.unwrap();
    assert_eq!(status, expected, "{}", String::from_utf8_lossy(&body));
    if status.is_success() {
        serde_json::from_slice(&body).unwrap()
    } else {
        Value::Null
    }
}

const CONTROL: &str = "/api/sim/control";
const KPI: &str = "/api/sim/kpi";

#[tokio::test]
async fn seek_restores_inventory_and_replays_commands_at_their_original_tick() {
    let spec = driving_school_spec(4.2);
    let state = AppState::new(&spec, SimConfig::default()).unwrap();
    let app = build_router(state);
    call(
        &app,
        CONTROL,
        json!({"action":"step","ticks":7}),
        StatusCode::OK,
    )
    .await;
    let before = call(&app, KPI, Value::Null, StatusCode::OK).await;
    let ack = call(
        &app,
        "/api/sim/command",
        json!({
            "type":"putaway","command_id":1,"sku_id":3,"pallet_spec_id":spec.pallet_catalog[0].id,
            "mass_kg":600.0,"velocity_class":"a","source_dock_id":"DS-IN","target_address":null
        }),
        StatusCode::OK,
    )
    .await;
    assert_eq!(ack["ack"], "accepted");
    call(
        &app,
        CONTROL,
        json!({"action":"set_shield","enabled":false}),
        StatusCode::OK,
    )
    .await;
    call(
        &app,
        CONTROL,
        json!({"action":"step","ticks":221}),
        StatusCode::OK,
    )
    .await;
    let after = call(&app, KPI, Value::Null, StatusCode::OK).await;
    let vehicle = call(
        &app,
        "/api/sim/agent/0/telemetry",
        Value::Null,
        StatusCode::OK,
    )
    .await;
    assert_ne!(before["free_rack_slots"], after["free_rack_slots"]);
    call(
        &app,
        CONTROL,
        json!({"action":"seek","tick":6}),
        StatusCode::OK,
    )
    .await;
    assert_eq!(
        call(&app, KPI, Value::Null, StatusCode::OK).await["free_rack_slots"],
        before["free_rack_slots"]
    );
    call(
        &app,
        CONTROL,
        json!({"action":"seek","tick":228}),
        StatusCode::OK,
    )
    .await;
    assert_eq!(call(&app, KPI, Value::Null, StatusCode::OK).await, after);
    assert_eq!(
        call(
            &app,
            "/api/sim/agent/0/telemetry",
            Value::Null,
            StatusCode::OK
        )
        .await,
        vehicle
    );
    call(
        &app,
        CONTROL,
        json!({"action":"seek","tick":3}),
        StatusCode::OK,
    )
    .await;
    call(
        &app,
        CONTROL,
        json!({"action":"set_shield","enabled":true}),
        StatusCode::OK,
    )
    .await;
    call(
        &app,
        CONTROL,
        json!({"action":"seek","tick":228}),
        StatusCode::BAD_REQUEST,
    )
    .await;
    call(
        &app,
        CONTROL,
        json!({"action":"step","ticks":4}),
        StatusCode::OK,
    )
    .await;
    assert_eq!(call(&app, KPI, Value::Null, StatusCode::OK).await, before);
}

#[tokio::test]
async fn incompatible_models_are_rejected_without_breaking_step() {
    let app = build_router(AppState::new(&driving_school_spec(4.2), SimConfig::default()).unwrap());
    call(
        &app,
        CONTROL,
        json!({"action":"swap_pilot_neural","model":{"name":"bad","version":1,"layers":[{
            "in_dim":1,"out_dim":1,"activation":"linear","weights":[1.0],"bias":[0.0]
        }]}}),
        StatusCode::UNPROCESSABLE_ENTITY,
    )
    .await;
    let response = call(
        &app,
        CONTROL,
        json!({"action":"step","ticks":1}),
        StatusCode::OK,
    )
    .await;
    assert_eq!(response["tick"], 1);
}

#[tokio::test]
async fn inbound_replay_preserves_queue_order_cancellation_and_idempotent_retries() {
    const INBOUND: &str = "/api/sim/inbound";
    let spec = driving_school_spec(4.2);
    let app = build_router(AppState::new(&spec, SimConfig::default()).unwrap());
    let put = |id, sku| {
        json!({"type":"putaway","command_id":id,"sku_id":sku,
        "pallet_spec_id":spec.pallet_catalog[0].id,"mass_kg":500.0,"velocity_class":"a",
        "source_dock_id":"DS-IN","target_address":null})
    };
    let ok = StatusCode::OK;
    let first = call(&app, INBOUND, put(1, 11), ok).await;
    assert_eq!(first["status"], "queued");
    call(&app, INBOUND, put(2, 12), ok).await;
    assert_eq!(call(&app, KPI, Value::Null, ok).await["queued_inbound"], 2);
    call(&app, CONTROL, json!({"action":"step","ticks":20}), ok).await;
    let active = call(&app, "/api/sim/inbound/1", Value::Null, ok).await;
    assert_eq!(active["status"], "admitted");
    assert_eq!(active["admitted_tick"], 0);
    let cancel = |id| {
        Request::delete(format!("{INBOUND}/{id}"))
            .body(Body::empty())
            .unwrap()
    };
    assert_eq!(
        app.clone().oneshot(cancel(1)).await.unwrap().status(),
        StatusCode::CONFLICT
    );
    assert_eq!(app.clone().oneshot(cancel(2)).await.unwrap().status(), ok);
    call(&app, CONTROL, json!({"action":"step","ticks":1600}), ok).await;
    let done = call(&app, "/api/sim/inbound/1", Value::Null, ok).await;
    assert_eq!(done["status"], "completed");
    assert_eq!(
        call(&app, INBOUND, Value::Null, ok).await[0]["completed"],
        1
    );
    call(&app, CONTROL, json!({"action":"seek","tick":0}), ok).await;
    assert_eq!(call(&app, INBOUND, put(1, 11), ok).await, first);
    call(&app, INBOUND, put(1, 99), StatusCode::CONFLICT).await;
    assert_eq!(call(&app, INBOUND, Value::Null, ok).await[0]["waiting"], 2);
    call(&app, CONTROL, json!({"action":"seek","tick":1620}), ok).await;
    assert_eq!(
        call(&app, "/api/sim/inbound/1", Value::Null, ok).await,
        done
    );
    assert_eq!(
        call(&app, "/api/sim/inbound/2", Value::Null, ok).await["status"],
        "cancelled"
    );
    call(&app, CONTROL, json!({"action":"seek","tick":5}), ok).await;
    call(&app, INBOUND, put(3, 13), ok).await;
    call(
        &app,
        CONTROL,
        json!({"action":"seek","tick":1620}),
        StatusCode::BAD_REQUEST,
    )
    .await;
    assert_eq!(call(&app, INBOUND, Value::Null, ok).await[0]["waiting"], 2);
}

#[tokio::test]
async fn portable_recording_keeps_the_cursor_future_and_command_order() {
    let layout = driving_school_spec(4.2);
    let state = AppState::new(&layout, SimConfig::default()).unwrap();
    let app = build_router(state.clone());
    let events = serde_json::from_value(json!([
        {"tick":0,"action":"enqueue","command":{"type":"putaway","command_id":3,"sku_id":3,"pallet_spec_id":"eur_1200x800","mass_kg":500,"velocity_class":"a","source_dock_id":"DS-IN"}},
        {"tick":0,"action":"cancel_inbound","command_id":3},
        {"tick":10,"action":"set_shield","enabled":false},
        {"tick":40,"action":"command","command":{"type":"putaway","command_id":4,"sku_id":4,"pallet_spec_id":"eur_1200x800","mass_kg":500,"velocity_class":"a","source_dock_id":"DS-IN"}}
    ])).unwrap();
    let end = state.run_until(events, 2600).await.unwrap();
    assert_eq!(end.kpi.completed_putaways, 1);
    call(
        &app,
        CONTROL,
        json!({"action":"seek","tick":15}),
        StatusCode::OK,
    )
    .await;
    let current = call(&app, "/api/sim/status", Value::Null, StatusCode::OK).await;
    assert_eq!(current["kpi"]["tick"], 15);
    assert_eq!(current["latest_tick"], 2600);
    assert_eq!(
        call(&app, "/api/layout", Value::Null, StatusCode::OK).await,
        serde_json::from_str::<Value>(&layout.to_json_pretty().unwrap()).unwrap()
    );
    let saved = call(&app, "/api/sim/recording", Value::Null, StatusCode::OK).await;
    let restored = serde_json::from_value::<ovo_server::Recording>(saved.clone())
        .unwrap()
        .restore()
        .unwrap();
    let app = build_router(restored.clone());
    assert_eq!(
        call(&app, "/api/sim/status", Value::Null, StatusCode::OK).await,
        current
    );
    let receipt = call(&app, "/api/sim/inbound/3", Value::Null, StatusCode::OK).await;
    assert_eq!(receipt["status"], "cancelled");
    assert_eq!(
        serde_json::to_value(restored.run_until(vec![], 2600).await.unwrap()).unwrap(),
        serde_json::to_value(end).unwrap()
    );
    for (field, invalid) in [
        ("physics_hash", json!("bad")),
        ("version", json!(99)),
        ("tick", json!(2800)),
    ] {
        let mut bad = saved.clone();
        bad[field] = invalid;
        let rec = serde_json::from_value::<ovo_server::Recording>(bad).unwrap();
        assert!(rec.restore().is_err(), "{field}");
    }
}

#[tokio::test]
async fn invalid_scripts_fail_before_stepping_and_control_cannot_submit_orders() {
    let state = AppState::new(&driving_school_spec(4.2), SimConfig::default()).unwrap();
    let app = build_router(state.clone());
    for events in [
        json!([{"tick":5,"action":"set_shield","enabled":true},{"tick":1,"action":"set_shield","enabled":true}]),
        json!([{"tick":21,"action":"set_shield","enabled":true}]),
        json!([{"tick":10,"action":"fault_forklift","forklift_id":9,"duration_ticks":10}]),
        json!([{"tick":10,"action":"fault_forklift","forklift_id":0,"duration_ticks":0}]),
    ] {
        assert!(
            state
                .run_until(serde_json::from_value(events).unwrap(), 20)
                .await
                .is_err()
        );
    }
    call(
        &app,
        CONTROL,
        json!({"action":"cancel_inbound","command_id":1}),
        StatusCode::UNPROCESSABLE_ENTITY,
    )
    .await;
    assert_eq!(state.report().await.latest_tick, 0);
    assert_eq!(state.report().await.input_count, 0);
}

async fn raw(app: &Router, path: &str) -> (StatusCode, Vec<u8>, String) {
    let resp = app
        .clone()
        .oneshot(Request::get(path).body(Body::empty()).unwrap())
        .await
        .unwrap();
    let status = resp.status();
    let kind = resp
        .headers()
        .get("content-type")
        .map(|v| v.to_str().unwrap().to_string())
        .unwrap_or_default();
    let body = to_bytes(resp.into_body(), 1 << 22).await.unwrap().to_vec();
    (status, body, kind)
}

#[tokio::test]
async fn mission_control_reads_world_occupancy_agents_and_static_files() {
    let spec = driving_school_spec(4.2);
    let state = AppState::new(&spec, SimConfig::default()).unwrap();
    let dir = std::env::temp_dir().join(format!("ovo-web-{}", std::process::id()));
    std::fs::create_dir_all(dir.join("assets")).unwrap();
    std::fs::write(dir.join("index.html"), "<html>ovo</html>").unwrap();
    std::fs::write(dir.join("assets/app.js"), "export {}").unwrap();
    let app = ovo_server::with_static_files(build_router(state), dir.clone());

    let world = call(&app, "/api/world", Value::Null, StatusCode::OK).await;
    let slots = world["slots"]["x"].as_array().unwrap().len();
    assert!(slots > 0);
    assert_eq!(world["slots"]["address"].as_array().unwrap().len(), slots);
    assert_eq!(world["bays"].as_array().unwrap().len(), 10);
    assert_eq!(world["bays"][0]["levels"].as_array().unwrap().len(), 3);
    assert_eq!(world["docks"][0]["kind"], "inbound");
    assert_eq!(world["pallet"]["id"], spec.pallet_catalog[0].id);
    assert_eq!(world["forklift_archetypes"].as_array().unwrap().len(), 1);

    let ack = call(
        &app,
        "/api/sim/command",
        json!({
            "type":"putaway","command_id":1,"sku_id":3,"pallet_spec_id":spec.pallet_catalog[0].id,
            "mass_kg":600.0,"velocity_class":"a","source_dock_id":"DS-IN","target_address":null
        }),
        StatusCode::OK,
    )
    .await;
    assert_eq!(ack["ack"], "accepted");
    let (status, bits, kind) = raw(&app, "/api/sim/slots").await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(kind, "application/octet-stream");
    assert_eq!(bits.len(), 8 + slots.div_ceil(8));
    assert_eq!(&bits[..8], &0u64.to_le_bytes());
    assert_eq!(bits[8..].iter().map(|b| b.count_ones()).sum::<u32>(), 1);

    call(
        &app,
        CONTROL,
        json!({"action":"step","ticks":1}),
        StatusCode::OK,
    )
    .await;
    let agent = call(
        &app,
        "/api/sim/agent/0/telemetry",
        Value::Null,
        StatusCode::OK,
    )
    .await;
    assert_eq!(agent.get("stopped_by"), Some(&Value::Null));
    assert!((agent["lidar_height_m"].as_f64().unwrap() - 0.4).abs() < 1e-6);
    let ranges = agent["lidar_ranges"].as_array().unwrap();
    assert_eq!(ranges.len(), 32);
    assert!(
        ranges
            .iter()
            .all(|r| (0.0..=12.0).contains(&r.as_f64().unwrap()))
    );
    assert_eq!(agent["task"]["kind"], "Putaway");
    assert_eq!(agent["pilot"], "deterministic_rear_steer_pilot");
    assert!(agent["task"]["target"].is_string());
    call(
        &app,
        "/api/sim/agent/9/telemetry",
        Value::Null,
        StatusCode::NOT_FOUND,
    )
    .await;

    for (speed, code) in [
        (0, StatusCode::BAD_REQUEST),
        (65, StatusCode::BAD_REQUEST),
        (16, StatusCode::OK),
    ] {
        call(
            &app,
            CONTROL,
            json!({"action":"speed","ticks_per_step":speed}),
            code,
        )
        .await;
    }
    let pilot = call(&app, "/api/models/pilot", Value::Null, StatusCode::OK).await;
    call(
        &app,
        CONTROL,
        json!({"action":"swap_pilot_neural","model":pilot}),
        StatusCode::OK,
    )
    .await;
    call(
        &app,
        CONTROL,
        json!({"action":"set_shield","enabled":false}),
        StatusCode::OK,
    )
    .await;
    let status = call(&app, "/api/sim/status", Value::Null, StatusCode::OK).await;
    assert_eq!(status["speed"], 16);
    assert_eq!(status["pilot"], "neural_mlp_pilot");
    assert_eq!(status["shield_enabled"], false);

    let (status, body, kind) = raw(&app, "/").await;
    assert_eq!(
        (status, body.as_slice()),
        (StatusCode::OK, b"<html>ovo</html>".as_slice())
    );
    assert!(kind.starts_with("text/html"));
    let (status, _, kind) = raw(&app, "/assets/app.js").await;
    assert_eq!(status, StatusCode::OK);
    assert!(kind.starts_with("text/javascript"));
    assert_eq!(raw(&app, "/inspector").await.0, StatusCode::OK);
    assert_eq!(
        raw(&app, "/assets/missing.js").await.0,
        StatusCode::NOT_FOUND
    );
    assert_eq!(raw(&app, "/api/nonexistent").await.0, StatusCode::NOT_FOUND);
    assert_eq!(raw(&app, "/ws/other").await.0, StatusCode::NOT_FOUND);
    assert_eq!(raw(&app, "/../Cargo.toml").await.0, StatusCode::BAD_REQUEST);
    assert_eq!(
        raw(&app, "/assets/%2e%2e/%2e%2e/Cargo.toml").await.0,
        StatusCode::NOT_FOUND
    );
    std::fs::remove_dir_all(dir).unwrap();
}

#[tokio::test]
async fn timed_faults_replay_and_rejected_repairs_preserve_the_future() {
    let state = AppState::new(&driving_school_spec(4.2), SimConfig::default()).unwrap();
    let app = build_router(state.clone());
    let fault = json!({"action":"fault_forklift","forklift_id":0,"duration_ticks":60});
    let repair = json!({"action":"repair_forklift","forklift_id":0});
    let telemetry = "/api/sim/agent/0/telemetry";
    for invalid in [
        json!({"action":"fault_forklift","forklift_id":1,"duration_ticks":60}),
        json!({"action":"fault_forklift","forklift_id":0,"duration_ticks":0}),
        json!({"action":"repair_forklift","forklift_id":5}),
    ] {
        call(&app, CONTROL, invalid, StatusCode::UNPROCESSABLE_ENTITY).await;
    }
    call(
        &app,
        CONTROL,
        json!({"action":"step","ticks":10}),
        StatusCode::OK,
    )
    .await;
    call(&app, CONTROL, fault.clone(), StatusCode::OK).await;
    call(&app, CONTROL, fault, StatusCode::CONFLICT).await;
    let active = call(&app, telemetry, Value::Null, StatusCode::OK).await;
    assert_eq!(active["fault_until_tick"], 70);
    assert_eq!(state.report().await.kpi.faulted_agents, 1);
    let end = state.run_until(vec![], 70).await.unwrap();
    assert_eq!(end.kpi.faulted_agents, 0);
    assert_eq!(end.input_count, 1);
    call(
        &app,
        CONTROL,
        json!({"action":"seek","tick":3}),
        StatusCode::OK,
    )
    .await;
    call(&app, CONTROL, repair.clone(), StatusCode::CONFLICT).await;
    assert_eq!(state.report().await.latest_tick, 70);
    call(
        &app,
        CONTROL,
        json!({"action":"seek","tick":30}),
        StatusCode::OK,
    )
    .await;
    let replay = state.recording().await.restore().unwrap();
    assert_eq!(replay.report().await.kpi.faulted_agents, 1);
    assert_eq!(
        replay.run_until(vec![], 70).await.unwrap().physics_hash,
        end.physics_hash
    );
    call(&app, CONTROL, repair, StatusCode::OK).await;
    let branch = state.report().await;
    assert_eq!(branch.latest_tick, 30);
    assert_eq!(branch.kpi.faulted_agents, 0);
    assert_eq!(branch.input_count, 2);
    let restored = state.recording().await.restore().unwrap();
    assert_eq!(restored.report().await.physics_hash, branch.physics_hash);
    assert_eq!(
        call(&app, telemetry, Value::Null, StatusCode::OK).await["fault_until_tick"],
        Value::Null
    );
}

#[tokio::test]
async fn obstacles_are_recorded_listed_replayed_and_cleared() {
    let spec = driving_school_spec(4.2);
    let state = AppState::new(&spec, SimConfig::default()).unwrap();
    let app = build_router(state);
    call(
        &app,
        CONTROL,
        json!({"action":"step","ticks":10}),
        StatusCode::OK,
    )
    .await;
    let place = json!({"action":"place_obstacle","center":[16.0,8.0],"size":[1.0,1.0],"duration_ticks":400});
    call(&app, CONTROL, place, StatusCode::OK).await;
    call(
        &app,
        CONTROL,
        json!({"action":"place_obstacle","center":[16.0,8.0],"size":[0.0,1.0],"duration_ticks":null}),
        StatusCode::UNPROCESSABLE_ENTITY,
    )
    .await;
    for bad in [
        json!({"action":"place_obstacle","center":[-90.0,8.0],"size":[1.0,1.0],"duration_ticks":null}),
        json!({"action":"clear_obstacle","obstacle_id":99}),
    ] {
        call(&app, CONTROL, bad, StatusCode::CONFLICT).await;
    }
    let listed = call(&app, "/api/sim/obstacles", Value::Null, StatusCode::OK).await;
    assert_eq!(listed.as_array().unwrap().len(), 1);
    assert_eq!(listed[0]["id"], 1);
    assert_eq!(listed[0]["until_tick"], 410);
    assert_eq!(listed[0]["center"], json!([16.0, 8.0]));
    call(
        &app,
        CONTROL,
        json!({"action":"step","ticks":50}),
        StatusCode::OK,
    )
    .await;
    let hash =
        call(&app, "/api/sim/status", Value::Null, StatusCode::OK).await["physics_hash"].clone();
    call(
        &app,
        CONTROL,
        json!({"action":"seek","tick":5}),
        StatusCode::OK,
    )
    .await;
    let before = call(&app, "/api/sim/obstacles", Value::Null, StatusCode::OK).await;
    assert!(before.as_array().unwrap().is_empty());
    call(
        &app,
        CONTROL,
        json!({"action":"seek","tick":60}),
        StatusCode::OK,
    )
    .await;
    let replayed = call(&app, "/api/sim/status", Value::Null, StatusCode::OK).await;
    assert_eq!(replayed["physics_hash"], hash);
    call(
        &app,
        CONTROL,
        json!({"action":"clear_obstacle","obstacle_id":1}),
        StatusCode::OK,
    )
    .await;
    let after = call(&app, "/api/sim/obstacles", Value::Null, StatusCode::OK).await;
    assert!(after.as_array().unwrap().is_empty());
}

#[tokio::test]
async fn physical_shift_records_demand_rewinds_and_preserves_pending_work() {
    use ovo_schema::generator::{MegaWarehouseConfig, mega_warehouse_spec};
    const STATUS: &str = "/api/sim/status";
    let spec = mega_warehouse_spec(&MegaWarehouseConfig::hub());
    let state = AppState::new(&spec, SimConfig::default()).unwrap();
    let app = build_router(state.clone());
    let initial = call(&app, STATUS, Value::Null, StatusCode::OK).await;
    assert!(initial["shift"].is_null());
    assert_eq!(initial["can_seed_inventory"], true);
    let start = json!({"action":"start_shift", "plan":{
        "hours":1.0, "inbound_per_hour":360.0, "outbound_per_hour":360.0,
        "seed":17, "initial_fill":0.3, "start_hour":9, "skus":100
    }});
    let stop = json!({"action":"stop_shift"});
    call(&app, CONTROL, stop.clone(), StatusCode::CONFLICT).await;
    let mut invalid = start.clone();
    invalid["plan"]["initial_fill"] = json!(1.1);
    call(&app, CONTROL, invalid, StatusCode::UNPROCESSABLE_ENTITY).await;
    call(
        &app,
        CONTROL,
        json!({"action":"step","ticks":5}),
        StatusCode::OK,
    )
    .await;
    call(&app, CONTROL, start.clone(), StatusCode::OK).await;
    call(&app, CONTROL, start.clone(), StatusCode::CONFLICT).await;
    let seeded = call(&app, STATUS, Value::Null, StatusCode::OK).await;
    assert_eq!(seeded["input_count"], 1);
    assert_eq!(seeded["running"], false);
    assert_eq!(seeded["shift"]["start_tick"], 5);
    assert_eq!(seeded["shift"]["end_tick"], 72005);
    assert_eq!(seeded["can_seed_inventory"], false);
    let expected = initial["kpi"]["free_rack_slots"].as_u64().unwrap() * 3 / 10;
    assert_eq!(seeded["shift"]["seeded_pallets"], expected);
    let slots = raw(&app, "/api/sim/slots").await.1;
    assert_eq!(
        slots[8..]
            .iter()
            .map(|b| b.count_ones() as u64)
            .sum::<u64>(),
        expected
    );
    call(
        &app,
        CONTROL,
        json!({"action":"step","ticks":400}),
        StatusCode::OK,
    )
    .await;
    let live = call(&app, STATUS, Value::Null, StatusCode::OK).await;
    assert_eq!(live["shift"]["stats"]["inbound_requested"], 2);
    assert_eq!(live["shift"]["stats"]["outbound_requested"], 2);
    call(&app, CONTROL, stop, StatusCode::OK).await;
    let stopped = call(&app, STATUS, Value::Null, StatusCode::OK).await;
    assert_eq!(stopped["shift"]["stopped"], true);
    assert_eq!(stopped["kpi"], live["kpi"]);
    call(
        &app,
        CONTROL,
        json!({"action":"step","ticks":400}),
        StatusCode::OK,
    )
    .await;
    let end = call(&app, STATUS, Value::Null, StatusCode::OK).await;
    assert_eq!(end["shift"], stopped["shift"]);
    assert_eq!(end["input_count"], 2);
    call(
        &app,
        CONTROL,
        json!({"action":"seek","tick":4}),
        StatusCode::OK,
    )
    .await;
    assert!(state.report().await.shift.is_none());
    call(
        &app,
        CONTROL,
        json!({"action":"seek","tick":5}),
        StatusCode::OK,
    )
    .await;
    assert_eq!(raw(&app, "/api/sim/slots").await.1, slots);
    call(&app, CONTROL, start, StatusCode::CONFLICT).await;
    let restored = state.recording().await.restore().unwrap();
    let replay = build_router(restored);
    call(
        &replay,
        CONTROL,
        json!({"action":"seek","tick":805}),
        StatusCode::OK,
    )
    .await;
    assert_eq!(
        call(&replay, STATUS, Value::Null, StatusCode::OK).await,
        end
    );
}

#[tokio::test]
async fn analytics_rewind_with_the_physical_state_and_export_numeric_samples() {
    let state = AppState::new(&driving_school_spec(4.2), SimConfig::default()).unwrap();
    let app = build_router(state);
    let ok = StatusCode::OK;
    let url = "/api/sim/analysis";
    call(&app, CONTROL, json!({"action":"step","ticks":450}), ok).await;
    let before = call(&app, url, Value::Null, ok).await;
    assert_eq!(before["history"].as_array().unwrap().len(), 4);
    assert_eq!(before["history"][3]["tick"], 450);
    assert_eq!(before["agents"][0]["idle_ticks"], 450);
    let agent = "/api/sim/agent/0/telemetry";
    let activity = call(&app, agent, Value::Null, ok).await["activity"].clone();
    assert_eq!(
        activity,
        json!([
            [0, 0, 0, 0, 0, 200],
            [0, 0, 0, 0, 0, 200],
            [0, 0, 0, 0, 0, 50]
        ])
    );
    call(&app, CONTROL, json!({"action":"seek","tick":1}), ok).await;
    let early = call(&app, url, Value::Null, ok).await;
    assert_eq!(early["history"].as_array().unwrap().len(), 2);
    assert_eq!(early["agents"][0]["idle_ticks"], 1);
    assert_eq!(
        call(&app, agent, Value::Null, ok).await["activity"],
        json!([[0, 0, 0, 0, 0, 1]])
    );
    call(&app, CONTROL, json!({"action":"seek","tick":450}), ok).await;
    assert_eq!(call(&app, url, Value::Null, ok).await, before);
    assert_eq!(
        call(&app, agent, Value::Null, ok).await["activity"],
        activity
    );
    let response = app
        .oneshot(
            Request::get("/api/sim/history.csv")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    let csv = String::from_utf8(
        to_bytes(response.into_body(), 1 << 20)
            .await
            .unwrap()
            .to_vec(),
    )
    .unwrap();
    let mut lines = csv.lines();
    let header = lines.next().unwrap();
    assert!(header.contains("traffic_wait_s"));
    let column = header.split(',').position(|k| k == "tick").unwrap();
    assert_eq!(
        lines
            .map(|line| line.split(',').nth(column).unwrap())
            .collect::<Vec<_>>(),
        ["0", "200", "400", "450"]
    );
}

#[tokio::test]
async fn studio_runs_have_independent_clocks_inventory_and_telemetry() {
    let app = build_router(AppState::new(&driving_school_spec(4.2), SimConfig::default()).unwrap());
    let ok = StatusCode::OK;
    let layout = call(&app, "/api/studio/preset/hub", Value::Null, ok).await;
    let inspection = call(&app, "/api/studio/inspect", layout.clone(), ok).await;
    assert!(inspection["rack_slots"].as_u64().unwrap() > 1000);
    let id = call(&app, "/api/studio/runs", layout, ok).await;
    let url = |path: &str| format!("/draft/{id}{path}");
    call(&app, &url(CONTROL), json!({"action":"step","ticks":20}), ok).await;
    assert_eq!(call(&app, &url(KPI), Value::Null, ok).await["tick"], 20);
    assert_eq!(
        call(&app, &url("/api/sim/agent/3/telemetry"), Value::Null, ok).await["forklift_id"],
        3
    );
    assert_eq!(call(&app, KPI, Value::Null, ok).await["tick"], 0);
    let closed = app
        .clone()
        .oneshot(
            Request::delete(format!("/api/studio/runs/{id}"))
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(closed.status(), StatusCode::NO_CONTENT);
    call(&app, &url(KPI), Value::Null, StatusCode::NOT_FOUND).await;
}

#[tokio::test]
async fn school_compares_matching_initial_states_without_mutating_the_live_warehouse() {
    let app = build_router(AppState::new(&driving_school_spec(4.2), SimConfig::default()).unwrap());
    let ok = StatusCode::OK;
    let url = "/api/lab/evaluate";
    let mut trial = json!({"episodes":3,"stage":8,"width":4.2,"seed":123,"shield":true});
    let reference = call(&app, url, trial.clone(), ok).await;
    assert_eq!(reference["success"], 3);
    assert!((reference["lidar_height_m"].as_f64().unwrap() - 0.4).abs() < 1e-6);
    assert_eq!(
        reference["frames"][0]["trucks"].as_array().unwrap().len(),
        2
    );
    trial["model"] = call(&app, "/api/lab/motion", Value::Null, ok).await;
    let candidate = call(&app, url, trial.clone(), ok).await;
    assert_eq!(candidate["frames"][0], reference["frames"][0]);
    assert_eq!(candidate["goal"], reference["goal"]);
    assert_eq!(call(&app, KPI, Value::Null, ok).await["tick"], 0);
    trial["stage"] = json!(9);
    trial["model"] =
        serde_json::from_str(include_str!("../../../models/shared_crossing.json")).unwrap();
    let pair = call(&app, url, trial.clone(), ok).await;
    assert_eq!(pair["success"], 3);
    assert_eq!(pair["partner_goal"]["y"], 13.);
    trial["episodes"] = json!(0);
    call(&app, url, trial, StatusCode::UNPROCESSABLE_ENTITY).await;
}

#[tokio::test]
async fn experiments_api_lists_configs_serves_runs_and_guards_names() {
    let app = build_router(AppState::new(&driving_school_spec(4.2), SimConfig::default()).unwrap());
    let index = call(&app, "/api/experiments", Value::Null, StatusCode::OK).await;
    let configs = index["configs"].as_array().unwrap();
    assert!(configs.iter().any(|c| c == "experiment.json"));
    assert!(configs.iter().any(|c| c == "scale-experiment.json"));

    let status = call(&app, "/api/experiments/run", Value::Null, StatusCode::OK).await;
    assert_eq!(status["state"], "idle");

    call(
        &app,
        "/api/experiments/runs/..%2Fsecret/summary",
        Value::Null,
        StatusCode::BAD_REQUEST,
    )
    .await;
    call(
        &app,
        "/api/experiments/run",
        json!({"config": "../evil.json", "name": "bad", "jobs": 1}),
        StatusCode::UNPROCESSABLE_ENTITY,
    )
    .await;
    call(
        &app,
        "/api/experiments/run",
        json!({"config": "experiment.json", "name": "bad/name", "jobs": 1}),
        StatusCode::UNPROCESSABLE_ENTITY,
    )
    .await;

    for name in [
        "pilot",
        "warehouse",
        "maneuver",
        "crossing",
        "dispatcher",
        "slotter",
        "router",
    ] {
        let model = call(
            &app,
            &format!("/api/models/{name}"),
            Value::Null,
            StatusCode::OK,
        )
        .await;
        assert!(model["layers"].is_array());
    }
    let router_model = call(&app, "/api/models/router", Value::Null, StatusCode::OK).await;
    call(
        &app,
        CONTROL,
        json!({"action":"swap_router_neural","model":router_model}),
        StatusCode::OK,
    )
    .await;
    assert_eq!(
        call(&app, "/api/sim/status", Value::Null, StatusCode::OK).await["router"],
        "neural_sipp_router"
    );
    call(
        &app,
        CONTROL,
        json!({"action":"swap_router_heuristic"}),
        StatusCode::OK,
    )
    .await;
    assert_eq!(
        call(&app, "/api/sim/status", Value::Null, StatusCode::OK).await["router"],
        "sipp_heuristic"
    );
    call(
        &app,
        "/api/models/unknown",
        Value::Null,
        StatusCode::NOT_FOUND,
    )
    .await;
}
