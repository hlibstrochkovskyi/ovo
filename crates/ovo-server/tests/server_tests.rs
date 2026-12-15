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
