use ovo_schema::generator::{MegaWarehouseConfig, mega_warehouse_spec};
use ovo_server::{AppState, build_router};
use ovo_sim::engine::SimConfig;
use std::time::Duration;

#[tokio::main]
async fn main() {
    let spec = mega_warehouse_spec(&MegaWarehouseConfig::hub());
    let state = AppState::new(&spec, SimConfig::default()).expect("failed to compile layout");

    let bg_state = state.clone();
    tokio::spawn(async move {
        let mut interval = tokio::time::interval(Duration::from_millis(50));
        interval.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Skip);
        loop {
            interval.tick().await;
            bg_state.advance_if_running().await;
        }
    });

    let app = build_router(state);
    let listener = tokio::net::TcpListener::bind("127.0.0.1:8787")
        .await
        .expect("failed to bind");
    axum::serve(listener, app).await.expect("server error");
}
