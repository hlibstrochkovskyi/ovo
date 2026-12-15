use ovo_schema::generator::{MegaWarehouseConfig, mega_warehouse_spec};
use ovo_server::{AppState, build_router};
use ovo_sim::engine::SimConfig;
use std::time::Duration;

#[tokio::main]
async fn main() {
    let spec = mega_warehouse_spec(&MegaWarehouseConfig {
        width_m: 120.0,
        depth_m: 80.0,
        aisle_width_m: 4.1,
        levels: 4,
        forklift_count: 64,
        inbound_docks: 6,
        outbound_docks: 6,
        charger_count: 16,
        ..MegaWarehouseConfig::default()
    });
    let state = AppState::new(&spec, SimConfig::default()).expect("failed to compile layout");

    let bg_state = state.clone();
    tokio::spawn(async move {
        let mut interval = tokio::time::interval(Duration::from_millis(50));
        loop {
            interval.tick().await;
            if *bg_state.running.read().unwrap() {
                let mut sim = bg_state.sim.write().unwrap();
                let mut replay = bg_state.replay.write().unwrap();
                sim.step();
                replay.record_tick(sim.engine.tick, &sim.engine.forklifts);
            }
        }
    });

    let app = build_router(state);
    let listener = tokio::net::TcpListener::bind("127.0.0.1:8787")
        .await
        .expect("failed to bind");
    axum::serve(listener, app).await.expect("server error");
}
