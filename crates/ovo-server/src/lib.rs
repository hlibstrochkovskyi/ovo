use axum::extract::ws::{Message, WebSocket, WebSocketUpgrade};
use axum::extract::{Path, State};
use axum::http::StatusCode;
use axum::response::IntoResponse;
use axum::routing::{get, post};
use axum::{Json, Router};
use bytemuck::cast_slice;
use ovo_schema::compiler::compile_layout;
use ovo_schema::ids::ForkliftId;
use ovo_schema::spec::{LayoutSpec, WmsCommand};
use ovo_schema::validator::ValidationReport;
use ovo_sim::collision::{SimView, cast_virtual_lidar};
use ovo_sim::engine::SimConfig;
use ovo_sim::kpi::KpiSnapshot;
use ovo_sim::nn::{MlpModel, NeuralDispatcher, NeuralPilot, NeuralSlotter};
use ovo_sim::pilot::DeterministicPilot;
use ovo_sim::replay::{PackedForkliftFrame, ReplayRecorder};
use ovo_sim::simulation::WarehouseSimulation;
use ovo_sim::trace::DecisionTrace;
use ovo_sim::wms::{AbcCongestionSlotter, CommandAck, HeuristicDispatcher};
use serde::{Deserialize, Serialize};
use std::sync::{Arc, RwLock};
use std::time::Duration;

pub struct AppState {
    pub sim: RwLock<WarehouseSimulation>,
    pub replay: RwLock<ReplayRecorder>,
    pub running: RwLock<bool>,
}

impl AppState {
    pub fn new(spec: &LayoutSpec, config: SimConfig) -> Result<Arc<Self>, ovo_schema::error::SchemaError> {
        let world = Arc::new(compile_layout(spec)?);
        let sim = WarehouseSimulation::new(world, config);
        let mut replay = ReplayRecorder::new(200);
        replay.record_tick(0, &sim.engine.forklifts);
        Ok(Arc::new(Self {
            sim: RwLock::new(sim),
            replay: RwLock::new(replay),
            running: RwLock::new(false),
        }))
    }
}

pub fn build_router(state: Arc<AppState>) -> Router {
    Router::new()
        .route("/api/health", get(health))
        .route("/api/layout/validate", post(validate_layout))
        .route("/api/sim/kpi", get(get_kpi))
        .route("/api/sim/command", post(submit_wms_command))
        .route("/api/sim/control", post(sim_control))
        .route("/api/sim/agent/{id}/telemetry", get(agent_telemetry))
        .route("/ws/frames", get(ws_frames))
        .with_state(state)
}

#[derive(Serialize)]
struct HealthResponse {
    status: &'static str,
    tick: u64,
    forklift_count: usize,
    slot_count: usize,
}

async fn health(State(state): State<Arc<AppState>>) -> Json<HealthResponse> {
    let sim = state.sim.read().unwrap();
    Json(HealthResponse {
        status: "ok",
        tick: sim.engine.tick,
        forklift_count: sim.engine.forklifts.len(),
        slot_count: sim.engine.world.slots.len(),
    })
}

#[derive(Serialize)]
struct ValidateResponse {
    slot_count: usize,
    bay_count: usize,
    aisle_count: usize,
    node_count: usize,
    sdf_bytes: usize,
    report: ValidationReport,
}

async fn validate_layout(
    Json(spec): Json<LayoutSpec>,
) -> Result<Json<ValidateResponse>, (StatusCode, String)> {
    let world = compile_layout(&spec).map_err(|e| (StatusCode::BAD_REQUEST, e.to_string()))?;
    Ok(Json(ValidateResponse {
        slot_count: world.slots.len(),
        bay_count: world.bays.len(),
        aisle_count: world.topology.aisles.len(),
        node_count: world.topology.nodes.len(),
        sdf_bytes: world.static_sdf.memory_bytes(),
        report: world.validation,
    }))
}

async fn get_kpi(State(state): State<Arc<AppState>>) -> Json<KpiSnapshot> {
    let sim = state.sim.read().unwrap();
    Json(KpiSnapshot::collect(&sim))
}

#[derive(Serialize)]
struct AckResponse {
    ack: String,
    task_id: Option<u32>,
}

async fn submit_wms_command(
    State(state): State<Arc<AppState>>,
    Json(cmd): Json<WmsCommand>,
) -> Json<AckResponse> {
    let mut sim = state.sim.write().unwrap();
    let ack = sim.submit_command(&cmd);
    let (label, task_id) = match ack {
        CommandAck::Accepted(tid) => ("accepted", Some(tid.0)),
        CommandAck::QueuedPendingVacancy => ("queued_pending_vacancy", None),
        CommandAck::RejectedInvalidAddress => ("rejected_invalid_address", None),
        CommandAck::RejectedOutOfSpec => ("rejected_out_of_spec", None),
        CommandAck::RejectedUnavailable => ("rejected_unavailable", None),
    };
    Json(AckResponse {
        ack: label.to_string(),
        task_id,
    })
}

#[derive(Deserialize)]
#[serde(tag = "action", rename_all = "snake_case")]
enum ControlRequest {
    Pause,
    Resume,
    Step { ticks: u32 },
    SetShield { enabled: bool },
    Seek { tick: u64 },
    SwapPilotDeterministic,
    SwapPilotNeural { model: MlpModel },
    SwapSlotterHeuristic,
    SwapSlotterNeural { model: MlpModel },
    SwapDispatcherHeuristic,
    SwapDispatcherNeural { model: MlpModel },
}

#[derive(Serialize)]
struct ControlResponse {
    ok: bool,
    tick: u64,
    replay_bytes: usize,
}

async fn sim_control(
    State(state): State<Arc<AppState>>,
    Json(req): Json<ControlRequest>,
) -> Json<ControlResponse> {
    match req {
        ControlRequest::Pause => {
            *state.running.write().unwrap() = false;
        }
        ControlRequest::Resume => {
            *state.running.write().unwrap() = true;
        }
        ControlRequest::Step { ticks } => {
            let mut sim = state.sim.write().unwrap();
            let mut replay = state.replay.write().unwrap();
            for _ in 0..ticks.min(2000) {
                sim.step();
                replay.record_tick(sim.engine.tick, &sim.engine.forklifts);
            }
        }
        ControlRequest::SetShield { enabled } => {
            state.sim.write().unwrap().set_shield_enabled(enabled);
        }
        ControlRequest::Seek { tick } => {
            let replay = state.replay.read().unwrap();
            if let Some((kf_tick, frames)) = replay.decode_keyframe_at_or_before(tick) {
                let mut sim = state.sim.write().unwrap();
                sim.engine.tick = kf_tick;
                for (i, fr) in frames.iter().enumerate() {
                    if i >= sim.engine.forklifts.len() {
                        break;
                    }
                    sim.engine.forklifts.x[i] = fr.x;
                    sim.engine.forklifts.y[i] = fr.y;
                    sim.engine.forklifts.yaw[i] = fr.yaw;
                    sim.engine.forklifts.v_front[i] = fr.v_front;
                    sim.engine.forklifts.steer[i] = fr.steer;
                    sim.engine.forklifts.mast_h[i] = fr.mast_h;
                    sim.engine.forklifts.mast_tilt_deg[i] = fr.mast_tilt_deg;
                    sim.engine.forklifts.battery_wh[i] = fr.battery_wh;
                    sim.engine.forklifts.status_flags[i] = fr.status_flags;
                }
                let engine = &mut sim.engine;
                engine
                    .spatial
                    .rebuild(&engine.forklifts.x, &engine.forklifts.y);
            }
        }
        ControlRequest::SwapPilotDeterministic => {
            state
                .sim
                .write()
                .unwrap()
                .swap_pilot(Box::new(DeterministicPilot));
        }
        ControlRequest::SwapPilotNeural { model } => {
            state
                .sim
                .write()
                .unwrap()
                .swap_pilot(Box::new(NeuralPilot::new(model)));
        }
        ControlRequest::SwapSlotterHeuristic => {
            state
                .sim
                .write()
                .unwrap()
                .swap_slotter(Box::new(AbcCongestionSlotter));
        }
        ControlRequest::SwapSlotterNeural { model } => {
            state
                .sim
                .write()
                .unwrap()
                .swap_slotter(Box::new(NeuralSlotter { scorer: model }));
        }
        ControlRequest::SwapDispatcherHeuristic => {
            state
                .sim
                .write()
                .unwrap()
                .swap_dispatcher(Box::new(HeuristicDispatcher));
        }
        ControlRequest::SwapDispatcherNeural { model } => {
            state
                .sim
                .write()
                .unwrap()
                .swap_dispatcher(Box::new(NeuralDispatcher { scorer: model }));
        }
    }

    let tick = state.sim.read().unwrap().engine.tick;
    let replay_bytes = state.replay.read().unwrap().memory_bytes();
    Json(ControlResponse {
        ok: true,
        tick,
        replay_bytes,
    })
}

#[derive(Serialize)]
struct AgentTelemetryResponse {
    forklift_id: u32,
    tick: u64,
    x: f32,
    y: f32,
    yaw: f32,
    v_front: f32,
    steer: f32,
    mast_h: f32,
    soc: f32,
    lidar_ranges: Vec<f32>,
    route_points: Vec<[f32; 2]>,
    recent_traces: Vec<DecisionTrace>,
}

async fn agent_telemetry(
    State(state): State<Arc<AppState>>,
    Path(id): Path<u32>,
) -> Result<Json<AgentTelemetryResponse>, StatusCode> {
    let sim = state.sim.read().unwrap();
    let idx = id as usize;
    if idx >= sim.engine.forklifts.len() {
        return Err(StatusCode::NOT_FOUND);
    }
    let view = SimView {
        world: &sim.engine.world,
        forklifts: &sim.engine.forklifts,
        slots: &sim.engine.slots,
        pallets: &sim.engine.pallets,
        spatial: &sim.engine.spatial,
    };
    let lidar = cast_virtual_lidar::<32>(view, idx, 15.0);
    let route_points = sim.traffic.routes[idx]
        .as_ref()
        .map(|r| {
            r.nodes
                .iter()
                .map(|nid| sim.engine.world.topology.nodes[nid.index()].pos.to_array())
                .collect()
        })
        .unwrap_or_default();
    let recent_traces = sim
        .engine
        .traces
        .traces_for_agent(ForkliftId::new(id), 32);

    Ok(Json(AgentTelemetryResponse {
        forklift_id: id,
        tick: sim.engine.tick,
        x: sim.engine.forklifts.x[idx],
        y: sim.engine.forklifts.y[idx],
        yaw: sim.engine.forklifts.yaw[idx],
        v_front: sim.engine.forklifts.v_front[idx],
        steer: sim.engine.forklifts.steer[idx],
        mast_h: sim.engine.forklifts.mast_h[idx],
        soc: sim.engine.forklifts.soc(&sim.engine.world, idx),
        lidar_ranges: lidar.to_vec(),
        route_points,
        recent_traces,
    }))
}

pub fn encode_binary_frame(tick: u64, frames: &[PackedForkliftFrame], out: &mut Vec<u8>) {
    out.clear();
    let payload: &[u8] = cast_slice(frames);
    out.reserve(16 + payload.len());
    out.extend_from_slice(&tick.to_le_bytes());
    out.extend_from_slice(&(frames.len() as u32).to_le_bytes());
    out.extend_from_slice(&0u32.to_le_bytes());
    out.extend_from_slice(payload);
}

async fn ws_frames(ws: WebSocketUpgrade, State(state): State<Arc<AppState>>) -> impl IntoResponse {
    ws.on_upgrade(move |socket| stream_frames(socket, state))
}

async fn stream_frames(mut socket: WebSocket, state: Arc<AppState>) {
    let mut frames = Vec::new();
    let mut buf = Vec::new();
    let mut interval = tokio::time::interval(Duration::from_millis(50));
    loop {
        interval.tick().await;
        let tick = {
            let sim = state.sim.read().unwrap();
            PackedForkliftFrame::pack_all(&sim.engine.forklifts, &mut frames);
            sim.engine.tick
        };
        encode_binary_frame(tick, &frames, &mut buf);
        if socket.send(Message::Binary(buf.clone().into())).await.is_err() {
            break;
        }
    }
}
