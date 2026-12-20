use axum::extract::ws::{Message, WebSocket, WebSocketUpgrade};
use axum::extract::{Path, State};
use axum::http::StatusCode;
use axum::response::IntoResponse;
use axum::routing::{get, post};
use axum::{Json, Router};
use bytemuck::cast_slice;
use ovo_schema::compiler::compile_layout;
use ovo_schema::geom::Vec2;
use ovo_schema::ids::ForkliftId;
use ovo_schema::spec::{LayoutSpec, WmsCommand};
use ovo_schema::validator::ValidationReport;
use ovo_sim::collision::{LIDAR_HEIGHT_M, SimView, lidar_scan};
use ovo_sim::engine::SimConfig;
use ovo_sim::kpi::KpiSnapshot;
use ovo_sim::nn::{
    MICRO_OBS_DIM, MlpModel, NeuralDispatcher, NeuralPilot, NeuralRouter, NeuralSlotter,
};
use ovo_sim::pilot::DeterministicPilot;
use ovo_sim::replay::{PackedForkliftFrame, ReplayRecorder};
use ovo_sim::shift::ShiftPlan;
use ovo_sim::simulation::inbound::{InboundError, InboundReceipt};
use ovo_sim::simulation::{WarehouseSimulation, check_obstacle_input};
use ovo_sim::state::DockPhase;
use ovo_sim::trace::DecisionTrace;
use ovo_sim::wms::{AbcCongestionSlotter, CommandAck, HeuristicDispatcher, TaskKind, TaskStatus};
use serde::{Deserialize, Serialize};
use std::sync::Arc;
use std::time::Duration;
use tokio::sync::RwLock;

mod analytics;
mod experiments;
mod lab;
mod recording;
mod studio;
mod web;
mod world_view;
pub use recording::{Recording, RunReport, ShiftReport, TimedInput};
pub use web::with_static_files;

pub struct AppState {
    session: Arc<RwLock<Session>>,
}

struct Session {
    layout: LayoutSpec,
    sim: WarehouseSimulation,
    config: SimConfig,
    history: analytics::History,
    replay: ReplayRecorder,
    running: bool,
    speed: u32,
    inputs: Vec<TimedInput>,
    latest_tick: u64,
}

#[derive(Clone, Deserialize, Serialize)]
#[serde(tag = "action", rename_all = "snake_case")]
enum Input {
    StartShift {
        plan: ShiftPlan,
    },
    StopShift,
    Command {
        command: WmsCommand,
    },
    Enqueue {
        command: WmsCommand,
    },
    CancelInbound {
        command_id: u64,
    },
    SetShield {
        enabled: bool,
    },
    FaultForklift {
        forklift_id: u32,
        duration_ticks: u32,
    },
    RepairForklift {
        forklift_id: u32,
    },
    PlaceObstacle {
        center: [f32; 2],
        size: [f32; 2],
        #[serde(default)]
        yaw: f32,
        duration_ticks: Option<u32>,
    },
    ClearObstacle {
        obstacle_id: u32,
    },
    SwapPilotDeterministic,
    SwapPilotNeural {
        model: MlpModel,
    },
    SwapSlotterHeuristic,
    SwapSlotterNeural {
        model: MlpModel,
    },
    SwapDispatcherHeuristic,
    SwapDispatcherNeural {
        model: MlpModel,
    },
    SwapRouterHeuristic,
    SwapRouterNeural {
        model: MlpModel,
    },
}

enum Effect {
    Control,
    Rejected(&'static str),
    Command(CommandAck),
    Inbound(Result<bool, InboundError>),
}

impl Effect {
    fn changed(&self) -> bool {
        matches!(
            self,
            Self::Control
                | Self::Command(CommandAck::Accepted(_) | CommandAck::QueuedPendingVacancy)
                | Self::Inbound(Ok(true))
        )
    }
}

impl Input {
    fn validate(&self, fleet_size: usize, tick: u64) -> Result<(), &'static str> {
        match self {
            Self::StartShift { plan } => plan.validate(),
            Self::FaultForklift { forklift_id, .. } | Self::RepairForklift { forklift_id }
                if *forklift_id as usize >= fleet_size =>
            {
                Err("unknown forklift")
            }
            Self::FaultForklift {
                duration_ticks: 0, ..
            } => Err("fault duration must be positive"),
            Self::FaultForklift { duration_ticks, .. }
                if tick.checked_add(u64::from(*duration_ticks)).is_none() =>
            {
                Err("fault deadline overflow")
            }
            Self::PlaceObstacle {
                center,
                size,
                yaw,
                duration_ticks,
            } => check_obstacle_input(
                Vec2::from_array(*center),
                Vec2::from_array(*size),
                *yaw,
                *duration_ticks,
                tick,
            )
            .map(|_| ()),
            Self::SwapPilotNeural { model } => model.check_shape(MICRO_OBS_DIM, 2, 256),
            Self::SwapSlotterNeural { model } => model.check_slotter_shape(),
            Self::SwapDispatcherNeural { model } => model.check_dispatcher_shape(),
            Self::SwapRouterNeural { model } => model.check_router_shape(),
            _ => Ok(()),
        }
    }

    fn apply(&self, sim: &mut WarehouseSimulation) -> Effect {
        match self {
            Self::StartShift { plan } => {
                if let Err(why) = sim.start_shift(plan.clone()) {
                    return Effect::Rejected(why);
                }
            }
            Self::StopShift => {
                if let Err(why) = sim.stop_shift() {
                    return Effect::Rejected(why);
                }
            }
            Self::Command { command } => return Effect::Command(sim.submit_command(command)),
            Self::Enqueue { command } => return Effect::Inbound(sim.enqueue_inbound(command)),
            Self::CancelInbound { command_id } => {
                return Effect::Inbound(sim.cancel_inbound(*command_id));
            }
            Self::SetShield { enabled } => sim.set_shield_enabled(*enabled),
            Self::FaultForklift {
                forklift_id,
                duration_ticks,
            } => {
                if let Err(why) = sim.fault_forklift(ForkliftId::new(*forklift_id), *duration_ticks)
                {
                    return Effect::Rejected(why);
                }
            }
            Self::RepairForklift { forklift_id } => {
                if let Err(why) = sim.repair_forklift(ForkliftId::new(*forklift_id)) {
                    return Effect::Rejected(why);
                }
            }
            Self::PlaceObstacle {
                center,
                size,
                yaw,
                duration_ticks,
            } => {
                if let Err(why) = sim.place_obstacle(
                    Vec2::from_array(*center),
                    Vec2::from_array(*size),
                    *yaw,
                    *duration_ticks,
                ) {
                    return Effect::Rejected(why);
                }
            }
            Self::ClearObstacle { obstacle_id } => {
                if let Err(why) = sim.clear_obstacle(*obstacle_id) {
                    return Effect::Rejected(why);
                }
            }
            Self::SwapPilotDeterministic => sim.swap_pilot(Box::new(DeterministicPilot)),
            Self::SwapPilotNeural { model } => {
                sim.swap_pilot(Box::new(NeuralPilot::new(model.clone())))
            }
            Self::SwapSlotterHeuristic => sim.swap_slotter(Box::new(AbcCongestionSlotter)),
            Self::SwapSlotterNeural { model } => sim.swap_slotter(Box::new(NeuralSlotter {
                scorer: model.clone(),
            })),
            Self::SwapDispatcherHeuristic => sim.swap_dispatcher(Box::new(HeuristicDispatcher)),
            Self::SwapDispatcherNeural { model } => {
                sim.swap_dispatcher(Box::new(NeuralDispatcher {
                    scorer: model.clone(),
                }))
            }
            Self::SwapRouterHeuristic => sim.swap_router(None),
            Self::SwapRouterNeural { model } => {
                sim.swap_router(Some(NeuralRouter::new(model.clone())))
            }
        }
        Effect::Control
    }
}

impl Session {
    fn submit(&mut self, input: Input) -> Effect {
        let tick = self.sim.engine.tick;
        let effect = input.apply(&mut self.sim);
        if !effect.changed() {
            return effect;
        }
        if tick < self.latest_tick {
            self.inputs
                .truncate(self.inputs.partition_point(|e| e.tick <= tick));
            self.replay.keyframes.retain(|kf| kf.tick <= tick);
            self.replay.slot_journal.retain(|e| e.tick <= tick);
            self.latest_tick = tick;
        }
        self.inputs.push(TimedInput { tick, input });
        effect
    }

    fn step(&mut self) {
        self.history.record(&self.sim);
        self.sim.step();
        let tick = self.sim.engine.tick;
        if tick <= self.latest_tick {
            let start = self.inputs.partition_point(|e| e.tick < tick);
            for event in self.inputs[start..].iter().take_while(|e| e.tick == tick) {
                event.input.apply(&mut self.sim);
            }
        } else {
            self.replay.record_tick(tick, &self.sim.engine.forklifts);
            self.latest_tick = tick;
        }
    }

    fn seek(&mut self, tick: u64) -> Result<(), &'static str> {
        if tick > self.latest_tick {
            return Err("tick outside recorded history");
        }
        self.running = false;
        if tick < self.sim.engine.tick {
            self.history = analytics::History::new(self.config.dt);
            self.sim = WarehouseSimulation::new(self.sim.engine.world.clone(), self.config);
            for event in self.inputs.iter().take_while(|e| e.tick == 0) {
                event.input.apply(&mut self.sim);
            }
        }
        while self.sim.engine.tick < tick {
            self.step();
        }
        Ok(())
    }

    fn new(layout: LayoutSpec, config: SimConfig) -> Result<Self, ovo_schema::error::SchemaError> {
        let world = Arc::new(compile_layout(&layout)?);
        let sim = WarehouseSimulation::new(world, config);
        let mut replay = ReplayRecorder::new(200);
        replay.record_tick(0, &sim.engine.forklifts);
        Ok(Self {
            layout,
            sim,
            config,
            history: analytics::History::new(config.dt),
            replay,
            running: false,
            speed: 1,
            inputs: Vec::new(),
            latest_tick: 0,
        })
    }
}

impl AppState {
    fn from_session(session: Session) -> Arc<Self> {
        Arc::new(Self {
            session: Arc::new(RwLock::new(session)),
        })
    }

    pub fn new(
        spec: &LayoutSpec,
        config: SimConfig,
    ) -> Result<Arc<Self>, ovo_schema::error::SchemaError> {
        Ok(Self::from_session(Session::new(spec.clone(), config)?))
    }

    pub async fn advance_if_running(&self) {
        let session = self.session.clone();
        tokio::task::spawn_blocking(move || {
            let speed = session.blocking_read().speed;
            for _ in 0..speed {
                let mut session = session.blocking_write();
                if !session.running {
                    return;
                }
                session.step();
            }
        })
        .await
        .expect("simulation step failed");
    }
}

pub fn build_router(state: Arc<AppState>) -> Router {
    session_router(state)
        .merge(studio::routes())
        .merge(lab::routes())
        .merge(experiments::routes())
}

fn session_router(state: Arc<AppState>) -> Router {
    Router::new()
        .route("/api/health", get(health))
        .route("/api/layout", get(recording::layout))
        .route("/api/world", get(world_view::world))
        .route("/api/models/pilot", get(shipped_pilot))
        .route("/api/models/{name}", get(shipped_model))
        .route("/api/sim/slots", get(world_view::slot_occupancy))
        .route("/api/sim/obstacles", get(world_view::obstacles))
        .route("/api/sim/recording", get(recording::export))
        .route("/api/sim/status", get(recording::status))
        .route("/api/layout/validate", post(validate_layout))
        .route("/api/sim/analysis", get(analytics::analysis))
        .route("/api/sim/history.csv", get(analytics::csv))
        .route("/api/sim/kpi", get(get_kpi))
        .route("/api/sim/command", post(submit_wms_command))
        .route("/api/sim/outbound", get(outbound_docks))
        .route("/api/sim/inbound", get(inbound_docks).post(enqueue_inbound))
        .route(
            "/api/sim/inbound/{id}",
            get(inbound_receipt).delete(cancel_inbound),
        )
        .route("/api/sim/control", post(sim_control))
        .route("/api/sim/agent/{id}/telemetry", get(agent_telemetry))
        .route("/ws/frames", get(ws_frames))
        .with_state(state)
}

const SHIPPED_PILOT: &str = include_str!("../../../models/driving_school_pilot.json");
const SHIPPED_WAREHOUSE_PILOT: &str = include_str!("../../../models/warehouse_pilot.json");
const SHIPPED_MANEUVER: &str = include_str!("../../../models/maneuver_pilot.json");
const SHIPPED_CROSSING: &str = include_str!("../../../models/shared_crossing.json");
const SHIPPED_DISPATCHER: &str = include_str!("../../../models/dispatcher.json");
const SHIPPED_SLOTTER: &str = include_str!("../../../models/slotter.json");
const SHIPPED_ROUTER: &str = include_str!("../../../models/router.json");

async fn shipped_pilot() -> impl IntoResponse {
    (
        [(axum::http::header::CONTENT_TYPE, "application/json")],
        SHIPPED_PILOT,
    )
}

async fn shipped_model(Path(name): Path<String>) -> Result<impl IntoResponse, StatusCode> {
    let body = match name.as_str() {
        "pilot" => SHIPPED_PILOT,
        "warehouse" => SHIPPED_WAREHOUSE_PILOT,
        "maneuver" => SHIPPED_MANEUVER,
        "crossing" => SHIPPED_CROSSING,
        "dispatcher" => SHIPPED_DISPATCHER,
        "slotter" => SHIPPED_SLOTTER,
        "router" => SHIPPED_ROUTER,
        _ => return Err(StatusCode::NOT_FOUND),
    };
    Ok((
        [(axum::http::header::CONTENT_TYPE, "application/json")],
        body,
    ))
}

#[derive(Serialize)]
struct HealthResponse {
    status: &'static str,
    tick: u64,
    forklift_count: usize,
    slot_count: usize,
}

async fn health(State(state): State<Arc<AppState>>) -> Json<HealthResponse> {
    let session = state.session.read().await;
    let sim = &session.sim;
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
    let world = tokio::task::spawn_blocking(move || compile_layout(&spec))
        .await
        .map_err(|e| (StatusCode::INTERNAL_SERVER_ERROR, e.to_string()))?
        .map_err(|e| (StatusCode::BAD_REQUEST, e.to_string()))?;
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
    let session = state.session.read().await;
    let sim = &session.sim;
    Json(KpiSnapshot::collect(sim))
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
    let Effect::Command(ack) = state
        .session
        .write()
        .await
        .submit(Input::Command { command: cmd })
    else {
        unreachable!()
    };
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

type InboundResponse = Result<Json<InboundReceipt>, (StatusCode, Json<InboundError>)>;

fn inbound_error(error: InboundError) -> (StatusCode, Json<InboundError>) {
    let code = match error {
        InboundError::QueueFull => StatusCode::TOO_MANY_REQUESTS,
        InboundError::UnknownCommand => StatusCode::NOT_FOUND,
        InboundError::IdConflict | InboundError::AlreadyAdmitted => StatusCode::CONFLICT,
        _ => StatusCode::UNPROCESSABLE_ENTITY,
    };
    (code, Json(error))
}

async fn outbound_docks(State(state): State<Arc<AppState>>) -> impl IntoResponse {
    let session = state.session.read().await;
    Json(session.sim.outbound_docks()).into_response()
}

async fn inbound_docks(State(state): State<Arc<AppState>>) -> impl IntoResponse {
    let session = state.session.read().await;
    Json(session.sim.inbound_docks()).into_response()
}

fn get_receipt(session: &Session, id: u64) -> InboundResponse {
    session
        .sim
        .inbound_receipt(id)
        .map(Json)
        .ok_or_else(|| inbound_error(InboundError::UnknownCommand))
}

async fn inbound_receipt(
    State(state): State<Arc<AppState>>,
    Path(id): Path<u64>,
) -> InboundResponse {
    let session = state.session.read().await;
    get_receipt(&session, id)
}

async fn enqueue_inbound(
    State(state): State<Arc<AppState>>,
    Json(cmd): Json<WmsCommand>,
) -> InboundResponse {
    let WmsCommand::Putaway { command_id, .. } = cmd else {
        return Err(inbound_error(InboundError::NotPutaway));
    };
    let mut session = state.session.write().await;
    let Effect::Inbound(result) = session.submit(Input::Enqueue { command: cmd }) else {
        unreachable!()
    };
    result.map_err(inbound_error)?;
    get_receipt(&session, command_id)
}

async fn cancel_inbound(
    State(state): State<Arc<AppState>>,
    Path(id): Path<u64>,
) -> InboundResponse {
    let mut session = state.session.write().await;
    let Effect::Inbound(result) = session.submit(Input::CancelInbound { command_id: id }) else {
        unreachable!()
    };
    result.map_err(inbound_error)?;
    get_receipt(&session, id)
}

#[derive(Deserialize)]
#[serde(untagged)]
enum ControlRequest {
    Playback(Playback),
    Input(Input),
}

#[derive(Deserialize)]
#[serde(tag = "action", rename_all = "snake_case")]
enum Playback {
    Pause,
    Resume,
    Step { ticks: u32 },
    Seek { tick: u64 },
    Speed { ticks_per_step: u32 },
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
) -> Result<Json<ControlResponse>, (StatusCode, &'static str)> {
    if let ControlRequest::Input(
        Input::Command { .. } | Input::Enqueue { .. } | Input::CancelInbound { .. },
    ) = &req
    {
        return Err((
            StatusCode::UNPROCESSABLE_ENTITY,
            "use the command or inbound endpoint",
        ));
    }
    let mut session = state.session.clone().write_owned().await;
    tokio::task::spawn_blocking(move || {
        match req {
            ControlRequest::Playback(Playback::Pause) => session.running = false,
            ControlRequest::Playback(Playback::Resume) => session.running = true,
            ControlRequest::Playback(Playback::Step { ticks }) => {
                if ticks > 2000 {
                    return Err((StatusCode::BAD_REQUEST, "step exceeds 2000 ticks"));
                }
                for _ in 0..ticks {
                    session.step();
                }
            }
            ControlRequest::Playback(Playback::Speed { ticks_per_step }) => {
                if !(1..=64).contains(&ticks_per_step) {
                    return Err((StatusCode::BAD_REQUEST, "speed must be 1 to 64 ticks"));
                }
                session.speed = ticks_per_step;
            }
            ControlRequest::Playback(Playback::Seek { tick }) => session
                .seek(tick)
                .map_err(|e| (StatusCode::BAD_REQUEST, e))?,
            ControlRequest::Input(input) => {
                input
                    .validate(session.sim.engine.forklifts.len(), session.sim.engine.tick)
                    .map_err(|why| (StatusCode::UNPROCESSABLE_ENTITY, why))?;
                if let Effect::Rejected(why) = session.submit(input) {
                    return Err((StatusCode::CONFLICT, why));
                }
            }
        }
        Ok(Json(ControlResponse {
            ok: true,
            tick: session.sim.engine.tick,
            replay_bytes: session.replay.memory_bytes(),
        }))
    })
    .await
    .map_err(|_| {
        (
            StatusCode::INTERNAL_SERVER_ERROR,
            "simulation worker failed",
        )
    })?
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
    status_flags: u16,
    dock_phase: DockPhase,
    pilot: &'static str,
    waiting_on: Option<u32>,
    stopped_by: Option<u32>,
    fault_until_tick: Option<u64>,
    tick_seconds: f32,
    task: Option<TaskView>,
    lidar_height_m: f32,
    lidar_ranges: Vec<f32>,
    time: ovo_sim::diagnostics::AgentTime,
    activity: Vec<[u64; 6]>,
    sweep: Vec<[[f32; 2]; 4]>,
    waiting_group: Option<u32>,
    route_points: Vec<[f32; 2]>,
    recent_traces: Vec<DecisionTrace>,
}

#[derive(Serialize)]
struct TaskView {
    id: u32,
    kind: TaskKind,
    status: TaskStatus,
    sku_id: u32,
    source: Option<String>,
    target: Option<String>,
    created_tick: u64,
}

async fn agent_telemetry(
    State(state): State<Arc<AppState>>,
    Path(id): Path<u32>,
) -> Result<Json<AgentTelemetryResponse>, StatusCode> {
    let session = state.session.read().await;
    let sim = &session.sim;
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
        obstacles: &sim.engine.obstacle_bodies,
    };
    let lidar = lidar_scan(view, idx);
    let route_points = sim.traffic.routes[idx]
        .as_ref()
        .map(|r| {
            r.nodes
                .iter()
                .skip(r.cursor + 1)
                .map(|nid| sim.engine.world.topology.nodes[nid.index()].pos.to_array())
                .collect()
        })
        .unwrap_or_default();
    let recent_traces = sim.engine.traces.traces_for_agent(ForkliftId::new(id), 32);
    let slots = &sim.engine.world.slots;
    let address = |slot: ovo_schema::ids::SlotId| {
        slot.is_valid()
            .then(|| slots.addresses[slot.index()].clone())
    };
    let task = sim
        .wms
        .active_task_by_forklift
        .get(idx)
        .filter(|t| t.is_valid())
        .map(|t| {
            let task = &sim.wms.tasks[t.index()];
            TaskView {
                id: task.id.0,
                kind: task.kind,
                status: task.status,
                sku_id: task.sku_id,
                source: address(task.source_slot),
                target: address(task.target_slot),
                created_tick: task.created_tick,
            }
        });
    let waiting = sim.traffic.waiting_on[idx];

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
        status_flags: sim.engine.forklifts.status_flags[idx],
        dock_phase: sim.engine.forklifts.dock_phase[idx],
        pilot: sim.pilot.name(),
        waiting_on: waiting.is_valid().then_some(waiting.0),
        stopped_by: sim.engine.stopped_by(idx).map(|fid| fid.0),
        fault_until_tick: Some(sim.engine.forklifts.fault_until_tick[idx])
            .filter(|&until| until > sim.engine.tick),
        tick_seconds: sim.engine.config.dt,
        task,
        lidar_height_m: LIDAR_HEIGHT_M,
        lidar_ranges: lidar.to_vec(),
        time: sim.diagnostics.agents[idx],
        activity: session.history.activity(idx, &sim.diagnostics.agents[idx]),
        sweep: analytics::sweep(sim, idx),
        waiting_group: Some(sim.traffic.waiting_for_group[idx])
            .filter(|g| g.is_valid())
            .map(|g| g.0),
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
    interval.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Skip);
    let mut sent = None;
    let mut idle = 0;
    loop {
        interval.tick().await;
        let tick = {
            let session = state.session.read().await;
            let sim = &session.sim;
            let tick = sim.engine.tick;
            if sent == Some(tick) && idle < 20 {
                idle += 1;
                continue;
            }
            PackedForkliftFrame::pack_all(&sim.engine.forklifts, &mut frames);
            tick
        };
        sent = Some(tick);
        idle = 0;
        encode_binary_frame(tick, &frames, &mut buf);
        if socket
            .send(Message::Binary(buf.clone().into()))
            .await
            .is_err()
        {
            break;
        }
    }
}
