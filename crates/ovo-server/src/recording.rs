use super::{AppState, Effect, Input, Session};
use axum::{Json, extract::State};
use ovo_schema::spec::{LayoutSpec, VelocityClass, WmsCommand};
use ovo_sim::engine::SimConfig;
use ovo_sim::kpi::KpiSnapshot;
use ovo_sim::shift::{ShiftPlan, ShiftStats};
use serde::{Deserialize, Serialize};
use std::sync::Arc;

const VERSION: u32 = 2;

#[derive(Clone, Serialize, Deserialize)]
pub struct TimedInput {
    pub tick: u64,
    #[serde(flatten)]
    pub(super) input: Input,
}

impl TimedInput {
    pub fn start_shift(tick: u64, plan: ShiftPlan) -> Self {
        Self {
            tick,
            input: Input::StartShift { plan },
        }
    }

    pub fn swap_dispatcher_neural(tick: u64, model: ovo_sim::nn::MlpModel) -> Self {
        Self {
            tick,
            input: Input::SwapDispatcherNeural { model },
        }
    }

    pub fn swap_slotter_neural(tick: u64, model: ovo_sim::nn::MlpModel) -> Self {
        Self {
            tick,
            input: Input::SwapSlotterNeural { model },
        }
    }

    pub fn swap_pilot_neural(tick: u64, model: ovo_sim::nn::MlpModel) -> Self {
        Self {
            tick,
            input: Input::SwapPilotNeural { model },
        }
    }

    pub fn swap_router_neural(tick: u64, model: ovo_sim::nn::MlpModel) -> Self {
        Self {
            tick,
            input: Input::SwapRouterNeural { model },
        }
    }
}

#[derive(Serialize, Deserialize)]
pub struct Recording {
    version: u32,
    layout: LayoutSpec,
    config: SimConfig,
    tick: u64,
    latest_tick: u64,
    inputs: Vec<TimedInput>,
    physics_hash: String,
}

#[derive(Serialize)]
pub struct ShiftReport {
    pub demand_hash: Option<String>,
    pub plan: ShiftPlan,
    pub start_tick: u64,
    pub end_tick: u64,
    pub stopped: bool,
    pub seeded_pallets: usize,
    pub stats: ShiftStats,
}

#[derive(Serialize)]
pub struct RunReport {
    pub shift: Option<ShiftReport>,
    pub can_seed_inventory: bool,
    pub tick_seconds: f32,
    pub running: bool,
    pub speed: u32,
    pub pilot: &'static str,
    pub dispatcher: &'static str,
    pub slotter: &'static str,
    pub router: &'static str,
    pub shield_enabled: bool,
    pub latest_tick: u64,
    pub input_count: usize,
    pub physics_hash: String,
    pub completed_relocations: u64,
    pub active_tasks: usize,
    pub kpi: KpiSnapshot,
}

impl Session {
    fn physics_hash(&self) -> String {
        format!("{:016x}", self.sim.engine.state_hash())
    }

    fn report(&self) -> RunReport {
        RunReport {
            shift: self.sim.shift.as_ref().map(|driver| ShiftReport {
                demand_hash: driver
                    .program
                    .as_ref()
                    .map(|p| format!("{:016x}", p.fingerprint)),
                plan: driver.plan.clone(),
                start_tick: driver.start_tick,
                end_tick: driver.end_tick,
                stopped: driver.stopped,
                seeded_pallets: driver.seeded_pallets,
                stats: driver.stats,
            }),
            can_seed_inventory: self.sim.can_seed_inventory(),
            tick_seconds: self.config.dt,
            running: self.running,
            speed: self.speed,
            pilot: self.sim.pilot.name(),
            dispatcher: self.sim.dispatcher.name(),
            slotter: self.sim.slotter.name(),
            router: if self.sim.traffic.router.is_some() {
                "neural_sipp_router"
            } else {
                "sipp_heuristic"
            },
            shield_enabled: self.sim.engine.config.shield.enabled,
            latest_tick: self.latest_tick,
            input_count: self.inputs.len(),
            physics_hash: self.physics_hash(),
            completed_relocations: self.sim.wms.completed_relocations,
            active_tasks: self
                .sim
                .wms
                .active_task_by_forklift
                .iter()
                .filter(|t| t.is_valid())
                .count(),
            kpi: KpiSnapshot::collect(&self.sim),
        }
    }

    fn run_inputs(&mut self, events: Vec<TimedInput>, end_tick: u64) -> Result<(), String> {
        let mut previous = self.sim.engine.tick;
        if end_tick < previous {
            return Err("end tick precedes the current position".into());
        }
        for event in &events {
            if !(previous..=end_tick).contains(&event.tick) {
                return Err(format!(
                    "tick {} outside {previous}..={end_tick}",
                    event.tick
                ));
            }
            event
                .input
                .validate(self.sim.engine.forklifts.len(), event.tick)
                .map_err(|why| format!("tick {}: {why}", event.tick))?;
            previous = event.tick;
        }
        for event in events {
            while self.sim.engine.tick < event.tick {
                self.step();
            }
            let effect = self.submit(event.input);
            if !effect.changed() {
                let reason = match effect {
                    Effect::Command(ack) => format!("{ack:?}"),
                    Effect::Inbound(result) => format!("{result:?}"),
                    Effect::Rejected(why) => why.to_owned(),
                    Effect::Control => unreachable!(),
                };
                return Err(format!(
                    "input at tick {} had no effect: {reason}",
                    event.tick
                ));
            }
        }
        while self.sim.engine.tick < end_tick {
            self.step();
        }
        Ok(())
    }
}

impl Recording {
    pub fn restore(self) -> Result<Arc<AppState>, String> {
        if self.version != VERSION {
            return Err(format!("unsupported recording version {}", self.version));
        }
        if self.tick > self.latest_tick
            || !std::time::Duration::try_from_secs_f32(self.config.dt).is_ok_and(|dt| !dt.is_zero())
            || self.config.trace_capacity > 1_000_000
        {
            return Err("invalid recording clock or trace capacity".into());
        }
        let mut session = Session::new(self.layout, self.config).map_err(|err| err.to_string())?;
        session.run_inputs(self.inputs, self.latest_tick)?;
        session.seek(self.tick)?;
        if self.physics_hash != session.physics_hash() {
            return Err(format!("physics diverged at tick {}", self.tick));
        }
        Ok(AppState::from_session(session))
    }
}

impl AppState {
    pub async fn step_seconds(&self) -> f32 {
        self.session.read().await.config.dt
    }

    pub async fn demo_inputs(&self, count: usize) -> Result<Vec<TimedInput>, String> {
        if count == 0 {
            return Ok(Vec::new());
        }
        let session = self.session.read().await;
        let docks = session.sim.inbound_docks();
        let mut available: Vec<_> = docks.iter().map(|d| d.capacity - d.waiting).collect();
        if count > available.iter().sum::<usize>() {
            return Err("demo exceeds available inbound capacity".into());
        }
        let pallet = session
            .layout
            .pallet_catalog
            .first()
            .ok_or("no pallet type in layout")?;
        let mut command_id = 0u64;
        let mut events = Vec::with_capacity(count);
        let mut di = 0;
        for i in 0..count {
            while available[di] == 0 {
                di = (di + 1) % docks.len();
            }
            available[di] -= 1;
            command_id += 1;
            while session.sim.inbound_receipt(command_id).is_some() {
                command_id += 1;
            }
            events.push(TimedInput {
                tick: session.sim.engine.tick,
                input: Input::Enqueue {
                    command: WmsCommand::Putaway {
                        command_id,
                        sku_id: i as u32 + 1,
                        pallet_spec_id: pallet.id.clone(),
                        mass_kg: pallet.max_mass_kg.min(500.0),
                        velocity_class: VelocityClass::A,
                        source_dock_id: docks[di].dock_id.to_string(),
                        target_address: None,
                    },
                },
            });
            di = (di + 1) % docks.len();
        }
        Ok(events)
    }

    pub async fn recording(&self) -> Recording {
        let session = self.session.read().await;
        Recording {
            version: VERSION,
            layout: session.layout.clone(),
            config: session.config,
            tick: session.sim.engine.tick,
            latest_tick: session.latest_tick,
            inputs: session.inputs.clone(),
            physics_hash: session.physics_hash(),
        }
    }

    pub async fn run_until(
        &self,
        events: Vec<TimedInput>,
        end_tick: u64,
    ) -> Result<RunReport, String> {
        let mut session = self.session.clone().write_owned().await;
        tokio::task::spawn_blocking(move || {
            session.run_inputs(events, end_tick)?;
            Ok(session.report())
        })
        .await
        .map_err(|e| e.to_string())?
    }

    pub async fn report(&self) -> RunReport {
        self.session.read().await.report()
    }
}

pub(super) async fn export(State(state): State<Arc<AppState>>) -> Json<Recording> {
    Json(state.recording().await)
}

pub(super) async fn layout(State(state): State<Arc<AppState>>) -> Json<LayoutSpec> {
    Json(state.session.read().await.layout.clone())
}

pub(super) async fn status(State(state): State<Arc<AppState>>) -> Json<RunReport> {
    Json(state.report().await)
}
