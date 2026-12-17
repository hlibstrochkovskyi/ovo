use crate::engine::SimEngine;
use crate::state::{DockPhase, status_flags};
use crate::traffic::TrafficCoordinator;
use crate::wms::WmsState;
use ovo_schema::world::CompiledWorld;
use rustc_hash::FxHashMap;
use serde::Serialize;

pub const CELL_METRES: f32 = 3.0;

#[derive(Clone, Copy, PartialEq, Eq, Debug, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum WaitCause {
    Reservation,
    Headway,
    ClosedRoad,
    Schedule,
    NoRoute,
    SafetyShield,
}

#[derive(Clone, Copy, Debug, Default, Serialize)]
pub struct AgentTime {
    pub shield_ticks: u64,
    pub cause: Option<WaitCause>,
    pub blocker: Option<u32>,
    pub current_wait_ticks: u64,
    pub wait_ticks: u64,
    pub longest_wait_ticks: u64,
    pub charging_ticks: u64,
    pub fault_ticks: u64,
    pub moving_ticks: u64,
    pub idle_ticks: u64,
    pub docking_ticks: u64,
}

#[derive(Default, Copy, Clone, Debug, Serialize)]
pub struct CellTime {
    pub waiting: u64,
    pub moving: u64,
    pub idle: u64,
    pub shield: u64,
}

pub struct Diagnostics {
    pub agents: Vec<AgentTime>,
    pub cells: FxHashMap<(i32, i32), CellTime>,
    pub picks: Vec<u32>,
    pub retrieval_height_m: f64,
    pub retrieval_count: u64,
}

impl Diagnostics {
    pub fn new(world: &CompiledWorld) -> Self {
        Self {
            agents: vec![AgentTime::default(); world.fleet_spawns.len()],
            cells: FxHashMap::default(),
            picks: vec![0; world.slots.len()],
            retrieval_height_m: 0.0,
            retrieval_count: 0,
        }
    }

    pub fn observe(&mut self, engine: &SimEngine, traffic: &TrafficCoordinator, wms: &WmsState) {
        let fleet = &engine.forklifts;
        let tick = engine.tick.saturating_sub(1);
        let now = tick as f32 * engine.config.dt;
        for (i, stats) in self.agents.iter_mut().enumerate() {
            let key = (
                (fleet.x[i] / CELL_METRES).floor() as i32,
                (fleet.y[i] / CELL_METRES).floor() as i32,
            );
            let cell = self.cells.entry(key).or_default();
            let shield = fleet.status_flags[i] & status_flags::SHIELD_ACTIVE != 0;
            if shield {
                stats.shield_ticks += 1;
                cell.shield += 1;
            }
            stats.cause = None;
            stats.blocker = None;
            if fleet.fault_until_tick[i] > tick {
                stats.fault_ticks += 1;
            } else if fleet.status_flags[i] & status_flags::CHARGING != 0 {
                stats.charging_ticks += 1;
            } else if fleet.v_rear[i].abs() >= 0.05 {
                stats.moving_ticks += 1;
                cell.moving += 1;
            } else if !wms.active_task_by_forklift[i].is_valid() {
                stats.idle_ticks += 1;
                cell.idle += 1;
            } else if let Some(other) = engine.stopped_by(i) {
                stats.cause = Some(WaitCause::Headway);
                stats.blocker = Some(other.0);
            } else if shield {
                stats.cause = Some(WaitCause::SafetyShield);
            } else if fleet.dock_phase[i] != DockPhase::Transit {
                stats.docking_ticks += 1;
            } else if let Some(plan) = &traffic.routes[i] {
                let holder = traffic.waiting_on[i];
                if holder.is_valid() {
                    stats.cause = Some(WaitCause::Reservation);
                    stats.blocker = Some(holder.0);
                } else if plan.needs_exit(&engine.world.topology)
                    && plan
                        .edges
                        .get(plan.base_len - 1)
                        .is_some_and(|e| traffic.edge_blocked[e.index()])
                {
                    stats.cause = Some(WaitCause::ClosedRoad);
                } else if plan
                    .departure_times_s
                    .get(plan.cursor)
                    .is_some_and(|&t| now < t)
                {
                    stats.cause = Some(WaitCause::Schedule);
                } else {
                    stats.idle_ticks += 1;
                    cell.idle += 1;
                }
            } else {
                stats.cause = Some(WaitCause::NoRoute);
            }
            if stats.cause.is_some() {
                stats.wait_ticks += 1;
                stats.current_wait_ticks += 1;
                stats.longest_wait_ticks = stats.longest_wait_ticks.max(stats.current_wait_ticks);
                cell.waiting += 1;
            } else {
                stats.current_wait_ticks = 0;
            }
        }
    }
}
