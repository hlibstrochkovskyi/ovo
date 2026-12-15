use super::{Event, EventKind, SurrogateEngine};
use crate::state::SlotOccupancy;
use crate::traits::Slotter;
use crate::wms::CommandAck;
use ovo_schema::ids::{DockId, ForkliftId, TaskId};
use ovo_schema::spec::{DockKind, VelocityClass, WmsCommand};
use ovo_schema::world::CompiledDock;
use rustc_hash::FxHashSet;
use serde::{Deserialize, Serialize};
use std::collections::VecDeque;

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct DockMetrics {
    pub dock_id: String,
    pub inbound: bool,
    pub arrivals: u64,
    pub admitted: u64,
    pub completed: u64,
    pub blocked: u64,
    pub waiting: usize,
    pub peak_waiting: usize,
    pub queue_full: u64,
    pub unavailable: u64,
    pub invalid: u64,
    pub total_wait_s: f64,
    pub oldest_wait_s: f64,
}

impl DockMetrics {
    pub fn rejected(&self) -> u64 {
        self.queue_full + self.unavailable + self.invalid
    }
}

struct Request {
    time_s: f64,
    command: WmsCommand,
}

pub(super) struct DockQueue {
    waiting: VecDeque<Request>,
    outbound_service: VecDeque<TaskId>,
    admitted_tasks: FxHashSet<TaskId>,
    ready_s: f64,
    interval_s: f64,
    pub(super) metrics: DockMetrics,
}

impl DockQueue {
    pub(super) fn new(dock: &CompiledDock) -> Self {
        Self {
            waiting: VecDeque::new(),
            outbound_service: VecDeque::new(),
            admitted_tasks: FxHashSet::default(),
            ready_s: 0.0,
            interval_s: if dock.throughput_pallets_per_hr.is_finite()
                && dock.throughput_pallets_per_hr > 0.0
            {
                3600.0 / f64::from(dock.throughput_pallets_per_hr)
            } else {
                0.0
            },
            metrics: DockMetrics {
                dock_id: dock.spec_id.clone(),
                inbound: matches!(dock.kind, DockKind::Inbound | DockKind::AutoConveyorIn),
                ..DockMetrics::default()
            },
        }
    }

    pub(super) fn complete(&mut self, tid: TaskId) {
        if self.admitted_tasks.remove(&tid) {
            self.metrics.completed += 1;
        }
    }

    fn block(&mut self, tid: TaskId) {
        if self.admitted_tasks.remove(&tid) {
            self.metrics.blocked += 1;
        }
    }

    pub(super) fn snapshot(&self, now_s: f64) -> DockMetrics {
        DockMetrics {
            waiting: self.waiting.len(),
            oldest_wait_s: self.waiting.front().map_or(0.0, |r| now_s - r.time_s),
            ..self.metrics.clone()
        }
    }
}

impl SurrogateEngine {
    pub fn set_dock_queue_capacity(&mut self, capacity: usize) {
        self.dock_queue_capacity = capacity;
        for dock in &mut self.docks {
            let removed = dock.waiting.len().saturating_sub(capacity);
            dock.waiting.truncate(capacity);
            dock.metrics.queue_full += removed as u64;
        }
    }

    pub fn dock_queue_capacity(&self) -> usize {
        self.dock_queue_capacity
    }

    pub(super) fn arrive(&mut self, skus: u32, slotter: &dyn Slotter) {
        let sku_id = 1 + self.rng.next_u32() % skus;
        let inbound = self.rng.next_f32() < 0.5;
        let dock_draw = self.rng.next_u64();
        let mass_kg = self.rng.range_f32(300.0, 1100.0);
        let command_id = self.demand_arrivals;
        let is_inbound = !self.inbound.is_empty() && (self.outbound.is_empty() || inbound);
        let choices = if is_inbound {
            &self.inbound
        } else {
            &self.outbound
        };
        if choices.is_empty() {
            self.no_dock += 1;
            return;
        }
        let dock = choices[(dock_draw % choices.len() as u64) as usize];
        let di = dock.index();
        self.docks[di].metrics.arrivals += 1;
        if self.docks[di].interval_s == 0.0 {
            self.docks[di].metrics.invalid += 1;
            return;
        }
        let dock_name = self.world.docks[di].spec_id.clone();
        let command = if is_inbound {
            WmsCommand::Putaway {
                command_id,
                sku_id,
                pallet_spec_id: self.world.pallets[0].id.clone(),
                mass_kg,
                velocity_class: if sku_id <= skus / 5 {
                    VelocityClass::A
                } else if sku_id <= skus / 2 {
                    VelocityClass::B
                } else {
                    VelocityClass::C
                },
                source_dock_id: dock_name,
                target_address: None,
            }
        } else {
            WmsCommand::Retrieve {
                command_id,
                sku_id,
                pallet_id: None,
                target_dock_id: dock_name,
                sequence_index: command_id as u32,
                deadline_tick: (self.now_s * 20.0) as u64 + 7200,
            }
        };
        let queue = &mut self.docks[di];
        queue.waiting.push_back(Request {
            time_s: self.now_s,
            command,
        });
        self.admit(dock, slotter);
        let queue = &mut self.docks[di];
        if queue.waiting.len() > self.dock_queue_capacity {
            queue.waiting.pop_back();
            queue.metrics.queue_full += 1;
        }
        queue.metrics.peak_waiting = queue.metrics.peak_waiting.max(queue.waiting.len());
    }

    pub(super) fn admit(&mut self, dock: DockId, slotter: &dyn Slotter) {
        let di = dock.index();
        loop {
            let queue = &mut self.docks[di];
            if queue.waiting.is_empty() || queue.metrics.inbound && self.now_s < queue.ready_s {
                return;
            }
            let spec = &self.world.docks[di];
            let range = spec.slot_start..spec.slot_start + spec.slot_count;
            if !self.slots.occupancy[range.start as usize..range.end as usize]
                .contains(&SlotOccupancy::Empty)
            {
                return;
            }
            let request = queue.waiting.pop_front().unwrap();
            let ack = self.wms.submit_command(
                &self.world,
                &mut self.slots,
                &mut self.pallets,
                slotter,
                &self.traffic.aisle_congestion,
                &request.command,
                (request.time_s * 20.0) as u64,
                &mut self.slot_scratch,
            );
            match ack {
                CommandAck::Accepted(tid) => {
                    queue.metrics.admitted += 1;
                    queue.admitted_tasks.insert(tid);
                    queue.metrics.total_wait_s += self.now_s - request.time_s;
                    if queue.metrics.inbound {
                        self.pallets.records[self.wms.tasks[tid.index()].pallet_id.index()]
                            .created_tick = (self.now_s * 20.0) as u64;
                        queue.ready_s = self.now_s + queue.interval_s;
                        let ready = queue.ready_s;
                        self.schedule(ready, Event::Admit(dock));
                    }
                    self.wake_for_pending_work();
                }
                CommandAck::RejectedUnavailable => queue.metrics.unavailable += 1,
                CommandAck::RejectedInvalidAddress | CommandAck::RejectedOutOfSpec => {
                    queue.metrics.invalid += 1
                }
                CommandAck::QueuedPendingVacancy => {
                    unreachable!("generated requests have no explicit storage address")
                }
            }
        }
    }

    pub(super) fn unload(&mut self, agent: ForkliftId) {
        let Some(tid) = self
            .wms
            .handoff_shipment(&mut self.slots, &self.pallets, agent)
        else {
            self.transfer_failures += 1;
            let tid = self.wms.active_task_by_forklift[agent.index()];
            let task = &mut self.wms.tasks[tid.index()];
            task.status = crate::wms::TaskStatus::ShipmentBlocked;
            let dock = self.world.slots.dock_id[task.target_slot.index()];
            self.docks[dock.index()].block(tid);
            self.wms.active_task_by_forklift[agent.index()] = TaskId::INVALID;
            self.push_event(self.now_s + 0.5, agent, EventKind::AgentIdle);
            return;
        };
        let slot = self.wms.tasks[tid.index()].target_slot;
        let dock = self.world.slots.dock_id[slot.index()];
        let queue = &mut self.docks[dock.index()];
        queue.outbound_service.push_back(tid);
        if queue.outbound_service.len() == 1 {
            let at = self.now_s + queue.interval_s;
            self.schedule(at, Event::Ship(dock));
        }
        self.push_event(self.now_s + 0.5, agent, EventKind::AgentIdle);
    }

    pub(super) fn ship(&mut self, dock: DockId, slotter: &dyn Slotter) {
        let tid = self.docks[dock.index()].outbound_service[0];
        if !self.wms.finish_shipment(
            &mut self.slots,
            &mut self.pallets,
            tid,
            (self.now_s * 20.0) as u64,
        ) {
            self.transfer_failures += 1;
            self.wms.tasks[tid.index()].status = crate::wms::TaskStatus::ShipmentBlocked;
            self.docks[dock.index()].block(tid);
        } else {
            self.docks[dock.index()].complete(tid);
        }
        let queue = &mut self.docks[dock.index()];
        queue.outbound_service.pop_front();
        if !queue.outbound_service.is_empty() {
            let at = self.now_s + queue.interval_s;
            self.schedule(at, Event::Ship(dock));
        }
        self.admit(dock, slotter);
    }
}
