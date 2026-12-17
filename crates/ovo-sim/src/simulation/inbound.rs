use super::WarehouseSimulation;
use crate::wms::{CommandAck, TaskStatus, validate_storage_spec};
use ovo_schema::ids::{DockId, SlotId, TaskId};
use ovo_schema::spec::{DockKind, WmsCommand};
use ovo_schema::world::CompiledWorld;
use rustc_hash::FxHashMap;
use serde::Serialize;
use std::collections::VecDeque;

pub const MAX_WAITING_PER_DOCK: usize = 64;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum InboundError {
    NotPutaway,
    InvalidAddress,
    OutOfSpec,
    QueueFull,
    IdConflict,
    UnknownCommand,
    AlreadyAdmitted,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum InboundStatus {
    Queued,
    Admitted,
    Completed,
    Cancelled,
    Failed,
}

#[derive(Debug, Serialize)]
pub struct InboundReceipt {
    pub command_id: u64,
    pub status: InboundStatus,
    pub queued_tick: u64,
    pub admitted_tick: Option<u64>,
    pub completed_tick: Option<u64>,
    pub task_id: Option<TaskId>,
}

#[derive(Debug, Serialize)]
pub struct DockSnapshot<'a> {
    pub dock_id: &'a str,
    pub waiting: usize,
    pub capacity: usize,
    pub oldest_wait_ticks: u64,
    /// Oldest unfinished command, retained for existing clients.
    pub active_command: Option<u64>,
    pub active_commands: Vec<u64>,
    pub next_service_tick: u64,
    pub completed: u64,
}

struct Request {
    command: WmsCommand,
    dock: DockId,
    tick: u64,
    sequence: usize,
    state: RequestState,
}

#[derive(Clone, Copy)]
enum RequestState {
    Queued,
    Admitted(TaskId),
    Cancelled,
    Failed,
}

#[derive(Default)]
struct Dock {
    waiting: VecDeque<u64>,
    active: Vec<(u64, TaskId)>,
    ready_tick: u64,
    completed: u64,
}

pub(super) struct Inbound {
    docks: Vec<Dock>,
    requests: FxHashMap<u64, Request>,
    waiting: usize,
    ready: Vec<(usize, usize)>,
    projected_congestion: Vec<f32>,
}

impl Inbound {
    pub(super) fn contains(&self, dock: DockId, task: TaskId) -> bool {
        self.docks[dock.index()]
            .active
            .iter()
            .any(|&(_, tid)| tid == task)
    }

    pub(super) fn new(world: &CompiledWorld) -> Self {
        Self {
            docks: world.docks.iter().map(|_| Dock::default()).collect(),
            requests: FxHashMap::default(),
            waiting: 0,
            ready: Vec::with_capacity(world.docks.len()),
            projected_congestion: Vec::with_capacity(world.topology.aisles.len()),
        }
    }
}

impl WarehouseSimulation {
    pub fn enqueue_inbound(&mut self, command: &WmsCommand) -> Result<bool, InboundError> {
        let WmsCommand::Putaway {
            command_id,
            mass_kg,
            ..
        } = command
        else {
            return Err(InboundError::NotPutaway);
        };
        if let Some(request) = self.inbound.requests.get(command_id) {
            return if request.command == *command {
                Ok(false)
            } else {
                Err(InboundError::IdConflict)
            };
        }
        let world = &self.engine.world;
        let (dock, arch, slot) =
            self.wms
                .check_putaway(world, command)
                .map_err(|ack| match ack {
                    CommandAck::RejectedInvalidAddress => InboundError::InvalidAddress,
                    _ => InboundError::OutOfSpec,
                })?;
        if slot.is_none()
            && !world
                .slots
                .rack_slot_ids
                .iter()
                .any(|&s| validate_storage_spec(world, s, &world.pallets[arch], *mass_kg).is_ok())
        {
            return Err(InboundError::OutOfSpec);
        }
        let queue = &mut self.inbound.docks[dock.index()];
        if queue.waiting.len() >= MAX_WAITING_PER_DOCK {
            return Err(InboundError::QueueFull);
        }
        queue.waiting.push_back(*command_id);
        self.inbound.waiting += 1;
        self.inbound.requests.insert(
            *command_id,
            Request {
                command: command.clone(),
                dock,
                tick: self.engine.tick,
                sequence: self.inbound.requests.len(),
                state: RequestState::Queued,
            },
        );
        Ok(true)
    }

    pub fn cancel_inbound(&mut self, id: u64) -> Result<bool, InboundError> {
        let request = self
            .inbound
            .requests
            .get_mut(&id)
            .ok_or(InboundError::UnknownCommand)?;
        match request.state {
            RequestState::Queued => {
                self.inbound.docks[request.dock.index()]
                    .waiting
                    .retain(|&other| other != id);
                self.inbound.waiting -= 1;
                request.state = RequestState::Cancelled;
                Ok(true)
            }
            RequestState::Cancelled => Ok(false),
            _ => Err(InboundError::AlreadyAdmitted),
        }
    }

    pub fn inbound_receipt(&self, id: u64) -> Option<InboundReceipt> {
        let request = self.inbound.requests.get(&id)?;
        let mut receipt = InboundReceipt {
            command_id: id,
            queued_tick: request.tick,
            admitted_tick: None,
            completed_tick: None,
            task_id: None,
            status: InboundStatus::Queued,
        };
        receipt.status = match request.state {
            RequestState::Queued => InboundStatus::Queued,
            RequestState::Cancelled => InboundStatus::Cancelled,
            RequestState::Failed => InboundStatus::Failed,
            RequestState::Admitted(tid) => {
                let task = &self.wms.tasks[tid.index()];
                receipt.task_id = Some(tid);
                receipt.admitted_tick = Some(task.created_tick);
                if task.status == TaskStatus::Completed {
                    receipt.completed_tick = Some(task.completed_tick);
                    InboundStatus::Completed
                } else {
                    InboundStatus::Admitted
                }
            }
        };
        Some(receipt)
    }

    pub fn inbound_waiting(&self) -> usize {
        self.inbound.waiting
    }

    pub fn inbound_docks(&self) -> Vec<DockSnapshot<'_>> {
        self.engine
            .world
            .docks
            .iter()
            .filter(|d| matches!(d.kind, DockKind::Inbound | DockKind::AutoConveyorIn))
            .map(|spec| {
                let queue = &self.inbound.docks[spec.id.index()];
                DockSnapshot {
                    dock_id: &spec.spec_id,
                    waiting: queue.waiting.len(),
                    capacity: MAX_WAITING_PER_DOCK,
                    oldest_wait_ticks: queue
                        .waiting
                        .front()
                        .map_or(0, |id| self.engine.tick - self.inbound.requests[id].tick),
                    active_command: queue.active.first().map(|&(id, _)| id),
                    active_commands: queue.active.iter().map(|&(id, _)| id).collect(),
                    next_service_tick: queue.ready_tick,
                    completed: queue.completed,
                }
            })
            .collect()
    }

    pub(super) fn admit_inbound(&mut self) {
        if self.inbound.waiting == 0 {
            return;
        }
        let tick = self.engine.tick;
        self.inbound.ready.clear();
        for (di, queue) in self.inbound.docks.iter().enumerate() {
            if queue.ready_tick <= tick
                && let Some(id) = queue.waiting.front()
            {
                self.inbound
                    .ready
                    .push((self.inbound.requests[id].sequence, di));
            }
        }
        if self.inbound.ready.is_empty() {
            return;
        }
        self.inbound.ready.sort_unstable();
        // Include unfinished deliveries when choosing storage. Traffic only
        // sees routes after dispatch, so a whole wave could pick one aisle.
        let projected = &mut self.inbound.projected_congestion;
        projected.clone_from(&self.traffic.aisle_congestion);
        let account_for = |load: &mut [f32], slot: SlotId| {
            let aisle = self.engine.world.slots.aisle_id[slot.index()];
            if let Some(value) = load.get_mut(aisle.index()) {
                // Match the weight of one reservation in TrafficCoordinator.
                *value += 1.0 / 3.0;
            }
        };
        for (_, tid) in self.inbound.docks.iter().flat_map(|d| &d.active) {
            account_for(projected, self.wms.tasks[tid.index()].target_slot);
        }
        for &(_, di) in &self.inbound.ready {
            let queue = &mut self.inbound.docks[di];
            let id = queue.waiting[0];
            // WMS checks the physical slots. A pickup frees its slot while the
            // command stays active until delivery to the rack.
            let request = self.inbound.requests.get_mut(&id).unwrap();
            let ack = self.wms.try_admit(
                &self.engine.world,
                &mut self.engine.slots,
                &mut self.engine.pallets,
                self.slotter.as_ref(),
                projected,
                &request.command,
                tick,
                &mut self.slot_scratch,
            );
            match ack {
                CommandAck::Accepted(tid) => {
                    queue.ready_tick = super::next_service_tick(&self.engine, di);
                    queue.active.push((id, tid));
                    account_for(projected, self.wms.tasks[tid.index()].target_slot);
                    request.state = RequestState::Admitted(tid);
                }
                CommandAck::RejectedUnavailable | CommandAck::QueuedPendingVacancy => continue,
                CommandAck::RejectedInvalidAddress | CommandAck::RejectedOutOfSpec => {
                    request.state = RequestState::Failed;
                }
            }
            queue.waiting.pop_front();
            self.inbound.waiting -= 1;
        }
    }

    pub(super) fn finish_inbound(&mut self, tid: TaskId) {
        let task = &self.wms.tasks[tid.index()];
        let dock = self.engine.world.slots.dock_id[task.source_slot.index()];
        if let Some(queue) = self.inbound.docks.get_mut(dock.index())
            && let Some(index) = queue.active.iter().position(|&(_, active)| active == tid)
        {
            queue.active.remove(index);
            queue.completed += 1;
        }
    }
}
