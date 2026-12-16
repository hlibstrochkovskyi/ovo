use super::WarehouseSimulation;
use crate::wms::{TaskKind, TaskStatus};
use ovo_schema::ids::{ForkliftId, TaskId};
use ovo_schema::spec::DockKind;
use serde::Serialize;

#[derive(Default)]
pub(super) struct Outbox {
    pending: Vec<TaskId>,
    ready_tick: u64,
    completed: u64,
    blocked: bool,
}

#[derive(Serialize)]
pub struct OutboundSnapshot<'a> {
    pub dock_id: &'a str,
    pub reserved: usize,
    pub awaiting_shipment: usize,
    pub next_task: Option<TaskId>,
    pub next_sequence: Option<u32>,
    pub next_service_tick: u64,
    pub completed: u64,
    pub blocked: bool,
}

impl WarehouseSimulation {
    pub fn outbound_docks(&self) -> Vec<OutboundSnapshot<'_>> {
        self.engine
            .world
            .docks
            .iter()
            .filter(|d| matches!(d.kind, DockKind::Outbound | DockKind::AutoConveyorOut))
            .map(|d| {
                let queue = &self.outbound[d.id.index()];
                let next_task = queue.pending.last().copied();
                OutboundSnapshot {
                    dock_id: &d.spec_id,
                    reserved: queue.pending.len(),
                    awaiting_shipment: queue
                        .pending
                        .iter()
                        .filter(|id| {
                            self.wms.tasks[id.index()].status == TaskStatus::AwaitingShipment
                        })
                        .count(),
                    next_task,
                    next_sequence: next_task.map(|id| self.wms.tasks[id.index()].sequence_index),
                    next_service_tick: queue.ready_tick,
                    completed: queue.completed,
                    blocked: queue.blocked,
                }
            })
            .collect()
    }

    pub(super) fn register_shipment(&mut self, tid: TaskId) {
        let task = &self.wms.tasks[tid.index()];
        if task.kind != TaskKind::Retrieve {
            return;
        }
        let dock = self.engine.world.slots.dock_id[task.target_slot.index()];
        let pending = &mut self.outbound[dock.index()].pending;
        let key = |id: TaskId| (self.wms.tasks[id.index()].sequence_index, id);
        if let Err(pos) = pending.binary_search_by(|&other| key(tid).cmp(&key(other))) {
            pending.insert(pos, tid);
        }
    }

    pub(super) fn handoff(&mut self, agent: ForkliftId) -> bool {
        let Some(tid) =
            self.wms
                .handoff_shipment(&mut self.engine.slots, &self.engine.pallets, agent)
        else {
            return false;
        };
        self.register_shipment(tid);
        self.awaiting_shipment += 1;
        true
    }

    pub(super) fn ship_ready(&mut self) {
        if self.awaiting_shipment == 0 {
            return;
        }
        let tick = self.engine.tick;
        for (di, queue) in self.outbound.iter_mut().enumerate() {
            let Some(&tid) = queue.pending.last() else {
                continue;
            };
            if tick < queue.ready_tick
                || self.wms.tasks[tid.index()].status != TaskStatus::AwaitingShipment
            {
                continue;
            }
            queue.blocked = !self.wms.finish_shipment(
                &mut self.engine.slots,
                &mut self.engine.pallets,
                tid,
                tick,
            );
            if !queue.blocked {
                self.awaiting_shipment -= 1;
                queue.pending.pop();
                queue.completed += 1;
                queue.ready_tick = super::next_service_tick(&self.engine, di);
            }
        }
    }
}
