use crate::rng::DeterministicRng;
use crate::state::{PalletLocation, PalletStore, SlotOccupancy, SlotStateSoA};
use crate::traffic::TrafficCoordinator;
use crate::traits::{
    DispatchAction, DispatchCandidateFeatures, Dispatcher, SlotCandidateFeatures, Slotter,
};
use crate::wms::{CommandAck, TaskKind, TaskStatus, WmsState};
use ovo_schema::ids::{ForkliftId, NodeId, SlotId};
use ovo_schema::spec::{DockKind, VelocityClass, WmsCommand};
use ovo_schema::world::CompiledWorld;
use serde::{Deserialize, Serialize};
use std::cmp::Ordering;
use std::collections::BinaryHeap;
use std::sync::Arc;

#[derive(Clone, Copy, Debug)]
enum EventKind {
    AgentIdle,
    RetryRoute,
    Arrived(Leg),
    RetryTransfer,
    FinishedCharge,
}

#[derive(Clone, Copy, Debug)]
struct Leg {
    destination: NodeId,
    duration_s: f32,
    distance_m: f32,
    height_m: f32,
    load_kg: f32,
}

#[derive(Clone, Copy, Debug)]
struct SurrogateEvent {
    time_s: f64,
    seq: u64,
    forklift: ForkliftId,
    kind: EventKind,
}

impl PartialEq for SurrogateEvent {
    fn eq(&self, other: &Self) -> bool {
        self.time_s.to_bits() == other.time_s.to_bits() && self.seq == other.seq
    }
}
impl Eq for SurrogateEvent {}

impl Ord for SurrogateEvent {
    fn cmp(&self, other: &Self) -> Ordering {
        other
            .time_s
            .total_cmp(&self.time_s)
            .then_with(|| other.seq.cmp(&self.seq))
    }
}
impl PartialOrd for SurrogateEvent {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

#[derive(Clone, Copy, Debug, Default, Serialize, Deserialize)]
pub struct SurrogateShiftMetrics {
    pub simulated_hours: f64,
    pub demand_arrivals: u64,
    pub rejected_arrivals: u64,
    pub route_failures: u64,
    pub transfer_failures: u64,
    pub completed_orders: u64,
    pub completed_putaways: u64,
    pub late_orders: u64,
    pub avg_order_cycle_s: f64,
    pub loaded_distance_m: f64,
    pub empty_distance_m: f64,
    pub total_energy_wh: f64,
    pub avg_lift_height_m: f64,
    pub total_charge_sessions: u64,
    pub total_events_processed: u64,
}

pub struct SurrogateEngine {
    pub world: Arc<CompiledWorld>,
    pub slots: SlotStateSoA,
    pub pallets: PalletStore,
    pub wms: WmsState,
    pub traffic: TrafficCoordinator,
    pub now_s: f64,
    pub agent_nodes: Vec<NodeId>,
    pub agent_soc: Vec<f32>,
    pub agent_archetype: Vec<u16>,
    pub loaded_distance_m: f64,
    pub empty_distance_m: f64,
    pub total_energy_wh: f64,
    pub total_lift_height_m: f64,
    pub lift_count: u64,
    pub total_charge_sessions: u64,
    pub events_processed: u64,
    demand_interval_s: f64,
    demand_start_s: f64,
    arrivals_at_rate: u64,
    demand_arrivals: u64,
    rejected_arrivals: u64,
    route_failures: u64,
    transfer_failures: u64,
    last_prune_s: f64,
    event_seq: u64,
    heap: BinaryHeap<SurrogateEvent>,
    rng: DeterministicRng,
    next_cmd_id: u64,
    idle_pool: Vec<ForkliftId>,
    slot_scratch: Vec<SlotCandidateFeatures>,
    dispatch_scratch: Vec<DispatchCandidateFeatures>,
}

impl SurrogateEngine {
    pub fn new(
        world: Arc<CompiledWorld>,
        seed: u64,
        initial_fill_ratio: f32,
        sku_count: u32,
    ) -> Self {
        let mut slots = SlotStateSoA::new(world.slots.len());
        let mut pallets = PalletStore::default();
        let mut wms = WmsState::from_world(&world);
        let traffic = TrafficCoordinator::from_world(&world);
        let mut rng = DeterministicRng::from_key(seed, 77, 0);
        wms.seed_initial_inventory(
            &world,
            &mut slots,
            &mut pallets,
            initial_fill_ratio,
            sku_count,
            &mut rng,
        );

        let n = world.fleet_spawns.len();
        let mut agent_nodes = Vec::with_capacity(n);
        let mut agent_soc = Vec::with_capacity(n);
        let mut agent_archetype = Vec::with_capacity(n);
        let mut heap = BinaryHeap::with_capacity(n * 2);

        for (i, sp) in world.fleet_spawns.iter().enumerate() {
            let nid = world
                .topology
                .nearest_node(sp.spawn_pose.position())
                .unwrap_or(NodeId::new(0));
            agent_nodes.push(nid);
            agent_soc.push(sp.initial_soc);
            agent_archetype.push(sp.vehicle_archetype_idx);
            heap.push(SurrogateEvent {
                time_s: (i as f64) * 0.05,
                seq: i as u64,
                forklift: ForkliftId::new(i as u32),
                kind: EventKind::AgentIdle,
            });
        }

        Self {
            world,
            slots,
            pallets,
            wms,
            traffic,
            now_s: 0.0,
            agent_nodes,
            agent_soc,
            agent_archetype,
            loaded_distance_m: 0.0,
            empty_distance_m: 0.0,
            total_energy_wh: 0.0,
            total_lift_height_m: 0.0,
            lift_count: 0,
            total_charge_sessions: 0,
            events_processed: 0,
            demand_interval_s: f64::INFINITY,
            demand_start_s: 0.0,
            arrivals_at_rate: 0,
            demand_arrivals: 0,
            rejected_arrivals: 0,
            route_failures: 0,
            transfer_failures: 0,
            last_prune_s: 0.0,
            event_seq: n as u64,
            heap,
            rng,
            next_cmd_id: 1,
            idle_pool: Vec::with_capacity(n),
            slot_scratch: Vec::with_capacity(64),
            dispatch_scratch: Vec::with_capacity(64),
        }
    }

    fn push_event(&mut self, time_s: f64, forklift: ForkliftId, kind: EventKind) {
        self.event_seq += 1;
        self.heap.push(SurrogateEvent {
            time_s,
            seq: self.event_seq,
            forklift,
            kind,
        });
    }

    pub fn run_shift(
        &mut self,
        duration_s: f64,
        orders_per_hour: f64,
        sku_count: u32,
        dispatcher: &dyn Dispatcher,
        slotter: &dyn Slotter,
    ) -> SurrogateShiftMetrics {
        let inbound_docks: Vec<String> = self
            .world
            .docks
            .iter()
            .filter(|d| matches!(d.kind, DockKind::Inbound | DockKind::AutoConveyorIn))
            .map(|d| d.spec_id.clone())
            .collect();
        let outbound_docks: Vec<String> = self
            .world
            .docks
            .iter()
            .filter(|d| matches!(d.kind, DockKind::Outbound | DockKind::AutoConveyorOut))
            .map(|d| d.spec_id.clone())
            .collect();

        let order_interval_s = if orders_per_hour.is_finite() && orders_per_hour > 0.0 {
            3600.0 / orders_per_hour
        } else {
            f64::INFINITY
        };
        let end_s = self.now_s + duration_s;
        if duration_s > 0.0 && end_s.is_finite() {
            if order_interval_s != self.demand_interval_s {
                self.demand_interval_s = order_interval_s;
                self.demand_start_s = self.now_s;
                self.arrivals_at_rate = 0;
            }
            loop {
                let demand_s = if order_interval_s.is_finite() {
                    self.demand_start_s + self.arrivals_at_rate as f64 * order_interval_s
                } else {
                    f64::INFINITY
                };
                let agent_s = self.heap.peek().map_or(f64::INFINITY, |e| e.time_s);
                let next_s = demand_s.min(agent_s);
                if next_s >= end_s {
                    break;
                }
                self.now_s = next_s;
                self.events_processed += 1;
                if self.now_s - self.last_prune_s >= 15.0 {
                    self.traffic.prune_expired(self.now_s as f32);
                    self.last_prune_s = self.now_s;
                }
                if demand_s <= agent_s {
                    self.arrivals_at_rate += 1;
                    self.demand_arrivals += 1;
                    if self.wms.pending_task_ids.len() >= 400
                        || !self.submit_arrival(
                            &inbound_docks,
                            &outbound_docks,
                            sku_count.max(1),
                            slotter,
                        )
                    {
                        self.rejected_arrivals += 1;
                    } else {
                        self.wake_for_pending_work();
                    }
                } else {
                    let event = self.heap.pop().unwrap();
                    self.handle_event(event, dispatcher);
                }
            }
            self.now_s = end_s;
        }

        let avg_cycle_s = if self.wms.completed_orders > 0 {
            (self.wms.total_order_cycle_ticks as f64 / self.wms.completed_orders as f64) * 0.05
        } else {
            0.0
        };
        let avg_lift = if self.lift_count > 0 {
            self.total_lift_height_m / self.lift_count as f64
        } else {
            0.0
        };

        SurrogateShiftMetrics {
            simulated_hours: self.now_s / 3600.0,
            demand_arrivals: self.demand_arrivals,
            rejected_arrivals: self.rejected_arrivals,
            route_failures: self.route_failures,
            transfer_failures: self.transfer_failures,
            completed_orders: self.wms.completed_orders,
            completed_putaways: self.wms.completed_putaways,
            late_orders: self.wms.late_orders,
            avg_order_cycle_s: avg_cycle_s,
            loaded_distance_m: self.loaded_distance_m,
            empty_distance_m: self.empty_distance_m,
            total_energy_wh: self.total_energy_wh,
            avg_lift_height_m: avg_lift,
            total_charge_sessions: self.total_charge_sessions,
            total_events_processed: self.events_processed,
        }
    }

    fn wake_for_pending_work(&mut self) {
        let eligible = self.idle_pool.iter().rposition(|agent| {
            let i = agent.index();
            let vehicle = &self.world.vehicles[self.agent_archetype[i] as usize];
            self.agent_soc[i] > self.wms.mandatory_charge_soc
                && self.wms.pending_task_ids.iter().any(|id| {
                    self.wms.tasks[id.index()].can_assign_to(&self.world, vehicle, &self.pallets)
                })
        });
        if let Some(index) = eligible {
            let agent = self.idle_pool.swap_remove(index);
            self.push_event(self.now_s, agent, EventKind::AgentIdle);
        }
    }

    fn submit_arrival(
        &mut self,
        inbound: &[String],
        outbound: &[String],
        skus: u32,
        slotter: &dyn Slotter,
    ) -> bool {
        let tick = (self.now_s * 20.0) as u64;
        let sku = 1 + self.rng.next_u32() % skus;
        let command_id = self.next_cmd_id;
        self.next_cmd_id += 1;
        let cmd = if !inbound.is_empty() && (outbound.is_empty() || self.rng.next_f32() < 0.5) {
            let velocity_class = if sku <= skus / 5 {
                VelocityClass::A
            } else if sku <= skus / 2 {
                VelocityClass::B
            } else {
                VelocityClass::C
            };
            WmsCommand::Putaway {
                command_id,
                sku_id: sku,
                pallet_spec_id: self.world.pallets[0].id.clone(),
                mass_kg: self.rng.range_f32(300.0, 1100.0),
                velocity_class,
                source_dock_id: inbound[self.rng.range_usize(inbound.len())].clone(),
                target_address: None,
            }
        } else if !outbound.is_empty() {
            WmsCommand::Retrieve {
                command_id,
                sku_id: sku,
                pallet_id: None,
                target_dock_id: outbound[self.rng.range_usize(outbound.len())].clone(),
                sequence_index: command_id as u32,
                deadline_tick: tick + 7200,
            }
        } else {
            return false;
        };
        matches!(
            self.wms.submit_command(
                &self.world,
                &mut self.slots,
                &mut self.pallets,
                slotter,
                &self.traffic.aisle_congestion,
                &cmd,
                tick,
                &mut self.slot_scratch,
            ),
            CommandAck::Accepted(_)
        )
    }

    fn handle_event(&mut self, ev: SurrogateEvent, dispatcher: &dyn Dispatcher) {
        let fi = ev.forklift.index();
        let tick = (self.now_s * 20.0) as u64;
        let agent = ev.forklift;
        match ev.kind {
            EventKind::AgentIdle => {
                let cur_node = self.agent_nodes[fi];
                let pos = self.world.topology.nodes[cur_node.index()].pos;
                self.wms.build_dispatch_candidates(
                    &self.world,
                    pos,
                    &self.world.vehicles[self.agent_archetype[fi] as usize],
                    &self.pallets,
                    self.agent_soc[fi],
                    tick,
                    &self.traffic.aisle_congestion,
                    32,
                    &mut self.dispatch_scratch,
                );
                let dec = dispatcher.select_action(
                    &self.world,
                    &self.wms,
                    ev.forklift,
                    self.agent_soc[fi],
                    &self.dispatch_scratch,
                );
                let assigned = match dec.action.checked(&self.dispatch_scratch) {
                    DispatchAction::AssignTask(tid) => self.wms.assign_task(agent, tid, tick),
                    DispatchAction::AssignCharger(cid) => {
                        self.wms.assign_charger(agent, cid, tick).is_some()
                    }
                    DispatchAction::EvacuateToParking => {
                        !self.wms.parking_reserved_by.contains(&agent)
                            && self
                                .wms
                                .assign_evacuate_to_parking(&self.world, agent, pos, tick)
                                .is_some()
                    }
                    DispatchAction::Hold => false,
                };
                if assigned {
                    self.start_leg(agent);
                } else {
                    self.idle_pool.push(agent);
                }
            }
            EventKind::RetryRoute => self.start_leg(agent),
            EventKind::Arrived(leg) => {
                self.agent_nodes[fi] = leg.destination;
                if leg.load_kg > 0.0 {
                    self.loaded_distance_m += leg.distance_m as f64;
                } else {
                    self.empty_distance_m += leg.distance_m as f64;
                }
                self.consume_energy(
                    fi,
                    leg.distance_m,
                    leg.height_m,
                    leg.load_kg,
                    leg.duration_s,
                );
                let tid = self.wms.active_task_by_forklift[fi];
                let task = self.wms.tasks[tid.index()];
                match task.kind {
                    TaskKind::Charge => {
                        let spec = &self.world.vehicles[self.agent_archetype[fi] as usize];
                        let power = self.world.chargers[task.charger_id.index()]
                            .power_w
                            .min(spec.charge_rate_w);
                        let needed_wh = (self.wms.charge_release_soc - self.agent_soc[fi]).max(0.0)
                            * spec.battery_capacity_wh;
                        self.total_charge_sessions += 1;
                        self.push_event(
                            self.now_s + f64::from(needed_wh / power) * 3600.0,
                            agent,
                            EventKind::FinishedCharge,
                        );
                    }
                    TaskKind::EvacuateToParking => self.finish_task(agent),
                    _ => self.transfer(agent),
                }
            }
            EventKind::RetryTransfer => self.transfer(agent),
            EventKind::FinishedCharge => {
                self.agent_soc[fi] = self.wms.charge_release_soc;
                self.finish_task(agent);
                if let Some(index) = self
                    .idle_pool
                    .iter()
                    .position(|a| self.agent_soc[a.index()] <= self.wms.mandatory_charge_soc)
                {
                    let waiting = self.idle_pool.swap_remove(index);
                    self.push_event(self.now_s, waiting, EventKind::AgentIdle);
                }
            }
        }
    }

    fn finish_task(&mut self, agent: ForkliftId) {
        let tid = self.wms.active_task_by_forklift[agent.index()];
        let parked = self.wms.tasks[tid.index()].kind == TaskKind::EvacuateToParking;
        self.wms.complete_active_task(
            &self.world,
            &mut self.slots,
            &mut self.pallets,
            agent,
            (self.now_s * 20.0) as u64,
        );
        if parked && self.wms.pending_task_ids.is_empty() {
            self.idle_pool.push(agent);
        } else {
            self.push_event(self.now_s + 0.5, agent, EventKind::AgentIdle);
        }
    }

    fn start_leg(&mut self, agent: ForkliftId) {
        let fi = agent.index();
        let spec = &self.world.vehicles[self.agent_archetype[fi] as usize];
        let task = self.wms.tasks[self.wms.active_task_by_forklift[fi].index()];
        let (destination, height_m, load_kg, dwell_s) = match task.kind {
            TaskKind::Charge => (
                self.world.chargers[task.charger_id.index()].approach_node,
                0.0,
                0.0,
                2.0,
            ),
            TaskKind::EvacuateToParking => (
                self.world.parking_bays[task.parking_bay_id.index()].approach_node,
                0.0,
                0.0,
                0.0,
            ),
            _ => {
                let (slot, mass) = if task.status == TaskStatus::InTransitLoaded {
                    (
                        task.target_slot,
                        self.pallets.records[task.pallet_id.index()].mass_kg,
                    )
                } else {
                    (task.source_slot, 0.0)
                };
                let z = self.world.slots.pos_z[slot.index()];
                (
                    self.world.slots.approach_node[slot.index()],
                    z,
                    mass,
                    calibrated_dock_time_s(spec, z, mass),
                )
            }
        };
        let speed = if load_kg > 0.0 {
            spec.max_speed_loaded_mps
        } else {
            spec.max_speed_empty_mps
        };
        let Some(plan) = self.traffic.reserve_route(
            &self.world,
            agent,
            self.agent_nodes[fi],
            destination,
            self.now_s as f32,
            speed,
            dwell_s,
        ) else {
            self.route_failures += 1;
            self.push_event(self.now_s + 2.0, agent, EventKind::RetryRoute);
            return;
        };
        let leg = Leg {
            destination,
            duration_s: plan.total_est_time_s.max(dwell_s + 0.5),
            distance_m: plan
                .edges
                .iter()
                .map(|e| self.world.topology.edges[e.index()].length_m)
                .sum(),
            height_m,
            load_kg,
        };
        self.push_event(
            self.now_s + f64::from(leg.duration_s),
            agent,
            EventKind::Arrived(leg),
        );
    }

    fn transfer(&mut self, agent: ForkliftId) {
        let tid = self.wms.active_task_by_forklift[agent.index()];
        let task = self.wms.tasks[tid.index()];
        let pid = task.pallet_id;
        let src = task.source_slot;
        let dst = task.target_slot;
        let picking = task.status == TaskStatus::Assigned;
        let valid = self.slots.occupancy[dst.index()] == SlotOccupancy::ReservedInbound
            && self.slots.reserved_by_task[dst.index()] == tid
            && !self.slots.pallet_id[dst.index()].is_valid()
            && self.slots.can_store(&self.world, dst)
            && self.pallets.get(pid).is_some_and(|p| {
                p.reserved_by_task == tid
                    && p.sku_id == task.sku_id
                    && if picking {
                        p.location == PalletLocation::InSlot
                            && p.holder_slot == src
                            && self.slots.pallet_id[src.index()] == pid
                            && self.slots.occupancy[src.index()] == SlotOccupancy::ReservedOutbound
                            && self.slots.reserved_by_task[src.index()] == tid
                            && self.slots.is_accessible(&self.world, src)
                    } else {
                        task.status == TaskStatus::InTransitLoaded
                            && p.location == PalletLocation::Carried
                            && p.holder_forklift == agent
                    }
            });
        if !valid || (!picking && !self.slots.commit_place(dst, pid)) {
            self.transfer_failures += 1;
            self.push_event(self.now_s + 2.0, agent, EventKind::RetryTransfer);
            return;
        }
        let pallet = &mut self.pallets.records[pid.index()];
        if picking {
            self.slots.commit_pick(src);
            self.wms.slot_index.mark_free(src, Some(task.sku_id));
            pallet.location = PalletLocation::Carried;
            pallet.holder_slot = SlotId::INVALID;
            pallet.holder_forklift = agent;
            self.wms.tasks[tid.index()].status = TaskStatus::InTransitLoaded;
            self.start_leg(agent);
        } else {
            pallet.location = PalletLocation::InSlot;
            pallet.holder_slot = dst;
            pallet.holder_forklift = ForkliftId::INVALID;
            self.total_lift_height_m += f64::from(
                self.world.slots.pos_z[src.index()] + self.world.slots.pos_z[dst.index()],
            );
            self.lift_count += 1;
            self.finish_task(agent);
        }
    }

    fn consume_energy(
        &mut self,
        fi: usize,
        dist_m: f32,
        lift_z_m: f32,
        load_mass_kg: f32,
        dur_s: f32,
    ) {
        let spec = &self.world.vehicles[self.agent_archetype[fi] as usize];
        let m_total = spec.tare_mass_kg + load_mass_kg;
        let e_roll_j =
            m_total * 9.81 * spec.rolling_resistance_coeff * dist_m / spec.drive_efficiency;
        let e_lift_j =
            (spec.carriage_mass_kg + load_mass_kg) * 9.81 * lift_z_m / spec.hydraulic_efficiency;
        let e_idle_j = spec.idle_power_w * dur_s;
        let wh = (e_roll_j + e_lift_j + e_idle_j) / 3600.0;
        self.total_energy_wh += wh as f64;
        let cap = spec.battery_capacity_wh.max(1.0);
        self.agent_soc[fi] = (self.agent_soc[fi] - wh / cap).clamp(0.05, 1.0);
    }
}

#[inline]
pub fn calibrated_dock_time_s(
    spec: &ovo_schema::spec::VehicleSpec,
    slot_z_m: f32,
    load_mass_kg: f32,
) -> f32 {
    let load_ratio = (load_mass_kg / spec.max_payload_kg.max(1.0)).clamp(0.0, 1.0);
    let lift_v = spec.lift_speed_empty_mps
        + (spec.lift_speed_loaded_mps - spec.lift_speed_empty_mps) * load_ratio;
    let lift_t = slot_z_m / lift_v.max(0.15) + slot_z_m / spec.lower_speed_mps.max(0.2);
    5.5 + lift_t
}
