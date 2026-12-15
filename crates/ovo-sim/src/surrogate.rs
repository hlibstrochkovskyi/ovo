use crate::rng::DeterministicRng;
use crate::state::{PalletLocation, PalletStore, SlotStateSoA};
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

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
enum EventKind {
    AgentIdle = 0,
    ArrivedPickup = 1,
    ArrivedDropoff = 2,
    FinishedCharge = 3,
    ArrivedParking = 4,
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
        let mut next_order_s = if order_interval_s.is_finite() {
            0.0f64
        } else {
            f64::INFINITY
        };
        let mut last_prune_s = 0.0f64;
        let skus = sku_count.max(1);

        while let Some(ev) = self.heap.pop() {
            if ev.time_s > duration_s {
                break;
            }
            self.now_s = ev.time_s;
            self.events_processed += 1;

            if self.now_s - last_prune_s >= 15.0 {
                self.traffic.prune_expired(self.now_s as f32);
                last_prune_s = self.now_s;
            }

            while next_order_s <= self.now_s && self.wms.pending_task_ids.len() < 400 {
                let tick = (next_order_s * 20.0) as u64;
                if self.rng.next_f32() < 0.5 && !inbound_docks.is_empty() {
                    let d_idx = self.rng.range_usize(inbound_docks.len());
                    let sku = 1 + (self.rng.next_u32() % skus);
                    let vel = if sku * 5 <= skus {
                        VelocityClass::A
                    } else if sku * 2 <= skus {
                        VelocityClass::B
                    } else {
                        VelocityClass::C
                    };
                    let cmd = WmsCommand::Putaway {
                        command_id: self.next_cmd_id,
                        sku_id: sku,
                        pallet_spec_id: self.world.pallets[0].id.clone(),
                        mass_kg: self.rng.range_f32(300.0, 1100.0),
                        velocity_class: vel,
                        source_dock_id: inbound_docks[d_idx].clone(),
                        target_address: None,
                    };
                    self.next_cmd_id += 1;
                    let _ = self.wms.submit_command(
                        &self.world,
                        &mut self.slots,
                        &mut self.pallets,
                        slotter,
                        &self.traffic.aisle_congestion,
                        &cmd,
                        tick,
                        &mut self.slot_scratch,
                    );
                } else if !outbound_docks.is_empty() {
                    let d_idx = self.rng.range_usize(outbound_docks.len());
                    let sku = 1 + (self.rng.next_u32() % skus);
                    let cmd = WmsCommand::Retrieve {
                        command_id: self.next_cmd_id,
                        sku_id: sku,
                        pallet_id: None,
                        target_dock_id: outbound_docks[d_idx].clone(),
                        sequence_index: self.next_cmd_id as u32,
                        deadline_tick: tick + 7200,
                    };
                    self.next_cmd_id += 1;
                    let ack = self.wms.submit_command(
                        &self.world,
                        &mut self.slots,
                        &mut self.pallets,
                        slotter,
                        &self.traffic.aisle_congestion,
                        &cmd,
                        tick,
                        &mut self.slot_scratch,
                    );
                    if ack == CommandAck::RejectedUnavailable && !inbound_docks.is_empty() {
                        let di = self.rng.range_usize(inbound_docks.len());
                        let fallback = WmsCommand::Putaway {
                            command_id: self.next_cmd_id,
                            sku_id: sku,
                            pallet_spec_id: self.world.pallets[0].id.clone(),
                            mass_kg: 650.0,
                            velocity_class: VelocityClass::B,
                            source_dock_id: inbound_docks[di].clone(),
                            target_address: None,
                        };
                        self.next_cmd_id += 1;
                        let _ = self.wms.submit_command(
                            &self.world,
                            &mut self.slots,
                            &mut self.pallets,
                            slotter,
                            &self.traffic.aisle_congestion,
                            &fallback,
                            tick,
                            &mut self.slot_scratch,
                        );
                    }
                }
                next_order_s += order_interval_s;
            }

            if !self.wms.pending_task_ids.is_empty() && !self.idle_pool.is_empty() {
                let wake = self.idle_pool.len().min(self.wms.pending_task_ids.len());
                for _ in 0..wake {
                    if let Some(fid) = self.idle_pool.pop() {
                        self.push_event(self.now_s, fid, EventKind::AgentIdle);
                    }
                }
            }

            self.handle_event(ev, dispatcher);

            if self.heap.is_empty()
                && next_order_s <= duration_s
                && let Some(fid) = self.idle_pool.pop()
            {
                self.push_event(next_order_s, fid, EventKind::AgentIdle);
            }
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
            simulated_hours: duration_s / 3600.0,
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

    fn handle_event(&mut self, ev: SurrogateEvent, dispatcher: &dyn Dispatcher) {
        let fi = ev.forklift.index();
        let tick = (self.now_s * 20.0) as u64;
        let (v_empty, v_loaded, batt_cap) = {
            let spec = &self.world.vehicles[self.agent_archetype[fi] as usize];
            (
                spec.max_speed_empty_mps,
                spec.max_speed_loaded_mps,
                spec.battery_capacity_wh,
            )
        };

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
                match dec.action.checked(&self.dispatch_scratch) {
                    DispatchAction::AssignTask(tid) => {
                        if self.wms.assign_task(ev.forklift, tid, tick) {
                            let src = self.wms.tasks[tid.index()].source_slot;
                            let src_node = self.world.slots.approach_node[src.index()];
                            let z = self.world.slots.pos_z[src.index()];
                            let dwell = calibrated_dock_time_s(
                                &self.world.vehicles[self.agent_archetype[fi] as usize],
                                z,
                                0.0,
                            );
                            let (travel_s, dist_m) =
                                self.estimate_leg(ev.forklift, cur_node, src_node, v_empty, dwell);
                            self.empty_distance_m += dist_m as f64;
                            self.consume_energy(fi, dist_m, z, 0.0, travel_s);
                            self.agent_nodes[fi] = src_node;
                            self.push_event(
                                self.now_s + travel_s as f64,
                                ev.forklift,
                                EventKind::ArrivedPickup,
                            );
                        } else {
                            self.push_event(self.now_s + 2.0, ev.forklift, EventKind::AgentIdle);
                        }
                    }
                    DispatchAction::AssignCharger(cid) => {
                        if self.wms.assign_charger(ev.forklift, cid, tick).is_some() {
                            let ch_node = self.world.chargers[cid.index()].approach_node;
                            let ch_power = self.world.chargers[cid.index()].power_w;
                            let (travel_s, dist_m) =
                                self.estimate_leg(ev.forklift, cur_node, ch_node, v_empty, 2.0);
                            self.empty_distance_m += dist_m as f64;
                            self.consume_energy(fi, dist_m, 0.0, 0.0, travel_s);
                            let needed_wh = (self.wms.charge_release_soc - self.agent_soc[fi])
                                .max(0.1)
                                * batt_cap;
                            let charge_s = (needed_wh / ch_power.max(1000.0)) * 3600.0;
                            self.agent_nodes[fi] = ch_node;
                            self.total_charge_sessions += 1;
                            self.push_event(
                                self.now_s + (travel_s + charge_s) as f64,
                                ev.forklift,
                                EventKind::FinishedCharge,
                            );
                        } else {
                            self.push_event(self.now_s + 3.0, ev.forklift, EventKind::AgentIdle);
                        }
                    }
                    DispatchAction::EvacuateToParking => {
                        if let Some(tid) =
                            self.wms
                                .assign_evacuate_to_parking(&self.world, ev.forklift, pos, tick)
                        {
                            let pbid = self.wms.tasks[tid.index()].parking_bay_id;
                            let pnode = self.world.parking_bays[pbid.index()].approach_node;
                            let (travel_s, dist_m) =
                                self.estimate_leg(ev.forklift, cur_node, pnode, v_empty, 0.0);
                            self.empty_distance_m += dist_m as f64;
                            self.consume_energy(fi, dist_m, 0.0, 0.0, travel_s);
                            self.agent_nodes[fi] = pnode;
                            self.push_event(
                                self.now_s + travel_s as f64,
                                ev.forklift,
                                EventKind::ArrivedParking,
                            );
                        } else {
                            self.idle_pool.push(ev.forklift);
                        }
                    }
                    DispatchAction::Hold => {
                        self.idle_pool.push(ev.forklift);
                    }
                }
            }
            EventKind::ArrivedPickup => {
                let tid = self.wms.active_task_by_forklift[fi];
                if !tid.is_valid() {
                    self.push_event(self.now_s + 1.0, ev.forklift, EventKind::AgentIdle);
                    return;
                }
                let src = self.wms.tasks[tid.index()].source_slot;
                let dst = self.wms.tasks[tid.index()].target_slot;
                let pid = self.slots.commit_pick(src);
                self.wms
                    .slot_index
                    .mark_free(src, Some(self.wms.tasks[tid.index()].sku_id));
                if let Some(r) = self.pallets.get_mut(pid) {
                    r.location = PalletLocation::Carried;
                    r.holder_slot = SlotId::INVALID;
                    r.holder_forklift = ev.forklift;
                }
                let load_mass = self.pallets.get(pid).map_or(600.0, |r| r.mass_kg);
                self.wms.tasks[tid.index()].status = TaskStatus::InTransitLoaded;

                let src_z = self.world.slots.pos_z[src.index()];
                let dst_z = self.world.slots.pos_z[dst.index()];
                self.total_lift_height_m += (src_z + dst_z) as f64;
                self.lift_count += 1;

                let cur_node = self.agent_nodes[fi];
                let dst_node = self.world.slots.approach_node[dst.index()];
                let dwell = calibrated_dock_time_s(
                    &self.world.vehicles[self.agent_archetype[fi] as usize],
                    dst_z,
                    load_mass,
                );
                let (travel_s, dist_m) =
                    self.estimate_leg(ev.forklift, cur_node, dst_node, v_loaded, dwell);
                self.loaded_distance_m += dist_m as f64;
                self.consume_energy(fi, dist_m, dst_z, load_mass, travel_s);
                self.agent_nodes[fi] = dst_node;
                self.push_event(
                    self.now_s + travel_s as f64,
                    ev.forklift,
                    EventKind::ArrivedDropoff,
                );
            }
            EventKind::ArrivedDropoff => {
                let tid = self.wms.active_task_by_forklift[fi];
                if tid.is_valid() {
                    let dst = self.wms.tasks[tid.index()].target_slot;
                    let pid = self.wms.tasks[tid.index()].pallet_id;
                    self.slots.commit_place(dst, pid);
                    if let Some(r) = self.pallets.get_mut(pid) {
                        r.location = PalletLocation::InSlot;
                        r.holder_slot = dst;
                        r.holder_forklift = ForkliftId::INVALID;
                    }
                    self.wms.complete_active_task(
                        &self.world,
                        &mut self.slots,
                        &mut self.pallets,
                        ev.forklift,
                        tick,
                    );
                }
                self.push_event(self.now_s + 0.5, ev.forklift, EventKind::AgentIdle);
            }
            EventKind::FinishedCharge => {
                self.agent_soc[fi] = self.wms.charge_release_soc;
                self.wms.complete_active_task(
                    &self.world,
                    &mut self.slots,
                    &mut self.pallets,
                    ev.forklift,
                    tick,
                );
                self.push_event(self.now_s + 0.5, ev.forklift, EventKind::AgentIdle);
            }
            EventKind::ArrivedParking => {
                let tid = self.wms.active_task_by_forklift[fi];
                if tid.is_valid() && self.wms.tasks[tid.index()].kind == TaskKind::EvacuateToParking
                {
                    self.wms.complete_active_task(
                        &self.world,
                        &mut self.slots,
                        &mut self.pallets,
                        ev.forklift,
                        tick,
                    );
                }
                if self.wms.pending_task_ids.is_empty() {
                    self.idle_pool.push(ev.forklift);
                } else {
                    self.push_event(self.now_s + 0.5, ev.forklift, EventKind::AgentIdle);
                }
            }
        }
    }

    fn estimate_leg(
        &mut self,
        agent: ForkliftId,
        from: NodeId,
        to: NodeId,
        speed_mps: f32,
        dwell_s: f32,
    ) -> (f32, f32) {
        if let Some(plan) = self.traffic.plan_sipp_route(
            &self.world,
            agent,
            from,
            to,
            self.now_s as f32,
            speed_mps,
            dwell_s,
        ) {
            let mut dist = 0.0f32;
            for &eid in &plan.edges {
                dist += self.world.topology.edges[eid.index()].length_m;
            }
            (plan.total_est_time_s.max(dwell_s + 0.5), dist)
        } else {
            let d = self.world.topology.nodes[from.index()]
                .pos
                .distance(self.world.topology.nodes[to.index()].pos);
            (d / speed_mps.max(0.5) + dwell_s + 2.0, d)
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
