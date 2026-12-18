use crate::state::{PalletLocation, PalletStore, SlotOccupancy, SlotStateSoA};
use crate::trace::CandidateScore;
use crate::traits::{
    DispatchAction, DispatchCandidateFeatures, DispatchDecision, Dispatcher, SlotCandidateFeatures,
    SlotDecision, Slotter,
};
use ovo_schema::geom::Vec2;
use ovo_schema::ids::{ChargerId, DockId, ForkliftId, PalletId, ParkingBayId, SlotId, TaskId};
use ovo_schema::spec::{DockKind, VehicleSpec, VelocityClass, WmsCommand};
use ovo_schema::world::{CompiledWorld, SlotAccessKind};
use rustc_hash::FxHashMap;
use serde::{Deserialize, Serialize};

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[repr(u8)]
pub enum TaskKind {
    Putaway = 0,
    Retrieve = 1,
    Relocate = 2,
    Charge = 3,
    EvacuateToParking = 4,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[repr(u8)]
pub enum TaskStatus {
    Pending = 0,
    Assigned = 1,
    PickingUp = 2,
    InTransitLoaded = 3,
    DroppingOff = 4,
    Completed = 5,
    Cancelled = 6,
    AwaitingShipment = 7,
    ShipmentBlocked = 8,
}

#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
pub struct Task {
    pub id: TaskId,
    pub kind: TaskKind,
    pub status: TaskStatus,
    pub pallet_id: PalletId,
    pub sku_id: u32,
    pub source_slot: SlotId,
    pub target_slot: SlotId,
    pub charger_id: ChargerId,
    pub parking_bay_id: ParkingBayId,
    pub assigned_forklift: ForkliftId,
    pub priority: u8,
    pub sequence_index: u32,
    pub deadline_tick: u64,
    pub created_tick: u64,
    pub started_tick: u64,
    pub completed_tick: u64,
}

impl Task {
    pub(crate) fn can_assign_to(
        &self,
        world: &CompiledWorld,
        vehicle: &VehicleSpec,
        pallets: &PalletStore,
    ) -> bool {
        self.status == TaskStatus::Pending
            && self.source_slot.is_valid()
            && self.target_slot.is_valid()
            && world.slots.pos_z[self.source_slot.index()] <= vehicle.max_lift_height_m
            && world.slots.pos_z[self.target_slot.index()] <= vehicle.max_lift_height_m
            && pallets.get(self.pallet_id).is_some_and(|p| {
                p.mass_kg <= vehicle.max_payload_kg
                    && p.reserved_by_task == self.id
                    && p.location == PalletLocation::InSlot
                    && p.holder_slot == self.source_slot
            })
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CommandAck {
    Accepted(TaskId),
    QueuedPendingVacancy,
    RejectedInvalidAddress,
    RejectedOutOfSpec,
    RejectedUnavailable,
}

#[derive(Clone, Debug)]
pub struct SlotFreeIndex {
    free_by_band: [Vec<SlotId>; 3],
    pos_in_band: Vec<u32>,
    band_of_slot: Vec<u8>,
    occupied_by_sku: FxHashMap<u32, Vec<SlotId>>,
    band_cursors: [usize; 3],
}

impl SlotFreeIndex {
    pub fn from_world(world: &CompiledWorld) -> Self {
        let total = world.slots.len();
        let mut free_by_band = [Vec::new(), Vec::new(), Vec::new()];
        let mut pos_in_band = vec![u32::MAX; total];
        let mut band_of_slot = vec![255u8; total];

        let max_fleet_lift = world
            .vehicles
            .iter()
            .map(|v| v.max_lift_height_m)
            .fold(0.0f32, f32::max);
        for &sid in &world.slots.rack_slot_ids {
            let idx = sid.index();
            if world.slots.pos_z[idx] > max_fleet_lift {
                continue;
            }
            let lvl = world.slots.level_index[idx];
            let band = if lvl == 0 {
                0usize
            } else if lvl <= 2 {
                1usize
            } else {
                2usize
            };
            let pos = free_by_band[band].len() as u32;
            free_by_band[band].push(sid);
            pos_in_band[idx] = pos;
            band_of_slot[idx] = band as u8;
        }

        Self {
            free_by_band,
            pos_in_band,
            band_of_slot,
            occupied_by_sku: FxHashMap::default(),
            band_cursors: [0; 3],
        }
    }

    pub fn mark_occupied(&mut self, slot: SlotId, sku_id: u32) {
        self.remove_from_free(slot);
        self.occupied_by_sku.entry(sku_id).or_default().push(slot);
    }

    pub fn mark_reserved(&mut self, slot: SlotId) {
        self.remove_from_free(slot);
    }

    pub fn mark_free(&mut self, slot: SlotId, old_sku: Option<u32>) {
        if let Some(sku) = old_sku
            && let Some(list) = self.occupied_by_sku.get_mut(&sku)
            && let Some(pos) = list.iter().position(|&s| s == slot)
        {
            list.swap_remove(pos);
        }
        let idx = slot.index();
        let band = self.band_of_slot[idx];
        if band < 3 && self.pos_in_band[idx] == u32::MAX {
            let b = band as usize;
            let pos = self.free_by_band[b].len() as u32;
            self.free_by_band[b].push(slot);
            self.pos_in_band[idx] = pos;
        }
    }

    fn remove_from_free(&mut self, slot: SlotId) {
        let idx = slot.index();
        let pos = self.pos_in_band[idx];
        let band = self.band_of_slot[idx];
        if band < 3 && pos != u32::MAX {
            let b = band as usize;
            let list = &mut self.free_by_band[b];
            let last_idx = list.len() - 1;
            let p = pos as usize;
            if p != last_idx {
                let moved = list[last_idx];
                list[p] = moved;
                self.pos_in_band[moved.index()] = pos;
            }
            list.pop();
            self.pos_in_band[idx] = u32::MAX;
        }
    }

    pub fn find_sku_slot(
        &self,
        world: &CompiledWorld,
        slots: &SlotStateSoA,
        sku_id: u32,
        target_pos: Vec2,
    ) -> Option<SlotId> {
        let list = self.occupied_by_sku.get(&sku_id)?;
        let mut best: Option<(f32, SlotId)> = None;
        for &sid in list {
            let i = sid.index();
            if slots.occupancy[i] != SlotOccupancy::Occupied || !slots.is_accessible(world, sid) {
                continue;
            }
            let d = world.slots.position(sid).distance(target_pos) + world.slots.pos_z[i] * 2.0;
            if best.is_none_or(|(bd, _)| d < bd) {
                best = Some((d, sid));
            }
        }
        best.map(|(_, s)| s)
    }

    pub fn free_rack_count(&self) -> usize {
        self.free_by_band[0].len() + self.free_by_band[1].len() + self.free_by_band[2].len()
    }

    #[allow(clippy::too_many_arguments)]
    pub fn sample_candidates(
        &mut self,
        world: &CompiledWorld,
        slots: &SlotStateSoA,
        source_pos: Vec2,
        outbound_centroid: Vec2,
        velocity: VelocityClass,
        mass_kg: f32,
        aisle_congestion: &[f32],
        max_k: usize,
        out: &mut Vec<SlotCandidateFeatures>,
    ) {
        self.sample_eligible(
            world,
            slots,
            source_pos,
            outbound_centroid,
            velocity,
            mass_kg,
            aisle_congestion,
            max_k,
            out,
            |_| true,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn sample_eligible(
        &mut self,
        world: &CompiledWorld,
        slots: &SlotStateSoA,
        source_pos: Vec2,
        outbound_centroid: Vec2,
        velocity: VelocityClass,
        mass_kg: f32,
        aisle_congestion: &[f32],
        max_k: usize,
        out: &mut Vec<SlotCandidateFeatures>,
        mut eligible: impl FnMut(SlotId) -> bool,
    ) {
        out.clear();
        let per_band = (max_k / 3).max(4);
        let preferred_band = match velocity {
            VelocityClass::A => 0usize,
            VelocityClass::B => 1usize,
            VelocityClass::C => 2usize,
        };
        let band_order = [
            preferred_band,
            (preferred_band + 1) % 3,
            (preferred_band + 2) % 3,
        ];

        for b in band_order {
            let list = &self.free_by_band[b];
            if list.is_empty() {
                continue;
            }
            let len = list.len();
            let mut stride = (len / per_band).max(1);
            while stride > 1 {
                let (mut a, mut b) = (len, stride);
                while b != 0 {
                    (a, b) = (b, a % b);
                }
                if a == 1 {
                    break;
                }
                stride -= 1;
            }
            let mut idx = self.band_cursors[b] % len;
            let mut taken = 0usize;
            let mut inspected = 0usize;
            while taken < per_band && inspected < len && out.len() < max_k {
                let sid = list[idx];
                let si = sid.index();
                if slots.occupancy[si] == SlotOccupancy::Empty
                    && world.slots.max_weight_kg[si] >= mass_kg
                    && slots.is_accessible(world, sid)
                    && eligible(sid)
                {
                    let sp = world.slots.position(sid);
                    let aisle = world.slots.aisle_id[si];
                    let cong = if aisle.is_valid() && aisle.index() < aisle_congestion.len() {
                        aisle_congestion[aisle.index()]
                    } else {
                        0.0
                    };
                    let v_match = if b == preferred_band {
                        1.0
                    } else if (b as isize - preferred_band as isize).abs() == 1 {
                        0.5
                    } else {
                        0.0
                    };
                    let (dist_to_gate_m, aisle_depth_ratio) =
                        if aisle.is_valid() && aisle.index() < world.topology.aisles.len() {
                            let a = &world.topology.aisles[aisle.index()];
                            let south = a
                                .gate_south
                                .is_valid()
                                .then(|| sp.distance(world.topology.nodes[a.gate_south.index()].pos));
                            let north = a
                                .gate_north
                                .is_valid()
                                .then(|| sp.distance(world.topology.nodes[a.gate_north.index()].pos));
                            let d = match (south, north) {
                                (Some(ds), Some(dn)) => ds.min(dn),
                                (Some(ds), None) => ds,
                                (None, Some(dn)) => dn,
                                (None, None) => sp.distance(a.start_pos).min(sp.distance(a.end_pos)),
                            };
                            let denom = if a.is_open_both_ends {
                                0.5 * a.length_m
                            } else {
                                a.length_m
                            }
                            .max(1.0);
                            (d, (d / denom).clamp(0.0, 1.0))
                        } else {
                            (0.0, 0.0)
                        };
                    let velocity_class_code = match velocity {
                        VelocityClass::A => 1.0,
                        VelocityClass::B => 0.5,
                        VelocityClass::C => 0.0,
                    };
                    out.push(SlotCandidateFeatures {
                        slot_id: sid,
                        dist_from_source_m: sp.distance(source_pos),
                        dist_to_outbound_m: sp.distance(outbound_centroid),
                        level_height_m: world.slots.pos_z[si],
                        aisle_congestion: cong,
                        velocity_match: v_match,
                        weight_margin_ratio: ((world.slots.max_weight_kg[si] - mass_kg)
                            / world.slots.max_weight_kg[si].max(1.0))
                        .clamp(0.0, 1.0),
                        velocity_class_code,
                        dist_to_gate_m,
                        aisle_depth_ratio,
                    });
                    taken += 1;
                }
                idx = (idx + stride) % len;
                inspected += 1;
            }
            self.band_cursors[b] = (self.band_cursors[b] + 1) % len;
        }
    }
}

#[derive(Clone, Debug)]
pub struct WmsState {
    pub tasks: Vec<Task>,
    pub waiting_for_vacancy: std::collections::VecDeque<WmsCommand>,
    pub pending_task_ids: Vec<TaskId>,
    pub active_task_by_forklift: Vec<TaskId>,
    pub charger_reserved_by: Vec<ForkliftId>,
    pub parking_reserved_by: Vec<ForkliftId>,
    pub slot_index: SlotFreeIndex,
    pub outbound_centroid: Vec2,
    pub dock_by_name: FxHashMap<String, DockId>,
    pub mandatory_charge_soc: f32,
    pub opportunity_charge_soc: f32,
    pub opportunity_interval_s: f32,
    pub charge_release_soc: f32,
    pub completed_orders: u64,
    pub late_orders: u64,
    pub total_order_cycle_ticks: u64,
    pub completed_putaways: u64,
    pub completed_relocations: u64,
    pub pinned_targets: rustc_hash::FxHashSet<TaskId>,
    pub retargeted_putaways: u64,
}

impl WmsState {
    pub fn from_world(world: &CompiledWorld) -> Self {
        let mut dock_by_name = FxHashMap::default();
        let mut out_sum = Vec2::ZERO;
        let mut out_cnt = 0usize;
        for d in &world.docks {
            dock_by_name.insert(d.spec_id.clone(), d.id);
            if matches!(d.kind, DockKind::Outbound | DockKind::AutoConveyorOut) {
                out_sum = out_sum + d.position;
                out_cnt += 1;
            }
        }
        let outbound_centroid = if out_cnt > 0 {
            out_sum.scale(1.0 / out_cnt as f32)
        } else {
            world.bounds.center()
        };

        Self {
            tasks: Vec::new(),
            waiting_for_vacancy: Default::default(),
            pending_task_ids: Vec::new(),
            active_task_by_forklift: vec![TaskId::INVALID; world.fleet_spawns.len()],
            charger_reserved_by: vec![ForkliftId::INVALID; world.chargers.len()],
            parking_reserved_by: world
                .parking_bays
                .iter()
                .map(|pb| {
                    world
                        .fleet_spawns
                        .iter()
                        .position(|s| s.spawn_pose.position().distance(pb.pose.position()) < 0.5)
                        .map_or(ForkliftId::INVALID, |i| ForkliftId::new(i as u32))
                })
                .collect(),
            slot_index: SlotFreeIndex::from_world(world),
            outbound_centroid,
            dock_by_name,
            mandatory_charge_soc: 0.22,
            opportunity_charge_soc: 0.58,
            opportunity_interval_s: (world.fleet_spawns.len() as f32 / 6.0).max(12.0),
            charge_release_soc: 0.90,
            completed_orders: 0,
            late_orders: 0,
            total_order_cycle_ticks: 0,
            completed_putaways: 0,
            completed_relocations: 0,
            pinned_targets: Default::default(),
            retargeted_putaways: 0,
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn submit_command(
        &mut self,
        world: &CompiledWorld,
        slots: &mut SlotStateSoA,
        pallets: &mut PalletStore,
        slotter: &dyn Slotter,
        aisle_congestion: &[f32],
        cmd: &WmsCommand,
        tick: u64,
        candidate_scratch: &mut Vec<SlotCandidateFeatures>,
    ) -> CommandAck {
        let ack = self.try_admit(
            world,
            slots,
            pallets,
            slotter,
            aisle_congestion,
            cmd,
            tick,
            candidate_scratch,
        );
        if ack == CommandAck::QueuedPendingVacancy {
            self.waiting_for_vacancy.push_back(cmd.clone());
        }
        ack
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn try_admit(
        &mut self,
        world: &CompiledWorld,
        slots: &mut SlotStateSoA,
        pallets: &mut PalletStore,
        slotter: &dyn Slotter,
        aisle_congestion: &[f32],
        cmd: &WmsCommand,
        tick: u64,
        candidate_scratch: &mut Vec<SlotCandidateFeatures>,
    ) -> CommandAck {
        let cursors = self.slot_index.band_cursors;
        let ack = self.try_submit(
            world,
            slots,
            pallets,
            slotter,
            aisle_congestion,
            cmd,
            tick,
            candidate_scratch,
        );
        if !matches!(ack, CommandAck::Accepted(_)) {
            self.slot_index.band_cursors = cursors;
        }
        ack
    }

    pub(crate) fn check_putaway(
        &self,
        world: &CompiledWorld,
        cmd: &WmsCommand,
    ) -> Result<(DockId, usize, Option<SlotId>), CommandAck> {
        let WmsCommand::Putaway {
            source_dock_id,
            pallet_spec_id,
            mass_kg,
            target_address,
            ..
        } = cmd
        else {
            return Err(CommandAck::RejectedOutOfSpec);
        };
        let dock = *self
            .dock_by_name
            .get(source_dock_id)
            .ok_or(CommandAck::RejectedInvalidAddress)?;
        if !matches!(
            world.docks[dock.index()].kind,
            DockKind::Inbound | DockKind::AutoConveyorIn
        ) {
            return Err(CommandAck::RejectedInvalidAddress);
        }
        let arch = world
            .pallets
            .iter()
            .position(|p| &p.id == pallet_spec_id)
            .ok_or(CommandAck::RejectedOutOfSpec)?;
        let pallet = &world.pallets[arch];
        if !mass_kg.is_finite() || *mass_kg <= 0.0 || *mass_kg > pallet.max_mass_kg {
            return Err(CommandAck::RejectedOutOfSpec);
        }
        let target = if let Some(addr) = target_address {
            let slot = world
                .slots
                .lookup_address(addr)
                .ok_or(CommandAck::RejectedInvalidAddress)?;
            validate_storage_spec(world, slot, pallet, *mass_kg)?;
            Some(slot)
        } else {
            None
        };
        Ok((dock, arch, target))
    }

    #[allow(clippy::too_many_arguments)]
    pub fn retarget_putaway(
        &mut self,
        world: &CompiledWorld,
        slots: &mut SlotStateSoA,
        pallets: &PalletStore,
        slotter: &dyn Slotter,
        aisle_congestion: &[f32],
        task_id: TaskId,
        vehicle: &VehicleSpec,
        from: Vec2,
        reachable: &mut dyn FnMut(SlotId) -> bool,
        scratch: &mut Vec<SlotCandidateFeatures>,
    ) -> Option<SlotId> {
        let task = *self.tasks.get(task_id.index())?;
        if task.kind != TaskKind::Putaway
            || task.status != TaskStatus::InTransitLoaded
            || self.pinned_targets.contains(&task_id)
            || slots.reserved_by_task.get(task.target_slot.index()) != Some(&task_id)
        {
            return None;
        }
        let record = *pallets.get(task.pallet_id)?;
        let pallet = &world.pallets[record.archetype_idx as usize];
        let old = task.target_slot;
        self.slot_index.sample_eligible(
            world,
            slots,
            from,
            self.outbound_centroid,
            record.velocity_class,
            record.mass_kg,
            aisle_congestion,
            32,
            scratch,
            |sid| {
                world.slots.pos_z[sid.index()] <= vehicle.max_lift_height_m
                    && validate_storage(world, slots, sid, pallet, record.mass_kg).is_ok()
                    && reachable(sid)
            },
        );
        let chosen = slotter
            .select_slot(
                world,
                record.sku_id,
                record.velocity_class,
                record.mass_kg,
                scratch,
            )?
            .chosen_slot;
        if !scratch.iter().any(|c| c.slot_id == chosen) || !slots.reserve_inbound(chosen, task_id) {
            return None;
        }
        slots.occupancy[old.index()] = SlotOccupancy::Empty;
        slots.reserved_by_task[old.index()] = TaskId::INVALID;
        self.slot_index.mark_free(old, None);
        self.slot_index.mark_reserved(chosen);
        self.tasks[task_id.index()].target_slot = chosen;
        self.retargeted_putaways += 1;
        Some(chosen)
    }

    #[allow(clippy::too_many_arguments)]
    fn try_submit(
        &mut self,
        world: &CompiledWorld,
        slots: &mut SlotStateSoA,
        pallets: &mut PalletStore,
        slotter: &dyn Slotter,
        aisle_congestion: &[f32],
        cmd: &WmsCommand,
        tick: u64,
        candidate_scratch: &mut Vec<SlotCandidateFeatures>,
    ) -> CommandAck {
        match cmd {
            WmsCommand::Putaway {
                sku_id,
                mass_kg,
                velocity_class,
                ..
            } => {
                let (dock_id, arch_idx, target) = match self.check_putaway(world, cmd) {
                    Ok(data) => data,
                    Err(ack) => return ack,
                };
                let dock = &world.docks[dock_id.index()];
                let Some(src_slot) =
                    self.find_free_dock_slot(dock.slot_start, dock.slot_count, slots)
                else {
                    return CommandAck::RejectedUnavailable;
                };
                let pallet = &world.pallets[arch_idx];
                let target_slot = if let Some(sid) = target {
                    if !slots.can_store(world, sid) {
                        return CommandAck::RejectedUnavailable;
                    }
                    if slots.occupancy[sid.index()] != SlotOccupancy::Empty {
                        return CommandAck::QueuedPendingVacancy;
                    }
                    sid
                } else {
                    let src_pos = world.slots.position(src_slot);
                    self.slot_index.sample_eligible(
                        world,
                        slots,
                        src_pos,
                        self.outbound_centroid,
                        *velocity_class,
                        *mass_kg,
                        aisle_congestion,
                        32,
                        candidate_scratch,
                        |sid| validate_storage(world, slots, sid, pallet, *mass_kg).is_ok(),
                    );
                    let Some(dec) = slotter.select_slot(
                        world,
                        *sku_id,
                        *velocity_class,
                        *mass_kg,
                        candidate_scratch,
                    ) else {
                        return CommandAck::RejectedUnavailable;
                    };
                    if !candidate_scratch
                        .iter()
                        .any(|c| c.slot_id == dec.chosen_slot)
                    {
                        return CommandAck::RejectedUnavailable;
                    }
                    dec.chosen_slot
                };

                let task_id = TaskId::new(self.tasks.len() as u32);
                if let Err(ack) = validate_storage(world, slots, target_slot, pallet, *mass_kg) {
                    return ack;
                }
                if !slots.reserve_inbound(target_slot, task_id) {
                    return CommandAck::RejectedUnavailable;
                }
                let pid = pallets.spawn(
                    arch_idx as u16,
                    *sku_id,
                    *mass_kg,
                    *velocity_class,
                    src_slot,
                    tick,
                );
                slots.commit_place(src_slot, pid);
                slots.reserve_outbound(src_slot, task_id);
                self.slot_index.mark_reserved(target_slot);
                if let Some(r) = pallets.get_mut(pid) {
                    r.reserved_by_task = task_id;
                }
                self.tasks.push(Task {
                    id: task_id,
                    kind: TaskKind::Putaway,
                    status: TaskStatus::Pending,
                    pallet_id: pid,
                    sku_id: *sku_id,
                    source_slot: src_slot,
                    target_slot,
                    charger_id: ChargerId::INVALID,
                    parking_bay_id: ParkingBayId::INVALID,
                    assigned_forklift: ForkliftId::INVALID,
                    priority: 2,
                    sequence_index: 0,
                    deadline_tick: tick + 7200,
                    created_tick: tick,
                    started_tick: 0,
                    completed_tick: 0,
                });
                self.pending_task_ids.push(task_id);
                if target.is_some() {
                    self.pinned_targets.insert(task_id);
                }
                CommandAck::Accepted(task_id)
            }
            WmsCommand::Retrieve {
                sku_id,
                pallet_id,
                target_dock_id,
                sequence_index,
                deadline_tick,
                ..
            } => {
                let Some(&dock_id) = self.dock_by_name.get(target_dock_id) else {
                    return CommandAck::RejectedInvalidAddress;
                };
                let dock = &world.docks[dock_id.index()];
                if !matches!(dock.kind, DockKind::Outbound | DockKind::AutoConveyorOut) {
                    return CommandAck::RejectedInvalidAddress;
                }
                let Some(dst_slot) =
                    self.find_free_dock_slot(dock.slot_start, dock.slot_count, slots)
                else {
                    return CommandAck::RejectedUnavailable;
                };

                let src_slot = if let Some(pid) = pallet_id {
                    let Some(rec) = pallets.get(*pid) else {
                        return CommandAck::RejectedUnavailable;
                    };
                    if rec.location != PalletLocation::InSlot
                        || rec.reserved_by_task.is_valid()
                        || !rec.holder_slot.is_valid()
                        || slots.occupancy[rec.holder_slot.index()] != SlotOccupancy::Occupied
                    {
                        return CommandAck::RejectedUnavailable;
                    }
                    rec.holder_slot
                } else {
                    let Some(sid) =
                        self.slot_index
                            .find_sku_slot(world, slots, *sku_id, dock.position)
                    else {
                        return CommandAck::RejectedUnavailable;
                    };
                    sid
                };

                let pid = slots.pallet_id[src_slot.index()];
                if !slots.is_accessible(world, src_slot)
                    || pallets.get(pid).is_none_or(|p| p.sku_id != *sku_id)
                {
                    return CommandAck::RejectedUnavailable;
                }
                let task_id = TaskId::new(self.tasks.len() as u32);
                if !slots.reserve_outbound(src_slot, task_id) {
                    return CommandAck::RejectedUnavailable;
                }
                if !slots.reserve_inbound(dst_slot, task_id) {
                    slots.occupancy[src_slot.index()] = SlotOccupancy::Occupied;
                    slots.reserved_by_task[src_slot.index()] = TaskId::INVALID;
                    return CommandAck::RejectedUnavailable;
                }
                if let Some(r) = pallets.get_mut(pid) {
                    r.reserved_by_task = task_id;
                }
                self.tasks.push(Task {
                    id: task_id,
                    kind: TaskKind::Retrieve,
                    status: TaskStatus::Pending,
                    pallet_id: pid,
                    sku_id: *sku_id,
                    source_slot: src_slot,
                    target_slot: dst_slot,
                    charger_id: ChargerId::INVALID,
                    parking_bay_id: ParkingBayId::INVALID,
                    assigned_forklift: ForkliftId::INVALID,
                    priority: 4,
                    sequence_index: *sequence_index,
                    deadline_tick: *deadline_tick,
                    created_tick: tick,
                    started_tick: 0,
                    completed_tick: 0,
                });
                self.pending_task_ids.push(task_id);
                CommandAck::Accepted(task_id)
            }
            WmsCommand::Relocate {
                pallet_id,
                target_address,
                ..
            } => {
                let Some(rec) = pallets.get(*pallet_id).copied() else {
                    return CommandAck::RejectedUnavailable;
                };
                if rec.location != PalletLocation::InSlot
                    || rec.reserved_by_task.is_valid()
                    || !rec.holder_slot.is_valid()
                    || slots.occupancy[rec.holder_slot.index()] != SlotOccupancy::Occupied
                {
                    return CommandAck::RejectedUnavailable;
                }
                let src_slot = rec.holder_slot;
                if !slots.is_accessible(world, src_slot) {
                    return CommandAck::RejectedUnavailable;
                }
                let pallet = &world.pallets[rec.archetype_idx as usize];
                let dst_slot = if let Some(addr) = target_address {
                    let Some(sid) = world.slots.lookup_address(addr) else {
                        return CommandAck::RejectedInvalidAddress;
                    };
                    if sid == src_slot {
                        return CommandAck::RejectedInvalidAddress;
                    }
                    if let Err(ack) = validate_storage(world, slots, sid, pallet, rec.mass_kg) {
                        return ack;
                    }
                    if slots.occupancy[sid.index()] != SlotOccupancy::Empty {
                        return CommandAck::QueuedPendingVacancy;
                    }
                    sid
                } else {
                    self.slot_index.sample_eligible(
                        world,
                        slots,
                        world.slots.position(src_slot),
                        self.outbound_centroid,
                        rec.velocity_class,
                        rec.mass_kg,
                        aisle_congestion,
                        32,
                        candidate_scratch,
                        |sid| validate_storage(world, slots, sid, pallet, rec.mass_kg).is_ok(),
                    );
                    let Some(dec) = slotter.select_slot(
                        world,
                        rec.sku_id,
                        rec.velocity_class,
                        rec.mass_kg,
                        candidate_scratch,
                    ) else {
                        return CommandAck::RejectedUnavailable;
                    };
                    if !candidate_scratch
                        .iter()
                        .any(|c| c.slot_id == dec.chosen_slot)
                    {
                        return CommandAck::RejectedUnavailable;
                    }
                    dec.chosen_slot
                };
                if let Err(ack) = validate_storage(world, slots, dst_slot, pallet, rec.mass_kg) {
                    return ack;
                }
                let task_id = TaskId::new(self.tasks.len() as u32);
                if !slots.reserve_outbound(src_slot, task_id) {
                    return CommandAck::RejectedUnavailable;
                }
                if !slots.reserve_inbound(dst_slot, task_id) {
                    slots.occupancy[src_slot.index()] = SlotOccupancy::Occupied;
                    slots.reserved_by_task[src_slot.index()] = TaskId::INVALID;
                    return CommandAck::RejectedUnavailable;
                }
                self.slot_index.mark_reserved(dst_slot);
                pallets.records[pallet_id.index()].reserved_by_task = task_id;
                self.tasks.push(Task {
                    id: task_id,
                    kind: TaskKind::Relocate,
                    status: TaskStatus::Pending,
                    pallet_id: *pallet_id,
                    sku_id: rec.sku_id,
                    source_slot: src_slot,
                    target_slot: dst_slot,
                    charger_id: ChargerId::INVALID,
                    parking_bay_id: ParkingBayId::INVALID,
                    assigned_forklift: ForkliftId::INVALID,
                    priority: 1,
                    sequence_index: 0,
                    deadline_tick: tick + 14_400,
                    created_tick: tick,
                    started_tick: 0,
                    completed_tick: 0,
                });
                self.pending_task_ids.push(task_id);
                CommandAck::Accepted(task_id)
            }
        }
    }

    fn find_free_dock_slot(
        &self,
        slot_start: u32,
        slot_count: u32,
        slots: &SlotStateSoA,
    ) -> Option<SlotId> {
        let s = slot_start as usize;
        let e = s + slot_count as usize;
        for (i, &occ) in slots.occupancy.iter().enumerate().take(e).skip(s) {
            if occ == SlotOccupancy::Empty {
                return Some(SlotId::new(i as u32));
            }
        }
        None
    }

    #[allow(clippy::too_many_arguments)]
    pub fn build_dispatch_candidates(
        &self,
        world: &CompiledWorld,
        agent_pos: Vec2,
        vehicle: &VehicleSpec,
        pallets: &PalletStore,
        soc: f32,
        tick: u64,
        aisle_congestion: &[f32],
        max_k: usize,
        out: &mut Vec<DispatchCandidateFeatures>,
    ) {
        self.build_dispatch_candidates_filtered(
            world,
            agent_pos,
            vehicle,
            pallets,
            soc,
            tick,
            aisle_congestion,
            |_| true,
            max_k,
            &mut |_, _| true,
            out,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn build_dispatch_candidates_filtered(
        &self,
        world: &CompiledWorld,
        agent_pos: Vec2,
        vehicle: &VehicleSpec,
        pallets: &PalletStore,
        soc: f32,
        tick: u64,
        aisle_congestion: &[f32],
        available: impl Fn(&Task) -> bool,
        max_k: usize,
        open: &mut dyn FnMut(ovo_schema::ids::NodeId, Vec2) -> bool,
        out: &mut Vec<DispatchCandidateFeatures>,
    ) {
        out.clear();

        let pending_pressure = (self.pending_task_ids.len() as f32 / 32.0).clamp(0.0, 2.0);
        if soc <= self.opportunity_charge_soc {
            let mut best_ch: Option<(f32, ChargerId)> = None;
            for ch in &world.chargers {
                if !self.charger_reserved_by[ch.id.index()].is_valid()
                    && ch.power_w.min(vehicle.charge_rate_w) > vehicle.idle_power_w
                {
                    let d = ch.pose.position().distance(agent_pos);
                    if best_ch.is_none_or(|(bd, _)| d < bd)
                        && open(ch.approach_node, ch.pose.position())
                    {
                        best_ch = Some((d, ch.id));
                    }
                }
            }
            if let Some((d, cid)) = best_ch {
                out.push(DispatchCandidateFeatures {
                    task_id: TaskId::INVALID,
                    charger_id: cid,
                    is_charger: true,
                    dist_to_start_m: d,
                    task_length_m: 0.0,
                    urgency: if soc <= self.mandatory_charge_soc {
                        10.0
                    } else {
                        1.0 - soc
                    },
                    priority: if soc <= self.mandatory_charge_soc {
                        10.0
                    } else {
                        1.0
                    },
                    agent_soc: soc,
                    aisle_congestion: 0.0,
                    task_kind_code: -1.0,
                    source_aisle_congestion: 0.0,
                    pending_pressure,
                });
            }
        }

        if soc <= self.mandatory_charge_soc {
            return;
        }

        for &tid in &self.pending_task_ids {
            if out.len() >= max_k {
                break;
            }
            let t = &self.tasks[tid.index()];
            if !t.can_assign_to(world, vehicle, pallets) {
                continue;
            }
            let fixed_target = t.kind != TaskKind::Putaway || self.pinned_targets.contains(&tid);
            let mut slot_open = |slot: SlotId| {
                open(
                    world.slots.approach_node[slot.index()],
                    world.slots.position(slot),
                )
            };
            if !available(t)
                || !slot_open(t.source_slot)
                || (fixed_target && !slot_open(t.target_slot))
            {
                continue;
            }
            let src_pos = world.slots.position(t.source_slot);
            let dst_pos = world.slots.position(t.target_slot);
            let aisle = world.slots.aisle_id[t.target_slot.index()];
            let cong = if aisle.is_valid() && aisle.index() < aisle_congestion.len() {
                aisle_congestion[aisle.index()]
            } else {
                0.0
            };
            let src_aisle = world.slots.aisle_id[t.source_slot.index()];
            let src_cong = if src_aisle.is_valid() && src_aisle.index() < aisle_congestion.len() {
                aisle_congestion[src_aisle.index()]
            } else {
                0.0
            };
            let task_kind_code = match t.kind {
                TaskKind::Putaway => 0.0,
                TaskKind::Retrieve => 1.0,
                _ => 0.5,
            };
            let rem = t.deadline_tick.saturating_sub(tick) as f32;
            let urgency = (1000.0 / (rem + 100.0)).min(10.0);
            out.push(DispatchCandidateFeatures {
                task_id: tid,
                charger_id: ChargerId::INVALID,
                is_charger: false,
                dist_to_start_m: agent_pos.distance(src_pos),
                task_length_m: src_pos.distance(dst_pos),
                urgency,
                priority: t.priority as f32,
                agent_soc: soc,
                aisle_congestion: cong,
                task_kind_code,
                source_aisle_congestion: src_cong,
                pending_pressure,
            });
        }
    }

    pub fn assign_task(&mut self, forklift: ForkliftId, task_id: TaskId, tick: u64) -> bool {
        if self
            .active_task_by_forklift
            .get(forklift.index())
            .is_none_or(|t| t.is_valid())
        {
            return false;
        }
        let Some(t) = self.tasks.get_mut(task_id.index()) else {
            return false;
        };
        if t.status != TaskStatus::Pending {
            return false;
        }
        t.status = TaskStatus::Assigned;
        t.assigned_forklift = forklift;
        t.started_tick = tick;
        self.active_task_by_forklift[forklift.index()] = task_id;
        if let Some(pos) = self.pending_task_ids.iter().position(|&id| id == task_id) {
            self.pending_task_ids.swap_remove(pos);
        }
        self.release_parking(forklift);
        true
    }

    pub fn unassign_task(&mut self, forklift: ForkliftId) -> Option<TaskId> {
        let task_id = *self.active_task_by_forklift.get(forklift.index())?;
        let task = self.tasks.get_mut(task_id.index())?;
        if task.status != TaskStatus::Assigned
            || !matches!(
                task.kind,
                TaskKind::Putaway | TaskKind::Retrieve | TaskKind::Relocate
            )
        {
            return None;
        }
        task.status = TaskStatus::Pending;
        task.assigned_forklift = ForkliftId::INVALID;
        task.started_tick = 0;
        self.active_task_by_forklift[forklift.index()] = TaskId::INVALID;
        self.pending_task_ids.push(task_id);
        Some(task_id)
    }

    pub(crate) fn cancel_trip(&mut self, forklift: ForkliftId) -> Option<TaskId> {
        let task_id = *self.active_task_by_forklift.get(forklift.index())?;
        let task = self.tasks.get_mut(task_id.index())?;
        if task.status != TaskStatus::Assigned {
            return None;
        }
        match task.kind {
            TaskKind::Charge => {
                if let Some(holder) = self.charger_reserved_by.get_mut(task.charger_id.index()) {
                    *holder = ForkliftId::INVALID;
                }
            }
            TaskKind::EvacuateToParking => {
                if let Some(holder) = self
                    .parking_reserved_by
                    .get_mut(task.parking_bay_id.index())
                {
                    *holder = ForkliftId::INVALID;
                }
            }
            _ => return None,
        }
        task.status = TaskStatus::Cancelled;
        self.active_task_by_forklift[forklift.index()] = TaskId::INVALID;
        Some(task_id)
    }

    pub fn assign_charger(
        &mut self,
        forklift: ForkliftId,
        charger: ChargerId,
        tick: u64,
    ) -> Option<TaskId> {
        if self
            .active_task_by_forklift
            .get(forklift.index())?
            .is_valid()
            || self.charger_reserved_by.get(charger.index())?.is_valid()
        {
            return None;
        }
        self.charger_reserved_by[charger.index()] = forklift;
        self.release_parking(forklift);
        let task_id = TaskId::new(self.tasks.len() as u32);
        self.tasks.push(Task {
            id: task_id,
            kind: TaskKind::Charge,
            status: TaskStatus::Assigned,
            pallet_id: PalletId::INVALID,
            sku_id: 0,
            source_slot: SlotId::INVALID,
            target_slot: SlotId::INVALID,
            charger_id: charger,
            parking_bay_id: ParkingBayId::INVALID,
            assigned_forklift: forklift,
            priority: 5,
            sequence_index: 0,
            deadline_tick: tick + 10_000,
            created_tick: tick,
            started_tick: tick,
            completed_tick: 0,
        });
        self.active_task_by_forklift[forklift.index()] = task_id;
        Some(task_id)
    }

    pub fn assign_evacuate_to_parking(
        &mut self,
        world: &CompiledWorld,
        forklift: ForkliftId,
        agent_pos: Vec2,
        tick: u64,
    ) -> Option<TaskId> {
        self.assign_available_parking(world, forklift, agent_pos, tick, |_| true)
    }

    pub(crate) fn assign_available_parking(
        &mut self,
        world: &CompiledWorld,
        forklift: ForkliftId,
        agent_pos: Vec2,
        tick: u64,
        mut available: impl FnMut(&ovo_schema::world::CompiledParkingBay) -> bool,
    ) -> Option<TaskId> {
        if self
            .active_task_by_forklift
            .get(forklift.index())?
            .is_valid()
        {
            return None;
        }
        let mut best: Option<(f32, ParkingBayId)> = None;
        for pb in &world.parking_bays {
            if !self.parking_reserved_by[pb.id.index()].is_valid() {
                let d = pb.pose.position().distance(agent_pos);
                if best.is_none_or(|(bd, _)| d < bd) && available(pb) {
                    best = Some((d, pb.id));
                }
            }
        }
        let (_, pbid) = best?;
        self.release_parking(forklift);
        self.parking_reserved_by[pbid.index()] = forklift;
        let task_id = TaskId::new(self.tasks.len() as u32);
        self.tasks.push(Task {
            id: task_id,
            kind: TaskKind::EvacuateToParking,
            status: TaskStatus::Assigned,
            pallet_id: PalletId::INVALID,
            sku_id: 0,
            source_slot: SlotId::INVALID,
            target_slot: SlotId::INVALID,
            charger_id: ChargerId::INVALID,
            parking_bay_id: pbid,
            assigned_forklift: forklift,
            priority: 0,
            sequence_index: 0,
            deadline_tick: tick + 5000,
            created_tick: tick,
            started_tick: tick,
            completed_tick: 0,
        });
        self.active_task_by_forklift[forklift.index()] = task_id;
        Some(task_id)
    }

    pub fn release_parking(&mut self, forklift: ForkliftId) {
        for holder in &mut self.parking_reserved_by {
            if *holder == forklift {
                *holder = ForkliftId::INVALID;
            }
        }
    }

    pub(crate) fn handoff_shipment(
        &mut self,
        slots: &mut SlotStateSoA,
        pallets: &PalletStore,
        forklift: ForkliftId,
    ) -> Option<TaskId> {
        let tid = *self.active_task_by_forklift.get(forklift.index())?;
        let task = self.tasks.get_mut(tid.index())?;
        let pallet = pallets.get(task.pallet_id)?;
        let slot = task.target_slot;
        if task.kind != TaskKind::Retrieve
            || task.assigned_forklift != forklift
            || pallet.location != PalletLocation::InSlot
            || pallet.holder_slot != slot
            || pallet.reserved_by_task != tid
            || slots.pallet_id[slot.index()] != task.pallet_id
            || !slots.reserve_outbound(slot, tid)
        {
            return None;
        }
        task.status = TaskStatus::AwaitingShipment;
        self.active_task_by_forklift[forklift.index()] = TaskId::INVALID;
        Some(tid)
    }

    pub(crate) fn finish_shipment(
        &mut self,
        slots: &mut SlotStateSoA,
        pallets: &mut PalletStore,
        tid: TaskId,
        tick: u64,
    ) -> bool {
        let task = &mut self.tasks[tid.index()];
        let slot = task.target_slot;
        let Some(pallet) = pallets.get_mut(task.pallet_id) else {
            return false;
        };
        if task.status != TaskStatus::AwaitingShipment
            || slots.occupancy[slot.index()] != SlotOccupancy::ReservedOutbound
            || slots.reserved_by_task[slot.index()] != tid
            || slots.pallet_id[slot.index()] != task.pallet_id
            || pallet.location != PalletLocation::InSlot
            || pallet.holder_slot != slot
            || pallet.reserved_by_task != tid
        {
            return false;
        }
        slots.commit_pick(slot);
        pallet.location = PalletLocation::Shipped;
        pallet.holder_slot = SlotId::INVALID;
        pallet.reserved_by_task = TaskId::INVALID;
        task.status = TaskStatus::Completed;
        task.completed_tick = tick;
        self.completed_orders += 1;
        self.total_order_cycle_ticks += tick.saturating_sub(task.created_tick);
        self.late_orders += u64::from(tick > task.deadline_tick);
        true
    }

    pub fn complete_active_task(
        &mut self,
        _world: &CompiledWorld,
        slots: &mut SlotStateSoA,
        pallets: &mut PalletStore,
        forklift: ForkliftId,
        tick: u64,
    ) -> bool {
        let tid = self.active_task_by_forklift[forklift.index()];
        if !tid.is_valid() {
            return false;
        }
        if self.tasks[tid.index()].kind == TaskKind::Retrieve {
            let Some(tid) = self.handoff_shipment(slots, pallets, forklift) else {
                return false;
            };
            if self.finish_shipment(slots, pallets, tid, tick) {
                return true;
            }
            self.tasks[tid.index()].status = TaskStatus::ShipmentBlocked;
            return false;
        }
        let t = &mut self.tasks[tid.index()];
        t.status = TaskStatus::Completed;
        t.completed_tick = tick;
        if let Some(p) = pallets.get_mut(t.pallet_id) {
            p.reserved_by_task = TaskId::INVALID;
        }

        match t.kind {
            TaskKind::Putaway => {
                self.completed_putaways += 1;
                self.pinned_targets.remove(&tid);
                if t.target_slot.is_valid() {
                    self.slot_index.mark_occupied(t.target_slot, t.sku_id);
                }
            }
            TaskKind::Retrieve => unreachable!(),
            TaskKind::Relocate => {
                self.completed_relocations += 1;
                if t.target_slot.is_valid() {
                    self.slot_index.mark_occupied(t.target_slot, t.sku_id);
                }
            }
            TaskKind::Charge => {
                if t.charger_id.is_valid() {
                    self.charger_reserved_by[t.charger_id.index()] = ForkliftId::INVALID;
                }
            }
            TaskKind::EvacuateToParking => {}
        }

        self.active_task_by_forklift[forklift.index()] = TaskId::INVALID;
        true
    }

    pub fn seed_initial_inventory(
        &mut self,
        world: &CompiledWorld,
        slots: &mut SlotStateSoA,
        pallets: &mut PalletStore,
        fill_ratio: f32,
        sku_count: u32,
        rng: &mut crate::rng::DeterministicRng,
    ) -> usize {
        let mut placed = 0usize;
        let target =
            ((world.slots.rack_slot_ids.len() as f32) * fill_ratio.clamp(0.0, 0.95)) as usize;
        let skus = sku_count.max(1);
        let Some(pallet) = world.pallets.first() else {
            return 0;
        };
        // Sampling without replacement prevents high fills from populating
        // only the first aisles in layout order.
        let mut available = world.slots.rack_slot_ids.clone();
        while placed < target && !available.is_empty() {
            let sid = available.swap_remove(rng.range_usize(available.len()));
            let i = sid.index();
            let limit = pallet
                .max_mass_kg
                .min(world.slots.max_weight_kg[i])
                .min(1200.0);
            let mass = rng.range_f32(300.0_f32.min(limit), limit);
            if slots.occupancy[i] != SlotOccupancy::Empty
                || validate_storage(world, slots, sid, pallet, mass).is_err()
            {
                continue;
            }
            let sku_id = 1 + (rng.next_u32() % skus);
            let vel = if sku_id <= skus / 5 {
                VelocityClass::A
            } else if sku_id <= skus / 2 {
                VelocityClass::B
            } else {
                VelocityClass::C
            };
            let pid = pallets.spawn(0, sku_id, mass, vel, sid, 0);
            if slots.commit_place(sid, pid) {
                self.slot_index.mark_occupied(sid, sku_id);
                placed += 1;
            }
        }
        placed
    }
}

pub fn heuristic_slot_score(velocity: VelocityClass, c: &SlotCandidateFeatures) -> f32 {
    let w_out = match velocity {
        VelocityClass::A => 1.8,
        VelocityClass::B => 1.0,
        VelocityClass::C => 0.4,
    };
    let w_height = match velocity {
        VelocityClass::A => 6.0,
        VelocityClass::B => 2.5,
        VelocityClass::C => 0.5,
    };
    -(0.6 * c.dist_from_source_m
        + w_out * c.dist_to_outbound_m
        + w_height * c.level_height_m
        + 15.0 * c.aisle_congestion
        - 10.0 * c.velocity_match)
}

pub fn heuristic_dispatch_score(wms: &WmsState, soc: f32, c: &DispatchCandidateFeatures) -> f32 {
    if c.is_charger {
        if soc <= wms.mandatory_charge_soc {
            10_000.0 - c.dist_to_start_m
        } else {
            15.0 * (1.0 - soc) - 0.5 * c.dist_to_start_m
        }
    } else {
        20.0 * c.priority + 35.0 * c.urgency
            - 1.0 * c.dist_to_start_m
            - 0.25 * c.task_length_m
            - 12.0 * c.aisle_congestion
    }
}

pub struct AbcCongestionSlotter;

impl Slotter for AbcCongestionSlotter {
    fn name(&self) -> &'static str {
        "abc_congestion_heuristic"
    }

    fn select_slot(
        &self,
        _world: &CompiledWorld,
        _sku_id: u32,
        velocity: VelocityClass,
        _mass_kg: f32,
        candidates: &[SlotCandidateFeatures],
    ) -> Option<SlotDecision> {
        if candidates.is_empty() {
            return None;
        }
        let mut scored: smallvec::SmallVec<[(f32, usize); 64]> = smallvec::SmallVec::new();
        for (i, c) in candidates.iter().enumerate() {
            scored.push((heuristic_slot_score(velocity, c), i));
        }
        scored.sort_by(|a, b| b.0.total_cmp(&a.0));

        let mut top = [CandidateScore::default(); 3];
        let count = scored.len().min(3);
        for k in 0..count {
            let (score, idx) = scored[k];
            let c = &candidates[idx];
            top[k] = CandidateScore {
                label_id: c.slot_id.0,
                score,
                factor_a: c.dist_to_outbound_m,
                factor_b: c.level_height_m,
            };
        }

        Some(SlotDecision {
            chosen_slot: candidates[scored[0].1].slot_id,
            top_candidates: top,
            candidate_count: count as u8,
        })
    }
}

pub struct HeuristicDispatcher;

impl Dispatcher for HeuristicDispatcher {
    fn name(&self) -> &'static str {
        "nearest_urgent_heuristic"
    }

    fn select_action(
        &self,
        _world: &CompiledWorld,
        wms: &WmsState,
        _forklift_id: ForkliftId,
        soc: f32,
        candidates: &[DispatchCandidateFeatures],
    ) -> DispatchDecision {
        if candidates.is_empty() {
            return DispatchDecision {
                action: DispatchAction::EvacuateToParking,
                top_candidates: [CandidateScore::default(); 3],
                candidate_count: 0,
            };
        }

        let mut scored: smallvec::SmallVec<[(f32, usize); 64]> = smallvec::SmallVec::new();
        for (i, c) in candidates.iter().enumerate() {
            scored.push((heuristic_dispatch_score(wms, soc, c), i));
        }
        scored.sort_by(|a, b| b.0.total_cmp(&a.0));

        let mut top = [CandidateScore::default(); 3];
        let count = scored.len().min(3);
        for k in 0..count {
            let (score, idx) = scored[k];
            let c = &candidates[idx];
            top[k] = CandidateScore {
                label_id: if c.is_charger {
                    c.charger_id.0
                } else {
                    c.task_id.0
                },
                score,
                factor_a: c.dist_to_start_m,
                factor_b: c.urgency,
            };
        }

        let best = &candidates[scored[0].1];
        let action = if best.is_charger {
            DispatchAction::AssignCharger(best.charger_id)
        } else {
            DispatchAction::AssignTask(best.task_id)
        };

        DispatchDecision {
            action,
            top_candidates: top,
            candidate_count: count as u8,
        }
    }
}

fn validate_storage(
    world: &CompiledWorld,
    slots: &SlotStateSoA,
    slot: SlotId,
    pallet: &ovo_schema::spec::PalletSpec,
    mass: f32,
) -> Result<(), CommandAck> {
    validate_storage_spec(world, slot, pallet, mass)?;
    if !slots.can_store(world, slot) {
        return Err(CommandAck::RejectedUnavailable);
    }
    Ok(())
}

pub(crate) fn validate_storage_spec(
    world: &CompiledWorld,
    slot: SlotId,
    pallet: &ovo_schema::spec::PalletSpec,
    mass: f32,
) -> Result<(), CommandAck> {
    let i = slot.index();
    if !matches!(
        world.slots.access_kind[i],
        SlotAccessKind::DirectRack | SlotAccessKind::LaneLifo | SlotAccessKind::LaneFifo
    ) {
        return Err(CommandAck::RejectedInvalidAddress);
    }
    if world.slots.max_weight_kg[i] < mass
        || world.slots.clearance_h[i] < pallet.height_m
        || world.slots.width_m[i] < pallet.width_m
        || !world.fleet_spawns.iter().any(|sp| {
            let v = &world.vehicles[sp.vehicle_archetype_idx as usize];
            v.max_payload_kg >= mass && v.max_lift_height_m >= world.slots.pos_z[i]
        })
    {
        return Err(CommandAck::RejectedOutOfSpec);
    }
    Ok(())
}
