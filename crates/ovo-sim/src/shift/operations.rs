use super::*;
use crate::state::SlotOccupancy;
use crate::wms::{TaskKind, TaskStatus, validate_storage_spec};
use ovo_schema::ids::{PalletId, SlotId};
use rustc_hash::{FxHashMap, FxHashSet};
use std::collections::VecDeque;
use std::sync::Arc;

#[derive(Clone, Copy, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct OperationsPlan {
    pub wave_minutes: u16,
    pub burst_share: f32,
    pub replenish: bool,
    pub reslot: bool,
    pub night_consolidation: bool,
    pub stage_waves: bool,
    pub charge_interval_s: Option<f32>,
}

impl OperationsPlan {
    pub fn validate(self) -> Result<(), &'static str> {
        if self.wave_minutes > 720 || !(0.0..=1.0).contains(&self.burst_share) {
            return Err("waves must be 0–720 minutes and burst share between 0 and 1");
        }
        if self
            .charge_interval_s
            .is_some_and(|s| !(0.0..=3600.0).contains(&s))
        {
            return Err("charge interval must be 0–3600 seconds");
        }
        Ok(())
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Serialize)]
pub struct Demand {
    pub tick: u64,
    pub sku_id: u32,
    pub inbound: bool,
    pub mass_kg: f32,
}

#[derive(Clone, Debug)]
pub struct Program {
    pub events: Arc<[Demand]>,
    pub fingerprint: u64,
    cursor: usize,
    moved: FxHashSet<PalletId>,
    recent: VecDeque<(u64, u32)>,
}

impl Program {
    pub fn compile(plan: &ShiftPlan, dt: f32) -> Result<Self, &'static str> {
        let ticks = plan.duration_ticks(dt)?;
        let policy = plan.operations.unwrap_or_default();
        let wave = (f64::from(policy.wave_minutes) * 60. / f64::from(dt)).round() as u64;
        let mut rng = DeterministicRng::from_key(plan.seed, 904, 0);
        let mut due = [0.0; 2];
        let mut events = vec![];
        let rates = [plan.inbound_per_hour, plan.outbound_per_hour];
        let hot_count = plan.skus.div_ceil(10);
        let mut hot = 0;
        let mut last_bucket = u64::MAX;
        if ticks > 10_000_000 {
            return Err("scheduled demand exceeds ten million simulation steps");
        }
        for tick in 0..ticks {
            let per_tick =
                f64::from(plan.demand_factor(tick as f32 * dt / 3600.)) * f64::from(dt) / 3600.;
            for (i, &rate) in rates.iter().enumerate() {
                due[i] += f64::from(rate) * per_tick;
                if due[i] < 1. {
                    continue;
                }
                due[i] -= 1.;
                if events.len() >= 500_000 {
                    return Err("scheduled demand exceeds 500,000 requests");
                }
                let inbound = i == 0;
                let release = if inbound || wave == 0 {
                    tick
                } else {
                    ((tick / wave + 1) * wave - 1).min(ticks - 1)
                };
                let bucket = tick
                    .checked_div(wave)
                    .unwrap_or_else(|| (tick as f32 * dt / 900.) as u64);
                if last_bucket != bucket {
                    hot = rng.next_u32() % plan.skus;
                    last_bucket = bucket;
                }
                let sku_id = if !inbound && rng.next_f32() < policy.burst_share {
                    1 + ((u64::from(hot) + u64::from(rng.next_u32() % hot_count))
                        % u64::from(plan.skus)) as u32
                } else {
                    1 + rng.next_u32() % plan.skus
                };
                events.push(Demand {
                    tick: release,
                    sku_id,
                    inbound,
                    mass_kg: if inbound {
                        rng.range_f32(250., 1000.)
                    } else {
                        0.
                    },
                });
            }
        }
        events.sort_by_key(|e| e.tick);
        let mut fingerprint = 0xcbf29ce484222325u64;
        for e in &events {
            for n in [
                e.tick,
                u64::from(e.sku_id),
                u64::from(e.inbound),
                u64::from(e.mass_kg.to_bits()),
            ] {
                fingerprint = (fingerprint ^ n).wrapping_mul(0x100000001b3);
            }
        }
        Ok(Self {
            events: events.into(),
            fingerprint,
            cursor: 0,
            moved: FxHashSet::default(),
            recent: VecDeque::new(),
        })
    }

    pub(super) fn step(&mut self, driver: &mut ShiftDriver, sim: &mut WarehouseSimulation) {
        let now = sim.engine.tick - driver.start_tick;
        let policy = driver.plan.operations.unwrap();
        let dt = sim.engine.config.dt;
        let mut released = false;
        while let Some(&e) = self.events.get(self.cursor).filter(|e| e.tick <= now) {
            self.cursor += 1;
            if e.inbound {
                driver.request_inbound(sim, Some(e));
            } else {
                released = true;
                self.recent.push_back((now, e.sku_id));
                driver.request_outbound(sim, Some(e.sku_id));
            }
        }
        if released && policy.wave_minutes > 0 {
            driver.stats.waves_released += 1;
        }
        if !now.is_multiple_of((30. / dt).round().max(1.) as u64) {
            return;
        }
        while self
            .recent
            .front()
            .is_some_and(|(tick, _)| (now - tick) as f32 * dt > 3600.)
        {
            self.recent.pop_front();
        }
        let hour = (driver.plan.start_hour + now as f32 * dt / 3600.).rem_euclid(24.);
        let night = policy.night_consolidation && !(6.0..22.0).contains(&hour);
        if !(policy.replenish || policy.reslot || policy.stage_waves || night)
            || !sim.orders.pending.is_empty()
        {
            return;
        }
        if sim
            .wms
            .tasks
            .iter()
            .rev()
            .filter(|t| {
                t.kind == TaskKind::Relocate
                    && !matches!(t.status, TaskStatus::Completed | TaskStatus::Cancelled)
            })
            .take(2)
            .count()
            >= 2
        {
            return;
        }
        let lookahead = f32::from(policy.wave_minutes).max(10.) * 60.;
        let mut next = FxHashMap::<u32, u32>::default();
        for order in self.events[self.cursor..]
            .iter()
            .take_while(|e| (e.tick - now) as f32 * dt <= lookahead)
            .filter(|e| !e.inbound)
        {
            *next.entry(order.sku_id).or_default() += 1;
        }
        let mut recent = FxHashMap::<u32, u32>::default();
        for (_, sku) in &self.recent {
            *recent.entry(*sku).or_default() += 1;
        }
        let Some((pid, target, kind)) = self.choose_move(sim, &next, &recent, policy, night) else {
            return;
        };
        let command = WmsCommand::Relocate {
            command_id: driver.command_id(),
            pallet_id: pid,
            target_address: Some(sim.engine.world.slots.addresses[target.index()].clone()),
        };
        if let CommandAck::Accepted(tid) = sim.submit_command(&command) {
            self.moved.insert(pid);
            match kind {
                Move::Stage => {
                    driver.stats.staged += 1;
                    sim.wms.tasks[tid.index()].priority = 3;
                }
                Move::Replenish => {
                    driver.stats.replenishments += 1;
                    sim.wms.tasks[tid.index()].priority = 3;
                }
                Move::Reslot => driver.stats.reslots += 1,
                Move::Consolidate => driver.stats.consolidations += 1,
            }
        }
    }

    fn choose_move(
        &self,
        sim: &WarehouseSimulation,
        next: &FxHashMap<u32, u32>,
        recent: &FxHashMap<u32, u32>,
        policy: OperationsPlan,
        night: bool,
    ) -> Option<(PalletId, SlotId, Move)> {
        let w = &sim.engine.world;
        let slots = &w.slots;
        let state = &sim.engine.slots;
        let mut low = FxHashMap::<u32, u32>::default();
        let mut staged = FxHashMap::<u32, u32>::default();
        let mut lane_sku = FxHashMap::<ovo_schema::ids::LaneId, u32>::default();
        let mut by_bay = FxHashMap::default();
        let cost = |sid: SlotId| {
            slots.position(sid).distance(sim.wms.outbound_centroid) + slots.pos_z[sid.index()] * 3.
        };
        for &s in &slots.staging_slot_ids {
            let i = s.index();
            if state.occupancy[i] == SlotOccupancy::Occupied
                && let Some(p) = sim.engine.pallets.get(state.pallet_id[i])
            {
                *staged.entry(p.sku_id).or_default() += 1;
                lane_sku.insert(slots.lane_id[i], p.sku_id);
            }
        }
        for &s in &slots.rack_slot_ids {
            let i = s.index();
            if let Some(p) = sim.engine.pallets.get(state.pallet_id[i]) {
                *by_bay.entry(slots.bay_id[i]).or_insert(0u32) += 1;
                if slots.level_index[i] == 0 && state.occupancy[i] == SlotOccupancy::Occupied {
                    *low.entry(p.sku_id).or_default() += 1;
                }
            }
        }
        for t in &sim.wms.tasks {
            if t.kind == TaskKind::Relocate
                && matches!(
                    t.status,
                    TaskStatus::Pending
                        | TaskStatus::Assigned
                        | TaskStatus::PickingUp
                        | TaskStatus::InTransitLoaded
                )
            {
                let ti = t.target_slot.index();
                if slots.lane_id[ti].is_valid() {
                    *staged.entry(t.sku_id).or_default() += 1;
                    lane_sku.insert(slots.lane_id[ti], t.sku_id);
                } else if slots.level_index[ti] == 0 {
                    *low.entry(t.sku_id).or_default() += 1;
                }
            }
        }
        let has_staging = policy.stage_waves && !slots.staging_slot_ids.is_empty();
        let find_staging_slot = |p: &crate::state::PalletRecord| -> Option<SlotId> {
            let pallet = &w.pallets[p.archetype_idx as usize];
            slots
                .staging_slot_ids
                .iter()
                .copied()
                .filter(|&s| {
                    let i = s.index();
                    state.occupancy[i] == SlotOccupancy::Empty
                        && state.can_store(w, s)
                        && validate_storage_spec(w, s, pallet, p.mass_kg).is_ok()
                        && lane_sku
                            .get(&slots.lane_id[i])
                            .is_none_or(|&sku| sku == p.sku_id)
                })
                .max_by(|&a, &b| {
                    let same = |s: SlotId| lane_sku.get(&slots.lane_id[s.index()]) == Some(&p.sku_id);
                    same(a)
                        .cmp(&same(b))
                        .then(slots.lane_depth[a.index()].cmp(&slots.lane_depth[b.index()]))
                        .then(cost(b).total_cmp(&cost(a)))
                })
        };
        let mut candidates = Vec::new();
        for p in &sim.engine.pallets.records {
            let s = p.holder_slot;
            let i = s.index();
            if !s.is_valid()
                || p.reserved_by_task.is_valid()
                || self.moved.contains(&p.id)
                || !slots.bay_id[i].is_valid()
                || state.occupancy[i] != SlotOccupancy::Occupied
                || !state.is_accessible(w, s)
            {
                continue;
            }
            let need = next.get(&p.sku_id).copied().unwrap_or(0);
            let activity = recent.get(&p.sku_id).copied().unwrap_or(0);
            let elevated = slots.level_index[i] > 0;
            let heavy = p.mass_kg >= 0.75 * slots.max_weight_kg[i];
            let (priority, kind) = if has_staging
                && need > staged.get(&p.sku_id).copied().unwrap_or(0)
                && find_staging_slot(p).is_some()
            {
                (4, Move::Stage)
            } else if policy.replenish
                && elevated
                && need > low.get(&p.sku_id).copied().unwrap_or(0)
            {
                (3, Move::Replenish)
            } else if policy.reslot && (activity >= 2 || (heavy && elevated)) {
                (2, Move::Reslot)
            } else if night
                && !heavy
                && need == 0
                && activity == 0
                && by_bay.get(&slots.bay_id[i]) == Some(&1)
            {
                (1, Move::Consolidate)
            } else {
                continue;
            };
            candidates.push(((priority, need, activity, cost(s) as u32), p, kind));
        }
        candidates.sort_by_key(|(score, ..)| std::cmp::Reverse(*score));
        for (_, p, kind) in candidates.iter().take(12) {
            let pallet = &w.pallets[p.archetype_idx as usize];
            let src = p.holder_slot;
            if *kind == Move::Stage {
                if let Some(target) = find_staging_slot(p) {
                    return Some((p.id, target, Move::Stage));
                }
                continue;
            }
            let target = slots
                .rack_slot_ids
                .iter()
                .copied()
                .filter(|&s| {
                    let i = s.index();
                    if state.occupancy[i] != SlotOccupancy::Empty
                        || !state.can_store(w, s)
                        || validate_storage_spec(w, s, pallet, p.mass_kg).is_err()
                    {
                        return false;
                    }
                    match kind {
                        Move::Stage => false,
                        Move::Replenish => slots.level_index[i] == 0,
                        Move::Reslot => {
                            let load_factor = p.mass_kg / slots.max_weight_kg[src.index()].max(1.);
                            let height_saved = slots.pos_z[src.index()] - slots.pos_z[i];
                            (load_factor < 0.75 || height_saved > 0.)
                                && cost(s) + 5. < cost(src) + height_saved * load_factor * 6.
                        }
                        Move::Consolidate => {
                            slots.bay_id[i] != slots.bay_id[src.index()]
                                && by_bay.contains_key(&slots.bay_id[i])
                                && slots.level_index[i] > 0
                        }
                    }
                })
                .min_by(|&a, &b| {
                    let score = |s| match kind {
                        Move::Consolidate => slots.position(s).distance(slots.position(src)),
                        _ => cost(s),
                    };
                    score(a).total_cmp(&score(b))
                });
            if let Some(target) = target {
                return Some((p.id, target, *kind));
            }
        }
        None
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Move {
    Stage,
    Replenish,
    Reslot,
    Consolidate,
}

#[derive(Default)]
pub struct OrderQueue {
    pub(super) pending: VecDeque<(u64, WmsCommand)>,
    pub expired: u64,
}

impl OrderQueue {
    pub fn pending(&self) -> usize {
        self.pending.len()
    }
}

impl WarehouseSimulation {
    pub(crate) fn release_orders(&mut self) {
        if self.orders.pending.is_empty()
            || !self
                .engine
                .tick
                .is_multiple_of((1. / self.engine.config.dt).round().max(1.) as u64)
        {
            return;
        }
        for _ in 0..self.orders.pending.len().min(128) {
            let (tick, command) = self.orders.pending.pop_front().unwrap();
            let WmsCommand::Retrieve { deadline_tick, .. } = command else {
                unreachable!()
            };
            if self.engine.tick >= deadline_tick {
                self.orders.expired += 1;
                continue;
            }
            if let CommandAck::Accepted(id) = self.submit_command(&command) {
                self.wms.tasks[id.index()].created_tick = tick;
            } else {
                self.orders.pending.push_back((tick, command));
            }
        }
    }
}
