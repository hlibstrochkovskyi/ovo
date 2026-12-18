use crate::collision::{SimView, obb_separation};
use crate::engine::{EngagementOutcome, Obstacle, SimConfig, SimEngine, ideal_dock_pose};
use crate::kinematics::ControlCmd;
use crate::pilot::{DeterministicPilot, pre_insertion_point, transfer_height};
use crate::state::{DockPhase, status_flags};
use crate::surrogate::calibrated_dock_time_s;
use crate::trace::{DecisionLayer, DecisionTrace, TraceSeverity, reason};
use crate::traffic::{ReachCache, TrafficCoordinator};
use crate::traits::{
    DispatchAction, DispatchCandidateFeatures, Dispatcher, MotionPilot, SlotCandidateFeatures,
    Slotter,
};
use crate::wms::{
    AbcCongestionSlotter, CommandAck, HeuristicDispatcher, Task, TaskKind, TaskStatus, WmsState,
};
use ovo_schema::geom::{Obb2, Vec2, angle_diff};
use ovo_schema::ids::{ChargerId, ForkliftId, NodeId, SlotId};
use ovo_schema::spec::WmsCommand;
use ovo_schema::topology::NodeKind;
use ovo_schema::world::CompiledWorld;
use rayon::prelude::*;
use std::sync::Arc;

pub mod inbound;
pub mod outbound;
mod recovery;

fn next_service_tick(engine: &SimEngine, di: usize) -> u64 {
    let rate = engine.world.docks[di].throughput_pallets_per_hr;
    let interval = 3600.0 / (f64::from(rate) * f64::from(engine.config.dt));
    engine.tick.saturating_add(interval.ceil() as u64)
}

fn corridor_clear(bodies: &[Obb2], a: Vec2, b: Vec2, half_width: f32) -> bool {
    let steps = (a.distance(b) / 0.2).ceil().max(1.0) as usize;
    !bodies.iter().any(|o| {
        (0..=steps).any(|k| {
            let t = k as f32 / steps as f32;
            let p = Vec2::new(a.x + (b.x - a.x) * t, a.y + (b.y - a.y) * t);
            o.signed_distance_to_point(p) < half_width
        })
    })
}

fn closure_reach(world: &CompiledWorld, config: &SimConfig) -> f32 {
    world
        .vehicles
        .iter()
        .map(|v| 0.5 * v.chassis_width_m.max(v.counterweight_width_m))
        .fold(0.0, f32::max)
        + config.shield.static_margin_m
}

pub fn check_obstacle_input(
    center: Vec2,
    size: Vec2,
    yaw: f32,
    duration_ticks: Option<u32>,
    tick: u64,
) -> Result<Option<u64>, &'static str> {
    let finite = [center.x, center.y, size.x, size.y, yaw]
        .iter()
        .all(|v| v.is_finite());
    if !finite || !(0.1..=12.0).contains(&size.x) || !(0.1..=12.0).contains(&size.y) {
        return Err("obstacle size must be between 0.1 and 12 m");
    }
    match duration_ticks {
        Some(0) => Err("obstacle duration must be positive"),
        Some(d) => tick
            .checked_add(u64::from(d))
            .map(Some)
            .ok_or("obstacle deadline overflow"),
        None => Ok(None),
    }
}

struct GoalCheck<'a> {
    world: &'a CompiledWorld,
    bodies: &'a [Obb2],
    traffic: &'a TrafficCoordinator,
    reach: &'a mut ReachCache,
    reach_m: f32,
    pos: Vec2,
    nearest: Option<Option<NodeId>>,
}

impl GoalCheck<'_> {
    fn open(&mut self, goal: NodeId, service_point: Vec2) -> bool {
        if self.bodies.is_empty() {
            return true;
        }
        let graph = &self.world.topology;
        if !corridor_clear(
            self.bodies,
            graph.nodes[goal.index()].pos,
            service_point,
            self.reach_m,
        ) {
            return false;
        }
        let pos = self.pos;
        let Some(from) = *self.nearest.get_or_insert_with(|| graph.nearest_node(pos)) else {
            return false;
        };
        let start = self.traffic.route_start(graph, from, goal);
        self.reach.reachable(self.traffic, graph, start, goal)
    }

    fn slot_open(&mut self, slot: SlotId) -> bool {
        let slots = &self.world.slots;
        self.open(slots.approach_node[slot.index()], slots.position(slot))
    }
}

const PARKING_TOLERANCE_M: f32 = 0.1;
const MAX_OBSTACLES: usize = 64;
const LONG_FAULT_S: f32 = 60.0;

// Rebuilt from live assignments each tick so handoffs and retargeting cannot
// leave a dock or an aisle permanently claimed.
struct DispatchAccess {
    pickup_aisles: Vec<bool>,
    pickup_docks: Vec<bool>,
    delivery_docks: Vec<bool>,
    delivery_finishing: Vec<u8>,
    putaway_aisles: Vec<bool>,
}

impl DispatchAccess {
    fn clear(&mut self) {
        self.pickup_aisles.fill(false);
        self.pickup_docks.fill(false);
        self.delivery_docks.fill(false);
        self.delivery_finishing.fill(0);
        self.putaway_aisles.fill(false);
    }

    fn claim_dock_cluster(
        flags: &mut [bool],
        world: &CompiledWorld,
        traffic: &TrafficCoordinator,
        slot_idx: usize,
    ) {
        let nodes = &world.topology.nodes;
        let group = nodes[world.slots.approach_node[slot_idx].index()].conflict_group;
        for dock in &world.docks {
            let other = nodes[dock.approach_node.index()].conflict_group;
            if group == other || traffic.group_conflicts[group.index()].contains(&other) {
                flags[dock.id.index()] = true;
            }
        }
    }

    fn bump_dock_cluster(
        counts: &mut [u8],
        world: &CompiledWorld,
        traffic: &TrafficCoordinator,
        slot_idx: usize,
    ) {
        let nodes = &world.topology.nodes;
        let group = nodes[world.slots.approach_node[slot_idx].index()].conflict_group;
        for dock in &world.docks {
            let other = nodes[dock.approach_node.index()].conflict_group;
            if group == other || traffic.group_conflicts[group.index()].contains(&other) {
                counts[dock.id.index()] = counts[dock.id.index()].saturating_add(1);
            }
        }
    }

    fn claim(
        &mut self,
        world: &CompiledWorld,
        traffic: &TrafficCoordinator,
        forklifts: &crate::state::ForkliftStateSoA,
        task: &Task,
    ) {
        let slots = &world.slots;
        if task.kind == TaskKind::Putaway {
            let aisle = slots.aisle_id[task.target_slot.index()];
            if aisle.is_valid() {
                self.putaway_aisles[aisle.index()] = true;
            }
        }
        if task.kind == TaskKind::Retrieve && task.target_slot.is_valid() {
            let dst = task.target_slot.index();
            if slots.dock_id[dst].is_valid() {
                let finishing = match task.status {
                    TaskStatus::DroppingOff => true,
                    TaskStatus::InTransitLoaded if task.assigned_forklift.is_valid() => {
                        let p = forklifts.pose(task.assigned_forklift.index()).position();
                        p.distance_sq(slots.position(task.target_slot)) <= 40.0 * 40.0
                    }
                    _ => false,
                };
                if finishing {
                    Self::bump_dock_cluster(&mut self.delivery_finishing, world, traffic, dst);
                } else if matches!(
                    task.status,
                    TaskStatus::Assigned | TaskStatus::PickingUp | TaskStatus::InTransitLoaded
                ) {
                    Self::claim_dock_cluster(&mut self.delivery_docks, world, traffic, dst);
                }
            }
        }
        if !task.source_slot.is_valid()
            || !matches!(task.status, TaskStatus::Assigned | TaskStatus::PickingUp)
        {
            return;
        }
        let src = task.source_slot.index();
        let aisle = slots.aisle_id[src];
        if aisle.is_valid() {
            self.pickup_aisles[aisle.index()] = true;
        }
        if slots.dock_id[src].is_valid() {
            Self::claim_dock_cluster(&mut self.pickup_docks, world, traffic, src);
        }
    }

    fn available(&self, world: &CompiledWorld, inbound: &inbound::Inbound, task: &Task) -> bool {
        let slots = &world.slots;
        let src = task.source_slot.index();
        let dock = slots.dock_id[src];
        if task.kind == TaskKind::Putaway && inbound.contains(dock, task.id) {
            let target_aisle = slots.aisle_id[task.target_slot.index()];
            return !self.pickup_docks[dock.index()]
                && self.pickup_aisles.get(target_aisle.index()) != Some(&true)
                && self.putaway_aisles.get(target_aisle.index()) != Some(&true);
        }
        if task.kind == TaskKind::Retrieve && task.target_slot.is_valid() {
            let dst_dock = slots.dock_id[task.target_slot.index()];
            if dst_dock.is_valid() {
                let di = dst_dock.index();
                if self.delivery_docks[di] || self.delivery_finishing[di] >= 2 {
                    return false;
                }
            }
        }
        let aisle = slots.aisle_id[src].index();
        self.pickup_aisles.get(aisle) != Some(&true)
            && self.putaway_aisles.get(aisle) != Some(&true)
    }
}

pub struct WarehouseSimulation {
    pub engine: SimEngine,
    pub wms: WmsState,
    pub traffic: TrafficCoordinator,
    pub dispatcher: Box<dyn Dispatcher>,
    pub slotter: Box<dyn Slotter>,
    pub pilot: Box<dyn MotionPilot>,
    inbound: inbound::Inbound,
    outbound: Vec<outbound::Outbox>,
    awaiting_shipment: usize,
    recovery: Vec<recovery::Recovery>,
    cmd_scratch: Vec<ControlCmd>,
    hold_until_s: Vec<f32>,
    slot_scratch: Vec<SlotCandidateFeatures>,
    dispatch_scratch: Vec<DispatchCandidateFeatures>,
    dispatch_access: DispatchAccess,
    reach: ReachCache,
    next_obstacle_id: u32,
    next_opportunity_charge_s: f32,
    pub diagnostics: crate::diagnostics::Diagnostics,
    pub orders: crate::shift::operations::OrderQueue,
    pub shift: Option<crate::shift::ShiftDriver>,
}

impl WarehouseSimulation {
    pub fn new(world: Arc<CompiledWorld>, config: SimConfig) -> Self {
        let engine = SimEngine::new(world.clone(), config);
        let wms = WmsState::from_world(&world);
        let traffic = TrafficCoordinator::from_world(&world);
        let n = engine.forklifts.len();
        let mut sim = Self {
            engine,
            wms,
            inbound: inbound::Inbound::new(&world),
            outbound: world
                .docks
                .iter()
                .map(|_| outbound::Outbox::default())
                .collect(),
            awaiting_shipment: 0,
            traffic,
            dispatcher: Box::new(HeuristicDispatcher),
            slotter: Box::new(AbcCongestionSlotter),
            pilot: Box::new(DeterministicPilot),
            recovery: vec![recovery::Recovery::default(); n],
            cmd_scratch: vec![ControlCmd::default(); n],
            hold_until_s: vec![0.0; n],
            slot_scratch: Vec::with_capacity(64),
            dispatch_scratch: Vec::with_capacity(64),
            dispatch_access: DispatchAccess {
                pickup_aisles: vec![false; world.topology.aisles.len()],
                pickup_docks: vec![false; world.docks.len()],
                delivery_docks: vec![false; world.docks.len()],
                delivery_finishing: vec![0; world.docks.len()],
                putaway_aisles: vec![false; world.topology.aisles.len()],
            },
            reach: ReachCache::default(),
            next_obstacle_id: 1,
            next_opportunity_charge_s: 0.0,
            diagnostics: crate::diagnostics::Diagnostics::new(&world),
            orders: Default::default(),
            shift: None,
        };
        for i in 0..n {
            sim.refresh_occupancy(i);
        }
        sim
    }

    fn refresh_occupancy(&mut self, i: usize) {
        let world = &self.engine.world;
        let forklifts = &self.engine.forklifts;
        let spec = &world.vehicles[forklifts.archetype_idx[i] as usize];
        let pose = forklifts.pose(i);
        let carried = self
            .engine
            .pallets
            .get(forklifts.carried_pallet[i])
            .map(|r| &world.pallets[r.archetype_idx as usize]);
        let mut body = [
            spec.chassis_obb(pose),
            crate::collision::forklift_front_obb(spec, pose, carried),
        ];
        if (forklifts.status_flags[i] & status_flags::CHARGING) != 0 {
            body = body.map(|obb| {
                crate::shield::inflate_obb(obb, self.engine.config.shield.dynamic_margin_m)
            });
        }
        self.traffic
            .update_occupancy(&world.topology, ForkliftId::new(i as u32), &body);
    }

    pub fn swap_dispatcher(&mut self, dispatcher: Box<dyn Dispatcher>) {
        self.dispatcher = dispatcher;
    }

    pub fn swap_slotter(&mut self, slotter: Box<dyn Slotter>) {
        self.slotter = slotter;
    }

    pub fn swap_pilot(&mut self, pilot: Box<dyn MotionPilot>) {
        self.pilot = pilot;
    }

    pub fn swap_router(&mut self, router: Option<crate::nn::NeuralRouter>) {
        self.traffic.router = router;
    }

    pub fn set_shield_enabled(&mut self, enabled: bool) {
        self.engine.config.shield.enabled = enabled;
    }

    pub fn fault_forklift(
        &mut self,
        agent: ForkliftId,
        duration_ticks: u32,
    ) -> Result<(), &'static str> {
        let i = agent.index();
        let tick = self.engine.tick;
        if i >= self.engine.forklifts.len() {
            return Err("unknown forklift");
        }
        if duration_ticks == 0 {
            return Err("fault duration must be positive");
        }
        let until = tick
            .checked_add(u64::from(duration_ticks))
            .ok_or("fault deadline overflow")?;
        if self.engine.forklifts.is_faulted(i, tick) {
            return Err("forklift is already faulted");
        }
        self.engine.forklifts.fault_until_tick[i] = until;
        self.engine.forklifts.status_flags[i] |= status_flags::FAULTED;
        self.traffic.stop_waiting(agent);
        self.hold_until_s[i] = 0.0;
        self.engine.traces.push(DecisionTrace::simple(
            tick,
            agent,
            DecisionLayer::Physics,
            TraceSeverity::Info,
            reason::FAULT_STARTED,
            duration_ticks,
        ));
        Ok(())
    }

    pub fn can_seed_inventory(&self) -> bool {
        // Housekeeping (charging or parking) can start on the very first
        // tick. Only cargo work conflicts with seeding the inventory.
        self.engine.pallets.records.is_empty()
            && self.inbound_waiting() == 0
            && self.wms.waiting_for_vacancy.is_empty()
    }

    pub fn start_shift(&mut self, plan: crate::shift::ShiftPlan) -> Result<(), &'static str> {
        if self
            .shift
            .as_ref()
            .is_some_and(|s| !s.finished(self.engine.tick))
        {
            return Err("a shift is already running");
        }
        self.shift = Some(crate::shift::ShiftDriver::start(plan, self)?);
        Ok(())
    }

    pub fn stop_shift(&mut self) -> Result<(), &'static str> {
        let tick = self.engine.tick;
        match self.shift.as_mut() {
            Some(s) if !s.finished(tick) => {
                s.end_tick = tick;
                s.stopped = true;
                Ok(())
            }
            _ => Err("no shift is running"),
        }
    }

    pub fn place_obstacle(
        &mut self,
        center: Vec2,
        size: Vec2,
        yaw: f32,
        duration_ticks: Option<u32>,
    ) -> Result<u32, &'static str> {
        let until_tick = check_obstacle_input(center, size, yaw, duration_ticks, self.engine.tick)?;
        if self.engine.obstacles.len() >= MAX_OBSTACLES {
            return Err("too many obstacles");
        }
        let body = Obb2::new(center, Vec2::new(size.x * 0.5, size.y * 0.5), yaw);
        let world = &self.engine.world;
        if !world.bounds.contains(center) || world.static_clearance_obb(body) <= 0.0 {
            return Err("obstacle overlaps a wall, pillar or the building edge");
        }
        let mut in_rack = false;
        world.bay_grid.query_aabb(body.aabb(), |b| {
            in_rack |= obb_separation(world.bays[b as usize].obb, body) <= 0.0;
        });
        if in_rack {
            return Err("obstacle overlaps a rack");
        }
        let on_pallet = (0..world.slots.len()).any(|s| {
            let slot = SlotId::new(s as u32);
            self.engine.slots.pallet_id[s].is_valid()
                && obb_separation(
                    body,
                    Obb2::new(
                        world.slots.position(slot),
                        Vec2::new(0.5 * world.slots.depth_m[s], 0.5 * world.slots.width_m[s]),
                        world.slots.pose(slot).yaw,
                    ),
                ) <= 0.0
        });
        if on_pallet {
            return Err("obstacle overlaps a stored pallet");
        }
        let reach = closure_reach(world, &self.engine.config);
        let forklifts = &self.engine.forklifts;
        let docking = (0..forklifts.len()).any(|i| {
            let slot = forklifts.target_slot[i];
            if forklifts.dock_phase[i] == DockPhase::Transit || !slot.is_valid() {
                return false;
            }
            let at = forklifts.pose(i).position();
            let approach =
                world.topology.nodes[world.slots.approach_node[slot.index()].index()].pos;
            !corridor_clear(&[body], world.slots.position(slot), at, reach)
                || !corridor_clear(&[body], at, approach, reach)
        });
        if docking {
            return Err("obstacle blocks a docking forklift");
        }
        for i in 0..forklifts.len() {
            let spec = &world.vehicles[forklifts.archetype_idx[i] as usize];
            let pose = forklifts.pose(i);
            let carried = self
                .engine
                .pallets
                .get(forklifts.carried_pallet[i])
                .map(|r| &world.pallets[r.archetype_idx as usize]);
            let front = crate::collision::forklift_front_obb(spec, pose, carried);
            let margin = self.engine.config.shield.static_margin_m;
            if obb_separation(body, spec.chassis_obb(pose)) < margin
                || obb_separation(body, front) < margin
            {
                return Err("obstacle is too close to a forklift");
            }
        }
        let id = self.next_obstacle_id;
        self.next_obstacle_id += 1;
        let mut obstacles = self.engine.obstacles.clone();
        obstacles.push(Obstacle {
            id,
            body,
            until_tick,
        });
        self.engine.set_obstacles(obstacles);
        self.refresh_blocked_edges();
        Ok(id)
    }

    pub fn clear_obstacle(&mut self, id: u32) -> Result<(), &'static str> {
        let before = self.engine.obstacles.len();
        let kept: Vec<_> = self
            .engine
            .obstacles
            .iter()
            .copied()
            .filter(|o| o.id != id)
            .collect();
        if kept.len() == before {
            return Err("unknown obstacle");
        }
        self.engine.set_obstacles(kept);
        self.refresh_blocked_edges();
        Ok(())
    }

    fn expire_obstacles(&mut self) {
        let tick = self.engine.tick;
        if !self
            .engine
            .obstacles
            .iter()
            .any(|o| o.until_tick.is_some_and(|t| t <= tick))
        {
            return;
        }
        let kept = self
            .engine
            .obstacles
            .iter()
            .copied()
            .filter(|o| o.until_tick.is_none_or(|t| t > tick))
            .collect();
        self.engine.set_obstacles(kept);
        self.refresh_blocked_edges();
    }

    fn refresh_blocked_edges(&mut self) {
        let world = &self.engine.world;
        let reach = closure_reach(world, &self.engine.config);
        let nodes = &world.topology.nodes;
        for edge in &world.topology.edges {
            let a = nodes[edge.from.index()].pos;
            let b = nodes[edge.to.index()].pos;
            let blocked = !corridor_clear(&self.engine.obstacle_bodies, a, b, reach);
            self.traffic.set_edge_blocked(edge.id, blocked);
        }
        for i in 0..self.traffic.routes.len() {
            self.traffic
                .hold_before_blocked(&self.engine.world.topology, ForkliftId::new(i as u32));
        }
    }

    fn goal_check(&mut self, i: usize) -> GoalCheck<'_> {
        GoalCheck {
            world: &self.engine.world,
            bodies: &self.engine.obstacle_bodies,
            traffic: &self.traffic,
            reach: &mut self.reach,
            reach_m: closure_reach(&self.engine.world, &self.engine.config),
            pos: self.engine.forklifts.pose(i).position(),
            nearest: None,
        }
    }

    fn resolve_cut_off_task(&mut self, i: usize) {
        let fid = ForkliftId::new(i as u32);
        let tid = self.wms.active_task_by_forklift[i];
        let Some(task) = self.wms.tasks.get(tid.index()).copied() else {
            return;
        };
        let world = self.engine.world.clone();
        let (layer, code, chosen) = match (task.kind, task.status) {
            (TaskKind::Charge | TaskKind::EvacuateToParking, TaskStatus::Assigned) => {
                let (node, pose) = if task.kind == TaskKind::Charge {
                    let ch = &world.chargers[task.charger_id.index()];
                    (ch.approach_node, ch.pose)
                } else {
                    let pb = &world.parking_bays[task.parking_bay_id.index()];
                    (pb.approach_node, pb.pose)
                };
                if self.goal_check(i).open(node, pose.position())
                    || self.wms.cancel_trip(fid).is_none()
                {
                    return;
                }
                self.engine.forklifts.status_flags[i] &= !status_flags::EVACUATING;
                (DecisionLayer::WmsDispatch, reason::TRIP_CANCELLED, tid.0)
            }
            (TaskKind::Putaway | TaskKind::Retrieve | TaskKind::Relocate, TaskStatus::Assigned) => {
                if self.goal_check(i).slot_open(task.source_slot)
                    || self.wms.unassign_task(fid).is_none()
                {
                    return;
                }
                self.engine.forklifts.target_slot[i] = SlotId::INVALID;
                (DecisionLayer::WmsDispatch, reason::TASK_RELEASED, tid.0)
            }
            (TaskKind::Putaway, TaskStatus::InTransitLoaded) => {
                if self.goal_check(i).slot_open(task.target_slot) {
                    return;
                }
                let spec = &world.vehicles[self.engine.forklifts.archetype_idx[i] as usize];
                let pos = self.engine.forklifts.pose(i).position();
                let mut check = GoalCheck {
                    world: &world,
                    bodies: &self.engine.obstacle_bodies,
                    traffic: &self.traffic,
                    reach: &mut self.reach,
                    reach_m: closure_reach(&world, &self.engine.config),
                    pos,
                    nearest: None,
                };
                let Some(chosen) = self.wms.retarget_putaway(
                    &world,
                    &mut self.engine.slots,
                    &self.engine.pallets,
                    self.slotter.as_ref(),
                    &self.traffic.aisle_congestion,
                    tid,
                    spec,
                    pos,
                    &mut |sid| check.slot_open(sid),
                    &mut self.slot_scratch,
                ) else {
                    return;
                };
                self.engine.forklifts.target_slot[i] = chosen;
                (
                    DecisionLayer::WmsSlotting,
                    reason::SLOT_RETARGETED,
                    chosen.0,
                )
            }
            _ => return,
        };
        self.release_route_keep_footprint(i);
        self.engine.traces.push(DecisionTrace::simple(
            self.engine.tick,
            fid,
            layer,
            TraceSeverity::Yield,
            code,
            chosen,
        ));
    }

    fn crosses_blocked_edge(&self, i: usize) -> bool {
        self.traffic.routes[i].as_ref().is_some_and(|r| {
            r.edges[r.cursor.min(r.edges.len())..]
                .iter()
                .any(|e| self.traffic.edge_blocked[e.index()])
        })
    }

    pub fn repair_forklift(&mut self, agent: ForkliftId) -> Result<(), &'static str> {
        let i = agent.index();
        if i >= self.engine.forklifts.len() {
            return Err("unknown forklift");
        }
        if !self.engine.forklifts.is_faulted(i, self.engine.tick) {
            return Err("forklift is not faulted");
        }
        self.engine.clear_fault(agent, self.engine.tick);
        Ok(())
    }

    pub fn submit_command(&mut self, cmd: &WmsCommand) -> CommandAck {
        let ack = self.wms.submit_command(
            &self.engine.world,
            &mut self.engine.slots,
            &mut self.engine.pallets,
            self.slotter.as_ref(),
            &self.traffic.aisle_congestion,
            cmd,
            self.engine.tick,
            &mut self.slot_scratch,
        );
        if let CommandAck::Accepted(tid) = ack {
            self.register_shipment(tid);
        }
        ack
    }

    pub fn awaiting_shipment(&self) -> usize {
        self.awaiting_shipment
    }

    pub fn step(&mut self) {
        let tick = self.engine.tick;
        let now_s = tick as f32 * self.engine.config.dt;

        self.expire_obstacles();
        self.release_orders();
        if let Some(mut shift) = self.shift.take() {
            shift.step(self);
            self.shift = Some(shift);
        }
        if tick.is_multiple_of(20) {
            self.traffic.prune_expired(now_s);
            let reserved: Vec<_> = self
                .engine
                .world
                .parking_bays
                .iter()
                .filter(|pb| self.wms.parking_reserved_by[pb.id.index()].is_valid())
                .map(|pb| pb.approach_node)
                .collect();
            self.reroute_blocked_traffic(now_s, &reserved);
            let mut headway_links = Vec::new();
            for i in 0..self.engine.forklifts.len() {
                if !self.traffic.waiting_on[i].is_valid()
                    && self.diagnostics.agents[i].cause
                        == Some(crate::diagnostics::WaitCause::Headway)
                    && self.diagnostics.agents[i].current_wait_ticks >= 40
                    && let Some(blocker) = self.engine.stopped_by(i)
                {
                    self.traffic.waiting_on[i] = blocker;
                    headway_links.push(i);
                }
            }
            let before = self.traffic.reservations_yielded;
            let broken = self.traffic.break_deadlocks(&self.engine.world, &reserved);
            for i in headway_links {
                if !self.traffic.waiting_for_group[i].is_valid() {
                    self.traffic.waiting_on[i] = ForkliftId::INVALID;
                }
            }
            for &fid in &broken {
                self.evade(fid.index(), now_s, &reserved);
            }
            self.traffic
                .resume_after_evasion(&self.engine.world.topology, &broken);
            let revoked = broken.len() - (self.traffic.reservations_yielded - before) as usize;
            for (index, fid) in broken.into_iter().enumerate() {
                let (severity, reason) = if index < revoked {
                    (TraceSeverity::Deadlock, reason::TPG_DEADLOCK_BROKEN)
                } else {
                    (TraceSeverity::Yield, reason::RESERVATION_YIELDED)
                };
                self.engine.traces.push(DecisionTrace::simple(
                    tick,
                    fid,
                    DecisionLayer::CorridorTpg,
                    severity,
                    reason,
                    0,
                ));
            }
        }

        let waiting = self.wms.waiting_for_vacancy.len();
        for _ in 0..waiting {
            let command = self.wms.waiting_for_vacancy.pop_front().unwrap();
            if self.submit_command(&command) == CommandAck::RejectedUnavailable {
                self.wms.waiting_for_vacancy.push_back(command);
            }
        }
        self.admit_inbound();
        self.step_dispatch_and_routing(now_s);
        self.step_docking_transitions(now_s);
        self.ship_ready();
        self.compute_pilot_commands();
        self.engine.step_physics(&self.cmd_scratch);
        self.diagnostics
            .observe(&self.engine, &self.traffic, &self.wms);
    }

    fn reroute_blocked_traffic(&mut self, now_s: f32, reserved: &[NodeId]) {
        if !self.engine.obstacles.is_empty() {
            for i in 0..self.traffic.routes.len() {
                if self.crosses_blocked_edge(i)
                    && let Some((_, speed, _)) = self.task_goal(i)
                {
                    self.traffic.try_detour(
                        &self.engine.world.topology,
                        ForkliftId::new(i as u32),
                        now_s,
                        speed,
                    );
                }
                if self.engine.forklifts.dock_phase[i] == DockPhase::Transit
                    && self.engine.forklifts.status_flags[i] & status_flags::CHARGING == 0
                {
                    self.resolve_cut_off_task(i);
                }
                let fid = ForkliftId::new(i as u32);
                if self.crosses_blocked_edge(i)
                    && self.engine.forklifts.dock_phase[i] == DockPhase::Transit
                    && self.traffic.waiting_on.contains(&fid)
                {
                    self.release_route_keep_footprint(i);
                    self.evade(i, now_s, reserved);
                }
            }
        }
        for i in 0..self.traffic.waiting_on.len() {
            let blocker = self.traffic.waiting_on[i];
            if !blocker.is_valid() {
                continue;
            }
            let agent = ForkliftId::new(i as u32);
            let charging =
                self.engine.forklifts.status_flags[blocker.index()] & status_flags::CHARGING != 0;
            let wait_s =
                self.diagnostics.agents[i].current_wait_ticks as f32 * self.engine.config.dt;
            if (charging
                || (wait_s >= 5.0 && self.traffic.waiting_on[blocker.index()].is_valid())
                || self
                    .engine
                    .forklifts
                    .is_faulted(blocker.index(), self.engine.tick)
                || self.traffic.repeated_yield(agent)
                || self.traffic.repeated_yield(blocker))
                && let Some((_, speed, _)) = self.task_goal(i)
            {
                self.traffic
                    .try_detour(&self.engine.world.topology, agent, now_s, speed);
            }
        }
    }

    fn step_dispatch_and_routing(&mut self, now_s: f32) {
        let n = self.engine.forklifts.len();
        let tick = self.engine.tick;

        self.dispatch_access.clear();
        for id in &self.wms.active_task_by_forklift {
            if let Some(task) = self.wms.tasks.get(id.index()) {
                self.dispatch_access
                    .claim(&self.engine.world, &self.traffic, &self.engine.forklifts, task);
            }
        }

        let mut active_idle = Vec::new();
        let mut parked_idle = Vec::new();
        let mut preemptable = Vec::new();
        let mut active_cargo = 0usize;

        for i in 0..n {
            let fid = ForkliftId::new(i as u32);
            self.refresh_occupancy(i);
            if self.engine.forklifts.is_faulted(i, tick) {
                if self.engine.forklifts.v_rear[i] == 0.0 && self.traffic.routes[i].is_some() {
                    self.release_route_keep_footprint(i);
                }
                let remaining_s = self.engine.forklifts.fault_until_tick[i].saturating_sub(tick)
                    as f32
                    * self.engine.config.dt;
                if remaining_s > LONG_FAULT_S
                    && self.engine.forklifts.dock_phase[i] == DockPhase::Transit
                    && !self.engine.forklifts.carried_pallet[i].is_valid()
                    && let Some(released) = self.wms.unassign_task(fid)
                {
                    self.engine.forklifts.target_slot[i] = ovo_schema::ids::SlotId::INVALID;
                    self.engine.traces.push(DecisionTrace::simple(
                        tick,
                        fid,
                        DecisionLayer::WmsDispatch,
                        TraceSeverity::Yield,
                        reason::FAULT_HANDOFF,
                        released.0,
                    ));
                }
                continue;
            }
            if (self.engine.forklifts.status_flags[i] & status_flags::CHARGING) != 0 {
                let soc = self.engine.forklifts.soc(&self.engine.world, i);
                if soc >= self.wms.charge_release_soc {
                    self.engine.forklifts.status_flags[i] &= !status_flags::CHARGING;
                    self.engine.forklifts.connected_charger[i] = ChargerId::INVALID;
                    self.wms.complete_active_task(
                        &self.engine.world,
                        &mut self.engine.slots,
                        &mut self.engine.pallets,
                        fid,
                        tick,
                    );
                }
                continue;
            }

            let active_tid = self.wms.active_task_by_forklift[i];
            if !active_tid.is_valid() {
                if self.is_in_active_corridor(i) {
                    active_idle.push(i);
                } else {
                    parked_idle.push(i);
                }
                continue;
            }

            let task = self.wms.tasks[active_tid.index()];
            if matches!(
                task.kind,
                TaskKind::Putaway | TaskKind::Retrieve | TaskKind::Relocate
            ) {
                active_cargo += 1;
            }
            if task.kind == TaskKind::EvacuateToParking
                && task.status == TaskStatus::Assigned
                && self.engine.forklifts.dock_phase[i] == DockPhase::Transit
            {
                let pos = self.engine.forklifts.pose(i).position();
                let bay_pos = self.engine.world.parking_bays[task.parking_bay_id.index()]
                    .pose
                    .position();
                let near_node = self.traffic.routes[i]
                    .as_ref()
                    .and_then(|r| r.current_node())
                    .is_none_or(|nid| {
                        self.engine.world.topology.nodes[nid.index()]
                            .pos
                            .distance_sq(pos)
                            < 1.0
                    });
                if near_node
                    && self.engine.forklifts.v_rear[i].abs() < 0.35
                    && pos.distance_sq(bay_pos) > 2.5 * 2.5
                {
                    preemptable.push(i);
                }
            }

            if self.engine.forklifts.dock_phase[i] == DockPhase::Transit
                && self.traffic.routes[i].is_none()
                && tick.is_multiple_of(20)
                && now_s >= self.hold_until_s[i]
            {
                if let Some((goal, speed, dwell)) = self.task_goal(i) {
                    self.plan_route_for(i, goal, now_s, speed, dwell);
                }
            } else if self.engine.forklifts.dock_phase[i] == DockPhase::Transit
                && let Some(plan) = &self.traffic.routes[i]
            {
                if plan.is_finished()
                    && tick.is_multiple_of(20)
                    && now_s >= self.hold_until_s[i]
                    && self
                        .task_goal(i)
                        .is_some_and(|(goal, _, _)| plan.nodes.last() != Some(&goal))
                {
                    self.traffic.clear_agent_reservations(fid);
                    self.traffic.routes[i] = None;
                    continue;
                }
                if plan.needs_exit(&self.engine.world.topology) {
                    let mut p = self.traffic.routes[i].take().unwrap();
                    self.traffic
                        .extend_base_locks(&self.engine.world.topology, fid, &mut p);
                    self.traffic.routes[i] = Some(p);
                }
                let plan = self.traffic.routes[i].as_ref().unwrap();
                if let Some(next_node) = plan.next_base_node() {
                    let node = &self.engine.world.topology.nodes[next_node.index()];
                    let tolerance = if matches!(
                        node.kind,
                        NodeKind::ParkingApproach | NodeKind::ChargerApproach
                    ) {
                        PARKING_TOLERANCE_M
                    } else {
                        1.1
                    };
                    if self.engine.forklifts.pose(i).position().distance(node.pos) < tolerance {
                        self.traffic
                            .advance_cursor(&self.engine.world.topology, fid);
                    }
                }
            }
        }

        let mut sources = Vec::new();
        self.collect_available_sources(&mut sources);

        if !sources.is_empty() && active_idle.len() > 1 {
            let f = &self.engine.forklifts;
            active_idle.sort_by_cached_key(|&i| {
                let pos = f.pose(i).position();
                sources
                    .iter()
                    .map(|&s| s.distance_sq(pos).to_bits())
                    .min()
                    .unwrap_or(u32::MAX)
            });
        }
        for i in active_idle {
            if self.dispatch_forklift(i, now_s, false) {
                active_cargo += 1;
                self.collect_available_sources(&mut sources);
            }
        }

        if !sources.is_empty() && !preemptable.is_empty() {
            let f = &self.engine.forklifts;
            preemptable.sort_by_cached_key(|&i| {
                let pos = f.pose(i).position();
                sources
                    .iter()
                    .map(|&s| s.distance_sq(pos).to_bits())
                    .min()
                    .unwrap_or(u32::MAX)
            });
            for i in preemptable {
                if sources.is_empty() {
                    break;
                }
                if self.preempt_evacuation_for_task(i, now_s) {
                    active_cargo += 1;
                    self.collect_available_sources(&mut sources);
                }
            }
        }

        if !sources.is_empty() && !parked_idle.is_empty() {
            let mut tried = vec![false; parked_idle.len()];
            loop {
                if sources.is_empty() {
                    break;
                }
                let require_clear_exit = n > 4 && active_cargo > 0;
                let mut best: Option<(f32, usize)> = None;
                for (slot_idx, &i) in parked_idle.iter().enumerate() {
                    if tried[slot_idx] {
                        continue;
                    }
                    let soc = self.engine.forklifts.soc(&self.engine.world, i);
                    if soc <= self.wms.mandatory_charge_soc {
                        continue;
                    }
                    let pos = self.engine.forklifts.pose(i).position();
                    if require_clear_exit
                        && let Some(node) = self.engine.world.topology.nearest_node(pos)
                        && !self.traffic.parking_exit_clear(
                            &self.engine.world.topology,
                            ForkliftId::new(i as u32),
                            node,
                        )
                    {
                        continue;
                    }
                    let d2 = sources
                        .iter()
                        .map(|&s| s.distance_sq(pos))
                        .fold(f32::INFINITY, f32::min);
                    if best.is_none_or(|(bd2, _)| d2 < bd2) {
                        best = Some((d2, slot_idx));
                    }
                }
                let Some((_, slot_idx)) = best else {
                    break;
                };
                tried[slot_idx] = true;
                let i = parked_idle[slot_idx];
                if self.dispatch_forklift(i, now_s, true) {
                    active_cargo += 1;
                    self.collect_available_sources(&mut sources);
                }
            }
        }

        for i in parked_idle {
            if self.wms.active_task_by_forklift[i].is_valid() {
                continue;
            }
            let soc = self.engine.forklifts.soc(&self.engine.world, i);
            let mandatory = soc <= self.wms.mandatory_charge_soc;
            let opportunity = soc <= self.wms.opportunity_charge_soc
                && now_s >= self.next_opportunity_charge_s
                && sources.is_empty();
            if mandatory || opportunity {
                self.dispatch_forklift(i, now_s, false);
            }
        }
    }

    fn collect_available_sources(&self, out: &mut Vec<Vec2>) {
        out.clear();
        let world = &self.engine.world;
        for &id in &self.wms.pending_task_ids {
            let task = &self.wms.tasks[id.index()];
            if self.dispatch_access.available(world, &self.inbound, task) {
                out.push(world.slots.position(task.source_slot));
            }
        }
    }

    fn dispatch_forklift(&mut self, i: usize, now_s: f32, cargo_only: bool) -> bool {
        let fid = ForkliftId::new(i as u32);
        let tick = self.engine.tick;
        let pos = self.engine.forklifts.pose(i).position();
        let spec = &self.engine.world.vehicles[self.engine.forklifts.archetype_idx[i] as usize];
        let soc = self.engine.forklifts.soc(&self.engine.world, i);

        let mut check = GoalCheck {
            world: &self.engine.world,
            bodies: &self.engine.obstacle_bodies,
            traffic: &self.traffic,
            reach: &mut self.reach,
            reach_m: closure_reach(&self.engine.world, &self.engine.config),
            pos,
            nearest: None,
        };
        self.wms.build_dispatch_candidates_filtered(
            &self.engine.world,
            pos,
            spec,
            &self.engine.pallets,
            soc,
            tick,
            &self.traffic.aisle_congestion,
            |task| {
                self.dispatch_access
                    .available(&self.engine.world, &self.inbound, task)
            },
            32,
            &mut |goal, point| check.open(goal, point),
            &mut self.dispatch_scratch,
        );
        let has_cargo_candidate = self.dispatch_scratch.iter().any(|c| !c.is_charger);
        if soc > self.wms.mandatory_charge_soc
            && (cargo_only
                || has_cargo_candidate
                || now_s < self.next_opportunity_charge_s
                || self.wms.charger_reserved_by.len() > 2
                    && self
                        .wms
                        .charger_reserved_by
                        .iter()
                        .filter(|id| !id.is_valid())
                        .take(2)
                        .count()
                        < 2)
        {
            self.dispatch_scratch.retain(|c| !c.is_charger);
        }
        let dec = self.dispatcher.select_action(
            &self.engine.world,
            &self.wms,
            fid,
            soc,
            &self.dispatch_scratch,
        );

        match dec.action.checked(&self.dispatch_scratch) {
            DispatchAction::AssignTask(tid) => {
                if self.wms.assign_task(fid, tid, tick) {
                    let task = &self.wms.tasks[tid.index()];
                    self.dispatch_access
                        .claim(&self.engine.world, &self.traffic, &self.engine.forklifts, task);
                    let src = task.source_slot;
                    self.engine.forklifts.target_slot[i] = src;
                    self.engine.forklifts.dock_phase[i] = DockPhase::Transit;
                    let goal = self.engine.world.slots.approach_node[src.index()];
                    let dwell = calibrated_dock_time_s(
                        spec,
                        self.engine.world.slots.pos_z[src.index()],
                        0.0,
                    );
                    self.plan_route_for(i, goal, now_s, spec.max_speed_empty_mps, dwell);
                    self.engine.traces.push(DecisionTrace {
                        tick,
                        forklift_id: fid,
                        layer: DecisionLayer::WmsDispatch,
                        severity: TraceSeverity::Info,
                        reason_code: reason::DISPATCH_ASSIGNED,
                        chosen_id: tid.0,
                        candidate_count: dec.candidate_count,
                        candidates: dec.top_candidates,
                    });
                    return true;
                }
            }
            DispatchAction::AssignCharger(cid) => {
                if self.wms.assign_charger(fid, cid, tick).is_some() {
                    self.next_opportunity_charge_s = now_s
                        + self
                            .shift
                            .as_ref()
                            .filter(|s| !s.finished(tick))
                            .and_then(|s| s.plan.operations?.charge_interval_s)
                            .unwrap_or(self.wms.opportunity_interval_s);
                    let goal = self.engine.world.chargers[cid.index()].approach_node;
                    self.engine.forklifts.dock_phase[i] = DockPhase::Transit;
                    self.plan_route_for(i, goal, now_s, spec.max_speed_empty_mps, 2.0);
                    self.engine.traces.push(DecisionTrace {
                        tick,
                        forklift_id: fid,
                        layer: DecisionLayer::WmsDispatch,
                        severity: TraceSeverity::Info,
                        reason_code: reason::CHARGER_ASSIGNED,
                        chosen_id: cid.0,
                        candidate_count: dec.candidate_count,
                        candidates: dec.top_candidates,
                    });
                }
            }
            DispatchAction::EvacuateToParking => {
                if cargo_only {
                    return false;
                }
                let in_corridor = self.is_in_active_corridor(i);
                let mut check = GoalCheck {
                    world: &self.engine.world,
                    bodies: &self.engine.obstacle_bodies,
                    traffic: &self.traffic,
                    reach: &mut self.reach,
                    reach_m: closure_reach(&self.engine.world, &self.engine.config),
                    pos,
                    nearest: None,
                };
                if in_corridor
                    && let Some(tid) = self.wms.assign_available_parking(
                        &self.engine.world,
                        fid,
                        pos,
                        tick,
                        |pb| {
                            self.traffic.parking_available(
                                &self.engine.world.topology,
                                fid,
                                pb.approach_node,
                            ) && check.open(pb.approach_node, pb.pose.position())
                        },
                    )
                {
                    let pbid = self.wms.tasks[tid.index()].parking_bay_id;
                    let goal = self.engine.world.parking_bays[pbid.index()].approach_node;
                    self.engine.forklifts.dock_phase[i] = DockPhase::Transit;
                    self.engine.forklifts.status_flags[i] |= status_flags::EVACUATING;
                    self.plan_route_for(i, goal, now_s, spec.max_speed_empty_mps, 0.0);
                }
            }
            DispatchAction::Hold => {}
        }
        false
    }

    fn preempt_evacuation_for_task(&mut self, i: usize, now_s: f32) -> bool {
        let fid = ForkliftId::new(i as u32);
        let tick = self.engine.tick;
        let pos = self.engine.forklifts.pose(i).position();
        let spec = &self.engine.world.vehicles[self.engine.forklifts.archetype_idx[i] as usize];
        let soc = self.engine.forklifts.soc(&self.engine.world, i);
        if soc <= self.wms.mandatory_charge_soc {
            return false;
        }
        let mut check = GoalCheck {
            world: &self.engine.world,
            bodies: &self.engine.obstacle_bodies,
            traffic: &self.traffic,
            reach: &mut self.reach,
            reach_m: closure_reach(&self.engine.world, &self.engine.config),
            pos,
            nearest: None,
        };
        self.wms.build_dispatch_candidates_filtered(
            &self.engine.world,
            pos,
            spec,
            &self.engine.pallets,
            soc,
            tick,
            &self.traffic.aisle_congestion,
            |task| {
                self.dispatch_access
                    .available(&self.engine.world, &self.inbound, task)
            },
            32,
            &mut |goal, point| check.open(goal, point),
            &mut self.dispatch_scratch,
        );
        self.dispatch_scratch.retain(|c| !c.is_charger);
        if self.dispatch_scratch.is_empty() {
            return false;
        }
        let dec = self.dispatcher.select_action(
            &self.engine.world,
            &self.wms,
            fid,
            soc,
            &self.dispatch_scratch,
        );
        let DispatchAction::AssignTask(tid) = dec.action.checked(&self.dispatch_scratch) else {
            return false;
        };
        if !self
            .wms
            .tasks
            .get(tid.index())
            .is_some_and(|t| t.status == TaskStatus::Pending)
        {
            return false;
        }
        if self.wms.cancel_trip(fid).is_none() {
            return false;
        }
        self.engine.forklifts.status_flags[i] &= !status_flags::EVACUATING;
        self.release_route_keep_footprint(i);
        if !self.wms.assign_task(fid, tid, tick) {
            self.engine.forklifts.target_slot[i] = SlotId::INVALID;
            self.engine.forklifts.dock_phase[i] = DockPhase::Transit;
            return false;
        }
        let task = &self.wms.tasks[tid.index()];
        self.dispatch_access
            .claim(&self.engine.world, &self.traffic, &self.engine.forklifts, task);
        let src = task.source_slot;
        self.engine.forklifts.target_slot[i] = src;
        self.engine.forklifts.dock_phase[i] = DockPhase::Transit;
        let goal = self.engine.world.slots.approach_node[src.index()];
        let arch = self.engine.forklifts.archetype_idx[i] as usize;
        let max_speed = self.engine.world.vehicles[arch].max_speed_empty_mps;
        let dwell = calibrated_dock_time_s(
            &self.engine.world.vehicles[arch],
            self.engine.world.slots.pos_z[src.index()],
            0.0,
        );
        self.plan_route_for(i, goal, now_s, max_speed, dwell);
        self.engine.traces.push(DecisionTrace {
            tick,
            forklift_id: fid,
            layer: DecisionLayer::WmsDispatch,
            severity: TraceSeverity::Info,
            reason_code: reason::DISPATCH_ASSIGNED,
            chosen_id: tid.0,
            candidate_count: dec.candidate_count,
            candidates: dec.top_candidates,
        });
        true
    }

    fn step_docking_transitions(&mut self, now_s: f32) {
        let n = self.engine.forklifts.len();
        let tick = self.engine.tick;

        for i in 0..n {
            let tid = self.wms.active_task_by_forklift[i];
            if !tid.is_valid() || self.engine.forklifts.is_faulted(i, tick) {
                continue;
            }
            let fid = ForkliftId::new(i as u32);
            let task = self.wms.tasks[tid.index()];
            let spec = &self.engine.world.vehicles[self.engine.forklifts.archetype_idx[i] as usize];
            let pose = self.engine.forklifts.pose(i);

            let reached = |node| {
                self.traffic.routes[i]
                    .as_ref()
                    .is_some_and(|r| r.is_finished() && r.current_node() == Some(node))
            };
            if task.kind == TaskKind::Charge {
                let charger = &self.engine.world.chargers[task.charger_id.index()];
                if reached(charger.approach_node)
                    && pose.position().distance(charger.pose.position()) < PARKING_TOLERANCE_M
                {
                    self.engine.forklifts.status_flags[i] |= status_flags::CHARGING;
                    self.engine.forklifts.connected_charger[i] = charger.id;
                    self.release_route_keep_footprint(i);
                }
                continue;
            }

            if task.kind == TaskKind::EvacuateToParking {
                let bay = &self.engine.world.parking_bays[task.parking_bay_id.index()];
                if reached(bay.approach_node)
                    && pose.position().distance(bay.pose.position()) < PARKING_TOLERANCE_M
                {
                    self.engine.forklifts.status_flags[i] &= !status_flags::EVACUATING;
                    self.release_route_keep_footprint(i);
                    self.wms.complete_active_task(
                        &self.engine.world,
                        &mut self.engine.slots,
                        &mut self.engine.pallets,
                        fid,
                        tick,
                    );
                }
                continue;
            }

            let target_slot = match task.status {
                TaskStatus::Assigned | TaskStatus::PickingUp => task.source_slot,
                _ => task.target_slot,
            };
            let Some(record) = self.engine.pallets.get(task.pallet_id) else {
                continue;
            };
            let p_len = self.engine.world.pallets[record.archetype_idx as usize].length_m;
            let dock = ideal_dock_pose(&self.engine.world, spec, target_slot, p_len);
            let pre = pre_insertion_point(
                &self.engine.world,
                spec,
                target_slot,
                &self.engine.world.pallets[record.archetype_idx as usize],
            );
            let slot_z = self.engine.world.slots.pos_z[target_slot.index()];

            match self.engine.forklifts.dock_phase[i] {
                DockPhase::Transit => {
                    let approach = self.engine.world.slots.approach_node[target_slot.index()];
                    let approach_pos = self.engine.world.topology.nodes[approach.index()].pos;
                    if reached(approach) && pose.position().distance(approach_pos) < 2.2 {
                        self.engine.forklifts.dock_phase[i] = DockPhase::ApproachAlign;
                        self.engine.forklifts.target_slot[i] = target_slot;
                        if task.status == TaskStatus::Assigned {
                            self.wms.tasks[tid.index()].status = TaskStatus::PickingUp;
                        } else if task.status == TaskStatus::InTransitLoaded {
                            self.wms.tasks[tid.index()].status = TaskStatus::DroppingOff;
                        }
                    }
                }
                DockPhase::ApproachAlign => {
                    let near_pre = pose.position().distance(pre) < 0.35;
                    let yaw_limit = if self.engine.forklifts.carried_pallet[i].is_valid() {
                        let pallet = &self.engine.world.pallets[record.archetype_idx as usize];
                        let gap =
                            self.engine.world.slots.width_m[target_slot.index()] - pallet.width_m;
                        ((gap - self.engine.config.shield.docking_margin_m)
                            / (spec.front_overhang_m + p_len))
                            .clamp(0.01, 0.055)
                    } else {
                        0.055
                    };
                    let yaw_ok = angle_diff(dock.yaw, pose.yaw).abs() < yaw_limit;
                    let z_ok = (self.engine.forklifts.mast_h[i] - slot_z).abs() < 0.06;
                    if near_pre && yaw_ok && z_ok {
                        self.engine.forklifts.dock_phase[i] =
                            if self.engine.forklifts.carried_pallet[i].is_valid() {
                                DockPhase::DropPosition
                            } else {
                                DockPhase::InsertForks
                            };
                    }
                }
                DockPhase::InsertForks => {
                    if self.engine.try_pick_pallet(i, target_slot) == EngagementOutcome::Success {
                        if task.kind == TaskKind::Retrieve {
                            self.diagnostics.picks[target_slot.index()] += 1;
                            self.diagnostics.retrieval_count += 1;
                            self.diagnostics.retrieval_height_m += f64::from(slot_z);
                        }
                        self.wms
                            .slot_index
                            .mark_free(target_slot, Some(task.sku_id));
                        self.engine.forklifts.dock_phase[i] = DockPhase::LiftAndTilt;
                    }
                }
                DockPhase::LiftAndTilt => {
                    let target_h = transfer_height(
                        &self.engine.world,
                        spec,
                        target_slot,
                        &self.engine.world.pallets[record.archetype_idx as usize],
                        0.14,
                    );
                    if (self.engine.forklifts.mast_h[i] - target_h).abs() < 0.005 {
                        self.engine.forklifts.dock_phase[i] = DockPhase::ExtractReverse;
                    }
                }
                DockPhase::DropPosition => {
                    let err = dock.to_local(pose.position());
                    if err.x.abs() < 0.10 && err.y.abs() < 0.08 {
                        self.engine.forklifts.dock_phase[i] = DockPhase::DropLowerAndLevel;
                    }
                }
                DockPhase::DropLowerAndLevel => {
                    if self.engine.try_drop_pallet(i, target_slot) == EngagementOutcome::Success {
                        self.engine.forklifts.dock_phase[i] = DockPhase::RetractReverse;
                    }
                }
                DockPhase::RetractReverse | DockPhase::ExtractReverse => {
                    let travel = if self.engine.world.slots.aisle_id[target_slot.index()].is_valid()
                    {
                        let brake = crate::kinematics::stopping_distance_m(
                            spec,
                            self.engine.forklifts.v_rear[i],
                        );
                        (dock.position().distance(pre) - brake)
                            .max(p_len + self.engine.config.shield.docking_margin_m)
                    } else {
                        p_len + 0.35
                    };
                    if -dock.to_local(pose.position()).x >= travel {
                        self.engine.forklifts.dock_phase[i] = DockPhase::LowerToTravel;
                    }
                }
                DockPhase::LowerToTravel => {
                    if self.engine.forklifts.mast_h[i] <= 0.22 {
                        self.engine.forklifts.dock_phase[i] = DockPhase::Transit;
                        if self.engine.forklifts.carried_pallet[i].is_valid() {
                            self.wms.tasks[tid.index()].status = TaskStatus::InTransitLoaded;
                            let dst = task.target_slot;
                            self.engine.forklifts.target_slot[i] = dst;
                            let goal = self.engine.world.slots.approach_node[dst.index()];
                            let dwell = calibrated_dock_time_s(
                                spec,
                                self.engine.world.slots.pos_z[dst.index()],
                                record.mass_kg,
                            );
                            self.plan_route_for(i, goal, now_s, spec.max_speed_loaded_mps, dwell);
                        } else {
                            let finished = if task.kind == TaskKind::Retrieve {
                                self.handoff(fid)
                            } else {
                                self.wms.complete_active_task(
                                    &self.engine.world,
                                    &mut self.engine.slots,
                                    &mut self.engine.pallets,
                                    fid,
                                    tick,
                                )
                            };
                            if finished {
                                if task.kind == TaskKind::Putaway {
                                    self.finish_inbound(tid);
                                }
                                self.release_route_keep_footprint(i);
                            } else {
                                self.engine.forklifts.dock_phase[i] = DockPhase::LowerToTravel;
                            }
                        }
                    }
                }
            }
        }
    }

    fn compute_pilot_commands(&mut self) {
        let n = self.engine.forklifts.len();
        if self.cmd_scratch.len() != n {
            self.cmd_scratch.resize(n, ControlCmd::default());
        }
        let view = SimView {
            world: &self.engine.world,
            forklifts: &self.engine.forklifts,
            slots: &self.engine.slots,
            pallets: &self.engine.pallets,
            spatial: &self.engine.spatial,
            obstacles: &self.engine.obstacle_bodies,
        };
        let routes = &self.traffic.routes;
        let wms = &self.wms;
        let pilot = self.pilot.as_ref();
        let dt = self.engine.config.dt;
        let now_s = self.engine.tick as f32 * dt;

        let compute = |i: usize, cmd: &mut ControlCmd| {
            let tid = wms.active_task_by_forklift[i];
            let task = if tid.is_valid() {
                Some(&wms.tasks[tid.index()])
            } else {
                None
            };
            *cmd = pilot.compute_command(view, i, routes[i].as_ref(), task, dt);
            if task.is_some()
                && view.forklifts.dock_phase[i] == DockPhase::Transit
                && routes[i]
                    .as_ref()
                    .is_none_or(|r| r.needs_exit(&view.world.topology))
            {
                cmd.target_v_rear = 0.0;
                cmd.target_steer_rad = 0.0;
            }
        };

        if self.engine.config.parallel && n >= 64 {
            self.cmd_scratch
                .par_iter_mut()
                .with_min_len(32)
                .enumerate()
                .for_each(|(i, cmd)| compute(i, cmd));
        } else {
            for (i, cmd) in self.cmd_scratch.iter_mut().enumerate() {
                compute(i, cmd);
            }
        }
        for (i, recovery) in self.recovery.iter_mut().enumerate() {
            let Some(route) = routes[i].as_ref().filter(|r| {
                wms.active_task_by_forklift[i].is_valid()
                    && view.forklifts.dock_phase[i] == DockPhase::Transit
                    && view.forklifts.status_flags[i] & status_flags::CHARGING == 0
                    && !view.forklifts.is_faulted(i, self.engine.tick)
                    && self.engine.config.shield.enabled
                    && self.engine.stopped_by(i).is_none()
                    && !r.needs_exit(&view.world.topology)
                    && r.departure_times_s
                        .get(r.cursor)
                        .is_some_and(|&departure| departure <= now_s)
            }) else {
                recovery.clear();
                continue;
            };
            if recovery.guide(view, i, route, now_s, dt, &mut self.cmd_scratch[i]) {
                self.engine.traces.push(DecisionTrace::simple(
                    self.engine.tick,
                    ForkliftId::new(i as u32),
                    DecisionLayer::MotionPilot,
                    TraceSeverity::Info,
                    reason::LOCAL_RECOVERY,
                    route.edges[route.cursor].0,
                ));
            }
        }
    }

    fn plan_route_for(
        &mut self,
        agent_idx: usize,
        goal: NodeId,
        now_s: f32,
        speed_mps: f32,
        dwell_s: f32,
    ) {
        let pos = self.engine.forklifts.pose(agent_idx).position();
        let graph = &self.engine.world.topology;
        let Some(nearest) = graph.nearest_node(pos) else {
            return;
        };
        let start = self.traffic.route_start(graph, nearest, goal);
        let fid = ForkliftId::new(agent_idx as u32);
        let plan = self.traffic.plan_sipp_route(
            &self.engine.world,
            fid,
            start,
            goal,
            now_s,
            speed_mps,
            dwell_s,
        );
        self.traffic.routes[agent_idx] = plan;
    }

    fn task_goal(&self, i: usize) -> Option<(NodeId, f32, f32)> {
        let task = self
            .wms
            .tasks
            .get(self.wms.active_task_by_forklift[i].index())?;
        let world = &self.engine.world;
        let spec = &world.vehicles[self.engine.forklifts.archetype_idx[i] as usize];
        Some(match task.kind {
            TaskKind::Charge => (
                world.chargers[task.charger_id.index()].approach_node,
                spec.max_speed_empty_mps,
                2.0,
            ),
            TaskKind::EvacuateToParking => (
                world.parking_bays[task.parking_bay_id.index()].approach_node,
                spec.max_speed_empty_mps,
                0.0,
            ),
            _ => {
                let loaded = self.engine.forklifts.carried_pallet[i].is_valid();
                let slot = if loaded {
                    task.target_slot
                } else {
                    task.source_slot
                };
                let mass = if loaded {
                    self.engine.pallets.records[task.pallet_id.index()].mass_kg
                } else {
                    0.0
                };
                (
                    world.slots.approach_node[slot.index()],
                    if loaded {
                        spec.max_speed_loaded_mps
                    } else {
                        spec.max_speed_empty_mps
                    },
                    calibrated_dock_time_s(spec, world.slots.pos_z[slot.index()], mass),
                )
            }
        })
    }

    fn evade(&mut self, i: usize, now_s: f32, reserved: &[NodeId]) {
        if self.traffic.routes[i].is_some()
            || self.engine.forklifts.dock_phase[i] != DockPhase::Transit
            || !self.wms.active_task_by_forklift[i].is_valid()
        {
            return;
        }
        let fid = ForkliftId::new(i as u32);
        let origin = self.traffic.take_evade_origin(fid);
        let graph = &self.engine.world.topology;
        let Some(from) =
            origin.or_else(|| graph.nearest_node(self.engine.forklifts.pose(i).position()))
        else {
            return;
        };
        let loaded = self.engine.forklifts.carried_pallet[i].is_valid();
        let all_parking: Vec<NodeId>;
        let avoid = if loaded {
            all_parking = self
                .engine
                .world
                .parking_bays
                .iter()
                .map(|pb| pb.approach_node)
                .collect();
            all_parking.as_slice()
        } else {
            reserved
        };
        let Some(spot) = self.traffic.escape_node_avoiding(graph, fid, from, avoid) else {
            return;
        };
        let spec = &self.engine.world.vehicles[self.engine.forklifts.archetype_idx[i] as usize];
        let speed = if self.engine.forklifts.carried_pallet[i].is_valid() {
            spec.max_speed_loaded_mps
        } else {
            spec.max_speed_empty_mps
        };
        self.traffic.routes[i] = self
            .traffic
            .plan_unlocked_route(graph, fid, from, spot, now_s, speed, 0.0);
        if let Some(plan) = &self.traffic.routes[i] {
            self.hold_until_s[i] = now_s + plan.total_est_time_s + 6.0;
        }
    }

    fn release_route_keep_footprint(&mut self, agent_idx: usize) {
        self.traffic
            .clear_agent_reservations(ForkliftId::new(agent_idx as u32));
        self.traffic.routes[agent_idx] = None;
    }

    fn is_in_active_corridor(&self, agent_idx: usize) -> bool {
        let pos = self.engine.forklifts.pose(agent_idx).position();
        for pb in &self.engine.world.parking_bays {
            if pb.pose.position().distance_sq(pos) < 2.25 {
                return false;
            }
        }
        true
    }
}
