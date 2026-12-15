use crate::collision::SimView;
use crate::engine::{EngagementOutcome, SimConfig, SimEngine, ideal_dock_pose};
use crate::kinematics::ControlCmd;
use crate::pilot::{DeterministicPilot, transfer_height};
use crate::state::{DockPhase, status_flags};
use crate::surrogate::calibrated_dock_time_s;
use crate::trace::{DecisionLayer, DecisionTrace, TraceSeverity, reason};
use crate::traffic::TrafficCoordinator;
use crate::traits::{
    DispatchAction, DispatchCandidateFeatures, Dispatcher, MotionPilot, SlotCandidateFeatures,
    Slotter,
};
use crate::wms::{
    AbcCongestionSlotter, CommandAck, HeuristicDispatcher, TaskKind, TaskStatus, WmsState,
};
use ovo_schema::geom::{Vec2, angle_diff};
use ovo_schema::ids::{ForkliftId, NodeId};
use ovo_schema::spec::WmsCommand;
use ovo_schema::world::CompiledWorld;
use rayon::prelude::*;
use std::sync::Arc;

pub struct WarehouseSimulation {
    pub engine: SimEngine,
    pub wms: WmsState,
    pub traffic: TrafficCoordinator,
    pub dispatcher: Box<dyn Dispatcher>,
    pub slotter: Box<dyn Slotter>,
    pub pilot: Box<dyn MotionPilot>,
    cmd_scratch: Vec<ControlCmd>,
    slot_scratch: Vec<SlotCandidateFeatures>,
    dispatch_scratch: Vec<DispatchCandidateFeatures>,
}

impl WarehouseSimulation {
    pub fn new(world: Arc<CompiledWorld>, config: SimConfig) -> Self {
        let engine = SimEngine::new(world.clone(), config);
        let wms = WmsState::from_world(&world);
        let traffic = TrafficCoordinator::from_world(&world);
        let n = engine.forklifts.len();
        Self {
            engine,
            wms,
            traffic,
            dispatcher: Box::new(HeuristicDispatcher),
            slotter: Box::new(AbcCongestionSlotter),
            pilot: Box::new(DeterministicPilot),
            cmd_scratch: vec![ControlCmd::default(); n],
            slot_scratch: Vec::with_capacity(64),
            dispatch_scratch: Vec::with_capacity(64),
        }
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

    pub fn set_shield_enabled(&mut self, enabled: bool) {
        self.engine.config.shield.enabled = enabled;
    }

    pub fn submit_command(&mut self, cmd: &WmsCommand) -> CommandAck {
        self.wms.submit_command(
            &self.engine.world,
            &mut self.engine.slots,
            &mut self.engine.pallets,
            self.slotter.as_ref(),
            &self.traffic.aisle_congestion,
            cmd,
            self.engine.tick,
            &mut self.slot_scratch,
        )
    }

    pub fn step(&mut self) {
        let tick = self.engine.tick;
        let now_s = tick as f32 * self.engine.config.dt;

        if tick.is_multiple_of(20) {
            self.traffic.prune_expired(now_s);
            let broken = self.traffic.detect_and_break_deadlocks(&self.engine.world);
            for fid in broken {
                self.engine.traces.push(DecisionTrace::simple(
                    tick,
                    fid,
                    DecisionLayer::CorridorTpg,
                    TraceSeverity::Deadlock,
                    reason::TPG_DEADLOCK_BROKEN,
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
        self.step_dispatch_and_routing(now_s);
        self.step_docking_transitions(now_s);
        self.compute_pilot_commands();
        self.engine.step_physics(&self.cmd_scratch);
    }

    fn step_dispatch_and_routing(&mut self, now_s: f32) {
        let n = self.engine.forklifts.len();
        let tick = self.engine.tick;

        for i in 0..n {
            let fid = ForkliftId::new(i as u32);
            if (self.engine.forklifts.status_flags[i] & status_flags::CHARGING) != 0 {
                let soc = self.engine.forklifts.soc(&self.engine.world, i);
                if soc >= self.wms.charge_release_soc {
                    self.engine.forklifts.status_flags[i] &= !status_flags::CHARGING;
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
                let pos = self.engine.forklifts.pose(i).position();
                let spec =
                    &self.engine.world.vehicles[self.engine.forklifts.archetype_idx[i] as usize];
                let soc = self.engine.forklifts.soc(&self.engine.world, i);

                self.wms.build_dispatch_candidates(
                    &self.engine.world,
                    pos,
                    spec,
                    &self.engine.pallets,
                    soc,
                    tick,
                    &self.traffic.aisle_congestion,
                    32,
                    &mut self.dispatch_scratch,
                );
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
                            let src = self.wms.tasks[tid.index()].source_slot;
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
                        }
                    }
                    DispatchAction::AssignCharger(cid) => {
                        if self.wms.assign_charger(fid, cid, tick).is_some() {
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
                        if self.is_in_active_corridor(i)
                            && let Some(tid) = self.wms.assign_evacuate_to_parking(
                                &self.engine.world,
                                fid,
                                pos,
                                tick,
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
            } else if self.engine.forklifts.dock_phase[i] == DockPhase::Transit
                && self.traffic.routes[i].is_none()
                && tick.is_multiple_of(20)
            {
                let task = self.wms.tasks[active_tid.index()];
                let world = &self.engine.world;
                let spec = &world.vehicles[self.engine.forklifts.archetype_idx[i] as usize];
                let (goal, speed, dwell) = match task.kind {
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
                };
                self.plan_route_for(i, goal, now_s, speed, dwell);
            } else if self.engine.forklifts.dock_phase[i] == DockPhase::Transit
                && let Some(plan) = &self.traffic.routes[i]
            {
                if plan.base_len < plan.nodes.len() && plan.base_len <= plan.cursor + 2 {
                    let mut p = self.traffic.routes[i].take().unwrap();
                    self.traffic
                        .extend_base_locks(&self.engine.world.topology, fid, &mut p);
                    self.traffic.routes[i] = Some(p);
                }
                let plan = self.traffic.routes[i].as_ref().unwrap();
                if let Some(next_node) = plan.next_base_node() {
                    let p = self.engine.world.topology.nodes[next_node.index()].pos;
                    if now_s >= plan.departure_times_s[plan.cursor]
                        && self.engine.forklifts.pose(i).position().distance(p) < 1.1
                    {
                        self.traffic
                            .advance_cursor(&self.engine.world.topology, fid);
                    }
                }
            }
        }
    }

    fn step_docking_transitions(&mut self, now_s: f32) {
        let n = self.engine.forklifts.len();
        let tick = self.engine.tick;

        for i in 0..n {
            let tid = self.wms.active_task_by_forklift[i];
            if !tid.is_valid() {
                continue;
            }
            let fid = ForkliftId::new(i as u32);
            let task = self.wms.tasks[tid.index()];
            let spec = &self.engine.world.vehicles[self.engine.forklifts.archetype_idx[i] as usize];
            let pose = self.engine.forklifts.pose(i);

            if task.kind == TaskKind::Charge {
                let ch_pos = self.engine.world.chargers[task.charger_id.index()]
                    .pose
                    .position();
                if pose.position().distance(ch_pos) < 0.8 {
                    self.engine.forklifts.status_flags[i] |= status_flags::CHARGING;
                    self.traffic.clear_agent_reservations(fid);
                    self.traffic.routes[i] = None;
                }
                continue;
            }

            if task.kind == TaskKind::EvacuateToParking {
                let pb_pos = self.engine.world.parking_bays[task.parking_bay_id.index()]
                    .pose
                    .position();
                if pose.position().distance(pb_pos) < 0.8 {
                    self.engine.forklifts.status_flags[i] &= !status_flags::EVACUATING;
                    self.traffic.clear_agent_reservations(fid);
                    self.traffic.routes[i] = None;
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
            let pre = dock.to_world(Vec2::new(-(p_len + 0.45), 0.0));
            let slot_z = self.engine.world.slots.pos_z[target_slot.index()];

            match self.engine.forklifts.dock_phase[i] {
                DockPhase::Transit => {
                    let route_done = self.traffic.routes[i]
                        .as_ref()
                        .is_some_and(|r| r.is_finished());
                    let approach_pos = self.engine.world.topology.nodes
                        [self.engine.world.slots.approach_node[target_slot.index()].index()]
                    .pos;
                    if route_done && pose.position().distance(approach_pos) < 2.2 {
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
                DockPhase::ExtractReverse => {
                    if pose.position().distance(dock.position()) >= p_len + 0.35 {
                        self.engine.forklifts.dock_phase[i] = DockPhase::LowerToTravel;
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
                DockPhase::RetractReverse => {
                    if pose.position().distance(dock.position()) >= p_len + 0.35 {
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
                            if self.wms.complete_active_task(
                                &self.engine.world,
                                &mut self.engine.slots,
                                &mut self.engine.pallets,
                                fid,
                                tick,
                            ) {
                                self.traffic.clear_agent_reservations(fid);
                                self.traffic.routes[i] = None;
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
                && routes[i].as_ref().is_none_or(|r| {
                    (r.base_len < r.nodes.len() && r.base_len <= r.cursor + 2)
                        || r.departure_times_s
                            .get(r.cursor)
                            .is_some_and(|&t| now_s < t)
                })
            {
                cmd.target_v_rear = 0.0;
                cmd.target_steer_rad = 0.0;
                return;
            }
            if let Some(route) = &routes[i]
                && view.forklifts.dock_phase[i] == DockPhase::Transit
                && route.cursor > 0
                && !route.is_finished()
            {
                let spec = &view.world.vehicles[view.forklifts.archetype_idx[i] as usize];
                let pos = view.forklifts.pose(i).position();
                let radius = spec.max_bounding_radius_m(None);
                let stopping =
                    crate::kinematics::stopping_distance_m(spec, view.forklifts.v_rear[i]);
                let target = view.world.topology.nodes[route.nodes[route.cursor + 1].index()].pos;
                view.spatial
                    .query_radius(pos, 2.0 * radius + stopping + 1.0, |other| {
                        let j = other as usize;
                        if i == j {
                            return;
                        }
                        let Some(node) = routes[j].as_ref().and_then(|r| r.current_node()) else {
                            return;
                        };

                        let other_pos = view.forklifts.pose(j).position();
                        let junction = &view.world.topology.nodes[node.index()];
                        if junction.kind == ovo_schema::topology::NodeKind::HighwayJunction
                            && (other_pos - pos).dot(target - pos)
                                > 0.6 * pos.distance(other_pos) * pos.distance(target)
                            && pos.distance(other_pos) < 2.0 * radius + stopping + 0.5
                        {
                            cmd.target_v_rear = 0.0;
                        }
                    });
            }
            if let (Some(task), Some(route)) = (task, &routes[i])
                && route.cursor == 0
                && route.nodes.len() > 1
                && view.world.topology.nodes[route.nodes[0].index()].kind
                    == ovo_schema::topology::NodeKind::ParkingApproach
            {
                let exit = view.world.topology.nodes[route.nodes[1].index()].pos;
                let spec = &view.world.vehicles[view.forklifts.archetype_idx[i] as usize];
                let r = spec.max_bounding_radius_m(None);
                view.spatial.query_radius(exit, 2.0 * r + 0.5, |other| {
                    let j = other as usize;
                    if i == j {
                        return;
                    }
                    let Some(other_task) = wms.tasks.get(wms.active_task_by_forklift[j].index())
                    else {
                        return;
                    };
                    let pos = view.forklifts.pose(j).position();
                    if (other_task.started_tick, j) < (task.started_tick, i)
                        && pos.distance(exit) < 2.0 * r + 0.5
                    {
                        cmd.target_v_rear = 0.0;
                        cmd.target_steer_rad = 0.0;
                    }
                });
            }
        };

        if self.engine.config.parallel && n >= 16 {
            self.cmd_scratch
                .par_iter_mut()
                .enumerate()
                .for_each(|(i, cmd)| compute(i, cmd));
        } else {
            for (i, cmd) in self.cmd_scratch.iter_mut().enumerate() {
                compute(i, cmd);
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
        let Some(start) = self.engine.world.topology.nearest_node(pos) else {
            return;
        };
        let graph = &self.engine.world.topology;
        let goal_aisle = graph.nodes[goal.index()].aisle_id;
        let start = if goal_aisle.is_valid() && graph.nodes[start.index()].aisle_id != goal_aisle {
            let origin = graph.nodes[start.index()].pos;
            graph
                .nodes
                .iter()
                .find(|n| n.aisle_id == goal_aisle && n.pos.distance_sq(origin) < 1e-6)
                .map_or(start, |n| n.id)
        } else {
            start
        };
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
