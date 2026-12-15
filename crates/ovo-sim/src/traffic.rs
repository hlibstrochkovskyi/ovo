use ovo_schema::ids::{AisleId, ConflictGroupId, EdgeId, ForkliftId, NodeId};
use ovo_schema::topology::{EdgeKind, TopologyGraph};
use ovo_schema::world::CompiledWorld;
use smallvec::SmallVec;
use std::cmp::Ordering;
use std::collections::BinaryHeap;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum AisleEntryEnd {
    South = 0,
    North = 1,
}

#[derive(Clone, Copy, Debug)]
pub struct TimeInterval {
    pub start_s: f32,
    pub end_s: f32,
    pub holder: ForkliftId,
}

#[derive(Clone, Copy, Debug)]
pub struct AisleReservation {
    pub holder: ForkliftId,
    pub entry_end: AisleEntryEnd,
    pub bay_index: u16,
    pub start_s: f32,
    pub end_s: f32,
}

#[derive(Clone, Debug)]
pub struct RoutePlan {
    pub nodes: Vec<NodeId>,
    pub edges: Vec<EdgeId>,
    pub arrival_times_s: Vec<f32>,
    pub departure_times_s: Vec<f32>,
    pub base_len: usize,
    pub cursor: usize,
    pub target_dock_dwell_s: f32,
    pub total_est_time_s: f32,
}

impl RoutePlan {
    #[inline]
    pub fn is_finished(&self) -> bool {
        self.cursor + 1 >= self.nodes.len()
    }

    #[inline]
    pub fn current_node(&self) -> Option<NodeId> {
        self.nodes.get(self.cursor).copied()
    }

    #[inline]
    pub fn next_base_node(&self) -> Option<NodeId> {
        if self.cursor + 1 < self.base_len && self.cursor + 1 < self.nodes.len() {
            Some(self.nodes[self.cursor + 1])
        } else {
            None
        }
    }

    #[inline]
    pub fn base_end_node(&self) -> Option<NodeId> {
        let idx = self
            .base_len
            .saturating_sub(1)
            .min(self.nodes.len().saturating_sub(1));
        self.nodes.get(idx).copied()
    }
}

#[derive(Clone, Debug)]
pub struct SippScratch {
    stamp: u32,
    node_stamps: Vec<u32>,
    best_g: Vec<f32>,
    arrival: Vec<f32>,
    departure: Vec<f32>,
    came_from_node: Vec<NodeId>,
    came_from_edge: Vec<EdgeId>,
    heap: BinaryHeap<SippHeapNode>,
}

#[derive(Clone, Copy, Debug)]
struct SippHeapNode {
    f: f32,
    g: f32,
    node: NodeId,
}

impl PartialEq for SippHeapNode {
    fn eq(&self, other: &Self) -> bool {
        self.f.to_bits() == other.f.to_bits()
            && self.g.to_bits() == other.g.to_bits()
            && self.node == other.node
    }
}
impl Eq for SippHeapNode {}

impl Ord for SippHeapNode {
    fn cmp(&self, other: &Self) -> Ordering {
        other
            .f
            .total_cmp(&self.f)
            .then_with(|| other.g.total_cmp(&self.g))
            .then_with(|| other.node.0.cmp(&self.node.0))
    }
}

impl PartialOrd for SippHeapNode {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl SippScratch {
    pub fn new(node_count: usize) -> Self {
        Self {
            stamp: 1,
            node_stamps: vec![0; node_count],
            best_g: vec![f32::INFINITY; node_count],
            arrival: vec![0.0; node_count],
            departure: vec![0.0; node_count],
            came_from_node: vec![NodeId::INVALID; node_count],
            came_from_edge: vec![EdgeId::INVALID; node_count],
            heap: BinaryHeap::with_capacity(256),
        }
    }

    fn reset(&mut self) {
        self.stamp = self.stamp.wrapping_add(1);
        if self.stamp == 0 {
            self.node_stamps.fill(0);
            self.stamp = 1;
        }
        self.heap.clear();
    }
}

#[derive(Clone, Debug)]
pub struct TrafficCoordinator {
    pub group_reservations: Vec<SmallVec<[TimeInterval; 8]>>,
    pub group_active_lock: Vec<ForkliftId>,
    pub aisle_reservations: Vec<SmallVec<[AisleReservation; 8]>>,
    pub aisle_congestion: Vec<f32>,
    pub edge_blocked: Vec<bool>,
    pub routes: Vec<Option<RoutePlan>>,
    pub waiting_on: Vec<ForkliftId>,
    pub base_horizon_nodes: usize,
    pub deadlocks_broken: u64,
    agent_reserved_groups: Vec<SmallVec<[ConflictGroupId; 16]>>,
    agent_locked_groups: Vec<SmallVec<[ConflictGroupId; 8]>>,
    agent_reserved_aisles: Vec<SmallVec<[AisleId; 4]>>,
    scratch: SippScratch,
}

impl TrafficCoordinator {
    pub fn from_world(world: &CompiledWorld) -> Self {
        let cg_count = (world.topology.conflict_group_count as usize).max(
            world
                .topology
                .nodes
                .iter()
                .map(|n| n.conflict_group.index() + 1)
                .chain(
                    world
                        .topology
                        .edges
                        .iter()
                        .map(|e| e.conflict_group.index() + 1),
                )
                .max()
                .unwrap_or(1),
        );
        let n_agents = world.fleet_spawns.len();
        let n_aisles = world.topology.aisles.len();
        Self {
            group_reservations: vec![SmallVec::new(); cg_count],
            group_active_lock: vec![ForkliftId::INVALID; cg_count],
            aisle_reservations: vec![SmallVec::new(); n_aisles],
            aisle_congestion: vec![0.0; n_aisles],
            edge_blocked: vec![false; world.topology.edges.len()],
            routes: vec![None; n_agents],
            waiting_on: vec![ForkliftId::INVALID; n_agents],
            base_horizon_nodes: 4,
            deadlocks_broken: 0,
            agent_reserved_groups: vec![SmallVec::new(); n_agents],
            agent_locked_groups: vec![SmallVec::new(); n_agents],
            agent_reserved_aisles: vec![SmallVec::new(); n_agents],
            scratch: SippScratch::new(world.topology.nodes.len()),
        }
    }

    pub fn prune_expired(&mut self, now_s: f32) {
        for list in &mut self.group_reservations {
            list.retain(|iv| iv.end_s > now_s);
        }
        for (aid, list) in self.aisle_reservations.iter_mut().enumerate() {
            list.retain(|r| r.end_s > now_s);
            let mut active = 0.0f32;
            for r in list.iter() {
                if r.start_s <= now_s + 20.0 {
                    active += 1.0;
                }
            }
            self.aisle_congestion[aid] = (active / 3.0).min(1.0);
        }
    }

    pub fn clear_agent_reservations(&mut self, agent: ForkliftId) {
        let ai = agent.index();
        if ai < self.agent_reserved_groups.len() {
            for cg in self.agent_reserved_groups[ai].drain(..) {
                if cg.index() < self.group_reservations.len() {
                    self.group_reservations[cg.index()].retain(|iv| iv.holder != agent);
                }
            }
            for cg in self.agent_locked_groups[ai].drain(..) {
                if cg.index() < self.group_active_lock.len()
                    && self.group_active_lock[cg.index()] == agent
                {
                    self.group_active_lock[cg.index()] = ForkliftId::INVALID;
                }
            }
            for aid in self.agent_reserved_aisles[ai].drain(..) {
                if aid.index() < self.aisle_reservations.len() {
                    self.aisle_reservations[aid.index()].retain(|r| r.holder != agent);
                }
            }
        }
        if ai < self.waiting_on.len() {
            self.waiting_on[ai] = ForkliftId::INVALID;
        }
    }

    pub fn set_edge_blocked(&mut self, edge: EdgeId, blocked: bool) {
        if edge.index() < self.edge_blocked.len() {
            self.edge_blocked[edge.index()] = blocked;
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn plan_sipp_route(
        &mut self,
        world: &CompiledWorld,
        agent: ForkliftId,
        start: NodeId,
        goal: NodeId,
        start_time_s: f32,
        vehicle_speed_mps: f32,
        target_dock_dwell_s: f32,
    ) -> Option<RoutePlan> {
        let mut plan = self.reserve_route(
            world,
            agent,
            start,
            goal,
            start_time_s,
            vehicle_speed_mps,
            target_dock_dwell_s,
        )?;
        self.extend_base_locks(&world.topology, agent, &mut plan);
        Some(plan)
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn reserve_route(
        &mut self,
        world: &CompiledWorld,
        agent: ForkliftId,
        start: NodeId,
        goal: NodeId,
        start_time_s: f32,
        vehicle_speed_mps: f32,
        target_dock_dwell_s: f32,
    ) -> Option<RoutePlan> {
        let graph = &world.topology;
        self.clear_agent_reservations(agent);
        if agent.index() >= self.routes.len()
            || start.index() >= graph.nodes.len()
            || goal.index() >= graph.nodes.len()
        {
            return None;
        }
        if start == goal {
            return Some(RoutePlan {
                nodes: vec![start],
                edges: Vec::new(),
                arrival_times_s: vec![start_time_s],
                departure_times_s: Vec::new(),
                base_len: 1,
                cursor: 0,
                target_dock_dwell_s,
                total_est_time_s: target_dock_dwell_s,
            });
        }

        let start_aisle = graph.nodes[start.index()].aisle_id;
        let target_aisle = graph.nodes[goal.index()].aisle_id;
        let max_v = vehicle_speed_mps.max(0.5);
        self.scratch.reset();
        let stamp = self.scratch.stamp;

        let si = start.index();
        self.scratch.node_stamps[si] = stamp;
        self.scratch.best_g[si] = start_time_s;
        self.scratch.arrival[si] = start_time_s;
        self.scratch.came_from_node[si] = NodeId::INVALID;
        self.scratch.came_from_edge[si] = EdgeId::INVALID;
        let h0 = graph.heuristic_time_s(start, goal, max_v);
        self.scratch.heap.push(SippHeapNode {
            f: start_time_s + h0,
            g: start_time_s,
            node: start,
        });

        let mut found = false;
        while let Some(SippHeapNode { g, node: u, .. }) = self.scratch.heap.pop() {
            if u == goal {
                found = true;
                break;
            }
            if g > self.scratch.best_g[u.index()] + 1e-4 {
                continue;
            }
            for &eid in graph.outgoing(u) {
                if self.edge_blocked[eid.index()] {
                    continue;
                }
                let e = &graph.edges[eid.index()];
                if e.kind == EdgeKind::RackAisle
                    && e.aisle_id.is_valid()
                    && e.aisle_id != target_aisle
                    && e.aisle_id != start_aisle
                {
                    continue;
                }
                let v = e.to;
                let eff_speed = e.speed_limit_mps.min(max_v).max(0.4);
                let trav_s = e.length_m / eff_speed;

                let transit_pen = if e.kind == EdgeKind::RackAisle && e.aisle_id != target_aisle {
                    e.transit_penalty
                } else {
                    0.0
                };

                let cong_pen =
                    if e.aisle_id.is_valid() && e.aisle_id.index() < self.aisle_congestion.len() {
                        self.aisle_congestion[e.aisle_id.index()] * 4.0
                    } else {
                        0.0
                    };

                let ready = self.scratch.arrival[u.index()];
                let duration = trav_s + 0.5 + if v == goal { target_dock_dwell_s } else { 0.0 };
                let earliest_depart = if e.kind == EdgeKind::RackAisle && e.aisle_id.is_valid() {
                    self.earliest_aisle_safe_time(graph, e.aisle_id, u, v, agent, ready, duration)
                } else {
                    self.earliest_group_safe_time(e.conflict_group, agent, ready, duration)
                };

                let arrive_v = earliest_depart + trav_s;
                let score_v = arrive_v + (g - ready) + transit_pen + cong_pen;
                let vi = v.index();
                let prev_best = if self.scratch.node_stamps[vi] == stamp {
                    self.scratch.best_g[vi]
                } else {
                    f32::INFINITY
                };
                if score_v < prev_best {
                    self.scratch.node_stamps[vi] = stamp;
                    self.scratch.best_g[vi] = score_v;
                    self.scratch.arrival[vi] = arrive_v;
                    self.scratch.departure[vi] = earliest_depart;
                    self.scratch.came_from_node[vi] = u;
                    self.scratch.came_from_edge[vi] = eid;
                    let h = graph.heuristic_time_s(v, goal, max_v);
                    self.scratch.heap.push(SippHeapNode {
                        f: score_v + h,
                        g: score_v,
                        node: v,
                    });
                }
            }
        }

        if !found {
            return None;
        }

        let mut nodes = Vec::new();
        let mut edges = Vec::new();
        let mut cur = goal;
        while cur.is_valid() {
            nodes.push(cur);
            let pe = self.scratch.came_from_edge[cur.index()];
            let pn = self.scratch.came_from_node[cur.index()];
            if pe.is_valid() {
                edges.push(pe);
            }
            cur = pn;
        }
        nodes.reverse();
        edges.reverse();

        let arrival_times_s = nodes
            .iter()
            .map(|n| self.scratch.arrival[n.index()])
            .collect();
        let departure_times_s = nodes
            .iter()
            .skip(1)
            .map(|n| self.scratch.departure[n.index()])
            .collect();
        let total_est = self.scratch.arrival[goal.index()] - start_time_s + target_dock_dwell_s;
        let plan = RoutePlan {
            nodes,
            edges,
            arrival_times_s,
            departure_times_s,
            base_len: 1,
            cursor: 0,
            target_dock_dwell_s,
            total_est_time_s: total_est,
        };

        self.commit_route_reservations(graph, agent, &plan);
        Some(plan)
    }

    fn earliest_group_safe_time(
        &self,
        cg: ConflictGroupId,
        agent: ForkliftId,
        earliest: f32,
        duration: f32,
    ) -> f32 {
        if !cg.is_valid() || cg.index() >= self.group_reservations.len() {
            return earliest;
        }
        let mut t = earliest;
        let list = &self.group_reservations[cg.index()];
        for _ in 0..=list.len() {
            let mut shifted = false;
            for iv in list {
                if iv.holder == agent {
                    continue;
                }
                if t < iv.end_s && t + duration > iv.start_s {
                    t = iv.end_s + 0.1;
                    shifted = true;
                }
            }
            if !shifted {
                break;
            }
        }
        t
    }

    #[allow(clippy::too_many_arguments)]
    fn earliest_aisle_safe_time(
        &self,
        graph: &TopologyGraph,
        aisle_id: AisleId,
        from: NodeId,
        to: NodeId,
        agent: ForkliftId,
        earliest: f32,
        duration: f32,
    ) -> f32 {
        let meta = &graph.aisles[aisle_id.index()];
        let list = &self.aisle_reservations[aisle_id.index()];
        if list.is_empty() {
            return earliest;
        }
        let p_from = graph.nodes[from.index()].pos;
        let p_to = graph.nodes[to.index()].pos;
        let moving_north = (p_to - p_from).dot(meta.axis_dir) >= 0.0;
        let entry_end = if moving_north {
            AisleEntryEnd::South
        } else {
            AisleEntryEnd::North
        };
        let target_bay = graph.nodes[to.index()].bay_index;

        let mut t = earliest;
        for _ in 0..=list.len() {
            let mut shifted = false;
            for res in list {
                if res.holder == agent {
                    continue;
                }
                if t >= res.end_s || t + duration <= res.start_s {
                    continue;
                }
                let split_compatible = meta.is_open_both_ends
                    && res.entry_end != entry_end
                    && target_bay != u16::MAX
                    && res.bay_index != u16::MAX
                    && match (entry_end, res.entry_end) {
                        (AisleEntryEnd::South, AisleEntryEnd::North) => target_bay < res.bay_index,
                        (AisleEntryEnd::North, AisleEntryEnd::South) => target_bay > res.bay_index,
                        _ => false,
                    };
                if !split_compatible {
                    t = res.end_s + 0.25;
                    shifted = true;
                }
            }
            if !shifted {
                break;
            }
        }
        t
    }

    fn commit_route_reservations(
        &mut self,
        graph: &TopologyGraph,
        agent: ForkliftId,
        plan: &RoutePlan,
    ) {
        for (idx, &eid) in plan.edges.iter().enumerate() {
            let e = &graph.edges[eid.index()];
            let t0 = plan.departure_times_s[idx];
            let mut t1 = plan.arrival_times_s[idx + 1] + 0.5;
            if idx + 1 == plan.edges.len() {
                t1 += plan.target_dock_dwell_s;
            }
            if e.conflict_group.is_valid()
                && e.conflict_group.index() < self.group_reservations.len()
                && e.kind != EdgeKind::RackAisle
            {
                self.group_reservations[e.conflict_group.index()].push(TimeInterval {
                    start_s: t0,
                    end_s: t1,
                    holder: agent,
                });
                let ai = agent.index();
                if ai < self.agent_reserved_groups.len()
                    && !self.agent_reserved_groups[ai].contains(&e.conflict_group)
                {
                    self.agent_reserved_groups[ai].push(e.conflict_group);
                }
            }
            if e.kind == EdgeKind::RackAisle && e.aisle_id.is_valid() {
                let meta = &graph.aisles[e.aisle_id.index()];
                let p_from = graph.nodes[e.from.index()].pos;
                let p_to = graph.nodes[e.to.index()].pos;
                let entry_end = if (p_to - p_from).dot(meta.axis_dir) >= 0.0 {
                    AisleEntryEnd::South
                } else {
                    AisleEntryEnd::North
                };
                let bay_idx = graph.nodes[e.to.index()].bay_index;
                self.aisle_reservations[e.aisle_id.index()].push(AisleReservation {
                    holder: agent,
                    entry_end,
                    bay_index: bay_idx,
                    start_s: t0,
                    end_s: t1,
                });
                let ai = agent.index();
                if ai < self.agent_reserved_aisles.len()
                    && !self.agent_reserved_aisles[ai].contains(&e.aisle_id)
                {
                    self.agent_reserved_aisles[ai].push(e.aisle_id);
                }
            }
        }
    }

    pub fn extend_base_locks(
        &mut self,
        graph: &TopologyGraph,
        agent: ForkliftId,
        plan: &mut RoutePlan,
    ) {
        let max_base = (plan.cursor + 1 + self.base_horizon_nodes.max(2)).min(plan.nodes.len());
        if agent.index() < self.waiting_on.len() {
            self.waiting_on[agent.index()] = ForkliftId::INVALID;
        }
        while plan.base_len < max_base {
            let edge_idx = plan.base_len.saturating_sub(1);
            if edge_idx >= plan.edges.len() {
                plan.base_len += 1;
                continue;
            }
            let e = &graph.edges[plan.edges[edge_idx].index()];
            let cg = e.conflict_group;
            if cg.is_valid() && cg.index() < self.group_active_lock.len() {
                let holder = self.group_active_lock[cg.index()];
                if !holder.is_valid() || holder == agent {
                    self.group_active_lock[cg.index()] = agent;
                    let ai = agent.index();
                    if ai < self.agent_locked_groups.len()
                        && !self.agent_locked_groups[ai].contains(&cg)
                    {
                        self.agent_locked_groups[ai].push(cg);
                    }
                    plan.base_len += 1;
                } else {
                    if agent.index() < self.waiting_on.len() {
                        self.waiting_on[agent.index()] = holder;
                    }
                    break;
                }
            } else {
                plan.base_len += 1;
            }
        }
    }

    pub fn advance_cursor(&mut self, graph: &TopologyGraph, agent: ForkliftId) {
        let Some(mut plan) = self.routes[agent.index()].take() else {
            return;
        };
        if plan.next_base_node().is_some() {
            let passed_edge = &graph.edges[plan.edges[plan.cursor].index()];
            let cg = passed_edge.conflict_group;
            let still_needed = plan.edges
                [plan.cursor + 1..plan.base_len.saturating_sub(1).min(plan.edges.len())]
                .iter()
                .any(|&eid| graph.edges[eid.index()].conflict_group == cg);
            let docking = plan.cursor + 1 == plan.edges.len() && plan.target_dock_dwell_s > 0.0;
            if !still_needed
                && !docking
                && cg.is_valid()
                && cg.index() < self.group_active_lock.len()
                && self.group_active_lock[cg.index()] == agent
            {
                self.group_active_lock[cg.index()] = ForkliftId::INVALID;
            }
            plan.cursor += 1;
            self.extend_base_locks(graph, agent, &mut plan);
        }
        self.routes[agent.index()] = Some(plan);
    }

    pub fn detect_and_break_deadlocks(&mut self, world: &CompiledWorld) -> Vec<ForkliftId> {
        let n = self.waiting_on.len();
        let mut color = vec![0u8; n];
        let mut victims = Vec::new();

        for start in 0..n {
            if color[start] != 0 || !self.waiting_on[start].is_valid() {
                continue;
            }
            let mut path = SmallVec::<[usize; 16]>::new();
            let mut cur = start;
            while cur < n && color[cur] == 0 && self.waiting_on[cur].is_valid() {
                color[cur] = 1;
                path.push(cur);
                let next = self.waiting_on[cur].index();
                if next >= n {
                    break;
                }
                if color[next] == 1 {
                    let start_time = |idx: usize| {
                        self.routes[idx]
                            .as_ref()
                            .and_then(|route| route.arrival_times_s.first().copied())
                            .unwrap_or_default()
                    };
                    let cycle = path.iter().position(|&i| i == next).unwrap();
                    let victim = path[cycle..]
                        .iter()
                        .copied()
                        .max_by(|&a, &b| start_time(a).total_cmp(&start_time(b)))
                        .unwrap();
                    victims.push(ForkliftId::new(victim as u32));
                    break;
                }
                cur = next;
            }
            for idx in path {
                color[idx] = 2;
            }
        }

        for &v in &victims {
            self.clear_agent_reservations(v);
            self.routes[v.index()] = None;
            self.deadlocks_broken += 1;
        }

        if !victims.is_empty() {
            for i in 0..self.routes.len() {
                if let Some(mut plan) = self.routes[i].take() {
                    self.extend_base_locks(&world.topology, ForkliftId::new(i as u32), &mut plan);
                    self.routes[i] = Some(plan);
                }
            }
        }

        victims
    }
}
