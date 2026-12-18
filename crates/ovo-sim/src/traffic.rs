use ovo_schema::geom::{Obb2, Pose2D, Vec2};
use ovo_schema::ids::{AisleId, ConflictGroupId, EdgeId, ForkliftId, NodeId};
use ovo_schema::topology::{EdgeKind, GraphEdge, NodeKind, TopologyGraph};
use ovo_schema::world::CompiledWorld;
use rustc_hash::FxHashMap;
use smallvec::SmallVec;
use std::cmp::Ordering;
use std::collections::{BinaryHeap, HashMap};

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
    pub fn needs_exit(&self, graph: &TopologyGraph) -> bool {
        if self.base_len >= self.nodes.len() {
            return false;
        }
        if self.base_len <= self.cursor + 2 {
            return true;
        }
        if self.base_len > self.cursor + 3 {
            return false;
        }
        let entry = self.nodes[self.cursor + 1];
        let exit = self.nodes[self.cursor + 2];
        let node = &graph.nodes[entry.index()];
        let junction = node.kind == NodeKind::AisleGate || graph.outgoing(entry).len() > 2;
        junction && node.pos.distance_sq(graph.nodes[exit.index()].pos) < 3.0 * 3.0
    }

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

pub(crate) fn planner_allows(e: &GraphEdge, start_aisle: AisleId, target_aisle: AisleId) -> bool {
    e.kind != EdgeKind::RackAisle
        || !e.aisle_id.is_valid()
        || e.aisle_id == target_aisle
        || e.aisle_id == start_aisle
}

#[derive(Clone, Debug, Default)]
pub(crate) struct ReachCache {
    generation: u64,
    known: FxHashMap<(NodeId, NodeId), bool>,
    seen: Vec<bool>,
    stack: Vec<NodeId>,
}

impl ReachCache {
    pub(crate) fn reachable(
        &mut self,
        traffic: &TrafficCoordinator,
        graph: &TopologyGraph,
        start: NodeId,
        goal: NodeId,
    ) -> bool {
        if self.generation != traffic.blocked_generation || self.known.len() > 1 << 16 {
            self.generation = traffic.blocked_generation;
            self.known.clear();
        }
        if let Some(&known) = self.known.get(&(start, goal)) {
            return known;
        }
        let start_aisle = graph.nodes[start.index()].aisle_id;
        let goal_aisle = graph.nodes[goal.index()].aisle_id;
        self.seen.clear();
        self.seen.resize(graph.nodes.len(), false);
        self.stack.clear();
        self.stack.push(start);
        self.seen[start.index()] = true;
        let mut found = start == goal;
        while !found && let Some(u) = self.stack.pop() {
            for &eid in graph.outgoing(u) {
                let e = &graph.edges[eid.index()];
                if traffic.edge_blocked[eid.index()]
                    || self.seen[e.to.index()]
                    || !planner_allows(e, start_aisle, goal_aisle)
                {
                    continue;
                }
                if e.to == goal {
                    found = true;
                    break;
                }
                self.seen[e.to.index()] = true;
                self.stack.push(e.to);
            }
        }
        self.known.insert((start, goal), found);
        found
    }
}

#[derive(Clone, Copy, PartialEq)]
enum RouteAccess {
    Scheduled,
    Unlocked,
    Detour(Vec2),
}

const YIELD_LIMIT: u8 = 2;

#[derive(Clone, Debug)]
pub struct TrafficCoordinator {
    pub group_reservations: Vec<SmallVec<[TimeInterval; 8]>>,
    pub group_active_lock: Vec<ForkliftId>,
    pub aisle_reservations: Vec<SmallVec<[AisleReservation; 8]>>,
    pub aisle_congestion: Vec<f32>,
    pub edge_blocked: Vec<bool>,
    pub blocked_generation: u64,
    pub routes: Vec<Option<RoutePlan>>,
    pub waiting_on: Vec<ForkliftId>,
    pub waiting_for_group: Vec<ConflictGroupId>,
    pub base_horizon_nodes: usize,
    pub deadlocks_broken: u64,
    pub reservations_yielded: u64,
    pub group_conflicts: Vec<SmallVec<[ConflictGroupId; 6]>>,
    pub footprint_radius_m: f32,
    agent_reserved_groups: Vec<SmallVec<[ConflictGroupId; 16]>>,
    agent_locked_groups: Vec<SmallVec<[ConflictGroupId; 8]>>,
    agent_occupied: Vec<SmallVec<[ConflictGroupId; 8]>>,
    last_body: Vec<Option<[Obb2; 2]>>,
    agent_yields: Vec<u8>,
    evade_from: Vec<NodeId>,
    detour_max_eta: Vec<(NodeId, f32)>,
    resources: Vec<Resource>,
    resource_grid: HashMap<(i32, i32), Vec<u32>>,
    grid_cell_m: f32,
    agent_reserved_aisles: Vec<SmallVec<[AisleId; 4]>>,
    colocated: Vec<SmallVec<[NodeId; 2]>>,
    scratch: SippScratch,
    pub router: Option<crate::nn::NeuralRouter>,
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
        let footprint_radius_m = world
            .vehicles
            .iter()
            .flat_map(|v| {
                std::iter::once(v.max_bounding_radius_m(None)).chain(
                    world
                        .pallets
                        .iter()
                        .map(|p| v.max_bounding_radius_m(Some(p))),
                )
            })
            .fold(0.0, f32::max);
        let half_width = 0.5
            * world
                .vehicles
                .iter()
                .map(|v| v.chassis_width_m.max(v.counterweight_width_m))
                .chain(world.pallets.iter().map(|p| p.width_m))
                .fold(0.0, f32::max);
        let footprint = Footprint {
            radius_m: footprint_radius_m,
            lane_half_width_m: half_width + 0.15,
            rear_m: world
                .vehicles
                .iter()
                .map(|v| v.wheelbase_m + v.rear_overhang_m)
                .fold(0.0, f32::max),
            front_m: world
                .vehicles
                .iter()
                .map(|v| {
                    v.front_overhang_m
                        + world
                            .pallets
                            .iter()
                            .map(|p| p.length_m)
                            .fold(v.fork_length_m, f32::max)
                })
                .fold(0.0, f32::max),
            half_width_m: half_width,
            margin_m: 0.1,
        };
        let resources = build_resources(&world.topology, &footprint);
        let grid_cell_m = (2.0 * footprint.radius_m).max(1.0);
        let resource_grid = build_grid(&resources, grid_cell_m);
        Self {
            group_reservations: vec![SmallVec::new(); cg_count],
            group_active_lock: vec![ForkliftId::INVALID; cg_count],
            aisle_reservations: vec![SmallVec::new(); n_aisles],
            aisle_congestion: vec![0.0; n_aisles],
            edge_blocked: vec![false; world.topology.edges.len()],
            blocked_generation: 0,
            routes: vec![None; n_agents],
            waiting_on: vec![ForkliftId::INVALID; n_agents],
            waiting_for_group: vec![ConflictGroupId::INVALID; n_agents],
            base_horizon_nodes: 4,
            deadlocks_broken: 0,
            reservations_yielded: 0,
            group_conflicts: build_group_conflicts(
                &resources,
                &resource_grid,
                grid_cell_m,
                cg_count,
            ),
            footprint_radius_m,
            agent_reserved_groups: vec![SmallVec::new(); n_agents],
            agent_locked_groups: vec![SmallVec::new(); n_agents],
            agent_occupied: vec![SmallVec::new(); n_agents],
            last_body: vec![None; n_agents],
            agent_yields: vec![0; n_agents],
            evade_from: vec![NodeId::INVALID; n_agents],
            detour_max_eta: vec![(NodeId::INVALID, f32::INFINITY); n_agents],
            resources,
            resource_grid,
            grid_cell_m,
            agent_reserved_aisles: vec![SmallVec::new(); n_agents],
            colocated: colocated_nodes(&world.topology),
            scratch: SippScratch::new(world.topology.nodes.len()),
            router: None,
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
            let occupied = &self.agent_occupied[ai];
            let mut kept = SmallVec::new();
            for cg in self.agent_locked_groups[ai].drain(..) {
                if occupied.contains(&cg) {
                    kept.push(cg);
                } else if cg.index() < self.group_active_lock.len()
                    && self.group_active_lock[cg.index()] == agent
                {
                    self.group_active_lock[cg.index()] = ForkliftId::INVALID;
                }
            }
            self.agent_locked_groups[ai] = kept;
            for aid in self.agent_reserved_aisles[ai].drain(..) {
                if aid.index() < self.aisle_reservations.len() {
                    self.aisle_reservations[aid.index()].retain(|r| r.holder != agent);
                }
            }
        }
        self.stop_waiting(agent);
    }

    pub(crate) fn stop_waiting(&mut self, agent: ForkliftId) {
        if let Some(w) = self.waiting_on.get_mut(agent.index()) {
            *w = ForkliftId::INVALID;
        }
        if let Some(g) = self.waiting_for_group.get_mut(agent.index()) {
            *g = ConflictGroupId::INVALID;
        }
    }

    pub fn lock_blocker(
        &self,
        agent: ForkliftId,
        cg: ConflictGroupId,
    ) -> Option<(ForkliftId, ConflictGroupId)> {
        if !cg.is_valid() || cg.index() >= self.group_active_lock.len() {
            return None;
        }
        std::iter::once(cg)
            .chain(self.group_conflicts[cg.index()].iter().copied())
            .find_map(|g| {
                let holder = self.group_active_lock[g.index()];
                (holder.is_valid() && holder != agent).then_some((holder, g))
            })
    }

    fn take_lock(&mut self, agent: ForkliftId, cg: ConflictGroupId) {
        if !cg.is_valid() || cg.index() >= self.group_active_lock.len() {
            return;
        }
        self.group_active_lock[cg.index()] = agent;
        if let Some(held) = self.agent_locked_groups.get_mut(agent.index())
            && !held.contains(&cg)
        {
            held.push(cg);
        }
    }

    fn drop_lock(&mut self, agent: ForkliftId, cg: ConflictGroupId) {
        if cg.is_valid()
            && cg.index() < self.group_active_lock.len()
            && self.group_active_lock[cg.index()] == agent
        {
            self.group_active_lock[cg.index()] = ForkliftId::INVALID;
        }
        if let Some(held) = self.agent_locked_groups.get_mut(agent.index()) {
            held.retain(|g| *g != cg);
        }
    }

    pub fn hold_footprint(&mut self, graph: &TopologyGraph, agent: ForkliftId, node: NodeId) {
        let Some(n) = graph.nodes.get(node.index()) else {
            return;
        };
        if self.lock_blocker(agent, n.conflict_group).is_none() {
            self.take_lock(agent, n.conflict_group);
        }
    }

    pub fn update_occupancy(&mut self, graph: &TopologyGraph, agent: ForkliftId, body: &[Obb2]) {
        let ai = agent.index();
        if ai >= self.agent_occupied.len() || body.is_empty() {
            return;
        }
        let pair: Option<[Obb2; 2]> = body.try_into().ok();
        if pair.is_some() && pair == self.last_body[ai] {
            self.claim_occupied(agent);
            return;
        }
        self.last_body[ai] = pair;
        let now = self.overlapping_groups(body);
        let before = std::mem::replace(&mut self.agent_occupied[ai], now);
        for g in before {
            if self.agent_occupied[ai].contains(&g) {
                continue;
            }
            let in_window = self.routes[ai]
                .as_ref()
                .is_some_and(|plan| window_groups(graph, plan, usize::MAX).any(|w| w == g));
            if !in_window {
                self.drop_lock(agent, g);
            }
        }
        self.claim_occupied(agent);
    }

    fn claim_occupied(&mut self, agent: ForkliftId) {
        let ai = agent.index();
        for i in 0..self.agent_occupied[ai].len() {
            let group = self.agent_occupied[ai][i];
            if !self.group_active_lock[group.index()].is_valid() {
                self.take_lock(agent, group);
            }
        }
    }

    fn overlapping_groups(&self, body: &[Obb2]) -> SmallVec<[ConflictGroupId; 8]> {
        let mut lo = body[0].aabb().min;
        let mut hi = body[0].aabb().max;
        for b in &body[1..] {
            lo = lo.min(b.aabb().min);
            hi = hi.max(b.aabb().max);
        }
        let cell = self.grid_cell_m;
        let (x0, y0) = grid_key(lo, cell);
        let (x1, y1) = grid_key(hi, cell);
        let mut now: SmallVec<[ConflictGroupId; 8]> = SmallVec::new();
        let mut edges: SmallVec<[ConflictGroupId; 8]> = SmallVec::new();
        for x in x0..=x1 {
            for y in y0..=y1 {
                let Some(bucket) = self.resource_grid.get(&(x, y)) else {
                    continue;
                };
                for &ri in bucket {
                    let r = &self.resources[ri as usize];
                    let target = if r.ends[0] == r.ends[1] {
                        &mut now
                    } else {
                        &mut edges
                    };
                    if !target.contains(&r.group)
                        && body.iter().any(|b| r.shape.overlaps(Shape::Box(*b)))
                    {
                        target.push(r.group);
                    }
                }
            }
        }
        if now.is_empty() {
            now = edges;
        }
        now
    }

    pub fn occupied_groups(&self, agent: ForkliftId) -> &[ConflictGroupId] {
        self.agent_occupied
            .get(agent.index())
            .map_or(&[], |o| o.as_slice())
    }

    fn is_ahead_lock(&self, graph: &TopologyGraph, agent: usize, cg: ConflictGroupId) -> bool {
        let Some(plan) = self.routes.get(agent).and_then(|r| r.as_ref()) else {
            return false;
        };
        !self.agent_occupied[agent].contains(&cg)
            && window_groups(graph, plan, usize::MAX).any(|g| g == cg)
    }

    pub(crate) fn hold_before_blocked(&mut self, graph: &TopologyGraph, agent: ForkliftId) {
        let locked_blocked = self.routes[agent.index()].as_ref().is_some_and(|plan| {
            plan.edges[plan.cursor.min(plan.edges.len())..plan.base_len.saturating_sub(1)]
                .iter()
                .any(|e| self.edge_blocked[e.index()])
        });
        if !locked_blocked {
            return;
        }
        self.release_ahead(graph, agent);
        if let Some(mut plan) = self.routes[agent.index()].take() {
            self.extend_base_locks(graph, agent, &mut plan);
            self.routes[agent.index()] = Some(plan);
        }
    }

    fn release_ahead(&mut self, graph: &TopologyGraph, agent: ForkliftId) {
        let ai = agent.index();
        let Some(mut plan) = self.routes[ai].take() else {
            return;
        };
        let occupied = &self.agent_occupied[ai];
        let current_blocked = plan
            .edges
            .get(plan.cursor)
            .is_some_and(|e| self.edge_blocked[e.index()]);
        let next_occupied = !current_blocked
            && plan
                .nodes
                .get(plan.cursor + 1)
                .is_some_and(|n| occupied.contains(&graph.nodes[n.index()].conflict_group));
        let keep = (plan.cursor + 1 + usize::from(next_occupied)).min(plan.base_len);
        let ahead: SmallVec<[ConflictGroupId; 16]> = window_groups(graph, &plan, usize::MAX)
            .filter(|g| !occupied.contains(g))
            .collect();
        for g in ahead {
            self.drop_lock(agent, g);
        }
        plan.base_len = keep;
        self.routes[ai] = Some(plan);
        self.stop_waiting(agent);
    }

    pub(crate) fn parking_available(
        &self,
        graph: &TopologyGraph,
        agent: ForkliftId,
        node: NodeId,
    ) -> bool {
        self.lock_blocker(agent, graph.nodes[node.index()].conflict_group)
            .is_none()
            && !self
                .routes
                .iter()
                .flatten()
                .any(|r| r.nodes.last() == Some(&node))
    }

    fn escape_origin(
        &self,
        graph: &TopologyGraph,
        idx: usize,
        reserved: &[NodeId],
    ) -> Option<NodeId> {
        let route = self.routes[idx].as_ref()?;
        let agent = ForkliftId::new(idx as u32);
        let can_escape = |node| {
            self.escape_node_avoiding(graph, agent, node, reserved)
                .is_some()
        };
        let current = route.current_node()?;
        if can_escape(current) {
            return Some(current);
        }
        let previous = route.nodes[route.cursor.checked_sub(1)?];
        let group = graph.nodes[previous.index()].conflict_group;
        if !self.agent_occupied[idx].contains(&group)
            || self.group_active_lock[group.index()] != agent
        {
            return None;
        }
        let reversible = graph.outgoing(current).iter().any(|e| {
            let edge = &graph.edges[e.index()];
            edge.to == previous
                && !self.edge_blocked[e.index()]
                && self.lock_blocker(agent, edge.conflict_group).is_none()
        });
        (reversible && can_escape(previous)).then_some(previous)
    }

    // When the cycle has no exit, work back through the waiting trucks
    // until one can retreat. Each waiter has exactly one blocker, so the
    // branches cannot overlap once the cycle itself is excluded.
    fn queue_escape(
        &self,
        graph: &TopologyGraph,
        cycle: &[usize],
        reserved: &[NodeId],
    ) -> Option<(usize, NodeId)> {
        let mut queue = std::collections::VecDeque::from(cycle.to_vec());
        while let Some(blocker) = queue.pop_front() {
            for (i, holder) in self.waiting_on.iter().enumerate() {
                if holder.index() != blocker || cycle.contains(&i) {
                    continue;
                }
                if let Some(origin) = self.escape_origin(graph, i, reserved) {
                    return Some((i, origin));
                }
                queue.push_back(i);
            }
        }
        None
    }

    pub fn escape_node(
        &self,
        graph: &TopologyGraph,
        agent: ForkliftId,
        from: NodeId,
    ) -> Option<NodeId> {
        self.escape_node_avoiding(graph, agent, from, &[])
    }

    pub(crate) fn escape_node_avoiding(
        &self,
        graph: &TopologyGraph,
        agent: ForkliftId,
        from: NodeId,
        reserved: &[NodeId],
    ) -> Option<NodeId> {
        self.find_escape_node(graph, agent, from, reserved, false)
            .or_else(|| self.find_escape_node(graph, agent, from, reserved, true))
    }

    fn find_escape_node(
        &self,
        graph: &TopologyGraph,
        agent: ForkliftId,
        from: NodeId,
        reserved: &[NodeId],
        near_only: bool,
    ) -> Option<NodeId> {
        let mut busy = vec![false; self.group_active_lock.len()];
        let mut mark = |g: ConflictGroupId| {
            if g.is_valid() && g.index() < busy.len() {
                busy[g.index()] = true;
            }
        };
        for (j, route) in self.routes.iter().enumerate() {
            if j == agent.index() {
                continue;
            }
            if let Some(r) = route {
                let node_end = if near_only {
                    (r.base_len + 4).min(r.nodes.len())
                } else {
                    r.nodes.len()
                };
                let edge_end = node_end.saturating_sub(1).min(r.edges.len());
                for n in &r.nodes[r.cursor.min(node_end)..node_end] {
                    mark(graph.nodes[n.index()].conflict_group);
                }
                for e in &r.edges[r.cursor.min(edge_end)..edge_end] {
                    mark(graph.edges[e.index()].conflict_group);
                }
            }
        }
        let clear_of_paths = |g: ConflictGroupId| {
            g.is_valid()
                && g.index() < busy.len()
                && !busy[g.index()]
                && self.group_conflicts[g.index()]
                    .iter()
                    .all(|c| !busy[c.index()])
        };
        let mut seen = vec![false; graph.nodes.len()];
        let mut queue = std::collections::VecDeque::from([from]);
        seen[from.index()] = true;
        while let Some(u) = queue.pop_front() {
            let node = &graph.nodes[u.index()];
            if u != from
                && node.pos.distance(graph.nodes[from.index()].pos) > 2.0 * self.footprint_radius_m
                && (node.kind != NodeKind::ParkingApproach || !reserved.contains(&u))
                && clear_of_paths(node.conflict_group)
                && !node.aisle_id.is_valid()
                && node.kind != NodeKind::ChargerApproach
                && node.kind != NodeKind::DockApproach
            {
                return Some(u);
            }
            for &eid in graph.outgoing(u) {
                let e = &graph.edges[eid.index()];
                let v = e.to;
                if (e.kind == EdgeKind::RackAisle
                    && e.aisle_id.is_valid()
                    && e.aisle_id != graph.nodes[from.index()].aisle_id)
                    || seen[v.index()]
                    || self.edge_blocked[eid.index()]
                    || self.lock_blocker(agent, e.conflict_group).is_some()
                    || self
                        .lock_blocker(agent, graph.nodes[v.index()].conflict_group)
                        .is_some()
                {
                    continue;
                }
                seen[v.index()] = true;
                queue.push_back(v);
            }
        }
        None
    }

    pub(crate) fn route_start(
        &self,
        graph: &TopologyGraph,
        nearest: NodeId,
        goal: NodeId,
    ) -> NodeId {
        let goal_aisle = graph.nodes[goal.index()].aisle_id;
        if !goal_aisle.is_valid() || graph.nodes[nearest.index()].aisle_id == goal_aisle {
            return nearest;
        }
        self.colocated[nearest.index()]
            .iter()
            .copied()
            .find(|n| graph.nodes[n.index()].aisle_id == goal_aisle)
            .unwrap_or(nearest)
    }

    pub fn set_edge_blocked(&mut self, edge: EdgeId, blocked: bool) {
        if let Some(slot) = self.edge_blocked.get_mut(edge.index())
            && *slot != blocked
        {
            *slot = blocked;
            self.blocked_generation += 1;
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
        self.clear_agent_reservations(agent);
        if let Some(slot) = self.detour_max_eta.get_mut(agent.index()) {
            *slot = (NodeId::INVALID, f32::INFINITY);
        }
        let plan = self.find_route(
            &world.topology,
            agent,
            start,
            goal,
            start_time_s,
            vehicle_speed_mps,
            target_dock_dwell_s,
            RouteAccess::Scheduled,
        )?;
        self.commit_route_reservations(&world.topology, agent, &plan);
        Some(plan)
    }

    pub(crate) fn repeated_yield(&self, agent: ForkliftId) -> bool {
        self.agent_yields[agent.index()] >= YIELD_LIMIT
    }

    pub(crate) fn parking_exit_clear(
        &self,
        graph: &TopologyGraph,
        agent: ForkliftId,
        node: NodeId,
    ) -> bool {
        let edges = graph.outgoing(node);
        if edges.is_empty() {
            return true;
        }
        edges.iter().any(|&eid| {
            let e = &graph.edges[eid.index()];
            !self.edge_blocked[eid.index()]
                && self.lock_blocker(agent, e.conflict_group).is_none()
                && self
                    .lock_blocker(agent, graph.nodes[e.to.index()].conflict_group)
                    .is_none()
        })
    }

    pub(crate) fn try_detour(
        &mut self,
        graph: &TopologyGraph,
        agent: ForkliftId,
        now_s: f32,
        speed: f32,
    ) {
        let Some(route) = &self.routes[agent.index()] else {
            return;
        };
        let Some(start) = route.current_node() else {
            return;
        };
        let Some(&goal) = route.nodes.last() else {
            return;
        };
        let dwell = route.target_dock_dwell_s;
        let blocked = route.edges[route.cursor.min(route.edges.len())..]
            .iter()
            .any(|e| self.edge_blocked[e.index()]);
        let remaining_s = (route.arrival_times_s.last().copied().unwrap_or(now_s)
            - route.arrival_times_s[route.cursor])
            .max(0.0);
        let cur_edges: SmallVec<[EdgeId; 32]> = route.edges[route.cursor.min(route.edges.len())..]
            .iter()
            .copied()
            .collect();
        let (anchor_goal, anchor_eta) = self.detour_max_eta[agent.index()];
        let max_eta = if anchor_goal == goal && anchor_eta.is_finite() {
            anchor_eta
        } else {
            now_s + remaining_s + 25.0
        };
        let origin = graph.nodes[start.index()].pos;
        let candidate = self
            .find_route(
                graph,
                agent,
                start,
                goal,
                now_s,
                speed,
                dwell,
                RouteAccess::Detour(origin),
            )
            .or_else(|| {
                blocked
                    .then(|| {
                        self.find_route(
                            graph,
                            agent,
                            start,
                            goal,
                            now_s,
                            speed,
                            dwell,
                            RouteAccess::Scheduled,
                        )
                    })
                    .flatten()
            });
        if let Some(mut plan) = candidate {
            if !blocked && plan.edges.as_slice() == cur_edges.as_slice() {
                return;
            }
            let candidate_eta = plan
                .arrival_times_s
                .last()
                .copied()
                .unwrap_or(now_s + plan.total_est_time_s);
            if blocked || candidate_eta <= max_eta {
                self.detour_max_eta[agent.index()] = if blocked {
                    (NodeId::INVALID, f32::INFINITY)
                } else {
                    (goal, max_eta)
                };
                self.clear_agent_reservations(agent);
                self.commit_route_reservations(graph, agent, &plan);
                self.extend_base_locks(graph, agent, &mut plan);
                self.routes[agent.index()] = Some(plan);
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn plan_unlocked_route(
        &mut self,
        graph: &TopologyGraph,
        agent: ForkliftId,
        start: NodeId,
        goal: NodeId,
        now_s: f32,
        speed: f32,
        dwell: f32,
    ) -> Option<RoutePlan> {
        let mut plan = self.find_route(
            graph,
            agent,
            start,
            goal,
            now_s,
            speed,
            dwell,
            RouteAccess::Unlocked,
        )?;
        self.clear_agent_reservations(agent);
        if let Some(slot) = self.detour_max_eta.get_mut(agent.index()) {
            *slot = (NodeId::INVALID, f32::INFINITY);
        }
        self.commit_route_reservations(graph, agent, &plan);
        self.extend_base_locks(graph, agent, &mut plan);
        Some(plan)
    }

    #[allow(clippy::too_many_arguments)]
    fn find_route(
        &mut self,
        graph: &TopologyGraph,
        agent: ForkliftId,
        start: NodeId,
        goal: NodeId,
        start_time_s: f32,
        vehicle_speed_mps: f32,
        target_dock_dwell_s: f32,
        access: RouteAccess,
    ) -> Option<RoutePlan> {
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
                if !planner_allows(e, start_aisle, target_aisle) {
                    continue;
                }
                let v = e.to;
                let avoid_locked = match access {
                    RouteAccess::Unlocked => true,
                    RouteAccess::Detour(origin) => {
                        graph.nodes[v.index()].pos.distance_sq(origin) < 25.0 * 25.0
                    }
                    RouteAccess::Scheduled => false,
                };
                if avoid_locked
                    && (self.lock_blocker(agent, e.conflict_group).is_some()
                        || self
                            .lock_blocker(agent, graph.nodes[v.index()].conflict_group)
                            .is_some())
                {
                    continue;
                }
                let eff_speed = e.speed_limit_mps.min(max_v).max(0.4);
                let trav_s = e.length_m / eff_speed;

                let transit_pen = if e.kind == EdgeKind::RackAisle {
                    if e.aisle_id != target_aisle {
                        e.transit_penalty
                    } else {
                        0.0
                    }
                } else {
                    e.transit_penalty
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
                let pressure = if matches!(access, RouteAccess::Scheduled | RouteAccess::Detour(_))
                    && ready < start_time_s + 20.0
                {
                    self.lock_blocker(agent, e.conflict_group)
                        .or_else(|| self.lock_blocker(agent, graph.nodes[v.index()].conflict_group))
                        .map_or(0.0, |(holder, _)| {
                            if self.waiting_on[holder.index()].is_valid() {
                                8.0
                            } else {
                                2.0
                            }
                        })
                } else {
                    0.0
                };
                let neural_pen = if let Some(router) = &self.router {
                    let horizon_end = ready + 20.0;
                    let mut res_count = 0u32;
                    let v_cg = graph.nodes[v.index()].conflict_group;
                    let groups = if v_cg == e.conflict_group {
                        [e.conflict_group, ConflictGroupId::INVALID]
                    } else {
                        [e.conflict_group, v_cg]
                    };
                    for cg in groups {
                        if cg.is_valid() && cg.index() < self.group_reservations.len() {
                            for r in &self.group_reservations[cg.index()] {
                                if r.holder != agent && r.end_s > ready && r.start_s < horizon_end {
                                    res_count += 1;
                                }
                            }
                        }
                    }
                    if e.kind == EdgeKind::RackAisle
                        && e.aisle_id.is_valid()
                        && e.aisle_id.index() < self.aisle_reservations.len()
                    {
                        for r in &self.aisle_reservations[e.aisle_id.index()] {
                            if r.holder != agent && r.end_s > ready && r.start_s < horizon_end {
                                res_count += 1;
                            }
                        }
                    }
                    let lock_state = self
                        .lock_blocker(agent, e.conflict_group)
                        .or_else(|| self.lock_blocker(agent, graph.nodes[v.index()].conflict_group))
                        .map_or(0.0, |(holder, _)| {
                            if self.waiting_on[holder.index()].is_valid() {
                                1.0
                            } else {
                                0.5
                            }
                        });
                    let aisle_c =
                        if e.aisle_id.is_valid() && e.aisle_id.index() < self.aisle_congestion.len()
                        {
                            self.aisle_congestion[e.aisle_id.index()]
                        } else {
                            0.0
                        };
                    let feat = [
                        (e.length_m / 20.0).clamp(0.0, 2.0),
                        if e.kind == EdgeKind::Highway { 1.0 } else { 0.0 },
                        if e.kind == EdgeKind::RackAisle {
                            1.0
                        } else {
                            0.0
                        },
                        (graph.outgoing(v).len() as f32 / 4.0).clamp(0.0, 2.0),
                        aisle_c,
                        (res_count as f32 / 4.0).clamp(0.0, 3.0),
                        lock_state,
                        ((earliest_depart - ready) / 10.0).clamp(0.0, 3.0),
                    ];
                    router.edge_penalty(&feat)
                } else {
                    0.0
                };
                let score_v =
                    arrive_v + (g - ready) + transit_pen + cong_pen + pressure + neural_pen;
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
        Some(RoutePlan {
            nodes,
            edges,
            arrival_times_s,
            departure_times_s,
            base_len: 1,
            cursor: 0,
            target_dock_dwell_s,
            total_est_time_s: total_est,
        })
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
        let max_base = (plan.cursor + 1 + self.base_horizon_nodes.max(3)).min(plan.nodes.len());
        let prev_base = plan.base_len;
        let ai = agent.index();
        let prev_locked = if plan.cursor == 0 && prev_base == 1 {
            Some(self.agent_locked_groups[ai].clone())
        } else {
            None
        };
        let mut locked_dist = 0.0f32;
        for idx in plan.cursor..plan.base_len.saturating_sub(1).min(plan.edges.len()) {
            locked_dist += graph.edges[plan.edges[idx].index()].length_m;
        }
        self.stop_waiting(agent);
        while plan.base_len < max_base {
            if !plan.needs_exit(graph) && plan.base_len >= plan.cursor + 4 && locked_dist >= 14.0 {
                break;
            }
            if plan
                .edges
                .get(plan.base_len - 1)
                .is_some_and(|e| self.edge_blocked[e.index()])
            {
                break;
            }
            let edge_group = plan
                .edges
                .get(plan.base_len - 1)
                .map_or(ConflictGroupId::INVALID, |e| {
                    graph.edges[e.index()].conflict_group
                });
            let node_group = graph.nodes[plan.nodes[plan.base_len].index()].conflict_group;
            if let Some((holder, group)) = self
                .lock_blocker(agent, edge_group)
                .or_else(|| self.lock_blocker(agent, node_group))
            {
                if let Some(w) = self.waiting_on.get_mut(agent.index()) {
                    *w = holder;
                }
                if let Some(g) = self.waiting_for_group.get_mut(agent.index()) {
                    *g = group;
                }
                break;
            }
            self.take_lock(agent, edge_group);
            self.take_lock(agent, node_group);
            if let Some(&eid) = plan.edges.get(plan.base_len - 1) {
                locked_dist += graph.edges[eid.index()].length_m;
            }
            plan.base_len += 1;
        }
        if let Some(prev) = prev_locked
            && plan.base_len > 1
            && plan.needs_exit(graph)
        {
            for idx in 1..plan.base_len {
                let eg = graph.edges[plan.edges[idx - 1].index()].conflict_group;
                let ng = graph.nodes[plan.nodes[idx].index()].conflict_group;
                if !prev.contains(&eg) {
                    self.drop_lock(agent, eg);
                }
                if !prev.contains(&ng) {
                    self.drop_lock(agent, ng);
                }
            }
            plan.base_len = 1;
        }
        if !plan.needs_exit(graph) {
            self.stop_waiting(agent);
        }
    }

    pub fn take_evade_origin(&mut self, agent: ForkliftId) -> Option<NodeId> {
        let slot = self.evade_from.get_mut(agent.index())?;
        let node = std::mem::replace(slot, NodeId::INVALID);
        node.is_valid().then_some(node)
    }

    pub fn advance_cursor(&mut self, graph: &TopologyGraph, agent: ForkliftId) {
        let Some(mut plan) = self.routes[agent.index()].take() else {
            return;
        };
        if plan.next_base_node().is_some() {
            let c = plan.cursor;
            let behind = [
                graph.nodes[plan.nodes[c].index()].conflict_group,
                graph.edges[plan.edges[c].index()].conflict_group,
            ];
            plan.cursor += 1;
            for g in behind {
                if !self.agent_occupied[agent.index()].contains(&g)
                    && !window_groups(graph, &plan, usize::MAX).any(|w| w == g)
                {
                    self.drop_lock(agent, g);
                }
            }
            self.agent_yields[agent.index()] = 0;
            self.extend_base_locks(graph, agent, &mut plan);
        }
        self.routes[agent.index()] = Some(plan);
    }

    pub fn detect_and_break_deadlocks(&mut self, world: &CompiledWorld) -> Vec<ForkliftId> {
        let broken = self.break_deadlocks(world, &[]);
        self.resume_after_evasion(&world.topology, &broken);
        broken
    }

    pub(crate) fn break_deadlocks(
        &mut self,
        world: &CompiledWorld,
        reserved: &[NodeId],
    ) -> Vec<ForkliftId> {
        let n = self.waiting_on.len();
        let mut color = vec![0u8; n];
        let mut victims = Vec::new();
        let mut yielders = Vec::new();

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
                    let cycle = &path[path.iter().position(|&i| i == next).unwrap()..];
                    let ahead_holders: SmallVec<[usize; 8]> = cycle
                        .iter()
                        .filter_map(|&waiter| {
                            let holder = self.waiting_on[waiter].index();
                            let group = self
                                .waiting_for_group
                                .get(waiter)
                                .copied()
                                .unwrap_or(ConflictGroupId::INVALID);
                            self.is_ahead_lock(&world.topology, holder, group)
                                .then_some(holder)
                        })
                        .collect();
                    let newest = |set: &mut dyn Iterator<Item = usize>| {
                        set.max_by(|&a, &b| start_time(a).total_cmp(&start_time(b)))
                    };
                    let fresh_yielder = newest(
                        &mut ahead_holders
                            .iter()
                            .copied()
                            .filter(|&h| self.agent_yields[h] < YIELD_LIMIT),
                    );
                    if let Some(holder) = fresh_yielder {
                        yielders.push(ForkliftId::new(holder as u32));
                        break;
                    }
                    let in_aisle = |idx: usize| {
                        self.routes[idx]
                            .as_ref()
                            .and_then(|r| r.current_node())
                            .is_some_and(|n| world.topology.nodes[n.index()].aisle_id.is_valid())
                    };
                    let evader = cycle
                        .iter()
                        .copied()
                        .filter_map(|a| {
                            self.escape_origin(&world.topology, a, reserved)
                                .map(|origin| (a, origin))
                        })
                        .max_by(|&(a, _), &(b, _)| {
                            in_aisle(b)
                                .cmp(&in_aisle(a))
                                .then(start_time(a).total_cmp(&start_time(b)))
                        });
                    let evader =
                        evader.or_else(|| self.queue_escape(&world.topology, cycle, reserved));
                    let (victim, origin) = if let Some(escape) = evader {
                        escape
                    } else if let Some(holder) = newest(&mut ahead_holders.iter().copied()) {
                        yielders.push(ForkliftId::new(holder as u32));
                        break;
                    } else {
                        let v = newest(&mut cycle.iter().copied()).unwrap();
                        let from = self.routes[v].as_ref().and_then(RoutePlan::current_node);
                        (v, from.unwrap_or(NodeId::INVALID))
                    };
                    if let Some(slot) = self.evade_from.get_mut(victim) {
                        *slot = origin;
                    }
                    victims.push(ForkliftId::new(victim as u32));
                    break;
                }
                cur = next;
            }
            for idx in path {
                color[idx] = 2;
            }
        }

        self.reservations_yielded += yielders.len() as u64;
        for &v in &yielders {
            self.agent_yields[v.index()] = self.agent_yields[v.index()].saturating_add(1);
            self.release_ahead(&world.topology, v);
            self.deadlocks_broken += 1;
        }
        for &v in &victims {
            self.clear_agent_reservations(v);
            self.routes[v.index()] = None;
            if let Some(y) = self.agent_yields.get_mut(v.index()) {
                *y = 0;
            }
            self.deadlocks_broken += 1;
        }
        victims.extend_from_slice(&yielders);

        victims
    }

    pub(crate) fn resume_after_evasion(&mut self, graph: &TopologyGraph, broken: &[ForkliftId]) {
        if broken.is_empty() {
            return;
        }
        for i in 0..self.routes.len() {
            let agent = ForkliftId::new(i as u32);
            if !broken.contains(&agent)
                && let Some(mut plan) = self.routes[i].take()
            {
                self.extend_base_locks(graph, agent, &mut plan);
                self.routes[i] = Some(plan);
            }
        }
    }
}

fn window_groups<'a>(
    graph: &'a TopologyGraph,
    plan: &'a RoutePlan,
    ahead: usize,
) -> impl Iterator<Item = ConflictGroupId> + 'a {
    let end = plan
        .base_len
        .min(plan.nodes.len())
        .min(plan.cursor.saturating_add(ahead));
    let nodes = plan.nodes[plan.cursor.min(end)..end]
        .iter()
        .map(|n| graph.nodes[n.index()].conflict_group);
    let edge_end = end.saturating_sub(1).min(plan.edges.len());
    let edges = plan.edges[plan.cursor.min(edge_end)..edge_end]
        .iter()
        .map(|e| graph.edges[e.index()].conflict_group);
    nodes.chain(edges)
}

#[derive(Clone, Copy, Debug)]
pub struct Footprint {
    pub radius_m: f32,
    pub lane_half_width_m: f32,
    pub rear_m: f32,
    pub front_m: f32,
    pub half_width_m: f32,
    pub margin_m: f32,
}

#[derive(Clone, Copy, Debug)]
enum Shape {
    Disc(Vec2, f32),
    Box(Obb2),
}

impl Shape {
    fn overlaps(self, other: Shape) -> bool {
        match (self, other) {
            (Shape::Disc(a, r), Shape::Disc(b, q)) => a.distance(b) < r + q,
            (Shape::Disc(c, r), Shape::Box(b)) | (Shape::Box(b), Shape::Disc(c, r)) => {
                b.intersects_circle(c, r)
            }
            (Shape::Box(a), Shape::Box(b)) => a.intersects_obb(b),
        }
    }

    fn bounds(self) -> (Vec2, Vec2) {
        match self {
            Shape::Disc(c, r) => (c - Vec2::new(r, r), c + Vec2::new(r, r)),
            Shape::Box(b) => {
                let a = b.aabb();
                (a.min, a.max)
            }
        }
    }
}

fn node_turns(graph: &TopologyGraph, node: NodeId) -> bool {
    let pos = graph.nodes[node.index()].pos;
    let incoming = graph.incoming(node);
    let outgoing = graph.outgoing(node);
    let through = incoming.iter().any(|&i| {
        let from = graph.edges[i.index()].from;
        outgoing.iter().any(|&o| graph.edges[o.index()].to != from)
    });
    if !through {
        return true;
    }
    incoming.iter().any(|&i| {
        let from = graph.edges[i.index()].from;
        let din = (pos - graph.nodes[from.index()].pos).normalized();
        outgoing.iter().any(|&o| {
            let to = graph.edges[o.index()].to;
            to != from && din.dot((graph.nodes[to.index()].pos - pos).normalized()) < 0.9
        })
    })
}

fn node_shape(graph: &TopologyGraph, node: NodeId, fp: &Footprint) -> Shape {
    let n = &graph.nodes[node.index()];
    let parked = matches!(
        n.kind,
        NodeKind::ParkingApproach | NodeKind::ChargerApproach
    );
    if parked && n.has_yaw_hint {
        Shape::Box(Obb2::from_local_box(
            Pose2D::new(n.pos.x, n.pos.y, n.yaw_hint),
            -fp.rear_m - fp.margin_m,
            fp.front_m + fp.margin_m,
            -fp.half_width_m - fp.margin_m,
            fp.half_width_m + fp.margin_m,
        ))
    } else if matches!(n.kind, NodeKind::DockApproach | NodeKind::StagingApproach) {
        Shape::Disc(n.pos, fp.radius_m + fp.front_m + 0.5)
    } else if node_turns(graph, node) {
        Shape::Disc(n.pos, fp.radius_m)
    } else {
        Shape::Disc(n.pos, fp.lane_half_width_m)
    }
}

#[derive(Clone, Copy, Debug)]
struct Resource {
    group: ConflictGroupId,
    shape: Shape,
    ends: [NodeId; 2],
}

fn colocated_nodes(graph: &TopologyGraph) -> Vec<SmallVec<[NodeId; 2]>> {
    let key = |p: Vec2| ((p.x * 1000.0).round() as i64, (p.y * 1000.0).round() as i64);
    let mut by_pos: FxHashMap<(i64, i64), SmallVec<[NodeId; 2]>> = FxHashMap::default();
    for n in &graph.nodes {
        by_pos.entry(key(n.pos)).or_default().push(n.id);
    }
    graph
        .nodes
        .iter()
        .map(|n| {
            by_pos[&key(n.pos)]
                .iter()
                .copied()
                .filter(|&m| m != n.id)
                .collect()
        })
        .collect()
}

fn grid_key(p: Vec2, cell: f32) -> (i32, i32) {
    ((p.x / cell).floor() as i32, (p.y / cell).floor() as i32)
}

fn build_resources(graph: &TopologyGraph, fp: &Footprint) -> Vec<Resource> {
    let mut items = Vec::with_capacity(graph.nodes.len() + graph.edges.len());
    for n in graph.nodes.iter().filter(|n| n.conflict_group.is_valid()) {
        items.push(Resource {
            group: n.conflict_group,
            shape: node_shape(graph, n.id, fp),
            ends: [n.id, n.id],
        });
    }
    for e in graph.edges.iter().filter(|e| e.conflict_group.is_valid()) {
        if e.from.index() > e.to.index()
            && graph
                .outgoing(e.to)
                .iter()
                .any(|r| graph.edges[r.index()].to == e.from)
        {
            continue;
        }
        let a = graph.nodes[e.from.index()].pos;
        let b = graph.nodes[e.to.index()].pos;
        let d = b - a;
        items.push(Resource {
            group: e.conflict_group,
            shape: Shape::Box(Obb2::new(
                (a + b) * 0.5,
                Vec2::new(0.5 * d.norm(), fp.lane_half_width_m),
                d.y.atan2(d.x),
            )),
            ends: [e.from, e.to],
        });
    }
    items
}

fn build_grid(items: &[Resource], cell: f32) -> HashMap<(i32, i32), Vec<u32>> {
    let mut grid: HashMap<(i32, i32), Vec<u32>> = HashMap::new();
    for (i, r) in items.iter().enumerate() {
        let (lo, hi) = r.shape.bounds();
        let (x0, y0) = grid_key(lo, cell);
        let (x1, y1) = grid_key(hi, cell);
        for x in x0..=x1 {
            for y in y0..=y1 {
                grid.entry((x, y)).or_default().push(i as u32);
            }
        }
    }
    grid
}

fn build_group_conflicts(
    items: &[Resource],
    grid: &HashMap<(i32, i32), Vec<u32>>,
    cell: f32,
    group_count: usize,
) -> Vec<SmallVec<[ConflictGroupId; 6]>> {
    let mut conflicts = vec![SmallVec::<[ConflictGroupId; 6]>::new(); group_count];
    let mut seen = vec![u32::MAX; items.len()];
    for (i, r) in items.iter().enumerate() {
        let (lo, hi) = r.shape.bounds();
        let (x0, y0) = grid_key(lo, cell);
        let (x1, y1) = grid_key(hi, cell);
        for x in x0..=x1 {
            for y in y0..=y1 {
                let Some(bucket) = grid.get(&(x, y)) else {
                    continue;
                };
                for &j in bucket {
                    let j = j as usize;
                    if j <= i || seen[j] == i as u32 {
                        continue;
                    }
                    seen[j] = i as u32;
                    let o = &items[j];
                    let incident = r.ends.iter().any(|u| o.ends.contains(u));
                    if o.group == r.group || incident || !r.shape.overlaps(o.shape) {
                        continue;
                    }
                    let (g, h) = (r.group.index(), o.group.index());
                    if g < group_count && h < group_count {
                        if !conflicts[g].contains(&o.group) {
                            conflicts[g].push(o.group);
                        }
                        if !conflicts[h].contains(&r.group) {
                            conflicts[h].push(r.group);
                        }
                    }
                }
            }
        }
    }
    conflicts
}

#[cfg(test)]
mod tests {
    use super::*;
    use ovo_schema::compiler::compile_layout;
    use ovo_schema::generator::driving_school_spec;

    #[test]
    fn boxed_in_cycle_can_clear_space_from_the_back_of_the_queue() {
        use ovo_schema::generator::{MegaWarehouseConfig, mega_warehouse_spec};
        let spec = mega_warehouse_spec(&MegaWarehouseConfig::hub());
        let world = compile_layout(&spec).unwrap();
        let graph = &world.topology;
        let mut traffic = TrafficCoordinator::from_world(&world);
        // 0 and 1 wait on each other. 2 waits on 0, and only 3 can back out.
        for (i, blocker) in [1, 0, 0, 2].into_iter().enumerate() {
            let agent = ForkliftId::new(i as u32);
            let start = world.parking_bays[i].approach_node;
            traffic.routes[i] = traffic.plan_sipp_route(&world, agent, start, start, 0.0, 2.0, 0.0);
            traffic.waiting_on[i] = ForkliftId::new(blocker);
            if i < 3 {
                for &edge in graph.outgoing(start) {
                    traffic.set_edge_blocked(edge, true);
                }
            }
        }
        let last = ForkliftId::new(3);
        assert_eq!(traffic.break_deadlocks(&world, &[]), [last]);
        assert_eq!(
            traffic.take_evade_origin(last),
            Some(world.parking_bays[3].approach_node)
        );
        assert!(traffic.routes[..3].iter().all(Option::is_some));
    }

    #[test]
    fn retreat_needs_a_held_footprint_and_a_reversible_edge() {
        let mut layout = driving_school_spec(4.2);
        layout.fleet[0].count = 2;
        let world = compile_layout(&layout).unwrap();
        let graph = &world.topology;
        let mut traffic = TrafficCoordinator::from_world(&world);
        let agent = ForkliftId::new(0);
        let current = world.parking_bays[0].approach_node;
        let reverse = graph.outgoing(current)[0];
        let previous = graph.edges[reverse.index()].to;
        let group = graph.nodes[previous.index()].conflict_group;
        let neighbor = graph.nodes[world.chargers[0].approach_node.index()].conflict_group;
        traffic.routes[0] =
            traffic.plan_sipp_route(&world, agent, previous, current, 0.0, 2.0, 0.0);
        traffic.advance_cursor(graph, agent);
        traffic.group_conflicts[group.index()].push(neighbor);
        traffic.take_lock(ForkliftId::new(1), neighbor);
        assert!(traffic.escape_node(graph, agent, current).is_none());
        assert_eq!(traffic.escape_origin(graph, 0, &[]), None);
        traffic.agent_occupied[0].push(group);
        assert_eq!(traffic.escape_origin(graph, 0, &[]), None);
        traffic.take_lock(agent, group);
        assert_eq!(traffic.escape_origin(graph, 0, &[]), Some(previous));
        traffic.set_edge_blocked(reverse, true);
        assert_eq!(traffic.escape_origin(graph, 0, &[]), None);
    }

    #[test]
    fn unavailable_detour_preserves_the_original_locks_and_bookings() {
        let world = compile_layout(&driving_school_spec(4.2)).unwrap();
        let graph = &world.topology;
        let mut traffic = TrafficCoordinator::from_world(&world);
        let agent = ForkliftId::new(0);
        let start = world.parking_bays[0].approach_node;
        let goal = world.chargers[0].approach_node;
        let route = traffic
            .plan_sipp_route(&world, agent, start, goal, 0.0, 2.0, 3.0)
            .unwrap();
        let exit = route.edges[0];
        let group = graph.edges[exit.index()].conflict_group.index();
        let locks = traffic.group_active_lock.clone();
        let nodes = route.nodes.clone();
        let booking = traffic.group_reservations[group][0];
        traffic.routes[0] = Some(route);

        traffic.set_edge_blocked(exit, true);
        traffic.try_detour(graph, agent, 1.0, 2.0);
        assert_eq!(traffic.routes[0].as_ref().unwrap().nodes, nodes);
        assert_eq!(traffic.group_active_lock, locks);
        assert_eq!(traffic.group_active_lock[group], agent);
        let bookings = &traffic.group_reservations[group];
        assert_eq!(bookings.len(), 1);
        assert_eq!(bookings[0].holder, agent);
        assert_eq!(bookings[0].start_s, booking.start_s);
        assert_eq!(bookings[0].end_s, booking.end_s);
    }

    #[test]
    fn anchored_detour_cap_prevents_chained_eta_drift() {
        let world = compile_layout(&ovo_schema::generator::mega_warehouse_spec(
            &ovo_schema::generator::MegaWarehouseConfig::hub(),
        ))
        .unwrap();
        let graph = &world.topology;
        let mut traffic = TrafficCoordinator::from_world(&world);
        let agent = ForkliftId::new(0);
        let start = world.docks[0].approach_node;
        let goal = world
            .docks
            .iter()
            .find(|d| d.spec_id == "OUT-05")
            .unwrap()
            .approach_node;
        let route = traffic
            .plan_sipp_route(&world, agent, start, goal, 0.0, 3.0, 2.0)
            .unwrap();
        let orig_eta = *route.arrival_times_s.last().unwrap();
        let blocker_node = route.nodes[route.nodes.len() / 2];
        traffic.routes[0] = Some(route);
        traffic.hold_footprint(graph, ForkliftId::new(1), blocker_node);
        traffic.try_detour(graph, agent, 1.0, 3.0);
        let (_, anchor) = traffic.detour_max_eta[0];
        if anchor.is_finite() {
            let cap = anchor;
            let mid2 = traffic.routes[0].as_ref().unwrap().nodes[2];
            traffic.hold_footprint(graph, ForkliftId::new(2), mid2);
            traffic.try_detour(graph, agent, 2.0, 3.0);
            let new_eta = *traffic.routes[0].as_ref().unwrap().arrival_times_s.last().unwrap();
            assert!(new_eta <= cap + 1e-3);
            assert!(cap <= orig_eta + 26.5);
        }
    }
}
