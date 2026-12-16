use crate::geom::Vec2;
use crate::ids::{AisleId, ConflictGroupId, EdgeId, NodeId};
use crate::spec::AisleDirectionPolicy;
use serde::{Deserialize, Serialize};
use std::cmp::Ordering;
use std::collections::BinaryHeap;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum NodeKind {
    HighwayJunction,
    CrossAisleJunction,
    AisleGate,
    BayAlignment,
    DockApproach,
    StagingApproach,
    ChargerApproach,
    ParkingApproach,
    Lane,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum EdgeKind {
    Highway,
    CrossAisle,
    RackAisle,
    DockSpur,
    StagingSpur,
    ChargerSpur,
    ParkingSpur,
}

#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
pub struct GraphNode {
    pub id: NodeId,
    pub pos: Vec2,
    pub yaw_hint: f32,
    pub has_yaw_hint: bool,
    pub kind: NodeKind,
    pub aisle_id: AisleId,
    pub bay_index: u16,
    pub conflict_group: ConflictGroupId,
}

#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
pub struct GraphEdge {
    pub id: EdgeId,
    pub from: NodeId,
    pub to: NodeId,
    pub length_m: f32,
    pub kind: EdgeKind,
    pub width_m: f32,
    pub speed_limit_mps: f32,
    pub transit_penalty: f32,
    pub aisle_id: AisleId,
    pub conflict_group: ConflictGroupId,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct AisleMeta {
    pub id: AisleId,
    pub label: String,
    pub start_pos: Vec2,
    pub end_pos: Vec2,
    pub axis_dir: Vec2,
    pub width_m: f32,
    pub length_m: f32,
    pub direction: AisleDirectionPolicy,
    pub gate_south: NodeId,
    pub gate_north: NodeId,
    pub bay_nodes: Vec<NodeId>,
    pub conflict_group: ConflictGroupId,
    pub is_open_both_ends: bool,
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct LandmarkTable {
    pub landmark_nodes: Vec<NodeId>,
    pub dist_from_landmark: Vec<f32>,
    pub dist_to_landmark: Vec<f32>,
    pub node_count: usize,
}

impl LandmarkTable {
    #[inline]
    pub fn lower_bound_time_s(&self, from: NodeId, to: NodeId) -> f32 {
        let k = self.landmark_nodes.len();
        if k == 0 || !from.is_valid() || !to.is_valid() {
            return 0.0;
        }
        let n = self.node_count;
        let u = from.index();
        let v = to.index();
        let mut best = 0.0f32;
        for l in 0..k {
            let base = l * n;
            let d_lv = self.dist_from_landmark[base + v];
            let d_lu = self.dist_from_landmark[base + u];
            if d_lv >= 0.0 && d_lu >= 0.0 {
                let lb = d_lv - d_lu;
                if lb > best {
                    best = lb;
                }
            }
            let d_ul = self.dist_to_landmark[base + u];
            let d_vl = self.dist_to_landmark[base + v];
            if d_ul >= 0.0 && d_vl >= 0.0 {
                let lb = d_ul - d_vl;
                if lb > best {
                    best = lb;
                }
            }
        }
        best
    }
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct TopologyGraph {
    pub nodes: Vec<GraphNode>,
    pub edges: Vec<GraphEdge>,
    pub outgoing_offsets: Vec<u32>,
    pub outgoing_edges: Vec<EdgeId>,
    pub incoming_offsets: Vec<u32>,
    pub incoming_edges: Vec<EdgeId>,
    pub aisles: Vec<AisleMeta>,
    pub conflict_group_count: u32,
    pub max_edge_speed_mps: f32,
    pub landmarks: LandmarkTable,
}

impl TopologyGraph {
    pub fn finalize(&mut self, max_landmarks: usize) {
        let n = self.nodes.len();
        let mut out_deg = vec![0u32; n];
        let mut in_deg = vec![0u32; n];
        for e in &self.edges {
            out_deg[e.from.index()] += 1;
            in_deg[e.to.index()] += 1;
        }

        self.outgoing_offsets = vec![0u32; n + 1];
        self.incoming_offsets = vec![0u32; n + 1];
        for i in 0..n {
            self.outgoing_offsets[i + 1] = self.outgoing_offsets[i] + out_deg[i];
            self.incoming_offsets[i + 1] = self.incoming_offsets[i] + in_deg[i];
        }

        let m = self.edges.len();
        self.outgoing_edges = vec![EdgeId::INVALID; m];
        self.incoming_edges = vec![EdgeId::INVALID; m];
        let mut out_cur = self.outgoing_offsets[..n].to_vec();
        let mut in_cur = self.incoming_offsets[..n].to_vec();
        let mut max_speed = 0.25f32;
        for e in &self.edges {
            if e.speed_limit_mps > max_speed {
                max_speed = e.speed_limit_mps;
            }
            let u = e.from.index();
            let v = e.to.index();
            self.outgoing_edges[out_cur[u] as usize] = e.id;
            out_cur[u] += 1;
            self.incoming_edges[in_cur[v] as usize] = e.id;
            in_cur[v] += 1;
        }

        self.max_edge_speed_mps = max_speed;
        self.landmarks = build_landmarks(self, max_landmarks);
    }

    #[inline]
    pub fn outgoing(&self, node: NodeId) -> &[EdgeId] {
        let i = node.index();
        let s = self.outgoing_offsets[i] as usize;
        let e = self.outgoing_offsets[i + 1] as usize;
        &self.outgoing_edges[s..e]
    }

    #[inline]
    pub fn incoming(&self, node: NodeId) -> &[EdgeId] {
        let i = node.index();
        let s = self.incoming_offsets[i] as usize;
        let e = self.incoming_offsets[i + 1] as usize;
        &self.incoming_edges[s..e]
    }

    #[inline]
    pub fn edge_travel_time_s(&self, edge: &GraphEdge) -> f32 {
        edge.length_m / edge.speed_limit_mps.max(0.25)
    }

    #[inline]
    pub fn heuristic_time_s(&self, from: NodeId, to: NodeId, max_speed_mps: f32) -> f32 {
        let alt = self.landmarks.lower_bound_time_s(from, to);
        let speed_bound = max_speed_mps.max(self.max_edge_speed_mps).max(0.25);
        let euclid = self.nodes[from.index()]
            .pos
            .distance(self.nodes[to.index()].pos)
            / speed_bound;
        alt.max(euclid)
    }

    pub fn nearest_node(&self, p: Vec2) -> Option<NodeId> {
        let mut best_id = None;
        let mut best_d2 = f32::INFINITY;
        for n in &self.nodes {
            let d2 = n.pos.distance_sq(p);
            if d2 < best_d2 {
                best_d2 = d2;
                best_id = Some(n.id);
            }
        }
        best_id
    }

    pub fn reachable_from(&self, start: NodeId) -> Vec<bool> {
        let mut visited = vec![false; self.nodes.len()];
        if !start.is_valid() || start.index() >= self.nodes.len() {
            return visited;
        }
        let mut stack = vec![start];
        visited[start.index()] = true;
        while let Some(u) = stack.pop() {
            for &eid in self.outgoing(u) {
                let v = self.edges[eid.index()].to;
                if !visited[v.index()] {
                    visited[v.index()] = true;
                    stack.push(v);
                }
            }
        }
        visited
    }

    pub fn strongly_connected_with(&self, root: NodeId) -> Vec<bool> {
        let fwd = self.reachable_from(root);
        let mut bwd = vec![false; self.nodes.len()];
        if root.is_valid() && root.index() < self.nodes.len() {
            let mut stack = vec![root];
            bwd[root.index()] = true;
            while let Some(v) = stack.pop() {
                for &eid in self.incoming(v) {
                    let u = self.edges[eid.index()].from;
                    if !bwd[u.index()] {
                        bwd[u.index()] = true;
                        stack.push(u);
                    }
                }
            }
        }
        fwd.into_iter().zip(bwd).map(|(f, b)| f && b).collect()
    }
}

#[derive(Clone, Copy)]
struct HeapItem {
    cost: f32,
    node: usize,
}

impl PartialEq for HeapItem {
    fn eq(&self, other: &Self) -> bool {
        self.cost.to_bits() == other.cost.to_bits() && self.node == other.node
    }
}
impl Eq for HeapItem {}

impl Ord for HeapItem {
    fn cmp(&self, other: &Self) -> Ordering {
        other
            .cost
            .total_cmp(&self.cost)
            .then_with(|| other.node.cmp(&self.node))
    }
}

impl PartialOrd for HeapItem {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

fn dijkstra_forward(graph: &TopologyGraph, start: usize, out: &mut [f32]) {
    out.fill(f32::INFINITY);
    let mut heap = BinaryHeap::new();
    out[start] = 0.0;
    heap.push(HeapItem {
        cost: 0.0,
        node: start,
    });
    while let Some(HeapItem { cost, node }) = heap.pop() {
        if cost > out[node] {
            continue;
        }
        for &eid in graph.outgoing(NodeId::new(node as u32)) {
            let e = &graph.edges[eid.index()];
            let nc = cost + graph.edge_travel_time_s(e);
            let v = e.to.index();
            if nc < out[v] {
                out[v] = nc;
                heap.push(HeapItem { cost: nc, node: v });
            }
        }
    }
}

fn dijkstra_backward(graph: &TopologyGraph, start: usize, out: &mut [f32]) {
    out.fill(f32::INFINITY);
    let mut heap = BinaryHeap::new();
    out[start] = 0.0;
    heap.push(HeapItem {
        cost: 0.0,
        node: start,
    });
    while let Some(HeapItem { cost, node }) = heap.pop() {
        if cost > out[node] {
            continue;
        }
        for &eid in graph.incoming(NodeId::new(node as u32)) {
            let e = &graph.edges[eid.index()];
            let nc = cost + graph.edge_travel_time_s(e);
            let u = e.from.index();
            if nc < out[u] {
                out[u] = nc;
                heap.push(HeapItem { cost: nc, node: u });
            }
        }
    }
}

fn build_landmarks(graph: &TopologyGraph, max_landmarks: usize) -> LandmarkTable {
    let n = graph.nodes.len();
    if n == 0 || max_landmarks == 0 {
        return LandmarkTable::default();
    }
    let k_target = max_landmarks.min(n).min(16);
    let mut selected = Vec::with_capacity(k_target);
    let mut dist_from = Vec::with_capacity(k_target * n);
    let mut dist_to = Vec::with_capacity(k_target * n);
    let mut min_dist = vec![f32::INFINITY; n];
    let mut scratch_f = vec![0.0f32; n];
    let mut scratch_b = vec![0.0f32; n];

    let mut next_node = 0usize;
    for _ in 0..k_target {
        selected.push(NodeId::new(next_node as u32));
        dijkstra_forward(graph, next_node, &mut scratch_f);
        dijkstra_backward(graph, next_node, &mut scratch_b);
        dist_from.extend(
            scratch_f
                .iter()
                .map(|&d| if d.is_finite() { d } else { -1.0 }),
        );
        dist_to.extend(
            scratch_b
                .iter()
                .map(|&d| if d.is_finite() { d } else { -1.0 }),
        );

        let mut farthest = next_node;
        let mut farthest_d = -1.0f32;
        for i in 0..n {
            let d = scratch_f[i].min(scratch_b[i]);
            if d < min_dist[i] {
                min_dist[i] = d;
            }
            if min_dist[i].is_finite() && min_dist[i] > farthest_d {
                farthest_d = min_dist[i];
                farthest = i;
            }
        }
        if farthest == next_node || farthest_d <= 0.0 {
            break;
        }
        next_node = farthest;
    }

    LandmarkTable {
        landmark_nodes: selected,
        dist_from_landmark: dist_from,
        dist_to_landmark: dist_to,
        node_count: n,
    }
}
