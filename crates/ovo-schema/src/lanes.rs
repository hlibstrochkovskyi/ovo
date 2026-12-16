use crate::geom::{Vec2, atan2_f32};
use crate::ids::{ConflictGroupId, EdgeId, NodeId};
use crate::topology::{EdgeKind, GraphEdge, GraphNode, NodeKind, TopologyGraph};
use rustc_hash::{FxHashMap, FxHashSet};
use smallvec::SmallVec;

const U_TURN_SPEED_MPS: f32 = 0.5;

struct Axis {
    dir: Vec2,
    offset: f32,
    plus: NodeId,
    minus: NodeId,
    forward: bool,
    backward: bool,
}

fn canonical(d: Vec2) -> Vec2 {
    if d.x > 1e-3 || (d.x.abs() <= 1e-3 && d.y > 0.0) {
        d
    } else {
        d.scale(-1.0)
    }
}

fn right_of(d: Vec2) -> Vec2 {
    Vec2::new(d.y, -d.x)
}

pub(crate) fn split_two_lane_roads(
    topology: &mut TopologyGraph,
    min_width_m: f32,
    max_offset_m: f32,
    alloc_cg: &mut impl FnMut() -> ConflictGroupId,
) {
    let nodes = &topology.nodes;
    let is_junction = |n: NodeId| nodes[n.index()].kind == NodeKind::HighwayJunction;
    let wide = |e: &GraphEdge| {
        e.kind == EdgeKind::Highway
            && e.width_m >= min_width_m
            && e.from != e.to
            && is_junction(e.from)
            && is_junction(e.to)
    };
    let directed: FxHashSet<(NodeId, NodeId)> = topology
        .edges
        .iter()
        .filter(|e| wide(e))
        .map(|e| (e.from, e.to))
        .collect();
    let lane_edge = |e: &GraphEdge| wide(e) && directed.contains(&(e.to, e.from));
    let lane: Vec<bool> = topology.edges.iter().map(lane_edge).collect();
    if !lane.iter().any(|&l| l) {
        return;
    }

    let mut axes: FxHashMap<NodeId, SmallVec<[Axis; 2]>> = FxHashMap::default();
    for (e, _) in topology.edges.iter().zip(&lane).filter(|(_, l)| **l) {
        let a = topology.nodes[e.from.index()].pos;
        let d = topology.nodes[e.to.index()].pos.sub_vec(a).normalized();
        let u = canonical(d);
        let list = axes.entry(e.from).or_default();
        let k = match list.iter().position(|x| x.dir.dot(u) > 0.999) {
            Some(k) => k,
            None => {
                list.push(Axis {
                    dir: u,
                    offset: f32::INFINITY,
                    plus: NodeId::INVALID,
                    minus: NodeId::INVALID,
                    forward: false,
                    backward: false,
                });
                list.len() - 1
            }
        };
        let axis = &mut list[k];
        axis.offset = axis.offset.min(0.25 * e.width_m).min(max_offset_m);
        if d.dot(u) > 0.0 {
            axis.forward = true;
        } else {
            axis.backward = true;
        }
    }

    let mut split: Vec<NodeId> = axes.keys().copied().collect();
    split.sort_unstable();
    for &j in &split {
        let base = topology.nodes[j.index()];
        let list = axes.get_mut(&j).unwrap();
        for (k, axis) in list.iter_mut().enumerate() {
            let side = right_of(axis.dir).scale(axis.offset);
            for (sign, travel) in [(1.0f32, axis.dir), (-1.0, axis.dir.scale(-1.0))] {
                let node = GraphNode {
                    pos: base.pos.add_vec(side.scale(sign)),
                    yaw_hint: atan2_f32(travel.y, travel.x),
                    kind: NodeKind::Lane,
                    ..base
                };
                let id = if k == 0 && sign > 0.0 {
                    topology.nodes[j.index()] = node;
                    j
                } else {
                    let id = NodeId::new(topology.nodes.len() as u32);
                    topology.nodes.push(GraphNode {
                        id,
                        conflict_group: alloc_cg(),
                        ..node
                    });
                    id
                };
                if sign > 0.0 {
                    axis.plus = id;
                } else {
                    axis.minus = id;
                }
            }
        }
    }

    let variants = |n: NodeId| -> SmallVec<[NodeId; 4]> {
        match axes.get(&n) {
            Some(list) => list.iter().flat_map(|a| [a.plus, a.minus]).collect(),
            None => SmallVec::from_slice(&[n]),
        }
    };
    let lane_node = |n: NodeId, d: Vec2| {
        let axis = axes[&n].iter().find(|a| a.dir.dot(d).abs() > 0.999).unwrap();
        if axis.dir.dot(d) > 0.0 {
            axis.plus
        } else {
            axis.minus
        }
    };

    let old = std::mem::take(&mut topology.edges);
    let mut edges: Vec<GraphEdge> = Vec::with_capacity(old.len() * 2);
    let mut shared: FxHashMap<(ConflictGroupId, NodeId, NodeId), ConflictGroupId> =
        FxHashMap::default();
    let pos = |n: NodeId| topology.nodes[n.index()].pos;
    let push = |edges: &mut Vec<GraphEdge>, from: NodeId, to: NodeId, template: GraphEdge| {
        if from == to {
            return;
        }
        edges.push(GraphEdge {
            id: EdgeId::new(edges.len() as u32),
            from,
            to,
            length_m: pos(from).distance(pos(to)).max(0.05),
            ..template
        });
    };
    for (e, is_lane) in old.iter().zip(&lane) {
        if *is_lane {
            let d = pos(e.to).sub_vec(pos(e.from)).normalized();
            let template = GraphEdge {
                width_m: 0.5 * e.width_m,
                conflict_group: alloc_cg(),
                ..*e
            };
            push(&mut edges, lane_node(e.from, d), lane_node(e.to, d), template);
            continue;
        }
        let stall = |n: NodeId| {
            matches!(
                topology.nodes[n.index()].kind,
                NodeKind::ParkingApproach | NodeKind::ChargerApproach
            )
        };
        let near = |n: NodeId, other: NodeId| -> SmallVec<[NodeId; 4]> {
            let all = variants(n);
            if !stall(other) || all.len() == 1 {
                return all;
            }
            let target = pos(other);
            let best = all
                .iter()
                .copied()
                .min_by(|a, b| pos(*a).distance(target).total_cmp(&pos(*b).distance(target)))
                .unwrap();
            SmallVec::from_slice(&[best])
        };
        for a in near(e.from, e.to) {
            for b in near(e.to, e.from) {
                let key = (e.conflict_group, a.min(b), a.max(b));
                let cg = *shared.entry(key).or_insert_with(&mut *alloc_cg);
                push(
                    &mut edges,
                    a,
                    b,
                    GraphEdge {
                        conflict_group: cg,
                        ..*e
                    },
                );
            }
        }
    }

    for &j in &split {
        let list = &axes[&j];
        let template = old
            .iter()
            .zip(&lane)
            .find(|(e, l)| **l && e.from == j)
            .map(|(e, _)| *e)
            .unwrap();
        let turn = |cg| GraphEdge {
            width_m: 0.5 * template.width_m,
            conflict_group: cg,
            ..template
        };
        for (k, a) in list.iter().enumerate() {
            if !(a.forward && a.backward) {
                let cg = alloc_cg();
                let u_turn = GraphEdge {
                    speed_limit_mps: U_TURN_SPEED_MPS,
                    ..turn(cg)
                };
                push(&mut edges, a.plus, a.minus, u_turn);
                push(&mut edges, a.minus, a.plus, u_turn);
            }
            for b in &list[k + 1..] {
                for x in [a.plus, a.minus] {
                    for y in [b.plus, b.minus] {
                        let cg = alloc_cg();
                        push(&mut edges, x, y, turn(cg));
                        push(&mut edges, y, x, turn(cg));
                    }
                }
            }
        }
    }
    topology.edges = edges;
}
