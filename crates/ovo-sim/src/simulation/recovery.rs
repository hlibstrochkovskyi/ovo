use super::*;
use crate::pilot::{LocalWaypoint, local_hybrid_astar};
use ovo_schema::geom::{Pose2D, atan2_f32, point_segment_distance_sq};
use ovo_schema::ids::EdgeId;

#[derive(Default, Clone)]
pub(super) struct Recovery {
    edge: Option<EdgeId>,
    still_s: f32,
    path: Vec<LocalWaypoint>,
    until: f32,
}

impl Recovery {
    pub(super) fn clear(&mut self) {
        self.edge = None;
        self.path.clear();
        self.still_s = 0.0;
    }

    pub(super) fn guide(
        &mut self,
        view: SimView<'_>,
        i: usize,
        route: &crate::traffic::RoutePlan,
        now: f32,
        dt: f32,
        cmd: &mut ControlCmd,
    ) -> bool {
        let fleet = view.forklifts;
        let world = view.world;
        let Some(&id) = route.edges.get(route.cursor) else {
            self.clear();
            return false;
        };
        if self.edge != Some(id) {
            self.clear();
            self.edge = Some(id);
        }
        let spec = &world.vehicles[fleet.archetype_idx[i] as usize];
        let pose = fleet.pose(i);
        let edge = &world.topology.edges[id.index()];
        let start = world.topology.nodes[edge.from.index()].pos;
        let node = world.topology.nodes[edge.to.index()];
        let radius = (0.5 * (edge.width_m - spec.chassis_width_m)).clamp(0.75, 2.2);
        let in_lane = |p| point_segment_distance_sq(p, start, node.pos) <= radius * radius;
        if !in_lane(pose.position())
            || cmd.emergency_stop
            || pose.position().distance(node.pos) > 6.0
        {
            self.clear();
            return false;
        }
        if now >= self.until {
            self.path.clear();
        }
        let mut planned = false;
        if self.path.is_empty() {
            if fleet.v_rear[i].abs() < 0.05 && cmd.target_v_rear.abs() > 0.1 {
                self.still_s += dt;
            } else {
                self.still_s = 0.0;
            }
            if self.still_s < 3.0 {
                return false;
            }
            self.still_s = 0.0;
            let dir = node.pos - start;
            let yaw = if node.has_yaw_hint {
                node.yaw_hint
            } else {
                atan2_f32(dir.y, dir.x)
            };
            let goal = Pose2D::new(node.pos.x, node.pos.y, yaw);
            let carried = view
                .pallets
                .get(fleet.carried_pallet[i])
                .map(|r| &world.pallets[r.archetype_idx as usize]);
            let Some(mut path) = local_hybrid_astar(world, spec, carried, pose, goal, 384) else {
                return false;
            };
            if path.len() < 2 || !path.iter().all(|wp| in_lane(wp.pose.position())) {
                return false;
            }
            path.reverse();
            path.pop();
            self.path = path;
            self.until = now + 8.0;
            planned = true;
        }
        while let Some(wp) = self.path.last() {
            let d = pose.position().distance(wp.pose.position());
            let angle = angle_diff(wp.pose.yaw, pose.yaw).abs();
            if d < 0.11 && angle < 0.09 {
                self.path.pop();
                continue;
            }
            if d > 0.85 || angle > 0.65 {
                self.clear();
                break;
            }
            cmd.target_steer_rad = wp.steer_rad;
            cmd.target_v_rear = if (fleet.steer[i] - wp.steer_rad).abs() > 0.12 {
                0.0
            } else if wp.reverse {
                -0.55
            } else {
                0.65
            };
            break;
        }
        planned
    }
}
