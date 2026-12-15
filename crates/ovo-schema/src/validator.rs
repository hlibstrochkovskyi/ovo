use crate::geom::{Pose2D, Vec2, atan2_f32, sincos_f32};
use crate::ids::{AisleId, BayId, NodeId};
use crate::spec::{AisleDirectionPolicy, LayoutSpec, PalletSpec, VehicleSpec};
use crate::world::CompiledWorld;
use serde::{Deserialize, Serialize};
use std::f32::consts::FRAC_PI_2;

const MAX_STORED_ISSUES: usize = 256;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum IssueSeverity {
    Error,
    Warning,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum IssueCode {
    AisleNarrowerThanAst,
    AisleTightMargin,
    BaySweptCollision,
    DeadEndTooLong,
    UnreachableNode,
    CeilingHeightExceeded,
    SlotExceedsFleetLiftHeight,
    SlotClearanceInsufficient,
    AssetGeometryMismatch,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ValidationIssue {
    pub severity: IssueSeverity,
    pub code: IssueCode,
    pub position: Vec2,
    pub aisle_id: Option<AisleId>,
    pub bay_id: Option<BayId>,
    pub node_id: Option<NodeId>,
    pub measured_m: f32,
    pub required_m: f32,
    pub message: String,
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct ValidationReport {
    pub required_ast_m: f32,
    pub error_count: u32,
    pub warning_count: u32,
    pub unreachable_bays: u32,
    pub issues: Vec<ValidationIssue>,
}

impl ValidationReport {
    pub fn is_valid(&self) -> bool {
        self.error_count == 0
    }

    fn push(&mut self, issue: ValidationIssue) {
        match issue.severity {
            IssueSeverity::Error => self.error_count += 1,
            IssueSeverity::Warning => self.warning_count += 1,
        }
        if self.issues.len() < MAX_STORED_ISSUES {
            self.issues.push(issue);
        }
    }
}

pub fn validate_world(world: &CompiledWorld, spec: &LayoutSpec) -> ValidationReport {
    let mut report = ValidationReport::default();

    let (worst_vehicle, worst_pallet, worst_ast) = worst_case_ast(world, spec);
    report.required_ast_m = worst_ast;

    validate_aisles(world, spec, worst_ast, &mut report);
    validate_bay_swept_reachability(world, worst_vehicle, worst_pallet, &mut report);
    validate_vertical_and_lift_limits(world, &mut report);
    validate_graph_connectivity(world, &mut report);
    validate_vehicle_assets(world, &mut report);

    report
}

fn worst_case_ast<'a>(
    world: &'a CompiledWorld,
    spec: &LayoutSpec,
) -> (&'a VehicleSpec, &'a PalletSpec, f32) {
    let mut best_v = &world.vehicles[0];
    let mut best_p = &world.pallets[0];
    let mut max_ast = -1.0f32;
    let clearance = spec.traffic_policy.ast_safety_clearance_m;
    for v in &world.vehicles {
        for p in &world.pallets {
            let ast = v.vdi2198_ast_m(p, clearance);
            if ast.is_finite() && ast > max_ast {
                max_ast = ast;
                best_v = v;
                best_p = p;
            }
        }
    }
    (best_v, best_p, max_ast.max(0.0))
}

fn validate_aisles(
    world: &CompiledWorld,
    spec: &LayoutSpec,
    worst_ast: f32,
    report: &mut ValidationReport,
) {
    let tight_margin = spec.traffic_policy.ast_tight_warning_margin_m;
    let max_dead_end = spec.traffic_policy.max_dead_end_length_m;

    for aisle in &world.topology.aisles {
        let mid = aisle.start_pos.add_vec(aisle.end_pos).scale(0.5);
        if aisle.width_m + 1e-4 < worst_ast {
            report.push(ValidationIssue {
                severity: IssueSeverity::Error,
                code: IssueCode::AisleNarrowerThanAst,
                position: mid,
                aisle_id: Some(aisle.id),
                bay_id: None,
                node_id: None,
                measured_m: aisle.width_m,
                required_m: worst_ast,
                message: format!(
                    "aisle {} width {:.2}m is narrower than required Ast {:.2}m",
                    aisle.label, aisle.width_m, worst_ast
                ),
            });
        } else if aisle.width_m < worst_ast + tight_margin {
            report.push(ValidationIssue {
                severity: IssueSeverity::Warning,
                code: IssueCode::AisleTightMargin,
                position: mid,
                aisle_id: Some(aisle.id),
                bay_id: None,
                node_id: None,
                measured_m: aisle.width_m,
                required_m: worst_ast + tight_margin,
                message: format!(
                    "aisle {} width {:.2}m has tight Ast margin ({:.2}m required)",
                    aisle.label, aisle.width_m, worst_ast
                ),
            });
        }

        if !aisle.is_open_both_ends && aisle.length_m > max_dead_end {
            report.push(ValidationIssue {
                severity: IssueSeverity::Warning,
                code: IssueCode::DeadEndTooLong,
                position: aisle.end_pos,
                aisle_id: Some(aisle.id),
                bay_id: None,
                node_id: None,
                measured_m: aisle.length_m,
                required_m: max_dead_end,
                message: format!(
                    "dead-end aisle {} length {:.1}m exceeds recommended {:.1}m",
                    aisle.label, aisle.length_m, max_dead_end
                ),
            });
        }
    }
}

fn validate_bay_swept_reachability(
    world: &CompiledWorld,
    vehicle: &VehicleSpec,
    pallet: &PalletSpec,
    report: &mut ValidationReport,
) {
    let b13 = vehicle.inner_pivot_offset_m();
    let outer = vehicle.outer_turning_radius_m();
    let load_sweep = vehicle.vdi2198_ast_m(pallet, 0.0) - outer;
    let min_allowed_clearance = 0.01f32;
    let steps = 16usize;

    for bay in &world.bays {
        let (dir_policy, aisle_axis) = if bay.aisle_id.is_valid() {
            let a = &world.topology.aisles[bay.aisle_id.index()];
            (a.direction, a.axis_dir)
        } else {
            (AisleDirectionPolicy::TwoWaySplit, Vec2::new(1.0, 0.0))
        };

        let width = world
            .topology
            .aisles
            .get(bay.aisle_id.index())
            .map_or(load_sweep + outer, |a| a.width_m);
        let standoff = load_sweep + 0.5 * (width - load_sweep - outer).max(0.0);
        let n = bay.face_normal;
        let t_left = Vec2::new(-n.y, n.x);
        let base_yaw = atan2_f32(-n.y, -n.x);

        let check_target_side = |face_pt: Vec2, side_sign: f32| -> f32 {
            let entry_front = face_pt.add_vec(n.scale(standoff));
            let icr = entry_front.add_vec(t_left.scale(side_sign * b13));
            let mut min_clr = f32::INFINITY;
            for s in 0..=steps {
                let frac = s as f32 / steps as f32;
                let theta = frac * FRAC_PI_2;
                let yaw = base_yaw + side_sign * theta;
                let (sn, cs) = sincos_f32(yaw);
                let right_of_heading = Vec2::new(sn, -cs);
                let front_pos = icr.sub_vec(right_of_heading.scale(side_sign * b13));
                let pose = Pose2D::new(front_pos.x, front_pos.y, yaw);

                let chassis = vehicle.chassis_obb(pose);
                let c_clr = world.static_sdf.min_clearance_obb(chassis);
                if c_clr < min_clr {
                    min_clr = c_clr;
                }
                let forks = vehicle.forks_obb(pose);
                let f_clr = world.static_sdf.min_clearance_obb(forks);
                if f_clr < min_clr {
                    min_clr = f_clr;
                }
                let load = vehicle.pallet_obb(pose, pallet);
                let l_clr = world.static_sdf.min_clearance_obb(load);
                if l_clr < min_clr {
                    min_clr = l_clr;
                }
                if min_clr <= 0.0 {
                    return min_clr;
                }
            }
            min_clr
        };

        let side_for_dir = |travel_dir: Vec2| -> f32 {
            let init_heading_pos = Vec2::new(-n.y, n.x);
            if init_heading_pos.dot(travel_dir) >= 0.0 {
                -1.0
            } else {
                1.0
            }
        };

        let check_face_point = |face_pt: Vec2| -> f32 {
            match dir_policy {
                AisleDirectionPolicy::AllForward => {
                    check_target_side(face_pt, side_for_dir(aisle_axis))
                }
                AisleDirectionPolicy::AllReverse => {
                    check_target_side(face_pt, side_for_dir(aisle_axis.scale(-1.0)))
                }
                AisleDirectionPolicy::TwoWaySplit | AisleDirectionPolicy::AlternatingOneWay => {
                    check_target_side(face_pt, 1.0).max(check_target_side(face_pt, -1.0))
                }
            }
        };

        let mut worst_slot_clr = f32::INFINITY;
        for i in 0..bay.pallets_per_bay {
            let idx = bay.slot_start as usize + i as usize;
            let center = Vec2::new(world.slots.pos_x[idx], world.slots.pos_y[idx]);
            let offset = center.sub_vec(bay.center).dot(t_left);
            let face_pt = bay.face_center.add_vec(t_left.scale(offset));
            worst_slot_clr = worst_slot_clr.min(check_face_point(face_pt));
        }

        if worst_slot_clr < min_allowed_clearance {
            report.unreachable_bays += 1;
            report.push(ValidationIssue {
                severity: IssueSeverity::Error,
                code: IssueCode::BaySweptCollision,
                position: bay.face_center,
                aisle_id: if bay.aisle_id.is_valid() {
                    Some(bay.aisle_id)
                } else {
                    None
                },
                bay_id: Some(bay.id),
                node_id: if bay.approach_node.is_valid() {
                    Some(bay.approach_node)
                } else {
                    None
                },
                measured_m: worst_slot_clr,
                required_m: min_allowed_clearance,
                message: format!(
                    "bay {} fails 90-deg counterweight/load swept clearance ({:.3}m)",
                    bay.id.0, worst_slot_clr
                ),
            });
        }
    }
}

fn validate_vertical_and_lift_limits(world: &CompiledWorld, report: &mut ValidationReport) {
    let tallest_pallet_h = world
        .pallets
        .iter()
        .map(|p| p.height_m)
        .fold(0.0f32, f32::max);
    let max_fleet_lift = world
        .vehicles
        .iter()
        .map(|v| v.max_lift_height_m)
        .fold(0.0f32, f32::max);

    for i in 0..world.slots.len() {
        let z = world.slots.pos_z[i];
        let top = z + tallest_pallet_h;
        if top > world.ceiling_height_m + 1e-4 {
            report.push(ValidationIssue {
                severity: IssueSeverity::Error,
                code: IssueCode::CeilingHeightExceeded,
                position: Vec2::new(world.slots.pos_x[i], world.slots.pos_y[i]),
                aisle_id: None,
                bay_id: None,
                node_id: None,
                measured_m: top,
                required_m: world.ceiling_height_m,
                message: format!(
                    "slot {} top {:.2}m exceeds ceiling {:.2}m",
                    world.slots.addresses[i], top, world.ceiling_height_m
                ),
            });
        }
        if z > max_fleet_lift + 1e-4 {
            report.push(ValidationIssue {
                severity: IssueSeverity::Error,
                code: IssueCode::SlotExceedsFleetLiftHeight,
                position: Vec2::new(world.slots.pos_x[i], world.slots.pos_y[i]),
                aisle_id: None,
                bay_id: None,
                node_id: None,
                measured_m: z,
                required_m: max_fleet_lift,
                message: format!(
                    "slot {} height {:.2}m exceeds fleet max lift {:.2}m",
                    world.slots.addresses[i], z, max_fleet_lift
                ),
            });
        }
        if world.slots.clearance_h[i] + 1e-4 < tallest_pallet_h {
            report.push(ValidationIssue {
                severity: IssueSeverity::Warning,
                code: IssueCode::SlotClearanceInsufficient,
                position: Vec2::new(world.slots.pos_x[i], world.slots.pos_y[i]),
                aisle_id: None,
                bay_id: None,
                node_id: None,
                measured_m: world.slots.clearance_h[i],
                required_m: tallest_pallet_h,
                message: format!(
                    "slot {} clearance {:.2}m is less than tallest pallet {:.2}m",
                    world.slots.addresses[i], world.slots.clearance_h[i], tallest_pallet_h
                ),
            });
        }
    }
}

fn validate_graph_connectivity(world: &CompiledWorld, report: &mut ValidationReport) {
    if world.topology.nodes.is_empty() {
        return;
    }
    let root = world
        .docks
        .first()
        .map(|d| d.approach_node)
        .or_else(|| world.parking_bays.first().map(|p| p.approach_node))
        .unwrap_or(NodeId::new(0));
    if !root.is_valid() {
        return;
    }
    let scc = world.topology.strongly_connected_with(root);
    for (idx, &ok) in scc.iter().enumerate() {
        if !ok {
            let n = &world.topology.nodes[idx];
            report.push(ValidationIssue {
                severity: IssueSeverity::Error,
                code: IssueCode::UnreachableNode,
                position: n.pos,
                aisle_id: if n.aisle_id.is_valid() {
                    Some(n.aisle_id)
                } else {
                    None
                },
                bay_id: None,
                node_id: Some(n.id),
                measured_m: 0.0,
                required_m: 1.0,
                message: format!(
                    "topology node {} is not strongly connected with dock root",
                    n.id.0
                ),
            });
        }
    }
}

fn validate_vehicle_assets(world: &CompiledWorld, report: &mut ValidationReport) {
    let tolerance_m = 0.03;
    for v in &world.vehicles {
        let Some(asset) = &v.asset else {
            continue;
        };
        let Some(ext) = asset.measured_chassis_extents_m else {
            continue;
        };
        let expected_len = v.wheelbase_m + v.rear_overhang_m + v.front_overhang_m;
        let expected_w = v.chassis_width_m.max(v.counterweight_width_m);
        let diff_l = (ext[0] * asset.scale - expected_len).abs();
        let diff_w = (ext[1] * asset.scale - expected_w).abs();
        let max_diff = diff_l.max(diff_w);
        if max_diff > tolerance_m {
            report.push(ValidationIssue {
                severity: IssueSeverity::Warning,
                code: IssueCode::AssetGeometryMismatch,
                position: Vec2::ZERO,
                aisle_id: None,
                bay_id: None,
                node_id: None,
                measured_m: max_diff,
                required_m: tolerance_m,
                message: format!(
                    "vehicle '{}' GLB asset differs from physics OBB by {:.3}m",
                    v.id, max_diff
                ),
            });
        }
    }
}
