use crate::error::SchemaError;
use crate::geom::{Aabb2, Obb2, Polygon2, Pose2D, Vec2, atan2_f32, sincos_f32};
use crate::ids::{
    AisleId, BayId, ChargerId, ConflictGroupId, DockId, EdgeId, LaneId, NodeId, ParkingBayId,
    RackRowId, SlotId, ZoneId,
};
use crate::sdf::StaticSdf2D;
use crate::spec::{
    AisleDirectionPolicy, DockKind, LaneAccessRule, LayoutSpec, ParametricStorageSpec, PillarSpec,
    RackAccessSide, RackSpec, ZoneKind,
};
use crate::topology::{AisleMeta, EdgeKind, GraphEdge, GraphNode, NodeKind, TopologyGraph};
use crate::validator::validate_world;
use crate::world::{
    CompiledBay, CompiledCharger, CompiledDock, CompiledParkingBay, CompiledRackRow,
    CompiledStagingLane, CompiledWorld, CompiledZone, FleetSpawnResolved, RenderChunkMeta,
    SlotAccessKind, SlotRegistry, StaticSpatialGrid,
};
use rustc_hash::{FxHashMap, FxHashSet};

pub fn compile_layout(spec: &LayoutSpec) -> Result<CompiledWorld, SchemaError> {
    if spec.vehicle_catalog.is_empty() {
        return Err(SchemaError::EmptyVehicleCatalog);
    }
    if spec.pallet_catalog.is_empty() {
        return Err(SchemaError::EmptyPalletCatalog);
    }
    if spec.building.ceiling_height_m <= 1.0 {
        return Err(SchemaError::InvalidDimension(
            "ceiling_height_m",
            spec.building.ceiling_height_m,
        ));
    }
    if spec.sdf_resolution_m < 0.02 || spec.sdf_resolution_m > 1.0 {
        return Err(SchemaError::InvalidDimension(
            "sdf_resolution_m",
            spec.sdf_resolution_m,
        ));
    }

    let building_poly = Polygon2::from_arrays(&spec.building.boundary_polygon)
        .ok_or(SchemaError::InvalidBuildingPolygon)?;

    let mut exclusions = Vec::with_capacity(spec.building.exclusions.len());
    for ex in &spec.building.exclusions {
        let p = Polygon2::from_arrays(&ex.polygon)
            .ok_or_else(|| SchemaError::InvalidPolygon(ex.id.clone()))?;
        exclusions.push(p);
    }

    let mut pillar_obbs = Vec::new();
    let mut pillar_circles = Vec::new();
    for p in &spec.building.pillars {
        match p {
            PillarSpec::Rectangle {
                center,
                width_m,
                depth_m,
                yaw_deg,
                ..
            } => {
                pillar_obbs.push(Obb2::new(
                    Vec2::from_array(*center),
                    Vec2::new(0.5 * *width_m, 0.5 * *depth_m),
                    yaw_deg.to_radians(),
                ));
            }
            PillarSpec::Circle {
                center, radius_m, ..
            } => {
                pillar_circles.push((Vec2::from_array(*center), *radius_m));
            }
        }
    }

    let mut zones = Vec::with_capacity(spec.zones.len());
    let mut zone_polys = Vec::with_capacity(spec.zones.len());
    let mut zone_id_map = FxHashMap::default();
    for (idx, z) in spec.zones.iter().enumerate() {
        if zone_id_map.contains_key(&z.id) {
            return Err(SchemaError::DuplicateId(z.id.clone()));
        }
        let poly = Polygon2::from_arrays(&z.polygon)
            .ok_or_else(|| SchemaError::InvalidPolygon(z.id.clone()))?;
        let zid = ZoneId::new(idx as u32);
        zone_id_map.insert(z.id.clone(), zid);
        zones.push(CompiledZone {
            id: zid,
            name: z.name.clone(),
            spec_id: z.id.clone(),
            kind: z.kind,
            aabb: poly.aabb,
            speed_limit_mps: z.speed_limit_mps,
        });
        zone_polys.push(poly);
    }

    let mut racks = Vec::new();
    let mut bays = Vec::new();
    let mut uprights = Vec::new();
    let mut slots = SlotRegistry::default();
    let mut topology = TopologyGraph::default();
    let mut next_conflict_group = 0u32;

    let mut alloc_cg = || {
        let cg = ConflictGroupId::new(next_conflict_group);
        next_conflict_group += 1;
        cg
    };

    for (z_idx, z_spec) in spec.zones.iter().enumerate() {
        if z_spec.kind != ZoneKind::StorageParametric {
            continue;
        }
        let Some(fill) = &z_spec.storage_fill else {
            continue;
        };
        compile_parametric_storage_zone(
            ZoneId::new(z_idx as u32),
            &z_spec.id,
            &zone_polys[z_idx],
            &building_poly,
            &exclusions,
            &pillar_obbs,
            &pillar_circles,
            fill,
            spec,
            &mut racks,
            &mut bays,
            &mut uprights,
            &mut slots,
            &mut topology,
            &mut alloc_cg,
        )?;
    }

    for exp in &spec.explicit_racks {
        let zid = *zone_id_map
            .get(&exp.zone_id)
            .ok_or_else(|| SchemaError::UnknownReference {
                kind: "zone",
                id: exp.zone_id.clone(),
            })?;
        compile_explicit_rack_row(
            zid,
            exp,
            spec,
            &mut racks,
            &mut bays,
            &mut uprights,
            &mut slots,
            &mut topology,
            &mut alloc_cg,
        );
    }

    for hw in &spec.highways {
        compile_highway(hw, &mut topology, &mut alloc_cg);
    }

    connect_cross_aisle_network(&mut topology, spec, &building_poly, &exclusions);

    let mut docks = Vec::with_capacity(spec.docks.len());
    for (i, d) in spec.docks.iter().enumerate() {
        let dock_id = DockId::new(i as u32);
        let pos = Vec2::from_array(d.position);
        let yaw = d.approach_yaw_deg.to_radians();
        let cg = alloc_cg();
        let approach_node = add_node_and_connect(
            &mut topology,
            pos,
            Some(yaw),
            NodeKind::DockApproach,
            EdgeKind::DockSpur,
            spec.traffic_policy.cross_aisle_speed_limit_mps,
            cg,
            &building_poly,
        );

        let slot_start = slots.len() as u32;
        let (sn, cs) = sincos_f32(yaw);
        let right = Vec2::new(-sn, cs);
        let access = match d.kind {
            DockKind::Inbound => SlotAccessKind::DockInbound,
            DockKind::Outbound => SlotAccessKind::DockOutbound,
            DockKind::AutoConveyorIn => SlotAccessKind::ConveyorIn,
            DockKind::AutoConveyorOut => SlotAccessKind::ConveyorOut,
        };
        let count = d.slot_count.max(1);
        for s in 0..count {
            let offset = (s as f32 - 0.5 * (count - 1) as f32) * d.slot_pitch_m;
            let sp = pos.add_vec(right.scale(offset));
            let addr = format!("{}-S{:02}", d.id, s);
            let sid = push_slot(
                &mut slots,
                SlotInsert {
                    pos: sp,
                    z: 0.0,
                    approach_yaw: yaw,
                    approach_node,
                    bay_id: BayId::INVALID,
                    aisle_id: AisleId::INVALID,
                    zone_id: ZoneId::INVALID,
                    lane_id: LaneId::INVALID,
                    dock_id,
                    level_index: 0,
                    slot_in_bay: s,
                    lane_depth: 0,
                    clearance_h: spec.building.ceiling_height_m,
                    max_weight_kg: 3000.0,
                    width_m: 1.0,
                    depth_m: 1.3,
                    access_kind: access,
                    blocked_by_slot: SlotId::INVALID,
                    address: addr,
                },
            );
            match d.kind {
                DockKind::Inbound | DockKind::AutoConveyorIn => slots.inbound_slot_ids.push(sid),
                DockKind::Outbound | DockKind::AutoConveyorOut => slots.outbound_slot_ids.push(sid),
            }
        }
        docks.push(CompiledDock {
            id: dock_id,
            spec_id: d.id.clone(),
            kind: d.kind,
            position: pos,
            approach_yaw: yaw,
            approach_node,
            throughput_pallets_per_hr: d.throughput_pallets_per_hr,
            slot_start,
            slot_count: count as u32,
        });
    }

    let mut staging_lanes = Vec::with_capacity(spec.staging_lanes.len());
    for (i, lane) in spec.staging_lanes.iter().enumerate() {
        let lane_id = LaneId::new(i as u32);
        let origin = Vec2::from_array(lane.origin);
        let dir_rad = lane.direction_deg.to_radians();
        let (sn, cs) = sincos_f32(dir_rad);
        let dir = Vec2::new(cs, sn);
        let cg = alloc_cg();
        let approach_node = add_node_and_connect(
            &mut topology,
            origin.sub_vec(dir.scale(1.5)),
            Some(dir_rad),
            NodeKind::StagingApproach,
            EdgeKind::StagingSpur,
            spec.traffic_policy.rack_aisle_speed_limit_mps,
            cg,
            &building_poly,
        );

        let slot_start = slots.len() as u32;
        let depth = lane.depth_slots.max(1);
        let access_kind = match lane.access_rule {
            LaneAccessRule::Lifo => SlotAccessKind::LaneLifo,
            LaneAccessRule::Fifo => SlotAccessKind::LaneFifo,
        };
        let mut prev_sid = SlotId::INVALID;
        for d in 0..depth {
            let sp = origin.add_vec(dir.scale(d as f32 * lane.slot_pitch_m));
            let addr = format!("{}-D{:02}", lane.id, d);
            let blocked_by = match lane.access_rule {
                LaneAccessRule::Lifo => prev_sid,
                LaneAccessRule::Fifo => SlotId::INVALID,
            };
            let sid = push_slot(
                &mut slots,
                SlotInsert {
                    pos: sp,
                    z: 0.0,
                    approach_yaw: dir_rad,
                    approach_node,
                    bay_id: BayId::INVALID,
                    aisle_id: AisleId::INVALID,
                    zone_id: ZoneId::INVALID,
                    lane_id,
                    dock_id: DockId::INVALID,
                    level_index: 0,
                    slot_in_bay: d,
                    lane_depth: d,
                    clearance_h: spec.building.ceiling_height_m,
                    max_weight_kg: 3000.0,
                    width_m: lane.lane_width_m,
                    depth_m: lane.slot_pitch_m,
                    access_kind,
                    blocked_by_slot: blocked_by,
                    address: addr,
                },
            );
            if prev_sid.is_valid() && lane.access_rule == LaneAccessRule::Lifo {
                slots.unblocks_slot[prev_sid.index()] = sid;
            }
            slots.staging_slot_ids.push(sid);
            prev_sid = sid;
        }
        staging_lanes.push(CompiledStagingLane {
            id: lane_id,
            spec_id: lane.id.clone(),
            origin,
            dir,
            access_rule: lane.access_rule,
            approach_node,
            slot_start,
            slot_count: depth as u32,
        });
    }

    let mut chargers = Vec::with_capacity(spec.chargers.len());
    for (i, ch) in spec.chargers.iter().enumerate() {
        let pos = Vec2::from_array(ch.position);
        let yaw = ch.approach_yaw_deg.to_radians();
        let cg = alloc_cg();
        let approach_node = add_node_and_connect(
            &mut topology,
            pos,
            Some(yaw),
            NodeKind::ChargerApproach,
            EdgeKind::ChargerSpur,
            spec.traffic_policy.rack_aisle_speed_limit_mps,
            cg,
            &building_poly,
        );
        chargers.push(CompiledCharger {
            id: ChargerId::new(i as u32),
            spec_id: ch.id.clone(),
            pose: Pose2D::new(pos.x, pos.y, yaw),
            approach_node,
            power_w: ch.power_w,
        });
    }

    let mut parking_bays = Vec::with_capacity(spec.parking_bays.len());
    for (i, pb) in spec.parking_bays.iter().enumerate() {
        let pos = Vec2::from_array(pb.position);
        let yaw = pb.yaw_deg.to_radians();
        let cg = alloc_cg();
        let approach_node = add_node_and_connect(
            &mut topology,
            pos,
            Some(yaw),
            NodeKind::ParkingApproach,
            EdgeKind::ParkingSpur,
            spec.traffic_policy.rack_aisle_speed_limit_mps,
            cg,
            &building_poly,
        );
        parking_bays.push(CompiledParkingBay {
            id: ParkingBayId::new(i as u32),
            spec_id: pb.id.clone(),
            pose: Pose2D::new(pos.x, pos.y, yaw),
            approach_node,
        });
    }

    topology.conflict_group_count = next_conflict_group;
    topology.finalize(16);

    let bounds = building_poly.aabb.expand(1.0);
    let static_sdf = rasterize_static_sdf(
        bounds,
        spec.sdf_resolution_m,
        &building_poly,
        &exclusions,
        &pillar_obbs,
        &pillar_circles,
        &uprights,
    )?;

    let upright_grid = StaticSpatialGrid::build(bounds, 2.0, &uprights);
    let bay_obbs: Vec<Obb2> = bays.iter().map(|b| b.obb).collect();
    let bay_grid = StaticSpatialGrid::build(bounds, 4.0, &bay_obbs);

    let fleet_spawns = resolve_fleet_spawns(spec, &parking_bays, &topology)?;
    let render_chunks = build_render_chunks(bounds, &bays, 32.0);
    let spec_hash = compute_spec_hash(spec);

    let mut world = CompiledWorld {
        name: spec.name.clone(),
        spec_hash,
        bounds,
        ceiling_height_m: spec.building.ceiling_height_m,
        static_sdf,
        uprights,
        upright_grid,
        bay_grid,
        zones,
        racks,
        bays,
        slots,
        docks,
        staging_lanes,
        chargers,
        parking_bays,
        topology,
        vehicles: spec.vehicle_catalog.clone(),
        pallets: spec.pallet_catalog.clone(),
        fleet_spawns,
        render_chunks,
        validation: Default::default(),
    };

    world.validation = validate_world(&world, spec);
    Ok(world)
}

#[allow(clippy::too_many_arguments)]
fn compile_parametric_storage_zone(
    zone_id: ZoneId,
    zone_label: &str,
    zone_poly: &Polygon2,
    building_poly: &Polygon2,
    exclusions: &[Polygon2],
    pillar_obbs: &[Obb2],
    pillar_circles: &[(Vec2, f32)],
    fill: &ParametricStorageSpec,
    spec: &LayoutSpec,
    racks: &mut Vec<CompiledRackRow>,
    bays: &mut Vec<CompiledBay>,
    uprights: &mut Vec<Obb2>,
    slots: &mut SlotRegistry,
    topology: &mut TopologyGraph,
    alloc_cg: &mut impl FnMut() -> ConflictGroupId,
) -> Result<(), SchemaError> {
    let rack = &fill.rack;
    if rack.bay_width_m <= 0.2 || rack.rack_depth_m <= 0.2 || fill.aisle_width_m <= 0.5 {
        return Err(SchemaError::InvalidDimension(
            "parametric_rack_or_aisle",
            fill.aisle_width_m,
        ));
    }
    if rack.level_heights_m.is_empty()
        || rack.level_heights_m.len() != rack.level_clearances_m.len()
    {
        return Err(SchemaError::InvalidDimension(
            "level_heights_m",
            rack.level_heights_m.len() as f32,
        ));
    }

    let theta = fill.orientation_deg.to_radians();
    let (sin_t, cos_t) = sincos_f32(theta);
    let axis_u = Vec2::new(cos_t, sin_t);
    let axis_v = Vec2::new(-sin_t, cos_t);

    let mut u_min = f32::INFINITY;
    let mut u_max = f32::NEG_INFINITY;
    let mut v_min = f32::INFINITY;
    let mut v_max = f32::NEG_INFINITY;
    for &p in &zone_poly.vertices {
        let u = p.dot(axis_u);
        let v = p.dot(axis_v);
        u_min = u_min.min(u);
        u_max = u_max.max(u);
        v_min = v_min.min(v);
        v_max = v_max.max(v);
    }

    let cross_w = fill.cross_aisle_width_m.max(fill.aisle_width_m);
    let u_start = u_min + cross_w;
    let u_end = u_max - cross_w;
    if u_end - u_start < rack.bay_width_m {
        return Ok(());
    }

    let pitch_v = if rack.back_to_back {
        2.0 * rack.rack_depth_m + rack.flue_gap_m + fill.aisle_width_m
    } else {
        rack.rack_depth_m + fill.aisle_width_m
    };

    let aisle_v_start = v_min + rack.rack_depth_m + 0.5 * fill.aisle_width_m;
    let mut aisle_v = aisle_v_start;
    let mut local_aisle_idx = 0usize;

    let mut cross_u_positions = vec![u_min + 0.5 * cross_w];
    let mut bay_u_centers = Vec::new();
    let interval = fill.cross_aisle_interval_bays.max(1) as usize;
    let mut cur_u = u_start;
    let mut bays_since_cross = 0usize;
    while cur_u + rack.bay_width_m <= u_end + 1e-4 {
        bay_u_centers.push(cur_u + 0.5 * rack.bay_width_m);
        cur_u += rack.bay_width_m;
        bays_since_cross += 1;
        if bays_since_cross == interval && cur_u + cross_w + rack.bay_width_m <= u_end + 1e-4 {
            cross_u_positions.push(cur_u + 0.5 * cross_w);
            cur_u += cross_w;
            bays_since_cross = 0;
        }
    }
    cross_u_positions.push(cur_u + 0.5 * cross_w);

    let mut cross_aisle_nodes: Vec<Vec<(f32, NodeId)>> = vec![Vec::new(); cross_u_positions.len()];

    while aisle_v + 0.5 * fill.aisle_width_m + rack.rack_depth_m <= v_max + 1e-4 {
        let aisle_id = AisleId::new(topology.aisles.len() as u32);
        let aisle_cg = alloc_cg();
        let aisle_label = format!("{}-{}{:02}", zone_label, spec.addressing.aisle_prefix, local_aisle_idx);

        let dir_policy = match fill.aisle_direction {
            AisleDirectionPolicy::AlternatingOneWay => {
                if local_aisle_idx.is_multiple_of(2) {
                    AisleDirectionPolicy::AllForward
                } else {
                    AisleDirectionPolicy::AllReverse
                }
            }
            other => other,
        };

        let mut aisle_nodes: Vec<(f32, NodeId, bool)> = Vec::new();
        for (ci, &cu) in cross_u_positions.iter().enumerate() {
            let p = axis_u.scale(cu).add_vec(axis_v.scale(aisle_v));
            if point_is_free(p, building_poly, exclusions, pillar_obbs, pillar_circles, 0.4) {
                let nid = push_graph_node(
                    topology,
                    p,
                    Some(theta),
                    NodeKind::AisleGate,
                    aisle_id,
                    u16::MAX,
                    alloc_cg(),
                );
                cross_aisle_nodes[ci].push((aisle_v, nid));
                aisle_nodes.push((cu, nid, true));
            }
        }

        let mut bay_node_map = Vec::with_capacity(bay_u_centers.len());
        let mut aisle_bay_nodes = Vec::new();
        for (b_idx, &bu) in bay_u_centers.iter().enumerate() {
            let p = axis_u.scale(bu).add_vec(axis_v.scale(aisle_v));
            if point_is_free(p, building_poly, exclusions, pillar_obbs, pillar_circles, 0.4) {
                let nid = push_graph_node(
                    topology,
                    p,
                    Some(theta),
                    NodeKind::BayAlignment,
                    aisle_id,
                    b_idx as u16,
                    aisle_cg,
                );
                aisle_nodes.push((bu, nid, false));
                aisle_bay_nodes.push(nid);
                bay_node_map.push(Some(nid));
            } else {
                bay_node_map.push(None);
            }
        }

        aisle_nodes.sort_by(|a, b| a.0.total_cmp(&b.0));
        let mut gate_south = NodeId::INVALID;
        let mut gate_north = NodeId::INVALID;
        for &( _, nid, is_gate) in &aisle_nodes {
            if is_gate {
                if !gate_south.is_valid() {
                    gate_south = nid;
                }
                gate_north = nid;
            }
        }

        let mut segment_bays = 0usize;
        for pair in aisle_nodes.windows(2) {
            let (u0, n0, _) = pair[0];
            let (u1, n1, _) = pair[1];
            let dist = (u1 - u0).abs();
            if dist < 1e-3 {
                continue;
            }
            let p0 = topology.nodes[n0.index()].pos;
            let p1 = topology.nodes[n1.index()].pos;
            let mid = p0.add_vec(p1).scale(0.5);
            if !point_is_free(mid, building_poly, exclusions, pillar_obbs, pillar_circles, 0.3) {
                continue;
            }
            let speed = spec.traffic_policy.rack_aisle_speed_limit_mps;
            let pen = spec.traffic_policy.rack_aisle_transit_penalty;
            match dir_policy {
                AisleDirectionPolicy::AllForward => {
                    push_graph_edge(
                        topology,
                        n0,
                        n1,
                        dist,
                        EdgeKind::RackAisle,
                        fill.aisle_width_m,
                        speed,
                        pen,
                        aisle_id,
                        aisle_cg,
                    );
                }
                AisleDirectionPolicy::AllReverse => {
                    push_graph_edge(
                        topology,
                        n1,
                        n0,
                        dist,
                        EdgeKind::RackAisle,
                        fill.aisle_width_m,
                        speed,
                        pen,
                        aisle_id,
                        aisle_cg,
                    );
                }
                AisleDirectionPolicy::TwoWaySplit | AisleDirectionPolicy::AlternatingOneWay => {
                    push_graph_edge(
                        topology,
                        n0,
                        n1,
                        dist,
                        EdgeKind::RackAisle,
                        fill.aisle_width_m,
                        speed,
                        pen,
                        aisle_id,
                        aisle_cg,
                    );
                    push_graph_edge(
                        topology,
                        n1,
                        n0,
                        dist,
                        EdgeKind::RackAisle,
                        fill.aisle_width_m,
                        speed,
                        pen,
                        aisle_id,
                        aisle_cg,
                    );
                }
            }
            segment_bays += 1;
        }

        let sides = if rack.back_to_back || local_aisle_idx == 0 {
            [RackAccessSide::Right, RackAccessSide::Left]
        } else {
            [RackAccessSide::Right, RackAccessSide::Right]
        };
        let side_count = if rack.back_to_back { 2 } else { 1 };

        for &side in sides.iter().take(side_count) {
            let (row_v, face_normal) = match side {
                RackAccessSide::Right => (
                    aisle_v - 0.5 * fill.aisle_width_m - 0.5 * rack.rack_depth_m,
                    axis_v,
                ),
                RackAccessSide::Left => (
                    aisle_v + 0.5 * fill.aisle_width_m + 0.5 * rack.rack_depth_m,
                    axis_v.scale(-1.0),
                ),
            };

            let rack_row_id = RackRowId::new(racks.len() as u32);
            let bay_start = bays.len() as u32;
            let mut row_bay_count = 0u32;
            let mut upright_u_positions = FxHashSet::default();

            for (b_idx, &bu) in bay_u_centers.iter().enumerate() {
                let Some(approach_node) = bay_node_map[b_idx] else {
                    continue;
                };
                let center = axis_u.scale(bu).add_vec(axis_v.scale(row_v));
                let bay_obb = Obb2::from_sincos(
                    center,
                    Vec2::new(0.5 * rack.bay_width_m, 0.5 * rack.rack_depth_m),
                    sin_t,
                    cos_t,
                );
                let aisle_clearance_center =
                    axis_u.scale(bu).add_vec(axis_v.scale(aisle_v));
                let aisle_turn_obb = Obb2::from_sincos(
                    aisle_clearance_center,
                    Vec2::new(0.5 * rack.bay_width_m + 0.5, 0.5 * fill.aisle_width_m - 0.1),
                    sin_t,
                    cos_t,
                );
                if !zone_poly.contains_obb(bay_obb)
                    || !building_poly.contains_obb(bay_obb)
                    || obb_hits_obstacles(
                        bay_obb,
                        exclusions,
                        pillar_obbs,
                        pillar_circles,
                        fill.pillar_clearance_m,
                    )
                    || obb_hits_obstacles(
                        aisle_turn_obb,
                        exclusions,
                        pillar_obbs,
                        pillar_circles,
                        0.15,
                    )
                {
                    continue;
                }

                let bay_id = BayId::new(bays.len() as u32);
                let face_center = center.add_vec(face_normal.scale(0.5 * rack.rack_depth_m));
                let approach_yaw = atan2_f32(-face_normal.y, -face_normal.x);
                let slot_start = slots.len() as u32;
                let pallets_per_bay = rack.pallets_per_bay.max(1);
                let slot_w = rack.bay_width_m / pallets_per_bay as f32;

                for (lvl_idx, (&lvl_z, &lvl_clr)) in rack
                    .level_heights_m
                    .iter()
                    .zip(rack.level_clearances_m.iter())
                    .enumerate()
                {
                    for p_idx in 0..pallets_per_bay {
                        let local_u = (p_idx as f32 + 0.5) * slot_w - 0.5 * rack.bay_width_m;
                        let sp = center.add_vec(axis_u.scale(local_u));
                        let side_tag = match side {
                            RackAccessSide::Right => "R",
                            RackAccessSide::Left => "L",
                        };
                        let addr = format!(
                            "{}{}{}{}{:02}{}{}{:02}{}{}{}{}",
                            zone_label,
                            spec.addressing.prefix_separator,
                            spec.addressing.aisle_prefix,
                            local_aisle_idx,
                            b_idx,
                            side_tag,
                            spec.addressing.level_prefix,
                            lvl_idx,
                            spec.addressing.prefix_separator,
                            spec.addressing.slot_prefix,
                            p_idx,
                            ""
                        );
                        let sid = push_slot(
                            slots,
                            SlotInsert {
                                pos: sp,
                                z: lvl_z,
                                approach_yaw,
                                approach_node,
                                bay_id,
                                aisle_id,
                                zone_id,
                                lane_id: LaneId::INVALID,
                                dock_id: DockId::INVALID,
                                level_index: lvl_idx as u8,
                                slot_in_bay: p_idx,
                                lane_depth: 0,
                                clearance_h: lvl_clr,
                                max_weight_kg: rack.max_weight_per_slot_kg,
                                width_m: slot_w,
                                depth_m: rack.rack_depth_m,
                                access_kind: SlotAccessKind::DirectRack,
                                blocked_by_slot: SlotId::INVALID,
                                address: addr,
                            },
                        );
                        slots.rack_slot_ids.push(sid);
                    }
                }

                let left_edge_key = ((bu - 0.5 * rack.bay_width_m) * 100.0).round() as i32;
                let right_edge_key = ((bu + 0.5 * rack.bay_width_m) * 100.0).round() as i32;
                for edge_key in [left_edge_key, right_edge_key] {
                    if upright_u_positions.insert(edge_key) {
                        let eu = edge_key as f32 * 0.01;
                        let up_center = axis_u.scale(eu).add_vec(axis_v.scale(row_v));
                        uprights.push(Obb2::from_sincos(
                            up_center,
                            Vec2::new(0.5 * rack.upright_width_m, 0.5 * rack.upright_depth_m.min(rack.rack_depth_m)),
                            sin_t,
                            cos_t,
                        ));
                    }
                }

                let slot_count = slots.len() as u32 - slot_start;
                bays.push(CompiledBay {
                    id: bay_id,
                    rack_row_id,
                    aisle_id,
                    zone_id,
                    bay_index_in_aisle: b_idx as u16,
                    center,
                    face_center,
                    face_normal,
                    approach_yaw,
                    approach_node,
                    bay_width_m: rack.bay_width_m,
                    rack_depth_m: rack.rack_depth_m,
                    beam_height_m: rack.beam_height_m,
                    obb: bay_obb,
                    level_count: rack.level_heights_m.len() as u8,
                    pallets_per_bay,
                    slot_start,
                    slot_count,
                });
                row_bay_count += 1;
            }

            if row_bay_count > 0 {
                racks.push(CompiledRackRow {
                    id: rack_row_id,
                    zone_id,
                    aisle_id,
                    origin: axis_u.scale(u_start).add_vec(axis_v.scale(row_v)),
                    axis_dir: axis_u,
                    face_normal,
                    access_side: side,
                    bay_start,
                    bay_count: row_bay_count,
                    rack_depth_m: rack.rack_depth_m,
                    beam_height_m: rack.beam_height_m,
                });
            }
        }

        if segment_bays > 0 || !aisle_bay_nodes.is_empty() {
            let start_pos = if gate_south.is_valid() {
                topology.nodes[gate_south.index()].pos
            } else {
                axis_u.scale(u_start).add_vec(axis_v.scale(aisle_v))
            };
            let end_pos = if gate_north.is_valid() {
                topology.nodes[gate_north.index()].pos
            } else {
                axis_u.scale(u_end).add_vec(axis_v.scale(aisle_v))
            };
            topology.aisles.push(AisleMeta {
                id: aisle_id,
                label: aisle_label,
                start_pos,
                end_pos,
                axis_dir: axis_u,
                width_m: fill.aisle_width_m,
                length_m: start_pos.distance(end_pos),
                direction: dir_policy,
                gate_south,
                gate_north,
                bay_nodes: aisle_bay_nodes,
                conflict_group: aisle_cg,
                is_open_both_ends: gate_south.is_valid()
                    && gate_north.is_valid()
                    && gate_south != gate_north,
            });
        }

        aisle_v += pitch_v;
        local_aisle_idx += 1;
    }

    for mut col in cross_aisle_nodes {
        col.sort_by(|a, b| a.0.total_cmp(&b.0));
        for pair in col.windows(2) {
            let n0 = pair[0].1;
            let n1 = pair[1].1;
            let p0 = topology.nodes[n0.index()].pos;
            let p1 = topology.nodes[n1.index()].pos;
            let dist = p0.distance(p1);
            if dist < 1e-3 {
                continue;
            }
            let cg = alloc_cg();
            let speed = spec.traffic_policy.cross_aisle_speed_limit_mps;
            push_graph_edge(
                topology,
                n0,
                n1,
                dist,
                EdgeKind::CrossAisle,
                cross_w,
                speed,
                0.0,
                AisleId::INVALID,
                cg,
            );
            push_graph_edge(
                topology,
                n1,
                n0,
                dist,
                EdgeKind::CrossAisle,
                cross_w,
                speed,
                0.0,
                AisleId::INVALID,
                cg,
            );
        }
    }

    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn compile_explicit_rack_row(
    zone_id: ZoneId,
    exp: &crate::spec::ExplicitRackRowSpec,
    spec: &LayoutSpec,
    racks: &mut Vec<CompiledRackRow>,
    bays: &mut Vec<CompiledBay>,
    uprights: &mut Vec<Obb2>,
    slots: &mut SlotRegistry,
    topology: &mut TopologyGraph,
    alloc_cg: &mut impl FnMut() -> ConflictGroupId,
) {
    let yaw = exp.yaw_deg.to_radians();
    let (sin_t, cos_t) = sincos_f32(yaw);
    let axis_u = Vec2::new(cos_t, sin_t);
    let axis_v = Vec2::new(-sin_t, cos_t);
    let face_normal = match exp.access_side {
        RackAccessSide::Left => axis_v,
        RackAccessSide::Right => axis_v.scale(-1.0),
    };
    let origin = Vec2::from_array(exp.origin);
    let rack = &exp.rack;
    let rack_row_id = RackRowId::new(racks.len() as u32);
    let aisle_id = AisleId::new(topology.aisles.len() as u32);
    let aisle_cg = alloc_cg();
    let bay_start = bays.len() as u32;
    let approach_yaw = atan2_f32(-face_normal.y, -face_normal.x);

    let mut aisle_bay_nodes = Vec::with_capacity(exp.bay_count as usize);
    let half_aisle = 0.5 * exp.aisle_width_m;
    let gate_s_pos = origin
        .add_vec(face_normal.scale(0.5 * rack.rack_depth_m + half_aisle))
        .sub_vec(axis_u.scale(1.0));
    let gate_n_pos = origin
        .add_vec(axis_u.scale(exp.bay_count as f32 * rack.bay_width_m + 1.0))
        .add_vec(face_normal.scale(0.5 * rack.rack_depth_m + half_aisle));
    let gate_south = push_graph_node(
        topology,
        gate_s_pos,
        Some(yaw),
        NodeKind::AisleGate,
        aisle_id,
        u16::MAX,
        alloc_cg(),
    );
    let gate_north = push_graph_node(
        topology,
        gate_n_pos,
        Some(yaw),
        NodeKind::AisleGate,
        aisle_id,
        u16::MAX,
        alloc_cg(),
    );

    for b in 0..exp.bay_count {
        let bu = (b as f32 + 0.5) * rack.bay_width_m;
        let center = origin.add_vec(axis_u.scale(bu));
        let face_center = center.add_vec(face_normal.scale(0.5 * rack.rack_depth_m));
        let approach_pos = face_center.add_vec(face_normal.scale(half_aisle));
        let approach_node = push_graph_node(
            topology,
            approach_pos,
            Some(yaw),
            NodeKind::BayAlignment,
            aisle_id,
            b,
            aisle_cg,
        );
        aisle_bay_nodes.push(approach_node);

        let bay_id = BayId::new(bays.len() as u32);
        let slot_start = slots.len() as u32;
        let pallets_per_bay = rack.pallets_per_bay.max(1);
        let slot_w = rack.bay_width_m / pallets_per_bay as f32;
        for (lvl_idx, (&lvl_z, &lvl_clr)) in rack
            .level_heights_m
            .iter()
            .zip(rack.level_clearances_m.iter())
            .enumerate()
        {
            for p_idx in 0..pallets_per_bay {
                let local_u = (p_idx as f32 + 0.5) * slot_w - 0.5 * rack.bay_width_m;
                let sp = center.add_vec(axis_u.scale(local_u));
                let addr = format!("{}-B{:02}-L{:02}-P{}", exp.id, b, lvl_idx, p_idx);
                let sid = push_slot(
                    slots,
                    SlotInsert {
                        pos: sp,
                        z: lvl_z,
                        approach_yaw,
                        approach_node,
                        bay_id,
                        aisle_id,
                        zone_id,
                        lane_id: LaneId::INVALID,
                        dock_id: DockId::INVALID,
                        level_index: lvl_idx as u8,
                        slot_in_bay: p_idx,
                        lane_depth: 0,
                        clearance_h: lvl_clr,
                        max_weight_kg: rack.max_weight_per_slot_kg,
                        width_m: slot_w,
                        depth_m: rack.rack_depth_m,
                        access_kind: SlotAccessKind::DirectRack,
                        blocked_by_slot: SlotId::INVALID,
                        address: addr,
                    },
                );
                slots.rack_slot_ids.push(sid);
            }
        }

        for edge_sign in [-0.5f32, 0.5f32] {
            if b > 0 && edge_sign < 0.0 {
                continue;
            }
            let up_pos = center.add_vec(axis_u.scale(edge_sign * rack.bay_width_m));
            uprights.push(Obb2::from_sincos(
                up_pos,
                Vec2::new(
                    0.5 * rack.upright_width_m,
                    0.5 * rack.upright_depth_m.min(rack.rack_depth_m),
                ),
                sin_t,
                cos_t,
            ));
        }

        let bay_obb = Obb2::from_sincos(
            center,
            Vec2::new(0.5 * rack.bay_width_m, 0.5 * rack.rack_depth_m),
            sin_t,
            cos_t,
        );
        bays.push(CompiledBay {
            id: bay_id,
            rack_row_id,
            aisle_id,
            zone_id,
            bay_index_in_aisle: b,
            center,
            face_center,
            face_normal,
            approach_yaw,
            approach_node,
            bay_width_m: rack.bay_width_m,
            rack_depth_m: rack.rack_depth_m,
            beam_height_m: rack.beam_height_m,
            obb: bay_obb,
            level_count: rack.level_heights_m.len() as u8,
            pallets_per_bay,
            slot_start,
            slot_count: slots.len() as u32 - slot_start,
        });
    }

    let mut chain = Vec::with_capacity(aisle_bay_nodes.len() + 2);
    chain.push(gate_south);
    chain.extend_from_slice(&aisle_bay_nodes);
    chain.push(gate_north);
    for pair in chain.windows(2) {
        let dist = topology.nodes[pair[0].index()]
            .pos
            .distance(topology.nodes[pair[1].index()].pos);
        let speed = spec.traffic_policy.rack_aisle_speed_limit_mps;
        let pen = spec.traffic_policy.rack_aisle_transit_penalty;
        push_graph_edge(
            topology,
            pair[0],
            pair[1],
            dist,
            EdgeKind::RackAisle,
            exp.aisle_width_m,
            speed,
            pen,
            aisle_id,
            aisle_cg,
        );
        push_graph_edge(
            topology,
            pair[1],
            pair[0],
            dist,
            EdgeKind::RackAisle,
            exp.aisle_width_m,
            speed,
            pen,
            aisle_id,
            aisle_cg,
        );
    }

    let start_pos = topology.nodes[gate_south.index()].pos;
    let end_pos = topology.nodes[gate_north.index()].pos;
    topology.aisles.push(AisleMeta {
        id: aisle_id,
        label: exp.id.clone(),
        start_pos,
        end_pos,
        axis_dir: axis_u,
        width_m: exp.aisle_width_m,
        length_m: start_pos.distance(end_pos),
        direction: AisleDirectionPolicy::TwoWaySplit,
        gate_south,
        gate_north,
        bay_nodes: aisle_bay_nodes,
        conflict_group: aisle_cg,
        is_open_both_ends: true,
    });

    racks.push(CompiledRackRow {
        id: rack_row_id,
        zone_id,
        aisle_id,
        origin,
        axis_dir: axis_u,
        face_normal,
        access_side: exp.access_side,
        bay_start,
        bay_count: exp.bay_count as u32,
        rack_depth_m: rack.rack_depth_m,
        beam_height_m: rack.beam_height_m,
    });
}

fn compile_highway(
    hw: &crate::spec::HighwaySpec,
    topology: &mut TopologyGraph,
    alloc_cg: &mut impl FnMut() -> ConflictGroupId,
) {
    let start = Vec2::from_array(hw.start);
    let end = Vec2::from_array(hw.end);
    let total_len = start.distance(end);
    if total_len < 0.5 {
        return;
    }
    let dir = end.sub_vec(start).scale(1.0 / total_len);
    let yaw = atan2_f32(dir.y, dir.x);
    let segs = ((total_len / 12.0).ceil() as usize).max(1);
    let mut prev = NodeId::INVALID;
    for s in 0..=segs {
        let p = start.add_vec(dir.scale(total_len * (s as f32 / segs as f32)));
        let nid = find_or_push_junction(topology, p, yaw, 1.5, alloc_cg);
        if prev.is_valid() && prev != nid {
            let d = topology.nodes[prev.index()]
                .pos
                .distance(topology.nodes[nid.index()].pos);
            let cg = alloc_cg();
            push_graph_edge(
                topology,
                prev,
                nid,
                d,
                EdgeKind::Highway,
                hw.width_m,
                hw.speed_limit_mps,
                0.0,
                AisleId::INVALID,
                cg,
            );
            if hw.bidirectional {
                push_graph_edge(
                    topology,
                    nid,
                    prev,
                    d,
                    EdgeKind::Highway,
                    hw.width_m,
                    hw.speed_limit_mps,
                    0.0,
                    AisleId::INVALID,
                    cg,
                );
            }
        }
        prev = nid;
    }
}

fn find_or_push_junction(
    topology: &mut TopologyGraph,
    pos: Vec2,
    yaw: f32,
    snap_radius: f32,
    alloc_cg: &mut impl FnMut() -> ConflictGroupId,
) -> NodeId {
    let r2 = snap_radius * snap_radius;
    for n in &topology.nodes {
        if matches!(n.kind, NodeKind::HighwayJunction | NodeKind::AisleGate)
            && n.pos.distance_sq(pos) <= r2
        {
            return n.id;
        }
    }
    push_graph_node(
        topology,
        pos,
        Some(yaw),
        NodeKind::HighwayJunction,
        AisleId::INVALID,
        u16::MAX,
        alloc_cg(),
    )
}

fn connect_cross_aisle_network(
    topology: &mut TopologyGraph,
    spec: &LayoutSpec,
    building_poly: &Polygon2,
    exclusions: &[Polygon2],
) {
    let junctions: Vec<NodeId> = topology
        .nodes
        .iter()
        .filter(|n| matches!(n.kind, NodeKind::HighwayJunction | NodeKind::AisleGate))
        .map(|n| n.id)
        .collect();
    if junctions.len() < 2 {
        return;
    }
    let mut existing = FxHashSet::default();
    let n_total = topology.nodes.len();
    let mut parent: Vec<usize> = (0..n_total).collect();
    fn find(parent: &mut [usize], mut x: usize) -> usize {
        while parent[x] != x {
            parent[x] = parent[parent[x]];
            x = parent[x];
        }
        x
    }
    fn unite(parent: &mut [usize], a: usize, b: usize) {
        let ra = find(parent, a);
        let rb = find(parent, b);
        if ra != rb {
            parent[ra] = rb;
        }
    }

    for e in &topology.edges {
        existing.insert((e.from.0, e.to.0));
        unite(&mut parent, e.from.index(), e.to.index());
    }

    let max_link_dist = 24.0f32;
    let speed = spec.traffic_policy.highway_speed_limit_mps;
    let mut next_cg = topology.nodes.len() as u32 + 10_000;

    let mut link_pair = |topology: &mut TopologyGraph,
                         existing: &mut FxHashSet<(u32, u32)>,
                         parent: &mut [usize],
                         u: NodeId,
                         v: NodeId,
                         d: f32| {
        let cg = ConflictGroupId::new(next_cg);
        next_cg += 1;
        push_graph_edge(
            topology,
            u,
            v,
            d,
            EdgeKind::CrossAisle,
            4.5,
            speed,
            0.0,
            AisleId::INVALID,
            cg,
        );
        push_graph_edge(
            topology,
            v,
            u,
            d,
            EdgeKind::CrossAisle,
            4.5,
            speed,
            0.0,
            AisleId::INVALID,
            cg,
        );
        existing.insert((u.0, v.0));
        existing.insert((v.0, u.0));
        unite(parent, u.index(), v.index());
    };

    for &u in &junctions {
        let pu = topology.nodes[u.index()].pos;
        let mut best: Option<(f32, NodeId)> = None;
        for &v in &junctions {
            if u == v || existing.contains(&(u.0, v.0)) {
                continue;
            }
            if topology.nodes[u.index()].kind == NodeKind::AisleGate
                && topology.nodes[v.index()].kind == NodeKind::AisleGate
            {
                continue;
            }
            let pv = topology.nodes[v.index()].pos;
            let d = pu.distance(pv);
            if d > max_link_dist {
                continue;
            }
            let mid = pu.add_vec(pv).scale(0.5);
            if !building_poly.contains_point(mid)
                || exclusions.iter().any(|ex| ex.contains_point(mid))
            {
                continue;
            }
            if best.is_none_or(|(bd, _)| d < bd) {
                best = Some((d, v));
            }
        }
        if let Some((d, v)) = best {
            link_pair(topology, &mut existing, &mut parent, u, v, d);
        }
    }

    loop {
        let mut best_bridge: Option<(f32, NodeId, NodeId)> = None;
        for &u in &junctions {
            let ru = find(&mut parent, u.index());
            let pu = topology.nodes[u.index()].pos;
            for &v in &junctions {
                let rv = find(&mut parent, v.index());
                if ru == rv {
                    continue;
                }
                let pv = topology.nodes[v.index()].pos;
                let d = pu.distance(pv);
                let mid = pu.add_vec(pv).scale(0.5);
                if !building_poly.contains_point(mid)
                    || exclusions.iter().any(|ex| ex.contains_point(mid))
                {
                    continue;
                }
                if best_bridge.is_none_or(|(bd, _, _)| d < bd) {
                    best_bridge = Some((d, u, v));
                }
            }
        }
        match best_bridge {
            Some((d, u, v)) => link_pair(topology, &mut existing, &mut parent, u, v, d),
            None => break,
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn add_node_and_connect(
    topology: &mut TopologyGraph,
    pos: Vec2,
    yaw_hint: Option<f32>,
    node_kind: NodeKind,
    edge_kind: EdgeKind,
    speed_limit: f32,
    cg: ConflictGroupId,
    building_poly: &Polygon2,
) -> NodeId {
    let mut target = NodeId::INVALID;
    let mut best_d2 = f32::INFINITY;
    for n in &topology.nodes {
        let priority = matches!(
            n.kind,
            NodeKind::HighwayJunction | NodeKind::AisleGate | NodeKind::CrossAisleJunction
        );
        let d2 = n.pos.distance_sq(pos) * if priority { 1.0 } else { 4.0 };
        if d2 < best_d2 {
            let mid = n.pos.add_vec(pos).scale(0.5);
            if building_poly.contains_point(mid) {
                best_d2 = d2;
                target = n.id;
            }
        }
    }

    let nid = push_graph_node(
        topology,
        pos,
        yaw_hint,
        node_kind,
        AisleId::INVALID,
        u16::MAX,
        cg,
    );
    if target.is_valid() {
        let dist = topology.nodes[target.index()].pos.distance(pos).max(0.1);
        push_graph_edge(
            topology,
            nid,
            target,
            dist,
            edge_kind,
            4.5,
            speed_limit,
            0.0,
            AisleId::INVALID,
            cg,
        );
        push_graph_edge(
            topology,
            target,
            nid,
            dist,
            edge_kind,
            4.5,
            speed_limit,
            0.0,
            AisleId::INVALID,
            cg,
        );
    }
    nid
}

fn push_graph_node(
    topology: &mut TopologyGraph,
    pos: Vec2,
    yaw_hint: Option<f32>,
    kind: NodeKind,
    aisle_id: AisleId,
    bay_index: u16,
    conflict_group: ConflictGroupId,
) -> NodeId {
    let id = NodeId::new(topology.nodes.len() as u32);
    topology.nodes.push(GraphNode {
        id,
        pos,
        yaw_hint: yaw_hint.unwrap_or(0.0),
        has_yaw_hint: yaw_hint.is_some(),
        kind,
        aisle_id,
        bay_index,
        conflict_group,
    });
    id
}

#[allow(clippy::too_many_arguments)]
fn push_graph_edge(
    topology: &mut TopologyGraph,
    from: NodeId,
    to: NodeId,
    length_m: f32,
    kind: EdgeKind,
    width_m: f32,
    speed_limit_mps: f32,
    transit_penalty: f32,
    aisle_id: AisleId,
    conflict_group: ConflictGroupId,
) -> EdgeId {
    let id = EdgeId::new(topology.edges.len() as u32);
    topology.edges.push(GraphEdge {
        id,
        from,
        to,
        length_m,
        kind,
        width_m,
        speed_limit_mps,
        transit_penalty,
        aisle_id,
        conflict_group,
    });
    id
}

struct SlotInsert {
    pos: Vec2,
    z: f32,
    approach_yaw: f32,
    approach_node: NodeId,
    bay_id: BayId,
    aisle_id: AisleId,
    zone_id: ZoneId,
    lane_id: LaneId,
    dock_id: DockId,
    level_index: u8,
    slot_in_bay: u8,
    lane_depth: u8,
    clearance_h: f32,
    max_weight_kg: f32,
    width_m: f32,
    depth_m: f32,
    access_kind: SlotAccessKind,
    blocked_by_slot: SlotId,
    address: String,
}

fn push_slot(reg: &mut SlotRegistry, ins: SlotInsert) -> SlotId {
    let id = SlotId::new(reg.len() as u32);
    reg.pos_x.push(ins.pos.x);
    reg.pos_y.push(ins.pos.y);
    reg.pos_z.push(ins.z);
    reg.approach_yaw.push(ins.approach_yaw);
    reg.approach_node.push(ins.approach_node);
    reg.bay_id.push(ins.bay_id);
    reg.aisle_id.push(ins.aisle_id);
    reg.zone_id.push(ins.zone_id);
    reg.lane_id.push(ins.lane_id);
    reg.dock_id.push(ins.dock_id);
    reg.level_index.push(ins.level_index);
    reg.slot_in_bay.push(ins.slot_in_bay);
    reg.lane_depth.push(ins.lane_depth);
    reg.clearance_h.push(ins.clearance_h);
    reg.max_weight_kg.push(ins.max_weight_kg);
    reg.width_m.push(ins.width_m);
    reg.depth_m.push(ins.depth_m);
    reg.access_kind.push(ins.access_kind);
    reg.blocked_by_slot.push(ins.blocked_by_slot);
    reg.unblocks_slot.push(SlotId::INVALID);
    reg.address_index.insert(ins.address.clone(), id);
    reg.addresses.push(ins.address);
    id
}

fn point_is_free(
    p: Vec2,
    building: &Polygon2,
    exclusions: &[Polygon2],
    pillar_obbs: &[Obb2],
    pillar_circles: &[(Vec2, f32)],
    margin: f32,
) -> bool {
    if !building.contains_point(p) {
        return false;
    }
    for ex in exclusions {
        if ex.contains_point(p) {
            return false;
        }
    }
    for &obb in pillar_obbs {
        if obb.signed_distance_to_point(p) <= margin {
            return false;
        }
    }
    for &(c, r) in pillar_circles {
        if p.distance_sq(c) <= (r + margin) * (r + margin) {
            return false;
        }
    }
    true
}

fn obb_hits_obstacles(
    obb: Obb2,
    exclusions: &[Polygon2],
    pillar_obbs: &[Obb2],
    pillar_circles: &[(Vec2, f32)],
    clearance: f32,
) -> bool {
    let expanded = Obb2::from_sincos(
        obb.center,
        Vec2::new(obb.half_extents.x + clearance, obb.half_extents.y + clearance),
        obb.sin,
        obb.cos,
    );
    for ex in exclusions {
        if ex.intersects_obb(expanded) {
            return true;
        }
    }
    for &p in pillar_obbs {
        if expanded.intersects_obb(p) {
            return true;
        }
    }
    for &(c, r) in pillar_circles {
        if expanded.intersects_circle(c, r) {
            return true;
        }
    }
    false
}

fn rasterize_static_sdf(
    bounds: Aabb2,
    resolution_m: f32,
    building: &Polygon2,
    exclusions: &[Polygon2],
    pillar_obbs: &[Obb2],
    pillar_circles: &[(Vec2, f32)],
    uprights: &[Obb2],
) -> Result<StaticSdf2D, SchemaError> {
    let size = bounds.size();
    let width = ((size.x / resolution_m).ceil() as usize).max(2);
    let height = ((size.y / resolution_m).ceil() as usize).max(2);
    let mut solid = vec![false; width * height];

    for y in 0..height {
        let wy = bounds.min.y + (y as f32 + 0.5) * resolution_m;
        let row = y * width;
        for x in 0..width {
            let wx = bounds.min.x + (x as f32 + 0.5) * resolution_m;
            let p = Vec2::new(wx, wy);
            let mut is_solid = !building.contains_point(p);
            if !is_solid {
                for ex in exclusions {
                    if ex.contains_point(p) {
                        is_solid = true;
                        break;
                    }
                }
            }
            solid[row + x] = is_solid;
        }
    }

    let inv = 1.0 / resolution_m;
    let mark_obb = |solid: &mut [bool], obb: Obb2| {
        let a = obb.aabb();
        let x0 = (((a.min.x - bounds.min.x) * inv).floor() as isize).clamp(0, width as isize - 1)
            as usize;
        let y0 = (((a.min.y - bounds.min.y) * inv).floor() as isize).clamp(0, height as isize - 1)
            as usize;
        let x1 = (((a.max.x - bounds.min.x) * inv).ceil() as isize).clamp(0, width as isize - 1)
            as usize;
        let y1 = (((a.max.y - bounds.min.y) * inv).ceil() as isize).clamp(0, height as isize - 1)
            as usize;
        for y in y0..=y1 {
            let wy = bounds.min.y + (y as f32 + 0.5) * resolution_m;
            let row = y * width;
            for x in x0..=x1 {
                let wx = bounds.min.x + (x as f32 + 0.5) * resolution_m;
                if obb.signed_distance_to_point(Vec2::new(wx, wy)) <= 0.5 * resolution_m {
                    solid[row + x] = true;
                }
            }
        }
    };

    for &obb in pillar_obbs {
        mark_obb(&mut solid, obb);
    }
    for &up in uprights {
        mark_obb(&mut solid, up);
    }
    for &(c, r) in pillar_circles {
        let x0 = (((c.x - r - bounds.min.x) * inv).floor() as isize).clamp(0, width as isize - 1)
            as usize;
        let y0 = (((c.y - r - bounds.min.y) * inv).floor() as isize).clamp(0, height as isize - 1)
            as usize;
        let x1 = (((c.x + r - bounds.min.x) * inv).ceil() as isize).clamp(0, width as isize - 1)
            as usize;
        let y1 = (((c.y + r - bounds.min.y) * inv).ceil() as isize).clamp(0, height as isize - 1)
            as usize;
        let rr = (r + 0.5 * resolution_m) * (r + 0.5 * resolution_m);
        for y in y0..=y1 {
            let wy = bounds.min.y + (y as f32 + 0.5) * resolution_m;
            let row = y * width;
            for x in x0..=x1 {
                let wx = bounds.min.x + (x as f32 + 0.5) * resolution_m;
                if Vec2::new(wx, wy).distance_sq(c) <= rr {
                    solid[row + x] = true;
                }
            }
        }
    }

    StaticSdf2D::build_from_occupancy(bounds, resolution_m, &solid, width, height)
}

fn resolve_fleet_spawns(
    spec: &LayoutSpec,
    parking_bays: &[CompiledParkingBay],
    topology: &TopologyGraph,
) -> Result<Vec<FleetSpawnResolved>, SchemaError> {
    let mut out = Vec::new();
    let mut parking_cursor = 0usize;
    let mut node_cursor = 0usize;

    for group in &spec.fleet {
        let (arch_idx, _) =
            spec.find_vehicle(&group.vehicle_id)
                .ok_or_else(|| SchemaError::UnknownReference {
                    kind: "vehicle",
                    id: group.vehicle_id.clone(),
                })?;
        let soc_min = group.initial_soc_min.unwrap_or(0.65).clamp(0.15, 1.0);
        let soc_max = group.initial_soc_max.unwrap_or(1.0).clamp(soc_min, 1.0);

        for i in 0..group.count {
            let frac = if group.count <= 1 {
                1.0
            } else {
                i as f32 / (group.count - 1) as f32
            };
            let soc = soc_min + frac * (soc_max - soc_min);

            let pose = if let Some(&p) = group.explicit_spawns.get(i as usize) {
                p
            } else if parking_cursor < parking_bays.len() {
                let p = parking_bays[parking_cursor].pose;
                parking_cursor += 1;
                p
            } else if !topology.nodes.is_empty() {
                let n = &topology.nodes[node_cursor % topology.nodes.len()];
                node_cursor += 1;
                Pose2D::new(n.pos.x, n.pos.y, n.yaw_hint)
            } else {
                Pose2D::default()
            };

            out.push(FleetSpawnResolved {
                vehicle_archetype_idx: arch_idx as u16,
                spawn_pose: pose,
                initial_soc: soc,
            });
        }
    }

    Ok(out)
}

fn build_render_chunks(
    bounds: Aabb2,
    bays: &[CompiledBay],
    chunk_size_m: f32,
) -> Vec<RenderChunkMeta> {
    let size = bounds.size();
    let cols = ((size.x / chunk_size_m).ceil() as usize).max(1);
    let rows = ((size.y / chunk_size_m).ceil() as usize).max(1);
    let mut buckets: Vec<Vec<u32>> = vec![Vec::new(); cols * rows];

    for (idx, bay) in bays.iter().enumerate() {
        let cx = (((bay.center.x - bounds.min.x) / chunk_size_m).floor() as isize)
            .clamp(0, cols as isize - 1) as usize;
        let cy = (((bay.center.y - bounds.min.y) / chunk_size_m).floor() as isize)
            .clamp(0, rows as isize - 1) as usize;
        buckets[cy * cols + cx].push(idx as u32);
    }

    let mut chunks = Vec::new();
    for (cid, bay_indices) in buckets.into_iter().enumerate() {
        if bay_indices.is_empty() {
            continue;
        }
        let mut aabb = Aabb2::EMPTY;
        let mut slot_count = 0u32;
        for &bi in &bay_indices {
            let bay = &bays[bi as usize];
            aabb.include_aabb(bay.obb.aabb());
            slot_count += bay.slot_count;
        }
        chunks.push(RenderChunkMeta {
            chunk_id: cid as u32,
            aabb,
            bay_indices,
            slot_count,
        });
    }
    chunks
}

fn compute_spec_hash(spec: &LayoutSpec) -> u64 {
    let bytes = serde_json::to_vec(spec).unwrap_or_default();
    let mut h: u64 = 0xcbf29ce484222325;
    for b in bytes {
        h ^= b as u64;
        h = h.wrapping_mul(0x100000001b3);
    }
    h
}

pub fn default_rack_spec(levels: usize) -> RackSpec {
    let mut level_heights_m = Vec::with_capacity(levels);
    let mut level_clearances_m = Vec::with_capacity(levels);
    for l in 0..levels {
        level_heights_m.push(l as f32 * 1.65);
        level_clearances_m.push(1.50);
    }
    RackSpec {
        bay_width_m: 2.70,
        rack_depth_m: 1.10,
        pallets_per_bay: 3,
        upright_width_m: 0.10,
        upright_depth_m: 1.10,
        beam_height_m: 0.12,
        flue_gap_m: 0.15,
        level_heights_m,
        level_clearances_m,
        max_weight_per_slot_kg: 1500.0,
        back_to_back: true,
    }
}
