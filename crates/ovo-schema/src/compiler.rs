use crate::error::SchemaError;
use crate::geom::{Aabb2, Obb2, Polygon2, Pose2D, Vec2, atan2_f32, sincos_f32};
use crate::ids::{
    AisleId, BayId, ChargerId, ConflictGroupId, DockId, EdgeId, LaneId, NodeId, ParkingBayId,
    RackRowId, SlotId, ZoneId,
};
use crate::sdf::{MAX_SDF_CELLS, StaticSdf2D};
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
    validate_spec_preflight(spec)?;

    let building_poly = Polygon2::from_arrays(&spec.building.boundary_polygon)
        .ok_or(SchemaError::InvalidBuildingPolygon)?;

    let bounds = building_poly.aabb.expand(1.0);
    let b_size = bounds.size();
    let est_w = ((b_size.x / spec.sdf_resolution_m).ceil() as usize).max(2);
    let est_h = ((b_size.y / spec.sdf_resolution_m).ceil() as usize).max(2);
    if est_w.saturating_mul(est_h) > MAX_SDF_CELLS {
        return Err(SchemaError::SdfGridTooLarge {
            width: est_w,
            height: est_h,
        });
    }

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

    let mut zone_cross_columns: Vec<Vec<Vec<NodeId>>> = Vec::new();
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
            &mut zone_cross_columns,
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
        )?;
    }

    let half_width = connector_half_width(spec);
    let mut divided_highways = Vec::new();
    for hw in &spec.highways {
        if let Some(dh) = compile_highway(
            hw,
            spec,
            &building_poly,
            &exclusions,
            &pillar_obbs,
            &pillar_circles,
            &bays,
            half_width,
            &mut topology,
            &mut alloc_cg,
        ) {
            divided_highways.push(dh);
        }
    }

    connect_highway_intersections(&mut topology, spec, &divided_highways, &mut alloc_cg);

    connect_cross_aisle_network(
        &mut topology,
        spec,
        &divided_highways,
        &zone_cross_columns,
        &building_poly,
        &exclusions,
        &pillar_obbs,
        &pillar_circles,
        &bays,
        &mut alloc_cg,
    );

    for pos in spec
        .parking_bays
        .iter()
        .map(|b| b.position)
        .chain(spec.chargers.iter().map(|c| c.position))
    {
        split_highway_at(&mut topology, Vec2::from_array(pos), None, &mut alloc_cg);
    }
    if !divided_highways.is_empty() {
        for d in &spec.docks {
            let pos = Vec2::from_array(d.position);
            if let Some(probe) = nearest_highway_point(&topology, pos, 12.0)
                && divided_highways.iter().any(|dh| {
                    crate::geom::point_segment_distance_sq(probe, dh.fwd_start, dh.fwd_end) < 0.25
                        || crate::geom::point_segment_distance_sq(probe, dh.rev_start, dh.rev_end)
                            < 0.25
                })
                && segment_is_clear(
                    pos,
                    probe,
                    &building_poly,
                    &exclusions,
                    &pillar_obbs,
                    &pillar_circles,
                    &bays,
                    half_width,
                )
            {
                split_highway_at(&mut topology, pos, Some(12.0), &mut alloc_cg);
            }
        }
    }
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
            (cg, alloc_cg()),
            &building_poly,
            &exclusions,
            &pillar_obbs,
            &pillar_circles,
            &bays,
            half_width,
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
        let count = d.slot_count;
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
            )?;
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
            (cg, alloc_cg()),
            &building_poly,
            &exclusions,
            &pillar_obbs,
            &pillar_circles,
            &bays,
            half_width,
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
            )?;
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
            (cg, alloc_cg()),
            &building_poly,
            &exclusions,
            &pillar_obbs,
            &pillar_circles,
            &bays,
            half_width,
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
            (cg, alloc_cg()),
            &building_poly,
            &exclusions,
            &pillar_obbs,
            &pillar_circles,
            &bays,
            half_width,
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

    // Index each slot once, including docks and staging lanes. Occupancy changes at runtime.
    let slot_centers: Vec<_> = (0..slots.len())
        .map(|i| Obb2::new(Vec2::new(slots.pos_x[i], slots.pos_y[i]), Vec2::ZERO, 0.0))
        .collect();
    let slot_center_grid = StaticSpatialGrid::build(bounds, 4.0, &slot_centers);

    let fleet_spawns = resolve_fleet_spawns(
        spec,
        &parking_bays,
        &topology,
        &building_poly,
        &static_sdf,
        &bay_obbs,
    )?;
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
        slot_center_grid,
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
    zone_cross_columns: &mut Vec<Vec<Vec<NodeId>>>,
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

    let n_bays = ((u_end - u_start) / rack.bay_width_m).ceil();
    let n_aisles = ((v_max - v_min) / pitch_v).ceil();
    if !n_bays.is_finite()
        || !n_aisles.is_finite()
        || n_bays >= u16::MAX as f32
        || n_aisles > u16::MAX as f32
        || u_start + rack.bay_width_m <= u_start
        || u_end + rack.bay_width_m <= u_end
        || aisle_v + pitch_v <= aisle_v
        || v_max + pitch_v <= v_max
    {
        return Err(SchemaError::InvalidDimension(
            "storage_extent",
            u_end - u_start,
        ));
    }
    let mut cross_u_positions = vec![u_min + 0.5 * cross_w];
    let mut bay_u_centers: Vec<(f32, usize)> = Vec::new();
    let interval = fill.cross_aisle_interval_bays.max(1) as usize;
    let mut cur_u = u_start;
    let mut bays_since_cross = 0usize;
    while cur_u + rack.bay_width_m <= u_end + 1e-4 {
        let seg_idx = cross_u_positions.len() - 1;
        bay_u_centers.push((cur_u + 0.5 * rack.bay_width_m, seg_idx));
        cur_u += rack.bay_width_m;
        bays_since_cross += 1;
        if bays_since_cross == interval && cur_u + cross_w + rack.bay_width_m <= u_end + 1e-4 {
            cross_u_positions.push(cur_u + 0.5 * cross_w);
            cur_u += cross_w;
            bays_since_cross = 0;
        }
    }
    cross_u_positions.push(cur_u + 0.5 * cross_w);
    let seg_count = cross_u_positions.len() - 1;

    let mut cross_aisle_nodes: Vec<Vec<(f32, NodeId)>> = vec![Vec::new(); cross_u_positions.len()];

    while aisle_v + 0.5 * fill.aisle_width_m + rack.rack_depth_m <= v_max + 1e-4 {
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

        let mut gate_nodes = vec![None; cross_u_positions.len()];
        for (ci, &cu) in cross_u_positions.iter().enumerate() {
            let p = axis_u.scale(cu).add_vec(axis_v.scale(aisle_v));
            if point_is_free(
                p,
                building_poly,
                exclusions,
                pillar_obbs,
                pillar_circles,
                0.4,
            ) {
                let nid = push_graph_node(
                    topology,
                    p,
                    Some(theta),
                    NodeKind::AisleGate,
                    AisleId::INVALID,
                    u16::MAX,
                    alloc_cg(),
                );
                cross_aisle_nodes[ci].push((aisle_v, nid));
                gate_nodes[ci] = Some(nid);
            }
        }

        let mut bay_node_map: Vec<Option<(NodeId, AisleId)>> = vec![None; bay_u_centers.len()];
        let mut row_aisle_id = AisleId::INVALID;
        for seg_idx in 0..seg_count {
            let mut free_bays: Vec<(usize, f32, Vec2)> = Vec::new();
            for (b_idx, &(bu, b_seg)) in bay_u_centers.iter().enumerate() {
                if b_seg != seg_idx {
                    continue;
                }
                let p = axis_u.scale(bu).add_vec(axis_v.scale(aisle_v));
                if point_is_free(
                    p,
                    building_poly,
                    exclusions,
                    pillar_obbs,
                    pillar_circles,
                    0.4,
                ) {
                    free_bays.push((b_idx, bu, p));
                }
            }
            if free_bays.is_empty() {
                continue;
            }
            let aisle_id = AisleId::new(topology.aisles.len() as u32);
            if !row_aisle_id.is_valid() {
                row_aisle_id = aisle_id;
            }
            let aisle_cg = alloc_cg();
            let aisle_label = if seg_count > 1 {
                format!(
                    "{}-{}{:02}-S{}",
                    zone_label, spec.addressing.aisle_prefix, local_aisle_idx, seg_idx
                )
            } else {
                format!(
                    "{}-{}{:02}",
                    zone_label, spec.addressing.aisle_prefix, local_aisle_idx
                )
            };

            let mut seg_nodes: Vec<(f32, NodeId, bool)> = Vec::with_capacity(free_bays.len() + 2);
            let gate_south = gate_nodes[seg_idx].unwrap_or(NodeId::INVALID);
            if gate_south.is_valid() {
                seg_nodes.push((cross_u_positions[seg_idx], gate_south, true));
            }
            let mut aisle_bay_nodes = Vec::with_capacity(free_bays.len());
            for (local_bay, &(b_idx, bu, p)) in free_bays.iter().enumerate() {
                let nid = push_graph_node(
                    topology,
                    p,
                    Some(theta),
                    NodeKind::BayAlignment,
                    aisle_id,
                    local_bay as u16,
                    aisle_cg,
                );
                seg_nodes.push((bu, nid, false));
                aisle_bay_nodes.push(nid);
                bay_node_map[b_idx] = Some((nid, aisle_id));
            }
            let gate_north = gate_nodes[seg_idx + 1].unwrap_or(NodeId::INVALID);
            if gate_north.is_valid() {
                seg_nodes.push((cross_u_positions[seg_idx + 1], gate_north, true));
            }

            seg_nodes.sort_by(|a, b| a.0.total_cmp(&b.0));

            let mut segment_edges = 0usize;
            for pair in seg_nodes.windows(2) {
                let (u0, n0, _) = pair[0];
                let (u1, n1, _) = pair[1];
                let dist = (u1 - u0).abs();
                if dist < 1e-3 {
                    continue;
                }
                let p0 = topology.nodes[n0.index()].pos;
                let p1 = topology.nodes[n1.index()].pos;
                let mid = p0.add_vec(p1).scale(0.5);
                if !point_is_free(
                    mid,
                    building_poly,
                    exclusions,
                    pillar_obbs,
                    pillar_circles,
                    0.3,
                ) {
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
                segment_edges += 1;
            }

            if segment_edges > 0 || !aisle_bay_nodes.is_empty() {
                let start_pos = if gate_south.is_valid() {
                    topology.nodes[gate_south.index()].pos
                } else {
                    topology.nodes[aisle_bay_nodes[0].index()].pos
                };
                let end_pos = if gate_north.is_valid() {
                    topology.nodes[gate_north.index()].pos
                } else {
                    topology.nodes[aisle_bay_nodes.last().unwrap().index()].pos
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

            for (b_idx, &(bu, _)) in bay_u_centers.iter().enumerate() {
                let Some((approach_node, aisle_id)) = bay_node_map[b_idx] else {
                    continue;
                };
                let center = axis_u.scale(bu).add_vec(axis_v.scale(row_v));
                let bay_obb = Obb2::from_sincos(
                    center,
                    Vec2::new(0.5 * rack.bay_width_m, 0.5 * rack.rack_depth_m),
                    sin_t,
                    cos_t,
                );
                let aisle_clearance_center = axis_u.scale(bu).add_vec(axis_v.scale(aisle_v));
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
                let slot_w = slot_pitch(rack, spec);

                for (lvl_idx, (&lvl_z, &lvl_clr)) in rack
                    .level_heights_m
                    .iter()
                    .zip(rack.level_clearances_m.iter())
                    .enumerate()
                {
                    for p_idx in 0..pallets_per_bay {
                        let local_u = (p_idx as f32 + 0.5 - 0.5 * pallets_per_bay as f32) * slot_w;
                        let sp = center.add_vec(axis_u.scale(local_u));
                        let side_tag = match side {
                            RackAccessSide::Right => "R",
                            RackAccessSide::Left => "L",
                        };
                        let addr = format!(
                            "{}{}{}{:03}{}{}{:03}{}{}{}{:02}{}{}{:02}",
                            zone_label,
                            spec.addressing.prefix_separator,
                            spec.addressing.aisle_prefix,
                            local_aisle_idx,
                            spec.addressing.prefix_separator,
                            spec.addressing.bay_prefix,
                            b_idx,
                            side_tag,
                            spec.addressing.prefix_separator,
                            spec.addressing.level_prefix,
                            lvl_idx,
                            spec.addressing.prefix_separator,
                            spec.addressing.slot_prefix,
                            p_idx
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
                        )?;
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
                            Vec2::new(
                                0.5 * rack.upright_width_m,
                                0.5 * rack.upright_depth_m.min(rack.rack_depth_m),
                            ),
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
                    bay_index_in_aisle: topology.nodes[approach_node.index()].bay_index,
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
                    aisle_id: row_aisle_id,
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

        aisle_v += pitch_v;
        local_aisle_idx += 1;
    }

    let clear_half_w = connector_half_width(spec);
    let mut zone_cols: Vec<Vec<NodeId>> = Vec::new();
    for mut col in cross_aisle_nodes {
        col.sort_by(|a, b| a.0.total_cmp(&b.0));
        let mut unbroken = col.len() >= 2;
        for pair in col.windows(2) {
            let n0 = pair[0].1;
            let n1 = pair[1].1;
            let p0 = topology.nodes[n0.index()].pos;
            let p1 = topology.nodes[n1.index()].pos;
            let dist = p0.distance(p1);
            if dist < 1e-3 {
                continue;
            }
            if !segment_is_clear(
                p0,
                p1,
                building_poly,
                exclusions,
                pillar_obbs,
                pillar_circles,
                &[],
                clear_half_w,
            ) {
                unbroken = false;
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
        if unbroken {
            zone_cols.push(col.iter().map(|&(_, nid)| nid).collect());
        }
    }
    if !zone_cols.is_empty() {
        zone_cross_columns.push(zone_cols);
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
) -> Result<(), SchemaError> {
    if exp.rack.level_heights_m.is_empty()
        || exp.rack.level_heights_m.len() != exp.rack.level_clearances_m.len()
    {
        return Err(SchemaError::InvalidDimension(
            "explicit_level_heights_m",
            exp.rack.level_heights_m.len() as f32,
        ));
    }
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
        let slot_w = slot_pitch(rack, spec);
        for (lvl_idx, (&lvl_z, &lvl_clr)) in rack
            .level_heights_m
            .iter()
            .zip(rack.level_clearances_m.iter())
            .enumerate()
        {
            for p_idx in 0..pallets_per_bay {
                let local_u = (p_idx as f32 + 0.5 - 0.5 * pallets_per_bay as f32) * slot_w;
                let sp = center.add_vec(axis_u.scale(local_u));
                let addr = format!(
                    "{}{}{}{:03}{}{}{:02}{}{}{:02}",
                    exp.id,
                    spec.addressing.prefix_separator,
                    spec.addressing.bay_prefix,
                    b,
                    spec.addressing.prefix_separator,
                    spec.addressing.level_prefix,
                    lvl_idx,
                    spec.addressing.prefix_separator,
                    spec.addressing.slot_prefix,
                    p_idx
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
                )?;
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
    Ok(())
}

fn slot_pitch(rack: &RackSpec, spec: &LayoutSpec) -> f32 {
    let usable = rack.bay_width_m - rack.upright_width_m;
    let count = rack.pallets_per_bay as f32;
    let widest = spec
        .pallet_catalog
        .iter()
        .map(|p| p.width_m)
        .fold(0.0, f32::max);
    let gap = (usable - count * widest) / (count + 1.0);
    (widest + gap).min(usable / count)
}

fn split_highway_at(
    graph: &mut TopologyGraph,
    pos: Vec2,
    reach_m: Option<f32>,
    alloc_cg: &mut impl FnMut() -> ConflictGroupId,
) -> Option<NodeId> {
    let (edge, point, dist) = graph
        .edges
        .iter()
        .filter(|e| e.kind == EdgeKind::Highway)
        .map(|&e| {
            let from = graph.nodes[e.from.index()].pos;
            let delta = graph.nodes[e.to.index()].pos.sub_vec(from);
            let t = (pos.sub_vec(from).dot(delta) / delta.norm_sq()).clamp(0.0, 1.0);
            let point = from.add_vec(delta.scale(t));
            (e, point, pos.distance(point))
        })
        .min_by(|a, b| a.2.total_cmp(&b.2))?;
    let a = graph.nodes[edge.from.index()].pos;
    let b = graph.nodes[edge.to.index()].pos;
    if dist > reach_m.unwrap_or(edge.width_m) {
        return None;
    }
    if point.distance(a) < 0.4 {
        return Some(edge.from);
    }
    if point.distance(b) < 0.4 {
        return Some(edge.to);
    }
    let nid = push_graph_node(
        graph,
        point,
        None,
        NodeKind::HighwayJunction,
        AisleId::INVALID,
        u16::MAX,
        alloc_cg(),
    );
    let other_group = alloc_cg();
    for idx in 0..graph.edges.len() {
        let old = graph.edges[idx];
        if old.kind != EdgeKind::Highway || old.conflict_group != edge.conflict_group {
            continue;
        }
        let (first, second) = if old.from == edge.from {
            (edge.conflict_group, other_group)
        } else {
            (other_group, edge.conflict_group)
        };
        graph.edges[idx] = GraphEdge {
            to: nid,
            length_m: graph.nodes[old.from.index()].pos.distance(point),
            conflict_group: first,
            ..old
        };
        graph.edges.push(GraphEdge {
            id: EdgeId::new(graph.edges.len() as u32),
            from: nid,
            length_m: graph.nodes[old.to.index()].pos.distance(point),
            conflict_group: second,
            ..old
        });
    }
    Some(nid)
}

struct DividedHighway {
    fwd_start: Vec2,
    fwd_end: Vec2,
    rev_start: Vec2,
    rev_end: Vec2,
    right: Vec2,
    offset: f32,
}

fn nearest_highway_point(graph: &TopologyGraph, pos: Vec2, reach_m: f32) -> Option<Vec2> {
    let (point, dist) = graph
        .edges
        .iter()
        .filter(|e| e.kind == EdgeKind::Highway)
        .map(|e| {
            let from = graph.nodes[e.from.index()].pos;
            let delta = graph.nodes[e.to.index()].pos.sub_vec(from);
            let t = (pos.sub_vec(from).dot(delta) / delta.norm_sq()).clamp(0.0, 1.0);
            let point = from.add_vec(delta.scale(t));
            (point, pos.distance(point))
        })
        .min_by(|a, b| a.1.total_cmp(&b.1))?;
    (dist <= reach_m).then_some(point)
}

#[allow(clippy::too_many_arguments)]
fn compile_highway(
    hw: &crate::spec::HighwaySpec,
    spec: &LayoutSpec,
    building_poly: &Polygon2,
    exclusions: &[Polygon2],
    pillar_obbs: &[Obb2],
    pillar_circles: &[(Vec2, f32)],
    bays: &[CompiledBay],
    half_width: f32,
    topology: &mut TopologyGraph,
    alloc_cg: &mut impl FnMut() -> ConflictGroupId,
) -> Option<DividedHighway> {
    let start = Vec2::from_array(hw.start);
    let end = Vec2::from_array(hw.end);
    let total_len = start.distance(end);
    if total_len < 0.5 {
        return None;
    }
    let dir = end.sub_vec(start).scale(1.0 / total_len);
    let yaw = atan2_f32(dir.y, dir.x);
    let segs = ((total_len / 12.0).ceil() as usize).max(1);

    let right = Vec2::new(dir.y, -dir.x);
    let offset = (0.5 * hw.width_m - 1.5).clamp(1.45, 1.55);
    let can_divide = hw.bidirectional && hw.width_m >= 5.5 && total_len >= 12.0 && {
        let bay_near = spec
            .parking_bays
            .iter()
            .map(|b| Vec2::from_array(b.position))
            .chain(spec.chargers.iter().map(|c| Vec2::from_array(c.position)))
            .any(|p| crate::geom::point_segment_distance_sq(p, start, end) < 4.5 * 4.5);
        let fwd_start = start.add_vec(right.scale(offset));
        let fwd_end = end.add_vec(right.scale(offset));
        let rev_start = start.sub_vec(right.scale(offset));
        let rev_end = end.sub_vec(right.scale(offset));
        let slot_clear = |a: Vec2, b: Vec2| {
            let min_d2 = (half_width + 0.7) * (half_width + 0.7);
            spec.docks.iter().all(|d| {
                crate::geom::point_segment_distance_sq(Vec2::from_array(d.position), a, b) >= min_d2
            }) && spec.staging_lanes.iter().all(|lane| {
                let o = Vec2::from_array(lane.origin);
                let (sn, cs) = sincos_f32(lane.direction_deg.to_radians());
                let ld = Vec2::new(cs, sn);
                (0..lane.depth_slots.max(1)).all(|k| {
                    let sp = o.add_vec(ld.scale(k as f32 * lane.slot_pitch_m));
                    crate::geom::point_segment_distance_sq(sp, a, b) >= min_d2
                })
            })
        };
        !bay_near
            && segment_is_clear(
                fwd_start,
                fwd_end,
                building_poly,
                exclusions,
                pillar_obbs,
                pillar_circles,
                bays,
                half_width,
            )
            && segment_is_clear(
                rev_start,
                rev_end,
                building_poly,
                exclusions,
                pillar_obbs,
                pillar_circles,
                bays,
                half_width,
            )
            && slot_clear(fwd_start, fwd_end)
            && slot_clear(rev_start, rev_end)
    };

    if can_divide {
        let fwd_start = start.add_vec(right.scale(offset));
        let fwd_end = end.add_vec(right.scale(offset));
        let rev_start = start.sub_vec(right.scale(offset));
        let rev_end = end.sub_vec(right.scale(offset));
        let lane_w = 0.5 * hw.width_m;
        let rev_yaw = atan2_f32(-dir.y, -dir.x);

        let mut fwd_first = NodeId::INVALID;
        let mut fwd_last = NodeId::INVALID;
        let mut prev = NodeId::INVALID;
        for s in 0..=segs {
            let p = fwd_start.add_vec(dir.scale(total_len * (s as f32 / segs as f32)));
            let nid = find_or_push_junction(topology, p, yaw, 1.4, alloc_cg);
            if !fwd_first.is_valid() {
                fwd_first = nid;
            }
            fwd_last = nid;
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
                    lane_w,
                    hw.speed_limit_mps,
                    0.0,
                    AisleId::INVALID,
                    cg,
                );
                push_graph_edge(
                    topology,
                    nid,
                    prev,
                    d,
                    EdgeKind::Highway,
                    lane_w,
                    hw.speed_limit_mps,
                    12.0,
                    AisleId::INVALID,
                    cg,
                );
            }
            prev = nid;
        }

        let mut rev_first = NodeId::INVALID;
        let mut rev_last = NodeId::INVALID;
        prev = NodeId::INVALID;
        for s in 0..=segs {
            let p = rev_end.sub_vec(dir.scale(total_len * (s as f32 / segs as f32)));
            let nid = find_or_push_junction(topology, p, rev_yaw, 1.4, alloc_cg);
            if !rev_first.is_valid() {
                rev_first = nid;
            }
            rev_last = nid;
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
                    lane_w,
                    hw.speed_limit_mps,
                    0.0,
                    AisleId::INVALID,
                    cg,
                );
                push_graph_edge(
                    topology,
                    nid,
                    prev,
                    d,
                    EdgeKind::Highway,
                    lane_w,
                    hw.speed_limit_mps,
                    12.0,
                    AisleId::INVALID,
                    cg,
                );
            }
            prev = nid;
        }

        let cross_len = 2.0 * offset;
        for (a, b) in [(fwd_first, rev_last), (fwd_last, rev_first)] {
            let cg = alloc_cg();
            push_graph_edge(
                topology,
                a,
                b,
                cross_len,
                EdgeKind::CrossAisle,
                lane_w,
                spec.traffic_policy.cross_aisle_speed_limit_mps,
                0.0,
                AisleId::INVALID,
                cg,
            );
            push_graph_edge(
                topology,
                b,
                a,
                cross_len,
                EdgeKind::CrossAisle,
                lane_w,
                spec.traffic_policy.cross_aisle_speed_limit_mps,
                0.0,
                AisleId::INVALID,
                cg,
            );
        }

        return Some(DividedHighway {
            fwd_start,
            fwd_end,
            rev_start,
            rev_end,
            right,
            offset,
        });
    }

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
    None
}

fn segment_intersection(a: Vec2, b: Vec2, c: Vec2, d: Vec2) -> Option<Vec2> {
    let r = b.sub_vec(a);
    let s = d.sub_vec(c);
    let denom = r.x * s.y - r.y * s.x;
    if denom.abs() < 1e-5 {
        return None;
    }
    let qp = c.sub_vec(a);
    let t = (qp.x * s.y - qp.y * s.x) / denom;
    let u = (qp.x * r.y - qp.y * r.x) / denom;
    if (-1e-4..=1.0 + 1e-4).contains(&t) && (-1e-4..=1.0 + 1e-4).contains(&u) {
        Some(a.add_vec(r.scale(t.clamp(0.0, 1.0))))
    } else {
        None
    }
}

fn split_highway_edge_at_node(
    graph: &mut TopologyGraph,
    edge_cg: ConflictGroupId,
    nid: NodeId,
    alloc_cg: &mut impl FnMut() -> ConflictGroupId,
) {
    let point = graph.nodes[nid.index()].pos;
    let other_group = alloc_cg();
    let mut primary_from = NodeId::INVALID;
    for idx in 0..graph.edges.len() {
        let old = graph.edges[idx];
        if old.kind != EdgeKind::Highway
            || old.conflict_group != edge_cg
            || old.from == nid
            || old.to == nid
        {
            continue;
        }
        if !primary_from.is_valid() {
            primary_from = old.from;
        }
        let (first, second) = if old.from == primary_from {
            (edge_cg, other_group)
        } else {
            (other_group, edge_cg)
        };
        graph.edges[idx] = GraphEdge {
            to: nid,
            length_m: graph.nodes[old.from.index()].pos.distance(point),
            conflict_group: first,
            ..old
        };
        graph.edges.push(GraphEdge {
            id: EdgeId::new(graph.edges.len() as u32),
            from: nid,
            length_m: graph.nodes[old.to.index()].pos.distance(point),
            conflict_group: second,
            ..old
        });
    }
}

fn connect_highway_intersections(
    topology: &mut TopologyGraph,
    spec: &LayoutSpec,
    divided_highways: &[DividedHighway],
    alloc_cg: &mut impl FnMut() -> ConflictGroupId,
) {
    for _ in 0..64 {
        let mut seen_cg = FxHashSet::default();
        let segs: Vec<(NodeId, NodeId, ConflictGroupId)> = topology
            .edges
            .iter()
            .filter(|e| e.kind == EdgeKind::Highway && seen_cg.insert(e.conflict_group))
            .map(|e| (e.from, e.to, e.conflict_group))
            .collect();
        let mut split_hit: Option<(ConflictGroupId, ConflictGroupId, Vec2)> = None;
        'outer: for i in 0..segs.len() {
            let (a0, a1, cg_a) = segs[i];
            let pa0 = topology.nodes[a0.index()].pos;
            let pa1 = topology.nodes[a1.index()].pos;
            for &(b0, b1, cg_b) in &segs[(i + 1)..] {
                if a0 == b0 || a0 == b1 || a1 == b0 || a1 == b1 {
                    continue;
                }
                let pb0 = topology.nodes[b0.index()].pos;
                let pb1 = topology.nodes[b1.index()].pos;
                if let Some(ix) = segment_intersection(pa0, pa1, pb0, pb1) {
                    split_hit = Some((cg_a, cg_b, ix));
                    break 'outer;
                }
            }
        }
        let Some((cg_a, cg_b, ix)) = split_hit else {
            break;
        };
        let nid = find_or_push_junction(topology, ix, 0.0, 0.4, alloc_cg);
        split_highway_edge_at_node(topology, cg_a, nid, alloc_cg);
        split_highway_edge_at_node(topology, cg_b, nid, alloc_cg);
    }

    if divided_highways.is_empty() {
        return;
    }

    let mut existing = FxHashSet::default();
    for e in &topology.edges {
        existing.insert((e.from.0.min(e.to.0), e.from.0.max(e.to.0)));
    }
    let hw_nodes: Vec<NodeId> = topology
        .nodes
        .iter()
        .filter(|n| n.kind == NodeKind::HighwayJunction)
        .map(|n| n.id)
        .collect();
    let speed = spec.traffic_policy.cross_aisle_speed_limit_mps;
    for dh in divided_highways {
        for (end_a, end_b) in [(dh.fwd_start, dh.rev_start), (dh.fwd_end, dh.rev_end)] {
            let Some(na) = hw_nodes
                .iter()
                .copied()
                .min_by(|&x, &y| {
                    topology.nodes[x.index()]
                        .pos
                        .distance_sq(end_a)
                        .total_cmp(&topology.nodes[y.index()].pos.distance_sq(end_a))
                })
            else {
                continue;
            };
            let Some(nb) = hw_nodes
                .iter()
                .copied()
                .min_by(|&x, &y| {
                    topology.nodes[x.index()]
                        .pos
                        .distance_sq(end_b)
                        .total_cmp(&topology.nodes[y.index()].pos.distance_sq(end_b))
                })
            else {
                continue;
            };
            let max_d = dh.offset + 0.6;
            for &u in &hw_nodes {
                if u == na || u == nb {
                    continue;
                }
                let pu = topology.nodes[u.index()].pos;
                if crate::geom::point_segment_distance_sq(pu, end_a, end_b) < 1.0
                    && pu.distance(topology.nodes[na.index()].pos) <= max_d
                    && pu.distance(topology.nodes[nb.index()].pos) <= max_d
                {
                    for target in [na, nb] {
                        let key = (u.0.min(target.0), u.0.max(target.0));
                        if existing.insert(key) {
                            let d = pu.distance(topology.nodes[target.index()].pos);
                            let cg = alloc_cg();
                            push_graph_edge(
                                topology,
                                u,
                                target,
                                d,
                                EdgeKind::CrossAisle,
                                3.0,
                                speed,
                                0.0,
                                AisleId::INVALID,
                                cg,
                            );
                            push_graph_edge(
                                topology,
                                target,
                                u,
                                d,
                                EdgeKind::CrossAisle,
                                3.0,
                                speed,
                                0.0,
                                AisleId::INVALID,
                                cg,
                            );
                        }
                    }
                }
            }
        }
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

fn connector_half_width(spec: &LayoutSpec) -> f32 {
    let vehicle = spec
        .vehicle_catalog
        .iter()
        .map(|v| v.chassis_width_m.max(v.counterweight_width_m))
        .fold(0.0, f32::max);
    let load = spec
        .pallet_catalog
        .iter()
        .map(|p| p.width_m)
        .fold(0.0, f32::max);
    0.5 * (vehicle.max(load) + spec.traffic_policy.ast_safety_clearance_m)
}

#[allow(clippy::too_many_arguments)]
fn connect_cross_aisle_network(
    topology: &mut TopologyGraph,
    spec: &LayoutSpec,
    divided_highways: &[DividedHighway],
    zone_cross_columns: &[Vec<Vec<NodeId>>],
    building_poly: &Polygon2,
    exclusions: &[Polygon2],
    pillar_obbs: &[Obb2],
    pillar_circles: &[(Vec2, f32)],
    bays: &[CompiledBay],
    alloc_cg: &mut impl FnMut() -> ConflictGroupId,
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
    let mut existing_undirected = FxHashSet::default();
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
        let pair = (e.from.0.min(e.to.0), e.from.0.max(e.to.0));
        existing_undirected.insert(pair);
        unite(&mut parent, e.from.index(), e.to.index());
    }

    let half_width = connector_half_width(spec);
    let max_link_dist = 24.0f32;
    let speed = spec.traffic_policy.highway_speed_limit_mps;

    let link_pair = |topology: &mut TopologyGraph,
                     existing_undirected: &mut FxHashSet<(u32, u32)>,
                     parent: &mut [usize],
                     u: NodeId,
                     v: NodeId,
                     d: f32,
                     cg: ConflictGroupId| {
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
        existing_undirected.insert((u.0.min(v.0), u.0.max(v.0)));
        unite(parent, u.index(), v.index());
    };

    let has_exit = |topology: &TopologyGraph, u: NodeId| {
        topology
            .edges
            .iter()
            .any(|e| e.from == u && e.kind != EdgeKind::RackAisle)
    };
    for &u in &junctions {
        if topology.nodes[u.index()].kind != NodeKind::AisleGate {
            continue;
        }
        let pu = topology.nodes[u.index()].pos;
        let Some(probe) = topology
            .edges
            .iter()
            .filter(|e| e.kind == EdgeKind::Highway)
            .map(|e| {
                let from = topology.nodes[e.from.index()].pos;
                let delta = topology.nodes[e.to.index()].pos.sub_vec(from);
                let t = (pu.sub_vec(from).dot(delta) / delta.norm_sq()).clamp(0.0, 1.0);
                from.add_vec(delta.scale(t))
            })
            .min_by(|a, b| a.distance_sq(pu).total_cmp(&b.distance_sq(pu)))
        else {
            continue;
        };
        let d = pu.distance(probe);
        let blocked = d > 14.0
            || junctions.iter().any(|&w| {
                let pw = topology.nodes[w.index()].pos;
                w != u
                    && pw.distance_sq(probe) >= 1.0
                    && crate::geom::point_segment_distance_sq(pw, pu, probe) < 1.0
            })
            || !segment_is_clear(
                pu,
                probe,
                building_poly,
                exclusions,
                pillar_obbs,
                pillar_circles,
                bays,
                half_width,
            );
        if blocked {
            continue;
        }
        if let Some(v) = split_highway_at(topology, pu, Some(14.0), alloc_cg) {
            while parent.len() < topology.nodes.len() {
                parent.push(parent.len());
            }
            let neighbours: Vec<usize> = topology
                .edges
                .iter()
                .filter(|e| e.from == v || e.to == v)
                .map(|e| {
                    if e.from == v {
                        e.to.index()
                    } else {
                        e.from.index()
                    }
                })
                .collect();
            for w in neighbours {
                unite(&mut parent, v.index(), w);
            }
            let key = (u.0.min(v.0), u.0.max(v.0));
            if u != v && !existing_undirected.contains(&key) {
                let len = pu.distance(topology.nodes[v.index()].pos);
                let cg = alloc_cg();
                link_pair(
                    topology,
                    &mut existing_undirected,
                    &mut parent,
                    u,
                    v,
                    len,
                    cg,
                );
            }
            let pv = topology.nodes[v.index()].pos;
            for dh in divided_highways {
                let on_fwd = crate::geom::point_segment_distance_sq(pv, dh.fwd_start, dh.fwd_end)
                    < 0.05;
                let on_rev = crate::geom::point_segment_distance_sq(pv, dh.rev_start, dh.rev_end)
                    < 0.05;
                if !on_fwd && !on_rev {
                    continue;
                }
                let opp = if on_fwd {
                    pv.sub_vec(dh.right.scale(2.0 * dh.offset))
                } else {
                    pv.add_vec(dh.right.scale(2.0 * dh.offset))
                };
                if !segment_is_clear(
                    pv,
                    opp,
                    building_poly,
                    exclusions,
                    pillar_obbs,
                    pillar_circles,
                    bays,
                    half_width,
                ) {
                    continue;
                }
                if let Some(w) = split_highway_at(topology, opp, Some(0.5), alloc_cg) {
                    while parent.len() < topology.nodes.len() {
                        parent.push(parent.len());
                    }
                    let neighbours: Vec<usize> = topology
                        .edges
                        .iter()
                        .filter(|e| e.from == w || e.to == w)
                        .map(|e| {
                            if e.from == w {
                                e.to.index()
                            } else {
                                e.from.index()
                            }
                        })
                        .collect();
                    for nb in neighbours {
                        unite(&mut parent, w.index(), nb);
                    }
                    let ckey = (v.0.min(w.0), v.0.max(w.0));
                    if v != w && !existing_undirected.contains(&ckey) {
                        let clen = pv.distance(topology.nodes[w.index()].pos);
                        let ccg = alloc_cg();
                        link_pair(
                            topology,
                            &mut existing_undirected,
                            &mut parent,
                            v,
                            w,
                            clen,
                            ccg,
                        );
                    }
                }
            }
        }
    }

    let dead_end = |topology: &TopologyGraph, u: NodeId| {
        if topology.nodes[u.index()].kind != NodeKind::HighwayJunction
            || topology
                .edges
                .iter()
                .any(|e| e.from == u && e.kind == EdgeKind::CrossAisle)
        {
            return false;
        }
        let mut first = NodeId::INVALID;
        for e in &topology.edges {
            if e.kind != EdgeKind::Highway {
                continue;
            }
            let other = if e.from == u {
                e.to
            } else if e.to == u {
                e.from
            } else {
                continue;
            };
            if !first.is_valid() {
                first = other;
            } else if other != first {
                return false;
            }
        }
        true
    };
    for &u in &junctions {
        let gate_without_exit =
            topology.nodes[u.index()].kind == NodeKind::AisleGate && !has_exit(topology, u);
        if !gate_without_exit && !dead_end(topology, u) {
            continue;
        }
        let pu = topology.nodes[u.index()].pos;
        let mut best: Option<(f32, NodeId)> = None;
        for &v in &junctions {
            if u == v {
                continue;
            }
            let key = (u.0.min(v.0), u.0.max(v.0));
            if existing_undirected.contains(&key) {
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
            let shortcut = junctions.iter().any(|&w| {
                w != u
                    && w != v
                    && crate::geom::point_segment_distance_sq(topology.nodes[w.index()].pos, pu, pv)
                        < 1.0
            });
            if shortcut {
                continue;
            }
            if !segment_is_clear(
                pu,
                pv,
                building_poly,
                exclusions,
                pillar_obbs,
                pillar_circles,
                bays,
                half_width,
            ) {
                continue;
            }
            if best.is_none_or(|(bd, _)| d < bd) {
                best = Some((d, v));
            }
        }
        if let Some((d, v)) = best {
            let cg = alloc_cg();
            link_pair(topology, &mut existing_undirected, &mut parent, u, v, d, cg);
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
                if d > 45.0 {
                    continue;
                }
                if !segment_is_clear(
                    pu,
                    pv,
                    building_poly,
                    exclusions,
                    pillar_obbs,
                    pillar_circles,
                    bays,
                    half_width,
                ) {
                    continue;
                }
                if best_bridge.is_none_or(|(bd, _, _)| d < bd) {
                    best_bridge = Some((d, u, v));
                }
            }
        }
        match best_bridge {
            Some((d, u, v)) => {
                let cg = alloc_cg();
                link_pair(topology, &mut existing_undirected, &mut parent, u, v, d, cg)
            }
            None => break,
        }
    }

    let on_highway = |topology: &TopologyGraph, node: NodeId| {
        topology.edges.iter().any(|e| {
            e.from == node
                && e.kind == EdgeKind::CrossAisle
                && topology.nodes[e.to.index()].kind == NodeKind::HighwayJunction
        })
    };
    let mut contra_pairs = FxHashSet::default();
    for cols in zone_cross_columns {
        let through_cols: Vec<&Vec<NodeId>> = cols
            .iter()
            .filter(|col| {
                col.len() >= 2
                    && on_highway(topology, col[0])
                    && on_highway(topology, *col.last().unwrap())
            })
            .collect();
        if through_cols.len() < 3 {
            continue;
        }
        for (ci, col) in through_cols.iter().enumerate() {
            let northbound = ci.is_multiple_of(2);
            for pair in col.windows(2) {
                if northbound {
                    contra_pairs.insert((pair[1], pair[0]));
                } else {
                    contra_pairs.insert((pair[0], pair[1]));
                }
            }
        }
    }
    if !contra_pairs.is_empty() {
        for e in &mut topology.edges {
            if e.kind == EdgeKind::CrossAisle && contra_pairs.contains(&(e.from, e.to)) {
                e.transit_penalty = 12.0;
            }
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
    (cg, spur_cg): (ConflictGroupId, ConflictGroupId),
    building_poly: &Polygon2,
    exclusions: &[Polygon2],
    pillar_obbs: &[Obb2],
    pillar_circles: &[(Vec2, f32)],
    bays: &[CompiledBay],
    half_width: f32,
) -> NodeId {
    let mut target = NodeId::INVALID;
    let mut best_d2 = f32::INFINITY;
    for n in &topology.nodes {
        if !matches!(
            n.kind,
            NodeKind::HighwayJunction | NodeKind::AisleGate | NodeKind::CrossAisleJunction
        ) {
            continue;
        }
        let d2 = n.pos.distance_sq(pos);
        if d2 < best_d2
            && segment_is_clear(
                n.pos,
                pos,
                building_poly,
                exclusions,
                pillar_obbs,
                pillar_circles,
                bays,
                half_width,
            )
        {
            best_d2 = d2;
            target = n.id;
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
            spur_cg,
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
            spur_cg,
        );
    }
    nid
}

#[allow(clippy::too_many_arguments)]
fn segment_is_clear(
    a: Vec2,
    b: Vec2,
    building: &Polygon2,
    exclusions: &[Polygon2],
    pillar_obbs: &[Obb2],
    pillar_circles: &[(Vec2, f32)],
    bays: &[CompiledBay],
    half_width: f32,
) -> bool {
    let delta = b.sub_vec(a);
    let corridor = Obb2::new(
        a.add_vec(b).scale(0.5),
        Vec2::new(0.5 * delta.norm() + 0.25, half_width),
        atan2_f32(delta.y, delta.x),
    );
    building.contains_obb(corridor)
        && !obb_hits_obstacles(corridor, exclusions, pillar_obbs, pillar_circles, 0.0)
        && !bays.iter().any(|bay| corridor.intersects_obb(bay.obb))
}

#[allow(clippy::too_many_arguments)]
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

fn push_slot(reg: &mut SlotRegistry, ins: SlotInsert) -> Result<SlotId, SchemaError> {
    if reg.address_index.contains_key(&ins.address) {
        return Err(SchemaError::DuplicateId(ins.address));
    }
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
    Ok(id)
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
        Vec2::new(
            obb.half_extents.x + clearance,
            obb.half_extents.y + clearance,
        ),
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
    if width.saturating_mul(height) > MAX_SDF_CELLS {
        return Err(SchemaError::SdfGridTooLarge { width, height });
    }
    let mut solid = vec![true; width * height];
    let inv = 1.0 / resolution_m;

    scanline_fill_polygon(
        building,
        bounds.min,
        resolution_m,
        inv,
        width,
        height,
        &mut solid,
        false,
    );
    for ex in exclusions {
        scanline_fill_polygon(
            ex,
            bounds.min,
            resolution_m,
            inv,
            width,
            height,
            &mut solid,
            true,
        );
    }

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
                let half = 0.5 * resolution_m - 1e-6;
                if obb.intersects_aabb(Aabb2::from_center_half(
                    Vec2::new(wx, wy),
                    Vec2::new(half, half),
                )) {
                    solid[row + x] = true;
                }
            }
        }
    };

    for &obb in pillar_obbs {
        mark_obb(&mut solid, obb);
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

    let mut upright_only = vec![0u64; solid.len().div_ceil(64)];
    let structure = solid.clone();
    for &up in uprights {
        mark_obb(&mut solid, up);
    }
    for (i, &occupied) in solid.iter().enumerate() {
        if occupied && !structure[i] {
            upright_only[i / 64] |= 1 << (i % 64);
        }
    }
    drop(structure);
    let mut sdf = StaticSdf2D::build_from_occupancy(bounds, resolution_m, &solid, width, height)?;
    sdf.upright_only = upright_only;
    Ok(sdf)
}

#[allow(clippy::too_many_arguments)]
fn scanline_fill_polygon(
    poly: &Polygon2,
    origin: Vec2,
    resolution_m: f32,
    inv: f32,
    width: usize,
    height: usize,
    grid: &mut [bool],
    fill_value: bool,
) {
    let n = poly.vertices.len();
    let y0 = (((poly.aabb.min.y - origin.y) * inv).floor() as isize).clamp(0, height as isize - 1)
        as usize;
    let y1 = (((poly.aabb.max.y - origin.y) * inv).ceil() as isize).clamp(0, height as isize - 1)
        as usize;
    let mut xs = Vec::with_capacity(n);

    for y in y0..=y1 {
        let wy = origin.y + (y as f32 + 0.5) * resolution_m;
        xs.clear();
        for i in 0..n {
            let a = poly.vertices[i];
            let b = poly.vertices[(i + 1) % n];
            if (a.y > wy) != (b.y > wy) {
                let ix = a.x + (wy - a.y) * (b.x - a.x) / (b.y - a.y);
                xs.push(ix);
            }
        }
        xs.sort_by(f32::total_cmp);
        let row = y * width;
        let mut k = 0usize;
        while k + 1 < xs.len() {
            let x_lo = (((xs[k] - origin.x) * inv - 0.5).ceil() as isize).clamp(0, width as isize)
                as usize;
            let x_hi = (((xs[k + 1] - origin.x) * inv - 0.5).floor() as isize)
                .clamp(-1, width as isize - 1);
            if x_hi >= x_lo as isize {
                for x in x_lo..=(x_hi as usize) {
                    grid[row + x] = fill_value;
                }
            }
            k += 2;
        }
    }
}

fn resolve_fleet_spawns(
    spec: &LayoutSpec,
    parking_bays: &[CompiledParkingBay],
    topology: &TopologyGraph,
    building_poly: &Polygon2,
    sdf: &StaticSdf2D,
    bays: &[Obb2],
) -> Result<Vec<FleetSpawnResolved>, SchemaError> {
    let mut out = Vec::new();
    let mut placed_obbs: Vec<Obb2> = Vec::new();
    let mut parking_cursor = 0usize;
    let mut node_cursor = 0usize;

    let fits_cleanly = |pose: Pose2D, v: &crate::spec::VehicleSpec, placed: &[Obb2]| -> bool {
        if !pose.x.is_finite() || !pose.y.is_finite() || !pose.yaw.is_finite() {
            return false;
        }
        for body in [v.chassis_obb(pose), v.forks_obb(pose)] {
            let expanded = Obb2::from_sincos(
                body.center,
                body.half_extents.add_vec(Vec2::new(0.15, 0.15)),
                body.sin,
                body.cos,
            );
            if !building_poly.contains_obb(body)
                || sdf.min_clearance_obb(body) <= 0.0
                || placed.iter().any(|&other| expanded.intersects_obb(other))
                || bays.iter().any(|&bay| body.intersects_obb(bay))
            {
                return false;
            }
        }
        true
    };

    for group in &spec.fleet {
        let (arch_idx, v_spec) =
            spec.find_vehicle(&group.vehicle_id)
                .ok_or_else(|| SchemaError::UnknownReference {
                    kind: "vehicle",
                    id: group.vehicle_id.clone(),
                })?;
        let soc_min = group
            .initial_soc_min
            .unwrap_or(0.65_f32.min(group.initial_soc_max.unwrap_or(1.0)));
        let soc_max = group.initial_soc_max.unwrap_or(1.0);

        for i in 0..group.count {
            let frac = if group.count <= 1 {
                1.0
            } else {
                i as f32 / (group.count - 1) as f32
            };
            let soc = soc_min + frac * (soc_max - soc_min);

            let mut chosen: Option<Pose2D> = None;
            if let Some(&p) = group.explicit_spawns.get(i as usize) {
                if fits_cleanly(p, v_spec, &placed_obbs) {
                    chosen = Some(p);
                }
            } else {
                while parking_cursor < parking_bays.len() {
                    let p = parking_bays[parking_cursor].pose;
                    parking_cursor += 1;
                    if fits_cleanly(p, v_spec, &placed_obbs) {
                        chosen = Some(p);
                        break;
                    }
                }
                while chosen.is_none() && node_cursor < topology.nodes.len() {
                    let n = &topology.nodes[node_cursor];
                    node_cursor += 1;
                    let p = Pose2D::new(n.pos.x, n.pos.y, n.yaw_hint);
                    if fits_cleanly(p, v_spec, &placed_obbs) {
                        chosen = Some(p);
                    }
                }
            }

            let Some(pose) = chosen else {
                return Err(SchemaError::InsufficientSpawnCapacity {
                    requested: group.count as usize,
                });
            };
            placed_obbs.extend([v_spec.chassis_obb(pose), v_spec.forks_obb(pose)]);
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
        level_heights_m.push(l as f32 * 1.50);
        level_clearances_m.push(1.42);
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

fn validate_spec_preflight(spec: &LayoutSpec) -> Result<(), SchemaError> {
    if spec.vehicle_catalog.is_empty() {
        return Err(SchemaError::EmptyVehicleCatalog);
    }
    if spec.pallet_catalog.is_empty() {
        return Err(SchemaError::EmptyPalletCatalog);
    }
    let check_pos = |name: &'static str, v: f32| -> Result<(), SchemaError> {
        if !v.is_finite() {
            return Err(SchemaError::NonFiniteValue(name));
        }
        if v <= 0.0 {
            return Err(SchemaError::InvalidDimension(name, v));
        }
        Ok(())
    };
    let check_nonneg = |name: &'static str, v: f32| -> Result<(), SchemaError> {
        if !v.is_finite() {
            return Err(SchemaError::NonFiniteValue(name));
        }
        if v < 0.0 {
            return Err(SchemaError::InvalidDimension(name, v));
        }
        Ok(())
    };

    check_pos("ceiling_height_m", spec.building.ceiling_height_m)?;
    if spec.building.ceiling_height_m <= 1.0 {
        return Err(SchemaError::InvalidDimension(
            "ceiling_height_m",
            spec.building.ceiling_height_m,
        ));
    }
    check_pos("sdf_resolution_m", spec.sdf_resolution_m)?;
    if spec.sdf_resolution_m < 0.02 || spec.sdf_resolution_m > 1.0 {
        return Err(SchemaError::InvalidDimension(
            "sdf_resolution_m",
            spec.sdf_resolution_m,
        ));
    }

    let mut seen_vehicles = FxHashSet::default();
    for v in &spec.vehicle_catalog {
        if !seen_vehicles.insert(v.id.as_str()) {
            return Err(SchemaError::DuplicateId(v.id.clone()));
        }
        if let Some(asset) = &v.asset {
            use crate::spec::AxisSpec::*;
            let dimension = |axis| match axis {
                PosX | NegX => 0,
                PosY | NegY => 1,
                PosZ | NegZ => 2,
            };
            if dimension(asset.forward_axis) == dimension(asset.up_axis) {
                return Err(SchemaError::InvalidAssetAxes(v.id.clone()));
            }
            check_pos("asset.scale", asset.scale)?;
            for value in asset.origin_offset_m {
                if !value.is_finite() {
                    return Err(SchemaError::NonFiniteValue("asset.origin_offset_m"));
                }
            }
        }
        check_pos("wheelbase_m", v.wheelbase_m)?;
        check_pos("track_width_m", v.track_width_m)?;
        check_nonneg("front_overhang_m", v.front_overhang_m)?;
        check_nonneg("rear_overhang_m", v.rear_overhang_m)?;
        check_pos("chassis_width_m", v.chassis_width_m)?;
        check_pos("counterweight_width_m", v.counterweight_width_m)?;
        check_pos("fork_length_m", v.fork_length_m)?;
        check_pos("max_lift_height_m", v.max_lift_height_m)?;
        check_pos("max_steer_deg", v.max_steer_deg)?;
        if v.max_steer_deg > 90.0 {
            return Err(SchemaError::InvalidDimension(
                "max_steer_deg",
                v.max_steer_deg,
            ));
        }
        check_pos("max_speed_empty_mps", v.max_speed_empty_mps)?;
        check_pos("max_accel_mps2", v.max_accel_mps2)?;
        check_pos("max_decel_mps2", v.max_decel_mps2)?;
        check_pos("battery_capacity_wh", v.battery_capacity_wh)?;
        check_pos("charge_rate_w", v.charge_rate_w)?;
        check_nonneg("idle_power_w", v.idle_power_w)?;
        check_nonneg("rolling_resistance_coeff", v.rolling_resistance_coeff)?;
        check_pos("tare_mass_kg", v.tare_mass_kg)?;
        check_nonneg("carriage_mass_kg", v.carriage_mass_kg)?;
        check_pos("lift_speed_empty_mps", v.lift_speed_empty_mps)?;
        check_pos("lift_speed_loaded_mps", v.lift_speed_loaded_mps)?;
        check_pos("lower_speed_mps", v.lower_speed_mps)?;
        check_pos("tilt_rate_deg_s", v.tilt_rate_deg_s)?;
        check_pos("max_elevated_speed_mps", v.max_elevated_speed_mps)?;
        check_nonneg("elevated_threshold_m", v.elevated_threshold_m)?;
        check_pos("base_lateral_accel_mps2", v.base_lateral_accel_mps2)?;
        check_pos("collapsed_mast_height_m", v.collapsed_mast_height_m)?;
        check_nonneg("free_lift_height_m", v.free_lift_height_m)?;
        check_pos("counterweight_length_m", v.counterweight_length_m)?;
        if let Some(radius) = v.measured_wa_m {
            check_pos("measured_wa_m", radius)?;
        }
        if let Some(offset) = v.measured_b13_m {
            check_nonneg("measured_b13_m", offset)?;
        }
        check_pos("drive_efficiency", v.drive_efficiency)?;
        check_pos("hydraulic_efficiency", v.hydraulic_efficiency)?;
        check_nonneg("regen_efficiency", v.regen_efficiency)?;
        for (name, value) in [
            ("drive_efficiency", v.drive_efficiency),
            ("hydraulic_efficiency", v.hydraulic_efficiency),
            ("regen_efficiency", v.regen_efficiency),
        ] {
            if value > 1.0 {
                return Err(SchemaError::InvalidDimension(name, value));
            }
        }
        check_pos("fork_width_m", v.fork_width_m)?;
        check_pos("fork_spacing_m", v.fork_spacing_m)?;
        check_pos("fork_thickness_m", v.fork_thickness_m)?;
        check_pos("max_speed_loaded_mps", v.max_speed_loaded_mps)?;
        check_pos("max_reverse_speed_mps", v.max_reverse_speed_mps)?;
        check_pos("max_steer_rate_rad_s", v.max_steer_rate_rad_s)?;
        check_pos("max_payload_kg", v.max_payload_kg)?;
        check_pos("max_emergency_decel_mps2", v.max_emergency_decel_mps2)?;
        if !v.mast_tilt_min_deg.is_finite()
            || !v.mast_tilt_max_deg.is_finite()
            || v.mast_tilt_min_deg > v.mast_tilt_max_deg
        {
            return Err(SchemaError::InvalidDimension(
                "mast_tilt_min_deg",
                v.mast_tilt_min_deg,
            ));
        }
    }

    let mut seen_pallets = FxHashSet::default();
    for p in &spec.pallet_catalog {
        if !seen_pallets.insert(p.id.as_str()) {
            return Err(SchemaError::DuplicateId(p.id.clone()));
        }
        check_pos("pallet.length_m", p.length_m)?;
        check_pos("pallet.width_m", p.width_m)?;
        check_pos("pallet.height_m", p.height_m)?;
        check_pos("pallet.max_mass_kg", p.max_mass_kg)?;
    }

    for hw in &spec.highways {
        check_pos("highway.width_m", hw.width_m)?;
        check_pos("highway.speed_limit_mps", hw.speed_limit_mps)?;
        let length = Vec2::from_array(hw.start).distance(Vec2::from_array(hw.end));
        if !length.is_finite() || length > 12.0 * u16::MAX as f32 {
            return Err(SchemaError::InvalidDimension("highway.length_m", length));
        }
    }
    let mut seen_docks = FxHashSet::default();
    for d in &spec.docks {
        if !seen_docks.insert(d.id.as_str()) {
            return Err(SchemaError::DuplicateId(d.id.clone()));
        }
        check_pos("dock.slot_pitch_m", d.slot_pitch_m)?;
        check_pos(
            "dock.throughput_pallets_per_hr",
            d.throughput_pallets_per_hr,
        )?;
        if d.slot_count == 0 {
            return Err(SchemaError::InvalidDimension("dock.slot_count", 0.0));
        }
    }

    let mut seen_lanes = FxHashSet::default();
    for l in &spec.staging_lanes {
        if !seen_lanes.insert(l.id.as_str()) {
            return Err(SchemaError::DuplicateId(l.id.clone()));
        }
        check_pos("lane.slot_pitch_m", l.slot_pitch_m)?;
        check_pos("lane.lane_width_m", l.lane_width_m)?;
    }

    let mut seen_chargers = FxHashSet::default();
    for c in &spec.chargers {
        if !seen_chargers.insert(c.id.as_str()) {
            return Err(SchemaError::DuplicateId(c.id.clone()));
        }
        check_pos("charger.power_w", c.power_w)?;
    }

    let mut seen_parking = FxHashSet::default();
    for pb in &spec.parking_bays {
        if !seen_parking.insert(pb.id.as_str()) {
            return Err(SchemaError::DuplicateId(pb.id.clone()));
        }
    }

    let validate_rack = |rack: &RackSpec| -> Result<(), SchemaError> {
        check_pos("rack.bay_width_m", rack.bay_width_m)?;
        check_pos("rack.rack_depth_m", rack.rack_depth_m)?;
        check_nonneg("rack.flue_gap_m", rack.flue_gap_m)?;
        check_pos("rack.pallets_per_bay", rack.pallets_per_bay as f32)?;
        check_pos("rack.max_weight_per_slot_kg", rack.max_weight_per_slot_kg)?;
        check_pos("rack.upright_width_m", rack.upright_width_m)?;
        check_pos(
            "rack.usable_width_m",
            rack.bay_width_m - rack.upright_width_m,
        )?;
        check_pos("rack.upright_depth_m", rack.upright_depth_m)?;
        check_pos("rack.beam_height_m", rack.beam_height_m)?;
        if rack.level_heights_m.len() > u8::MAX as usize {
            return Err(SchemaError::InvalidDimension(
                "rack.level_count",
                rack.level_heights_m.len() as f32,
            ));
        }
        for &h in &rack.level_heights_m {
            check_nonneg("rack.level_height_m", h)?;
        }
        for &h in &rack.level_clearances_m {
            check_pos("rack.level_clearance_m", h)?;
        }
        Ok(())
    };
    for row in &spec.explicit_racks {
        validate_rack(&row.rack)?;
        check_pos("aisle_width_m", row.aisle_width_m)?;
        check_pos("bay_count", row.bay_count as f32)?;
    }
    for z in &spec.zones {
        if let Some(fill) = &z.storage_fill {
            if !fill.orientation_deg.is_finite() {
                return Err(SchemaError::NonFiniteValue("orientation_deg"));
            }
            check_pos("aisle_width_m", fill.aisle_width_m)?;
            check_pos("cross_aisle_width_m", fill.cross_aisle_width_m)?;
            validate_rack(&fill.rack)?;
            check_nonneg("pillar_clearance_m", fill.pillar_clearance_m)?;
        }
    }

    let fleet_count: u64 = spec.fleet.iter().map(|g| u64::from(g.count)).sum();
    if fleet_count > u16::MAX as u64 {
        return Err(SchemaError::InvalidDimension(
            "fleet_count",
            fleet_count as f32,
        ));
    }
    for g in &spec.fleet {
        for (name, value) in [
            ("initial_soc_min", g.initial_soc_min),
            ("initial_soc_max", g.initial_soc_max),
        ] {
            if let Some(s) = value
                && !(0.0..=1.0).contains(&s)
            {
                return Err(SchemaError::InvalidDimension(name, s));
            }
        }
        if let (Some(min), Some(max)) = (g.initial_soc_min, g.initial_soc_max)
            && min > max
        {
            return Err(SchemaError::InvalidDimension("initial_soc_max", max));
        }
    }

    Ok(())
}
