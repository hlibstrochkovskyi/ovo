use super::AppState;
use axum::Json;
use axum::extract::State;
use axum::http::header;
use axum::response::IntoResponse;
use ovo_schema::spec::{DockKind, LayoutSpec, PillarSpec, ZoneKind};
use ovo_schema::world::{CompiledWorld, SlotAccessKind};
use ovo_sim::state::SlotOccupancy;
use serde::Serialize;
use std::sync::Arc;

#[derive(Serialize)]
pub struct WorldView {
    name: String,
    bounds: [[f32; 2]; 2],
    ceiling_height_m: f32,
    boundary: Vec<[f32; 2]>,
    pillars: Vec<PillarView>,
    zones: Vec<ZoneView>,
    bays: Vec<BayView>,
    slots: SlotsView,
    docks: Vec<PoseView>,
    chargers: Vec<PoseView>,
    parking: Vec<PoseView>,
    lanes: Vec<[f32; 4]>,
    vehicles: Vec<VehicleView>,
    pallet: PalletView,
    forklift_archetypes: Vec<u16>,
}

#[derive(Serialize)]
struct PillarView {
    center: [f32; 2],
    size: [f32; 2],
    yaw: f32,
    round: bool,
}

#[derive(Serialize)]
struct ZoneView {
    id: String,
    kind: ZoneKind,
    min: [f32; 2],
    max: [f32; 2],
}

#[derive(Serialize)]
struct BayView {
    center: [f32; 2],
    half: [f32; 2],
    yaw: f32,
    levels: Vec<f32>,
}

#[derive(Serialize)]
struct SlotsView {
    x: Vec<f32>,
    y: Vec<f32>,
    z: Vec<f32>,
    yaw: Vec<f32>,
    kind: Vec<u8>,
    address: Vec<String>,
}

#[derive(Serialize)]
struct PoseView {
    id: String,
    kind: &'static str,
    x: f32,
    y: f32,
    yaw: f32,
}

#[derive(Serialize)]
struct VehicleView {
    asset: Option<ovo_schema::spec::VehicleAssetManifest>,
    free_lift_height_m: f32,
    wheelbase_m: f32,
    front_overhang_m: f32,
    rear_overhang_m: f32,
    chassis_width_m: f32,
    counterweight_width_m: f32,
    counterweight_length_m: f32,
    fork_length_m: f32,
    fork_width_m: f32,
    fork_spacing_m: f32,
    collapsed_mast_height_m: f32,
    max_lift_height_m: f32,
    battery_capacity_wh: f32,
}

#[derive(Serialize)]
struct PalletView {
    id: String,
    length_m: f32,
    width_m: f32,
    height_m: f32,
}

fn slot_kind(kind: SlotAccessKind) -> u8 {
    match kind {
        SlotAccessKind::DirectRack => 0,
        SlotAccessKind::LaneLifo | SlotAccessKind::LaneFifo => 1,
        SlotAccessKind::DockInbound | SlotAccessKind::ConveyorIn => 2,
        SlotAccessKind::DockOutbound | SlotAccessKind::ConveyorOut => 3,
    }
}

impl WorldView {
    pub fn build(world: &CompiledWorld, layout: &LayoutSpec, archetypes: &[u16]) -> Self {
        let slots = &world.slots;
        let bays = world
            .bays
            .iter()
            .map(|bay| {
                let mut levels: Vec<f32> = (bay.slot_start..bay.slot_start + bay.slot_count)
                    .map(|s| slots.pos_z[s as usize])
                    .collect();
                levels.sort_by(f32::total_cmp);
                levels.dedup_by(|a, b| (*a - *b).abs() < 0.01);
                BayView {
                    center: bay.obb.center.to_array(),
                    half: bay.obb.half_extents.to_array(),
                    yaw: bay.obb.sin.atan2(bay.obb.cos),
                    levels,
                }
            })
            .collect();
        let docks = world
            .docks
            .iter()
            .map(|d| PoseView {
                id: d.spec_id.clone(),
                kind: match d.kind {
                    DockKind::Inbound | DockKind::AutoConveyorIn => "inbound",
                    DockKind::Outbound | DockKind::AutoConveyorOut => "outbound",
                },
                x: d.position.x,
                y: d.position.y,
                yaw: d.approach_yaw,
            })
            .collect();
        let pose = |id: &str, kind, p: ovo_schema::geom::Pose2D| PoseView {
            id: id.to_string(),
            kind,
            x: p.x,
            y: p.y,
            yaw: p.yaw,
        };
        let nodes = &world.topology.nodes;
        Self {
            name: world.name.clone(),
            bounds: [world.bounds.min.to_array(), world.bounds.max.to_array()],
            ceiling_height_m: world.ceiling_height_m,
            boundary: layout.building.boundary_polygon.clone(),
            pillars: layout
                .building
                .pillars
                .iter()
                .map(|p| match p {
                    PillarSpec::Rectangle {
                        center,
                        width_m,
                        depth_m,
                        yaw_deg,
                        ..
                    } => PillarView {
                        center: *center,
                        size: [*width_m, *depth_m],
                        yaw: yaw_deg.to_radians(),
                        round: false,
                    },
                    PillarSpec::Circle {
                        center, radius_m, ..
                    } => PillarView {
                        center: *center,
                        size: [2.0 * radius_m, 2.0 * radius_m],
                        yaw: 0.0,
                        round: true,
                    },
                })
                .collect(),
            zones: world
                .zones
                .iter()
                .map(|z| ZoneView {
                    id: z.spec_id.clone(),
                    kind: z.kind,
                    min: z.aabb.min.to_array(),
                    max: z.aabb.max.to_array(),
                })
                .collect(),
            bays,
            slots: SlotsView {
                x: slots.pos_x.clone(),
                y: slots.pos_y.clone(),
                z: slots.pos_z.clone(),
                yaw: slots.approach_yaw.clone(),
                kind: slots.access_kind.iter().map(|&k| slot_kind(k)).collect(),
                address: slots.addresses.clone(),
            },
            docks,
            chargers: world
                .chargers
                .iter()
                .map(|c| pose(&c.spec_id, "charger", c.pose))
                .collect(),
            parking: world
                .parking_bays
                .iter()
                .map(|p| pose(&p.spec_id, "parking", p.pose))
                .collect(),
            lanes: {
                let mut seen = std::collections::HashSet::new();
                world
                    .topology
                    .edges
                    .iter()
                    .filter(|e| seen.insert((e.from.0.min(e.to.0), e.from.0.max(e.to.0))))
                    .map(|e| {
                        let a = nodes[e.from.index()].pos;
                        let b = nodes[e.to.index()].pos;
                        [a.x, a.y, b.x, b.y]
                    })
                    .collect()
            },
            vehicles: world
                .vehicles
                .iter()
                .map(|v| VehicleView {
                    asset: v.asset.clone(),
                    free_lift_height_m: v.free_lift_height_m,
                    wheelbase_m: v.wheelbase_m,
                    front_overhang_m: v.front_overhang_m,
                    rear_overhang_m: v.rear_overhang_m,
                    chassis_width_m: v.chassis_width_m,
                    counterweight_width_m: v.counterweight_width_m,
                    counterweight_length_m: v.counterweight_length_m,
                    fork_length_m: v.fork_length_m,
                    fork_width_m: v.fork_width_m,
                    fork_spacing_m: v.fork_spacing_m,
                    collapsed_mast_height_m: v.collapsed_mast_height_m,
                    max_lift_height_m: v.max_lift_height_m,
                    battery_capacity_wh: v.battery_capacity_wh,
                })
                .collect(),
            pallet: world
                .pallets
                .first()
                .map(|p| PalletView {
                    id: p.id.clone(),
                    length_m: p.length_m,
                    width_m: p.width_m,
                    height_m: p.height_m,
                })
                .unwrap_or(PalletView {
                    id: String::new(),
                    length_m: 1.2,
                    width_m: 0.8,
                    height_m: 1.2,
                }),
            forklift_archetypes: archetypes.to_vec(),
        }
    }
}

pub(super) async fn world(State(state): State<Arc<AppState>>) -> impl IntoResponse {
    let session = state.session.read().await;
    let sim = &session.sim;
    Json(WorldView::build(
        &sim.engine.world,
        &session.layout,
        &sim.engine.forklifts.archetype_idx,
    ))
}

#[derive(Serialize)]
struct ObstacleView {
    id: u32,
    center: [f32; 2],
    size: [f32; 2],
    yaw: f32,
    until_tick: Option<u64>,
}

pub(super) async fn obstacles(State(state): State<Arc<AppState>>) -> impl IntoResponse {
    let session = state.session.read().await;
    let list: Vec<_> = session
        .sim
        .engine
        .obstacles
        .iter()
        .map(|o| ObstacleView {
            id: o.id,
            center: o.body.center.to_array(),
            size: [2.0 * o.body.half_extents.x, 2.0 * o.body.half_extents.y],
            yaw: o.body.sin.atan2(o.body.cos),
            until_tick: o.until_tick,
        })
        .collect();
    Json(list)
}

pub(super) async fn slot_occupancy(State(state): State<Arc<AppState>>) -> impl IntoResponse {
    let session = state.session.read().await;
    let slots = &session.sim.engine.slots;
    let mut bits = vec![0u8; 8 + slots.occupancy.len().div_ceil(8)];
    bits[..8].copy_from_slice(&session.sim.engine.tick.to_le_bytes());
    for (i, occ) in slots.occupancy.iter().enumerate() {
        if matches!(
            occ,
            SlotOccupancy::Occupied | SlotOccupancy::ReservedOutbound
        ) {
            bits[8 + i / 8] |= 1 << (i % 8);
        }
    }
    ([(header::CONTENT_TYPE, "application/octet-stream")], bits)
}
