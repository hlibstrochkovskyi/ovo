use crate::geom::{Aabb2, Obb2, Pose2D, Vec2};
use crate::ids::{
    AisleId, BayId, ChargerId, DockId, LaneId, NodeId, ParkingBayId, RackRowId, SlotId, ZoneId,
};
use crate::sdf::StaticSdf2D;
use crate::spec::{DockKind, LaneAccessRule, PalletSpec, RackAccessSide, VehicleSpec, ZoneKind};
use crate::topology::TopologyGraph;
use crate::validator::ValidationReport;
use rustc_hash::FxHashMap;
use serde::{Deserialize, Serialize};

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SlotAccessKind {
    DirectRack,
    LaneLifo,
    LaneFifo,
    DockInbound,
    DockOutbound,
    ConveyorIn,
    ConveyorOut,
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct SlotRegistry {
    pub pos_x: Vec<f32>,
    pub pos_y: Vec<f32>,
    pub pos_z: Vec<f32>,
    pub approach_yaw: Vec<f32>,
    pub approach_node: Vec<NodeId>,
    pub bay_id: Vec<BayId>,
    pub aisle_id: Vec<AisleId>,
    pub zone_id: Vec<ZoneId>,
    pub lane_id: Vec<LaneId>,
    pub dock_id: Vec<DockId>,
    pub level_index: Vec<u8>,
    pub slot_in_bay: Vec<u8>,
    pub lane_depth: Vec<u8>,
    pub clearance_h: Vec<f32>,
    pub max_weight_kg: Vec<f32>,
    pub width_m: Vec<f32>,
    pub depth_m: Vec<f32>,
    pub access_kind: Vec<SlotAccessKind>,
    pub blocked_by_slot: Vec<SlotId>,
    pub unblocks_slot: Vec<SlotId>,
    pub addresses: Vec<String>,
    pub address_index: FxHashMap<String, SlotId>,
    pub rack_slot_ids: Vec<SlotId>,
    pub inbound_slot_ids: Vec<SlotId>,
    pub outbound_slot_ids: Vec<SlotId>,
    pub staging_slot_ids: Vec<SlotId>,
}

impl SlotRegistry {
    #[inline]
    pub fn len(&self) -> usize {
        self.pos_x.len()
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.pos_x.is_empty()
    }

    #[inline]
    pub fn position(&self, id: SlotId) -> Vec2 {
        let i = id.index();
        Vec2::new(self.pos_x[i], self.pos_y[i])
    }

    #[inline]
    pub fn pose(&self, id: SlotId) -> Pose2D {
        let i = id.index();
        Pose2D::new(self.pos_x[i], self.pos_y[i], self.approach_yaw[i])
    }

    #[inline]
    pub fn lookup_address(&self, addr: &str) -> Option<SlotId> {
        self.address_index.get(addr).copied()
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct CompiledZone {
    pub id: ZoneId,
    pub name: String,
    pub spec_id: String,
    pub kind: ZoneKind,
    pub aabb: Aabb2,
    pub speed_limit_mps: Option<f32>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct CompiledRackRow {
    pub id: RackRowId,
    pub zone_id: ZoneId,
    pub aisle_id: AisleId,
    pub origin: Vec2,
    pub axis_dir: Vec2,
    pub face_normal: Vec2,
    pub access_side: RackAccessSide,
    pub bay_start: u32,
    pub bay_count: u32,
    pub rack_depth_m: f32,
    pub beam_height_m: f32,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct CompiledBay {
    pub id: BayId,
    pub rack_row_id: RackRowId,
    pub aisle_id: AisleId,
    pub zone_id: ZoneId,
    pub bay_index_in_aisle: u16,
    pub center: Vec2,
    pub face_center: Vec2,
    pub face_normal: Vec2,
    pub approach_yaw: f32,
    pub approach_node: NodeId,
    pub bay_width_m: f32,
    pub rack_depth_m: f32,
    pub beam_height_m: f32,
    pub obb: Obb2,
    pub level_count: u8,
    pub pallets_per_bay: u8,
    pub slot_start: u32,
    pub slot_count: u32,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct CompiledDock {
    pub id: DockId,
    pub spec_id: String,
    pub kind: DockKind,
    pub position: Vec2,
    pub approach_yaw: f32,
    pub approach_node: NodeId,
    pub throughput_pallets_per_hr: f32,
    pub slot_start: u32,
    pub slot_count: u32,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct CompiledStagingLane {
    pub id: LaneId,
    pub spec_id: String,
    pub origin: Vec2,
    pub dir: Vec2,
    pub access_rule: LaneAccessRule,
    pub approach_node: NodeId,
    pub slot_start: u32,
    pub slot_count: u32,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct CompiledCharger {
    pub id: ChargerId,
    pub spec_id: String,
    pub pose: Pose2D,
    pub approach_node: NodeId,
    pub power_w: f32,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct CompiledParkingBay {
    pub id: ParkingBayId,
    pub spec_id: String,
    pub pose: Pose2D,
    pub approach_node: NodeId,
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct StaticSpatialGrid {
    pub origin: Vec2,
    pub cell_size_m: f32,
    pub inv_cell_size: f32,
    pub cols: usize,
    pub rows: usize,
    pub cell_offsets: Vec<u32>,
    pub indices: Vec<u32>,
}

impl StaticSpatialGrid {
    pub fn build(bounds: Aabb2, cell_size_m: f32, obbs: &[Obb2]) -> Self {
        let size = bounds.size();
        let inv = 1.0 / cell_size_m;
        let cols = ((size.x * inv).ceil() as usize).max(1);
        let rows = ((size.y * inv).ceil() as usize).max(1);
        let total = cols * rows;
        let mut counts = vec![0u32; total];

        for obb in obbs {
            let a = obb.aabb();
            let (x0, y0, x1, y1) = Self::aabb_range(bounds.min, inv, cols, rows, a);
            for y in y0..=y1 {
                for x in x0..=x1 {
                    counts[y * cols + x] += 1;
                }
            }
        }

        let mut cell_offsets = vec![0u32; total + 1];
        for i in 0..total {
            cell_offsets[i + 1] = cell_offsets[i] + counts[i];
        }

        let mut indices = vec![0u32; cell_offsets[total] as usize];
        let mut cursor = cell_offsets[..total].to_vec();
        for (idx, obb) in obbs.iter().enumerate() {
            let a = obb.aabb();
            let (x0, y0, x1, y1) = Self::aabb_range(bounds.min, inv, cols, rows, a);
            for y in y0..=y1 {
                for x in x0..=x1 {
                    let c = y * cols + x;
                    indices[cursor[c] as usize] = idx as u32;
                    cursor[c] += 1;
                }
            }
        }

        Self {
            origin: bounds.min,
            cell_size_m,
            inv_cell_size: inv,
            cols,
            rows,
            cell_offsets,
            indices,
        }
    }

    #[inline]
    fn aabb_range(
        origin: Vec2,
        inv: f32,
        cols: usize,
        rows: usize,
        a: Aabb2,
    ) -> (usize, usize, usize, usize) {
        let x0 =
            (((a.min.x - origin.x) * inv).floor() as isize).clamp(0, cols as isize - 1) as usize;
        let y0 =
            (((a.min.y - origin.y) * inv).floor() as isize).clamp(0, rows as isize - 1) as usize;
        let x1 =
            (((a.max.x - origin.x) * inv).floor() as isize).clamp(0, cols as isize - 1) as usize;
        let y1 =
            (((a.max.y - origin.y) * inv).floor() as isize).clamp(0, rows as isize - 1) as usize;
        (x0, y0, x1, y1)
    }

    #[inline]
    pub fn query_aabb(&self, a: Aabb2, mut f: impl FnMut(u32)) {
        let (x0, y0, x1, y1) =
            Self::aabb_range(self.origin, self.inv_cell_size, self.cols, self.rows, a);
        for y in y0..=y1 {
            let row = y * self.cols;
            for x in x0..=x1 {
                let c = row + x;
                let s = self.cell_offsets[c] as usize;
                let e = self.cell_offsets[c + 1] as usize;
                for &idx in &self.indices[s..e] {
                    f(idx);
                }
            }
        }
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct RenderChunkMeta {
    pub chunk_id: u32,
    pub aabb: Aabb2,
    pub bay_indices: Vec<u32>,
    pub slot_count: u32,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct FleetSpawnResolved {
    pub vehicle_archetype_idx: u16,
    pub spawn_pose: Pose2D,
    pub initial_soc: f32,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct CompiledWorld {
    pub name: String,
    pub spec_hash: u64,
    pub bounds: Aabb2,
    pub ceiling_height_m: f32,
    pub static_sdf: StaticSdf2D,
    pub uprights: Vec<Obb2>,
    pub upright_grid: StaticSpatialGrid,
    pub bay_grid: StaticSpatialGrid,
    pub slot_center_grid: StaticSpatialGrid,
    pub zones: Vec<CompiledZone>,
    pub racks: Vec<CompiledRackRow>,
    pub bays: Vec<CompiledBay>,
    pub slots: SlotRegistry,
    pub docks: Vec<CompiledDock>,
    pub staging_lanes: Vec<CompiledStagingLane>,
    pub chargers: Vec<CompiledCharger>,
    pub parking_bays: Vec<CompiledParkingBay>,
    pub topology: TopologyGraph,
    pub vehicles: Vec<VehicleSpec>,
    pub pallets: Vec<PalletSpec>,
    pub fleet_spawns: Vec<FleetSpawnResolved>,
    pub render_chunks: Vec<RenderChunkMeta>,
    pub validation: ValidationReport,
}

impl CompiledWorld {
    pub fn static_clearance_obb(&self, body: Obb2) -> f32 {
        let mut clearance = self.static_sdf.clearance(body, true);
        if clearance <= 0.0 || clearance > 0.16 {
            return clearance;
        }
        self.upright_grid
            .query_aabb(body.aabb().expand(clearance), |i| {
                let post = self.uprights[i as usize];
                let delta = post.center - body.center;
                let radius = |obb: Obb2, axis: Vec2| {
                    obb.half_extents.x * axis.dot(obb.axis_x()).abs()
                        + obb.half_extents.y * axis.dot(obb.axis_y()).abs()
                };
                let mut separation = f32::NEG_INFINITY;
                for axis in [body.axis_x(), body.axis_y(), post.axis_x(), post.axis_y()] {
                    separation = separation
                        .max(delta.dot(axis).abs() - radius(body, axis) - radius(post, axis));
                }
                clearance = clearance.min(separation);
            });
        clearance
    }
}
