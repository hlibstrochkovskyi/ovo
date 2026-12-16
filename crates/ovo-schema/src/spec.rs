use crate::geom::{Obb2, Pose2D, Vec2, sqrt_f32, tan_f32};
use crate::ids::PalletId;
use serde::{Deserialize, Serialize};

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct LayoutSpec {
    pub schema_version: String,
    pub name: String,
    pub building: BuildingSpec,
    #[serde(default)]
    pub zones: Vec<ZoneSpec>,
    #[serde(default)]
    pub explicit_racks: Vec<ExplicitRackRowSpec>,
    #[serde(default)]
    pub docks: Vec<DockSpec>,
    #[serde(default)]
    pub staging_lanes: Vec<StagingLaneSpec>,
    #[serde(default)]
    pub chargers: Vec<ChargerSpec>,
    #[serde(default)]
    pub parking_bays: Vec<ParkingBaySpec>,
    #[serde(default)]
    pub highways: Vec<HighwaySpec>,
    #[serde(default)]
    pub addressing: AddressingSpec,
    #[serde(default)]
    pub traffic_policy: TrafficPolicySpec,
    pub vehicle_catalog: Vec<VehicleSpec>,
    pub pallet_catalog: Vec<PalletSpec>,
    #[serde(default)]
    pub fleet: Vec<FleetSpawnSpec>,
    #[serde(default = "default_sdf_resolution")]
    pub sdf_resolution_m: f32,
}

fn default_sdf_resolution() -> f32 {
    0.10
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct BuildingSpec {
    pub boundary_polygon: Vec<[f32; 2]>,
    pub ceiling_height_m: f32,
    #[serde(default)]
    pub exclusions: Vec<ExclusionSpec>,
    #[serde(default)]
    pub pillars: Vec<PillarSpec>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ExclusionSpec {
    pub id: String,
    pub polygon: Vec<[f32; 2]>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(tag = "shape", rename_all = "snake_case")]
pub enum PillarSpec {
    Rectangle {
        id: String,
        center: [f32; 2],
        width_m: f32,
        depth_m: f32,
        #[serde(default)]
        yaw_deg: f32,
    },
    Circle {
        id: String,
        center: [f32; 2],
        radius_m: f32,
    },
}

impl PillarSpec {
    pub fn id(&self) -> &str {
        match self {
            Self::Rectangle { id, .. } | Self::Circle { id, .. } => id,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ZoneKind {
    StorageParametric,
    InboundDock,
    OutboundDock,
    Staging,
    Charging,
    Parking,
    Highway,
    AutoPort,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ZoneSpec {
    pub id: String,
    pub name: String,
    pub kind: ZoneKind,
    pub polygon: Vec<[f32; 2]>,
    #[serde(default)]
    pub storage_fill: Option<ParametricStorageSpec>,
    #[serde(default)]
    pub speed_limit_mps: Option<f32>,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum AisleDirectionPolicy {
    #[default]
    TwoWaySplit,
    AlternatingOneWay,
    AllForward,
    AllReverse,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ParametricStorageSpec {
    #[serde(default)]
    pub orientation_deg: f32,
    pub aisle_width_m: f32,
    pub cross_aisle_width_m: f32,
    pub cross_aisle_interval_bays: u16,
    #[serde(default)]
    pub aisle_direction: AisleDirectionPolicy,
    pub rack: RackSpec,
    #[serde(default = "default_pillar_clearance")]
    pub pillar_clearance_m: f32,
}

fn default_pillar_clearance() -> f32 {
    0.25
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct RackSpec {
    pub bay_width_m: f32,
    pub rack_depth_m: f32,
    pub pallets_per_bay: u8,
    pub upright_width_m: f32,
    pub upright_depth_m: f32,
    pub beam_height_m: f32,
    pub flue_gap_m: f32,
    pub level_heights_m: Vec<f32>,
    pub level_clearances_m: Vec<f32>,
    pub max_weight_per_slot_kg: f32,
    #[serde(default = "default_true")]
    pub back_to_back: bool,
}

fn default_true() -> bool {
    true
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ExplicitRackRowSpec {
    pub id: String,
    pub zone_id: String,
    pub origin: [f32; 2],
    pub yaw_deg: f32,
    pub bay_count: u16,
    pub rack: RackSpec,
    pub access_side: RackAccessSide,
    #[serde(default = "default_explicit_aisle_width")]
    pub aisle_width_m: f32,
}

fn default_explicit_aisle_width() -> f32 {
    4.0
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum RackAccessSide {
    Left,
    Right,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum DockKind {
    Inbound,
    Outbound,
    AutoConveyorIn,
    AutoConveyorOut,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct DockSpec {
    pub id: String,
    pub kind: DockKind,
    pub position: [f32; 2],
    pub approach_yaw_deg: f32,
    pub slot_count: u8,
    pub slot_pitch_m: f32,
    pub throughput_pallets_per_hr: f32,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum LaneAccessRule {
    Lifo,
    Fifo,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct StagingLaneSpec {
    pub id: String,
    pub origin: [f32; 2],
    pub direction_deg: f32,
    pub depth_slots: u8,
    pub slot_pitch_m: f32,
    pub lane_width_m: f32,
    pub access_rule: LaneAccessRule,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ChargerSpec {
    pub id: String,
    pub position: [f32; 2],
    pub approach_yaw_deg: f32,
    pub power_w: f32,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ParkingBaySpec {
    pub id: String,
    pub position: [f32; 2],
    pub yaw_deg: f32,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct HighwaySpec {
    pub id: String,
    pub start: [f32; 2],
    pub end: [f32; 2],
    pub width_m: f32,
    pub speed_limit_mps: f32,
    pub bidirectional: bool,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct AddressingSpec {
    pub prefix_separator: String,
    pub aisle_prefix: String,
    pub bay_prefix: String,
    pub level_prefix: String,
    pub slot_prefix: String,
}

impl Default for AddressingSpec {
    fn default() -> Self {
        Self {
            prefix_separator: "-".to_string(),
            aisle_prefix: "A".to_string(),
            bay_prefix: "B".to_string(),
            level_prefix: "L".to_string(),
            slot_prefix: "P".to_string(),
        }
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct TrafficPolicySpec {
    pub highway_speed_limit_mps: f32,
    pub cross_aisle_speed_limit_mps: f32,
    pub rack_aisle_speed_limit_mps: f32,
    pub rack_aisle_transit_penalty: f32,
    pub ast_safety_clearance_m: f32,
    pub ast_tight_warning_margin_m: f32,
    pub max_dead_end_length_m: f32,
    #[serde(default = "default_two_lane_min_width")]
    pub two_lane_min_width_m: f32,
}

fn default_two_lane_min_width() -> f32 {
    5.0
}

impl Default for TrafficPolicySpec {
    fn default() -> Self {
        Self {
            highway_speed_limit_mps: 4.5,
            cross_aisle_speed_limit_mps: 3.5,
            rack_aisle_speed_limit_mps: 2.5,
            rack_aisle_transit_penalty: 25.0,
            ast_safety_clearance_m: 0.20,
            ast_tight_warning_margin_m: 0.30,
            max_dead_end_length_m: 25.0,
            two_lane_min_width_m: default_two_lane_min_width(),
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum WheelConfig {
    ThreeWheel,
    FourWheel,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct VehicleSpec {
    pub id: String,
    pub name: String,
    pub wheels: WheelConfig,
    pub wheelbase_m: f32,
    pub track_width_m: f32,
    pub front_overhang_m: f32,
    pub rear_overhang_m: f32,
    pub chassis_width_m: f32,
    pub counterweight_width_m: f32,
    pub counterweight_length_m: f32,
    pub fork_length_m: f32,
    pub fork_width_m: f32,
    pub fork_spacing_m: f32,
    pub fork_thickness_m: f32,
    pub collapsed_mast_height_m: f32,
    pub free_lift_height_m: f32,
    pub max_lift_height_m: f32,
    pub mast_tilt_min_deg: f32,
    pub mast_tilt_max_deg: f32,
    pub max_steer_deg: f32,
    pub max_steer_rate_rad_s: f32,
    pub max_speed_empty_mps: f32,
    pub max_speed_loaded_mps: f32,
    pub max_reverse_speed_mps: f32,
    pub max_elevated_speed_mps: f32,
    pub elevated_threshold_m: f32,
    pub max_accel_mps2: f32,
    pub max_decel_mps2: f32,
    pub max_emergency_decel_mps2: f32,
    pub base_lateral_accel_mps2: f32,
    pub lift_speed_empty_mps: f32,
    pub lift_speed_loaded_mps: f32,
    pub lower_speed_mps: f32,
    pub tilt_rate_deg_s: f32,
    pub tare_mass_kg: f32,
    pub carriage_mass_kg: f32,
    pub max_payload_kg: f32,
    pub battery_capacity_wh: f32,
    pub idle_power_w: f32,
    pub drive_efficiency: f32,
    pub hydraulic_efficiency: f32,
    pub regen_efficiency: f32,
    pub charge_rate_w: f32,
    pub rolling_resistance_coeff: f32,
    #[serde(default)]
    pub measured_wa_m: Option<f32>,
    #[serde(default)]
    pub measured_b13_m: Option<f32>,
    #[serde(default)]
    pub asset: Option<VehicleAssetManifest>,
}

impl VehicleSpec {
    pub fn default_counterbalance_electric() -> Self {
        Self {
            id: "cb_3w_20t".to_string(),
            name: "Counterbalance 3W Electric 2.0t".to_string(),
            wheels: WheelConfig::ThreeWheel,
            wheelbase_m: 1.42,
            track_width_m: 0.96,
            front_overhang_m: 0.36,
            rear_overhang_m: 0.44,
            chassis_width_m: 1.12,
            counterweight_width_m: 1.14,
            counterweight_length_m: 0.52,
            fork_length_m: 1.15,
            fork_width_m: 0.12,
            fork_spacing_m: 0.56,
            fork_thickness_m: 0.045,
            collapsed_mast_height_m: 2.25,
            free_lift_height_m: 1.65,
            max_lift_height_m: 6.50,
            mast_tilt_min_deg: -5.0,
            mast_tilt_max_deg: 6.0,
            max_steer_deg: 84.0,
            max_steer_rate_rad_s: 2.2,
            max_speed_empty_mps: 4.2,
            max_speed_loaded_mps: 3.4,
            max_reverse_speed_mps: 3.0,
            max_elevated_speed_mps: 0.75,
            elevated_threshold_m: 0.50,
            max_accel_mps2: 1.4,
            max_decel_mps2: 2.2,
            max_emergency_decel_mps2: 4.0,
            base_lateral_accel_mps2: 2.4,
            lift_speed_empty_mps: 0.52,
            lift_speed_loaded_mps: 0.36,
            lower_speed_mps: 0.48,
            tilt_rate_deg_s: 6.0,
            tare_mass_kg: 3350.0,
            carriage_mass_kg: 260.0,
            max_payload_kg: 2000.0,
            battery_capacity_wh: 24_000.0,
            idle_power_w: 180.0,
            drive_efficiency: 0.86,
            hydraulic_efficiency: 0.72,
            regen_efficiency: 0.45,
            charge_rate_w: 12_000.0,
            rolling_resistance_coeff: 0.018,
            measured_wa_m: None,
            measured_b13_m: None,
            asset: None,
        }
    }

    pub fn max_steer_rad(&self) -> f32 {
        self.max_steer_deg.clamp(1.0, 90.0).to_radians()
    }

    pub fn inner_pivot_offset_m(&self) -> f32 {
        if let Some(m) = self.measured_b13_m {
            return m.max(0.0);
        }
        let deg = self.max_steer_deg.clamp(1.0, 90.0);
        if self.wheels == WheelConfig::ThreeWheel && deg >= 89.5 {
            0.0
        } else {
            let t = tan_f32(deg.to_radians());
            let base = if t.abs() < 1e-5 {
                1e5
            } else {
                self.wheelbase_m / t.abs()
            };
            match self.wheels {
                WheelConfig::ThreeWheel => base,
                WheelConfig::FourWheel => base + 0.5 * self.track_width_m,
            }
        }
    }

    pub fn outer_turning_radius_m(&self) -> f32 {
        if let Some(m) = self.measured_wa_m {
            return m.max(0.1);
        }
        let b13 = self.inner_pivot_offset_m();
        let rear_x = self.wheelbase_m + self.rear_overhang_m;
        let outer_y = b13 + 0.5 * self.counterweight_width_m.max(self.chassis_width_m);
        sqrt_f32(rear_x * rear_x + outer_y * outer_y)
    }

    pub fn vdi2198_ast_m(&self, pallet: &PalletSpec, safety_clearance_m: f32) -> f32 {
        let wa = self.outer_turning_radius_m();
        let b13 = self.inner_pivot_offset_m();
        let load_reach = self.front_overhang_m + pallet.length_m.max(self.fork_length_m);
        let half_w = 0.5 * pallet.width_m;
        let load_sweep = if half_w > b13 {
            let dy = half_w - b13;
            sqrt_f32(load_reach * load_reach + dy * dy)
        } else {
            load_reach
        };
        wa + load_sweep + safety_clearance_m
    }

    pub fn chassis_obb(&self, pose: Pose2D) -> Obb2 {
        let min_x = -(self.wheelbase_m + self.rear_overhang_m);
        let max_x = self.front_overhang_m;
        let half_w = 0.5 * self.chassis_width_m.max(self.counterweight_width_m);
        Obb2::from_local_box(pose, min_x, max_x, -half_w, half_w)
    }

    pub fn forks_obb(&self, pose: Pose2D) -> Obb2 {
        let min_x = self.front_overhang_m;
        let max_x = self.front_overhang_m + self.fork_length_m;
        let half_w = 0.5 * (self.fork_spacing_m + self.fork_width_m);
        Obb2::from_local_box(pose, min_x, max_x, -half_w, half_w)
    }

    pub fn pallet_obb(&self, pose: Pose2D, pallet: &PalletSpec) -> Obb2 {
        let min_x = self.front_overhang_m;
        let max_x = self.front_overhang_m + pallet.length_m;
        let half_w = 0.5 * pallet.width_m;
        Obb2::from_local_box(pose, min_x, max_x, -half_w, half_w)
    }

    pub fn max_bounding_radius_m(&self, pallet: Option<&PalletSpec>) -> f32 {
        let rear_x = self.wheelbase_m + self.rear_overhang_m;
        let rear_y = 0.5 * self.counterweight_width_m.max(self.chassis_width_m);
        let r_rear = sqrt_f32(rear_x * rear_x + rear_y * rear_y);
        let (front_x, front_y) = match pallet {
            Some(p) => (
                self.front_overhang_m + p.length_m.max(self.fork_length_m),
                0.5 * p.width_m.max(self.chassis_width_m),
            ),
            None => (
                self.front_overhang_m + self.fork_length_m,
                0.5 * self.chassis_width_m,
            ),
        };
        let r_front = sqrt_f32(front_x * front_x + front_y * front_y);
        r_rear.max(r_front)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum AxisSpec {
    PosX,
    NegX,
    PosY,
    NegY,
    PosZ,
    NegZ,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct VehicleAssetManifest {
    pub glb_path: String,
    pub scale: f32,
    pub forward_axis: AxisSpec,
    pub up_axis: AxisSpec,
    pub origin_offset_m: [f32; 3],
    pub measured_chassis_extents_m: Option<[f32; 3]>,
    pub rig_nodes: VehicleRigNodes,
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct VehicleRigNodes {
    pub root: Option<String>,
    pub chassis: Option<String>,
    pub wheel_fl: Option<String>,
    pub wheel_fr: Option<String>,
    pub steer_rl: Option<String>,
    pub steer_rr: Option<String>,
    pub steer_rear: Option<String>,
    pub mast_outer: Option<String>,
    pub mast_stage_1: Option<String>,
    pub mast_stage_2: Option<String>,
    pub carriage: Option<String>,
    pub forks: Option<String>,
    pub fork_heel: Option<String>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct PalletSpec {
    pub id: String,
    pub length_m: f32,
    pub width_m: f32,
    pub height_m: f32,
    pub pocket_height_m: f32,
    pub max_mass_kg: f32,
}

impl PalletSpec {
    pub fn eur_pallet() -> Self {
        Self {
            id: "eur_1200x800".to_string(),
            length_m: 1.20,
            width_m: 0.80,
            height_m: 1.35,
            pocket_height_m: 0.145,
            max_mass_kg: 1500.0,
        }
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct FleetSpawnSpec {
    pub vehicle_id: String,
    pub count: u32,
    #[serde(default)]
    pub initial_soc_min: Option<f32>,
    #[serde(default)]
    pub initial_soc_max: Option<f32>,
    #[serde(default)]
    pub explicit_spawns: Vec<Pose2D>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum VelocityClass {
    A,
    B,
    C,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum WmsCommand {
    Putaway {
        command_id: u64,
        sku_id: u32,
        pallet_spec_id: String,
        mass_kg: f32,
        velocity_class: VelocityClass,
        source_dock_id: String,
        target_address: Option<String>,
    },
    Retrieve {
        command_id: u64,
        sku_id: u32,
        pallet_id: Option<PalletId>,
        target_dock_id: String,
        sequence_index: u32,
        deadline_tick: u64,
    },
    Relocate {
        command_id: u64,
        pallet_id: PalletId,
        target_address: Option<String>,
    },
}

impl LayoutSpec {
    pub fn from_json(data: &str) -> Result<Self, crate::error::SchemaError> {
        Ok(serde_json::from_str(data)?)
    }

    pub fn to_json_pretty(&self) -> Result<String, crate::error::SchemaError> {
        Ok(serde_json::to_string_pretty(self)?)
    }

    pub fn from_yaml(data: &str) -> Result<Self, crate::error::SchemaError> {
        Ok(serde_yaml::from_str(data)?)
    }

    pub fn to_yaml(&self) -> Result<String, crate::error::SchemaError> {
        Ok(serde_yaml::to_string(self)?)
    }

    pub fn find_vehicle(&self, id: &str) -> Option<(usize, &VehicleSpec)> {
        self.vehicle_catalog
            .iter()
            .enumerate()
            .find(|(_, v)| v.id == id)
    }

    pub fn find_pallet(&self, id: &str) -> Option<(usize, &PalletSpec)> {
        self.pallet_catalog
            .iter()
            .enumerate()
            .find(|(_, p)| p.id == id)
    }

    pub fn world_bounds_hint(&self) -> Vec2 {
        let mut max = Vec2::ZERO;
        for &[x, y] in &self.building.boundary_polygon {
            max = max.max(Vec2::new(x, y));
        }
        max
    }
}
