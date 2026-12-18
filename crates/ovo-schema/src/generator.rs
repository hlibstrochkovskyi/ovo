use crate::compiler::default_rack_spec;
use crate::geom::Pose2D;
use crate::spec::{
    AddressingSpec, AisleDirectionPolicy, BuildingSpec, ChargerSpec, DockKind, DockSpec,
    ExplicitRackRowSpec, FleetSpawnSpec, HighwaySpec, LaneAccessRule, LayoutSpec, PalletSpec,
    ParametricStorageSpec, ParkingBaySpec, PillarSpec, RackAccessSide, StagingLaneSpec,
    TrafficPolicySpec, VehicleSpec, ZoneKind, ZoneSpec,
};

#[derive(Clone, Debug)]
pub struct MegaWarehouseConfig {
    pub width_m: f32,
    pub depth_m: f32,
    pub g_shaped: bool,
    pub aisle_width_m: f32,
    pub levels: usize,
    pub forklift_count: u32,
    pub inbound_docks: u32,
    pub outbound_docks: u32,
    pub charger_count: u32,
    pub include_pillars: bool,
    pub sdf_resolution_m: f32,
}

impl Default for MegaWarehouseConfig {
    fn default() -> Self {
        Self {
            width_m: 190.0,
            depth_m: 120.0,
            g_shaped: false,
            aisle_width_m: 3.9,
            levels: 5,
            forklift_count: 180,
            inbound_docks: 12,
            outbound_docks: 12,
            charger_count: 36,
            include_pillars: true,
            sdf_resolution_m: 0.10,
        }
    }
}

impl MegaWarehouseConfig {
    pub fn large() -> Self {
        Self {
            width_m: 300.,
            depth_m: 200.,
            forklift_count: 320,
            charger_count: 60,
            inbound_docks: 20,
            outbound_docks: 20,
            ..Self::default()
        }
    }

    pub fn hub() -> Self {
        MegaWarehouseConfig {
            width_m: 120.0,
            depth_m: 80.0,
            aisle_width_m: 4.1,
            levels: 4,
            forklift_count: 64,
            inbound_docks: 6,
            outbound_docks: 6,
            charger_count: 16,
            ..MegaWarehouseConfig::default()
        }
    }
}

pub fn mega_warehouse_spec(cfg: &MegaWarehouseConfig) -> LayoutSpec {
    let w = cfg.width_m;
    let d = cfg.depth_m;
    let boundary_polygon = if cfg.g_shaped {
        vec![
            [0.0, 0.0],
            [w, 0.0],
            [w, d * 0.65],
            [w * 0.65, d * 0.65],
            [w * 0.65, d],
            [0.0, d],
        ]
    } else {
        vec![[0.0, 0.0], [w, 0.0], [w, d], [0.0, d]]
    };

    let dock_apron = 16.0f32;
    let parking_start = dock_apron + 2.5;
    let east_limit = if cfg.g_shaped {
        d * 0.65 - 6.0
    } else {
        d - 8.0
    };
    let north_width = (if cfg.g_shaped {
        w * 0.65 - 20.0
    } else {
        w - 20.0
    })
    .max(0.0);
    let bays_per_side = |end: f32, pitch: f32| {
        ((end - parking_start) / pitch).floor() as usize + usize::from(end >= parking_start)
    };
    let side_count = |pitch| bays_per_side(d - 8.0, pitch) + bays_per_side(east_limit, pitch);
    let p_count = cfg.forklift_count.max(4) as usize;
    let ch_count = cfg.charger_count.max(1) as usize;
    let north_count = |pitch: f32| (north_width / pitch).floor() as usize;
    let min_pitch = 1.65;
    let extra_row =
        p_count + ch_count > side_count(min_pitch) + north_count(min_pitch) && d >= 52.0;
    let rows = if extra_row { 3 } else { 1 };
    let pitch = [2.6, 2.4, 2.2, 2.0, 1.8, min_pitch]
        .into_iter()
        .find(|&pitch| p_count + ch_count <= side_count(pitch) + rows * north_count(pitch))
        .unwrap_or(min_pitch);
    let north_bays = p_count.saturating_sub(side_count(pitch));
    let north_road = d - 6.4;
    let storage_y0 = dock_apron;
    let storage_y1 = if extra_row { d - 22.4 } else { d - 10.0 };
    let storage_x0 = 8.0;
    let storage_x1 = w - 8.0;

    let rack = default_rack_spec(cfg.levels);
    let cross_w = 5.0f32.max(cfg.aisle_width_m);
    let cross_interval = 12u16;
    let block_span = cross_interval as f32 * rack.bay_width_m + cross_w;
    let row_pitch = cfg.aisle_width_m + 2.0 * rack.rack_depth_m + rack.flue_gap_m;
    let mut pillars = Vec::new();
    if cfg.include_pillars && row_pitch >= 1.0 && w.is_finite() && d.is_finite() {
        let mut px = storage_x0 + cross_w + 0.5 * cross_interval as f32 * rack.bay_width_m;
        let mut pid = 0u32;
        while px < storage_x1 - cross_w - 2.0 {
            let mut py = storage_y0 + 3.0 * row_pitch - 0.5 * rack.flue_gap_m;
            while py < storage_y1 - 14.0 {
                if !cfg.g_shaped || px < w * 0.60 || py < d * 0.60 {
                    pillars.push(PillarSpec::Rectangle {
                        id: format!("COL-{:02}", pid),
                        center: [px, py],
                        width_m: 0.50,
                        depth_m: 0.50,
                        yaw_deg: 0.0,
                    });
                    pid += 1;
                }
                py += 4.0 * row_pitch;
            }
            px += block_span;
        }
    }

    let storage_poly = if cfg.g_shaped {
        vec![
            [storage_x0, storage_y0],
            [storage_x1, storage_y0],
            [storage_x1, d * 0.65 - 6.0],
            [w * 0.65 - 6.0, d * 0.65 - 6.0],
            [w * 0.65 - 6.0, storage_y1],
            [storage_x0, storage_y1],
        ]
    } else {
        vec![
            [storage_x0, storage_y0],
            [storage_x1, storage_y0],
            [storage_x1, storage_y1],
            [storage_x0, storage_y1],
        ]
    };

    let zones = vec![ZoneSpec {
        id: "Z1".to_string(),
        name: "Main Selective Storage".to_string(),
        kind: ZoneKind::StorageParametric,
        polygon: storage_poly,
        storage_fill: Some(ParametricStorageSpec {
            orientation_deg: 0.0,
            aisle_width_m: cfg.aisle_width_m,
            cross_aisle_width_m: cross_w,
            cross_aisle_interval_bays: cross_interval,
            aisle_direction: AisleDirectionPolicy::TwoWaySplit,
            rack,
            pillar_clearance_m: 0.30,
        }),
        speed_limit_mps: None,
    }];

    let mut highways = vec![
        HighwaySpec {
            id: "HW-SOUTH".to_string(),
            start: [storage_x0, dock_apron - 3.5],
            end: [storage_x1, dock_apron - 3.5],
            width_m: 6.0,
            speed_limit_mps: 4.5,
            bidirectional: true,
        },
        HighwaySpec {
            id: "HW-NORTH".to_string(),
            start: [storage_x0, north_road],
            end: [
                if cfg.g_shaped {
                    w * 0.65 - 6.0
                } else {
                    storage_x1
                },
                north_road,
            ],
            width_m: 5.5,
            speed_limit_mps: 4.5,
            bidirectional: true,
        },
        HighwaySpec {
            id: "HW-WEST".to_string(),
            start: [6.0, dock_apron - 3.5],
            end: [6.0, north_road],
            width_m: 4.0,
            speed_limit_mps: 4.5,
            bidirectional: true,
        },
        HighwaySpec {
            id: "HW-EAST".to_string(),
            start: [w - 6.0, dock_apron - 3.5],
            end: [
                w - 6.0,
                if cfg.g_shaped {
                    d * 0.65 - 5.0
                } else {
                    north_road
                },
            ],
            width_m: 4.0,
            speed_limit_mps: 4.5,
            bidirectional: true,
        },
    ];

    if extra_row {
        highways.push(HighwaySpec {
            id: "HW-PARKING".to_string(),
            start: [storage_x0, north_road - 12.4],
            end: [north_width + 12.0, north_road - 12.4],
            width_m: 5.5,
            speed_limit_mps: 3.0,
            bidirectional: true,
        });
    }

    let mut docks = Vec::new();
    let total_docks = (cfg.inbound_docks + cfg.outbound_docks).max(1);
    let dock_span = (storage_x1 - storage_x0 - 8.0).max(10.0);
    let dock_step = dock_span / total_docks as f32;
    for i in 0..cfg.inbound_docks {
        let x = storage_x0 + 4.0 + (i as f32 + 0.5) * dock_step;
        docks.push(DockSpec {
            id: format!("IN-{:02}", i),
            kind: DockKind::Inbound,
            position: [x, 3.0],
            approach_yaw_deg: -90.0,
            slot_count: 3,
            slot_pitch_m: 1.35,
            throughput_pallets_per_hr: 45.0,
        });
    }
    for i in 0..cfg.outbound_docks {
        let x = storage_x0 + 4.0 + ((cfg.inbound_docks + i) as f32 + 0.5) * dock_step;
        docks.push(DockSpec {
            id: format!("OUT-{:02}", i),
            kind: DockKind::Outbound,
            position: [x, 3.0],
            approach_yaw_deg: -90.0,
            slot_count: 3,
            slot_pitch_m: 1.35,
            throughput_pallets_per_hr: 45.0,
        });
    }

    let mut staging_lanes = Vec::new();
    for i in 0..cfg.outbound_docks.min(12) {
        let x = storage_x0 + 4.0 + ((cfg.inbound_docks + i) as f32 + 0.5) * dock_step;
        staging_lanes.push(StagingLaneSpec {
            id: format!("STG-{:02}", i),
            origin: [x, 6.2],
            direction_deg: 90.0,
            depth_slots: 3,
            slot_pitch_m: 1.35,
            lane_width_m: 1.15,
            access_rule: LaneAccessRule::Lifo,
        });
    }

    let mut chargers = Vec::new();
    let shared_bays = north_bays.min(north_count(pitch).saturating_sub(ch_count));
    let ch_step = north_width / (shared_bays + ch_count) as f32;
    for i in 0..ch_count {
        chargers.push(ChargerSpec {
            id: format!("CHG-{:02}", i),
            position: [10.0 + (i as f32 + 0.5) * ch_step, d - 2.2],
            approach_yaw_deg: -90.0,
            power_w: 12_000.0,
        });
    }

    let mut parking_bays = Vec::new();
    let add_bay = |bays: &mut Vec<ParkingBaySpec>, x: f32, y: f32, yaw_deg: f32| {
        let id = format!("PRK-{:03}", bays.len());
        bays.push(ParkingBaySpec {
            id,
            position: [x, y],
            yaw_deg,
        });
    };

    for (x, end, yaw) in [(2.1, d - 8.0, 0.0), (w - 2.1, east_limit, 180.0)] {
        for i in 0..bays_per_side(end, pitch).min(p_count - parking_bays.len()) {
            add_bay(&mut parking_bays, x, parking_start + i as f32 * pitch, yaw);
        }
    }
    for i in ch_count..ch_count + shared_bays {
        add_bay(
            &mut parking_bays,
            10.0 + (i as f32 + 0.5) * ch_step,
            d - 2.1,
            -90.0,
        );
    }
    if extra_row {
        for (y, yaw) in [(north_road - 4.2, 90.0), (north_road - 8.2, -90.0)] {
            for i in 0..north_count(pitch).min(p_count - parking_bays.len()) {
                add_bay(&mut parking_bays, 10.0 + (i as f32 + 0.5) * pitch, y, yaw);
            }
        }
    }

    let ceiling_height_m = (cfg.levels as f32 * 1.50 + 2.5).max(10.0);

    LayoutSpec {
        schema_version: "1.0".to_string(),
        name: if cfg.g_shaped {
            "Mega Hub G-Shaped".to_string()
        } else {
            "Mega Hub Standard".to_string()
        },
        building: BuildingSpec {
            boundary_polygon,
            ceiling_height_m,
            exclusions: Vec::new(),
            pillars,
        },
        zones,
        explicit_racks: Vec::new(),
        docks,
        staging_lanes,
        chargers,
        parking_bays,
        highways,
        addressing: AddressingSpec::default(),
        traffic_policy: TrafficPolicySpec::default(),
        vehicle_catalog: vec![VehicleSpec::default_counterbalance_electric()],
        pallet_catalog: vec![PalletSpec::eur_pallet()],
        fleet: vec![FleetSpawnSpec {
            vehicle_id: "cb_3w_20t".to_string(),
            count: cfg.forklift_count,
            initial_soc_min: Some(0.55),
            initial_soc_max: Some(1.0),
            explicit_spawns: Vec::new(),
        }],
        sdf_resolution_m: cfg.sdf_resolution_m,
    }
}

pub fn driving_school_spec(aisle_width_m: f32) -> LayoutSpec {
    let w = 24.0f32;
    let d = 16.0f32;
    let mut rack = default_rack_spec(3);
    rack.bay_width_m = 3.0;
    let rack_y_south = 0.5 * d - 0.5 * aisle_width_m - 0.5 * rack.rack_depth_m;
    let rack_y_north = 0.5 * d + 0.5 * aisle_width_m + 0.5 * rack.rack_depth_m;

    LayoutSpec {
        schema_version: "1.0".to_string(),
        name: "Driving School Arena".to_string(),
        building: BuildingSpec {
            boundary_polygon: vec![[0.0, 0.0], [w, 0.0], [w, d], [0.0, d]],
            ceiling_height_m: 8.0,
            exclusions: Vec::new(),
            pillars: Vec::new(),
        },
        zones: vec![ZoneSpec {
            id: "DS".to_string(),
            name: "Driving School".to_string(),
            kind: ZoneKind::Highway,
            polygon: vec![
                [0.5, 0.5],
                [w - 0.5, 0.5],
                [w - 0.5, d - 0.5],
                [0.5, d - 0.5],
            ],
            storage_fill: None,
            speed_limit_mps: None,
        }],
        explicit_racks: vec![
            ExplicitRackRowSpec {
                id: "DS-SOUTH".to_string(),
                zone_id: "DS".to_string(),
                origin: [5.0, rack_y_south],
                yaw_deg: 0.0,
                bay_count: 5,
                rack: rack.clone(),
                access_side: RackAccessSide::Left,
                aisle_width_m,
            },
            ExplicitRackRowSpec {
                id: "DS-NORTH".to_string(),
                zone_id: "DS".to_string(),
                origin: [5.0, rack_y_north],
                yaw_deg: 0.0,
                bay_count: 5,
                rack,
                access_side: RackAccessSide::Right,
                aisle_width_m,
            },
        ],
        docks: vec![DockSpec {
            id: "DS-IN".to_string(),
            kind: DockKind::Inbound,
            position: [2.5, 0.5 * d],
            approach_yaw_deg: 180.0,
            slot_count: 1,
            slot_pitch_m: 1.4,
            throughput_pallets_per_hr: 60.0,
        }],
        staging_lanes: Vec::new(),
        chargers: vec![ChargerSpec {
            id: "DS-CHG".to_string(),
            position: [w - 2.5, 0.5 * d],
            approach_yaw_deg: 0.0,
            power_w: 12_000.0,
        }],
        parking_bays: vec![ParkingBaySpec {
            id: "DS-PRK".to_string(),
            position: [3.5, 0.5 * d],
            yaw_deg: 0.0,
        }],
        highways: vec![HighwaySpec {
            id: "DS-HW".to_string(),
            start: [2.5, 0.5 * d],
            end: [w - 2.5, 0.5 * d],
            width_m: aisle_width_m,
            speed_limit_mps: 3.5,
            bidirectional: true,
        }],
        addressing: AddressingSpec::default(),
        traffic_policy: TrafficPolicySpec::default(),
        vehicle_catalog: vec![VehicleSpec::default_counterbalance_electric()],
        pallet_catalog: vec![PalletSpec::eur_pallet()],
        fleet: vec![FleetSpawnSpec {
            vehicle_id: "cb_3w_20t".to_string(),
            count: 1,
            initial_soc_min: Some(1.0),
            initial_soc_max: Some(1.0),
            explicit_spawns: vec![Pose2D::new(4.0, 0.5 * d, 0.0)],
        }],
        sdf_resolution_m: 0.05,
    }
}
