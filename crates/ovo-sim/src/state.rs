use ovo_schema::geom::Pose2D;
use ovo_schema::ids::{ChargerId, ForkliftId, PalletId, SlotId, TaskId};
use ovo_schema::spec::VelocityClass;
use ovo_schema::world::CompiledWorld;
use serde::{Deserialize, Serialize};

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[repr(u8)]
pub enum SlotOccupancy {
    Empty = 0,
    ReservedInbound = 1,
    Occupied = 2,
    ReservedOutbound = 3,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[repr(u8)]
pub enum DockPhase {
    Transit = 0,
    ApproachAlign = 1,
    InsertForks = 2,
    LiftAndTilt = 3,
    ExtractReverse = 4,
    LowerToTravel = 5,
    DropPosition = 6,
    DropLowerAndLevel = 7,
    RetractReverse = 8,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[repr(u8)]
pub enum PalletLocation {
    InboundQueue = 0,
    InSlot = 1,
    Carried = 2,
    Shipped = 3,
}

#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
pub struct PalletRecord {
    pub id: PalletId,
    pub archetype_idx: u16,
    pub sku_id: u32,
    pub mass_kg: f32,
    pub velocity_class: VelocityClass,
    pub location: PalletLocation,
    pub holder_slot: SlotId,
    pub holder_forklift: ForkliftId,
    pub reserved_by_task: TaskId,
    pub created_tick: u64,
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct PalletStore {
    pub records: Vec<PalletRecord>,
}

impl PalletStore {
    pub fn spawn(
        &mut self,
        archetype_idx: u16,
        sku_id: u32,
        mass_kg: f32,
        velocity_class: VelocityClass,
        slot: SlotId,
        tick: u64,
    ) -> PalletId {
        let id = PalletId::new(self.records.len() as u32);
        self.records.push(PalletRecord {
            id,
            archetype_idx,
            sku_id,
            mass_kg,
            velocity_class,
            location: if slot.is_valid() {
                PalletLocation::InSlot
            } else {
                PalletLocation::InboundQueue
            },
            holder_slot: slot,
            holder_forklift: ForkliftId::INVALID,
            reserved_by_task: TaskId::INVALID,
            created_tick: tick,
        });
        id
    }

    #[inline]
    pub fn get(&self, id: PalletId) -> Option<&PalletRecord> {
        if !id.is_valid() {
            return None;
        }
        self.records.get(id.index())
    }

    #[inline]
    pub fn get_mut(&mut self, id: PalletId) -> Option<&mut PalletRecord> {
        if !id.is_valid() {
            return None;
        }
        self.records.get_mut(id.index())
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct SlotStateSoA {
    pub occupancy: Vec<SlotOccupancy>,
    pub pallet_id: Vec<PalletId>,
    pub reserved_by_task: Vec<TaskId>,
}

impl SlotStateSoA {
    pub fn new(slot_count: usize) -> Self {
        Self {
            occupancy: vec![SlotOccupancy::Empty; slot_count],
            pallet_id: vec![PalletId::INVALID; slot_count],
            reserved_by_task: vec![TaskId::INVALID; slot_count],
        }
    }

    #[inline]
    pub fn is_accessible(&self, world: &CompiledWorld, slot: SlotId) -> bool {
        let mut blocker = world.slots.blocked_by_slot[slot.index()];
        while blocker.is_valid() {
            if self.occupancy[blocker.index()] != SlotOccupancy::Empty {
                return false;
            }
            blocker = world.slots.blocked_by_slot[blocker.index()];
        }
        true
    }

    pub fn can_store(&self, world: &CompiledWorld, slot: SlotId) -> bool {
        if !self.is_accessible(world, slot) {
            return false;
        }
        let mut behind = world.slots.unblocks_slot[slot.index()];
        while behind.is_valid() {
            if matches!(
                self.occupancy[behind.index()],
                SlotOccupancy::ReservedInbound | SlotOccupancy::ReservedOutbound
            ) {
                return false;
            }
            behind = world.slots.unblocks_slot[behind.index()];
        }
        true
    }

    #[inline]
    pub fn reserve_inbound(&mut self, slot: SlotId, task: TaskId) -> bool {
        let i = slot.index();
        if self.occupancy[i] != SlotOccupancy::Empty {
            return false;
        }
        self.occupancy[i] = SlotOccupancy::ReservedInbound;
        self.reserved_by_task[i] = task;
        true
    }

    #[inline]
    pub fn commit_place(&mut self, slot: SlotId, pallet: PalletId) -> bool {
        let i = slot.index();
        if !matches!(
            self.occupancy[i],
            SlotOccupancy::Empty | SlotOccupancy::ReservedInbound
        ) {
            return false;
        }
        self.occupancy[i] = SlotOccupancy::Occupied;
        self.pallet_id[i] = pallet;
        self.reserved_by_task[i] = TaskId::INVALID;
        true
    }

    #[inline]
    pub fn reserve_outbound(&mut self, slot: SlotId, task: TaskId) -> bool {
        let i = slot.index();
        if self.occupancy[i] != SlotOccupancy::Occupied {
            return false;
        }
        self.occupancy[i] = SlotOccupancy::ReservedOutbound;
        self.reserved_by_task[i] = task;
        true
    }

    #[inline]
    pub fn commit_pick(&mut self, slot: SlotId) -> PalletId {
        let i = slot.index();
        let pid = self.pallet_id[i];
        self.occupancy[i] = SlotOccupancy::Empty;
        self.pallet_id[i] = PalletId::INVALID;
        self.reserved_by_task[i] = TaskId::INVALID;
        pid
    }
}

pub mod status_flags {
    pub const CHARGING: u16 = 1 << 0;
    pub const FAULTED: u16 = 1 << 1;
    pub const SHIELD_ACTIVE: u16 = 1 << 2;
    pub const COLLIDED_THIS_TICK: u16 = 1 << 3;
    pub const YIELDING: u16 = 1 << 4;
    pub const EVACUATING: u16 = 1 << 5;
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ForkliftStateSoA {
    pub x: Vec<f32>,
    pub y: Vec<f32>,
    pub yaw: Vec<f32>,
    pub v_rear: Vec<f32>,
    pub v_front: Vec<f32>,
    pub omega: Vec<f32>,
    pub steer: Vec<f32>,
    pub mast_h: Vec<f32>,
    pub mast_tilt_deg: Vec<f32>,
    pub battery_wh: Vec<f64>,
    pub connected_charger: Vec<ChargerId>,
    pub archetype_idx: Vec<u16>,
    pub carried_pallet: Vec<PalletId>,
    pub target_slot: Vec<SlotId>,
    pub dock_phase: Vec<DockPhase>,
    pub status_flags: Vec<u16>,
    pub odometer_loaded_m: Vec<f32>,
    pub odometer_empty_m: Vec<f32>,
    pub energy_consumed_wh: Vec<f64>,
    pub energy_supplied_wh: Vec<f64>,
    pub fault_until_tick: Vec<u64>,
}

impl ForkliftStateSoA {
    pub fn from_world(world: &CompiledWorld) -> Self {
        let n = world.fleet_spawns.len();
        let mut s = Self {
            x: Vec::with_capacity(n),
            y: Vec::with_capacity(n),
            yaw: Vec::with_capacity(n),
            v_rear: vec![0.0; n],
            v_front: vec![0.0; n],
            omega: vec![0.0; n],
            steer: vec![0.0; n],
            mast_h: vec![0.15; n],
            mast_tilt_deg: vec![-2.0; n],
            battery_wh: Vec::with_capacity(n),
            connected_charger: vec![ChargerId::INVALID; n],
            archetype_idx: Vec::with_capacity(n),
            carried_pallet: vec![PalletId::INVALID; n],
            target_slot: vec![SlotId::INVALID; n],
            dock_phase: vec![DockPhase::Transit; n],
            status_flags: vec![0; n],
            odometer_loaded_m: vec![0.0; n],
            odometer_empty_m: vec![0.0; n],
            energy_consumed_wh: vec![0.0; n],
            energy_supplied_wh: vec![0.0; n],
            fault_until_tick: vec![0; n],
        };
        for sp in &world.fleet_spawns {
            let v = &world.vehicles[sp.vehicle_archetype_idx as usize];
            s.x.push(sp.spawn_pose.x);
            s.y.push(sp.spawn_pose.y);
            s.yaw.push(sp.spawn_pose.yaw);
            s.battery_wh
                .push(f64::from(v.battery_capacity_wh) * f64::from(sp.initial_soc));
            s.archetype_idx.push(sp.vehicle_archetype_idx);
        }
        s
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.x.len()
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.x.is_empty()
    }

    #[inline]
    pub fn pose(&self, i: usize) -> Pose2D {
        Pose2D::new(self.x[i], self.y[i], self.yaw[i])
    }

    #[inline]
    pub fn is_faulted(&self, i: usize, tick: u64) -> bool {
        self.fault_until_tick[i] > tick || self.status_flags[i] & status_flags::FAULTED != 0
    }

    #[inline]
    pub fn soc(&self, world: &CompiledWorld, i: usize) -> f32 {
        let cap = world.vehicles[self.archetype_idx[i] as usize]
            .battery_capacity_wh
            .max(1.0);
        (self.battery_wh[i] / f64::from(cap)).clamp(0.0, 1.0) as f32
    }
}
