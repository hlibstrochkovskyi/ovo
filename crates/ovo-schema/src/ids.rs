use bytemuck::{Pod, Zeroable};
use serde::{Deserialize, Serialize};

macro_rules! define_id {
    ($name:ident) => {
        #[derive(
            Clone,
            Copy,
            Debug,
            Default,
            PartialEq,
            Eq,
            PartialOrd,
            Ord,
            Hash,
            Serialize,
            Deserialize,
            Pod,
            Zeroable,
        )]
        #[repr(transparent)]
        pub struct $name(pub u32);

        impl $name {
            pub const INVALID: Self = Self(u32::MAX);

            #[inline]
            pub const fn new(raw: u32) -> Self {
                Self(raw)
            }

            #[inline]
            pub const fn index(self) -> usize {
                self.0 as usize
            }

            #[inline]
            pub const fn is_valid(self) -> bool {
                self.0 != u32::MAX
            }
        }
    };
}

define_id!(ZoneId);
define_id!(RackRowId);
define_id!(BayId);
define_id!(SlotId);
define_id!(AisleId);
define_id!(NodeId);
define_id!(EdgeId);
define_id!(ConflictGroupId);
define_id!(ForkliftId);
define_id!(PalletId);
define_id!(TaskId);
define_id!(OrderId);
define_id!(VehicleArchetypeId);
define_id!(PalletArchetypeId);
define_id!(ChargerId);
define_id!(DockId);
define_id!(LaneId);
define_id!(ParkingBayId);
