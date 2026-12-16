use crate::state::{ForkliftStateSoA, SlotOccupancy};
use bytemuck::{Pod, Zeroable, cast_slice};
use ovo_schema::ids::{PalletId, SlotId};
use serde::{Deserialize, Serialize};

#[derive(Clone, Copy, Debug, Default, Pod, Zeroable)]
#[repr(C)]
pub struct PackedForkliftFrame {
    pub id: u16,
    pub status_flags: u16,
    pub x: f32,
    pub y: f32,
    pub yaw: f32,
    pub v_front: f32,
    pub steer: f32,
    pub mast_h: f32,
    pub mast_tilt_deg: f32,
    pub battery_wh: f32,
    pub carried_pallet: u32,
}

impl PackedForkliftFrame {
    pub fn pack_all(forklifts: &ForkliftStateSoA, out: &mut Vec<Self>) {
        out.clear();
        let n = forklifts.len();
        out.reserve(n);
        for i in 0..n {
            out.push(Self {
                id: i as u16,
                status_flags: forklifts.status_flags[i],
                x: forklifts.x[i],
                y: forklifts.y[i],
                yaw: forklifts.yaw[i],
                v_front: forklifts.v_front[i],
                steer: forklifts.steer[i],
                mast_h: forklifts.mast_h[i],
                mast_tilt_deg: forklifts.mast_tilt_deg[i],
                battery_wh: forklifts.battery_wh[i] as f32,
                carried_pallet: forklifts.carried_pallet[i].0,
            });
        }
    }
}

#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
pub struct SlotMutationEvent {
    pub tick: u64,
    pub slot_id: SlotId,
    pub occupancy: SlotOccupancy,
    pub pallet_id: PalletId,
}

#[derive(Clone, Debug)]
pub struct CompressedKeyframe {
    pub tick: u64,
    pub forklift_count: u32,
    pub compressed_frames: Vec<u8>,
}

#[derive(Clone, Debug)]
pub struct ReplayRecorder {
    pub keyframe_interval_ticks: u64,
    pub keyframes: Vec<CompressedKeyframe>,
    pub slot_journal: Vec<SlotMutationEvent>,
    scratch_frames: Vec<PackedForkliftFrame>,
}

impl ReplayRecorder {
    pub fn new(keyframe_interval_ticks: u64) -> Self {
        Self {
            keyframe_interval_ticks: keyframe_interval_ticks.max(1),
            keyframes: Vec::new(),
            slot_journal: Vec::new(),
            scratch_frames: Vec::new(),
        }
    }

    pub fn record_tick(&mut self, tick: u64, forklifts: &ForkliftStateSoA) {
        if !tick.is_multiple_of(self.keyframe_interval_ticks) {
            return;
        }
        if self.keyframes.last().is_some_and(|k| k.tick >= tick) {
            self.keyframes
                .truncate(self.keyframes.partition_point(|k| k.tick < tick));
        }
        PackedForkliftFrame::pack_all(forklifts, &mut self.scratch_frames);
        let raw: &[u8] = cast_slice(&self.scratch_frames);
        let compressed = lz4_flex::compress_prepend_size(raw);
        self.keyframes.push(CompressedKeyframe {
            tick,
            forklift_count: forklifts.len() as u32,
            compressed_frames: compressed,
        });
    }

    pub fn record_slot_mutation(
        &mut self,
        tick: u64,
        slot_id: SlotId,
        occupancy: SlotOccupancy,
        pallet_id: PalletId,
    ) {
        self.slot_journal.push(SlotMutationEvent {
            tick,
            slot_id,
            occupancy,
            pallet_id,
        });
    }

    pub fn decode_keyframe_at_or_before(
        &self,
        target_tick: u64,
    ) -> Option<(u64, Vec<PackedForkliftFrame>)> {
        let idx = match self
            .keyframes
            .binary_search_by_key(&target_tick, |k| k.tick)
        {
            Ok(i) => i,
            Err(0) => return None,
            Err(i) => i - 1,
        };
        let kf = &self.keyframes[idx];
        let count = kf.forklift_count as usize;
        if count > u16::MAX as usize {
            return None;
        }
        let expected = count * std::mem::size_of::<PackedForkliftFrame>();
        let (header, bytes) = kf.compressed_frames.split_at_checked(4)?;
        if u32::from_le_bytes(header.try_into().ok()?) as usize != expected {
            return None;
        }
        let mut frames = vec![PackedForkliftFrame::default(); count];
        let written =
            lz4_flex::block::decompress_into(bytes, bytemuck::cast_slice_mut(&mut frames)).ok()?;
        (written == expected).then_some((kf.tick, frames))
    }

    pub fn memory_bytes(&self) -> usize {
        let kf_bytes: usize = self
            .keyframes
            .iter()
            .map(|k| k.compressed_frames.len() + std::mem::size_of::<CompressedKeyframe>())
            .sum();
        let journal_bytes = self.slot_journal.len() * std::mem::size_of::<SlotMutationEvent>();
        kf_bytes + journal_bytes
    }
}
