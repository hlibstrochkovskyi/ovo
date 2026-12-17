use ovo_schema::ids::ForkliftId;
use serde::{Deserialize, Serialize};

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[repr(u8)]
pub enum DecisionLayer {
    WmsDispatch = 0,
    WmsSlotting = 1,
    CorridorTpg = 2,
    MotionPilot = 3,
    SafetyShield = 4,
    Physics = 5,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[repr(u8)]
pub enum TraceSeverity {
    Info = 0,
    Yield = 1,
    ShieldIntervention = 2,
    Deadlock = 3,
    Collision = 4,
}

pub mod reason {
    pub const NONE: u16 = 0;
    pub const SHIELD_STATIC_CLEARANCE: u16 = 100;
    pub const SHIELD_DYNAMIC_HEADWAY: u16 = 101;
    pub const SHIELD_COUNTERWEIGHT_SWING: u16 = 102;
    pub const INVALID_CONTROL: u16 = 103;
    pub const SHIELD_RACK_CONTACT: u16 = 104;
    pub const COLLISION_STATIC: u16 = 200;
    pub const COLLISION_UPRIGHT: u16 = 201;
    pub const COLLISION_NEIGHBOR_PALLET: u16 = 202;
    pub const COLLISION_FORKLIFT: u16 = 203;
    pub const COLLISION_BEAM_OVERHEAD: u16 = 204;
    pub const DOCK_ALIGNMENT_ERROR: u16 = 205;
    pub const FAULT_STARTED: u16 = 206;
    pub const FAULT_CLEARED: u16 = 207;
    pub const COLLISION_OBSTACLE: u16 = 208;
    pub const PALLET_PICKED: u16 = 300;
    pub const PALLET_PLACED: u16 = 301;
    pub const TPG_WAIT_LOCK: u16 = 400;
    pub const TPG_DEADLOCK_BROKEN: u16 = 401;
    pub const RESERVATION_YIELDED: u16 = 402;
    pub const LOCAL_RECOVERY: u16 = 403;
    pub const DISPATCH_ASSIGNED: u16 = 500;
    pub const SLOT_SELECTED: u16 = 501;
    pub const CHARGER_ASSIGNED: u16 = 502;
    pub const SLOT_RETARGETED: u16 = 503;
    pub const TASK_RELEASED: u16 = 504;
    pub const FAULT_HANDOFF: u16 = 505;
    pub const TRIP_CANCELLED: u16 = 506;
}

#[derive(Clone, Copy, Debug, Default, Serialize, Deserialize)]
pub struct CandidateScore {
    pub label_id: u32,
    pub score: f32,
    pub factor_a: f32,
    pub factor_b: f32,
}

#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
pub struct DecisionTrace {
    pub tick: u64,
    pub forklift_id: ForkliftId,
    pub layer: DecisionLayer,
    pub severity: TraceSeverity,
    pub reason_code: u16,
    pub chosen_id: u32,
    pub candidate_count: u8,
    pub candidates: [CandidateScore; 3],
}

impl DecisionTrace {
    #[inline]
    pub fn simple(
        tick: u64,
        forklift_id: ForkliftId,
        layer: DecisionLayer,
        severity: TraceSeverity,
        reason_code: u16,
        chosen_id: u32,
    ) -> Self {
        Self {
            tick,
            forklift_id,
            layer,
            severity,
            reason_code,
            chosen_id,
            candidate_count: 0,
            candidates: [CandidateScore::default(); 3],
        }
    }
}

#[derive(Clone, Debug)]
pub struct TraceLog {
    entries: Vec<DecisionTrace>,
    capacity: usize,
    head: usize,
    total_written: u64,
    severity_counts: [u64; 5],
}

impl TraceLog {
    pub fn with_capacity(capacity: usize) -> Self {
        let cap = capacity.max(64);
        Self {
            entries: Vec::with_capacity(cap),
            capacity: cap,
            head: 0,
            total_written: 0,
            severity_counts: [0; 5],
        }
    }

    #[inline]
    pub fn push(&mut self, trace: DecisionTrace) {
        self.severity_counts[trace.severity as usize] += 1;
        self.total_written += 1;
        if self.entries.len() < self.capacity {
            self.entries.push(trace);
        } else {
            self.entries[self.head] = trace;
            self.head = (self.head + 1) % self.capacity;
        }
    }

    pub fn count_by_severity(&self, sev: TraceSeverity) -> u64 {
        self.severity_counts[sev as usize]
    }

    pub fn total_written(&self) -> u64 {
        self.total_written
    }

    pub fn len(&self) -> usize {
        self.entries.len()
    }

    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    pub fn clear(&mut self) {
        self.entries.clear();
        self.head = 0;
        self.total_written = 0;
        self.severity_counts = [0; 5];
    }

    pub fn iter_chronological(&self) -> impl Iterator<Item = &DecisionTrace> {
        let (first, second) = if self.entries.len() < self.capacity {
            (&self.entries[..], &self.entries[0..0])
        } else {
            (&self.entries[self.head..], &self.entries[..self.head])
        };
        first.iter().chain(second.iter())
    }

    pub fn next_event_tick(&self, after_tick: u64, min_severity: TraceSeverity) -> Option<u64> {
        let min_s = min_severity as u8;
        self.iter_chronological()
            .find(|t| t.tick > after_tick && (t.severity as u8) >= min_s)
            .map(|t| t.tick)
    }

    pub fn traces_for_agent(&self, agent: ForkliftId, limit: usize) -> Vec<DecisionTrace> {
        let mut out = Vec::new();
        for t in self.iter_chronological() {
            if t.forklift_id == agent {
                out.push(*t);
            }
        }
        if out.len() > limit {
            out.drain(0..out.len() - limit);
        }
        out
    }
}
