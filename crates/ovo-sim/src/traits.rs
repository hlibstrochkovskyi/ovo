use crate::collision::SimView;
use crate::kinematics::ControlCmd;
use crate::trace::CandidateScore;
use crate::traffic::RoutePlan;
use crate::wms::{Task, WmsState};
use ovo_schema::ids::{ChargerId, ForkliftId, SlotId, TaskId};
use ovo_schema::spec::VelocityClass;
use ovo_schema::world::CompiledWorld;

#[derive(Clone, Copy, Debug, Default)]
pub struct SlotCandidateFeatures {
    pub slot_id: SlotId,
    pub dist_from_source_m: f32,
    pub dist_to_outbound_m: f32,
    pub level_height_m: f32,
    pub aisle_congestion: f32,
    pub velocity_match: f32,
    pub weight_margin_ratio: f32,
    pub velocity_class_code: f32,
    pub dist_to_gate_m: f32,
    pub aisle_depth_ratio: f32,
}

#[derive(Clone, Copy, Debug)]
pub struct SlotDecision {
    pub chosen_slot: SlotId,
    pub top_candidates: [CandidateScore; 3],
    pub candidate_count: u8,
}

#[derive(Clone, Copy, Debug, Default)]
pub struct DispatchCandidateFeatures {
    pub task_id: TaskId,
    pub charger_id: ChargerId,
    pub is_charger: bool,
    pub dist_to_start_m: f32,
    pub task_length_m: f32,
    pub urgency: f32,
    pub priority: f32,
    pub agent_soc: f32,
    pub aisle_congestion: f32,
    pub task_kind_code: f32,
    pub source_aisle_congestion: f32,
    pub pending_pressure: f32,
}

#[derive(Clone, Copy, Debug)]
pub enum DispatchAction {
    AssignTask(TaskId),
    AssignCharger(ChargerId),
    EvacuateToParking,
    Hold,
}

impl DispatchAction {
    pub fn checked(self, candidates: &[DispatchCandidateFeatures]) -> Self {
        let eligible = match self {
            Self::AssignTask(id) => candidates.iter().any(|c| !c.is_charger && c.task_id == id),
            Self::AssignCharger(id) => candidates
                .iter()
                .any(|c| c.is_charger && c.charger_id == id),
            Self::EvacuateToParking | Self::Hold => true,
        };
        if eligible { self } else { Self::Hold }
    }
}

#[derive(Clone, Copy, Debug)]
pub struct DispatchDecision {
    pub action: DispatchAction,
    pub top_candidates: [CandidateScore; 3],
    pub candidate_count: u8,
}

pub trait Slotter: Send + Sync {
    fn name(&self) -> &'static str;
    fn select_slot(
        &self,
        world: &CompiledWorld,
        sku_id: u32,
        velocity: VelocityClass,
        mass_kg: f32,
        candidates: &[SlotCandidateFeatures],
    ) -> Option<SlotDecision>;
}

pub trait Dispatcher: Send + Sync {
    fn name(&self) -> &'static str;
    fn select_action(
        &self,
        world: &CompiledWorld,
        wms: &WmsState,
        forklift_id: ForkliftId,
        soc: f32,
        candidates: &[DispatchCandidateFeatures],
    ) -> DispatchDecision;
}

pub trait MotionPilot: Send + Sync {
    fn name(&self) -> &'static str;
    fn compute_command(
        &self,
        view: SimView<'_>,
        agent_idx: usize,
        route: Option<&RoutePlan>,
        active_task: Option<&Task>,
        dt: f32,
    ) -> ControlCmd;
}
