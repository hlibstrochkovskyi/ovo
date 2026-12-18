pub mod operations;
use crate::rng::DeterministicRng;
use crate::simulation::WarehouseSimulation;
use crate::state::PalletLocation;
use crate::wms::CommandAck;
use operations::{Demand, OperationsPlan, Program};
use ovo_schema::spec::{DockKind, VelocityClass, WmsCommand};
use serde::{Deserialize, Serialize};

const COMMAND_BASE: u64 = 1 << 40;
const DEADLINE_S: f32 = 1800.0;
const PROFILE: [f32; 24] = [
    0.3, 0.3, 0.3, 0.3, 0.3, 0.5, 0.7, 0.9, 1.1, 1.2, 1.3, 1.3, 1.1, 1.0, 1.3, 1.5, 1.5, 1.3, 1.1,
    0.9, 0.7, 0.6, 0.5, 0.4,
];

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ShiftPlan {
    pub hours: f32,
    pub inbound_per_hour: f32,
    pub outbound_per_hour: f32,
    #[serde(default = "default_start_hour")]
    pub start_hour: f32,
    #[serde(default)]
    pub seed: u64,
    #[serde(default)]
    pub initial_fill: f32,
    #[serde(default = "default_skus")]
    pub skus: u32,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub operations: Option<OperationsPlan>,
}

fn default_start_hour() -> f32 {
    6.0
}

fn default_skus() -> u32 {
    400
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct ShiftStats {
    pub inbound_requested: u64,
    pub inbound_rejected: u64,
    pub outbound_requested: u64,
    pub outbound_rejected: u64,
    pub outbound_without_stock: u64,
    pub waves_released: u64,
    pub replenishments: u64,
    pub reslots: u64,
    pub consolidations: u64,
    #[serde(default)]
    pub staged: u64,
}

#[derive(Clone, Debug)]
pub struct ShiftDriver {
    pub program: Option<Program>,
    pub plan: ShiftPlan,
    pub start_tick: u64,
    pub end_tick: u64,
    pub stats: ShiftStats,
    pub seeded_pallets: usize,
    pub stopped: bool,
    rng: DeterministicRng,
    next_command: u64,
    inbound_due: f64,
    outbound_due: f64,
    inbound_cursor: usize,
    outbound_cursor: usize,
    sequence: Vec<u32>,
}

impl ShiftPlan {
    pub fn validate(&self) -> Result<(), &'static str> {
        if let Some(policy) = self.operations {
            policy.validate()?;
        }
        let finite = [
            self.hours,
            self.inbound_per_hour,
            self.outbound_per_hour,
            self.start_hour,
            self.initial_fill,
        ]
        .iter()
        .all(|v| v.is_finite());
        if !finite || self.hours <= 0.0 || self.hours > 72.0 {
            return Err("shift must last between 0 and 72 hours");
        }
        if self.inbound_per_hour < 0.0 || self.outbound_per_hour < 0.0 {
            return Err("shift rates must not be negative");
        }
        if !(0.0..24.0).contains(&self.start_hour) {
            return Err("shift start hour must be in [0, 24)");
        }
        if !(0.0..=0.9).contains(&self.initial_fill) || self.skus == 0 {
            return Err("initial fill must be in [0, 0.9] with at least one SKU");
        }
        Ok(())
    }

    pub fn duration_ticks(&self, dt: f32) -> Result<u64, &'static str> {
        self.validate()?;
        if !dt.is_finite() || dt <= 0.0 {
            return Err("invalid simulation step");
        }
        // Keep generation bounded even for externally supplied rates. Neither
        // stream may produce more than one request per tick at peak demand.
        let peak = PROFILE.into_iter().fold(0.0_f32, f32::max);
        if self.inbound_per_hour.max(self.outbound_per_hour) * peak * dt > 3600.0 {
            return Err("shift rate exceeds one request per direction per tick at peak demand");
        }
        let ticks = f64::from(self.hours) * 3600.0 / f64::from(dt);
        // Both inputs are f32. Don't add a whole step when an integral
        // duration (e.g. two minutes) lands just above the tick boundary.
        let tolerance = (ticks * f64::from(f32::EPSILON)).min(0.5);
        Ok((ticks - tolerance).ceil().max(1.0) as u64)
    }

    pub fn demand_factor(&self, elapsed_h: f32) -> f32 {
        let hour = (self.start_hour + elapsed_h).rem_euclid(24.0);
        let i = hour.floor() as usize % 24;
        let frac = hour - hour.floor();
        PROFILE[i] + (PROFILE[(i + 1) % 24] - PROFILE[i]) * frac
    }
}

impl ShiftDriver {
    pub fn start(plan: ShiftPlan, sim: &mut WarehouseSimulation) -> Result<Self, &'static str> {
        let ticks = plan.duration_ticks(sim.engine.config.dt)?;
        let world = &sim.engine.world;
        if plan.inbound_per_hour > 0.0
            && !world
                .docks
                .iter()
                .any(|d| matches!(d.kind, DockKind::Inbound | DockKind::AutoConveyorIn))
        {
            return Err("inbound demand requires an inbound dock");
        }
        if plan.outbound_per_hour > 0.0
            && !world
                .docks
                .iter()
                .any(|d| matches!(d.kind, DockKind::Outbound | DockKind::AutoConveyorOut))
        {
            return Err("outbound demand requires an outbound dock");
        }
        if world.pallets.is_empty() && (plan.initial_fill > 0.0 || plan.inbound_per_hour > 0.0) {
            return Err("initial inventory and inbound demand require a pallet type");
        }
        let program = plan
            .operations
            .map(|_| Program::compile(&plan, sim.engine.config.dt))
            .transpose()?;
        let start_tick = sim.engine.tick;
        let end_tick = start_tick
            .checked_add(ticks)
            .ok_or("shift end tick overflow")?;
        let mut rng = DeterministicRng::from_key(plan.seed, 77, start_tick);
        let mut seeded_pallets = 0;
        if plan.initial_fill > 0.0 {
            if !sim.can_seed_inventory() {
                return Err("inventory can only be seeded before any work");
            }
            let world = sim.engine.world.clone();
            seeded_pallets = sim.wms.seed_initial_inventory(
                &world,
                &mut sim.engine.slots,
                &mut sim.engine.pallets,
                plan.initial_fill,
                plan.skus,
                &mut rng,
            );
            for pallet in &mut sim.engine.pallets.records {
                pallet.created_tick = start_tick;
            }
        }
        let docks = sim.engine.world.docks.len();
        Ok(Self {
            program,
            plan,
            start_tick,
            end_tick,
            stats: ShiftStats::default(),
            seeded_pallets,
            stopped: false,
            rng,
            next_command: COMMAND_BASE + start_tick * 1000,
            inbound_due: 0.0,
            outbound_due: 0.0,
            inbound_cursor: 0,
            outbound_cursor: 0,
            sequence: vec![0; docks],
        })
    }

    pub fn finished(&self, tick: u64) -> bool {
        tick >= self.end_tick
    }

    pub fn elapsed_hours(&self, tick: u64, dt: f32) -> f32 {
        tick.saturating_sub(self.start_tick) as f32 * dt / 3600.0
    }

    pub fn step(&mut self, sim: &mut WarehouseSimulation) {
        let tick = sim.engine.tick;
        if self.finished(tick) {
            return;
        }
        if let Some(mut program) = self.program.take() {
            program.step(self, sim);
            self.program = Some(program);
            return;
        }
        let dt = sim.engine.config.dt;
        let factor = f64::from(self.plan.demand_factor(self.elapsed_hours(tick, dt)));
        let per_tick = f64::from(dt) / 3600.0 * factor;
        self.inbound_due += f64::from(self.plan.inbound_per_hour) * per_tick;
        self.outbound_due += f64::from(self.plan.outbound_per_hour) * per_tick;
        while self.inbound_due >= 1.0 {
            self.inbound_due -= 1.0;
            self.request_inbound(sim, None);
        }
        while self.outbound_due >= 1.0 {
            self.outbound_due -= 1.0;
            self.request_outbound(sim, None);
        }
    }

    fn command_id(&mut self) -> u64 {
        self.next_command += 1;
        self.next_command
    }

    fn velocity(&mut self) -> VelocityClass {
        match self.rng.next_f32() {
            r if r < 0.2 => VelocityClass::A,
            r if r < 0.5 => VelocityClass::B,
            _ => VelocityClass::C,
        }
    }

    fn request_inbound(&mut self, sim: &mut WarehouseSimulation, event: Option<Demand>) {
        let world = sim.engine.world.clone();
        let docks: Vec<_> = world
            .docks
            .iter()
            .filter(|d| matches!(d.kind, DockKind::Inbound | DockKind::AutoConveyorIn))
            .collect();
        if docks.is_empty() || world.pallets.is_empty() {
            return;
        }
        let dock = docks[self.inbound_cursor % docks.len()];
        self.inbound_cursor += 1;
        let pallet = &world.pallets[0];
        let command = WmsCommand::Putaway {
            command_id: self.command_id(),
            sku_id: event.map_or_else(|| 1 + self.rng.next_u32() % self.plan.skus, |e| e.sku_id),
            pallet_spec_id: pallet.id.clone(),
            mass_kg: event.map_or_else(
                || self.rng.range_f32(250.0, pallet.max_mass_kg.min(1000.0)),
                |e| e.mass_kg,
            ),
            velocity_class: if let Some(e) = event {
                if e.sku_id <= self.plan.skus / 5 {
                    VelocityClass::A
                } else if e.sku_id <= self.plan.skus / 2 {
                    VelocityClass::B
                } else {
                    VelocityClass::C
                }
            } else {
                self.velocity()
            },
            source_dock_id: dock.spec_id.clone(),
            target_address: None,
        };
        self.stats.inbound_requested += 1;
        if !matches!(sim.enqueue_inbound(&command), Ok(true)) {
            self.stats.inbound_rejected += 1;
        }
    }

    fn request_outbound(&mut self, sim: &mut WarehouseSimulation, scheduled: Option<u32>) {
        let world = sim.engine.world.clone();
        let docks: Vec<_> = world
            .docks
            .iter()
            .filter(|d| matches!(d.kind, DockKind::Outbound | DockKind::AutoConveyorOut))
            .collect();
        if docks.is_empty() {
            return;
        }
        self.stats.outbound_requested += 1;
        let sku_id = if let Some(sku) = scheduled {
            sku
        } else {
            let stock: Vec<u32> = sim
                .engine
                .pallets
                .records
                .iter()
                .filter(|p| p.location == PalletLocation::InSlot && !p.reserved_by_task.is_valid())
                .map(|p| p.sku_id)
                .collect();
            if stock.is_empty() {
                self.stats.outbound_without_stock += 1;
                return;
            }
            stock[self.rng.next_u32() as usize % stock.len()]
        };
        let dock = docks[self.outbound_cursor % docks.len()];
        self.outbound_cursor += 1;
        let sequence_index = self.sequence[dock.id.index()];
        self.sequence[dock.id.index()] += 1;
        let deadline = sim.engine.tick + (DEADLINE_S / sim.engine.config.dt) as u64;
        let command = WmsCommand::Retrieve {
            command_id: self.command_id(),
            sku_id,
            pallet_id: None,
            target_dock_id: dock.spec_id.clone(),
            sequence_index,
            deadline_tick: deadline,
        };
        if !matches!(sim.submit_command(&command), CommandAck::Accepted(_)) {
            if scheduled.is_some() {
                let available = sim.engine.pallets.records.iter().any(|p| {
                    p.sku_id == sku_id
                        && ((!p.reserved_by_task.is_valid()
                            && p.location == PalletLocation::InSlot)
                            || sim
                                .wms
                                .tasks
                                .get(p.reserved_by_task.index())
                                .is_some_and(|t| t.kind == crate::wms::TaskKind::Relocate))
                });
                if available {
                    sim.orders.pending.push_back((sim.engine.tick, command));
                } else {
                    self.stats.outbound_without_stock += 1;
                }
            } else {
                self.stats.outbound_rejected += 1;
            }
        }
    }
}
