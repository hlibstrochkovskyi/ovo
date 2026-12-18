use super::*;
use axum::http::header;
use ovo_schema::geom::Pose2D;
use ovo_sim::diagnostics::{AgentTime, CELL_METRES, CellTime};
use ovo_sim::kinematics::integrate_arc;
use std::fmt::Write;

type Totals = [u64; 6];
type Sample = (KpiSnapshot, Box<[Totals]>);

fn totals(t: &AgentTime) -> Totals {
    [
        t.moving_ticks,
        t.docking_ticks,
        t.wait_ticks,
        t.charging_ticks,
        t.fault_ticks,
        t.idle_ticks,
    ]
}

pub(super) struct History {
    period: u64,
    rows: Vec<Sample>,
}

impl History {
    pub fn new(dt: f32) -> Self {
        Self {
            period: (10.0 / dt).round().max(1.0) as u64,
            rows: Vec::new(),
        }
    }
    pub fn record(&mut self, sim: &WarehouseSimulation) {
        if !sim.engine.tick.is_multiple_of(self.period) {
            return;
        }
        if self.rows.len() >= 2048 {
            self.period = self.period.saturating_mul(2);
            self.rows
                .retain(|(row, _)| row.tick.is_multiple_of(self.period));
        }
        self.rows.push((
            KpiSnapshot::collect(sim),
            sim.diagnostics.agents.iter().map(totals).collect(),
        ));
    }

    pub fn activity(&self, idx: usize, current: &AgentTime) -> Vec<Totals> {
        let mut result = Vec::new();
        let stride = self.rows.len().div_ceil(96).max(1);
        let mut previous = [0; 6];
        for sample in self
            .rows
            .iter()
            .step_by(stride)
            .skip(1)
            .map(|(_, agents)| agents[idx])
            .chain([totals(current)])
        {
            let delta = std::array::from_fn(|i| sample[i] - previous[i]);
            if delta != [0; 6] {
                result.push(delta);
            }
            previous = sample;
        }
        result
    }
    fn snapshot(&self, sim: &WarehouseSimulation) -> Vec<KpiSnapshot> {
        let mut rows: Vec<_> = self.rows.iter().map(|(row, _)| *row).collect();
        rows.push(KpiSnapshot::collect(sim));
        rows
    }
}

#[derive(Serialize)]
struct Agent {
    id: u32,
    xy: [f32; 2],
    soc: f32,
    energy_wh: f64,
    #[serde(flatten)]
    time: AgentTime,
    waiting_group: Option<u32>,
    occupied: Vec<u32>,
    locked: Vec<u32>,
    route: Vec<[f32; 2]>,
    confirmed: usize,
}

#[derive(Serialize)]
struct Zone {
    name: String,
    slots: usize,
    occupied: usize,
    picks: u64,
}

#[derive(Serialize)]
pub(super) struct Analysis {
    tick: u64,
    dt: f32,
    cell_m: f32,
    cells: Vec<(i32, i32, CellTime)>,
    picks: Vec<(usize, u32)>,
    agents: Vec<Agent>,
    zones: Vec<Zone>,
    closed: Vec<[[f32; 2]; 2]>,
    battery_bins: [u32; 10],
    cycle_bins: [u32; 7],
    cycle_limits_s: [u64; 6],
    cycle_p95_s: Option<f64>,
    history: Vec<KpiSnapshot>,
}

impl Analysis {
    fn collect(session: &Session) -> Self {
        let sim = &session.sim;
        let f = &sim.engine.forklifts;
        let world = &sim.engine.world;
        let traffic = &sim.traffic;
        let graph = &world.topology;
        let dt = sim.engine.config.dt;
        let mut cells: Vec<_> = sim
            .diagnostics
            .cells
            .iter()
            .map(|(&(x, y), &t)| (x, y, t))
            .collect();
        cells.sort_unstable_by_key(|c| (c.0, c.1));
        let mut picks = Vec::new();
        let mut zones: Vec<_> = world
            .zones
            .iter()
            .map(|z| Zone {
                name: z.spec_id.clone(),
                slots: 0,
                occupied: 0,
                picks: 0,
            })
            .collect();
        for slot in &world.slots.rack_slot_ids {
            let i = slot.index();
            let count = sim.diagnostics.picks[i];
            if count != 0 {
                picks.push((i, count));
            }
            if let Some(zone) = zones.get_mut(world.slots.zone_id[i].index()) {
                zone.slots += 1;
                zone.occupied += usize::from(sim.engine.slots.pallet_id[i].is_valid());
                zone.picks += u64::from(count);
            }
        }
        zones.retain(|z| z.slots > 0);
        let mut battery_bins = [0; 10];
        let mut agents: Vec<_> = sim
            .diagnostics
            .agents
            .iter()
            .enumerate()
            .map(|(i, &time)| {
                let soc = f.soc(world, i);
                battery_bins[((soc * 10.0) as usize).min(9)] += 1;
                let group = traffic.waiting_for_group[i];
                let mut agent = Agent {
                    id: i as u32,
                    xy: [f.x[i], f.y[i]],
                    soc,
                    energy_wh: f.energy_consumed_wh[i],
                    time,
                    waiting_group: group.is_valid().then_some(group.0),
                    occupied: traffic
                        .occupied_groups(ForkliftId::new(i as u32))
                        .iter()
                        .map(|g| g.0)
                        .collect(),
                    locked: Vec::new(),
                    route: Vec::new(),
                    confirmed: 0,
                };
                if let Some(r) = &traffic.routes[i] {
                    agent.route = r
                        .nodes
                        .iter()
                        .skip(r.cursor + 1)
                        .map(|id| graph.nodes[id.index()].pos.to_array())
                        .collect();
                    agent.confirmed = r.base_len.saturating_sub(r.cursor + 1);
                }
                agent
            })
            .collect();
        for (i, id) in traffic.group_active_lock.iter().enumerate() {
            if let Some(a) = agents.get_mut(id.index()) {
                a.locked.push(i as u32);
            }
        }
        let closed = graph
            .edges
            .iter()
            .filter(|e| traffic.edge_blocked[e.id.index()])
            .map(|e| [e.from, e.to].map(|n| graph.nodes[n.index()].pos.to_array()))
            .collect();
        let mut cycle_bins = [0; 7];
        let cycle_limits_s = [60, 120, 180, 300, 600, 900];
        let mut cycles = Vec::with_capacity(sim.wms.completed_orders as usize);
        for task in &sim.wms.tasks {
            if task.kind == TaskKind::Retrieve && task.status == TaskStatus::Completed {
                let seconds =
                    task.completed_tick.saturating_sub(task.created_tick) as f64 * f64::from(dt);
                cycle_bins[cycle_limits_s.partition_point(|&limit| seconds >= limit as f64)] += 1;
                cycles.push(seconds);
            }
        }
        let rank = (cycles.len() * 95).div_ceil(100);
        let cycle_p95_s =
            (rank > 0).then(|| *cycles.select_nth_unstable_by(rank - 1, f64::total_cmp).1);
        Self {
            tick: sim.engine.tick,
            dt,
            cell_m: CELL_METRES,
            cells,
            picks,
            agents,
            zones,
            closed,
            battery_bins,
            cycle_bins,
            cycle_limits_s,
            cycle_p95_s,
            history: session.history.snapshot(sim),
        }
    }
}

pub(super) async fn analysis(State(state): State<Arc<AppState>>) -> Json<Analysis> {
    let session = state.session.read().await;
    Json(Analysis::collect(&session))
}

pub(super) async fn csv(State(state): State<Arc<AppState>>) -> impl IntoResponse {
    let rows = {
        let session = state.session.read().await;
        session.history.snapshot(&session.sim)
    };
    let mut out = String::new();
    for row in rows {
        let v = serde_json::to_value(row).unwrap();
        let fields = v.as_object().unwrap();
        if out.is_empty() {
            writeln!(
                out,
                "{}",
                fields
                    .keys()
                    .map(String::as_str)
                    .collect::<Vec<_>>()
                    .join(",")
            )
            .unwrap();
        }
        writeln!(
            out,
            "{}",
            fields
                .values()
                .map(ToString::to_string)
                .collect::<Vec<_>>()
                .join(",")
        )
        .unwrap();
    }
    (
        [
            (header::CONTENT_TYPE, "text/csv; charset=utf-8"),
            (
                header::CONTENT_DISPOSITION,
                "attachment; filename=ovo-kpi.csv",
            ),
        ],
        out,
    )
}

pub(super) fn sweep(sim: &WarehouseSimulation, i: usize) -> Vec<[[f32; 2]; 4]> {
    let f = &sim.engine.forklifts;
    let world = &sim.engine.world;
    let spec = &world.vehicles[f.archetype_idx[i] as usize];
    let load = sim
        .engine
        .pallets
        .get(f.carried_pallet[i])
        .map(|r| &world.pallets[r.archetype_idx as usize]);
    let pose = f.pose(i);
    let steps = if f.v_rear[i].abs() < 0.05 { 0 } else { 6 };
    let mut boxes = Vec::with_capacity((steps + 1) * 2);
    for step in 0..=steps {
        let (dx, dy, da) = integrate_arc(pose.yaw, f.v_front[i], f.omega[i], step as f32 * 0.25);
        let p = Pose2D::new(pose.x + dx, pose.y + dy, pose.yaw + da);
        for body in [
            spec.chassis_obb(p),
            ovo_sim::collision::forklift_front_obb(spec, p, load),
        ] {
            boxes.push(body.corners().map(|point| point.to_array()));
        }
    }
    boxes
}
