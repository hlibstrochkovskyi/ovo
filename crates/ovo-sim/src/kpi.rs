use crate::simulation::WarehouseSimulation;
use crate::state::status_flags;
use serde::{Deserialize, Serialize};

#[derive(Clone, Copy, Debug, Default, Serialize, Deserialize)]
pub struct KpiSnapshot {
    pub tick: u64,
    pub sim_time_s: f64,
    pub completed_orders: u64,
    pub completed_putaways: u64,
    pub orders_per_hour: f64,
    pub avg_order_cycle_s: f64,
    pub late_orders: u64,
    pub loaded_distance_m: f64,
    pub empty_distance_m: f64,
    pub loaded_distance_ratio: f64,
    pub charging_agents: u32,
    pub faulted_agents: u32,
    pub avg_soc: f32,
    pub total_energy_wh: f64,
    #[serde(default)]
    pub total_supplied_wh: f64,
    pub avg_aisle_congestion: f32,
    pub safety_shield_triggers: u64,
    pub deadlocks_broken: u64,
    pub total_collisions: u64,
    #[serde(default)]
    pub queued_inbound: usize,
    #[serde(default)]
    pub awaiting_shipment: usize,
    pub pending_tasks: u32,
    pub free_rack_slots: u32,
}

impl KpiSnapshot {
    pub fn collect(sim: &WarehouseSimulation) -> Self {
        let sim_time_s = sim.engine.tick as f64 * sim.engine.config.dt as f64;
        let hours = (sim_time_s / 3600.0).max(1e-6);
        let orders_per_hour = sim.wms.completed_orders as f64 / hours;
        let avg_order_cycle_s = if sim.wms.completed_orders > 0 {
            (sim.wms.total_order_cycle_ticks as f64 / sim.wms.completed_orders as f64)
                * sim.engine.config.dt as f64
        } else {
            0.0
        };

        let n = sim.engine.forklifts.len();
        let mut loaded_m = 0.0f64;
        let mut empty_m = 0.0f64;
        let mut energy_wh = 0.0f64;
        let mut soc_sum = 0.0f32;
        let mut charging = 0u32;
        let mut faulted = 0u32;

        for i in 0..n {
            loaded_m += sim.engine.forklifts.odometer_loaded_m[i] as f64;
            empty_m += sim.engine.forklifts.odometer_empty_m[i] as f64;
            energy_wh += sim.engine.forklifts.energy_consumed_wh[i];
            soc_sum += sim.engine.forklifts.soc(&sim.engine.world, i);
            let fl = sim.engine.forklifts.status_flags[i];
            if (fl & status_flags::CHARGING) != 0 {
                charging += 1;
            }
            if sim.engine.forklifts.is_faulted(i, sim.engine.tick) {
                faulted += 1;
            }
        }

        let total_dist = loaded_m + empty_m;
        let loaded_ratio = if total_dist > 1e-6 {
            loaded_m / total_dist
        } else {
            0.0
        };
        let avg_soc = if n > 0 { soc_sum / n as f32 } else { 0.0 };
        let avg_aisle_congestion = if sim.traffic.aisle_congestion.is_empty() {
            0.0
        } else {
            sim.traffic.aisle_congestion.iter().sum::<f32>()
                / sim.traffic.aisle_congestion.len() as f32
        };

        Self {
            tick: sim.engine.tick,
            sim_time_s,
            completed_orders: sim.wms.completed_orders,
            completed_putaways: sim.wms.completed_putaways,
            orders_per_hour,
            avg_order_cycle_s,
            late_orders: sim.wms.late_orders,
            loaded_distance_m: loaded_m,
            empty_distance_m: empty_m,
            loaded_distance_ratio: loaded_ratio,
            charging_agents: charging,
            faulted_agents: faulted,
            avg_soc,
            total_energy_wh: energy_wh,
            total_supplied_wh: sim.engine.forklifts.energy_supplied_wh.iter().sum(),
            avg_aisle_congestion,
            safety_shield_triggers: sim.engine.total_shield_interventions,
            deadlocks_broken: sim.traffic.deadlocks_broken,
            total_collisions: sim.engine.total_collisions,
            queued_inbound: sim.inbound_waiting(),
            awaiting_shipment: sim.awaiting_shipment(),
            pending_tasks: sim.wms.pending_task_ids.len() as u32,
            free_rack_slots: sim.wms.slot_index.free_rack_count() as u32,
        }
    }
}
