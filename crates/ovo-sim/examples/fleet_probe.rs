use ovo_schema::compiler::compile_layout;
use ovo_schema::generator::{MegaWarehouseConfig, mega_warehouse_spec};
use ovo_schema::ids::ForkliftId;
use ovo_schema::spec::{VelocityClass, WmsCommand};
use ovo_sim::simulation::WarehouseSimulation;
use std::sync::Arc;
fn main() {
    let fleet: u32 = std::env::args().nth(1).map_or(8, |s| s.parse().unwrap());
    let orders: u32 = std::env::args().nth(2).map_or(6, |s| s.parse().unwrap());
    let ticks: u32 = std::env::args().nth(3).map_or(6000, |s| s.parse().unwrap());
    let cfg = MegaWarehouseConfig {
        width_m: 80.0,
        depth_m: 55.0,
        aisle_width_m: 4.1,
        levels: 3,
        forklift_count: fleet,
        inbound_docks: 3,
        outbound_docks: 3,
        charger_count: 6,
        include_pillars: false,
        ..MegaWarehouseConfig::default()
    };
    let world = Arc::new(compile_layout(&mega_warehouse_spec(&cfg)).unwrap());
    let mut sim = WarehouseSimulation::new(world.clone(), Default::default());
    sim.engine.config.parallel = false;
    for id in 0..orders {
        let c = WmsCommand::Putaway {
            command_id: id as u64 + 1,
            sku_id: id + 1,
            pallet_spec_id: world.pallets[0].id.clone(),
            mass_kg: 500.0,
            velocity_class: VelocityClass::A,
            source_dock_id: format!("IN-{:02}", id % 3),
            target_address: None,
        };
        sim.submit_command(&c);
    }
    let mut last = 0;
    let n = sim.engine.forklifts.len();
    let mut stat = vec![[0u32; 4]; n];
    for tick in 1..=ticks {
        sim.step();
        for i in 0..n {
            if !sim.wms.active_task_by_forklift[i].is_valid() {
                continue;
            }
            let k = if sim.engine.forklifts.v_rear[i].abs() > 0.05 {
                0
            } else if sim.traffic.waiting_on[i].is_valid() {
                1
            } else if sim.engine.forklifts.dock_phase[i] != ovo_sim::state::DockPhase::Transit {
                2
            } else {
                3
            };
            stat[i][k] += 1;
        }
        if std::env::var("TRACE").is_ok() && tick % 100 == 0 {
            let w: Vec<_> = (0..n)
                .map(|i| {
                    (
                        sim.traffic.waiting_on[i].0 as i64,
                        sim.traffic.waiting_for_group[i].0 as i64,
                        sim.traffic.routes[i]
                            .as_ref()
                            .map(|r| (r.cursor, r.base_len, r.nodes.len())),
                        (sim.engine.forklifts.pose(i).x * 10.0).round() / 10.0,
                        (sim.engine.forklifts.pose(i).y * 10.0).round() / 10.0,
                    )
                })
                .collect();
            eprintln!("T {tick} {w:?}");
            if tick == 1300 {
                let g = &world.topology;
                let held: Vec<_> = sim
                    .traffic
                    .group_active_lock
                    .iter()
                    .enumerate()
                    .filter(|(_, h)| h.index() == 0)
                    .map(|(c, _)| c)
                    .collect();
                for c in held {
                    let nodes: Vec<_> = g
                        .nodes
                        .iter()
                        .filter(|n| n.conflict_group.index() == c)
                        .map(|n| (n.pos, n.kind))
                        .collect();
                    let edges: Vec<_> = g
                        .edges
                        .iter()
                        .filter(|e| e.conflict_group.index() == c)
                        .map(|e| {
                            (
                                g.nodes[e.from.index()].pos,
                                g.nodes[e.to.index()].pos,
                                e.kind,
                            )
                        })
                        .take(2)
                        .collect();
                    eprintln!(
                        "G a0 holds {c}: nodes={nodes:?} edges={edges:?} conflicts={:?}",
                        sim.traffic.group_conflicts[c]
                    );
                }
                if let Some(r) = &sim.traffic.routes[1] {
                    eprintln!(
                        "a1 route {:?}",
                        r.nodes
                            .iter()
                            .map(|n| (g.nodes[n.index()].conflict_group.0, g.nodes[n.index()].pos))
                            .collect::<Vec<_>>()
                    );
                    eprintln!(
                        "a1 edges {:?}",
                        r.edges
                            .iter()
                            .map(|e| g.edges[e.index()].conflict_group.0)
                            .collect::<Vec<_>>()
                    );
                }
            }
        }
        let done = sim.wms.completed_putaways;
        if done != last || tick % 1000 == 0 || done == orders as u64 {
            last = done;
            eprintln!(
                "tick={tick} completed={done} collisions={} interventions={} deadlocks={}",
                sim.engine.total_collisions,
                sim.engine.total_shield_interventions,
                sim.traffic.deadlocks_broken
            );
            if tick % 1000 == 0 {
                let f = &sim.engine.forklifts;
                for (i, &id) in sim
                    .wms
                    .active_task_by_forklift
                    .iter()
                    .enumerate()
                    .filter(|(_, t)| t.is_valid())
                {
                    let t = &sim.wms.tasks[id.index()];
                    let tr = sim
                        .engine
                        .traces
                        .traces_for_agent(ForkliftId::new(i as u32), 3);
                    eprintln!(
                        "  a{i} {:?} {:?} pos=({:.2},{:.2},{:.2}) v={:.2} st={:.2} route={:?} traces={:?}",
                        t.status,
                        f.dock_phase[i],
                        f.pose(i).x,
                        f.pose(i).y,
                        f.pose(i).yaw,
                        f.v_rear[i],
                        f.steer[i],
                        sim.traffic.routes[i].as_ref().map(|r| (
                            r.cursor,
                            r.base_len,
                            r.nodes.len(),
                            r.departure_times_s.get(r.cursor).copied(),
                            r.next_base_node()
                                .map(|n| world.topology.nodes[n.index()].pos)
                        )),
                        tr.iter()
                            .map(|t| (t.tick, t.reason_code))
                            .collect::<Vec<_>>()
                    );
                }
            }
        }
        if tick == ticks {
            let g = &world.topology;
            for i in 0..sim.engine.forklifts.len() {
                let held: Vec<_> = sim
                    .traffic
                    .group_active_lock
                    .iter()
                    .enumerate()
                    .filter(|(_, h)| h.index() == i)
                    .map(|(c, _)| c)
                    .collect();
                let tr = sim
                    .engine
                    .traces
                    .traces_for_agent(ForkliftId::new(i as u32), 2)
                    .iter()
                    .map(|t| (t.tick, t.reason_code))
                    .collect::<Vec<_>>();
                eprintln!(
                    "W a{i} tr={tr:?} yaw={:.2} pos={:?} waits_on={:?} for={:?} held={:?} flags={} phase={:?}",
                    sim.engine.forklifts.pose(i).yaw,
                    sim.engine.forklifts.pose(i).position(),
                    sim.traffic.waiting_on[i],
                    sim.traffic.waiting_for_group[i],
                    held,
                    sim.engine.forklifts.status_flags[i],
                    sim.engine.forklifts.dock_phase[i]
                );
                if let Some(r) = &sim.traffic.routes[i] {
                    eprintln!(
                        "   route cursor={} base={} nodes={:?}",
                        r.cursor,
                        r.base_len,
                        r.nodes
                            .iter()
                            .map(|n| (g.nodes[n.index()].conflict_group.0, g.nodes[n.index()].pos))
                            .collect::<Vec<_>>()
                    );
                    eprintln!(
                        "   edges={:?}",
                        r.edges
                            .iter()
                            .map(|e| g.edges[e.index()].conflict_group.0)
                            .collect::<Vec<_>>()
                    );
                }
            }
            for c in [0usize; 0] {
                let _ = c;
            }
        }
        if tick == 3000 {
            for i in 0..sim.engine.forklifts.len() {
                let id = sim.wms.active_task_by_forklift[i];
                if !id.is_valid() || sim.traffic.routes[i].is_some() {
                    continue;
                }
                let t = &sim.wms.tasks[id.index()];
                let pos = sim.engine.forklifts.pose(i).position();
                let start = world.topology.nearest_node(pos).unwrap();
                let goal = world.chargers[t.charger_id.index()].approach_node;
                let reach = world.topology.reachable_from(start);
                let n = &world.topology.nodes[start.index()];
                eprintln!(
                    "a{i} kind={:?} start={:?} {:?} {:?} aisle={:?} goal={:?} {:?} reachable={} out={:?}",
                    t.kind,
                    start,
                    n.pos,
                    n.kind,
                    n.aisle_id,
                    goal,
                    world.topology.nodes[goal.index()].pos,
                    reach[goal.index()],
                    world
                        .topology
                        .outgoing(start)
                        .iter()
                        .map(|e| {
                            let e = &world.topology.edges[e.index()];
                            (e.kind, world.topology.nodes[e.to.index()].pos)
                        })
                        .collect::<Vec<_>>()
                );
                let mut fresh = ovo_sim::traffic::TrafficCoordinator::from_world(&world);
                eprintln!(
                    "fresh plan: {:?}",
                    fresh
                        .plan_sipp_route(
                            &world,
                            ForkliftId::new(i as u32),
                            start,
                            goal,
                            0.0,
                            2.0,
                            2.0
                        )
                        .map(|r| r.nodes.len())
                );
            }
        }
        if done == orders as u64 {
            break;
        }
    }
    for (i, st) in stat.iter().enumerate() {
        eprintln!(
            "S a{i} moving={} lockwait={} docking_still={} other_still={}",
            st[0], st[1], st[2], st[3]
        );
    }
}
