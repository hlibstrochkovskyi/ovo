use ovo_schema::compiler::compile_layout;
use ovo_schema::generator::{MegaWarehouseConfig, mega_warehouse_spec};
use ovo_schema::ids::ForkliftId;
fn main() {
    let x: f32 = std::env::args().nth(1).map_or(47.9, |s| s.parse().unwrap());
    let cfg = MegaWarehouseConfig {
        width_m: 80.0,
        depth_m: 55.0,
        aisle_width_m: 4.1,
        levels: 3,
        forklift_count: 4,
        inbound_docks: 3,
        outbound_docks: 3,
        charger_count: 6,
        include_pillars: false,
        ..MegaWarehouseConfig::default()
    };
    let world = compile_layout(&mega_warehouse_spec(&cfg)).unwrap();
    let g = &world.topology;
    for n in &g.nodes {
        if (n.pos.x - x).abs() < 3.5
            && n.pos.y < 30.0
            && n.kind != ovo_schema::topology::NodeKind::BayAlignment
        {
            let out: Vec<_> = g
                .outgoing(n.id)
                .iter()
                .map(|e| {
                    let e = &g.edges[e.index()];
                    (e.kind, g.nodes[e.to.index()].pos)
                })
                .collect();
            println!("{:?} {:?} {:?} -> {:?}", n.id, n.kind, n.pos, out);
        }
    }
    let cfg16 = MegaWarehouseConfig {
        forklift_count: 16,
        ..cfg
    };
    let w16 = compile_layout(&mega_warehouse_spec(&cfg16)).unwrap();
    let t16 = ovo_sim::traffic::TrafficCoordinator::from_world(&w16);
    for c in [179usize, 117] {
        let nodes: Vec<_> = w16
            .topology
            .nodes
            .iter()
            .filter(|n| n.conflict_group.index() == c)
            .map(|n| (n.pos, n.kind))
            .collect();
        let edges: Vec<_> = w16
            .topology
            .edges
            .iter()
            .filter(|e| e.conflict_group.index() == c)
            .map(|e| {
                (
                    w16.topology.nodes[e.from.index()].pos,
                    w16.topology.nodes[e.to.index()].pos,
                    e.kind,
                )
            })
            .take(2)
            .collect();
        println!(
            "group {c}: {nodes:?} {edges:?} conflicts={:?}",
            t16.group_conflicts[c]
        );
    }
    let start = world.parking_bays[0].approach_node;
    let goal = world.slots.approach_node[world.slots.rack_slot_ids[0].index()];
    let reach = g.reachable_from(start);
    println!("reachable goal={}", reach[goal.index()]);
    let mut t = ovo_sim::traffic::TrafficCoordinator::from_world(&world);
    let p = t.plan_sipp_route(&world, ForkliftId::new(0), start, goal, 0.0, 2.0, 1.0);
    println!(
        "plan {:?}",
        p.map(|p| (
            p.base_len,
            p.nodes.len(),
            t.waiting_on[0],
            t.waiting_for_group[0]
        ))
    );
}
