export type Vec2 = [number, number];

export interface Bay {
  center: Vec2;
  half: Vec2;
  yaw: number;
  levels: number[];
}

export interface Pose {
  id: string;
  kind: string;
  x: number;
  y: number;
  yaw: number;
}

export interface Vehicle {
  wheelbase_m: number;
  front_overhang_m: number;
  rear_overhang_m: number;
  chassis_width_m: number;
  counterweight_width_m: number;
  counterweight_length_m: number;
  fork_length_m: number;
  fork_width_m: number;
  fork_spacing_m: number;
  collapsed_mast_height_m: number;
  max_lift_height_m: number;
  battery_capacity_wh: number;
}

export interface World {
  name: string;
  bounds: [Vec2, Vec2];
  ceiling_height_m: number;
  boundary: Vec2[];
  pillars: { center: Vec2; size: Vec2; yaw: number; round: boolean }[];
  zones: { id: string; kind: string; min: Vec2; max: Vec2 }[];
  bays: Bay[];
  slots: { x: number[]; y: number[]; z: number[]; yaw: number[]; kind: number[]; address: string[] };
  docks: Pose[];
  chargers: Pose[];
  parking: Pose[];
  lanes: [number, number, number, number][];
  vehicles: Vehicle[];
  pallet: { id: string; length_m: number; width_m: number; height_m: number };
  forklift_archetypes: number[];
}

export interface Kpi {
  tick: number;
  sim_time_s: number;
  completed_orders: number;
  completed_putaways: number;
  orders_per_hour: number;
  avg_order_cycle_s: number;
  late_orders: number;
  loaded_distance_ratio: number;
  charging_agents: number;
  faulted_agents: number;
  avg_soc: number;
  total_energy_wh: number;
  safety_shield_triggers: number;
  deadlocks_broken: number;
  total_collisions: number;
  queued_inbound: number;
  awaiting_shipment: number;
  pending_tasks: number;
  free_rack_slots: number;
}

export interface Status {
  running: boolean;
  speed: number;
  pilot: string;
  shield_enabled: boolean;
  latest_tick: number;
  active_tasks: number;
  kpi: Kpi;
}

export interface Trace {
  tick: number;
  layer: string;
  severity: string;
  reason_code: number;
  chosen_id: number;
  candidate_count: number;
  candidates: { label_id: number; score: number; factor_a: number; factor_b: number }[];
}

export interface Telemetry {
  forklift_id: number;
  tick: number;
  v_front: number;
  steer: number;
  mast_h: number;
  soc: number;
  status_flags: number;
  dock_phase: string;
  pilot: string;
  waiting_on: number | null;
  stopped_by?: number | null;
  fault_until_tick?: number | null;
  tick_seconds?: number;
  task: {
    id: number;
    kind: string;
    status: string;
    sku_id: number;
    source: string | null;
    target: string | null;
    created_tick: number;
  } | null;
  lidar_ranges: number[];
  route_points: Vec2[];
  recent_traces: Trace[];
}

export const FRAME_BYTES = 40;

export interface Frames {
  tick: number;
  count: number;
  view: DataView;
}

export function decodeFrames(buffer: ArrayBuffer): Frames {
  const view = new DataView(buffer);
  return { tick: Number(view.getBigUint64(0, true)), count: view.getUint32(8, true), view };
}

async function json<T>(response: Response): Promise<T> {
  if (!response.ok) throw new Error(`${response.status} ${await response.text()}`);
  return response.json() as Promise<T>;
}

export interface Obstacle {
  id: number;
  center: Vec2;
  size: Vec2;
  yaw: number;
  until_tick: number | null;
}

export const api = {
  obstacles: () => fetch("/api/sim/obstacles").then((r) => json<Obstacle[]>(r)),
  world: () => fetch("/api/world").then((r) => json<World>(r)),
  status: () => fetch("/api/sim/status").then((r) => json<Status>(r)),
  telemetry: (id: number) => fetch(`/api/sim/agent/${id}/telemetry`).then((r) => json<Telemetry>(r)),
  occupancy: async () => {
    const response = await fetch("/api/sim/slots");
    if (!response.ok) throw new Error(String(response.status));
    return new Uint8Array(await response.arrayBuffer());
  },
  shippedPilot: () => fetch("/api/models/pilot").then((r) => json<unknown>(r)),
  control: (body: object) =>
    fetch("/api/sim/control", {
      method: "POST",
      headers: { "content-type": "application/json" },
      body: JSON.stringify(body),
    }).then((r) => json<{ ok: boolean; tick: number }>(r)),
  inbound: (body: object) =>
    fetch("/api/sim/inbound", {
      method: "POST",
      headers: { "content-type": "application/json" },
      body: JSON.stringify(body),
    }),
};
