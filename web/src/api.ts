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

export interface Manifest {
  glb_path: string;
  scale: number;
  forward_axis: string;
  up_axis: string;
  origin_offset_m: [number,number,number];
  measured_chassis_extents_m: [number,number,number] | null;
  rig_nodes: Record<string,string|null>;
}

export interface Vehicle {
  free_lift_height_m: number;
  asset?: Manifest | null;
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
  queued_orders: number;
  expired_orders: number;
  traffic_wait_s: number;
  longest_wait_s: number;
  waiting_agents: number;
  charging_s: number;
  reservations_yielded: number;
  routes_revoked: number;
  putaways_per_hour: number;
  avg_retrieval_height_m: number;
  energy_per_transfer_wh: number;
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

export interface ShiftPlan {
  operations?: {
    wave_minutes: number;
    burst_share: number;
    replenish: boolean;
    reslot: boolean;
    night_consolidation: boolean;
    charge_interval_s?: number | null;
  };
  hours: number;
  start_hour: number;
  inbound_per_hour: number;
  outbound_per_hour: number;
  initial_fill: number;
  skus: number;
  seed: number;
}

export interface ShiftReport {
  demand_hash?: string;
  plan: ShiftPlan;
  start_tick: number;
  end_tick: number;
  stopped: boolean;
  seeded_pallets: number;
  stats: {
    waves_released: number;
    replenishments: number;
    reslots: number;
    consolidations: number;
    inbound_requested: number;
    outbound_requested: number;
    inbound_rejected: number;
    outbound_rejected: number;
    outbound_without_stock: number;
  };
}

export interface Status {
  // Servers predating physical shift controls omit these fields.
  shift?: ShiftReport | null;
  can_seed_inventory?: boolean;
  tick_seconds?: number;
  running: boolean;
  speed: number;
  pilot: string;
  dispatcher?: string;
  slotter?: string;
  router?: string;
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

export interface Times {
  current_wait_ticks: number;
  wait_ticks: number;
  moving_ticks: number;
  charging_ticks: number;
  cause: string | null;
  blocker: number | null;
}
export interface Telemetry {
  time?: Times;
  activity?: number[][];
  sweep?: Vec2[][];
  waiting_group?: number | null;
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
  x: number;
  y: number;
  yaw: number;
  lidar_height_m?: number;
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

export interface InboundDock {
  dock_id: string;
  waiting: number;
  capacity: number;
  active_commands: number[];
  oldest_wait_ticks: number;
  completed: number;
}

export interface OutboundDock {
  dock_id: string;
  reserved: number;
  awaiting_shipment: number;
  completed: number;
  blocked: boolean;
}

const draft = new URLSearchParams(location.search).get("draft");
export const runPrefix = draft && /^\d+$/.test(draft) ? "/draft/" + draft : "";
export const request = (path: string, init?: RequestInit) => fetch(runPrefix + path, init);

export const api = {
  inboundDocks: () => request("/api/sim/inbound").then(r => json<InboundDock[]>(r)),
  outboundDocks: () => request("/api/sim/outbound").then(r => json<OutboundDock[]>(r)),
  obstacles: () => request("/api/sim/obstacles").then((r) => json<Obstacle[]>(r)),
  world: () => request("/api/world").then((r) => json<World>(r)),
  status: () => request("/api/sim/status").then((r) => json<Status>(r)),
  telemetry: (id: number) => request(`/api/sim/agent/${id}/telemetry`).then((r) => json<Telemetry>(r)),
  occupancy: async () => {
    const response = await request("/api/sim/slots");
    if (!response.ok) throw new Error(String(response.status));
    return new Uint8Array(await response.arrayBuffer());
  },
  shippedPilot: () => request("/api/models/pilot").then((r) => json<unknown>(r)),
  shippedModel: (name: string) => request(`/api/models/${name}`).then((r) => json<unknown>(r)),
  control: (body: object) =>
    request("/api/sim/control", {
      method: "POST",
      headers: { "content-type": "application/json" },
      body: JSON.stringify(body),
    }).then((r) => json<{ ok: boolean; tick: number }>(r)),
  inbound: (body: object) =>
    request("/api/sim/inbound", {
      method: "POST",
      headers: { "content-type": "application/json" },
      body: JSON.stringify(body),
    }),
};
