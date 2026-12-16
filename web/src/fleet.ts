import * as THREE from "three";
import { FRAME_BYTES, type Frames, type Vehicle, type World } from "./api";

export const FLAGS = {
  charging: 1,
  faulted: 2,
  shield: 4,
  collided: 8,
  yielding: 16,
  evacuating: 32,
};

const NO_PALLET = 0xffffffff;
const FIELDS = 4;
const GUARD_HEIGHT = 2.15;
const box = new THREE.BoxGeometry(1, 1, 1);
const matrix = new THREE.Matrix4();
const local = new THREE.Matrix4();
const base = new THREE.Matrix4();
const size = new THREE.Vector3();
const color = new THREE.Color();
const part = new Float32Array(6);

type Layout = (v: Vehicle, mast: number, out: Float32Array) => void;

const PARTS: [number, Layout][] = [
  [0xf2b705, (v, _, o) => o.set([(v.front_overhang_m - v.wheelbase_m - v.rear_overhang_m) / 2, 0, 0.6, v.front_overhang_m + v.wheelbase_m + v.rear_overhang_m, v.chassis_width_m, 0.95])],
  [0x2b2f36, (v, _, o) => o.set([-(v.wheelbase_m + v.rear_overhang_m) + v.counterweight_length_m / 2, 0, 0.75, v.counterweight_length_m, v.counterweight_width_m, 1.3])],
  [0x1f2329, (v, _, o) => o.set([-v.wheelbase_m * 0.45, 0, GUARD_HEIGHT, v.wheelbase_m * 0.9, v.chassis_width_m * 0.95, 0.06])],
  [0x3a3f47, (v, _, o) => o.set([-v.wheelbase_m * 0.45, 0, GUARD_HEIGHT / 2 + 0.5, 0.06, v.chassis_width_m * 0.9, GUARD_HEIGHT - 1.0])],
  [0x4b5563, (v, mast, o) => {
    const h = Math.max(v.collapsed_mast_height_m, mast + 1.4);
    o.set([v.front_overhang_m - 0.06, 0, h / 2, 0.12, v.fork_spacing_m + 0.2, h]);
  }],
  [0x374151, (v, mast, o) => o.set([v.front_overhang_m + 0.02, 0, mast + 0.35, 0.06, v.fork_spacing_m + 0.25, 0.6])],
  [0x9ca3af, (v, mast, o) => o.set([v.front_overhang_m + v.fork_length_m / 2, v.fork_spacing_m / 2, mast + 0.025, v.fork_length_m, v.fork_width_m, 0.05])],
  [0x9ca3af, (v, mast, o) => o.set([v.front_overhang_m + v.fork_length_m / 2, -v.fork_spacing_m / 2, mast + 0.025, v.fork_length_m, v.fork_width_m, 0.05])],
];

function beaconColor(flags: number) {
  if (flags & FLAGS.collided || flags & FLAGS.faulted) return 0xff3b30;
  if (flags & FLAGS.shield) return 0xffb020;
  if (flags & FLAGS.charging) return 0x22d3ee;
  if (flags & FLAGS.yielding) return 0xa78bfa;
  if (flags & FLAGS.evacuating) return 0x94a3b8;
  return 0x34d399;
}

function setLocal(o: Float32Array) {
  local.makeTranslation(o[0], o[1], o[2]).scale(size.set(o[3], o[4], o[5]));
}

export class Fleet {
  readonly group = new THREE.Group();
  readonly chassis: THREE.InstancedMesh;
  readonly count: number;
  readonly current: Float32Array;
  hasFrame = false;
  tick = 0;
  private readonly meshes: THREE.InstancedMesh[];
  private readonly pallet: THREE.InstancedMesh;
  private readonly beacon: THREE.InstancedMesh;
  private readonly vehicles: Vehicle[];
  private prev: Float32Array;
  private next: Float32Array;
  private prevAt = 0;
  private nextAt = 0;
  private readonly flags: Uint16Array;
  private readonly carrying: Uint8Array;

  constructor(private readonly world: World) {
    this.count = world.forklift_archetypes.length;
    this.vehicles = world.forklift_archetypes.map((a) => world.vehicles[a] ?? world.vehicles[0]);
    const n = this.count;
    const make = (hex: number) => {
      const mesh = new THREE.InstancedMesh(box, new THREE.MeshLambertMaterial({ color: hex }), n);
      mesh.frustumCulled = false;
      this.group.add(mesh);
      return mesh;
    };
    this.meshes = PARTS.map(([hex]) => make(hex));
    this.chassis = this.meshes[0];
    this.pallet = make(0xc9a26b);
    this.beacon = make(0xffffff);
    this.beacon.instanceColor = new THREE.InstancedBufferAttribute(new Float32Array(n * 3), 3);
    this.prev = new Float32Array(n * FIELDS);
    this.next = new Float32Array(n * FIELDS);
    this.current = new Float32Array(n * FIELDS);
    this.flags = new Uint16Array(n);
    this.carrying = new Uint8Array(n);
  }

  push(frames: Frames, now: number) {
    if (this.hasFrame && frames.tick === this.tick) return;
    const rewound = this.hasFrame && frames.tick < this.tick;
    [this.prev, this.next] = [this.next, this.prev];
    this.prevAt = this.nextAt;
    this.nextAt = now;
    const n = Math.min(frames.count, this.count);
    for (let k = 0; k < n; k++) {
      const o = 16 + k * FRAME_BYTES;
      const i = frames.view.getUint16(o, true);
      if (i >= this.count) continue;
      this.flags[i] = frames.view.getUint16(o + 2, true);
      const f = i * FIELDS;
      this.next[f] = frames.view.getFloat32(o + 4, true);
      this.next[f + 1] = frames.view.getFloat32(o + 8, true);
      this.next[f + 2] = frames.view.getFloat32(o + 12, true);
      this.next[f + 3] = frames.view.getFloat32(o + 24, true);
      this.carrying[i] = frames.view.getUint32(o + 36, true) === NO_PALLET ? 0 : 1;
    }
    if (!this.hasFrame || rewound) {
      this.prev.set(this.next);
      this.prevAt = now - 1;
    }
    this.hasFrame = true;
    this.tick = frames.tick;
  }

  positionOf(i: number): [number, number] {
    return [this.next[i * FIELDS], this.next[i * FIELDS + 1]];
  }

  update(now: number) {
    if (!this.hasFrame) return;
    const span = Math.max(1, this.nextAt - this.prevAt);
    const a = Math.min(1, Math.max(0, (now - this.nextAt) / span));
    const p = this.world.pallet;
    for (let i = 0; i < this.count; i++) {
      const v = this.vehicles[i];
      const f = i * FIELDS;
      let dyaw = this.next[f + 2] - this.prev[f + 2];
      dyaw = Math.atan2(Math.sin(dyaw), Math.cos(dyaw));
      const x = this.prev[f] + (this.next[f] - this.prev[f]) * a;
      const y = this.prev[f + 1] + (this.next[f + 1] - this.prev[f + 1]) * a;
      const yaw = this.prev[f + 2] + dyaw * a;
      const mast = this.prev[f + 3] + (this.next[f + 3] - this.prev[f + 3]) * a;
      this.current[f] = x;
      this.current[f + 1] = y;
      this.current[f + 2] = yaw;
      this.current[f + 3] = mast;
      base.makeRotationZ(yaw).setPosition(x, y, 0);
      for (let k = 0; k < PARTS.length; k++) {
        PARTS[k][1](v, mast, part);
        setLocal(part);
        this.meshes[k].setMatrixAt(i, matrix.multiplyMatrices(base, local));
      }
      const s = this.carrying[i];
      part.set([v.front_overhang_m + p.length_m / 2, 0, mast + 0.06 + p.height_m / 2, p.length_m * s, p.width_m * s, p.height_m * s]);
      setLocal(part);
      this.pallet.setMatrixAt(i, matrix.multiplyMatrices(base, local));
      part.set([-v.wheelbase_m * 0.45, 0, GUARD_HEIGHT + 0.12, 0.22, 0.22, 0.16]);
      setLocal(part);
      this.beacon.setMatrixAt(i, matrix.multiplyMatrices(base, local));
      this.beacon.setColorAt(i, color.setHex(beaconColor(this.flags[i])));
    }
    for (const mesh of this.meshes) mesh.instanceMatrix.needsUpdate = true;
    this.pallet.instanceMatrix.needsUpdate = true;
    this.beacon.instanceMatrix.needsUpdate = true;
    if (this.beacon.instanceColor) this.beacon.instanceColor.needsUpdate = true;
  }
}
