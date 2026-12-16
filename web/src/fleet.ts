import * as THREE from "three";
import { FRAME_BYTES, type Frames, type World } from "./api";

export const FLAGS = {
  charging: 1,
  faulted: 2,
  shield: 4,
  collided: 8,
  yielding: 16,
  evacuating: 32,
};

const NO_PALLET = 0xffffffff;
const FIELDS = 6;
const box = new THREE.BoxGeometry(1, 1, 1);
const matrix = new THREE.Matrix4();
const local = new THREE.Matrix4();
const base = new THREE.Matrix4();
const color = new THREE.Color();

interface Part {
  mesh: THREE.InstancedMesh;
  local: (mast: number) => [number, number, number, number, number, number];
}

function beaconColor(flags: number) {
  if (flags & FLAGS.collided || flags & FLAGS.faulted) return 0xff3b30;
  if (flags & FLAGS.shield) return 0xffb020;
  if (flags & FLAGS.charging) return 0x22d3ee;
  if (flags & FLAGS.yielding) return 0xa78bfa;
  if (flags & FLAGS.evacuating) return 0x94a3b8;
  return 0x34d399;
}

export class Fleet {
  readonly group = new THREE.Group();
  readonly chassis: THREE.InstancedMesh;
  readonly count: number;
  private readonly parts: Part[];
  private readonly pallet: THREE.InstancedMesh;
  private readonly beacon: THREE.InstancedMesh;
  private prev: Float32Array;
  private next: Float32Array;
  private prevAt = 0;
  private nextAt = 0;
  private flags: Uint16Array;
  private carrying: Uint8Array;
  readonly current: Float32Array;
  tick = 0;

  constructor(private readonly world: World) {
    this.count = world.forklift_archetypes.length;
    const v = world.vehicles[0];
    const rear = v.wheelbase_m + v.rear_overhang_m;
    const front = v.front_overhang_m;
    const n = this.count;
    const make = (hex: number) => {
      const mesh = new THREE.InstancedMesh(box, new THREE.MeshLambertMaterial({ color: hex }), n);
      mesh.frustumCulled = false;
      this.group.add(mesh);
      return mesh;
    };
    this.chassis = make(0xf2b705);
    const guardHeight = 2.15;
    this.parts = [
      { mesh: this.chassis, local: () => [(front - rear) / 2, 0, 0.6, front + rear, v.chassis_width_m, 0.95] },
      { mesh: make(0x2b2f36), local: () => [-rear + v.counterweight_length_m / 2, 0, 0.75, v.counterweight_length_m, v.counterweight_width_m, 1.3] },
      { mesh: make(0x1f2329), local: () => [-v.wheelbase_m * 0.45, 0, guardHeight, v.wheelbase_m * 0.9, v.chassis_width_m * 0.95, 0.06] },
      { mesh: make(0x3a3f47), local: () => [-v.wheelbase_m * 0.45, 0, guardHeight / 2 + 0.5, 0.06, v.chassis_width_m * 0.9, guardHeight - 1.0] },
      { mesh: make(0x4b5563), local: (mast) => {
        const h = Math.max(v.collapsed_mast_height_m, mast + 1.4);
        return [front - 0.06, 0, h / 2, 0.12, v.fork_spacing_m + 0.2, h];
      } },
      { mesh: make(0x374151), local: (mast) => [front + 0.02, 0, mast + 0.35, 0.06, v.fork_spacing_m + 0.25, 0.6] },
      { mesh: make(0x9ca3af), local: (mast) => [front + v.fork_length_m / 2, v.fork_spacing_m / 2, mast + 0.025, v.fork_length_m, v.fork_width_m, 0.05] },
      { mesh: make(0x9ca3af), local: (mast) => [front + v.fork_length_m / 2, -v.fork_spacing_m / 2, mast + 0.025, v.fork_length_m, v.fork_width_m, 0.05] },
    ];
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
    const n = Math.min(frames.count, this.count);
    [this.prev, this.next] = [this.next, this.prev];
    this.prevAt = this.nextAt || now;
    this.nextAt = now;
    const first = this.tick === 0;
    this.tick = frames.tick;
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
      this.next[f + 4] = frames.view.getFloat32(o + 16, true);
      this.next[f + 5] = frames.view.getFloat32(o + 32, true);
      this.carrying[i] = frames.view.getUint32(o + 36, true) === NO_PALLET ? 0 : 1;
    }
    if (first) this.prev.set(this.next);
  }

  positionOf(i: number): [number, number] {
    return [this.next[i * FIELDS], this.next[i * FIELDS + 1]];
  }

  update(now: number) {
    const span = Math.max(1, this.nextAt - this.prevAt);
    const a = Math.min(1, Math.max(0, (now - this.nextAt) / span));
    const p = this.world.pallet;
    const front = this.world.vehicles[0].front_overhang_m;
    for (let i = 0; i < this.count; i++) {
      const f = i * FIELDS;
      let dyaw = this.next[f + 2] - this.prev[f + 2];
      dyaw = Math.atan2(Math.sin(dyaw), Math.cos(dyaw));
      const x = this.prev[f] + (this.next[f] - this.prev[f]) * a;
      const y = this.prev[f + 1] + (this.next[f + 1] - this.prev[f + 1]) * a;
      const yaw = this.prev[f + 2] + dyaw * a;
      const mast = this.prev[f + 3] + (this.next[f + 3] - this.prev[f + 3]) * a;
      this.current.set([x, y, yaw, mast, this.next[f + 4], this.next[f + 5]], f);
      base.makeRotationZ(yaw).setPosition(x, y, 0);
      for (const part of this.parts) {
        const [lx, ly, lz, sx, sy, sz] = part.local(mast);
        local.makeTranslation(lx, ly, lz).scale(new THREE.Vector3(sx, sy, sz));
        part.mesh.setMatrixAt(i, matrix.multiplyMatrices(base, local));
      }
      const s = this.carrying[i];
      local.makeTranslation(front + p.length_m / 2, 0, mast + 0.06 + p.height_m / 2).scale(new THREE.Vector3(p.length_m * s, p.width_m * s, p.height_m * s));
      this.pallet.setMatrixAt(i, matrix.multiplyMatrices(base, local));
      local.makeTranslation(-this.world.vehicles[0].wheelbase_m * 0.45, 0, 2.27).scale(new THREE.Vector3(0.22, 0.22, 0.16));
      this.beacon.setMatrixAt(i, matrix.multiplyMatrices(base, local));
      this.beacon.setColorAt(i, color.setHex(beaconColor(this.flags[i])));
    }
    for (const part of this.parts) part.mesh.instanceMatrix.needsUpdate = true;
    this.pallet.instanceMatrix.needsUpdate = true;
    this.beacon.instanceMatrix.needsUpdate = true;
    if (this.beacon.instanceColor) this.beacon.instanceColor.needsUpdate = true;
  }
}
