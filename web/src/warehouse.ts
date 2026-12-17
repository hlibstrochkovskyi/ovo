import * as THREE from "three";
import type { Bay, World } from "./api";
import { floor } from "./floor";
import { instances, Labels, Model, place, upload, type Cargo } from "./model";

const steel = 0x375979;
const rail = 0xde873a;
const dark = 0x273b4d;
const guard = 0xffb629;

function rack(bay: Bay, palletHeight: number) {
  const m = new Model(), detail = new Model();
  const [a, b] = bay.half;
  const top = (bay.levels.at(-1) ?? 0) + palletHeight + 0.18;
  for (const sign of [-1, 1]) {
    const x = sign * (a - 0.043);
    const y = sign * (b - 0.048);
    for (const side of [-1, 1]) {
      const oy = side * (b - 0.048);
      m.box(steel, x, oy, top / 2, 0.085, 0.092, top);
      detail.box(dark, x, oy, 0.037, 0.155, 0.17, 0.074);
      detail.box(guard, x, oy, 0.237, 0.114, 0.118, 0.35);
      detail.box(dark, x, oy, 0.3, 0.116, 0.12, 0.063);
    }
    m.box(0x527594, x, 0, top - 0.06, 0.086, 2 * b, 0.12);
    m.box(0x728a9b, 0, y, top - 0.068, 2 * a - 0.15, 0.087, 0.102);
    for (const z of bay.levels.slice(1)) {
      m.box(rail, 0, y, z - 0.064, 2 * a - 0.16, 0.086, 0.125);
      detail.box(0xffaf54, 0, y + sign * 0.044, z - 0.027, 2 * a - 0.16, 0.009, 0.023);
      detail.box(0xe5e8df, -0.5 * a, y + sign * 0.044, z - 0.079, 0.245, 0.009, 0.064);
      detail.box(steel, x, 0, z - 0.054, 0.046, 2 * b - 0.07, 0.046);
    }
    for (let k = 0; k < bay.levels.length; k++) {
      const start = bay.levels[k] + 0.12;
      const end = (bay.levels[k + 1] ?? top) - 0.13;
      const dz = end - start, dy = b * 2 - 0.13;
      detail.box(0x66849a, x, 0, (start + end) / 2, 0.037, 0.038,
        Math.hypot(dz, dy), (k % 2 ? 1 : -1) * Math.atan2(dy, dz));
    }
  }
  const frame = m.geometry();
  const colors = frame.attributes.color;
  for (let i = 0; i < colors.count; i++) {
    const light = 0.57 + 0.43 * frame.attributes.position.getZ(i) / top;
    colors.setXYZ(i, colors.getX(i) * light, colors.getY(i) * light, colors.getZ(i) * light);
  }
  return { frame, detail: detail.geometry(), top };
}

function dock(inbound: boolean) {
  const m = new Model();
  const trim = inbound ? 0x138876 : 0x396fae;
  m.box(dark, 0, 0, 1.87, 0.24, 4.65, 3.74);
  m.box(trim, 0, 0, 3.49, 0.39, 4.8, 0.74);
  m.box(0xadc0c8, 0, 0, 3.89, 0.47, 4.89, 0.073);
  for (let i = 0; i < 8; i++) {
    m.box(0xbdcbd0, 0, 0, 0.205 + 0.383 * i, 0.278, 4.04, 0.351);
  }
  for (const sign of [-1, 1]) {
    m.box(trim, 0, sign * 2.226, 1.57, 0.343, 0.19, 3.14);
    m.box(dark, 0, sign * 2.22, 0.53, 0.417, 0.26, 1.06);
    m.box(guard, 0, sign * 2.22, 0.83, 0.424, 0.269, 0.139);
    for (const k of [-1, 0, 1]) {
      m.box(dark, sign * 0.15, k * 1.12, 1.738, 0.05, 0.89, 0.258);
      m.box(0x668396, sign * 0.18, k * 1.12, 1.756, 0.014, 0.79, 0.138);
    }
  }
  m.box(0x6a8292, 0, 0, 0.085, 0.33, 4.09, 0.17);
  return m.geometry();
}

function charger() {
  const m = new Model();
  m.box(dark, 0, 0, 0.08, 0.44, 0.81, 0.16);
  m.box(0x146775, 0, 0, 0.713, 0.34, 0.69, 1.265);
  m.box(0xe2ecea, 0, 0, 1.242, 0.38, 0.72, 0.67);
  m.box(0x263e50, 0.192, 0, 1.32, 0.023, 0.48, 0.272);
  m.box(0x44e3de, 0.206, 0, 1.34, 0.01, 0.366, 0.116);
  m.box(0x23b7c3, 0, 0, 1.58, 0.398, 0.748, 0.066);
  for (let k = 0; k < 5; k++) m.box(dark, 0.171, 0, 0.29 + 0.066 * k, 0.012, 0.45, 0.026);
  for (const s of [-1, 1]) {
    m.cylinder(guard, 0.08, s * 0.646, 0.38, 0.071, 0.76);
    m.cylinder(dark, 0.08, s * 0.646, 0.588, 0.075, 0.129);
  }
  return m.geometry();
}

function stations(world: World) {
  const group = new THREE.Group();
  const doors = [dock(true), dock(false)].map(g => instances(group, g, world.docks.length));
  const labels = new Labels(group, world.docks.flatMap(d => [d.id, d.id]), "#ffffff");
  for (const [i, d] of world.docks.entries()) {
    const c = Math.cos(d.yaw), s = Math.sin(d.yaw);
    place(doors[Number(d.kind !== "inbound")], d.x + 1.48 * c, d.y + 1.48 * s, 0, d.yaw);
    for (const sign of [-1, 1]) {
      const offset = 1.48 + sign * 0.201;
      labels.set(i * 2 + Number(sign > 0), d.x + offset * c, d.y + offset * s,
        3.5, d.yaw + sign * Math.PI / 2, 2.1, 0.83, true);
    }
  }
  const stalls = [...world.parking, ...world.chargers];
  const stallIDs = new Labels(group, stalls.map(d => d.id), "#ffffff");
  for (const [i, d] of stalls.entries()) {
    stallIDs.set(i, d.x + 2.07 * Math.cos(d.yaw), d.y + 2.07 * Math.sin(d.yaw),
      0.013, d.yaw + Math.PI / 2, 1.8, 0.49);
  }
  const chargers = instances(group, charger(), world.chargers.length);
  for (const d of world.chargers) {
    place(chargers, d.x - Math.cos(d.yaw) * 2.075, d.y - Math.sin(d.yaw) * 2.075, 0, d.yaw);
  }
  for (const round of [true, false]) {
    const pillars = world.pillars.filter(p => p.round === round);
    if (!pillars.length) continue;
    const m = new Model();
    const band = (color: number, height: number, z: number, width: number) => {
      if (round) m.cylinder(color, 0, 0, z, width / 2, height, "z", 16);
      else m.box(color, 0, 0, z, width, width, height);
    };
    band(0x8c9ca6, world.ceiling_height_m, world.ceiling_height_m / 2, 1);
    band(guard, 1.21, 0.605, 1.23);
    band(dark, 0.15, 0.075, 1.32);
    for (let i = 0; i < 3; i++) band(dark, 0.146, 0.34 + 0.31 * i, 1.245);
    const columns = instances(group, m.geometry(), pillars.length);
    for (const p of pillars) place(columns, ...p.center, 0, p.yaw, ...p.size);
  }
  return group;
}

function rackBatch(parent: THREE.Group, bays: Bay[], palletHeight: number) {
  const { frame, detail, top } = rack(bays[0], palletHeight);
  const bounds = new THREE.Sphere(new THREE.Vector3(), Math.hypot(...bays[0].half, top / 2));
  return {
    bays, bounds, top,
    frame: instances(parent, frame, bays.length, undefined, true),
    detail: instances(parent, detail, bays.length, undefined, true),
  };
}

// Keep compact sites in a single draw. On larger sites, cull whole groups
// of racks when zoomed and upload only groups with changed inventory.
function palletBatches(parent: THREE.Group, world: World, cargo: Cargo) {
  const { slots, pallet } = world;
  const capacity = slots.x.length;
  const cells = new Map<string, number[]>();
  for (let i = 0; i < capacity; i++) {
    const key = capacity <= 8192 ? "all" : Math.floor(slots.x[i] / 32) + "/" + Math.floor(slots.y[i] / 32);
    if (!cells.has(key)) cells.set(key, []);
    cells.get(key)!.push(i);
  }
  const position = new THREE.Vector3();
  const radius = Math.hypot(pallet.length_m, pallet.width_m, pallet.height_m) / 2;
  const batchOf = new Uint32Array(capacity);
  const batches = Array.from(cells.values(), (ids, index) => {
    const mesh = instances(parent, cargo.geometry, ids.length, cargo.material, true);
    const bounds = new THREE.Box3();
    for (const id of ids) {
      batchOf[id] = index;
      bounds.expandByPoint(position.set(slots.x[id], slots.y[id], slots.z[id] + pallet.height_m / 2));
    }
    bounds.expandByScalar(radius);
    return { mesh, bounds, instanceToSlot: new Uint32Array(ids.length), dirty: false };
  });
  return { batches, batchOf };
}

export class Warehouse {
  readonly group = new THREE.Group();
  private readonly racks;
  private readonly pallets;
  private readonly slotToInstance: Int32Array;
  private readonly frustum = new THREE.Frustum();
  private readonly projection = new THREE.Matrix4();

  constructor(readonly world: World, cargo: Cargo) {
    this.group.add(floor(world), stations(world));
    const groups = new Map<string, Bay[]>();
    for (const bay of world.bays) {
      const key = [...bay.half, ...bay.levels].join("/");
      if (!groups.has(key)) groups.set(key, []);
      groups.get(key)!.push(bay);
    }
    this.racks = Array.from(groups.values(), bays => rackBatch(this.group, bays, world.pallet.height_m));
    this.pallets = palletBatches(this.group, world, cargo);
    this.slotToInstance = new Int32Array(world.slots.x.length).fill(-1);
  }

  updateView(camera: THREE.Camera) {
    camera.updateMatrixWorld();
    this.frustum.setFromProjectionMatrix(this.projection.multiplyMatrices(camera.projectionMatrix, camera.matrixWorldInverse));
    for (const { mesh, bounds } of this.pallets.batches) {
      mesh.visible = mesh.count > 0 && this.frustum.intersectsBox(bounds);
    }
    const plan = camera instanceof THREE.OrthographicCamera;
    for (const { bays, bounds, top, frame, detail } of this.racks) {
      frame.count = detail.count = 0;
      for (const bay of bays) {
        bounds.center.set(...bay.center, top / 2);
        if (!this.frustum.intersectsSphere(bounds)) continue;
        place(frame, ...bay.center, 0, bay.yaw);
        if (!plan && camera.position.distanceToSquared(bounds.center) < 28 * 28) {
          place(detail, ...bay.center, 0, bay.yaw);
        }
      }
      upload(frame);
      upload(detail);
    }
  }

  // Keep the live prefix dense. Removing a load moves only the last instance,
  // so empty slots never reach the vertex shader.
  applyOccupancy(bits: Uint8Array) {
    const slots = this.world.slots, p = this.world.pallet;
    const { batches, batchOf } = this.pallets;
    let changed = false;
    for (let i = 0; i < slots.x.length; i++) {
      const on = (bits[8 + (i >> 3)] >> (i & 7)) & 1;
      const index = this.slotToInstance[i];
      if (on === Number(index >= 0)) continue;
      const batch = batches[batchOf[i]];
      const { mesh, instanceToSlot } = batch;
      batch.dirty = true;
      if (on) {
        this.slotToInstance[i] = mesh.count;
        instanceToSlot[mesh.count] = i;
        place(mesh, slots.x[i], slots.y[i], slots.z[i] + p.height_m / 2, slots.yaw[i],
          p.length_m, p.width_m, p.height_m);
      } else {
        const last = --mesh.count;
        if (index !== last) {
          mesh.instanceMatrix.array.copyWithin(index * 16, last * 16, (last + 1) * 16);
          const moved = instanceToSlot[last];
          instanceToSlot[index] = moved;
          this.slotToInstance[moved] = index;
        }
        this.slotToInstance[i] = -1;
      }
      changed = true;
    }
    for (const batch of batches) {
      if (!batch.dirty) continue;
      upload(batch.mesh);
      batch.mesh.visible &&= this.frustum.intersectsBox(batch.bounds);
      batch.dirty = false;
    }
    return changed;
  }
}
