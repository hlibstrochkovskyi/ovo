import type { buildRig } from "./rig";
import * as THREE from "three";
import { FRAME_BYTES, type Frames, type Vehicle, type World } from "./api";
import { chassis, lift, ROOF, shadowMaterial, steeringWheelSet } from "./forklift";
import { instances, Labels, place, upload, type Cargo } from "./model";

export const FLAGS = { charging: 1, faulted: 2, shield: 4, collided: 8, yielding: 16, evacuating: 32 };
const NO_PALLET = 0xffffffff;
const FIELDS = 7;
const color = new THREE.Color();
const base = new THREE.Matrix4(), mast = new THREE.Matrix4(), local = new THREE.Matrix4();
const axis = new THREE.Vector3();

function beaconColor(flags: number) {
  if (flags & (FLAGS.collided | FLAGS.faulted)) return 0xff3b30;
  if (flags & FLAGS.shield) return 0xffb020;
  if (flags & FLAGS.charging) return 0x22d3ee;
  if (flags & FLAGS.yielding) return 0xa78bfa;
  if (flags & FLAGS.evacuating) return 0x94a3b8;
  return 0x34d399;
}

function assembly(parent: THREE.Group, v: Vehicle, count: number, near: boolean) {
  const part = (g: THREE.BufferGeometry, n = count) => instances(parent, g, n, undefined, true);
  const { fixed, rails, carriage } = lift(v, near);
  return {
    body: part(chassis(v, near)), fixed: part(fixed), rails: part(rails), carriage: part(carriage),
    wheels: near ? part(steeringWheelSet(v), 2 * count) : null,
  };
}

export class Fleet {
  readonly group = new THREE.Group();
  // Stable instance IDs for picking, independent of the two compact detail batches.
  readonly chassis: THREE.InstancedMesh;
  readonly count: number;
  readonly current: Float32Array;
  hasFrame = false;
  tick = 0;
  private readonly models;
  private readonly rigs = new Map<number,Awaited<ReturnType<typeof buildRig>>>();
  private readonly view = new THREE.Frustum();
  private readonly bounds = new THREE.Sphere(new THREE.Vector3(), 3);
  private readonly pallet: THREE.InstancedMesh;
  private readonly beacon: THREE.InstancedMesh;
  private readonly shadow: THREE.InstancedMesh;
  private readonly numbers: Labels;
  private readonly meshes: THREE.InstancedMesh[];
  private prev: Float32Array;
  private next: Float32Array;
  private prevAt = 0;
  private nextAt = 0;
  private readonly flags: Uint16Array;
  private readonly carrying: Uint8Array;
  private readonly detail: Uint8Array;
  private needsDraw = false;
  private interpolating = false;

  constructor(private readonly world: World, cargo: Cargo) {
    const n = this.count = world.forklift_archetypes.length;
    this.models = world.vehicles.map((v, index) => {
      const count = world.forklift_archetypes.filter(i => i === index).length;
      return [assembly(this.group, v, count, false), assembly(this.group, v, count, true)];
    });
    this.chassis = new THREE.InstancedMesh(new THREE.BoxGeometry(), new THREE.MeshBasicMaterial(), n);
    this.pallet = instances(this.group, cargo.geometry, n, cargo.material, true);
    this.shadow = instances(this.group, new THREE.PlaneGeometry(), 2 * n, shadowMaterial(), true);
    this.beacon = instances(this.group, new THREE.CylinderGeometry(0.064, 0.074, 0.106, 10).rotateX(Math.PI / 2),
      n, new THREE.MeshBasicMaterial(), true);
    this.beacon.instanceColor = new THREE.InstancedBufferAttribute(new Float32Array(n * 3), 3);
    this.meshes = this.group.children.slice() as THREE.InstancedMesh[];
    this.numbers = new Labels(this.group, world.forklift_archetypes.map((_, i) => String(i).padStart(3, "0")), "#1c2b37", true);
    this.group.visible = false;
    this.prev = new Float32Array(n * FIELDS);
    this.next = new Float32Array(n * FIELDS);
    this.current = new Float32Array(n * 4);
    this.flags = new Uint16Array(n);
    this.carrying = new Uint8Array(n);
    this.detail = new Uint8Array(n);
    world.vehicles.forEach((v,i)=>{
      if(!v.asset)return;
      const count=world.forklift_archetypes.filter(index=>index===i).length;
      if(!count)return;
      import("./rig").then(({buildRig})=>buildRig(v,count)).then(rig=>{
        this.rigs.set(i,rig);
        for(const mesh of rig.meshes){this.group.add(mesh);this.meshes.push(mesh);}
        this.needsDraw=true;
      }).catch(error=>{
        const warning=document.getElementById("model-warning")!;
        warning.hidden=false;
        warning.textContent="Using parametric model · "+error;
      });
    });
  }

  push(frames: Frames, now: number) {
    let changed = !this.hasFrame;
    const rewound = this.hasFrame && frames.tick < this.tick;
    [this.prev, this.next] = [this.next, this.prev];
    this.prevAt = this.nextAt;
    this.nextAt = now;
    const n = Math.min(frames.count, this.count);
    for (let k = 0; k < n; k++) {
      const o = 16 + k * FRAME_BYTES;
      const i = frames.view.getUint16(o, true);
      if (i >= this.count) continue;
      const flags = frames.view.getUint16(o + 2, true);
      const load = frames.view.getUint32(o + 36, true) === NO_PALLET ? 0 : 1;
      changed ||= flags !== this.flags[i] || load !== this.carrying[i];
      this.flags[i] = flags;
      this.carrying[i] = load;
      const f = i * FIELDS;
      this.next[f] = frames.view.getFloat32(o + 4, true);
      this.next[f + 1] = frames.view.getFloat32(o + 8, true);
      this.next[f + 2] = frames.view.getFloat32(o + 12, true);
      this.next[f + 3] = frames.view.getFloat32(o + 24, true);
      this.next[f + 4] = frames.view.getFloat32(o + 20, true);
      this.next[f + 5] = frames.view.getFloat32(o + 28, true) * Math.PI / 180;
      const yaw=this.next[f+2];
      this.next[f+6]=!this.hasFrame || rewound?0:this.prev[f+6]+(this.next[f]-this.prev[f])*Math.cos(yaw)+(this.next[f+1]-this.prev[f+1])*Math.sin(yaw);
      for (let j = f; !changed && j < f + FIELDS; j++) changed = this.next[j] !== this.prev[j];
    }
    const snap = !this.hasFrame || rewound || now - this.prevAt > 250;
    if (snap) {
      this.prev.set(this.next);
      this.prevAt = now - 1;
    }
    this.group.visible = this.hasFrame = true;
    // A final sample finishes any in-flight motion. Further identical poses
    // (including repeated paused frames) need no transforms or GPU uploads.
    this.needsDraw ||= changed || this.interpolating;
    this.interpolating = changed && !snap;
    this.tick = frames.tick;
  }

  focusOf(i: number) {
    const f = i * FIELDS;
    const v = this.world.vehicles[this.world.forklift_archetypes[i]];
    const height = Math.max(v.collapsed_mast_height_m, this.next[f + 3] + this.world.pallet.height_m);
    return new THREE.Vector3(this.next[f], this.next[f + 1], height / 2);
  }

  update(now: number, camera: THREE.Camera, moved: boolean, viewportHeight: number) {
    if (moved) this.view.setFromProjectionMatrix(local.multiplyMatrices(camera.projectionMatrix, camera.matrixWorldInverse));
    if (!this.hasFrame || (!this.needsDraw && !moved)) return false;
    const span = Math.max(1, this.nextAt - this.prevAt);
    const a = Math.min(1, Math.max(0, (now - this.nextAt) / span));
    const lerp = (j: number) => this.prev[j] + (this.next[j] - this.prev[j]) * a;
    const p = this.world.pallet;
    const ortho = camera instanceof THREE.OrthographicCamera;
    const height = ortho ? (camera.top - camera.bottom) / camera.zoom : 0;
    const projectionScale = viewportHeight * camera.projectionMatrix.elements[5] / 2;
    for (const mesh of this.meshes) mesh.count = 0;
    for (let i = 0; i < this.count; i++) {
      const type = this.world.forklift_archetypes[i];
      const v = this.world.vehicles[type];
      const f = i * FIELDS;
      const dyaw = this.next[f + 2] - this.prev[f + 2];
      const x = lerp(f), y = lerp(f + 1), yaw = this.prev[f + 2] + Math.atan2(Math.sin(dyaw), Math.cos(dyaw)) * a;
      const liftHeight = lerp(f + 3);
      this.current[4 * i] = x;
      this.current[4 * i + 1] = y;
      this.current[4 * i + 2] = yaw;
      this.current[4 * i + 3] = liftHeight;
      const center = (v.front_overhang_m - v.wheelbase_m - v.rear_overhang_m) / 2;
      const length = v.front_overhang_m + v.wheelbase_m + v.rear_overhang_m;
      const c = Math.cos(yaw), s = Math.sin(yaw), axle = v.wheelbase_m;
      this.chassis.setMatrixAt(i, local.makeRotationZ(yaw).setPosition(x + center * c, y + center * s, ROOF / 2)
        .scale(axis.set(length, v.chassis_width_m, ROOF)));
      const z = Math.max(v.collapsed_mast_height_m, liftHeight + p.height_m) / 2;
      this.bounds.center.set(x, y, z);
      this.bounds.radius = Math.hypot(length, z);
      if (!this.view.intersectsSphere(this.bounds)) {
        this.numbers.set(i, x, y, 0, 0, 0, 0);
        continue;
      }
      const distance = ortho ? height : camera.position.distanceTo(this.bounds.center);
      // Projected size keeps the same model legible across window sizes.
      // Hysteresis avoids repeatedly swapping batches at a zoom threshold.
      const pixels = length * projectionScale / (ortho ? 1 : distance);
      const near = pixels > (this.detail[i] ? 54 : 64);
      this.detail[i] = Number(near);
      const truck = this.models[type][this.detail[i]];
      base.makeRotationZ(yaw).setPosition(x, y, 0);
      const rig=near?this.rigs.get(type):undefined;
      if(rig)rig.place(base,lerp(f+4),liftHeight,lerp(f+5),lerp(f+6));
      else truck.body.setMatrixAt(truck.body.count++, base);
      if (!rig && truck.wheels) {
        const pivot = v.chassis_width_m / 2 - 0.132;
        for (let sign = -1; sign <= 1; sign += 2) {
          local.makeRotationZ(lerp(f + 4) + (sign < 0 ? Math.PI : 0)).setPosition(-axle, sign * pivot, 0);
          local.multiply(mast.makeTranslation(0, -pivot, 0));
          truck.wheels.setMatrixAt(truck.wheels.count++, local.premultiply(base));
        }
      }
      // Positive tilt is forward (+X) from vertical (+Z).
      mast.makeRotationY(lerp(f + 5)).setPosition(v.front_overhang_m, 0, 0).premultiply(base);
      if(!rig){
      truck.fixed.setMatrixAt(truck.fixed.count++, mast);
      const h = Math.max(v.collapsed_mast_height_m - 0.13, liftHeight + 1.08);
      truck.rails.setMatrixAt(truck.rails.count++, local.makeScale(1, 1, h - 0.11).setPosition(0, 0, 0.11).premultiply(mast));
      truck.carriage.setMatrixAt(truck.carriage.count++, local.makeTranslation(0, 0, liftHeight).premultiply(mast));
      }
      if (this.carrying[i]) {
        local.makeScale(p.length_m, p.width_m, p.height_m).setPosition(p.length_m / 2, 0, liftHeight + p.height_m / 2);
        this.pallet.setMatrixAt(this.pallet.count++, local.premultiply(mast));
        if (liftHeight < 1.5) {
          const spread = 1.34 + liftHeight * 0.31;
          place(this.shadow, local.elements[12] + 0.08, local.elements[13] + 0.06, 0.015, yaw,
            p.length_m * spread, p.width_m * spread);
        }
      }
      place(this.shadow, x + center * c + 0.09, y + center * s + 0.06, 0.014, yaw, length * 1.38, v.chassis_width_m * 1.65);
      const light = near ? 1 : Math.min(4, Math.max(1, distance / 24));
      place(this.beacon, x - axle * 0.8 * c - 0.362 * s, y - axle * 0.8 * s + 0.362 * c,
        ROOF + 0.166, yaw, light, light, light);
      this.beacon.setColorAt(i, color.setHex(beaconColor(this.flags[i])));
      this.numbers.set(i, x - axle * 0.73 * c + 0.053 * s, y - axle * 0.73 * s - 0.053 * c,
        ROOF + 0.084, yaw + Math.PI / 2, near ? 0.8 : 0, 0.44);
    }
    this.numbers.upload();
    for (const mesh of this.meshes) upload(mesh);
    this.beacon.instanceColor!.needsUpdate = true;
    this.needsDraw = this.interpolating && a < 1;
    return true;
  }
}
