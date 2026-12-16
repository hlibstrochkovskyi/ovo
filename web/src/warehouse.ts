import * as THREE from "three";
import type { World } from "./api";

const ZONE_COLORS: Record<string, number> = {
  storage_parametric: 0x1f2a36,
  inbound_dock: 0x1c3a2c,
  outbound_dock: 0x1c2c44,
  staging: 0x3a3320,
  charging: 0x17363d,
  parking: 0x2a2a33,
  highway: 0x22262d,
  auto_port: 0x2d2238,
};

const box = new THREE.BoxGeometry(1, 1, 1);
const matrix = new THREE.Matrix4();
const position = new THREE.Vector3();
const rotation = new THREE.Quaternion();
const scale = new THREE.Vector3();
const zAxis = new THREE.Vector3(0, 0, 1);

function place(mesh: THREE.InstancedMesh, i: number, x: number, y: number, z: number, yaw: number, sx: number, sy: number, sz: number) {
  position.set(x, y, z);
  rotation.setFromAxisAngle(zAxis, yaw);
  scale.set(sx, sy, sz);
  mesh.setMatrixAt(i, matrix.compose(position, rotation, scale));
}

function flat(color: number, opacity = 1) {
  return new THREE.MeshLambertMaterial({ color, transparent: opacity < 1, opacity });
}

export class Warehouse {
  readonly group = new THREE.Group();
  readonly pallets: THREE.InstancedMesh;
  private readonly occupied: Uint8Array;

  constructor(readonly world: World) {
    this.group.add(this.floor(), this.zones(), this.lanes(), this.racks(), this.pillars(), this.stations());
    const slots = world.slots;
    const p = world.pallet;
    this.pallets = new THREE.InstancedMesh(box, flat(0xc9a26b), slots.x.length);
    this.pallets.frustumCulled = false;
    for (let i = 0; i < slots.x.length; i++) {
      place(this.pallets, i, slots.x[i], slots.y[i], slots.z[i] + p.height_m / 2, slots.yaw[i], 0, 0, 0);
    }
    this.occupied = new Uint8Array(slots.x.length);
    this.group.add(this.pallets);
  }

  applyOccupancy(bits: Uint8Array) {
    const slots = this.world.slots;
    const p = this.world.pallet;
    let changed = false;
    for (let i = 0; i < slots.x.length; i++) {
      const on = (bits[8 + (i >> 3)] >> (i & 7)) & 1;
      if (on === this.occupied[i]) continue;
      this.occupied[i] = on;
      const s = on ? 1 : 0;
      place(this.pallets, i, slots.x[i], slots.y[i], slots.z[i] + p.height_m / 2 + 0.02, slots.yaw[i], p.length_m * s, p.width_m * s, (p.height_m - 0.04) * s);
      changed = true;
    }
    if (changed) this.pallets.instanceMatrix.needsUpdate = true;
  }

  private floor() {
    const shape = new THREE.Shape(this.world.boundary.map(([x, y]) => new THREE.Vector2(x, y)));
    const mesh = new THREE.Mesh(new THREE.ShapeGeometry(shape), flat(0x15191f));
    const edge = new THREE.LineLoop(
      new THREE.BufferGeometry().setFromPoints(this.world.boundary.map(([x, y]) => new THREE.Vector3(x, y, 0.02))),
      new THREE.LineBasicMaterial({ color: 0x5c6b7a }),
    );
    return new THREE.Group().add(mesh, edge);
  }

  private zones() {
    const group = new THREE.Group();
    for (const zone of this.world.zones) {
      const w = zone.max[0] - zone.min[0];
      const h = zone.max[1] - zone.min[1];
      const mesh = new THREE.Mesh(new THREE.PlaneGeometry(w, h), flat(ZONE_COLORS[zone.kind] ?? 0x222222, 0.85));
      mesh.position.set(zone.min[0] + w / 2, zone.min[1] + h / 2, 0.005);
      group.add(mesh);
    }
    return group;
  }

  private lanes() {
    const points = new Float32Array(this.world.lanes.length * 6);
    this.world.lanes.forEach(([ax, ay, bx, by], i) => points.set([ax, ay, 0.015, bx, by, 0.015], i * 6));
    const geometry = new THREE.BufferGeometry();
    geometry.setAttribute("position", new THREE.BufferAttribute(points, 3));
    return new THREE.LineSegments(geometry, new THREE.LineBasicMaterial({ color: 0x3d4b5c }));
  }

  private racks() {
    const bays = this.world.bays;
    const palletHeight = this.world.pallet.height_m;
    const beamCount = bays.reduce((n, b) => n + 2 * Math.max(0, b.levels.length - 1) + 2, 0);
    const uprights = new THREE.InstancedMesh(box, flat(0x2f6db5), bays.length * 4);
    const footprints = new THREE.InstancedMesh(box, flat(0x1d3550), bays.length);
    const beams = new THREE.InstancedMesh(box, flat(0xe07b24), beamCount);
    let u = 0;
    let b = 0;
    for (const [index, bay] of bays.entries()) {
      const top = (bay.levels.at(-1) ?? 0) + palletHeight + 0.25;
      const c = Math.cos(bay.yaw);
      const s = Math.sin(bay.yaw);
      place(footprints, index, bay.center[0], bay.center[1], 0.012, bay.yaw, bay.half[0] * 2, bay.half[1] * 2, 0.004);
      for (const [lx, ly] of [[-1, -1], [1, -1], [-1, 1], [1, 1]]) {
        const ox = lx * (bay.half[0] - 0.04);
        const oy = ly * (bay.half[1] - 0.04);
        place(uprights, u++, bay.center[0] + c * ox - s * oy, bay.center[1] + s * ox + c * oy, top / 2, bay.yaw, 0.08, 0.08, top);
      }
      const heights = [...bay.levels.slice(1).map((z) => z - 0.06), top - 0.05];
      for (const z of heights) {
        for (const side of [-1, 1]) {
          const oy = side * (bay.half[1] - 0.04);
          place(beams, b++, bay.center[0] - s * oy, bay.center[1] + c * oy, z, bay.yaw, bay.half[0] * 2, 0.06, 0.1);
        }
      }
    }
    return new THREE.Group().add(footprints, uprights, beams);
  }

  private pillars() {
    const group = new THREE.Group();
    const height = this.world.ceiling_height_m;
    for (const pillar of this.world.pillars) {
      const geometry = pillar.round
        ? new THREE.CylinderGeometry(pillar.size[0] / 2, pillar.size[0] / 2, height, 16).rotateX(Math.PI / 2)
        : new THREE.BoxGeometry(pillar.size[0], pillar.size[1], height);
      const mesh = new THREE.Mesh(geometry, flat(0x55606c));
      mesh.position.set(pillar.center[0], pillar.center[1], height / 2);
      mesh.rotation.z = pillar.yaw;
      group.add(mesh);
    }
    return group;
  }

  private stations() {
    const group = new THREE.Group();
    const marker = (x: number, y: number, yaw: number, w: number, d: number, color: number) => {
      const mesh = new THREE.Mesh(new THREE.PlaneGeometry(w, d), flat(color, 0.55));
      mesh.position.set(x, y, 0.01);
      mesh.rotation.z = yaw;
      group.add(mesh);
    };
    for (const dock of this.world.docks) {
      marker(dock.x, dock.y, dock.yaw, 3.2, 2.6, dock.kind === "inbound" ? 0x2fae6a : 0x3b82f6);
      const door = new THREE.Mesh(new THREE.BoxGeometry(3.0, 0.15, 3.2), flat(dock.kind === "inbound" ? 0x2fae6a : 0x3b82f6));
      door.position.set(dock.x + Math.cos(dock.yaw) * 1.4, dock.y + Math.sin(dock.yaw) * 1.4, 1.6);
      door.rotation.z = dock.yaw + Math.PI / 2;
      group.add(door);
    }
    for (const charger of this.world.chargers) {
      marker(charger.x, charger.y, charger.yaw, 2.6, 1.6, 0x14b8c4);
      const post = new THREE.Mesh(new THREE.BoxGeometry(0.3, 0.3, 1.4), flat(0x14b8c4));
      post.position.set(charger.x, charger.y, 0.7);
      group.add(post);
    }
    for (const bay of this.world.parking) {
      const outline = new THREE.LineLoop(
        new THREE.BufferGeometry().setFromPoints(
          [[-1.6, -0.75], [1.6, -0.75], [1.6, 0.75], [-1.6, 0.75]].map(([x, y]) => {
            const c = Math.cos(bay.yaw);
            const s = Math.sin(bay.yaw);
            return new THREE.Vector3(bay.x + c * x - s * y, bay.y + s * x + c * y, 0.02);
          }),
        ),
        new THREE.LineBasicMaterial({ color: 0x8a94a3 }),
      );
      group.add(outline);
    }
    return group;
  }
}
