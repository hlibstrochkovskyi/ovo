import * as THREE from "three";
import type { Obstacle } from "./api";
import { instances, Model, place, upload } from "./model";

const HEIGHT = 0.6;

// The simulation supplies a rectangular exclusion footprint, not an object type.
// Keep the full boundary visible under the raised hazard markings.
function barrier() {
  const m = new Model();
  m.box(0x394550, 0, 0, 0.052, 1, 1, 0.104);
  m.box(0xe69d27, 0, 0, 0.294, 0.944, 0.944, 0.394);
  m.box(0x222d37, 0, 0, 0.515, 0.961, 0.961, 0.05);
  m.box(0xffc143, 0, 0, 0.565, 0.922, 0.922, 0.05);
  for (let i = -2; i <= 2; i++) {
    m.box(0x272d31, i * 0.159, 0, 0.595, 0.077, 0.846, 0.01, 0, 0, -0.216);
  }
  for (const side of [-1, 1]) {
    m.box(0x343b40, side * 0.474, 0, 0.298, 0.01, 0.94, 0.105);
    m.box(0x343b40, 0, side * 0.474, 0.298, 0.94, 0.01, 0.105);
  }
  return m.geometry();
}

export class Obstacles {
  readonly group = new THREE.Group();
  readonly ghost: THREE.Mesh;
  private readonly barriers = instances(this.group, barrier(), 64, undefined, true);
  private signature = "";

  constructor() {
    this.ghost = new THREE.Mesh(new THREE.BoxGeometry(),
      new THREE.MeshBasicMaterial({ color: 0xe29819, transparent: true, opacity: 0.55, depthWrite: false }));
    this.ghost.visible = false;
    this.group.add(this.ghost);
  }

  show(list: Obstacle[]) {
    const signature = list.map((o) => `${o.id}:${o.center}:${o.size}:${o.yaw}`).join("|");
    if (signature === this.signature) return false;
    this.signature = signature;
    this.barriers.count = 0;
    for (const o of list) place(this.barriers, ...o.center, 0, o.yaw, ...o.size);
    upload(this.barriers);
    return true;
  }

  aim(point: THREE.Vector3 | null, size: [number, number]) {
    this.ghost.visible = point !== null;
    if (!point) return;
    this.ghost.scale.set(size[0], size[1], HEIGHT);
    this.ghost.position.set(point.x, point.y, HEIGHT / 2);
  }
}
