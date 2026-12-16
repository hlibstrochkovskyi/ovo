import * as THREE from "three";
import type { Obstacle } from "./api";

const HEIGHT = 0.6;

function hazardTexture() {
  const canvas = document.createElement("canvas");
  canvas.width = canvas.height = 64;
  const ctx = canvas.getContext("2d")!;
  ctx.fillStyle = "#f5b301";
  ctx.fillRect(0, 0, 64, 64);
  ctx.fillStyle = "#1b1d21";
  for (let x = -64; x < 128; x += 32) {
    ctx.beginPath();
    ctx.moveTo(x, 64);
    ctx.lineTo(x + 16, 64);
    ctx.lineTo(x + 80, 0);
    ctx.lineTo(x + 64, 0);
    ctx.fill();
  }
  const texture = new THREE.CanvasTexture(canvas);
  texture.wrapS = texture.wrapT = THREE.RepeatWrapping;
  texture.colorSpace = THREE.SRGBColorSpace;
  return texture;
}

export class Obstacles {
  readonly group = new THREE.Group();
  readonly ghost: THREE.Mesh;
  private readonly texture = hazardTexture();
  private readonly geometry = new THREE.BoxGeometry(1, 1, 1);
  private signature = "";

  constructor() {
    this.ghost = new THREE.Mesh(
      this.geometry,
      new THREE.MeshBasicMaterial({ color: 0xffb020, transparent: true, opacity: 0.35, depthWrite: false }),
    );
    this.ghost.visible = false;
    this.group.add(this.ghost);
  }

  show(list: Obstacle[]) {
    const signature = list.map((o) => `${o.id}:${o.center}:${o.size}:${o.yaw}`).join("|");
    if (signature === this.signature) return;
    this.signature = signature;
    for (const child of [...this.group.children]) {
      if (child === this.ghost) continue;
      this.group.remove(child);
      const material = (child as THREE.Mesh).material as THREE.MeshLambertMaterial;
      material.map?.dispose();
      material.dispose();
    }
    for (const o of list) {
      const material = this.texture.clone();
      material.repeat.set(Math.max(1, o.size[0]), 1);
      material.needsUpdate = true;
      const mesh = new THREE.Mesh(this.geometry, new THREE.MeshLambertMaterial({ map: material }));
      mesh.scale.set(o.size[0], o.size[1], HEIGHT);
      mesh.position.set(o.center[0], o.center[1], HEIGHT / 2);
      mesh.rotation.z = o.yaw;
      this.group.add(mesh);
    }
  }

  aim(point: THREE.Vector3 | null, size: [number, number]) {
    this.ghost.visible = point !== null;
    if (!point) return;
    this.ghost.scale.set(size[0], size[1], HEIGHT);
    this.ghost.position.set(point.x, point.y, HEIGHT / 2);
  }
}
