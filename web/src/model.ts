import * as THREE from "three";
import { RoundedBoxGeometry } from "three/addons/geometries/RoundedBoxGeometry.js";

// A rigid assembly is a single indexed mesh. Paint is stored on the vertices
// so metal, rubber and enamel parts share the same draw call.
export const paint = new THREE.MeshPhongMaterial({ vertexColors: true, specular: 0x202327, shininess: 28 });
const unitBox = new THREE.BoxGeometry();
const transform = new THREE.Matrix4();
const rotation = new THREE.Quaternion();
const angles = new THREE.Euler();
const dimensions = new THREE.Vector3();
const point = new THREE.Vector3();
const normal = new THREE.Matrix3();
const tint = new THREE.Color();

export class Model {
  private positions: number[] = [];
  private normals: number[] = [];
  private colors: number[] = [];
  private indices: number[] = [];

  private append(g: THREE.BufferGeometry, color: number) {
    const start = this.positions.length / 3;
    const { position, normal: normals } = g.attributes;
    normal.getNormalMatrix(transform);
    tint.setHex(color);
    for (let i = 0; i < position.count; i++) {
      point.fromBufferAttribute(position, i).applyMatrix4(transform);
      this.positions.push(point.x, point.y, point.z);
      point.fromBufferAttribute(normals, i).applyNormalMatrix(normal);
      this.normals.push(point.x, point.y, point.z);
      this.colors.push(tint.r, tint.g, tint.b);
    }
    const index = g.index;
    for (let i = 0; i < (index?.count ?? position.count); i++) {
      this.indices.push(start + (index ? index.getX(i) : i));
    }
  }

  box(color: number, x: number, y: number, z: number, length: number, width: number, height: number,
      rx = 0, ry = 0, rz = 0) {
    transform.compose(point.set(x, y, z), rotation.setFromEuler(angles.set(rx, ry, rz)), dimensions.set(length, width, height));
    this.append(unitBox, color);
  }

  fillet(color: number, x: number, y: number, z: number, length: number, width: number, height: number,
         radius: number, pitch = 0) {
    transform.makeRotationY(pitch).setPosition(x, y, z);
    this.append(new RoundedBoxGeometry(length, width, height, 1, radius), color);
  }

  cylinder(color: number, x: number, y: number, z: number, radius: number, length: number,
           axis: "x" | "y" | "z" = "z", sides = 12) {
    if (axis === "z") transform.makeRotationX(Math.PI / 2);
    else if (axis === "x") transform.makeRotationZ(Math.PI / 2);
    else transform.identity();
    transform.setPosition(x, y, z);
    this.append(new THREE.CylinderGeometry(radius, radius, length, sides), color);
  }

  geometry() {
    const g = new THREE.BufferGeometry();
    g.setAttribute("position", new THREE.Float32BufferAttribute(this.positions, 3));
    g.setAttribute("normal", new THREE.Float32BufferAttribute(this.normals, 3));
    g.setAttribute("color", new THREE.Float32BufferAttribute(this.colors, 3));
    g.setIndex(this.indices);
    return g;
  }
}

export function instances(parent: THREE.Object3D, geometry: THREE.BufferGeometry, count: number,
                          material: THREE.Material = paint, dynamic = false) {
  const mesh = new THREE.InstancedMesh(geometry, material, count);
  mesh.count = 0;
  if (dynamic) {
    mesh.frustumCulled = false;
    mesh.instanceMatrix.setUsage(THREE.DynamicDrawUsage);
  }
  parent.add(mesh);
  return mesh;
}

export function place(mesh: THREE.InstancedMesh, x: number, y: number, z: number, yaw: number,
                      sx = 1, sy = 1, sz = 1) {
  transform.makeRotationZ(yaw).setPosition(x, y, z).scale(dimensions.set(sx, sy, sz));
  mesh.setMatrixAt(mesh.count++, transform);
}

export function upload(mesh: THREE.InstancedMesh) {
  mesh.visible = mesh.count > 0;
  if (!mesh.visible) return;
  mesh.instanceMatrix.clearUpdateRanges();
  mesh.instanceMatrix.addUpdateRange(0, mesh.count * 16);
  mesh.instanceMatrix.needsUpdate = true;
}

export function texture(ctx: CanvasRenderingContext2D) {
  const map = new THREE.CanvasTexture(ctx.canvas);
  map.colorSpace = THREE.SRGBColorSpace;
  map.anisotropy = 4;
  return map;
}

export function surface(w: number, h: number) {
  const canvas = document.createElement("canvas");
  canvas.width = w;
  canvas.height = h;
  return canvas.getContext("2d")!;
}

// Keep one quad per load face even in a fully stocked hub.
// Pack the banding, base, packing seams and shipping label into a single atlas.
export function cargo() {
  const ctx = surface(1024, 512);
  for (const offset of [0, 512]) {
    ctx.save();
    ctx.translate(offset, 0);
    ctx.fillStyle = "#bf905d";
    ctx.fillRect(0, 0, 512, 512);
    const top = offset === 512;
    const rows = top ? 2 : 3;
    const height = top ? 512 : 456;
    for (let i = 0; i < rows; i++) {
      for (let j = 0; j < 2; j++) {
        const y = i * height / rows;
        const fill = ctx.createLinearGradient(0, y, 0, y + height / rows);
        fill.addColorStop(0, "#f1d5a5");
        fill.addColorStop(0.06, "#e1bc87");
        fill.addColorStop(1, "#d5a972");
        ctx.fillStyle = fill;
        ctx.fillRect(j * 256 + 1, y + 2, 253, height / rows - 4);
        ctx.fillStyle = "#efcf9b";
        ctx.fillRect(j * 256 + 111, y, 34, top ? 256 : 28);
      }
    }
    if (!top) {
      ctx.fillStyle = "#795838";
      ctx.fillRect(0, 456, 512, 56);
      ctx.fillStyle = "#302e2a";
      ctx.fillRect(0, 466, 512, 36);
      ctx.fillStyle = "#b68b5c";
      for (const x of [0, 224, 448]) ctx.fillRect(x, 466, 64, 36);
      ctx.fillStyle = "#fff9e9";
      ctx.fillRect(293, 48, 96, 65);
      ctx.fillStyle = "#4b4742";
      for (let x = 303; x < 379; x += 5) ctx.fillRect(x, 80, 1 + x % 4, 22);
      ctx.fillRect(303, 58, 44, 6);
      ctx.fillRect(303, 69, 70, 3);
    }
    ctx.fillStyle = "#495860";
    for (const x of [82, 418]) ctx.fillRect(x, 0, 12, top ? 512 : 466);
    ctx.restore();
  }
  const geometry = new THREE.BoxGeometry();
  // Three's box UVs assume Y-up. Keep the deck at the bottom on all four sides.
  const { uv, position, normal } = geometry.attributes;
  for (let i = 0; i < uv.count; i++) {
    const nx = normal.getX(i), ny = normal.getY(i);
    const x = position.getX(i), y = position.getY(i);
    const top = normal.getZ(i) !== 0;
    const u = top ? x : nx * y - ny * x;
    const v = top ? y : position.getZ(i);
    uv.setXY(i, (top ? 0.75 : 0.25) + u * 0.494, 0.5 + v * 0.994);
  }
  const material = new THREE.MeshLambertMaterial({ map: texture(ctx) });
  return { geometry, material };
}

export type Cargo = ReturnType<typeof cargo>;

// A single atlas keeps unique equipment IDs in one draw, including moving roofs.
export class Labels {
  private readonly position: THREE.BufferAttribute;
  private readonly geometry = new THREE.BufferGeometry();
  constructor(parent: THREE.Object3D, ids: string[], ink: string, dynamic = false) {
    const cols = Math.max(1, Math.ceil(Math.sqrt(ids.length / 2)));
    const rows = Math.max(1, Math.ceil(ids.length / cols));
    const ctx = surface(144 * cols, 64 * rows);
    ctx.font = "bold 42px sans-serif";
    ctx.textAlign = "center";
    ctx.textBaseline = "middle";
    ctx.fillStyle = ink;
    const uv = [], indices = [];
    for (const [i, id] of ids.entries()) {
      const col = i % cols, row = Math.floor(i / cols);
      ctx.fillText(id, col * 144 + 72, row * 64 + 34, 128);
      const u = col / cols, v = 1 - (row + 1) / rows;
      uv.push(u, v, u + 1 / cols, v, u + 1 / cols, v + 1 / rows, u, v + 1 / rows);
      const k = i * 4;
      indices.push(k, k + 1, k + 2, k, k + 2, k + 3);
    }
    this.position = new THREE.BufferAttribute(new Float32Array(ids.length * 12), 3);
    if (dynamic) this.position.setUsage(THREE.DynamicDrawUsage);
    this.geometry.setAttribute("position", this.position);
    this.geometry.setAttribute("uv", new THREE.Float32BufferAttribute(uv, 2));
    this.geometry.setIndex(indices);
    const mesh = new THREE.Mesh(this.geometry, new THREE.MeshBasicMaterial({
      map: texture(ctx), transparent: true, depthWrite: false,
    }));
    mesh.frustumCulled = !dynamic;
    parent.add(mesh);
  }

  set(i: number, x: number, y: number, z: number, yaw: number, width: number, height: number, vertical = false) {
    const c = Math.cos(yaw), s = Math.sin(yaw);
    for (let k = 0; k < 4; k++) {
      const u = (k === 0 || k === 3 ? -0.5 : 0.5) * width;
      const v = (k < 2 ? -0.5 : 0.5) * height;
      this.position.setXYZ(i * 4 + k, x + c * u - (vertical ? 0 : s * v),
        y + s * u + (vertical ? 0 : c * v), z + (vertical ? v : 0));
    }
  }

  upload() { this.position.needsUpdate = true; }
}
