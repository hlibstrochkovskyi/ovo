import * as THREE from "three";
import { GLTFLoader } from "three/addons/loaders/GLTFLoader.js";
import type { Manifest, Vehicle } from "./api";

export const roles = [
  "root",
  "chassis",
  "wheel_fl",
  "wheel_fr",
  "steer_rl",
  "steer_rr",
  "steer_rear",
  "mast_outer",
  "mast_stage_1",
  "mast_stage_2",
  "carriage",
  "forks",
  "fork_heel",
];
const assets = new Map<string, Promise<THREE.Group>>();
async function storage(key: string, files?: File[]): Promise<File[]> {
  const db = await new Promise<IDBDatabase>((resolve, reject) => {
    const open = indexedDB.open("ovo-vehicle-assets", 1);
    open.onupgradeneeded = () => open.result.createObjectStore("models");
    open.onerror = () => reject(open.error);
    open.onsuccess = () => resolve(open.result);
  });
  return new Promise((resolve, reject) => {
    const tx = db.transaction("models", files ? "readwrite" : "readonly");
    const table = tx.objectStore("models");
    const req = files ? table.put(files, key) : table.get(key);
    tx.oncomplete = () => {
      db.close();
      resolve(files ?? req.result);
    };
    tx.onabort = () => {
      db.close();
      reject(tx.error);
    };
  });
}
async function decode(files: File[]) {
  if (!files?.length) throw Error("Model unavailable in this browser. Reattach the local glTF file in Studio.");
  const manager = new THREE.LoadingManager();
  const urls = new Map(files.slice(1).map((f) => [f.name, URL.createObjectURL(f)]));
  manager.setURLModifier((url) => {
    if (url.startsWith("data:") || url.startsWith("blob:")) return url;
    const match = urls.get(decodeURIComponent(url.split("/").at(-1)!));
    if (!match) throw Error("Select the local texture or buffer with your model · " + url);
    return match;
  });
  try {
    const { scene } = await new GLTFLoader(manager).parseAsync(await files[0].arrayBuffer(), "");
    scene.updateMatrixWorld(true);
    let count = 0;
    scene.traverse((n) => {
      if (n instanceof THREE.SkinnedMesh || n instanceof THREE.InstancedMesh)
        throw Error("Use rigid parts for the forklift rig");
      if (n instanceof THREE.Mesh) count++;
    });
    if (!count) throw Error("No mesh found in the default scene");
    return scene;
  } finally {
    urls.forEach((url) => URL.revokeObjectURL(url));
  }
}
export function lookup(key: string) {
  let asset = assets.get(key);
  if (!asset) {
    asset = storage(key).then(decode);
    assets.set(key, asset);
    asset.catch(() => assets.delete(key));
  }
  return asset;
}
export async function attach(files: File[]): Promise<Manifest> {
  const i = files.findIndex((f) => /\.gl(tf|b)$/i.test(f.name));
  if (i < 0) throw Error("Choose a .glb or .gltf file");
  files.unshift(...files.splice(i, 1));
  const scene = await decode(files);
  const bytes = new Blob(files).arrayBuffer();
  const hash = new Uint8Array(await crypto.subtle.digest("SHA-256", await bytes));
  const key = "local/" + Array.from(hash, (n) => n.toString(16).padStart(2, "0")).join("") + "/" + files[0].name;
  await storage(key, files);
  assets.set(key, Promise.resolve(scene));
  const names = nodeNames(scene);
  const rig_nodes = Object.fromEntries(
    roles.map((role) => [role, names.find((n) => n.toLowerCase() === role) ?? null]),
  );
  const manifest: Manifest = {
    glb_path: key,
    scale: 1,
    forward_axis: "pos_x",
    up_axis: "pos_y",
    origin_offset_m: [0, 0, 0],
    rig_nodes,
    measured_chassis_extents_m: null,
  };
  measure(manifest, scene);
  return manifest;
}
export function nodeNames(scene: THREE.Object3D) {
  const names: string[] = [];
  scene.traverse((n) => {
    if (n.name) names.push(n.name);
  });
  return names;
}
function basis(m: Manifest) {
  const axis = (s: string) =>
    new THREE.Vector3().setComponent("xyz".indexOf(s.slice(-1)), s.startsWith("neg") ? -1 : 1);
  const front = axis(m.forward_axis),
    up = axis(m.up_axis);
  if (front.dot(up) !== 0 || m.scale <= 0 || !Number.isFinite(m.scale))
    throw Error("Select perpendicular forward and up axes and a positive scale");
  return new THREE.Matrix4().makeBasis(front, new THREE.Vector3().crossVectors(up, front), up).transpose();
}
function extent(root: THREE.Object3D, orientation: THREE.Matrix4) {
  const bounds = new THREE.Box3();
  const matrix = new THREE.Matrix4();
  const point = new THREE.Vector3();
  root.traverse((n) => {
    if (!(n instanceof THREE.Mesh)) return;
    matrix.multiplyMatrices(orientation, n.matrixWorld);
    const pos = n.geometry.attributes.position;
    for (let i = 0; i < pos.count; i++) bounds.expandByPoint(point.fromBufferAttribute(pos, i).applyMatrix4(matrix));
  });
  return bounds.getSize(new THREE.Vector3());
}
export function measure(m: Manifest, scene: THREE.Group) {
  const orientation = basis(m);
  const chassis = scene.getObjectByName(m.rig_nodes.chassis ?? "\u0000");
  m.measured_chassis_extents_m = chassis ? extent(chassis, orientation).toArray() : null;
}

type Part = { mesh: THREE.InstancedMesh; rest: THREE.Matrix4; role: string; pivot: THREE.Vector3; radius: number };
const transform = new THREE.Matrix4(),
  rotation = new THREE.Matrix4(),
  offset = new THREE.Matrix4();
const origin = new THREE.Vector3();
export async function buildRig(v: Vehicle, count: number) {
  const m = v.asset!;
  const scene = await lookup(m.glb_path);
  const axes = basis(m)
    .scale(new THREE.Vector3().setScalar(m.scale))
    .setPosition(...m.origin_offset_m);
  const bindings = new Map<THREE.Object3D, string>();
  for (const [role, name] of Object.entries(m.rig_nodes))
    if (name) {
      const node = scene.getObjectByName(name);
      if (!node) throw Error("Unknown rig node " + name);
      bindings.set(node, role);
    }
  const root = m.rig_nodes.root ? scene.getObjectByName(m.rig_nodes.root)! : scene;
  const parts: Part[] = [];
  const pivotOf = (n: THREE.Object3D) => new THREE.Vector3().setFromMatrixPosition(n.matrixWorld).applyMatrix4(axes);
  const mast = m.rig_nodes.mast_outer
    ? pivotOf(scene.getObjectByName(m.rig_nodes.mast_outer)!)
    : new THREE.Vector3(v.front_overhang_m, 0, 0);
  root.traverse((n) => {
    if (!(n instanceof THREE.Mesh)) return;
    let bound: THREE.Object3D | null = n;
    while (bound && !bindings.has(bound)) bound = bound.parent;
    const role = bound ? bindings.get(bound)! : "root";
    const mesh = new THREE.InstancedMesh(n.geometry, n.material, count);
    mesh.frustumCulled = false;
    mesh.count = 0;
    mesh.instanceMatrix.setUsage(THREE.DynamicDrawUsage);
    const pivot = bound ? pivotOf(bound) : new THREE.Vector3();
    const radius = bound && role.startsWith("wheel_") ? Math.max(0.01, extent(bound, axes).z / 2) : 1;
    parts.push({ mesh, rest: new THREE.Matrix4().multiplyMatrices(axes, n.matrixWorld), role, pivot, radius });
  });
  if (!parts.length) throw Error("The selected root has no meshes");
  return {
    meshes: parts.map((p) => p.mesh),
    place(base: THREE.Matrix4, steer: number, lift: number, tilt: number, travel: number) {
      const extra = Math.max(0, lift - v.free_lift_height_m);
      for (const { mesh, rest, role, pivot, radius } of parts) {
        transform.copy(base);
        if (role.startsWith("steer_") || role.startsWith("wheel_")) {
          rotation[role.startsWith("steer_") ? "makeRotationZ" : "makeRotationY"](
            role.startsWith("steer_") ? steer : travel / radius,
          );
          rotation.setPosition(pivot).multiply(offset.makeTranslation(-pivot.x, -pivot.y, -pivot.z));
          transform.multiply(rotation);
        } else if (role.startsWith("mast_") || ["fork_heel", "carriage", "forks"].includes(role)) {
          const height =
            role === "mast_outer" ? 0 : role === "mast_stage_1" ? extra / 2 : role === "mast_stage_2" ? extra : lift;
          origin.set(-mast.x, -mast.y, height - mast.z);
          rotation
            .makeRotationY(tilt)
            .setPosition(mast)
            .multiply(offset.makeTranslation(origin.x, origin.y, origin.z));
          transform.multiply(rotation);
        }
        mesh.setMatrixAt(mesh.count++, transform.multiply(rest));
      }
    },
  };
}
