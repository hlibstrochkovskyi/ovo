import * as THREE from "three";
import { MapControls } from "three/addons/controls/MapControls.js";
import { OrbitControls } from "three/addons/controls/OrbitControls.js";
import { api, decodeFrames, runPrefix, type Telemetry } from "./api";
import { Analytics } from "./analysis";
import { Fleet } from "./fleet";
import { initLogoCube } from "./logo";
import { cargo } from "./model";
import { Obstacles } from "./obstacles";
import { Panel } from "./panel";
import { initCustomSelects } from "./select";
import { Warehouse } from "./warehouse";
import "./style.css";

THREE.Object3D.DEFAULT_UP.set(0, 0, 1);
initLogoCube();
initCustomSelects();

if (runPrefix) {
  document.querySelectorAll<HTMLAnchorElement>('a[href^="/api/"]').forEach(a => a.href = runPrefix + a.pathname);
  document.getElementById("return-live")!.hidden = false;
}
const world = await api.world().catch(error => {
  if (runPrefix) {
    document.body.replaceChildren();
    const back = document.createElement("a");
    back.href = "/";
    back.textContent = "Studio run unavailable · Return to Mission Control";
    document.body.append(back);
  }
  throw error;
});
document.getElementById("studio-tab")!.onclick = async () => (await import("./studio")).openStudio();
document.getElementById("lab-tab")!.onclick = async () => (await import("./lab")).openLab();
document.getElementById("sweeps-tab")!.onclick = async () => (await import("./experiments")).openExperiments();
const canvas = document.querySelector<HTMLCanvasElement>("#view")!;
const renderer = new THREE.WebGLRenderer({ canvas, antialias: true, powerPreference: "high-performance" });
renderer.setPixelRatio(Math.min(devicePixelRatio, 1.5));
const scene = new THREE.Scene();
scene.background = new THREE.Color(0x0d0d0f);
scene.add(new THREE.HemisphereLight(0xf3f8ff, 0xb9c6d6, 1.94));
const sun = new THREE.DirectionalLight(0xfff4e3, 1.91);
sun.position.set(-0.49, -0.63, 1);
scene.add(sun);

const cargoModel = cargo();
const warehouse = new Warehouse(world, cargoModel);
const fleet = new Fleet(world, cargoModel);
const obstacles = new Obstacles();
scene.add(warehouse.group, fleet.group, obstacles.group);
let aiming: [number, number] | null = null;
const floor = new THREE.Plane(new THREE.Vector3(0, 0, 1), 0);
const floorHit = new THREE.Vector3();

const [min, max] = world.bounds;
const center = new THREE.Vector3((min[0] + max[0]) / 2, (min[1] + max[1]) / 2, 0);
const extent = Math.max(max[0] - min[0], max[1] - min[1]);

const perspective = new THREE.PerspectiveCamera(38, 1, 0.09, extent * 6);
perspective.position.copy(center).add(new THREE.Vector3(-0.33, -1, 1.11));
const orbit = new OrbitControls(perspective, canvas);
orbit.target.copy(center);
orbit.maxPolarAngle = Math.PI * 0.48;
orbit.minDistance = 1.5;
orbit.maxDistance = extent * 5;
orbit.enableDamping = true;
orbit.zoomToCursor = true;
orbit.screenSpacePanning = false;

const ortho = new THREE.OrthographicCamera(-1, 1, 1, -1, 0.1, 200);
ortho.up.set(0, 1, 0);
ortho.position.set(center.x, center.y, 100);
const map = new MapControls(ortho, canvas);
map.target.set(center.x, center.y, 0);
map.enableRotate = false;
map.zoomToCursor = true;
map.screenSpacePanning = true;
map.enabled = false;

let topDown = false;
const camera = () => (topDown ? ortho : perspective);

const tools = document.getElementById("tools")!;
tools.onclick = () => {
  if (selected !== null && compact.matches) {
    select(null);
    document.body.classList.remove("no-tools");
  } else {
    document.body.classList.toggle("no-tools");
  }
  updateToolsState();
};

const compact = matchMedia("(max-width: 1100px)");
function updateToolsState() {
  const hidden = document.body.classList.contains("no-tools") || (compact.matches && selected !== null);
  tools.setAttribute("aria-expanded", String(!hidden));
}
compact.addEventListener("change", updateToolsState);

const axes = document.querySelectorAll<SVGLineElement>("#axes line");
const names = document.querySelectorAll<SVGTextElement>("#axes text");
const scale = document.getElementById("scale")!;
const direction = new THREE.Vector3();
function updateReference() {
  const view = camera().matrixWorldInverse;
  for (let i = 0; i < 3; i++) {
    direction.set(0, 0, 0).setComponent(i, 1).transformDirection(view);
    axes[i].setAttribute("x2", String(direction.x * 23));
    axes[i].setAttribute("y2", String(-direction.y * 23));
    names[i].setAttribute("x", String(direction.x * 29));
    names[i].setAttribute("y", String(-direction.y * 29));
    names[i].style.display = Math.abs(direction.z) > 0.96 ? "none" : "";
  }
  scale.hidden = !topDown;
  if (topDown) {
    const metres = (ortho.right - ortho.left) / (ortho.zoom * canvas.clientWidth);
    const unit = 10 ** Math.floor(Math.log10(100 * metres));
    const distance = (100 * metres >= 5 * unit ? 5 : 100 * metres >= 2 * unit ? 2 : 1) * unit;
    scale.textContent = Number(distance.toPrecision(3)) + " m";
    scale.style.width = distance / metres + "px";
  }
}

let cameraMoved = true, dirty = true, fitted = true;
let viewportHeight = 1;
function changed() { cameraMoved = true; }
for (const controls of [orbit, map]) {
  controls.addEventListener("change", changed);
  controls.addEventListener("start", () => { fitted = false; });
}

function fit() {
  fitted = true;
  const direction = new THREE.Vector3(-0.27, -1, 1.02).normalize();
  const right = new THREE.Vector3(-direction.y, direction.x, 0).normalize();
  const up = direction.clone().cross(right);
  const tangent = Math.tan(THREE.MathUtils.degToRad(perspective.fov / 2));
  let distance = 0;
  orbit.target.copy(center);
  orbit.target.z = 1.6;
  for (const [x, y] of world.boundary) {
    for (const z of [0, world.ceiling_height_m]) {
      const d = new THREE.Vector3(x, y, z).sub(orbit.target);
      const span = Math.max(Math.abs(d.dot(right)) / perspective.aspect, Math.abs(d.dot(up)));
      distance = Math.max(distance, d.dot(direction) + span * 1.055 / tangent);
    }
  }
  perspective.position.copy(orbit.target).addScaledVector(direction, distance);
  orbit.update();
  map.target.copy(center);
  ortho.position.set(center.x, center.y, 100);
  ortho.zoom = 1;
  ortho.updateProjectionMatrix();
  map.update();
  changed();
}
document.getElementById("fit-view")!.onclick = fit;

function resize() {
  const w = canvas.clientWidth;
  const h = canvas.clientHeight;
  if (!w || !h) return;
  viewportHeight = h;
  renderer.setSize(w, h, false);
  perspective.aspect = w / h;
  perspective.updateProjectionMatrix();
  const half = Math.max(max[1] - min[1], (max[0] - min[0]) * h / w) * 0.522;
  ortho.left = (-half * w) / h;
  ortho.right = (half * w) / h;
  ortho.top = half;
  ortho.bottom = -half;
  ortho.updateProjectionMatrix();
  if (fitted) fit();
  changed();
}
new ResizeObserver(resize).observe(canvas);
resize();

const overlay = new THREE.Group();
scene.add(overlay);
const MAX_ROUTE = 512;
const MAX_RAYS = 64;
function lineGeometry(points: number) {
  const geometry = new THREE.BufferGeometry();
  const attribute = new THREE.BufferAttribute(new Float32Array(points * 3), 3);
  attribute.setUsage(THREE.DynamicDrawUsage);
  geometry.setAttribute("position", attribute);
  geometry.setDrawRange(0, 0);
  return geometry;
}
const routeLine = new THREE.Line(lineGeometry(MAX_ROUTE), new THREE.LineBasicMaterial({ color: 0x007fb8 }));
const lidarLines = new THREE.LineSegments(
  lineGeometry(MAX_RAYS * 2),
  new THREE.LineBasicMaterial({ color: 0xf43f5e, transparent: true, opacity: 0.35 }),
);
routeLine.frustumCulled = false;
lidarLines.frustumCulled = false;
const ring = new THREE.Mesh(
  new THREE.RingGeometry(1.97, 2.04, 64),
  new THREE.MeshBasicMaterial({ color: 0x007fb8, transparent: true, opacity: 0.85 }),
);
overlay.add(routeLine, lidarLines, ring);
overlay.visible = false;

let selected: number | null = null;
let telemetry: Telemetry | null = null;
let showLidar = true;

const analytics = new Analytics(world, scene, () => { dirty = true; }, id => {
  select(id);
  panel.focusAgent();
});
const panel = new Panel(world, {
  select: (id) => select(id),
  toggleView: () => {
    topDown = !topDown;
    orbit.enabled = !topDown;
    map.enabled = topDown;
    changed();
    return topDown;
  },
  toggleLidar: () => {
    showLidar = !showLidar;
    lidarLines.visible = showLidar;
    dirty = true;
    return showLidar;
  },
  focus: function focus() {
    if (selected === null) return;
    if (!fleet.hasFrame) {
      setTimeout(focus, 200);
      return;
    }
    fitted = false;
    const target = fleet.focusOf(selected);
    const distance = Math.max(7.7, target.z * 4.2, 6 / perspective.aspect);
    const offset = new THREE.Vector3(0.52, -1, 0.82).normalize().multiplyScalar(distance);
    orbit.target.copy(target);
    perspective.position.copy(target).add(offset);
    map.target.set(target.x, target.y, 0);
    ortho.position.set(target.x, target.y, 100);
    ortho.zoom = Math.max(1, ortho.top / 7);
    ortho.updateProjectionMatrix();
    changed();
  },
  armObstacle: (size) => {
    dirty = true;
    aiming = size;
    canvas.classList.toggle("aiming", size !== null);
    if (!size) obstacles.aim(null, [1, 1]);
  },
  refreshObstacles: async () => {
    const active = await api.obstacles().catch(() => null);
    if (!active) return;
    if (obstacles.show(active)) dirty = true;
    panel.showObstacles(active);
  },
});

function select(id: number | null) {
  dirty = true;
  selected = id;
  updateToolsState();
  telemetry = null;
  analytics.footprint(null);
  routeLine.geometry.setDrawRange(0, 0);
  lidarLines.geometry.setDrawRange(0, 0);
  overlay.visible = id !== null;
  panel.showAgent(null, id);
}

const raycaster = new THREE.Raycaster();
const pointer = new THREE.Vector2();
let down = { x: 0, y: 0 };
canvas.addEventListener("pointerdown", (e) => (down = { x: e.clientX, y: e.clientY }));
function aimAt(e: PointerEvent) {
  const rect = canvas.getBoundingClientRect();
  pointer.set(((e.clientX - rect.left) / rect.width) * 2 - 1, -((e.clientY - rect.top) / rect.height) * 2 + 1);
  raycaster.setFromCamera(pointer, camera());
  return raycaster.ray.intersectPlane(floor, floorHit);
}
canvas.addEventListener("pointermove", (e) => {
  if (aiming) { obstacles.aim(aimAt(e), aiming); dirty = true; }
});
canvas.addEventListener("pointerup", (e) => {
  if (Math.hypot(e.clientX - down.x, e.clientY - down.y) > 4) return;
  const point = aimAt(e);
  if (aiming) {
    if (point) panel.dropObstacle(point.x, point.y);
    return;
  }
  if (!fleet.hasFrame) return;
  fleet.chassis.computeBoundingSphere();
  const hit = raycaster.intersectObject(fleet.chassis, false)[0];
  select(hit?.instanceId ?? null);
});

function drawTelemetry(t: Telemetry) {
  const f = t.forklift_id * 4;
  const x = fleet.current[f];
  const y = fleet.current[f + 1];

  const route = routeLine.geometry.getAttribute("position") as THREE.BufferAttribute;
  const points = Math.min(MAX_ROUTE - 1, t.route_points.length);
  route.setXYZ(0, x, y, 0.08);
  for (let k = 0; k < points; k++) route.setXYZ(k + 1, t.route_points[k][0], t.route_points[k][1], 0.08);
  route.needsUpdate = true;
  routeLine.geometry.setDrawRange(0, points > 0 ? points + 1 : 0);
  // Ranges belong to the sampled pose, even while the fleet interpolates between frames.
  const z = t.lidar_height_m ?? 0.4;
  const rays = lidarLines.geometry.getAttribute("position") as THREE.BufferAttribute;
  const n = Math.min(MAX_RAYS, t.lidar_ranges.length);
  for (let k = 0; k < n; k++) {
    const a = t.yaw + (k / t.lidar_ranges.length) * Math.PI * 2;
    const r = t.lidar_ranges[k];
    rays.setXYZ(2 * k, t.x, t.y, z);
    rays.setXYZ(2 * k + 1, t.x + Math.cos(a) * r, t.y + Math.sin(a) * r, z);
  }
  rays.needsUpdate = true;
  lidarLines.geometry.setDrawRange(0, 2 * n);
}

function connect() {
  const socket = new WebSocket(`${location.protocol === "https:" ? "wss" : "ws"}://${location.host}${runPrefix}/ws/frames`);
  socket.binaryType = "arraybuffer";
  socket.onmessage = (e) => fleet.push(decodeFrames(e.data as ArrayBuffer), performance.now());
  socket.onopen = () => panel.setConnected(true);
  socket.onclose = () => {
    panel.setConnected(false);
    setTimeout(connect, 1000);
  };
}
connect();

async function poll() {
  try {
    const [status, bits, active] = await Promise.all([api.status(), api.occupancy(), api.obstacles()]);
    panel.showStatus(status);
    analytics.update(status.kpi);
    if (warehouse.applyOccupancy(bits)) dirty = true;
    if (obstacles.show(active)) dirty = true;
    panel.showObstacles(active);
  } catch {
    panel.setOnline(false);
  }
  setTimeout(poll, 1000);
}
poll();

async function pollAgent() {
  if (selected !== null) {
    try {
      const id = selected;
      const t = await api.telemetry(id);
      if (selected === id) {
        if (telemetry?.tick !== t.tick) { dirty = true; analytics.footprint(t); }
        telemetry = t;
        panel.showAgent(t, id);
      }
    } catch {
      telemetry = null;
      lidarLines.geometry.setDrawRange(0, 0);
      dirty = true;
    }
  }
  setTimeout(pollAgent, selected !== null && showLidar ? 50 : 250);
}
pollAgent();

const params = new URLSearchParams(location.search);
if (params.get("view") === "2d") document.getElementById("view-mode")!.click();
const linked = Number(params.get("agent"));
if (params.has("agent") && Number.isInteger(linked) && linked >= 0 && linked < fleet.count) {
  select(linked);
  panel.focusAgent();
}

renderer.setAnimationLoop(() => {
  (topDown ? map : orbit).update();
  if (cameraMoved) {
    warehouse.updateView(camera());
    updateReference();
  }
  if (!fleet.update(performance.now(), camera(), cameraMoved, viewportHeight) && !cameraMoved && !dirty) return;
  cameraMoved = dirty = false;
  if (selected !== null) {
    const f = selected * 4;
    ring.position.set(fleet.current[f], fleet.current[f + 1], 0.03);
    if (telemetry) drawTelemetry(telemetry);
  }
  renderer.render(scene, camera());
});
