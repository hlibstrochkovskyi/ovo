import * as THREE from "three";
import { OrbitControls } from "three/addons/controls/OrbitControls.js";
import { api, FRAME_BYTES, type World } from "./api";
import { Fleet } from "./fleet";
import { Warehouse } from "./warehouse";
import { cargo, paint } from "./model";
import partnerUrl from "../../models/shared_crossing.json?url";
import dispatcher from "../../models/dispatcher.json?url";
import slotter from "../../models/slotter.json?url";
import html from "./lab.html?raw";
import "./lab.css";

type Model = { name: string; version: number; pilot_stages?: number[]; layers: unknown[] };
type Frame = { tick: number; trucks: number[][]; lidar: number[]; reward: number };
type Trial = {
  frames: Frame[];
  world: World;
  slot: number | null;
  goal: { x: number; y: number; yaw: number };
  partner_goal?: { x: number; y: number } | null;
  episodes: number;
  mean_reward: number;
  mean_steps: number;
  success: number;
  collisions: number;
  timeouts: number;
  outcome: string;
  shield: number;
  dt: number;
};
type Metric = { reward: number; completed_orders: number; late_orders: number; total_energy_wh: number };
type Progress = {
  run?: number;
  state: string;
  last?: string;
  report?: {
    kind?: string;
    best?: number;
    test?: Record<string, Metric>;
    history: Array<{
      version?: number;
      reward?: number;
      checkpoint?: string;
      eval?: Record<
        string,
        { success_rate: number; mean_reward: number; collision_rate: number; timeout_rate: number }
      >;
    }>;
  };
};
const dialog = document.createElement("dialog");
dialog.id = "lab";
dialog.innerHTML = html;
document.body.append(dialog);
const el = (id: string) => document.getElementById(id)!;
const select = (id: string) => el(id) as HTMLSelectElement;
const input = (id: string) => el(id) as HTMLInputElement;
const button = (id: string) => el(id) as HTMLButtonElement;
const message = (text: unknown) => (el("lab-message").textContent = String(text));
const names = [
  "Straight insertion",
  "Angled forks",
  "Right-angle approach",
  "Tight aisle",
  "Empty travel",
  "Loaded travel",
  "Reverse with load",
  "Reverse parking",
  "Yield at crossing",
  "Shared policy · two trucks",
];
names.forEach((s, i) => select("exercise").add(new Option(s, String(i))));
select("exercise").value = "8";
const models = new Map<string, Model | null>();
function register(key: string, title: string, m: Model | null) {
  if (models.has(key)) return;
  models.set(key, m);
  for (const id of ["model-a", "model-b"]) select(id).add(new Option(title, key));
}
const selected = (side: string) => models.get(select("model-" + side).value) ?? null;
function scope() {
  const m = selected("b");
  el("lab-scope").textContent = m
    ? "Training exercises · " + (m.pilot_stages ?? [0, 1, 2, 3]).map((i) => names[i]).join(", ")
    : "Deterministic pilot";
  button("lab-save").disabled = !m;
}
async function request<T>(path: string, body?: object, method = body ? "POST" : "GET"): Promise<T> {
  const response = await fetch("/api/lab/" + path, {
    method,
    headers: { "content-type": "application/json" },
    body: method === "GET" ? undefined : JSON.stringify(body ?? null),
  });
  if (!response.ok) throw Error((await response.text()).slice(0, 320));
  return response.status === 204 ? (undefined as T) : response.json();
}

class Replay {
  readonly scene = new THREE.Scene();
  private fleet: Fleet;
  private warehouse: Warehouse;
  private data: DataView;
  private bits: Uint8Array;
  private lidar = new THREE.LineSegments(
    new THREE.BufferGeometry(),
    new THREE.LineBasicMaterial({ color: 0xe32950, transparent: true, opacity: 0.48, depthTest: false }),
  );
  constructor(
    readonly trial: Trial,
    side: number,
  ) {
    const { world, frames, goal } = trial;
    const c = cargo();
    this.fleet = new Fleet(world, c);
    this.warehouse = new Warehouse(world, c);
    this.data = new DataView(new ArrayBuffer(16 + this.fleet.count * FRAME_BYTES));
    this.bits = new Uint8Array(8 + Math.ceil(world.slots.x.length / 8));
    const light = new THREE.DirectionalLight(0xfff4e3, 1.9);
    light.position.set(-0.49, -0.63, 1);
    const color = side ? 0xc27a0b : 0x007aa5;
    const ring = new THREE.Mesh(new THREE.RingGeometry(0.48, 0.55, 48), new THREE.MeshBasicMaterial({ color }));
    ring.position.set(goal.x, goal.y, 0.08);
    const trace = new THREE.Line(
      new THREE.BufferGeometry().setFromPoints(
        frames.map((f) => new THREE.Vector3(f.trucks[0][0], f.trucks[0][1], 0.07)),
      ),
      new THREE.LineBasicMaterial({ color }),
    );
    if (trial.partner_goal) {
      const destination = ring.clone();
      destination.position.set(trial.partner_goal.x, trial.partner_goal.y, 0.08);
      const path = new THREE.Line(
        new THREE.BufferGeometry().setFromPoints(
          frames.map((f) => new THREE.Vector3(f.trucks[1][0], f.trucks[1][1], 0.07)),
        ),
        new THREE.LineBasicMaterial({ color: 0x136957 }),
      );
      this.scene.add(destination, path);
    }
    this.lidar.geometry.setAttribute("position", new THREE.BufferAttribute(new Float32Array(32 * 6), 3));
    this.lidar.frustumCulled = false;
    this.scene.background = new THREE.Color(0x1b2532);
    this.scene.add(
      light,
      new THREE.HemisphereLight(0xf3f8ff, 0xb9c6d6, 1.94),
      this.warehouse.group,
      this.fleet.group,
      ring,
      trace,
      this.lidar,
    );
  }
  show(tick: number, height: number, side: number) {
    const { frames, slot } = this.trial;
    const f = frames[Math.min(tick, frames.length - 1)];
    for (let i = 0; i < f.trucks.length; i++) {
      const truck = f.trucks[i],
        off = 16 + i * FRAME_BYTES;
      this.data.setUint16(off, i, true);
      this.data.setUint16(off + 2, truck[7], true);
      for (let j = 0; j < 7; j++) this.data.setFloat32(off + 4 + j * 4, truck[j], true);
      this.data.setUint32(off + 36, truck[8] ? 0 : 0xffffffff, true);
    }
    const [x, y, yaw, speed] = f.trucks[0];
    const attr = this.lidar.geometry.getAttribute("position");
    f.lidar.forEach((dist, i) => {
      const angle = yaw + (i * Math.PI) / 16;
      attr.setXYZ(2 * i, x, y, 0.28);
      attr.setXYZ(2 * i + 1, x + dist * Math.cos(angle), y + dist * Math.sin(angle), 0.28);
    });
    attr.needsUpdate = true;
    this.lidar.visible = input("lab-radar").checked;
    if (slot !== null) this.bits[8 + (slot >> 3)] = f.trucks[0][8] ? 0 : 1 << (slot & 7);
    this.warehouse.applyOccupancy(this.bits);
    this.warehouse.updateView(camera);
    const stamp = f.tick * 1000;
    this.fleet.push({ tick: f.tick, count: this.fleet.count, view: this.data }, stamp);
    this.fleet.update(stamp + 1001, camera, true, height);
    el("lab-caption").children[side].textContent =
      (f.tick === frames.length - 1 ? this.trial.outcome + " · " : "") +
      speed.toFixed(2) +
      " m/s · R " +
      f.reward.toFixed(1);
  }
  dispose() {
    this.scene.traverse((n) => {
      if (n instanceof THREE.InstancedMesh) n.dispose();
      if (n instanceof THREE.Mesh || n instanceof THREE.Line) {
        n.geometry.dispose();
        for (const m of Array.isArray(n.material) ? n.material : [n.material]) {
          if (m === paint) continue;
          m.map?.dispose();
          m.dispose();
        }
      }
    });
  }
}
const canvas = el("lab-canvas") as HTMLCanvasElement;
const renderer = new THREE.WebGLRenderer({ canvas, antialias: true });
renderer.setPixelRatio(Math.min(1.5, devicePixelRatio));
renderer.setScissorTest(true);
const camera = new THREE.PerspectiveCamera(42, 1, 0.08, 150);
const controls = new OrbitControls(camera, canvas);
controls.minDistance = 2;
controls.maxDistance = 65;
controls.maxPolarAngle = 1.48;
let views: Replay[] = [];
let playing = false,
  position = 0,
  last = 0,
  raf = 0,
  dirty = true;
const slider = input("lab-tick");
function fit() {
  if (!views.length) return;
  const { frames, goal } = views[0].trial;
  const [x, y] = frames[0].trucks[0];
  const distance = Math.max(
    views[0].trial.world.forklift_archetypes.length > 1 ? 24 : 11,
    Math.hypot(x - goal.x, y - goal.y) * 1.95,
  );
  controls.target.set((x + goal.x) / 2, (y + goal.y) / 2, 0.4);
  camera.position
    .copy(controls.target)
    .add(new THREE.Vector3(0.13, -0.34, 1).normalize().multiplyScalar(distance / Math.min(1, camera.aspect)));
  controls.update();
  dirty = true;
}
function resize() {
  const w = canvas.clientWidth,
    h = canvas.clientHeight;
  if (!w || !h) return;
  renderer.setSize(w, h, false);
  camera.aspect = w / 2 / h;
  camera.updateProjectionMatrix();
  dirty = true;
}
new ResizeObserver(resize).observe(canvas);
controls.addEventListener("change", () => {
  dirty = true;
});
function play(on: boolean) {
  playing = on;
  last = performance.now();
  button("lab-play").textContent = playing ? "Pause" : "Play";
}
function loop(now: number) {
  if (!dialog.open) return;
  raf = requestAnimationFrame(loop);
  if (!views.length) return;
  const dt = views[0].trial.dt;
  if (playing) {
    const was = Math.floor(position);
    position += (Math.max(0, now - last) / 1000 / dt) * Number(select("lab-speed").value);
    last = now;
    if (position >= Number(slider.max)) {
      position = Number(slider.max);
      play(false);
    }
    if (was !== Math.floor(position)) dirty = true;
  }
  if (!dirty) return;
  dirty = false;
  const w = canvas.clientWidth / 2,
    h = canvas.clientHeight;
  const tick = Math.floor(position);
  slider.value = String(tick);
  el("lab-clock").textContent = (tick * dt).toFixed(2) + " s";
  views.forEach((v, i) => {
    v.show(tick, h, i);
    renderer.setViewport(i * w, 0, w, h);
    renderer.setScissor(i * w, 0, w, h);
    renderer.render(v.scene, camera);
  });
}
slider.oninput = () => {
  play(false);
  position = Number(slider.value);
  dirty = true;
};
button("lab-play").onclick = () => {
  if (position >= Number(slider.max)) position = 0;
  play(!playing);
  dirty = true;
};
button("lab-fit").onclick = fit;
input("lab-radar").onchange = () => {
  dirty = true;
};
let requestId = 0;
async function compare() {
  scope();
  const id = ++requestId;
  play(false);
  const settings = {
    stage: Number(select("exercise").value),
    width: input("lab-width").valueAsNumber,
    seed: input("lab-seed").valueAsNumber,
    episodes: input("lab-trials").valueAsNumber,
    shield: input("lab-shield").checked,
  };
  message("Running paired trials…");
  button("compare").disabled = true;
  try {
    const trials = await Promise.all(
      ["a", "b"].map((side) => request<Trial>("evaluate", { ...settings, model: selected(side) })),
    );
    if (id !== requestId) return;
    for (const v of views) v.dispose();
    views = trials.map((t, i) => new Replay(t, i));
    slider.max = String(Math.max(...trials.map((t) => t.frames.length)) - 1);
    position = 0;
    resize();
    fit();
    play(true);
    el("lab-result").innerHTML =
      `<table><thead><tr><th>Pilot</th><th>Success</th><th>Collisions</th><th>Timeouts</th><th>Shield events</th><th>Mean time</th><th>Mean reward</th></tr></thead><tbody>${trials.map((t, i) => `<tr><th>${i ? "B" : "A"}</th><td>${t.success} / ${t.episodes}</td><td>${t.collisions}</td><td>${t.timeouts}</td><td>${t.shield}</td><td>${(t.mean_steps * t.dt).toFixed(2)} s</td><td>${t.mean_reward.toFixed(2)}</td></tr>`).join("")}</tbody></table><small>Replaying trial 1 · ${settings.stage === 9 ? "Both trucks use the selected policy · " : ""}Shared seed ${settings.seed} · Shield ${settings.shield ? "on" : "off"} · ${settings.width} m aisle</small>`;
    message("Drag to orbit · Scroll to zoom · Both views use the same camera and clock");
  } catch (e) {
    if (id === requestId) message(e);
  } finally {
    if (id === requestId) button("compare").disabled = false;
  }
}
button("compare").onclick = compare;
for (const id of ["model-a", "model-b", "exercise", "lab-shield", "lab-width", "lab-seed", "lab-trials"])
  el(id).onchange = compare;
input("lab-import").onchange = async () => {
  const file = input("lab-import").files?.[0];
  if (!file) return;
  try {
    const m = JSON.parse(await file.text()) as Model;
    if (!Array.isArray(m?.layers) || !Number.isInteger(m.version) || (m.pilot_stages && !Array.isArray(m.pilot_stages)))
      throw Error("Invalid pilot checkpoint");
    const id = "local-" + models.size;
    register(id, file.name, m);
    select("model-b").value = id;
    await compare();
  } catch (e) {
    message(e);
  }
  input("lab-import").value = "";
};
button("lab-save").onclick = () => {
  const m = selected("b");
  if (!m) return;
  const link = document.createElement("a");
  link.download = "pilot_v" + m.version + ".json";
  link.href = URL.createObjectURL(new Blob([JSON.stringify(m)], { type: "application/json" }));
  link.click();
  setTimeout(() => URL.revokeObjectURL(link.href), 1000);
};
button("lab-use").onclick = async () => {
  try {
    const status = await api.status();
    if (status.kpi.tick < status.latest_tick)
      throw Error("Return to the latest tick before replacing the session pilot");
    const m = selected("b");
    await api.control(m ? { action: "swap_pilot_neural", model: m } : { action: "swap_pilot_deterministic" });
    message("Pilot B applied to this warehouse session");
  } catch (e) {
    message(e);
  }
};
select("method").onchange = () => {
  const strategy = select("method").value === "macro";
  el("syllabus").hidden = strategy;
  el("train-note").textContent = strategy
    ? "Event simulation · 20 vehicles · 30 min · 720 arrivals/h. Ranks policy pairs on 8 validation seeds, then tests on 16 fresh seeds."
    : "Training runs separately from the warehouse. Select any saved version to replay it.";
};
async function describePolicies() {
  const s = await api.status();
  el("policy-status").textContent = ["Dispatcher", "Slotter"]
    .map((name, i) => name + " · " + ([s.dispatcher, s.slotter][i]?.startsWith("neural") ? "network" : "heuristic"))
    .join(" / ");
}
for (const [role, url] of Object.entries({ dispatcher, slotter })) {
  const source = () =>
    select("policy-source").value === "bundled" ? url : "/api/lab/policy/" + select("policy-source").value + "/" + role;
  button("save-" + role).onclick = () => {
    const a = document.createElement("a");
    a.href = source();
    a.download = role + ".json";
    a.click();
  };
  for (const action of ["reset", "apply"])
    button(action + "-" + role).onclick = async () => {
      try {
        const reset = action === "reset";
        const model = reset ? undefined : await (await fetch(source())).json();
        const status = await api.status();
        if (status.kpi.tick < status.latest_tick)
          throw Error("Return to the latest tick before changing warehouse policies");
        await api.control({ action: "swap_" + role + (reset ? "_heuristic" : "_neural"), model });
        await describePolicies();
        message(role + " · " + (reset ? "Restored heuristic" : "Applied network v" + model.version));
      } catch (e) {
        message(e);
      }
    };
}
function showMetrics(p: Progress) {
  const area = el("train-chart");
  area.replaceChildren();
  const rows = p.report?.history ?? [];
  const chart = (title: string, values: number[], color: string) => {
    if (!values.length || !values.every(Number.isFinite)) return;
    const min = Math.min(...values),
      max = Math.max(...values);
    const points = values.map((v, i) => [
      2 + (244 * i) / Math.max(1, values.length - 1),
      32 - (28 * (v - min)) / (max - min || 1),
    ]);
    const [x, y] = points.at(-1)!;
    const metric = document.createElement("div");
    metric.innerHTML = `<div class="shift-row">${title}<b>${values.at(-1)!.toFixed(2)}</b></div>
      <svg viewBox="0 0 248 36" role="img" aria-label="${title} by version"><path stroke="#354254" d="M0 4H248 M0 32H248"/><polyline fill="none" stroke="${color}" stroke-width="1.5" points="${points.join(" ")}"/><circle fill="${color}" cx="${x}" cy="${y}" r="2"/></svg>`;
    area.append(metric);
  };
  if (p.report?.kind === "macro") {
    chart(
      "Validation reward",
      rows.map((r) => r.reward!),
      "#77d2ff",
    );
    const test = el("policy-test");
    test.replaceChildren();
    if (!p.report.test) return;
    const table = document.createElement("table");
    table.innerHTML =
      "<caption>16 test shifts · mean per shift</caption><thead><tr><th>Policy</th><th>Orders</th><th>Late</th><th>kWh</th></tr></thead>";
    for (const [name, r] of Object.entries(p.report.test)) {
      const row = table.insertRow();
      for (const field of [
        name,
        r.completed_orders.toFixed(1),
        r.late_orders.toFixed(1),
        (r.total_energy_wh / 1000).toFixed(1),
      ])
        row.insertCell().textContent = field;
    }
    test.append(table);
    const note = document.createElement("small");
    note.textContent = "Run " + String(p.run).slice(-5) + " · v" + p.report.best + " · event simulation";
    test.append(note);
  } else {
    const data = rows.filter((v) => v.eval).map((v) => Object.values(v.eval!));
    chart(
      "Mean reward",
      data.map((batch) => batch.reduce((a, b) => a + b.mean_reward, 0) / batch.length),
      "#77d2ff",
    );
    chart(
      "Collisions + timeouts (%)",
      data.map((batch) => (100 * batch.reduce((a, b) => a + b.collision_rate + b.timeout_rate, 0)) / batch.length),
      "#efba66",
    );
  }
}

let refreshTimer = 0;
async function refresh() {
  clearTimeout(refreshTimer);
  try {
    const p = await request<Progress>("training");
    showMetrics(p);
    el("lab-state").textContent = p.state;
    const training = p.state === "training";
    button("stop-train").disabled = !training;
    button("train").disabled = training;
    el("lab-log").textContent =
      p.state === "failed"
        ? (p.last ?? "Training failed")
        : p.run
          ? "Run " + p.run + (p.report?.kind === "macro" ? " · Validation reward" : " · Mean success by version")
          : "No local run yet";
    const list = el("training-progress");
    list.replaceChildren();
    for (const v of p.report?.history ?? []) {
      if (v.reward != null) {
        const key = p.run + "/" + v.version;
        const b = document.createElement("button");
        b.className = "policy-checkpoint";
        b.textContent = "v" + v.version + " · " + v.reward.toFixed(2) + (p.report?.best === v.version ? " · Best" : "");
        b.onclick = () => {
          select("policy-source").value = key;
          el("strategy").scrollIntoView({ block: "nearest" });
          message("Warehouse checkpoint v" + v.version + " selected · Choose a policy to apply");
        };
        const chooser = select("policy-source");
        if (!Array.from(chooser.options).some((o) => o.value === key))
          chooser.add(new Option("Run " + String(p.run).slice(-5) + " · v" + v.version, key));
        list.append(b);
        continue;
      }
      if (!v.eval || !v.checkpoint) continue;
      const stats = Object.entries(v.eval);
      const success = stats.reduce((n, [, r]) => n + r.success_rate, 0) / stats.length;
      const b = document.createElement("button");
      b.title = stats.map(([name, r]) => name + " " + Math.round(r.success_rate * 100) + "%").join(" · ");
      b.innerHTML = `v${v.version}<progress value="${success}" max="1"></progress>${Math.round(success * 100)}%`;
      const id = p.run + "-" + v.version;
      b.onclick = async () => {
        try {
          const m = await request<Model>("checkpoint/" + p.run + "/" + v.version);
          register(id, "Local " + String(p.run).slice(-5) + " · v" + m.version, m);
          select("model-b").value = id;
          await compare();
        } catch (e) {
          message(e);
        }
      };
      list.append(b);
    }
    if (dialog.open && training) refreshTimer = window.setTimeout(refresh, 1200);
  } catch (e) {
    message(e);
  }
}
button("train").onclick = async () => {
  const ppo = select("method").value === "ppo";
  if (ppo && !selected("b")) {
    message("Choose a trained checkpoint for pilot B before using PPO");
    return;
  }
  const options: Record<string, number[]> = {
    single: [Number(select("exercise").value)],
    driving: [4, 5, 6, 7, 8, 9],
    insertion: [0, 1, 2, 3],
    all: names.map((_, i) => i),
  };
  try {
    button("train").disabled = true;
    await request("training", {
      strategy: select("method").value === "macro",
      stages: options[select("syllabus").value],
      rounds: input("rounds").valueAsNumber,
      seed: input("lab-seed").valueAsNumber,
      init: ppo ? selected("b") : null,
    });
    message("Training started · Checkpoints appear after each evaluation");
  } catch (e) {
    message(e);
  }
  await refresh();
};
button("stop-train").onclick = async () => {
  try {
    await request("training", undefined, "DELETE");
    await refresh();
  } catch (e) {
    message(e);
  }
};
button("lab-close").onclick = () => dialog.close();
dialog.onclose = () => {
  clearTimeout(refreshTimer);
  cancelAnimationFrame(raf);
  play(false);
};
export async function openLab() {
  dialog.showModal();
  void describePolicies().catch(message);
  resize();
  dirty = true;
  raf = requestAnimationFrame(loop);
  void refresh();
  if (!models.size) {
    const [motion, pilot] = await Promise.all([request<Model>("motion"), api.shippedPilot() as Promise<Model>]);
    const partner = await (await fetch(partnerUrl)).json();
    register("algorithm", "Algorithm", null);
    register("partner", "Shared crossing · v" + partner.version, partner);
    register("motion", "Maneuvers · v" + motion.version, motion);
    register("insertion", "Fork insertion · v" + pilot.version, pilot);
    select("model-b").value = "motion";
    await compare();
  }
}
