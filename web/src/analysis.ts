import * as THREE from "three";
import { request, type Kpi, type Telemetry, type Times, type Vec2, type World } from "./api";

type Agent = Times & {
  id: number;
  xy: Vec2;
  route: Vec2[];
  confirmed: number;
  waiting_group: number | null;
  locked: number[];
};
type Cell = Record<"moving" | "idle" | "waiting" | "shield", number>;
interface Analysis {
  tick: number;
  dt: number;
  cell_m: number;
  cells: [number, number, Cell][];
  picks: [number, number][];
  agents: Agent[];
  zones: { name: string; slots: number; occupied: number; picks: number }[];
  closed: [Vec2, Vec2][];
  battery_bins: number[];
  cycle_bins: number[];
  cycle_p95_s: number | null;
  history: Kpi[];
}

const el = (id: string) => document.getElementById(id)!;
const select = (id: string) => el(id) as HTMLSelectElement;
const fmt = (n: number) => n.toLocaleString("en", { maximumFractionDigits: 1 });
const time = (s: number) => (s >= 3600 ? fmt(s / 3600) + " h" : s >= 60 ? fmt(s / 60) + " min" : fmt(s) + " s");
const palette = ["#233580", "#1266af", "#139bba", "#39cbaa", "#b4e56a", "#ffe34a", "#ff9146", "#ef3936"];
const scale = palette.map((c) => new THREE.Color(c));
const lineColor = { plan: 0x24649b, reserved: 0x008170, blocked: 0xf04434, body: 0x142737, arc: 0xea7528 };
const row = (a: string, b: string) => `<div class="shift-row"><span>${a}</span><b>${b}</b></div>`;

class Lines extends THREE.LineSegments<THREE.BufferGeometry, THREE.LineBasicMaterial> {
  private used = 0;
  private coords = new Float32Array(0);
  private shades = new Float32Array(0);
  private tint = new THREE.Color();

  constructor() {
    super(
      new THREE.BufferGeometry(),
      new THREE.LineBasicMaterial({ vertexColors: true, depthTest: false, depthWrite: false, transparent: true }),
    );
    this.frustumCulled = false;
    this.renderOrder = 20;
  }
  begin(size: number) {
    this.used = 0;
    if (this.coords.length >= size * 6) return;
    this.geometry.dispose();
    this.geometry = new THREE.BufferGeometry();
    this.coords = new Float32Array(size * 12);
    this.shades = new Float32Array(this.coords.length);
    this.geometry.setAttribute("position", new THREE.BufferAttribute(this.coords, 3));
    this.geometry.setAttribute("color", new THREE.BufferAttribute(this.shades, 3));
  }
  segment(a: Vec2, b: Vec2, color: number) {
    this.tint.setHex(color);
    for (const p of [a, b]) {
      this.coords[this.used] = p[0];
      this.coords[this.used + 1] = p[1];
      this.coords[this.used + 2] = 0.1;
      this.tint.toArray(this.shades, this.used);
      this.used += 3;
    }
  }
  end() {
    this.geometry.setDrawRange(0, this.used / 3);
    for (const attr of Object.values(this.geometry.attributes)) attr.needsUpdate = true;
  }
}

export class Analytics {
  private lines = new Lines();
  private outline = new Lines();
  private heat?: THREE.InstancedMesh;
  private plane = new THREE.PlaneGeometry(1, 1);
  private material = new THREE.MeshBasicMaterial({
    transparent: true,
    opacity: 0.79,
    depthTest: false,
    depthWrite: false,
  });
  private data?: Analysis;
  private pending = false;
  private open = false;
  private sweep = el("sweep") as HTMLInputElement;
  private group = new THREE.Group();

  constructor(
    private world: World,
    scene: THREE.Scene,
    private invalidate: () => void,
    inspect: (id: number) => void,
  ) {
    scene.add(this.group);
    this.group.add(this.lines, this.outline);
    this.group.visible = false;
    el("analysis-tab").onclick = () => this.toggle(true);
    el("operations-tab").onclick = () => this.toggle(false);
    select("series").onchange = () => this.chart();
    select("layer").onchange = () => this.paint();
    this.sweep.onchange = () => {
      this.outline.visible = this.sweep.checked;
      this.invalidate();
    };
    el("blockers").onclick = (e) => {
      const button = (e.target as HTMLElement).closest("button");
      if (button) inspect(Number(button.value));
    };
  }

  private toggle(active: boolean) {
    this.open = active;
    this.group.visible = active;
    el("analysis").hidden = !active;
    el("operations").hidden = active;
    el("operations-tab").setAttribute("aria-pressed", String(!active));
    el("analysis-tab").setAttribute("aria-pressed", String(active));
    el("workspace-tabs").parentElement!.scrollTop = 0;
    if (active) void this.refresh();
    this.invalidate();
  }

  update(kpi: Kpi) {
    el("workspace-tabs").hidden = kpi.traffic_wait_s == null;
    if (this.open && kpi.tick !== this.data?.tick) void this.refresh();
  }

  footprint(t: Telemetry | null) {
    const boxes = t?.sweep ?? [];
    this.outline.begin(boxes.length * 4);
    boxes.forEach((box, i) =>
      box.forEach((p, j) => this.outline.segment(p, box[(j + 1) % 4], i < 2 ? lineColor.body : lineColor.arc)),
    );
    this.outline.end();
  }

  private async refresh() {
    if (this.pending) return;
    this.pending = true;
    try {
      const res = await request("/api/sim/analysis");
      if (!res.ok) throw new Error();
      const d: Analysis = await res.json();
      this.data = d;
      el("sample").textContent = "Tick " + d.tick;
      this.paint();
      this.chart();
      const k = d.history.at(-1)!;
      el("traffic-totals").innerHTML =
        row("Fleet wait · total", time(k.traffic_wait_s)) +
        row("Longest wait", time(k.longest_wait_s)) +
        row("Yields / revoked routes", k.reservations_yielded + " / " + k.routes_revoked) +
        row("Charging · total", time(k.charging_s)) +
        row("Order cycle · P95", d.cycle_p95_s == null ? "—" : time(d.cycle_p95_s)) +
        row("Energy / transfer", fmt(k.energy_per_transfer_wh) + " Wh");
      const queue = d.agents.filter((a) => a.cause).sort((a, b) => b.current_wait_ticks - a.current_wait_ticks);
      el("blockers").innerHTML =
        queue
          .slice(0, 6)
          .map((a) => {
            const cause = a.cause!.replaceAll("_", " ");
            const by = a.blocker == null ? "" : ` → #${a.blocker}`;
            const resource = a.waiting_group == null ? "" : ` · group ${a.waiting_group}`;
            return `<button value="${a.id}" class="shift-row"><span>#${a.id}${by} · ${cause}${resource}</span><b>${time(a.current_wait_ticks * d.dt)}</b></button>`;
          })
          .join("") || "No trucks waiting";
      bars("cycle-dist", d.cycle_bins, ["0–1", "1–2", "2–3", "3–5", "5–10", "10–15", "15+"]);
      bars(
        "battery-dist",
        d.battery_bins,
        d.battery_bins.map((_, i) => String(i * 10)),
      );
      const zones = el("zone-stats");
      zones.replaceChildren();
      for (const zone of d.zones) {
        const div = document.createElement("div");
        div.className = "shift-row";
        const name = document.createElement("span");
        name.textContent = zone.name;
        div.append(name, `${zone.occupied} / ${zone.slots} · ${zone.picks} picks`);
        zones.append(div);
      }
    } catch {
      el("sample").textContent = "Sample unavailable";
      this.data = undefined;
    } finally {
      this.pending = false;
    }
  }

  private chart() {
    if (!this.data) return;
    const series = select("series").value as keyof Kpi;
    const data = this.data.history;
    const last = data.at(-1)!;
    const max = data.reduce((m, k) => Math.max(m, k[series]), 0);
    const points = data
      .map(
        (k) =>
          `${((k.tick / Math.max(1, last.tick)) * 288).toFixed(2)},${(78 - (72 * k[series]) / (max || 1)).toFixed(2)}`,
      )
      .join(" ");
    el("trend").innerHTML = `<div class="shift-row"><span>Peak ${fmt(max)}</span><b>Now ${fmt(last[series])}</b></div>
      <svg viewBox="0 0 288 80" role="img" aria-label="Session history"><path stroke="#354254" d="M0 6H288 M0 42H288 M0 78H288"/>
      <polygon points="0,78 ${points} 288,78" fill="#50bfea22"/><polyline points="${points}" fill="none" stroke="#77d2ff" stroke-width="1.7" stroke-linejoin="round"/></svg>
      <div class="shift-row"><span>0 s</span><span>${data.length} samples</span><span>${time(last.sim_time_s)}</span></div>`;
  }

  private paint() {
    const d = this.data;
    if (!d) return;
    this.invalidate();
    const mode = select("layer").value as keyof Cell | "route" | "picks" | "none";
    const key = el("layer-key");
    key.replaceChildren();
    this.lines.visible = mode === "route";
    if (this.heat) this.heat.visible = false;
    if (mode === "none") return;
    if (mode === "route") {
      this.lines.begin(d.agents.reduce((n, a) => n + a.route.length + 1, d.closed.length));
      for (const a of d.agents) {
        let start = a.xy;
        a.route.forEach((end, i) => {
          this.lines.segment(start, end, i < a.confirmed ? lineColor.reserved : lineColor.plan);
          start = end;
        });
      }
      for (const [a, b] of d.closed) this.lines.segment(a, b, lineColor.blocked);
      for (const a of d.agents)
        if (a.blocker != null) this.lines.segment(a.xy, d.agents[a.blocker].xy, lineColor.blocked);
      this.lines.end();
      key.innerHTML =
        '<i class="confirmed"></i>Reserved <i class="planned"></i>Plan <i class="denied"></i>Wait / closed';
      return;
    }
    const cells: [number, number, number][] = [];
    if (mode === "picks") {
      const sums = new Map<string, [number, number, number]>();
      const slots = this.world.slots;
      for (const [index, count] of d.picks) {
        const x = slots.x[index],
          y = slots.y[index],
          id = x + "," + y;
        const entry = sums.get(id);
        if (entry) entry[2] += count;
        else sums.set(id, [x, y, count]);
      }
      cells.push(...sums.values());
    } else {
      for (const [x, y, t] of d.cells)
        if (t[mode]) cells.push([(x + 0.5) * d.cell_m, (y + 0.5) * d.cell_m, t[mode] * (mode === "shield" ? 1 : d.dt)]);
    }
    if (!cells.length) {
      key.textContent = "No activity recorded";
      return;
    }
    if (!this.heat || this.heat.instanceMatrix.count < cells.length) {
      if (this.heat) {
        this.group.remove(this.heat);
        this.heat.dispose();
      }
      this.heat = new THREE.InstancedMesh(this.plane, this.material, Math.max(512, cells.length * 2));
      this.heat.frustumCulled = false;
      this.heat.renderOrder = 15;
      this.group.add(this.heat);
    }
    this.heat.visible = true;
    this.heat.count = cells.length;
    const size = mode === "picks" ? 1.1 : d.cell_m;
    const peak = cells.reduce((m, c) => Math.max(m, c[2]), 0);
    const matrix = new THREE.Matrix4().makeScale(size * 0.98, size * 0.98, 1);
    const tint = new THREE.Color();
    cells.forEach(([x, y, value], i) => {
      const n = Math.sqrt(value / peak) * (scale.length - 1);
      const k = Math.min(Math.floor(n), scale.length - 2);
      this.heat!.setMatrixAt(i, matrix.setPosition(x, y, 0.12));
      this.heat!.setColorAt(i, tint.copy(scale[k]).lerp(scale[k + 1], n - k));
    });
    this.heat.instanceMatrix.needsUpdate = true;
    this.heat.instanceColor!.needsUpdate = true;
    const count = mode === "picks" || mode === "shield";
    key.innerHTML = `0 <span style="background:linear-gradient(90deg,${palette.join(",")})"></span> ${count ? fmt(peak) : time(peak)} · √ scale · ${mode === "picks" ? "all levels" : size + " m cells"}`;
  }
}

function bars(id: string, values: number[], labels: string[]) {
  const max = Math.max(1, ...values);
  el(id).innerHTML = values
    .map((n, i) => `<div><b>${n}</b><i style="height:${(n / max) * 38}px"></i>${labels[i]}</div>`)
    .join("");
}
