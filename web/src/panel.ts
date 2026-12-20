import { api, type Obstacle, type Status, type Telemetry, type Trace, type World } from "./api";
import { ShiftControls } from "./shift";
import { FLAGS } from "./fleet";

const REASONS: Record<number, string> = {
  100: "Shield: static clearance",
  101: "Maintaining clearance",
  102: "Shield: counterweight swing",
  103: "Invalid control",
  104: "Shield: rack contact",
  200: "Collision with structure",
  201: "Collision with upright",
  202: "Collision with neighbor pallet",
  203: "Collision with forklift",
  204: "Overhead beam contact",
  205: "Dock alignment error",
  206: "Simulated fault started",
  207: "Forklift repaired",
  300: "Pallet picked",
  301: "Pallet placed",
  400: "Waiting for corridor lock",
  401: "Route revoked",
  402: "Reservation yielded",
  403: "Local recovery · Hybrid A*",
  500: "Task assigned",
  501: "Slot selected",
  502: "Charger assigned",
  503: "Re-slotted around a closure",
  504: "Job released: pickup cut off",
  505: "Job handed off: long breakdown",
  506: "Trip cancelled: charger or parking cut off",
  208: "Collision with obstacle",
};

const PILOTS: Record<string, string> = {
  deterministic_rear_steer_pilot: "Algorithm",
  neural_mlp_pilot: "RL network",
};

const SPEEDS = [1, 2, 4, 8, 16, 32, 64];

function el<T extends HTMLElement = HTMLElement>(id: string) {
  return document.getElementById(id) as T;
}

function escape(text: string) {
  return text.replace(/[&<>"']/g, (c) => `&#${c.charCodeAt(0)};`);
}

function words(value: string) {
  return value.replace(/_/g, " ").replace(/([a-z])([A-Z])/g, "$1 $2").toLowerCase();
}

function clock(seconds: number) {
  const s = Math.floor(seconds);
  return `${String(Math.floor(s / 3600)).padStart(2, "0")}:${String(Math.floor(s / 60) % 60).padStart(2, "0")}:${String(s % 60).padStart(2, "0")}`;
}

function activityChart(t: Telemetry) {
  if (!t.activity?.length || !t.tick) return "";
  const names = ["Travel", "Handling", "Waiting", "Charge", "Fault", "Idle"];
  const colors = ["#5fc2f2", "#58ddad", "#e7ae54", "#b39bff", "#ff726d", "#49596a"];
  const totals = names.map(() => 0);
  const dt = t.tick_seconds ?? 0.05;
  let tick = 0;
  const bars = t.activity.map((times) => {
    const duration = times.reduce((a, b) => a + b, 0);
    const start = tick;
    tick += duration;
    let y = 0;
    const rects = times.map((n, i) => {
      if (!n) return "";
      totals[i] += n;
      const height = 32 * n / duration;
      y += height;
      return `<rect x="${300 * start / t.tick}" y="${32 - y}" width="${300 * duration / t.tick}" height="${height}" fill="${colors[i]}"/>`;
    }).join("");
    const label = times.map((n, i) => n ? names[i] + " " + (n * dt).toFixed(1) + " s" : "").filter(Boolean);
    return `<g><title>${clock(start * dt)} – ${clock(tick * dt)} · ${label.join(" · ")}</title>${rects}</g>`;
  }).join("");
  const key = totals.map((n, i) => n ? `<span><i style="background:${colors[i]}"></i>${names[i]} ${(100 * n / tick).toFixed(1)}%</span>` : "").join("");
  return `<h4>Activity · 0 to ${clock(tick * dt)}</h4><svg class="activity" viewBox="0 0 300 32" role="img" aria-label="Time spent by activity">${bars}</svg><div class="activity-key">${key}</div>`;
}

function traceRow(t: Trace, hasBlockerIds: boolean) {
  const name = REASONS[t.reason_code] ?? `${words(t.layer)} ${t.reason_code}`;
  const other = t.reason_code === 101 && hasBlockerIds ? ` from forklift #${t.chosen_id}`
    : t.reason_code === 203 ? ` #${t.chosen_id}` : "";
  const candidates = t.candidates
    .slice(0, t.candidate_count)
    .map((c) => {
      const detail = t.layer === "WmsSlotting"
        ? `${c.factor_a.toFixed(1)} m to outbound · height ${c.factor_b.toFixed(1)} m`
        : `${c.factor_a.toFixed(1)} m away · urgency ${c.factor_b.toFixed(2)}`;
      return `<span title="${detail}">#${c.label_id} ${c.score.toFixed(2)}</span>`;
    })
    .join("");
  return `<li class="sev-${t.severity.toLowerCase()}"><b>${t.tick}</b><span>${escape(name + other)}</span>${candidates ? `<div class="cands">${candidates}</div>` : ""}</li>`;
}

export interface PanelActions {
  select: (id: number | null) => void;
  toggleView: () => boolean;
  toggleLidar: () => boolean;
  focus: () => void;
  armObstacle: (size: [number, number] | null) => void;
  refreshObstacles: () => void;
}

const OBSTACLE_SIZES: Record<string, [number, number]> = {
  box: [1.2, 1.0],
  spill: [2.4, 1.6],
  cleaning: [4.0, 2.4],
};

export class Panel {
  private status: Status | null = null;
  private seeking = false;
  private socketUp = false;
  private httpUp = false;
  private nextCommand = Date.now() % 1_000_000_000;

  private armed = false;
  private dockRefresh = 0;
  private readonly shifts: ShiftControls;

  constructor(private readonly world: World, private readonly actions: PanelActions) {
    this.shifts = new ShiftControls(world, status => this.showStatus(status), message => this.toast(message));
    el("obstacle-drop").onclick = () => this.arm(!this.armed);
    el<HTMLSelectElement>("obstacle-size").onchange = () => this.armed && this.arm(true);
    addEventListener("keydown", (e) => {
      if (e.key === "Escape") {
        this.arm(false);
        return;
      }
      const target = e.target as HTMLElement | null;
      if (
        e.metaKey || e.ctrlKey || e.altKey ||
        target?.closest("input, textarea, select, button, dialog")
      ) return;
      if (e.code === "Space") {
        e.preventDefault();
        this.control({ action: this.status?.running ? "pause" : "resume" });
      } else if (e.key === "." && this.status && !this.status.running) {
        e.preventDefault();
        this.control({ action: "step", ticks: Math.max(1, Math.round(1 / this.tickSeconds())) });
      }
    });
    el("world-name").textContent = world.name;
    const count = world.forklift_archetypes.length;
    el("fleet-size").textContent = `${count} units · ${world.slots.x.length} slots`;
    const speed = el<HTMLSelectElement>("speed");
    speed.innerHTML = SPEEDS.map((s) => `<option value="${s}">${s}×</option>`).join("");
    el("play").onclick = () => this.control({ action: this.status?.running ? "pause" : "resume" });
    speed.onchange = () => this.control({ action: "speed", ticks_per_step: Number(speed.value) });
    const timeline = el<HTMLInputElement>("timeline");
    const setFill = (val: number, max: number) => {
      const pct = max > 0 ? Math.max(0, Math.min(100, (100 * val) / max)) : 0;
      timeline.style.setProperty("--pct", `${pct.toFixed(2)}%`);
    };
    const seekTo = async (target: number) => {
      const current = this.status?.kpi.tick ?? 0;
      const replay = target < current ? target : target - current;
      if (replay < 4000 || confirm(`Replaying ${replay} ticks holds the simulation for a while. Continue?`)) {
        return await this.control({ action: "seek", tick: target });
      }
      return false;
    };
    timeline.oninput = () => {
      this.seeking = true;
      const val = Number(timeline.value);
      const max = Number(timeline.max) || 1;
      setFill(val, max);
      el("clock").textContent = clock(val * this.tickSeconds());
      el("clock").title = `Tick ${val.toLocaleString()}`;
      if (this.status) {
        const total = el("timeline-total");
        total.hidden = val >= this.status.latest_tick;
        total.textContent = `/ ${clock(this.status.latest_tick * this.tickSeconds())}`;
      }
    };
    timeline.onchange = async () => {
      const ok = await seekTo(Number(timeline.value));
      this.seeking = false;
      if (!ok && this.status) this.showStatus(this.status);
    };
    timeline.onpointerup = () => {
      if (Number(timeline.value) === this.status?.kpi.tick) this.seeking = false;
    };
    el("jump-live").onclick = async () => {
      if (!this.status || this.status.kpi.tick >= this.status.latest_tick) return;
      await seekTo(this.status.latest_tick);
    };
    el("view-mode").onclick = () => (el("view-mode").textContent = actions.toggleView() ? "3D" : "2D");
    el("pilot-algorithm").onclick = () => this.control({ action: "swap_pilot_deterministic" });
    el("pilot-rl").onclick = async () => {
      try {
        await this.control({ action: "swap_pilot_neural", model: await api.shippedModel("warehouse") });
      } catch (error) {
        this.toast(`Pilot unavailable: ${error instanceof Error ? error.message : error}`);
      }
    };
    el("pilot-maneuver").onclick = async () => {
      try {
        await this.control({ action: "swap_pilot_neural", model: await api.shippedModel("maneuver") });
      } catch (error) {
        this.toast(`Pilot unavailable: ${error instanceof Error ? error.message : error}`);
      }
    };
    let switchingAi = false;
    const confirmBranch = () =>
      !this.status ||
      this.status.kpi.tick >= this.status.latest_tick ||
      window.confirm("Changing AI policy while rewound discards the recorded future. Continue?");
    const runSequence = async (steps: object[], errLabel: string) => {
      if (switchingAi || !confirmBranch()) return;
      switchingAi = true;
      try {
        for (const body of steps) {
          if (!(await this.control(body))) return;
        }
      } catch (error) {
        this.toast(`${errLabel}: ${error instanceof Error ? error.message : error}`);
      } finally {
        switchingAi = false;
      }
    };
    el("ai-heuristic").onclick = () =>
      runSequence(
        [
          { action: "swap_dispatcher_heuristic" },
          { action: "swap_slotter_heuristic" },
          { action: "swap_router_heuristic" },
          { action: "swap_pilot_deterministic" },
        ],
        "Heuristic swap failed",
      );
    el("ai-router").onclick = async () => {
      if (switchingAi || !confirmBranch()) return;
      switchingAi = true;
      try {
        const model = await api.shippedModel("router");
        await this.control({ action: "swap_router_neural", model });
      } catch (error) {
        this.toast(`Router unavailable: ${error instanceof Error ? error.message : error}`);
      } finally {
        switchingAi = false;
      }
    };
    el("ai-stack").onclick = async () => {
      if (switchingAi || !confirmBranch()) return;
      switchingAi = true;
      try {
        const [disp, slot, rtr, plt] = await Promise.all([
          api.shippedModel("dispatcher"),
          api.shippedModel("slotter"),
          api.shippedModel("router"),
          api.shippedModel("warehouse"),
        ]);
        for (const body of [
          { action: "swap_dispatcher_neural", model: disp },
          { action: "swap_slotter_neural", model: slot },
          { action: "swap_router_neural", model: rtr },
          { action: "swap_pilot_neural", model: plt },
        ]) {
          if (!(await this.control(body))) return;
        }
      } catch (error) {
        this.toast(`AI stack unavailable: ${error instanceof Error ? error.message : error}`);
      } finally {
        switchingAi = false;
      }
    };
    el<HTMLInputElement>("pilot-file").onchange = async (e) => {
      const input = e.target as HTMLInputElement;
      const file = input.files?.[0];
      input.value = "";
      if (!file) return;
      let model: unknown;
      try {
        model = JSON.parse(await file.text());
      } catch {
        return this.toast(`${file.name} is not JSON`);
      }
      if (await this.control({ action: "swap_pilot_neural", model })) this.toast(`Loaded ${file.name}`);
    };
    el("shield").onclick = () => this.control({ action: "set_shield", enabled: !this.status?.shield_enabled });
    for (const n of [6, 24]) el(`inbound-${n}`).onclick = () => this.inbound(n);
    el("dock-details").ontoggle = () => this.refreshDocks();
    el("find").onsubmit = (e) => {
      e.preventDefault();
      const value = el<HTMLInputElement>("find-id").value.trim();
      const id = Number(value);
      if (value !== "" && Number.isInteger(id) && id >= 0 && id < world.forklift_archetypes.length) {
        actions.select(id);
        actions.focus();
      }
    };
    const blocker = el<HTMLButtonElement>("agent-blocker");
    blocker.onclick = () => {
      if (blocker.hidden) return;
      actions.select(Number(blocker.value));
      actions.focus();
    };
    el("agent-close").onclick = () => actions.select(null);
    el("agent-focus").onclick = () => actions.focus();
    el("agent-lidar").onclick = () => el("agent-lidar").classList.toggle("on", actions.toggleLidar());
  }

  focusAgent() {
    el("agent-focus").click();
  }

  setConnected(on: boolean) {
    this.socketUp = on;
    this.showLink();
  }

  setOnline(on: boolean) {
    this.httpUp = on;
    this.showLink();
  }

  private showLink() {
    const on = this.socketUp && this.httpUp;
    const behind = Boolean(this.status && this.status.kpi.tick < this.status.latest_tick);
    el("link").classList.toggle("on", on);
    const pill = el<HTMLButtonElement>("jump-live");
    pill.classList.toggle("behind", on && behind);
    pill.disabled = !on || !behind;
    pill.title = !on
      ? (!this.socketUp ? "Frame stream reconnecting" : "Server not responding")
      : behind
        ? "Jump back to live head"
        : "Connected · live";
    el("live-label").textContent = on ? "Live" : "Offline";
  }

  private arm(on: boolean) {
    this.armed = on;
    el("obstacle-drop").classList.toggle("on", on);
    el("obstacle-drop").textContent = on ? "Click floor (Esc)" : "Place";
    this.actions.armObstacle(on ? OBSTACLE_SIZES[el<HTMLSelectElement>("obstacle-size").value] : null);
  }

  async dropObstacle(x: number, y: number) {
    const size = OBSTACLE_SIZES[el<HTMLSelectElement>("obstacle-size").value];
    const seconds = Number(el<HTMLSelectElement>("obstacle-duration").value);
    const duration_ticks = seconds > 0 ? Math.max(1, Math.round(seconds / this.tickSeconds())) : null;
    this.arm(false);
    if (await this.control({ action: "place_obstacle", center: [x, y], size, yaw: 0, duration_ticks })) {
      this.actions.refreshObstacles();
      this.toast("Obstacle placed");
    }
  }

  showObstacles(list: Obstacle[]) {
    const tick = this.status?.kpi.tick ?? 0;
    const dt = this.tickSeconds();
    const root = el("obstacle-list");
    const ids = new Set(list.map((o) => String(o.id)));
    for (const item of [...root.children] as HTMLElement[]) {
      if (!ids.has(item.dataset.obstacle ?? "")) item.remove();
    }
    for (const o of list) {
      let item = root.querySelector<HTMLLIElement>(`li[data-obstacle="${o.id}"]`);
      if (!item) {
        item = document.createElement("li");
        item.dataset.obstacle = String(o.id);
        item.innerHTML = `<span>#${o.id} · ${o.size[0].toFixed(1)}×${o.size[1].toFixed(1)} m</span><small></small><button>Clear</button>`;
        item.querySelector("button")!.onclick = async () => {
          if (await this.control({ action: "clear_obstacle", obstacle_id: o.id })) this.actions.refreshObstacles();
        };
        root.append(item);
      }
      item.querySelector("small")!.textContent =
        o.until_tick == null ? "manual" : clock(Math.max(0, o.until_tick - tick) * dt);
    }
    if (!list.length) {
      const empty = document.createElement("li");
      empty.className = "muted";
      empty.textContent = "None";
      root.append(empty);
    }
  }

  private tickSeconds() {
    const k = this.status?.kpi;
    return this.status?.tick_seconds ?? (k && k.tick > 0 ? k.sim_time_s / k.tick : 0.05);
  }

  showStatus(s: Status) {
    this.status = s;
    this.shifts.show(s, clock);
    this.refreshDocks();
    this.setOnline(true);
    const k = s.kpi;
    const dt = this.tickSeconds();
    const maxTick = Math.max(1, s.latest_tick);
    el("play").textContent = s.running ? "Pause" : "Run";
    el("play").classList.toggle("on", s.running);
    el<HTMLSelectElement>("speed").value = String(s.speed);
    const timeline = el<HTMLInputElement>("timeline");
    timeline.max = String(maxTick);
    if (!this.seeking) {
      timeline.value = String(k.tick);
      const pct = s.latest_tick > 0 ? Math.max(0, Math.min(100, (100 * k.tick) / s.latest_tick)) : 0;
      timeline.style.setProperty("--pct", `${pct.toFixed(2)}%`);
      el("clock").textContent = clock(k.sim_time_s);
      el("clock").title = `Tick ${k.tick.toLocaleString()}`;
      const behind = k.tick < s.latest_tick;
      const total = el("timeline-total");
      total.hidden = !behind;
      total.textContent = `/ ${clock(s.latest_tick * dt)}`;
    }
    el("pilot-algorithm").classList.toggle("on", s.pilot !== "neural_mlp_pilot");
    el("pilot-rl").classList.toggle("on", s.pilot === "neural_mlp_pilot");
    const hasRouter = s.router === "neural_sipp_router";
    const hasDisp = s.dispatcher === "neural_topk_dispatcher";
    const hasSlot = s.slotter === "neural_topk_slotter";
    const hasPilot = s.pilot === "neural_mlp_pilot";
    const hasFullAi = hasRouter && hasDisp && hasSlot && hasPilot;
    el("ai-heuristic").classList.toggle("on", !hasRouter && !hasDisp && !hasSlot && !hasPilot);
    el("ai-router").classList.toggle("on", hasRouter && !hasFullAi);
    el("ai-stack").classList.toggle("on", hasFullAi);
    const badge = el("ai-badge");
    if (badge) {
      const parts = [
        hasDisp && "Disp",
        hasSlot && "Slot",
        hasRouter && "Router",
        hasPilot && "Pilot",
      ].filter(Boolean);
      badge.textContent = hasFullAi ? "All RL" : parts.length ? parts.join(" · ") : "Heuristic";
    }
    el("shield").classList.toggle("on", s.shield_enabled);
    el("shield").textContent = s.shield_enabled ? "Shield on" : "Shield off";
    const hero = `<div class="prop-hero">
      <div class="prop-hero-item"><span>Putaways</span><b>${k.completed_putaways}</b></div>
      <div class="prop-hero-item"><span>Orders</span><b>${k.completed_orders}<em>${k.orders_per_hour.toFixed(0)}/h</em></b></div>
    </div>`;
    const rows: [string, string, string?][] = [
      ["Order cycle", k.avg_order_cycle_s ? `${k.avg_order_cycle_s.toFixed(0)} s` : "-", k.late_orders ? `${k.late_orders} late` : undefined],
      ["Active tasks", String(s.active_tasks), k.awaiting_shipment ? `${k.awaiting_shipment} shipping` : undefined],
      ["Inbound queue", String(k.queued_inbound), k.pending_tasks ? `${k.pending_tasks} pending` : undefined],
      ["Loaded travel", `${(k.loaded_distance_ratio * 100).toFixed(0)}%`],
      ["Battery", `${(k.avg_soc * 100).toFixed(0)}%`, k.charging_agents ? `${k.charging_agents} charging` : undefined],
      ["Energy", `${(k.total_energy_wh / 1000).toFixed(1)} kWh`],
      ["Shield triggers", String(k.safety_shield_triggers)],
      ["Deadlocks broken", String(k.deadlocks_broken)],
      ["Collisions", String(k.total_collisions), k.faulted_agents ? `${k.faulted_agents} faulted` : undefined],
      ["Free slots", String(k.free_rack_slots)],
    ];
    el("kpis").innerHTML = hero + rows
      .map(([label, value, sub]) => `<div class="prop-row${label === "Collisions" && k.total_collisions ? " bad" : ""}"><span>${label}</span><b>${value}${sub ? `<em>${sub}</em>` : ""}</b></div>`)
      .join("");
  }

  private showFaultControls(t: Telemetry | null) {
    const row = el("agent-fault");
    const dt = t?.tick_seconds;
    row.hidden = !dt || t?.fault_until_tick === undefined;
    if (!dt || !t || row.hidden) return;

    const duration = el<HTMLSelectElement>("fault-duration");
    const countdown = el("fault-countdown");
    const action = el<HTMLButtonElement>("fault-action");
    const until = t.fault_until_tick;
    duration.hidden = until != null;
    countdown.hidden = until == null;
    if (until != null) {
      const remaining = Math.max(0, (until - t.tick) * dt);
      countdown.textContent = `Repair in ${clock(Math.ceil(remaining))}`;
    }
    action.textContent = until == null ? "Fault" : "Repair";
    action.onclick = async () => {
      if (this.status && this.status.latest_tick > this.status.kpi.tick
          && !confirm("This change replaces the recorded future. Continue?")) return;
      const forklift_id = t.forklift_id;
      action.disabled = true;
      try {
        await this.control(until == null
          ? { action: "fault_forklift", forklift_id, duration_ticks: Math.max(1, Math.round(Number(duration.value) / dt)) }
          : { action: "repair_forklift", forklift_id });
      } finally {
        action.disabled = false;
      }
    };
  }

  showAgent(t: Telemetry | null, id: number | null) {
    const card = el("agent");
    card.hidden = id === null;
    document.body.classList.toggle("inspecting", id !== null);
    this.showFaultControls(t);
    const blocker = el<HTMLButtonElement>("agent-blocker");
    const other = t?.stopped_by ?? t?.waiting_on;
    blocker.hidden = other == null;
    if (other != null) {
      blocker.value = String(other);
      const reason = t?.stopped_by != null ? "Shield" : "Lock";
      blocker.textContent = `${reason} → #${other}`;
    }
    if (id === null) return;
    el("agent-title").textContent = `#${id}`;
    if (!t) {
      card.scrollTop = 0;
      el("agent-body").innerHTML = `<p class="muted">Loading…</p>`;
      return;
    }
    const selection = getSelection();
    if (selection && !selection.isCollapsed && card.contains(selection.anchorNode)) return;
    const scroll = card.scrollTop;
    const chips = Object.entries(FLAGS)
      .filter(([, bit]) => t.status_flags & bit)
      .map(([name]) => `<span class="chip ${name}">${name}</span>`)
      .join("");
    const task = t.task
      ? `${words(t.task.kind)} · ${words(t.task.status)}${t.task.source || t.task.target ? `<br><small>${escape(t.task.source ?? "—")} → ${escape(t.task.target ?? "—")}</small>` : ""}`
      : `<span class="muted">idle</span>`;
    const soc = Math.round(t.soc * 100);
    el("agent-body").innerHTML = `
      <dl>
        <dt>Task</dt><dd>${task}</dd>
        ${t.time ? `<dt>Waiting</dt><dd>${(t.time.wait_ticks * (t.tick_seconds ?? 0.05)).toFixed(1)} s total${t.time.cause ? `<br>${escape(words(t.time.cause))} · ${(t.time.current_wait_ticks * (t.tick_seconds ?? 0.05)).toFixed(1)} s` : ""}${t.waiting_group != null ? ` · group #${t.waiting_group}` : ""}</dd>` : ""}
        <dt>Phase</dt><dd>${words(t.dock_phase)}</dd>
        <dt>Pilot</dt><dd>${PILOTS[t.pilot] ?? escape(t.pilot)}</dd>
        <dt>Speed</dt><dd>${t.v_front.toFixed(2)} m/s · steer ${((t.steer * 180) / Math.PI).toFixed(0)}°</dd>
        <dt>Mast</dt><dd>${t.mast_h.toFixed(2)} m</dd>
        <dt>Battery</dt><dd><div class="meter"><div style="width:${soc}%"></div></div>${soc}%</dd>
      </dl>
      <div class="chips">${chips}</div>
      ${activityChart(t)}
      <h4>Decision log</h4>
      <ul class="traces">${t.recent_traces.slice().reverse().map((row) => traceRow(row, "stopped_by" in t)).join("") || `<li class="muted">No decisions yet</li>`}</ul>`;
    card.scrollTop = scroll;
  }

  private async control(body: object) {
    try {
      await api.control(body);
      this.showStatus(await api.status());
      return true;
    } catch (error) {
      this.toast(error instanceof Error ? error.message : String(error));
      return false;
    }
  }

  private async refreshDocks() {
    const generation = ++this.dockRefresh;
    if (!el<HTMLDetailsElement>("dock-details").open) return;
    const root = el("dock-content");
    try {
      const [incoming, outgoing] = await Promise.all([api.inboundDocks(), api.outboundDocks()]);
      if (generation !== this.dockRefresh) return;
      const table = (heading: string, rows: string[]) => rows.length
        ? `<table><thead><tr>${heading.split("|").map(h => `<th>${h}</th>`).join("")}</tr></thead><tbody>${rows.join("")}</tbody></table>` : "";
      const dt = this.tickSeconds();
      root.innerHTML = table("Inbound|Queue|Active|Oldest|Done", incoming.map(d =>
        `<tr><th>${escape(d.dock_id)}</th><td>${d.waiting}</td><td>${d.active_commands.length}</td><td>${d.waiting ? clock(d.oldest_wait_ticks * dt) : "—"}</td><td>${d.completed}</td></tr>`
      )) + table("Outbound|Reserved|Ready|Shipped", outgoing.map(d =>
        `<tr><th>${escape(d.dock_id)}${d.blocked ? " <em>blocked</em>" : ""}</th><td>${d.reserved}</td><td>${d.awaiting_shipment}</td><td>${d.completed}</td></tr>`
      )) || "No docks in this layout";
    } catch {
      if (generation === this.dockRefresh) root.textContent = "Dock data unavailable";
    }
  }

  private async inbound(count: number) {
    const buttons = [el<HTMLButtonElement>("inbound-6"), el<HTMLButtonElement>("inbound-24")];
    for (const button of buttons) button.disabled = true;
    let accepted = 0;
    try {
      const docks = await api.inboundDocks();
      if (!docks.length) return this.toast("This layout has no inbound docks");
      const load = (d: typeof docks[number]) => d.waiting + d.active_commands.length;
      while (accepted < count) {
        const dock = docks.filter(d => d.waiting < d.capacity).sort((a, b) => load(a) - load(b))[0];
        if (!dock) break;
        const response = await api.inbound({
          type: "putaway",
          command_id: ++this.nextCommand,
          sku_id: 1 + (this.nextCommand % 500),
          pallet_spec_id: this.world.pallet.id,
          mass_kg: 450,
          velocity_class: ["a", "b", "c"][this.nextCommand % 3],
          source_dock_id: dock.dock_id,
        });
        if (response.status === 429) {
          // Other clients may have filled the queue after the snapshot.
          dock.waiting = dock.capacity;
          continue;
        }
        if (!response.ok) throw new Error(await response.text());
        dock.waiting++;
        accepted++;
      }
      this.toast(`${accepted} of ${count} pallets queued${accepted < count ? " · docks full" : ""}`);
    } catch (error) {
      this.toast(`${accepted} confirmed · ${error instanceof Error ? error.message : "Request failed"}`);
    } finally {
      for (const button of buttons) button.disabled = false;
      this.refreshDocks();
    }
  }

  private toast(text: string) {
    const toast = el("toast");
    toast.textContent = text;
    toast.classList.add("show");
    clearTimeout(Number(toast.dataset.timer));
    toast.dataset.timer = String(setTimeout(() => toast.classList.remove("show"), 3200));
  }
}
