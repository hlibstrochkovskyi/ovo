import html from "./experiments.html?raw";
import "./experiments.css";

type RunMeta = {
  name: string;
  modified_s: number;
  groups: number;
  failed: number;
  duration: number;
  drain: number;
  peak_orders_per_hour: number;
  total_collisions: number;
  has_report: boolean;
};

type ExperimentIndex = {
  configs: string[];
  runs: RunMeta[];
};

type GroupRow = {
  fleet: number;
  aisle_m: number | null;
  chargers: string;
  policy: string;
  orders_per_hour: number;
  putaways_per_hour: number;
  completed_orders: number;
  completed_putaways: number;
  unfulfilled: number;
  late_orders: number;
  total_energy_wh: number;
  traffic_wait_s: number;
  deadlocks_broken: number;
  total_collisions: number;
  safety_shield_triggers: number;
  cost: number;
  cost_per_completion: number | null;
  real_time_factor: number;
};

type Summary = {
  seeds: number[];
  groups: GroupRow[];
  failed: number;
  duration: number;
  drain: number;
  pillars?: string;
  smallest_fleet_at_95pct_peak_orders: number | null;
};

type SweepStatus = {
  state: string;
  name?: string;
  config?: string;
  completed?: number;
  total?: number;
  last?: string;
};

let dialog: HTMLDialogElement | null = null;
let pollTimer: number | null = null;
let activeRun: string | null = null;

function esc(value: string): string {
  return value.replace(/[&<>"']/g, (c) => `&#${c.charCodeAt(0)};`);
}

async function fetchJson<T>(url: string, init?: RequestInit): Promise<T> {
  const res = await fetch(url, init);
  if (!res.ok) {
    throw new Error((await res.text()) || `HTTP ${res.status}`);
  }
  return (await res.json()) as T;
}

function renderChart(groups: GroupRow[]): string {
  if (!groups.length) {
    return "<small>No matched groups in this run.</small>";
  }
  const maxVal = Math.max(
    1,
    ...groups.map((g) => g.orders_per_hour + g.putaways_per_hour),
  );
  const rowH = 24;
  const labelW = 190;
  const barW = 420;
  const pad = 12;
  const h = groups.length * rowH + pad * 2 + 18;
  const bars = groups
    .map((g, idx) => {
      const y = pad + 14 + idx * rowH;
      const label = `${g.fleet}t · ${g.policy}${g.aisle_m ? ` · ${g.aisle_m}m` : ""}${g.chargers !== "original" ? " · dist" : ""}`;
      const ordW = (g.orders_per_hour / maxVal) * barW;
      const putW = (g.putaways_per_hour / maxVal) * barW;
      const tot = (g.orders_per_hour + g.putaways_per_hour).toFixed(0);
      return `<g>
        <text x="${labelW - 8}" y="${y + 12}" text-anchor="end" fill="#b7c6d6" font-size="11">${esc(label)}</text>
        <rect x="${labelW}" y="${y + 1}" width="${ordW.toFixed(1)}" height="14" rx="2" fill="#5da9ff"/>
        <rect x="${(labelW + ordW).toFixed(1)}" y="${y + 1}" width="${putW.toFixed(1)}" height="14" rx="2" fill="#57c99d"/>
        <text x="${(labelW + ordW + putW + 6).toFixed(1)}" y="${y + 12}" fill="#e1e9ed" font-size="11">${tot}/h · sh ${g.safety_shield_triggers.toFixed(0)}</text>
      </g>`;
    })
    .join("");
  return `<svg viewBox="0 0 ${labelW + barW + 130} ${h}" role="img" aria-label="Throughput comparison">
    <text x="${labelW}" y="12" fill="#8ea0b2" font-size="11">Throughput (pallets/h): blue = outbound, green = inbound</text>
    ${bars}
  </svg>`;
}

function renderSummary(root: HTMLDialogElement, name: string, data: Summary): void {
  const headline = root.querySelector<HTMLElement>("#exp-headline")!;
  const chart = root.querySelector<HTMLElement>("#exp-chart")!;
  const tableWrap = root.querySelector<HTMLElement>("#exp-table-wrap")!;
  const peakOrders = Math.max(0, ...data.groups.map((g) => g.orders_per_hour));
  const peakMoves = Math.max(
    0,
    ...data.groups.map((g) => g.completed_orders + g.completed_putaways),
  );
  const collisions = data.groups.reduce((s, g) => s + g.total_collisions, 0);
  const minRtf = data.groups.length
    ? Math.min(...data.groups.map((g) => g.real_time_factor))
    : 0;
  headline.innerHTML = [
    ["Run", esc(name)],
    ["Groups / Failed", `${data.groups.length} / ${data.failed}`],
    ["Peak orders / h", peakOrders.toFixed(1)],
    ["Peak completions", peakMoves.toFixed(1)],
    ["Total collisions", collisions.toFixed(0)],
    ["Min speed", `${minRtf.toFixed(0)}× RT`],
  ]
    .map(([k, v]) => `<div class="exp-card"><span>${k}</span><strong>${v}</strong></div>`)
    .join("");

  chart.innerHTML = renderChart(data.groups);

  const rows = data.groups
    .map(
      (g) => `<tr>
        <td>${g.fleet}</td>
        <td>${g.aisle_m ?? "—"}</td>
        <td>${esc(g.chargers)}</td>
        <td>${esc(g.policy)}</td>
        <td>${(g.completed_orders + g.completed_putaways).toFixed(1)}</td>
        <td>${g.completed_putaways.toFixed(1)}</td>
        <td>${g.completed_orders.toFixed(1)}</td>
        <td>${g.unfulfilled.toFixed(1)}</td>
        <td>${g.traffic_wait_s.toFixed(0)}</td>
        <td>${g.deadlocks_broken.toFixed(1)}</td>
        <td>${g.safety_shield_triggers.toFixed(0)}</td>
        <td>${g.total_collisions.toFixed(0)}</td>
        <td>${g.real_time_factor.toFixed(0)}×</td>
      </tr>`,
    )
    .join("");
  tableWrap.innerHTML = `<table class="exp-table">
    <thead><tr>
      <th>Fleet</th><th>Aisle</th><th>Chargers</th><th>Policy</th>
      <th>Total</th><th>In</th><th>Out</th><th>Unmet</th>
      <th>Wait s</th><th>Deadlocks</th><th>Shield</th><th>Coll</th><th>RTF</th>
    </tr></thead>
    <tbody>${rows}</tbody>
  </table>`;
}

async function selectRun(root: HTMLDialogElement, name: string): Promise<void> {
  activeRun = name;
  const select = root.querySelector<HTMLSelectElement>("#exp-run-select")!;
  select.value = name;
  const reportLink = root.querySelector<HTMLAnchorElement>("#exp-report-link")!;
  const csvLink = root.querySelector<HTMLAnchorElement>("#exp-csv-link")!;
  const msg = root.querySelector<HTMLElement>("#exp-message")!;
  root.querySelectorAll<HTMLButtonElement>(".exp-run-item").forEach((b) => {
    b.classList.toggle("active", b.dataset.run === name);
  });
  try {
    const data = await fetchJson<Summary>(`/api/experiments/runs/${encodeURIComponent(name)}/summary`);
    if (activeRun !== name) {
      return;
    }
    renderSummary(root, name, data);
    reportLink.href = `/api/experiments/runs/${encodeURIComponent(name)}/report`;
    reportLink.hidden = false;
    csvLink.href = `/api/experiments/runs/${encodeURIComponent(name)}/csv`;
    csvLink.hidden = false;
    msg.textContent = `Loaded ${name} (${data.seeds.length} seed${data.seeds.length === 1 ? "" : "s"}, ${data.duration}m + ${data.drain}s drain)`;
  } catch (err) {
    if (activeRun !== name) {
      return;
    }
    root.querySelector<HTMLElement>("#exp-headline")!.innerHTML = "";
    root.querySelector<HTMLElement>("#exp-chart")!.innerHTML = "";
    root.querySelector<HTMLElement>("#exp-table-wrap")!.innerHTML = "";
    reportLink.hidden = true;
    csvLink.hidden = true;
    msg.textContent = err instanceof Error ? err.message : String(err);
  }
}

async function refreshIndex(root: HTMLDialogElement): Promise<void> {
  const msg = root.querySelector<HTMLElement>("#exp-message")!;
  let index: ExperimentIndex;
  try {
    index = await fetchJson<ExperimentIndex>("/api/experiments");
  } catch (err) {
    msg.textContent = err instanceof Error ? err.message : String(err);
    return;
  }
  const cfgSelect = root.querySelector<HTMLSelectElement>("#exp-config")!;
  const prevCfg = cfgSelect.value;
  cfgSelect.innerHTML = index.configs
    .map((c) => `<option value="${esc(c)}">${esc(c)}</option>`)
    .join("");
  if (prevCfg && index.configs.includes(prevCfg)) {
    cfgSelect.value = prevCfg;
  }

  const runSelect = root.querySelector<HTMLSelectElement>("#exp-run-select")!;
  runSelect.innerHTML = index.runs
    .map((r) => `<option value="${esc(r.name)}">${esc(r.name)} (${r.groups}g)</option>`)
    .join("");

  const list = root.querySelector<HTMLElement>("#exp-run-list")!;
  list.innerHTML = index.runs
    .map(
      (r) => `<button class="exp-run-item" data-run="${esc(r.name)}">
        <span>${esc(r.name)}</span>
        <small>${r.groups}g · ${r.peak_orders_per_hour.toFixed(0)}/h</small>
      </button>`,
    )
    .join("");
  list.querySelectorAll<HTMLButtonElement>(".exp-run-item").forEach((btn) => {
    btn.onclick = () => selectRun(root, btn.dataset.run!);
  });

  const target = activeRun && index.runs.some((r) => r.name === activeRun)
    ? activeRun
    : index.runs[0]?.name;
  if (target) {
    await selectRun(root, target);
  } else {
    root.querySelector<HTMLElement>("#exp-headline")!.innerHTML = "";
    root.querySelector<HTMLElement>("#exp-chart")!.innerHTML = "<small>No saved experiment runs yet.</small>";
    root.querySelector<HTMLElement>("#exp-table-wrap")!.innerHTML = "";
  }
}

async function pollStatus(root: HTMLDialogElement): Promise<void> {
  const startBtn = root.querySelector<HTMLButtonElement>("#exp-start")!;
  const stopBtn = root.querySelector<HTMLButtonElement>("#exp-stop")!;
  const progress = root.querySelector<HTMLElement>("#exp-progress")!;
  const log = root.querySelector<HTMLElement>("#exp-log")!;
  try {
    const status = await fetchJson<SweepStatus>("/api/experiments/run");
    const running = status.state === "running";
    startBtn.disabled = running;
    stopBtn.disabled = !running;
    if (status.state === "idle") {
      progress.textContent = "";
      log.textContent = "";
      return;
    }
    const ratio = status.total ? ` · ${status.completed ?? 0}/${status.total}` : "";
    progress.textContent = `${status.name ?? ""} · ${status.state}${ratio}`;
    log.textContent = status.last ?? "";
    if (!running && pollTimer !== null) {
      window.clearInterval(pollTimer);
      pollTimer = null;
      if (status.state === "complete" && status.name) {
        activeRun = status.name;
      }
      await refreshIndex(root);
    }
  } catch (err) {
    log.textContent = err instanceof Error ? err.message : String(err);
  }
}

export async function openExperiments(): Promise<void> {
  if (!dialog) {
    dialog = document.createElement("dialog");
    dialog.id = "sweeps";
    dialog.innerHTML = html;
    document.body.append(dialog);
    const root = dialog;
    root.querySelector<HTMLButtonElement>("#exp-close")!.onclick = () => root.close();
    root.querySelector<HTMLButtonElement>("#exp-refresh")!.onclick = () => refreshIndex(root);
    root.querySelector<HTMLSelectElement>("#exp-run-select")!.onchange = (e) => {
      const name = (e.target as HTMLSelectElement).value;
      if (name) void selectRun(root, name);
    };
    root.querySelector<HTMLButtonElement>("#exp-start")!.onclick = async () => {
      const config = root.querySelector<HTMLSelectElement>("#exp-config")!.value;
      const name = root.querySelector<HTMLInputElement>("#exp-name")!.value.trim();
      const jobs = Number(root.querySelector<HTMLInputElement>("#exp-jobs")!.value) || 2;
      const msg = root.querySelector<HTMLElement>("#exp-message")!;
      try {
        const started = await fetchJson<{ name: string }>("/api/experiments/run", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ config, name: name || null, jobs }),
        });
        msg.textContent = `Started sweep ${started.name}`;
        await pollStatus(root);
        if (pollTimer === null) {
          pollTimer = window.setInterval(() => void pollStatus(root), 1500);
        }
      } catch (err) {
        msg.textContent = err instanceof Error ? err.message : String(err);
      }
    };
    root.querySelector<HTMLButtonElement>("#exp-stop")!.onclick = async () => {
      const msg = root.querySelector<HTMLElement>("#exp-message")!;
      try {
        const res = await fetch("/api/experiments/run", { method: "DELETE" });
        if (!res.ok) {
          throw new Error((await res.text()) || `HTTP ${res.status}`);
        }
        msg.textContent = "Stopped sweep";
      } catch (err) {
        msg.textContent = err instanceof Error ? err.message : String(err);
      }
      await pollStatus(root);
    };
    root.onclose = () => {
      if (pollTimer !== null) {
        window.clearInterval(pollTimer);
        pollTimer = null;
      }
    };
  }
  if (!dialog.open) {
    dialog.showModal();
  }
  await refreshIndex(dialog);
  await pollStatus(dialog);
  if (dialog.querySelector<HTMLButtonElement>("#exp-stop")!.disabled === false && pollTimer === null) {
    pollTimer = window.setInterval(() => void pollStatus(dialog!), 1500);
  }
}
