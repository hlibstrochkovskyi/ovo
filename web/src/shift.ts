import { api, type ShiftPlan, type Status, type World } from "./api";

export class ShiftControls {
  private readonly dialog = document.querySelector<HTMLDialogElement>("#shift-dialog")!;
  private readonly form = document.querySelector<HTMLFormElement>("#shift-form")!;
  private readonly action = document.querySelector<HTMLButtonElement>("#shift-action")!;
  private readonly error = document.getElementById("shift-error")!;
  private status: Status | null = null;

  constructor(world: World, private readonly refresh: (s: Status) => void, private readonly toast: (msg: string) => void) {
    for (const kind of ["inbound", "outbound"]) {
      if (!world.docks.some(d => d.kind === kind)) {
        const input = this.input(kind);
        input.value = "0";
        input.disabled = true;
        input.title = "No matching dock in this layout";
      }
    }
    document.getElementById("shift-close")!.onclick = () => this.dialog.close();
    this.action.onclick = () => {
      const status = this.status;
      if (!status) return;
      if (status.shift && status.kpi.tick < status.shift.end_tick) {
        if (confirm("Stop generating requests? Existing jobs will continue.")) this.submit({ action: "stop_shift" });
        return;
      }
      const fill = this.input("fill");
      fill.disabled = !status.can_seed_inventory;
      if (fill.disabled) fill.value = "0";
      document.getElementById("shift-note")!.textContent = fill.disabled
        ? "Continuing with existing stock and jobs. Initial fill is available before the first job."
        : "Initial fill adds pallets to eligible rack slots. The seed reproduces the same demand and stock.";
      document.getElementById("shift-playback")!.textContent = status.running
        ? "Simulation is running." : "Press Run afterwards to advance time.";
      this.error.hidden = true;
      this.dialog.showModal();
    };
    this.input("scheduled").onchange = () => {
      const options = document.querySelector<HTMLFieldSetElement>("#shift-options")!;
      options.hidden = options.disabled = !this.input("scheduled").checked;
    };
    this.form.onsubmit = (e) => {
      e.preventDefault();
      const value = (name: string) => this.input(name).valueAsNumber;
      const plan: ShiftPlan = {
        hours: value("minutes") / 60,
        start_hour: value("start") / 3600000,
        inbound_per_hour: value("inbound"),
        outbound_per_hour: value("outbound"),
        initial_fill: value("fill") / 100,
        skus: value("skus"),
        seed: value("seed"),
      };
      if (this.status?.kpi.queued_orders != null && this.input("scheduled").checked) {
        plan.operations = {
          wave_minutes: value("wave"),
          burst_share: value("burst") / 100,
          replenish: this.input("replenish").checked,
          reslot: this.input("reslot").checked,
          night_consolidation: this.input("night").checked,
          charge_interval_s: this.input("spacing").value ? value("spacing") : null,
        };
      }
      this.submit({ action: "start_shift", plan });
    };
  }

  private input(name: string) {
    return this.form.elements.namedItem(name) as HTMLInputElement;
  }

  private async submit(body: object) {
    if (this.action.disabled || !this.status) return;
    if (this.status.kpi.tick < this.status.latest_tick &&
        !confirm("Changing demand here will replace the rest of the recorded timeline. Continue?")) return;
    const submit = this.form.querySelector<HTMLButtonElement>('[type="submit"]')!;
    this.action.disabled = submit.disabled = true;
    try {
      await api.control(body);
      this.dialog.close();
      this.refresh(await api.status());
    } catch (error) {
      const message = error instanceof Error ? error.message : String(error);
      if (this.dialog.open) {
        this.error.textContent = message;
        this.error.hidden = false;
      } else this.toast(message);
    } finally {
      this.action.disabled = submit.disabled = false;
    }
  }

  show(status: Status, clock: (seconds: number) => string) {
    this.status = status;
    const { shift, kpi } = status;
    const active = shift && kpi.tick < shift.end_tick;
    this.action.hidden = shift === undefined;
    this.action.textContent = active ? "Stop demand" : "New shift";
    document.getElementById("shift-summary")!.hidden = !shift;
    document.getElementById("shift-policy")!.hidden = kpi.queued_orders == null;
    if (!shift) return;
    const { stats, plan, start_tick, end_tick } = shift;
    const elapsed = Math.min(end_tick, kpi.tick) - start_tick;
    const dt = status.tick_seconds!;
    const set = (id: string, value: string) => { document.getElementById("shift-" + id)!.textContent = value; };
    set("state", shift.stopped ? "Demand stopped" : active ? (status.running ? "Shift active" : "Shift paused") : "Shift ended");
    set("time", clock(elapsed * dt) + " / " + clock(Math.round(plan.hours * 3600)));
    const progress = document.querySelector<HTMLProgressElement>("#shift-progress")!;
    progress.max = shift.stopped ? Math.round(plan.hours * 3600 / dt) : end_tick - start_tick;
    progress.value = elapsed;
    set("parameters", `${plan.inbound_per_hour} in/h · ${plan.outbound_per_hour} out/h · Seed ${plan.seed} · ${shift.seeded_pallets} seeded`);
    set("in", `${stats.inbound_requested} · ${stats.inbound_rejected} rejected`);
    set("out", `${stats.outbound_requested} · ${stats.outbound_rejected} rejected`);
    set("operations", plan.operations
      ? `${stats.waves_released} waves · ${kpi.queued_orders} queued · ${kpi.expired_orders} expired
Planned moves · ${stats.replenishments} replenishment · ${stats.reslots} reslot · ${stats.consolidations} consolidation
Demand ${shift.demand_hash}`
      : "");
    set("shortage", stats.outbound_without_stock ? `${stats.outbound_without_stock} without stock` : "");
  }
}
