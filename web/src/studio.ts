import {
  Blueprint,
  items,
  labels,
  points,
  type Fields,
  type Inspection,
  type Item,
  type Layer,
  type Layout,
  type Selection,
} from "./blueprint";
import { runPrefix, type Manifest } from "./api";
import { attach, lookup, nodeNames, measure, roles } from "./rig";
import template from "./studio.html?raw";
import "./studio.css";

const get = (id: string) => document.getElementById(id)!;
const select = (id: string) => get(id) as HTMLSelectElement;
const btn = (id: string) => get(id) as HTMLButtonElement;
const input = (id: string) => get(id) as HTMLInputElement;
const status = (s: unknown) => (get("studio-state").textContent = String(s));
const fieldName = (name: string) => name.replaceAll("_", " ").replace(/^./, (c) => c.toUpperCase());
const dialog = document.createElement("dialog");
dialog.id = "studio";
dialog.innerHTML = template;
document.body.append(dialog);

async function call<T>(path: string, body?: object | string): Promise<T> {
  const res = await fetch(
    path,
    body === undefined
      ? {}
      : {
          method: "POST",
          headers: { "content-type": typeof body === "string" ? "text/plain" : "application/json" },
          body: typeof body === "string" ? body : JSON.stringify(body),
        },
  );
  if (!res.ok) throw Error((await res.text()).slice(0, 480) || res.statusText);
  return path.endsWith("/yaml") ? ((await res.text()) as T) : ((await res.json()) as T);
}
const service = "/api/studio/";
const types = Object.keys(labels) as Layer[];
let data: Layout;
let defaults: Layout;
let selected: Selection = ["zones", 0];
let inspection: Inspection | undefined;
let revision = 0;
let timer = 0;
let loaded = false;
type Snapshot = { data: Layout; selected: Selection };
const previous: Snapshot[] = [];
const future: Snapshot[] = [];
const current = () => items(data, selected[0])[selected[1]];
const snap = () => structuredClone({ data, selected });
function save() {
  previous.push(snap());
  if (previous.length > 60) previous.shift();
  future.length = 0;
}
function restore(from: Snapshot[], to: Snapshot[]) {
  const state = from.pop();
  if (!state) return;
  to.push(snap());
  data = state.data;
  selected = state.selected;
  plan.mode();
  edited();
}
function load(layout: Layout) {
  if (loaded) save();
  loaded = true;
  data = layout;
  selected = [data.zones.length ? "zones" : "building", 0];
  plan.mode();
  plan.fit();
  edited();
}
function edited() {
  inspection = undefined;
  const token = ++revision;
  clearTimeout(timer);
  btn("start-draft").disabled = true;
  btn("undo").disabled = !previous.length;
  btn("redo").disabled = !future.length;
  input("project-name").value = data.name;
  choose(selected);
  get("engineering").textContent = "Compiling geometry…";
  get("issues").replaceChildren();
  status("Edits stay in Studio. Run copy starts an independent simulation.");
  timer = window.setTimeout(async () => {
    try {
      const info = await call<Inspection>(service + "inspect", data);
      if (token !== revision) return;
      inspection = info;
      const r = info.report;
      get("engineering").innerHTML =
        `<span>Required Aₛₜ <b>${r.required_ast_m.toFixed(3)} m</b></span><span><b>${info.rack_slots.toLocaleString("en")}</b> rack slots</span><span><b>${info.aisles.length}</b> aisles</span><span><b>${info.trucks}</b> trucks</span>
      <span>${r.error_count ? '<b style="color:var(--bad)">' + r.error_count + " errors</b>" : "<strong>Checks passed</strong>"} · ${r.warning_count} warnings · ${r.unreachable_bays} unreachable</span>`;
      btn("start-draft").disabled = r.error_count > 0;
      for (const issue of r.issues) {
        const b = document.createElement("button");
        b.className = issue.severity;
        b.textContent = issue.message;
        b.onclick = () => plan.focus([issue.position.x, issue.position.y]);
        get("issues").append(b);
      }
      plan.paint();
    } catch (error) {
      if (token !== revision) return;
      get("engineering").textContent = "Layout cannot compile";
      get("issues").textContent = String(error);
    }
  }, 280);
}
function insert(layer: Layer, item: Item) {
  save();
  const list = items(data, layer);
  const known = new Set(list.map((a) => a.id));
  if (item.id !== undefined) {
    const base = layer.replaceAll("_", "-").toUpperCase();
    let n = list.length + 1;
    while (known.has(base + "-" + n)) n++;
    item.id = base + "-" + n;
  }
  selected = [layer, list.push(item) - 1];
  edited();
}
function create(layer: Layer, copy = false) {
  const [x, y] = data.building.boundary_polygon[0] ?? [0, 0];
  const zone = defaults.zones[0];
  let item = structuredClone(copy ? current() : items(defaults, layer)[0]);
  if (!item && layer === "exclusions")
    item = {
      id: "",
      polygon: [
        [x + 5, y + 5],
        [x + 10, y + 5],
        [x + 10, y + 10],
        [x + 5, y + 10],
      ],
    };
  if (!item && layer === "explicit_racks")
    item = {
      id: "",
      zone_id: data.zones[0]?.id ?? "",
      origin: [x + 8, y + 8],
      yaw_deg: 0,
      bay_count: 2,
      rack: structuredClone((zone.storage_fill as Fields).rack),
      access_side: "left",
      aisle_width_m: 4.1,
    };
  if (!item) return;
  if (layer === "fleet" && !copy) item.vehicle_id = data.vehicle_catalog[0]?.id;
  const pts = points(item);
  if (pts.length) {
    const dx = copy ? 2 : x + 8 - pts[0][0],
      dy = copy ? 2 : y + 8 - pts[0][1];
    for (const q of pts) {
      q[0] += dx;
      q[1] += dy;
    }
  }
  insert(layer, item);
}
const plan = new Blueprint(
  () => ({ data, selected, inspection }),
  choose,
  save,
  edited,
  (mode, vertices) => {
    if (mode === "building") {
      save();
      data.building.boundary_polygon = vertices;
      selected = ["building", 0];
      edited();
    } else if (mode === "highways") {
      insert(mode, { ...structuredClone(defaults.highways[0]), start: vertices[0], end: vertices[1] });
    } else if (mode === "zones") {
      insert(mode, { ...structuredClone(defaults.zones[0]), polygon: vertices });
    } else insert(mode, { id: "", polygon: vertices });
  },
);

function choose(s: Selection) {
  selected = s;
  const [layer, i] = s;
  const group = items(data, layer);
  const item = group[i];
  select("category").value = layer;
  const object = select("object");
  object.replaceChildren(
    ...group.map((a, j) => new Option(String(a.id ?? a.vehicle_id ?? labels[layer]) + " · " + (j + 1), String(j))),
  );
  object.value = String(i);
  object.hidden = !group.length;
  const single = ["building", "traffic_policy", "addressing"].includes(layer);
  btn("remove").disabled = btn("copy").disabled = single || !item;
  btn("insert").disabled = single;
  const fields = get("fields");
  const keep = [...fields.querySelectorAll("details[open]")].map((d) => d.querySelector("summary")?.textContent);
  fields.replaceChildren();
  get("asset-editor").replaceChildren();
  if (item) {
    if (layer === "building") form(fields, data as unknown as Fields, ["sdf_resolution_m"]);
    form(fields, item);
    if (layer === "vehicle_catalog") setupAsset(item);
    for (const d of fields.querySelectorAll("details")) d.open = keep.includes(d.querySelector("summary")?.textContent);
  } else fields.textContent = "No objects in this group. Use New to add one.";
  plan.paint();
}

const choices: Record<string, string[]> = {
  aisle_direction: ["two_way_split", "alternating_one_way", "all_forward", "all_reverse"],
  wheels: ["three_wheel", "four_wheel"],
  access_side: ["left", "right"],
  access_rule: ["lifo", "fifo"],
  shape: ["rectangle", "circle"],
  forward_axis: ["pos_x", "pos_y", "pos_z", "neg_x", "neg_y", "neg_z"],
  up_axis: ["pos_x", "pos_y", "pos_z", "neg_x", "neg_y", "neg_z"],
};
function form(root: HTMLElement, fields: Fields, keys = Object.keys(fields)) {
  for (const key of keys) {
    if (["pillars", "exclusions", "asset"].includes(key) || (key === "storage_fill" && !fields[key])) continue;
    const value = fields[key];
    if (value && typeof value === "object" && !Array.isArray(value)) {
      const detail = document.createElement("details"),
        summary = document.createElement("summary");
      summary.textContent = fieldName(key);
      detail.append(summary);
      form(detail, value as Fields);
      root.append(detail);
      continue;
    }
    if (["polygon", "boundary_polygon", "explicit_spawns"].includes(key)) {
      const detail = document.createElement("details"),
        summary = document.createElement("summary");
      summary.textContent = fieldName(key) + " · " + (value as unknown[]).length;
      const area = document.createElement("textarea");
      area.value = JSON.stringify(value);
      area.onchange = () => {
        try {
          const array = JSON.parse(area.value);
          if (
            !Array.isArray(array) ||
            !array.every((p) =>
              key === "explicit_spawns"
                ? p && [p.x, p.y, p.yaw].every(Number.isFinite)
                : Array.isArray(p) && p.length === 2 && p.every(Number.isFinite),
            ) ||
            (key !== "explicit_spawns" && array.length < 3)
          )
            throw Error("Invalid coordinates");
          save();
          fields[key] = array;
          edited();
        } catch (error) {
          status(error);
        }
      };
      detail.append(summary, area);
      root.append(detail);
      continue;
    }
    const label = document.createElement("label");
    label.append(fieldName(key));
    let options = choices[key];
    if (key === "vehicle_id") options = data.vehicle_catalog.map((v) => v.id!);
    if (key === "zone_id") options = data.zones.map((z) => z.id!);
    if (key === "kind")
      options =
        selected[0] === "docks"
          ? ["inbound", "outbound", "auto_conveyor_in", "auto_conveyor_out"]
          : [
              "storage_parametric",
              "inbound_dock",
              "outbound_dock",
              "staging",
              "charging",
              "parking",
              "highway",
              "auto_port",
            ];
    const control = document.createElement(options ? "select" : "input");
    if (control instanceof HTMLSelectElement) options.forEach((o) => control.add(new Option(fieldName(o), o)));
    else if (typeof value === "number" || value == null) {
      control.type = "number";
      control.step = "any";
      control.placeholder = "Auto";
    } else if (typeof value === "boolean") {
      control.type = "checkbox";
      control.checked = value;
    }
    control.value = Array.isArray(value) ? value.join(", ") : String(value ?? "");
    control.name = key;
    control.onchange = () => {
      let v: unknown = control.value;
      if (control instanceof HTMLInputElement) {
        if (control.type === "checkbox") v = control.checked;
        if (control.type === "number") {
          v = control.value === "" ? null : control.valueAsNumber;
          if (
            v === null &&
            typeof value === "number" &&
            !["speed_limit_mps", "initial_soc_max", "initial_soc_min", "measured_b13_m", "measured_wa_m"].includes(key)
          ) {
            control.value = String(value);
            return;
          }
        }
        if (Array.isArray(value)) {
          const nums = control.value
            .trim()
            .split(/[,\s]+/)
            .map(Number);
          if (!nums.every(Number.isFinite) || (!key.startsWith("level_") && nums.length !== value.length)) {
            status("Enter comma-separated numeric values.");
            control.value = value.join(", ");
            return;
          }
          v = nums;
        }
      }
      save();
      fields[key] = v;
      if (key === "shape") {
        if (v === "circle") {
          fields.radius_m = Number(fields.width_m) / 2;
          delete fields.width_m;
          delete fields.depth_m;
          delete fields.yaw_deg;
        } else {
          fields.width_m = fields.depth_m = Number(fields.radius_m) * 2;
          fields.yaw_deg = 0;
          delete fields.radius_m;
        }
      }
      if (key === "kind" && selected[0] === "zones")
        fields.storage_fill = v === "storage_parametric" ? structuredClone(defaults.zones[0].storage_fill) : null;
      if (key === "id" && selected[0] === "vehicle_catalog")
        for (const group of data.fleet) if (group.vehicle_id === value) group.vehicle_id = v;
      if (key === "id" && selected[0] === "zones")
        for (const rack of data.explicit_racks) if (rack.zone_id === value) rack.zone_id = v;
      if (fields === current()?.asset) updateGeometry(fields as unknown as Manifest);
      edited();
    };
    label.append(control);
    root.append(label);
  }
}
function updateGeometry(m: Manifest) {
  void lookup(m.glb_path)
    .then((scene) => {
      if (current()?.asset !== m) return;
      measure(m, scene);
      edited();
    })
    .catch(status);
}
function setupAsset(item: Item) {
  const box = get("asset-editor");
  box.innerHTML =
    '<h3>Vehicle geometry</h3><label class="file">Attach GLB / glTF…<input type="file" id="attach-rig" multiple accept=".glb,.gltf,.png,.jpg,.jpeg,.bin,.webp"></label><small>Select the model and its buffers or textures together. Files stay in this browser. The layout stores their reference.</small>';
  const loader = input("attach-rig");
  loader.onchange = async () => {
    if (!loader.files?.length) return;
    try {
      const m = await attach([...loader.files]);
      if (current() !== item) return;
      save();
      item.asset = m;
      edited();
    } catch (error) {
      status(error);
    }
  };
  if (!item.asset) return;
  const m = item.asset as Manifest;
  const title = document.createElement("p");
  title.textContent = m.glb_path.split("/").at(-1) ?? "";
  const detach = document.createElement("button");
  detach.textContent = "Use parametric model";
  detach.onclick = () => {
    save();
    item.asset = null;
    edited();
  };
  box.append(title, detach);
  form(box, item.asset as Fields, ["scale", "forward_axis", "up_axis", "origin_offset_m"]);
  const nodes = document.createElement("div");
  box.append(nodes);
  lookup(m.glb_path)
    .then((scene) => {
      const names = nodeNames(scene);
      const note = document.createElement("small");
      note.textContent =
        "Bind rigid parts by name. Wheel and mast origins define their pivots. " +
        (m.measured_chassis_extents_m
          ? "Chassis · " + m.measured_chassis_extents_m.map((v) => (v * m.scale).toFixed(3)).join(" × ") + " m"
          : "Select the chassis to check its dimensions.");
      nodes.append(note);
      for (const role of roles) {
        const label = document.createElement("label");
        label.append(fieldName(role));
        const s = document.createElement("select");
        s.name = role;
        s.add(new Option("Unbound", ""));
        names.forEach((name) => s.add(new Option(name, name)));
        s.value = m.rig_nodes[role] ?? "";
        s.onchange = () => {
          save();
          m.rig_nodes[role] = s.value || null;
          try {
            measure(m, scene);
            edited();
          } catch (error) {
            status(error);
          }
        };
        label.append(s);
        nodes.append(label);
      }
    })
    .catch((error) => (nodes.textContent = String(error)));
}
async function exportLayout(format: "yaml" | "json") {
  const text = format === "yaml" ? await call<string>(service + "yaml", data) : JSON.stringify(data, null, 2);
  const link = document.createElement("a");
  link.href = URL.createObjectURL(new Blob([text], { type: "application/" + format }));
  link.download = (data.name || "layout") + "." + format;
  link.click();
  setTimeout(() => URL.revokeObjectURL(link.href), 1000);
}
async function runs() {
  const list = await call<[number, string][]>(service + "runs");
  const root = get("run-list");
  root.textContent = list.length ? "" : "No independent simulations";
  for (const [id, name] of list) {
    const row = document.createElement("div");
    const a = document.createElement("a");
    a.href = "/?draft=" + id;
    a.textContent = "#" + id + " · " + name;
    const b = document.createElement("button");
    b.disabled = runPrefix === "/draft/" + id;
    b.textContent = b.disabled ? "Current" : "Close";
    b.onclick = async () => {
      if (!confirm("Close run #" + id + " and discard its in-memory state? Save its recording first to keep it."))
        return;
      const res = await fetch(service + "runs/" + id, { method: "DELETE" });
      if (!res.ok) status("Could not close the run");
      await runs();
    };
    row.append(a, b);
    root.append(row);
  }
}
types.forEach((layer) => select("category").add(new Option(labels[layer], layer)));
select("category").onchange = () => choose([select("category").value as Layer, 0]);
select("object").onchange = () => choose([selected[0], Number(select("object").value)]);
btn("undo").onclick = () => restore(previous, future);
btn("redo").onclick = () => restore(future, previous);
btn("insert").onclick = () => create(selected[0]);
btn("copy").onclick = () => create(selected[0], true);
btn("remove").onclick = () => {
  save();
  items(data, selected[0]).splice(selected[1], 1);
  selected = [selected[0], 0];
  edited();
};
input("project-name").onchange = () => {
  save();
  data.name = input("project-name").value;
  edited();
};
btn("save-json").onclick = () => exportLayout("json").catch(status);
btn("save-yaml").onclick = () => exportLayout("yaml").catch(status);
btn("close-studio").onclick = () => dialog.close();
input("import-layout").onchange = async () => {
  const file = input("import-layout").files?.[0];
  if (!file) return;
  try {
    load(await call<Layout>(service + "import", await file.text()));
  } catch (error) {
    status(error);
  }
  input("import-layout").value = "";
};
select("preset").onchange = async () => {
  const name = select("preset").value;
  if (name)
    try {
      load(await call<Layout>(name === "live" ? runPrefix + "/api/layout" : service + "preset/" + name));
    } catch (error) {
      status(error);
    }
  select("preset").value = "";
};
btn("start-draft").onclick = async () => {
  btn("start-draft").disabled = true;
  try {
    const id = await call<number>(service + "runs", data);
    location.assign("/?draft=" + id);
  } catch (error) {
    status(error);
    btn("start-draft").disabled = !inspection || !!inspection.report.error_count;
    await runs();
  }
};
export async function openStudio() {
  if (!loaded) {
    [defaults, data] = await Promise.all([
      call<Layout>(service + "preset/hub"),
      call<Layout>(runPrefix + "/api/layout"),
    ]);
    load(data);
  }
  dialog.showModal();
  plan.fit();
  await runs();
}
