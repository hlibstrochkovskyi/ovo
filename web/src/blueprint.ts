import type { Vec2 } from "./api";

export type Fields = Record<string, unknown>;
export type Item = Fields & {
  id?: string;
  polygon?: Vec2[];
  boundary_polygon?: Vec2[];
  center?: Vec2;
  position?: Vec2;
  origin?: Vec2;
  start?: Vec2;
  end?: Vec2;
  yaw_deg?: number;
  direction_deg?: number;
  approach_yaw_deg?: number;
  width_m?: number;
  depth_m?: number;
  radius_m?: number;
  slot_count?: number;
  slot_pitch_m?: number;
  depth_slots?: number;
  lane_width_m?: number;
  kind?: string;
};
export const labels = {
  building: "Building",
  zones: "Zones",
  exclusions: "Exclusions",
  pillars: "Columns",
  highways: "Roads",
  docks: "Docks",
  staging_lanes: "Staging lanes",
  explicit_racks: "Rack rows",
  chargers: "Chargers",
  parking_bays: "Parking",
  vehicle_catalog: "Vehicle models",
  fleet: "Fleet groups",
  pallet_catalog: "Pallets",
  traffic_policy: "Traffic policy",
  addressing: "Addressing",
};
export type Layer = keyof typeof labels;
export type Layout = Record<
  Exclude<Layer, "building" | "traffic_policy" | "addressing" | "pillars" | "exclusions">,
  Item[]
> & {
  name: string;
  building: Item & { boundary_polygon: Vec2[]; pillars: Item[]; exclusions: Item[] };
  traffic_policy: Item;
  addressing: Item;
  sdf_resolution_m: number;
};
export type Selection = [Layer, number];
export type Inspection = {
  bays: Vec2[][];
  aisles: Vec2[][];
  rack_slots: number;
  trucks: number;
  report: {
    required_ast_m: number;
    error_count: number;
    warning_count: number;
    unreachable_bays: number;
    issues: { message: string; severity: string; position: { x: number; y: number } }[];
  };
};
export function items(data: Layout, layer: Layer): Item[] {
  if (layer === "building" || layer === "traffic_policy" || layer === "addressing") return [data[layer]];
  if (layer === "pillars" || layer === "exclusions") return data.building[layer];
  return data[layer];
}
export function points(item: Item): Vec2[] {
  if (item.boundary_polygon) return item.boundary_polygon;
  if (item.polygon) return item.polygon;
  if (item.start && item.end) return [item.start, item.end];
  const p = item.center ?? item.position ?? item.origin;
  return p ? [p] : [];
}
const attrs = (v: Vec2[]) => v.map((p) => p.join(",")).join(" ");
type Drag = { start: Vec2; last: Vec2; original: Vec2[]; pan: boolean; handle: number; moved: boolean };
type Draw = "building" | "zones" | "exclusions" | "highways";
export class Blueprint {
  private center: Vec2 = [0, 0];
  private width = 120;
  private draw?: Draw;
  private vertices: Vec2[] = [];
  private drag?: Drag;
  private unit = 0.1;
  private root = document.querySelector<SVGSVGElement>("#blueprint")!;
  private finish = document.getElementById("finish") as HTMLButtonElement;
  private cancel = document.getElementById("cancel-draw")!;
  constructor(
    private state: () => { data: Layout; selected: Selection; inspection?: Inspection },
    private select: (s: Selection) => void,
    private save: () => void,
    private changed: () => void,
    private add: (mode: Draw, p: Vec2[]) => void,
  ) {
    const svg = this.root;
    svg.onwheel = (e) => {
      e.preventDefault();
      const p = this.pos(e, false);
      const next = Math.max(4, Math.min(3000, this.width * Math.exp(e.deltaY * 0.001)));
      this.center = [
        p[0] + ((this.center[0] - p[0]) * next) / this.width,
        p[1] + ((this.center[1] - p[1]) * next) / this.width,
      ];
      this.width = next;
      this.paint();
    };
    svg.onpointerdown = (e) => {
      if (e.button === 2) return;
      const pan = e.button === 1 || e.shiftKey;
      const p = this.pos(e, !pan);
      if (this.draw && !pan) {
        if (!this.vertices.length || this.vertices.at(-1)!.some((n, i) => n !== p[i])) this.vertices.push(p);
        if (this.draw === "highways" && this.vertices.length === 2) this.commit();
        this.paint();
        return;
      }
      const target = e.target as SVGElement;
      const ref = target.closest<SVGElement>("[data-object]")?.dataset.object;
      const handle = Number(target.dataset.handle ?? -1);
      const moving = !pan && (handle >= 0 || !!ref);
      if (ref && moving) {
        const [layer, index] = ref.split(":");
        this.select([layer as Layer, Number(index)]);
      }
      const {
        data,
        selected: [l, i],
      } = this.state();
      svg.setPointerCapture(e.pointerId);
      this.drag = {
        start: p,
        last: p,
        original: structuredClone(points(items(data, l)[i] ?? {})),
        pan: !moving,
        handle,
        moved: false,
      };
    };
    svg.onpointermove = (e) => {
      const d = this.drag;
      const p = this.pos(e, !d?.pan);
      document.getElementById("pointer-pos")!.textContent = "X " + p[0].toFixed(2) + "   Y " + p[1].toFixed(2) + " m";
      if (!d) return;
      if (d.pan) {
        this.center[0] += d.start[0] - p[0];
        this.center[1] += d.start[1] - p[1];
      } else {
        if (p[0] === d.last[0] && p[1] === d.last[1]) return;
        if (!d.moved) this.save();
        d.moved = true;
        d.last = p;
        const {
          data,
          selected: [l, i],
        } = this.state();
        points(items(data, l)[i]).forEach((q, index) => {
          if (d.handle !== -1 && index !== d.handle) return;
          for (let a = 0; a < 2; a++)
            q[a] = d.handle === -1 ? Number((d.original[index][a] + p[a] - d.start[a]).toFixed(5)) : p[a];
        });
      }
      this.paint();
    };
    svg.onpointerup = svg.onpointercancel = () => {
      if (this.drag?.moved) this.changed();
      this.drag = undefined;
    };
    this.finish.onclick = () => this.commit();
    this.cancel.onclick = () => this.mode();
    for (const [id, key] of Object.entries({
      boundary: "building",
      zone: "zones",
      exclusion: "exclusions",
      highway: "highways",
    }))
      document.getElementById("draw-" + id)!.onclick = () => this.mode(key as Draw);
    document.getElementById("fit-draft")!.onclick = () => this.fit();
    new ResizeObserver(() => {
      if (svg.clientWidth) this.paint();
    }).observe(svg);
  }
  private pos(e: MouseEvent, snap: boolean): Vec2 {
    const box = this.root.getBoundingClientRect();
    const inc = Number((document.getElementById("grid") as HTMLSelectElement).value);
    const val = (v: number) => (snap ? Number((Math.round(v / inc) * inc).toFixed(4)) : v);
    return [
      val(this.center[0] + (e.clientX - box.left - box.width / 2) * this.unit),
      val(this.center[1] - (e.clientY - box.top - box.height / 2) * this.unit),
    ];
  }
  private commit() {
    if (!this.draw || this.vertices.length < (this.draw === "highways" ? 2 : 3)) return;
    this.add(this.draw, this.vertices);
    this.mode();
  }
  mode(mode?: Draw) {
    this.draw = mode;
    this.vertices = [];
    this.finish.hidden = !mode || mode === "highways";
    this.cancel.hidden = !mode;
    this.paint();
  }
  fit() {
    const boundary = this.state().data.building.boundary_polygon;
    if (!boundary.length) return;
    const x = boundary.map((p) => p[0]),
      y = boundary.map((p) => p[1]);
    this.center = [(Math.max(...x) + Math.min(...x)) / 2, (Math.max(...y) + Math.min(...y)) / 2];
    this.width =
      Math.max(
        10,
        Math.max(...x) - Math.min(...x),
        ((Math.max(...y) - Math.min(...y)) * this.root.clientWidth) / Math.max(1, this.root.clientHeight),
      ) * 1.12;
    this.paint();
  }
  focus(p: Vec2) {
    this.center = [...p];
    this.width = 24;
    this.paint();
  }
  paint() {
    if (!this.root.clientWidth) return;
    const {
      data,
      selected: [layer, index],
      inspection,
    } = this.state();
    const u = (this.unit = this.width / this.root.clientWidth);
    const h = this.root.clientHeight * u;
    const [cx, cy] = this.center;
    this.root.setAttribute("viewBox", [cx - this.width / 2, -cy - h / 2, this.width, h].join(" "));
    const step = u > 0.3 ? 10 : u > 0.09 ? 5 : u > 0.02 ? 1 : 0.25;
    let s = `<defs><pattern id="grid-lines" width="${step}" height="${step}" patternUnits="userSpaceOnUse"><path d="M0 ${step}V0H${step}" stroke="#476077" stroke-width="${u}" fill="none"/></pattern>
      <pattern id="hatch" width=".7" height=".7" patternUnits="userSpaceOnUse" patternTransform="rotate(45)"><path d="M0 0V.7" stroke="#fd8660" stroke-width=".28"/></pattern></defs>
      <g transform="scale(1,-1)" stroke-width="${u * 1.35}" stroke-linejoin="round">
      <polygon points="${attrs(data.building.boundary_polygon)}" stroke="#b6cfdf" fill="#213446"/>
      <rect x="${cx - this.width / 2}" y="${cy - h / 2}" width="${this.width}" height="${h}" fill="url(#grid-lines)"/>`;
    const groups: Layer[] = [
      "zones",
      "highways",
      "exclusions",
      "explicit_racks",
      "staging_lanes",
      "parking_bays",
      "docks",
      "chargers",
      "pillars",
    ];
    const active = "#ffbf50";
    for (const l of groups) {
      items(data, l).forEach((a, i) => {
        const selected = l === layer && i === index;
        const pts = points(a);
        if (!pts.length) return;
        const [x, y] = pts[0];
        const tint = selected
          ? active
          : (
              {
                zones: "#59c8d8",
                highways: "#7fb7e7",
                exclusions: "#fb9a68",
                pillars: "#ef8ca2",
                chargers: "#8fe2ba",
                docks: a.kind === "inbound" ? "#4ddbb5" : "#77b6ff",
                parking_bays: "#88a1b6",
                staging_lanes: "#c99ffe",
                explicit_racks: "#8ccdd5",
              } as Partial<Record<Layer, string>>
            )[l];
        s += `<g data-object="${l}:${i}" stroke="${tint}" fill="${tint}" fill-opacity=".29">`;
        if (a.polygon)
          s += `<polygon points="${attrs(pts)}" fill="${l === "exclusions" ? "url(#hatch)" : tint}" fill-opacity="${l === "exclusions" ? 1 : 0.1}"/>`;
        else if (a.start && a.end) {
          const dx = a.end[0] - x,
            dy = a.end[1] - y,
            len = Math.hypot(dx, dy);
          s += `<g transform="translate(${x} ${y}) rotate(${(Math.atan2(dy, dx) * 180) / Math.PI})"><path d="M0 0H${len}" stroke-width="${a.width_m}" opacity=".18"/><path d="M0 0H${len}" stroke-dasharray="1 .6"/><path d="M${len / 2 - 1} .65l1 -.65 -1 -.65${a.bidirectional ? "m-1 0l-1 .65 1 .65" : ""}" fill="none"/></g>`;
        } else if (a.radius_m) s += `<circle cx="${x}" cy="${y}" r="${a.radius_m}"/>`;
        else {
          const rack = a.rack as Fields | undefined;
          const depth =
            a.depth_m ??
            (rack
              ? Number(rack.rack_depth_m)
              : a.depth_slots
                ? a.depth_slots * (a.slot_pitch_m ?? 1)
                : l === "parking_bays"
                  ? 3
                  : 1.75);
          const width =
            a.width_m ??
            a.lane_width_m ??
            (rack
              ? Number(a.bay_count) * Number(rack.bay_width_m)
              : a.slot_count
                ? a.slot_count * (a.slot_pitch_m ?? 1)
                : 1.55);
          const angle = a.yaw_deg ?? a.direction_deg ?? a.approach_yaw_deg ?? 0;
          const w = l === "pillars" || rack ? width : depth,
            b = l === "pillars" || rack ? depth : width;
          s += `<g transform="translate(${x} ${y}) rotate(${angle})"><rect x="${a.origin ? 0 : -w / 2}" y="${-b / 2}" width="${w}" height="${b}"/>${l === "pillars" ? "" : '<path d="M-.2 -.32L.31 0 -.2 .32" fill="none"/>'}</g>`;
        }
        s += "</g>";
      });
      if (l === "zones" && inspection) {
        s += '<g pointer-events="none" fill="#7aaabe" fill-opacity=".52" stroke="none">';
        for (const bay of inspection.bays) s += `<polygon points="${attrs(bay)}"/>`;
        for (const lane of inspection.aisles)
          s += `<polyline points="${attrs(lane)}" stroke="#59899c" stroke-dasharray=".65 .55"/>`;
        s += "</g>";
      }
    }
    const selected = items(data, layer)[index];
    if (selected && !this.draw)
      points(selected).forEach(([x, y], i) => {
        s += `<circle data-handle="${i}" cx="${x}" cy="${y}" r="${u * 5}" fill="#101821" stroke="${active}" stroke-width="${u * 2}"/>`;
      });
    for (const issue of inspection?.report.issues ?? [])
      s += `<circle cx="${issue.position.x}" cy="${issue.position.y}" r="${6 * u}" fill="#e5564266" stroke="#ff8266" pointer-events="none"/>`;
    if (this.draw)
      s += `<polyline points="${attrs(this.vertices)}" stroke="${active}" fill="none"/>${this.vertices.map(([x, y]) => `<circle cx="${x}" cy="${y}" r="${4 * u}" fill="${active}"/>`).join("")}`;
    this.root.innerHTML = s + "</g>";
    this.finish.disabled = this.vertices.length < 3;
    document.getElementById("plan-help")!.textContent = this.draw
      ? labels[this.draw] + " · Click to add vertices · " + this.vertices.length + " points"
      : `Grid ${step} m · Drag to move · Shift + drag to pan · Wheel to zoom`;
  }
}
