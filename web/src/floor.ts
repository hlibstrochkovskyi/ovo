import * as THREE from "three";
import type { Pose, Vec2, World } from "./api";
import { surface, texture } from "./model";

const white = "#e9eeec";
const yellow = "#f4c768";
const teal = "#117e75";
const blue = "#3466a1";
const zones: Record<string, string> = {
  storage_parametric: "#a5b1b8", inbound_dock: "#99bfba", outbound_dock: "#a1b6ca",
  staging: "#c5bca4", charging: "#94bac2", parking: "#9ba9b2", highway: "#bfc9cd", auto_port: "#b3afbf",
};

// A pair of opposing rack faces locates an aisle without assuming a global
// grid or a fixed aisle width. Skip custom addresses without that pairing.
function aisleEnds(slots: World["slots"]) {
  const aisles = new Map<string, Map<number, { left?: Vec2; right?: Vec2; yaw: number }>>();
  for (let i = 0; i < slots.kind.length; i++) {
    if (slots.kind[i] !== 0 || slots.z[i] !== 0) continue;
    const match = /^(.+-A[0-9]+)-B([0-9]+)([LR])-L00-P00$/.exec(slots.address[i]);
    if (!match) continue;
    const [, id, index, side] = match;
    if (!aisles.has(id)) aisles.set(id, new Map());
    const row = aisles.get(id)!;
    const bay = Number(index);
    if (!row.has(bay)) row.set(bay, { yaw: 0 });
    const pair = row.get(bay)!;
    pair[side === "L" ? "left" : "right"] = [slots.x[i], slots.y[i]];
    if (side === "R") pair.yaw = slots.yaw[i] + Math.PI / 2;
  }
  const ends = [];
  for (const [key, row] of aisles) {
    const id = key.slice(key.lastIndexOf("-") + 1);
    for (const bay of new Set([Math.min(...row.keys()), Math.max(...row.keys())])) {
      const { left, right, yaw } = row.get(bay)!;
      if (!left || !right) continue;
      ends.push({ id, x: (left[0] + right[0]) / 2, y: (left[1] + right[1]) / 2, yaw });
    }
  }
  return ends;
}

// Bake the plan in metres once. Markings, joints and contact shading then
// cost one texture sample, even with hundreds of bays and parking spaces.
function plan(world: World) {
  const [[x0, y0], [x1, y1]] = world.bounds;
  const w = x1 - x0, h = y1 - y0;
  const density = Math.min(48, 4096 / Math.max(w, h));
  const ctx = surface(Math.ceil(w * density), Math.ceil(h * density));
  const sx = ctx.canvas.width / w, sy = ctx.canvas.height / h;
  ctx.setTransform(sx, 0, 0, -sy, -x0 * sx, y1 * sy);
  ctx.fillStyle = "#b4bec3";
  ctx.fillRect(x0, y0, w, h);
  for (const zone of world.zones) {
    ctx.fillStyle = zones[zone.kind] ?? "#bfc9cd";
    ctx.fillRect(...zone.min, zone.max[0] - zone.min[0], zone.max[1] - zone.min[1]);
  }

  const line = (x: number, y: number, u: number, v: number, width: number, ink: string) => {
    ctx.beginPath();
    ctx.moveTo(x, y);
    ctx.lineTo(u, v);
    ctx.strokeStyle = ink;
    ctx.lineWidth = width;
    ctx.stroke();
  };
  const at = (pose: Pick<Pose, "x" | "y" | "yaw">) => {
    ctx.save();
    ctx.translate(pose.x, pose.y);
    ctx.rotate(pose.yaw);
  };
  const label = (id: string, x: number, y: number, size: number, ink: string, width: number) => {
    ctx.save();
    ctx.translate(x, y);
    ctx.rotate(Math.PI / 2);
    ctx.scale(1, -1);
    ctx.textAlign = "center";
    ctx.textBaseline = "middle";
    ctx.font = "bold 64px sans-serif";
    ctx.scale(size / 64, size / 64);
    ctx.fillStyle = ink;
    ctx.fillText(id, 0, 0, width * 64 / size);
    ctx.restore();
  };
  for (let x = Math.ceil(x0 / 5) * 5; x < x1; x += 5) line(x, y0, x, y1, 0.023, "#293d4d55");
  for (let y = Math.ceil(y0 / 5) * 5; y < y1; y += 5) line(x0, y, x1, y, 0.023, "#293d4d55");
  ctx.setLineDash([0.58, 0.46]);
  for (const [ax, ay, bx, by] of world.lanes) line(ax, ay, bx, by, 0.069, "#f7f9f8c0");
  ctx.setLineDash([]);
  ctx.beginPath();
  for (const [x, y] of world.boundary) ctx.lineTo(x, y);
  ctx.closePath();
  ctx.strokeStyle = "#526371";
  ctx.lineWidth = 0.48;
  ctx.stroke();

  const shade = surface(144, 96);
  shade.fillStyle = "#1a2e3b";
  shade.filter = "blur(9px)";
  shade.fillRect(18, 19, 108, 58);
  for (const bay of world.bays) {
    const [a, b] = bay.half;
    ctx.save();
    ctx.translate(...bay.center);
    ctx.rotate(bay.yaw);
    ctx.globalAlpha = 0.31;
    ctx.drawImage(shade.canvas, -1.32 * a, -1.5 * b, a * 3.27, b * 5.25);
    ctx.globalAlpha = 0.61;
    ctx.drawImage(shade.canvas, -1.36 * a, -2.04 * b, a * 2.92, b * 4.46);
    ctx.globalAlpha = 1;
    ctx.fillStyle = "#586a76";
    ctx.fillRect(-a, -b, 2 * a, 2 * b);
    ctx.fillStyle = "#6b7b84";
    ctx.fillRect(-a + 0.09, -b + 0.12, 2 * a - 0.18, 2 * b - 0.24);
    for (const side of [-1, 1]) {
      const y = side * (b + 0.13);
      line(-a, y, a, y, 0.059, yellow);
    }
    ctx.restore();
  }
  for (const end of aisleEnds(world.slots)) {
    at(end);
    ctx.rotate(-Math.PI / 2);
    ctx.fillStyle = "#526674";
    ctx.fillRect(-0.57, -1.32, 1.14, 2.64);
    label(end.id, 0, 0, 0.88, white, 2.34);
    ctx.restore();
  }
  for (const pose of [...world.parking, ...world.chargers]) {
    const charging = pose.kind === "charger";
    at(pose);
    ctx.fillStyle = charging ? "#5d9fa7" : "#7f909c";
    ctx.fillRect(-1.9, -0.96, 3.65, 1.92);
    ctx.lineWidth = 0.069;
    ctx.strokeStyle = white;
    ctx.strokeRect(-1.93, -0.99, 3.71, 1.98);
    line(-1.78, -0.88, -1.78, 0.88, 0.14, charging ? "#94f3f5" : yellow);
    ctx.fillStyle = charging ? "#176976" : "#54697a";
    ctx.fillRect(1.78, -1.025, 0.59, 2.05);
    ctx.restore();
  }
  for (const pose of world.docks) {
    const ink = pose.kind === "inbound" ? teal : blue;
    at(pose);
    ctx.globalAlpha = 0.48;
    ctx.drawImage(shade.canvas, 0.42, -3.64, 2.19, 7.28);
    ctx.globalAlpha = 1;
    ctx.fillStyle = ink + "48";
    ctx.fillRect(-1.8, -2.34, 3.4, 4.68);
    ctx.strokeStyle = ink;
    ctx.lineWidth = 0.102;
    ctx.strokeRect(-1.8, -2.34, 3.4, 4.68);
    ctx.fillStyle = ink;
    ctx.fillRect(-2.87, -2.39, 1.07, 4.78);
    label(pose.id, -2.33, 0, 0.81, "#ffffff", 4.37);
    for (const side of [-1, 1]) {
      const y = side * 2.66;
      for (let x = -2.6; x < 1.45; x += 0.42) line(x, y - 0.18, x + 0.26, y + 0.18, 0.134, ink);
    }
    ctx.restore();
  }
  const slots = world.slots;
  for (let i = 0; i < slots.kind.length; i++) {
    if (!slots.kind[i] || slots.z[i] > 0) continue;
    ctx.save();
    ctx.translate(slots.x[i], slots.y[i]);
    ctx.rotate(slots.yaw[i]);
    ctx.strokeStyle = slots.kind[i] === 1 ? "#566c81" : white;
    ctx.lineWidth = 0.061;
    ctx.strokeRect(-world.pallet.length_m / 2, -world.pallet.width_m / 2, world.pallet.length_m, world.pallet.width_m);
    ctx.restore();
  }
  return texture(ctx);
}

export function floor(world: World) {
  const boundary = new THREE.Shape(world.boundary.map(([x, y]) => new THREE.Vector2(x, y)));
  const top = new THREE.ShapeGeometry(boundary);
  const [[x0, y0], [x1, y1]] = world.bounds;
  const { position, uv } = top.attributes;
  for (let i = 0; i < position.count; i++) {
    uv.setXY(i, (position.getX(i) - x0) / (x1 - x0), (position.getY(i) - y0) / (y1 - y0));
  }
  const slab = new THREE.ExtrudeGeometry(boundary, { depth: 0.42, bevelEnabled: false }).translate(0, 0, -0.425);
  // Keep only the side faces. A second coplanar top flickers at overview distances.
  slab.setDrawRange(slab.groups[1].start, slab.groups[1].count);
  return new THREE.Group().add(
    new THREE.Mesh(slab, new THREE.MeshLambertMaterial({ color: 0x637787 })),
    new THREE.Mesh(top, new THREE.MeshBasicMaterial({ map: plan(world) })),
  );
}
