import * as THREE from "three";
import type { Vehicle } from "./api";
import { Model, surface, texture } from "./model";

const enamel = 0xffb526;
const bright = 0xffca4e;
const frame = 0x263442;
const rubber = 0x191f27;
const steel = 0x647788;
const alloy = 0xb7c4c9;
const seat = 0x36434d;
export const ROOF = 2.14;

function wheel(body: Model, x: number, y: number, r: number, width: number, near: boolean) {
  const sign = Math.sign(y);
  body.cylinder(rubber, x, y, r, r, width, "y", near ? 24 : 8);
  if (!near) return;
  const outer = y + sign * width / 2;
  body.cylinder(0x30363c, x, outer, r, r * 0.81, 0.012, "y", 24);
  body.cylinder(alloy, x, outer + sign * 0.009, r, r * 0.62, 0.02, "y", 24);
  body.cylinder(steel, x, outer + sign * 0.022, r, r * 0.49, 0.018, "y", 20);
  body.cylinder(frame, x, outer + sign * 0.04, r, r * 0.24, 0.05, "y");
  for (let i = 0; i < 6; i++) {
    const a = i * Math.PI / 3;
    body.cylinder(alloy, x + Math.cos(a) * r * 0.36, outer + sign * 0.036,
      r + Math.sin(a) * r * 0.36, 0.012, 0.014, "y", 6);
  }
  for (const edge of [-1, 1]) body.cylinder(0x252a30, x, y + edge * width * 0.29, r, r + 0.002, 0.013, "y", 24);
}

export function steeringWheelSet(v: Vehicle) {
  const m = new Model();
  wheel(m, 0, v.chassis_width_m / 2 - 0.132, 0.225, 0.18, true);
  return m.geometry();
}

export function chassis(v: Vehicle, near: boolean) {
  const m = new Model();
  const w = v.chassis_width_m;
  const axle = v.wheelbase_m;
  const tail = axle + v.rear_overhang_m;
  const cw = v.counterweight_length_m;
  const rear = -tail + cw / 2;
  const roofX = -axle * 0.47;
  const h = ROOF;
  m.box(frame, -tail / 2 + 0.1, 0, 0.39, tail + 0.12, w * 0.76, 0.36);
  m.box(enamel, -axle / 2, 0, 0.51, axle - 0.38, w * 0.96, 0.5);
  for (const s of [-1, 1]) {
    wheel(m, 0, s * (w / 2 - 0.15), 0.289, 0.225, near);
    if (!near) wheel(m, -axle, s * (w / 2 - 0.13), 0.225, 0.19, false);
    m.box(frame, -axle * 0.88, s * w * 0.411, 1.49, 0.079, 0.075, 1.29, 0, 0.057);
    m.box(frame, -0.07, s * w * 0.411, 1.38, 0.067, 0.066, 1.53, 0, -0.105);
  }
  if (!near) {
    m.box(enamel, rear, 0, 0.79, cw, v.counterweight_width_m, 0.63);
    m.box(frame, rear, 0, 1.07, cw, w * 0.92, 0.18);
    m.box(enamel, roofX, 0, h, axle * 0.92, w * 0.94, 0.1);
    m.box(frame, roofX, 0, h + 0.055, axle * 0.58, w * 0.72, 0.018);
    m.box(frame, -axle * 0.6, 0, 0.93, axle * 0.54, w * 0.73, 0.44);
    return m.geometry();
  }

  // Cast counterweight, rear grille and paired tail lights.
  m.fillet(frame, rear, 0, 0.68, cw, v.counterweight_width_m, 0.45, 0.12);
  m.fillet(enamel, rear, 0, 0.91, cw, v.counterweight_width_m, 0.39, 0.113);
  m.fillet(frame, rear + 0.022, 0, 1.105, cw - 0.045, w * 0.95, 0.14, 0.057);
  m.box(rubber, -tail - 0.003, 0, 0.84, 0.01, w * 0.48, 0.14);
  for (let i = 0; i < 4; i++) m.box(steel, -tail - 0.011, 0, 0.8 + 0.029 * i, 0.012, w * 0.45, 0.01);
  m.cylinder(steel, -tail + 0.02, 0, 0.585, 0.059, 0.11, "x");
  m.cylinder(rubber, -tail - 0.04, 0, 0.585, 0.031, 0.012, "x");
  for (const s of [-1, 1]) {
    m.fillet(0xd6432c, -tail + 0.043, s * w * 0.315, 1.049, 0.085, 0.16, 0.074, 0.02);
    m.box(0xffebbe, -tail + 0.003, s * w * 0.282, 1.049, 0.01, 0.052, 0.052);
    m.fillet(enamel, -0.035, s * w * 0.38, 0.65, 0.61, w * 0.24, 0.115, 0.035);
    m.box(frame, -0.035, s * w * 0.389, 0.591, 0.59, w * 0.223, 0.026);
    m.box(rubber, -axle * 0.5, s * w * 0.48, 0.47, axle - 0.64, 0.044, 0.25);
    m.box(steel, -axle * 0.49, s * w * 0.46, 0.36, axle - 0.68, 0.15, 0.036);
    for (let i = 0; i < 6; i++) m.box(frame, -axle * 0.49 - 0.22 + 0.07 * i, s * w * 0.478, 0.384, 0.022, 0.096, 0.011);
    m.box(frame, -axle * 0.66, s * w * 0.48, 0.666, 0.34, 0.01, 0.063);
    for (let i = 0; i < 3; i++) m.box(bright, -axle * 0.715 + 0.06 * i, s * w * 0.488, 0.666, 0.036, 0.01, 0.06, 0, -0.33);
    m.box(enamel, -axle * 0.88, s * w * 0.435, 1.46, 0.092, 0.053, 1.26, 0, 0.057);
    m.box(frame, roofX, s * w * 0.433, h - 0.055, axle * 0.92, 0.081, 0.11);
    m.fillet(frame, -0.062, s * 0.395, h - 0.184, 0.14, 0.165, 0.114, 0.017);
    m.box(0xfff0cc, 0.01, s * 0.395, h - 0.184, 0.012, 0.13, 0.079);
    m.cylinder(alloy, -0.205, s * 0.495, 1.55, 0.016, 0.34);
    m.box(frame, -0.18, s * 0.47, 1.39, 0.074, 0.06, 0.028);
    m.box(frame, -0.18, s * 0.47, 1.72, 0.074, 0.06, 0.028);
  }

  // Operator station and slotted overhead guard.
  m.fillet(frame, -axle * 0.701, 0, 0.86, axle * 0.5, w * 0.89, 0.275, 0.072);
  m.box(rubber, -0.37, 0, 0.77, 0.53, 0.81, 0.03);
  m.fillet(seat, -axle * 0.586, 0, 1.065, 0.49, 0.52, 0.119, 0.052);
  m.fillet(rubber, -axle * 0.77, 0, 1.27, 0.102, 0.49, 0.54, 0.045, -0.14);
  m.fillet(seat, -axle * 0.74, 0, 1.29, 0.091, 0.41, 0.425, 0.04, -0.14);
  m.box(frame, -0.31, 0, 0.993, 0.087, 0.093, 0.45, 0, -0.36);
  for (let i = 0; i < 12; i++) {
    const a = i * Math.PI / 6;
    m.box(rubber, -0.402 + 0.146 * Math.cos(a), 0.146 * Math.sin(a), 1.21, 0.025, 0.084, 0.024, 0, 0, a);
  }
  m.box(frame, -0.4, 0, 1.21, 0.043, 0.29, 0.02);
  m.box(frame, -0.652, -0.336, 1.124, 0.39, 0.147, 0.18);
  for (const x of [-0.56, -0.65, -0.74]) {
    m.cylinder(steel, x, -0.336, 1.275, 0.01, 0.16);
    m.cylinder(rubber, x, -0.336, 1.363, 0.022, 0.043);
  }
  for (let j = -2; j <= 2; j++) m.box(frame, roofX, j * 0.159, h, axle * 0.89, 0.058, 0.066);
  for (const f of [-0.9, -0.51, -0.04]) m.box(frame, axle * f, 0, h, 0.069, w * 0.92, 0.081);
  m.fillet(enamel, -axle * 0.73, 0, h + 0.046, axle * 0.425, w * 0.96, 0.068, 0.029);
  for (const s of [-1, 1]) m.box(enamel, roofX, s * w * 0.457, h + 0.007, axle * 0.91, 0.049, 0.077);
  m.cylinder(frame, -axle * 0.8, 0.362, h + 0.094, 0.081, 0.038);
  return m.geometry();
}

// Local origin at the front of the mast. The rail section telescopes and
// the carriage travels independently in the incoming simulation frame.
export function lift(v: Vehicle, near: boolean) {
  const fixed = new Model(), rails = new Model(), carriage = new Model();
  const half = v.fork_spacing_m / 2 + 0.106;
  const height = v.collapsed_mast_height_m;
  for (const s of [-1, 1]) {
    fixed.box(frame, -0.128, s * half, height / 2 + 0.056, 0.132, 0.084, height - 0.112);
    rails.box(steel, -0.084, s * (half - 0.075), 0.5, 0.093, 0.064, 1);
    carriage.box(steel, v.fork_length_m * 0.45, s * v.fork_spacing_m / 2, 0.027, v.fork_length_m * 0.9, v.fork_width_m, 0.048);
    carriage.box(alloy, v.fork_length_m * 0.95, s * v.fork_spacing_m / 2, 0.022, v.fork_length_m * 0.1, v.fork_width_m, 0.024, 0, 0.129);
    carriage.box(steel, -0.016, s * v.fork_spacing_m / 2, 0.26, 0.044, v.fork_width_m, 0.5);
    if (near) {
      fixed.box(steel, -0.128, s * (half + 0.042), height / 2 + 0.056, 0.038, 0.009, height - 0.112);
      fixed.cylinder(frame, -0.147, s * 0.194, 0.642, 0.052, 1.02);
      rails.cylinder(alloy, -0.147, s * 0.194, 0.5, 0.026, 0.94);
      rails.box(rubber, -0.199, s * 0.244, 0.5, 0.016, 0.034, 0.97);
      carriage.box(frame, -0.015, s * (half + 0.07), 0.535, 0.039, 0.036, 1.05);
    }
  }
  fixed.box(frame, -0.13, 0, height - 0.062, 0.116, half * 2, 0.118);
  carriage.box(frame, -0.042, 0, 0.395, 0.079, half * 2 + 0.15, 0.165);
  if (near) {
    carriage.box(frame, -0.02, 0, 1.04, 0.046, half * 2 + 0.16, 0.046);
    for (let i = -2; i <= 2; i++) carriage.box(frame, -0.02, i * 0.14, 0.75, 0.028, 0.024, 0.55);
    carriage.box(frame, -0.058, 0, 0.099, 0.042, half * 2, 0.065);
  }
  return { fixed: fixed.geometry(), rails: rails.geometry(), carriage: carriage.geometry() };
}

export function shadowMaterial() {
  const ctx = surface(128, 96);
  ctx.filter = "blur(7px)";
  ctx.fillStyle = "#0e1a25";
  ctx.fillRect(15, 16, 98, 64);
  return new THREE.MeshBasicMaterial({ map: texture(ctx), opacity: 0.52, transparent: true, depthWrite: false });
}
