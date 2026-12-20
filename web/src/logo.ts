const NS = "http://www.w3.org/2000/svg";

const VERTS: readonly [number, number, number][] = [
  [-1, -1, -1],
  [1, -1, -1],
  [1, 1, -1],
  [-1, 1, -1],
  [-1, -1, 1],
  [1, -1, 1],
  [1, 1, 1],
  [-1, 1, 1],
];

const FACES: readonly [number, number, number][] = [
  [-1, 0, 0],
  [1, 0, 0],
  [0, -1, 0],
  [0, 1, 0],
  [0, 0, -1],
  [0, 0, 1],
];

const EDGES: readonly [number, number, number, number][] = [
  [0, 1, 2, 4],
  [1, 5, 2, 1],
  [5, 4, 2, 5],
  [4, 0, 2, 0],
  [3, 2, 3, 4],
  [2, 6, 3, 1],
  [6, 7, 3, 5],
  [7, 3, 3, 0],
  [0, 3, 0, 4],
  [1, 2, 1, 4],
  [5, 6, 1, 5],
  [4, 7, 0, 5],
];

export function initLogoCube(): void {
  const svg = document.getElementById("logo-cube");
  if (!svg) return;
  const lines = EDGES.map(() => {
    const line = document.createElementNS(NS, "line");
    svg.appendChild(line);
    return line;
  });

  const ax = -0.56;
  const ca = Math.cos(ax);
  const sa = Math.sin(ax);
  const dist = 11;
  const scale = 5.15;
  const px = new Float32Array(8);
  const py = new Float32Array(8);
  const nz = new Float32Array(6);

  const render = (ay: number) => {
    const cy = Math.cos(ay);
    const sy = Math.sin(ay);
    for (let i = 0; i < 8; i++) {
      const [x, y, z] = VERTS[i];
      const x1 = x * cy + z * sy;
      const z1 = -x * sy + z * cy;
      const y2 = y * ca - z1 * sa;
      const z2 = y * sa + z1 * ca;
      const p = (scale * dist) / (dist - z2);
      px[i] = x1 * p;
      py[i] = y2 * p;
    }
    for (let i = 0; i < 6; i++) {
      const [x, y, z] = FACES[i];
      const z1 = -x * sy + z * cy;
      nz[i] = y * sa + z1 * ca;
    }
    for (let i = 0; i < 12; i++) {
      const [a, b, f1, f2] = EDGES[i];
      const line = lines[i];
      line.setAttribute("x1", px[a].toFixed(2));
      line.setAttribute("y1", py[a].toFixed(2));
      line.setAttribute("x2", px[b].toFixed(2));
      line.setAttribute("y2", py[b].toFixed(2));
      const vis = Math.max(nz[f1], nz[f2]) - 1 / dist;
      const t = Math.max(0, Math.min(1, (vis + 0.14) / 0.28));
      line.setAttribute("stroke-opacity", (0.18 + 0.74 * t).toFixed(2));
    }
  };

  if (matchMedia("(prefers-reduced-motion: reduce)").matches) {
    render(Math.PI / 4);
    return;
  }

  let start = 0;
  const frame = (now: number) => {
    if (!start) start = now;
    render(Math.PI / 4 + (now - start) * 0.00055);
    requestAnimationFrame(frame);
  };
  requestAnimationFrame(frame);
}
