use crate::error::SchemaError;
use crate::geom::{Aabb2, Obb2, Vec2, sqrt_f32};
use serde::{Deserialize, Serialize};

const EDT_INF: f32 = 1e15;
const EDT_INF_THRESHOLD: f32 = 1e14;
const MAX_SDF_CELLS: usize = 16_000_000;
const MM_SCALE: f32 = 1000.0;
const INV_MM_SCALE: f32 = 0.001;

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct StaticSdf2D {
    pub origin: Vec2,
    pub resolution_m: f32,
    pub inv_resolution: f32,
    pub width: usize,
    pub height: usize,
    pub dist_mm: Vec<i16>,
}

impl StaticSdf2D {
    pub fn build_from_occupancy(
        bounds: Aabb2,
        resolution_m: f32,
        solid: &[bool],
        width: usize,
        height: usize,
    ) -> Result<Self, SchemaError> {
        if width == 0 || height == 0 || width.saturating_mul(height) > MAX_SDF_CELLS {
            return Err(SchemaError::SdfGridTooLarge { width, height });
        }
        let n = width * height;
        debug_assert_eq!(solid.len(), n);

        let mut out_sq = vec![EDT_INF; n];
        let mut in_sq = vec![EDT_INF; n];
        for i in 0..n {
            if solid[i] {
                out_sq[i] = 0.0;
            } else {
                in_sq[i] = 0.0;
            }
        }

        edt_2d_inplace(&mut out_sq, width, height);
        edt_2d_inplace(&mut in_sq, width, height);

        let half_res = 0.5 * resolution_m;
        let mut dist_mm = Vec::with_capacity(n);
        for i in 0..n {
            let sd_m = if solid[i] {
                -(sqrt_f32(in_sq[i]) * resolution_m - half_res).max(0.0)
            } else {
                (sqrt_f32(out_sq[i]) * resolution_m - half_res).max(0.0)
            };
            let mm = (sd_m * MM_SCALE).clamp(i16::MIN as f32, i16::MAX as f32) as i16;
            dist_mm.push(mm);
        }

        Ok(Self {
            origin: bounds.min,
            resolution_m,
            inv_resolution: 1.0 / resolution_m,
            width,
            height,
            dist_mm,
        })
    }

    #[inline]
    pub fn cell_distance_m(&self, ix: usize, iy: usize) -> f32 {
        self.dist_mm[iy * self.width + ix] as f32 * INV_MM_SCALE
    }

    #[inline]
    pub fn sample(&self, p: Vec2) -> f32 {
        let gx = (p.x - self.origin.x) * self.inv_resolution - 0.5;
        let gy = (p.y - self.origin.y) * self.inv_resolution - 0.5;

        let max_x = (self.width - 1) as f32;
        let max_y = (self.height - 1) as f32;

        if gx < 0.0 || gy < 0.0 || gx > max_x || gy > max_y {
            let cx = gx.clamp(0.0, max_x);
            let cy = gy.clamp(0.0, max_y);
            let outside_dx = (gx - cx) * self.resolution_m;
            let outside_dy = (gy - cy) * self.resolution_m;
            let edge = self.sample_clamped(cx, cy);
            return edge.min(0.0) - sqrt_f32(outside_dx * outside_dx + outside_dy * outside_dy);
        }

        self.sample_clamped(gx, gy)
    }

    #[inline]
    fn sample_clamped(&self, gx: f32, gy: f32) -> f32 {
        let x0 = (gx.floor() as usize).min(self.width - 1);
        let y0 = (gy.floor() as usize).min(self.height - 1);
        let x1 = (x0 + 1).min(self.width - 1);
        let y1 = (y0 + 1).min(self.height - 1);
        let tx = (gx - x0 as f32).clamp(0.0, 1.0);
        let ty = (gy - y0 as f32).clamp(0.0, 1.0);

        let w = self.width;
        let d00 = self.dist_mm[y0 * w + x0] as f32;
        let d10 = self.dist_mm[y0 * w + x1] as f32;
        let d01 = self.dist_mm[y1 * w + x0] as f32;
        let d11 = self.dist_mm[y1 * w + x1] as f32;

        let a = d00 + (d10 - d00) * tx;
        let b = d01 + (d11 - d01) * tx;
        (a + (b - a) * ty) * INV_MM_SCALE
    }

    #[inline]
    pub fn sample_with_gradient(&self, p: Vec2) -> (f32, Vec2) {
        let d = self.sample(p);
        let eps = self.resolution_m;
        let dx = self.sample(Vec2::new(p.x + eps, p.y)) - self.sample(Vec2::new(p.x - eps, p.y));
        let dy = self.sample(Vec2::new(p.x, p.y + eps)) - self.sample(Vec2::new(p.x, p.y - eps));
        (d, Vec2::new(dx, dy).normalized())
    }

    #[inline]
    pub fn raycast(&self, origin: Vec2, dir: Vec2, max_dist: f32) -> f32 {
        let mut t = 0.0f32;
        let min_step = 0.25 * self.resolution_m;
        let hit_eps = 0.02f32;
        for _ in 0..96 {
            if t >= max_dist {
                return max_dist;
            }
            let p = Vec2::new(origin.x + dir.x * t, origin.y + dir.y * t);
            let d = self.sample(p);
            if d <= hit_eps {
                return (t + d).max(0.0);
            }
            t += d.max(min_step);
        }
        max_dist
    }

    #[inline]
    pub fn min_clearance_obb(&self, obb: Obb2) -> f32 {
        let ax = obb.axis_x().scale(obb.half_extents.x);
        let ay = obb.axis_y().scale(obb.half_extents.y);
        let pts = [
            obb.center,
            obb.center.sub_vec(ax).sub_vec(ay),
            obb.center.add_vec(ax).sub_vec(ay),
            obb.center.add_vec(ax).add_vec(ay),
            obb.center.sub_vec(ax).add_vec(ay),
            obb.center.add_vec(ax),
            obb.center.sub_vec(ax),
            obb.center.add_vec(ay),
            obb.center.sub_vec(ay),
        ];
        let mut min_d = f32::INFINITY;
        for p in pts {
            let d = self.sample(p);
            if d < min_d {
                min_d = d;
            }
        }
        min_d
    }

    pub fn memory_bytes(&self) -> usize {
        self.dist_mm.len() * std::mem::size_of::<i16>()
    }
}

fn edt_2d_inplace(grid: &mut [f32], width: usize, height: usize) {
    let max_dim = width.max(height);
    let mut f = vec![0.0f32; max_dim];
    let mut d = vec![0.0f32; max_dim];
    let mut v = vec![0usize; max_dim];
    let mut z = vec![0.0f32; max_dim + 1];

    for y in 0..height {
        let row_start = y * width;
        f[..width].copy_from_slice(&grid[row_start..row_start + width]);
        edt_1d(&f[..width], &mut d[..width], &mut v[..width], &mut z[..=width]);
        grid[row_start..row_start + width].copy_from_slice(&d[..width]);
    }

    for x in 0..width {
        for y in 0..height {
            f[y] = grid[y * width + x];
        }
        edt_1d(
            &f[..height],
            &mut d[..height],
            &mut v[..height],
            &mut z[..=height],
        );
        for y in 0..height {
            grid[y * width + x] = d[y];
        }
    }
}

fn edt_1d(f: &[f32], d: &mut [f32], v: &mut [usize], z: &mut [f32]) {
    let n = f.len();
    if n == 0 {
        return;
    }
    let mut k = 0usize;
    v[0] = 0;
    z[0] = f32::NEG_INFINITY;
    z[1] = f32::INFINITY;

    for q in 1..n {
        let fq = f[q];
        if fq >= EDT_INF_THRESHOLD {
            continue;
        }
        loop {
            let p = v[k];
            let fp = f[p];
            if fp >= EDT_INF_THRESHOLD {
                v[k] = q;
                z[k] = f32::NEG_INFINITY;
                z[k + 1] = f32::INFINITY;
                break;
            }
            let qf = q as f32;
            let pf = p as f32;
            let s = ((fq + qf * qf) - (fp + pf * pf)) / (2.0 * (qf - pf));
            if s <= z[k] {
                if k == 0 {
                    v[0] = q;
                    z[0] = f32::NEG_INFINITY;
                    z[1] = f32::INFINITY;
                    break;
                }
                k -= 1;
            } else {
                k += 1;
                v[k] = q;
                z[k] = s;
                z[k + 1] = f32::INFINITY;
                break;
            }
        }
    }

    let mut idx = 0usize;
    for (q, out) in d.iter_mut().enumerate().take(n) {
        let qf = q as f32;
        while z[idx + 1] < qf {
            idx += 1;
        }
        let p = v[idx];
        let fp = f[p];
        if fp >= EDT_INF_THRESHOLD {
            *out = EDT_INF;
        } else {
            let diff = qf - p as f32;
            *out = diff * diff + fp;
        }
    }
}
