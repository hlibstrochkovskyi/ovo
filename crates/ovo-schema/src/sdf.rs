use crate::error::SchemaError;
use crate::geom::{Aabb2, Obb2, Vec2, sqrt_f32};
use serde::{Deserialize, Serialize};

const EDT_INF: f64 = 1e18;
const EDT_INF_THRESHOLD: f64 = 1e17;
pub const MAX_SDF_CELLS: usize = 16_000_000;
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
    #[serde(default)]
    pub(crate) upright_only: Vec<u64>,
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
        if solid.len() != n {
            return Err(SchemaError::InvalidDimension(
                "occupancy_len",
                solid.len() as f32,
            ));
        }
        if !resolution_m.is_finite() || resolution_m <= 0.0 {
            return Err(SchemaError::InvalidDimension(
                "sdf_resolution_m",
                resolution_m,
            ));
        }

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

        let res64 = resolution_m as f64;
        let corner_bias = 0.5 * std::f64::consts::SQRT_2 * res64;
        let mut dist_mm = Vec::with_capacity(n);
        for i in 0..n {
            let sd_m = if solid[i] {
                -(libm::sqrt(in_sq[i]) * res64 - 0.5 * res64).max(0.0)
            } else {
                (libm::sqrt(out_sq[i]) * res64 - corner_bias).max(0.0)
            };
            let mm = ((sd_m as f32) * MM_SCALE).clamp(i16::MIN as f32, i16::MAX as f32) as i16;
            dist_mm.push(mm);
        }

        Ok(Self {
            origin: bounds.min,
            resolution_m,
            inv_resolution: 1.0 / resolution_m,
            width,
            height,
            dist_mm,
            upright_only: Vec::new(),
        })
    }

    #[inline]
    pub fn cell_distance_m(&self, ix: usize, iy: usize) -> f32 {
        self.dist_mm[iy * self.width + ix] as f32 * INV_MM_SCALE
    }

    #[inline]
    pub fn sample(&self, p: Vec2) -> f32 {
        if !p.x.is_finite() || !p.y.is_finite() {
            return -100.0;
        }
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
        let dir_n = dir.normalized();
        if dir_n.norm_sq() < 0.5 || !max_dist.is_finite() || max_dist <= 0.0 {
            return 0.0;
        }
        let mut t = 0.0f32;
        let min_step = 0.35 * self.resolution_m;
        let hit_eps = 0.02f32;
        let max_iters = ((max_dist / min_step).ceil() as usize).clamp(64, 512);
        for _ in 0..max_iters {
            if t >= max_dist {
                return max_dist;
            }
            let p = Vec2::new(origin.x + dir_n.x * t, origin.y + dir_n.y * t);
            let d = self.sample(p);
            if d <= hit_eps {
                return (t + d).clamp(0.0, max_dist);
            }
            t += d.max(min_step);
        }
        t.min(max_dist)
    }

    #[inline]
    pub fn min_clearance_obb(&self, obb: Obb2) -> f32 {
        self.clearance(obb, false)
    }

    pub(crate) fn clearance(&self, obb: Obb2, skip_uprights: bool) -> f32 {
        let center_d = self.sample(obb.center);
        let radius = obb.half_extents.norm();
        let lower = center_d - radius - self.resolution_m;
        if lower > 0.15 || (center_d <= 0.0 && !skip_uprights) {
            return if center_d <= 0.0 { center_d } else { lower };
        }
        let bounds = obb.aabb();
        let min = bounds.min.sub_vec(self.origin).scale(self.inv_resolution);
        let max = bounds.max.sub_vec(self.origin).scale(self.inv_resolution);
        if min.x < 0.0 || min.y < 0.0 || max.x >= self.width as f32 || max.y >= self.height as f32 {
            return -self.resolution_m;
        }
        let margin = 0.16;
        let pad = (margin * self.inv_resolution).ceil() as usize + 1;
        let x0 = (min.x as usize).saturating_sub(pad);
        let y0 = (min.y as usize).saturating_sub(pad);
        let x1 = (max.x as usize + pad).min(self.width - 1);
        let y1 = (max.y as usize + pad).min(self.height - 1);
        let half = self.resolution_m * 0.5;
        let cell_projection = half * (obb.sin.abs() + obb.cos.abs());
        let mut clearance = margin;
        for y in y0..=y1 {
            let row = &self.dist_mm[y * self.width..(y + 1) * self.width];
            for (dx, &d) in row[x0..=x1].iter().enumerate() {
                if d > 0 {
                    continue;
                }
                let index = y * self.width + x0 + dx;
                if skip_uprights
                    && self
                        .upright_only
                        .get(index / 64)
                        .is_some_and(|bits| bits & (1 << (index % 64)) != 0)
                {
                    continue;
                }
                let center = self.origin.add_vec(
                    Vec2::new((x0 + dx) as f32 + 0.5, y as f32 + 0.5).scale(self.resolution_m),
                );
                let delta = center.sub_vec(obb.center);
                let separation =
                    (delta.dot(obb.axis_x()).abs() - obb.half_extents.x - cell_projection)
                        .max(delta.dot(obb.axis_y()).abs() - obb.half_extents.y - cell_projection)
                        .max(bounds.min.x - center.x - half)
                        .max(center.x - bounds.max.x - half)
                        .max(bounds.min.y - center.y - half)
                        .max(center.y - bounds.max.y - half);
                clearance = clearance.min(separation);
                if clearance <= 0.0 {
                    return clearance;
                }
            }
        }
        clearance
    }

    pub fn memory_bytes(&self) -> usize {
        self.dist_mm.len() * std::mem::size_of::<i16>()
            + self.upright_only.len() * std::mem::size_of::<u64>()
    }
}

fn edt_2d_inplace(grid: &mut [f64], width: usize, height: usize) {
    let max_dim = width.max(height);
    let mut f = vec![0.0f64; max_dim];
    let mut d = vec![0.0f64; max_dim];
    let mut v = vec![0usize; max_dim];
    let mut z = vec![0.0f64; max_dim + 1];

    for y in 0..height {
        let row_start = y * width;
        f[..width].copy_from_slice(&grid[row_start..row_start + width]);
        edt_1d(
            &f[..width],
            &mut d[..width],
            &mut v[..width],
            &mut z[..=width],
        );
        grid[row_start..row_start + width].copy_from_slice(&d[..width]);
    }

    let mut transposed = vec![0.0f64; width * height];
    const TILE: usize = 32;
    let mut y0 = 0;
    while y0 < height {
        let y_end = (y0 + TILE).min(height);
        let mut x0 = 0;
        while x0 < width {
            let x_end = (x0 + TILE).min(width);
            for y in y0..y_end {
                let row = y * width;
                for x in x0..x_end {
                    transposed[x * height + y] = grid[row + x];
                }
            }
            x0 += TILE;
        }
        y0 += TILE;
    }

    for x in 0..width {
        let col_start = x * height;
        f[..height].copy_from_slice(&transposed[col_start..col_start + height]);
        edt_1d(
            &f[..height],
            &mut d[..height],
            &mut v[..height],
            &mut z[..=height],
        );
        transposed[col_start..col_start + height].copy_from_slice(&d[..height]);
    }

    let mut x0 = 0;
    while x0 < width {
        let x_end = (x0 + TILE).min(width);
        let mut y0 = 0;
        while y0 < height {
            let y_end = (y0 + TILE).min(height);
            for x in x0..x_end {
                let col = x * height;
                for y in y0..y_end {
                    grid[y * width + x] = transposed[col + y];
                }
            }
            y0 += TILE;
        }
        x0 += TILE;
    }
}

fn edt_1d(f: &[f64], d: &mut [f64], v: &mut [usize], z: &mut [f64]) {
    let n = f.len();
    if n == 0 {
        return;
    }
    let mut k = 0usize;
    v[0] = 0;
    z[0] = f64::NEG_INFINITY;
    z[1] = f64::INFINITY;

    for (q, &fq) in f.iter().enumerate().skip(1) {
        if fq >= EDT_INF_THRESHOLD {
            continue;
        }
        loop {
            let p = v[k];
            let fp = f[p];
            if fp >= EDT_INF_THRESHOLD {
                v[k] = q;
                z[k] = f64::NEG_INFINITY;
                z[k + 1] = f64::INFINITY;
                break;
            }
            let qf = q as f64;
            let pf = p as f64;
            let s = 0.5 * (qf + pf) + (fq - fp) / (2.0 * (qf - pf));
            if s <= z[k] {
                if k == 0 {
                    v[0] = q;
                    z[0] = f64::NEG_INFINITY;
                    z[1] = f64::INFINITY;
                    break;
                }
                k -= 1;
            } else {
                k += 1;
                v[k] = q;
                z[k] = s;
                z[k + 1] = f64::INFINITY;
                break;
            }
        }
    }

    let mut idx = 0usize;
    for (q, out) in d.iter_mut().enumerate().take(n) {
        let qf = q as f64;
        while z[idx + 1] < qf {
            idx += 1;
        }
        let p = v[idx];
        let fp = f[p];
        if fp >= EDT_INF_THRESHOLD {
            *out = EDT_INF;
        } else {
            let diff = qf - p as f64;
            *out = diff * diff + fp;
        }
    }
}
