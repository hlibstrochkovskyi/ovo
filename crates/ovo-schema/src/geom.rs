use bytemuck::{Pod, Zeroable};
use serde::{Deserialize, Serialize};
use std::f32::consts::{PI, TAU};

#[inline]
pub fn sin_f32(x: f32) -> f32 {
    libm::sinf(x)
}

#[inline]
pub fn cos_f32(x: f32) -> f32 {
    libm::cosf(x)
}

#[inline]
pub fn sincos_f32(x: f32) -> (f32, f32) {
    libm::sincosf(x)
}

#[inline]
pub fn tan_f32(x: f32) -> f32 {
    libm::tanf(x)
}

#[inline]
pub fn atan_f32(x: f32) -> f32 {
    libm::atanf(x)
}

#[inline]
pub fn atan2_f32(y: f32, x: f32) -> f32 {
    libm::atan2f(y, x)
}

#[inline]
pub fn sqrt_f32(x: f32) -> f32 {
    if x.is_nan() {
        return f32::NAN;
    }
    libm::sqrtf(x.max(0.0))
}

#[inline]
pub fn hypot_f32(x: f32, y: f32) -> f32 {
    libm::hypotf(x, y)
}

#[inline]
pub fn wrap_angle(a: f32) -> f32 {
    if !a.is_finite() {
        return 0.0;
    }
    let shifted = (a as f64 + std::f64::consts::PI).rem_euclid(std::f64::consts::TAU);
    let mut r = (shifted - std::f64::consts::PI) as f32;
    if r <= -PI {
        r += TAU;
    }
    r
}

#[inline]
pub fn angle_diff(target: f32, current: f32) -> f32 {
    wrap_angle(target - current)
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Serialize, Deserialize, Pod, Zeroable)]
#[repr(C)]
pub struct Vec2 {
    pub x: f32,
    pub y: f32,
}

impl Vec2 {
    pub const ZERO: Self = Self { x: 0.0, y: 0.0 };

    #[inline]
    pub const fn new(x: f32, y: f32) -> Self {
        Self { x, y }
    }

    #[inline]
    pub const fn from_array(a: [f32; 2]) -> Self {
        Self { x: a[0], y: a[1] }
    }

    #[inline]
    pub const fn to_array(self) -> [f32; 2] {
        [self.x, self.y]
    }

    #[inline]
    pub fn add_vec(self, o: Self) -> Self {
        Self::new(self.x + o.x, self.y + o.y)
    }

    #[inline]
    pub fn sub_vec(self, o: Self) -> Self {
        Self::new(self.x - o.x, self.y - o.y)
    }

    #[inline]
    pub fn scale(self, s: f32) -> Self {
        Self::new(self.x * s, self.y * s)
    }

    #[inline]
    pub fn dot(self, o: Self) -> f32 {
        self.x * o.x + self.y * o.y
    }

    #[inline]
    pub fn cross(self, o: Self) -> f32 {
        self.x * o.y - self.y * o.x
    }

    #[inline]
    pub fn perp(self) -> Self {
        Self::new(-self.y, self.x)
    }

    #[inline]
    pub fn norm_sq(self) -> f32 {
        self.x * self.x + self.y * self.y
    }

    #[inline]
    pub fn norm(self) -> f32 {
        sqrt_f32(self.norm_sq())
    }

    #[inline]
    pub fn distance_sq(self, o: Self) -> f32 {
        self.sub_vec(o).norm_sq()
    }

    #[inline]
    pub fn distance(self, o: Self) -> f32 {
        sqrt_f32(self.distance_sq(o))
    }

    #[inline]
    pub fn normalized(self) -> Self {
        let len = self.norm();
        if len > 1e-8 {
            self.scale(1.0 / len)
        } else {
            Self::ZERO
        }
    }

    #[inline]
    pub fn rotate_sincos(self, sin: f32, cos: f32) -> Self {
        Self::new(self.x * cos - self.y * sin, self.x * sin + self.y * cos)
    }

    #[inline]
    pub fn rotate(self, angle: f32) -> Self {
        let (s, c) = sincos_f32(angle);
        self.rotate_sincos(s, c)
    }

    #[inline]
    pub fn min(self, o: Self) -> Self {
        Self::new(self.x.min(o.x), self.y.min(o.y))
    }

    #[inline]
    pub fn max(self, o: Self) -> Self {
        Self::new(self.x.max(o.x), self.y.max(o.y))
    }
}

impl std::ops::Add for Vec2 {
    type Output = Self;
    #[inline]
    fn add(self, o: Self) -> Self {
        Self::new(self.x + o.x, self.y + o.y)
    }
}

impl std::ops::Sub for Vec2 {
    type Output = Self;
    #[inline]
    fn sub(self, o: Self) -> Self {
        Self::new(self.x - o.x, self.y - o.y)
    }
}

impl std::ops::Neg for Vec2 {
    type Output = Self;
    #[inline]
    fn neg(self) -> Self {
        Self::new(-self.x, -self.y)
    }
}

impl std::ops::Mul<f32> for Vec2 {
    type Output = Self;
    #[inline]
    fn mul(self, s: f32) -> Self {
        Self::new(self.x * s, self.y * s)
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Serialize, Deserialize, Pod, Zeroable)]
#[repr(C)]
pub struct Pose2D {
    pub x: f32,
    pub y: f32,
    pub yaw: f32,
}

impl Pose2D {
    #[inline]
    pub const fn new(x: f32, y: f32, yaw: f32) -> Self {
        Self { x, y, yaw }
    }

    #[inline]
    pub const fn position(self) -> Vec2 {
        Vec2::new(self.x, self.y)
    }

    #[inline]
    pub fn to_world(self, local: Vec2) -> Vec2 {
        let (s, c) = sincos_f32(self.yaw);
        self.position().add_vec(local.rotate_sincos(s, c))
    }

    #[inline]
    pub fn to_local(self, world: Vec2) -> Vec2 {
        let (s, c) = sincos_f32(self.yaw);
        world.sub_vec(self.position()).rotate_sincos(-s, c)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize, Pod, Zeroable)]
#[repr(C)]
pub struct Aabb2 {
    pub min: Vec2,
    pub max: Vec2,
}

impl Aabb2 {
    pub const EMPTY: Self = Self {
        min: Vec2::new(f32::INFINITY, f32::INFINITY),
        max: Vec2::new(f32::NEG_INFINITY, f32::NEG_INFINITY),
    };

    #[inline]
    pub const fn new(min: Vec2, max: Vec2) -> Self {
        Self { min, max }
    }

    #[inline]
    pub fn from_center_half(center: Vec2, half: Vec2) -> Self {
        Self {
            min: center.sub_vec(half),
            max: center.add_vec(half),
        }
    }

    #[inline]
    pub fn include_point(&mut self, p: Vec2) {
        self.min = self.min.min(p);
        self.max = self.max.max(p);
    }

    #[inline]
    pub fn include_aabb(&mut self, other: Self) {
        self.min = self.min.min(other.min);
        self.max = self.max.max(other.max);
    }

    #[inline]
    pub fn expand(self, margin: f32) -> Self {
        let m = Vec2::new(margin, margin);
        Self {
            min: self.min.sub_vec(m),
            max: self.max.add_vec(m),
        }
    }

    #[inline]
    pub fn center(self) -> Vec2 {
        Vec2::new(
            0.5 * (self.min.x + self.max.x),
            0.5 * (self.min.y + self.max.y),
        )
    }

    #[inline]
    pub fn size(self) -> Vec2 {
        self.max.sub_vec(self.min)
    }

    #[inline]
    pub fn contains(self, p: Vec2) -> bool {
        p.x >= self.min.x && p.x <= self.max.x && p.y >= self.min.y && p.y <= self.max.y
    }

    #[inline]
    pub fn intersects(self, o: Self) -> bool {
        self.min.x <= o.max.x
            && self.max.x >= o.min.x
            && self.min.y <= o.max.y
            && self.max.y >= o.min.y
    }

    #[inline]
    pub fn distance_sq_to_point(self, p: Vec2) -> f32 {
        let dx = if p.x < self.min.x {
            self.min.x - p.x
        } else if p.x > self.max.x {
            p.x - self.max.x
        } else {
            0.0
        };
        let dy = if p.y < self.min.y {
            self.min.y - p.y
        } else if p.y > self.max.y {
            p.y - self.max.y
        } else {
            0.0
        };
        dx * dx + dy * dy
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize, Pod, Zeroable)]
#[repr(C)]
pub struct Obb2 {
    pub center: Vec2,
    pub half_extents: Vec2,
    pub cos: f32,
    pub sin: f32,
}

impl Obb2 {
    #[inline]
    pub fn new(center: Vec2, half_extents: Vec2, yaw: f32) -> Self {
        let (sin, cos) = sincos_f32(yaw);
        Self {
            center,
            half_extents,
            cos,
            sin,
        }
    }

    #[inline]
    pub fn from_sincos(center: Vec2, half_extents: Vec2, sin: f32, cos: f32) -> Self {
        Self {
            center,
            half_extents,
            cos,
            sin,
        }
    }

    #[inline]
    pub fn from_local_box(pose: Pose2D, min_x: f32, max_x: f32, min_y: f32, max_y: f32) -> Self {
        let (sin, cos) = sincos_f32(pose.yaw);
        let local_center = Vec2::new(0.5 * (min_x + max_x), 0.5 * (min_y + max_y));
        let half = Vec2::new(0.5 * (max_x - min_x).abs(), 0.5 * (max_y - min_y).abs());
        Self {
            center: pose
                .position()
                .add_vec(local_center.rotate_sincos(sin, cos)),
            half_extents: half,
            cos,
            sin,
        }
    }

    #[inline]
    pub fn axis_x(self) -> Vec2 {
        Vec2::new(self.cos, self.sin)
    }

    #[inline]
    pub fn axis_y(self) -> Vec2 {
        Vec2::new(-self.sin, self.cos)
    }

    #[inline]
    pub fn corners(self) -> [Vec2; 4] {
        let ax = self.axis_x().scale(self.half_extents.x);
        let ay = self.axis_y().scale(self.half_extents.y);
        [
            self.center.sub_vec(ax).sub_vec(ay),
            self.center.add_vec(ax).sub_vec(ay),
            self.center.add_vec(ax).add_vec(ay),
            self.center.sub_vec(ax).add_vec(ay),
        ]
    }

    #[inline]
    pub fn aabb(self) -> Aabb2 {
        let ex = self.half_extents.x * self.cos.abs() + self.half_extents.y * self.sin.abs();
        let ey = self.half_extents.x * self.sin.abs() + self.half_extents.y * self.cos.abs();
        Aabb2::from_center_half(self.center, Vec2::new(ex, ey))
    }

    #[inline]
    pub fn contains_point(self, p: Vec2) -> bool {
        let d = p.sub_vec(self.center);
        let lx = d.x * self.cos + d.y * self.sin;
        let ly = -d.x * self.sin + d.y * self.cos;
        lx.abs() <= self.half_extents.x && ly.abs() <= self.half_extents.y
    }

    #[inline]
    pub fn signed_distance_to_point(self, p: Vec2) -> f32 {
        let d = p.sub_vec(self.center);
        let lx = (d.x * self.cos + d.y * self.sin).abs() - self.half_extents.x;
        let ly = (-d.x * self.sin + d.y * self.cos).abs() - self.half_extents.y;
        let ox = lx.max(0.0);
        let oy = ly.max(0.0);
        sqrt_f32(ox * ox + oy * oy) + lx.max(ly).min(0.0)
    }

    #[inline]
    pub fn intersects_obb(self, other: Self) -> bool {
        let d = other.center.sub_vec(self.center);
        let ax0 = self.axis_x();
        let ax1 = self.axis_y();
        let bx0 = other.axis_x();
        let bx1 = other.axis_y();

        let r00 = ax0.dot(bx0).abs();
        let r01 = ax0.dot(bx1).abs();
        let r10 = ax1.dot(bx0).abs();
        let r11 = ax1.dot(bx1).abs();

        let t0 = d.dot(ax0);
        if t0.abs() > self.half_extents.x + other.half_extents.x * r00 + other.half_extents.y * r01
        {
            return false;
        }
        let t1 = d.dot(ax1);
        if t1.abs() > self.half_extents.y + other.half_extents.x * r10 + other.half_extents.y * r11
        {
            return false;
        }
        let s0 = d.dot(bx0);
        if s0.abs() > other.half_extents.x + self.half_extents.x * r00 + self.half_extents.y * r10 {
            return false;
        }
        let s1 = d.dot(bx1);
        s1.abs() <= other.half_extents.y + self.half_extents.x * r01 + self.half_extents.y * r11
    }

    #[inline]
    pub fn intersects_circle(self, center: Vec2, radius: f32) -> bool {
        self.signed_distance_to_point(center) <= radius
    }

    #[inline]
    pub fn intersects_aabb(self, aabb: Aabb2) -> bool {
        let half = aabb.size().scale(0.5);
        self.intersects_obb(Self::from_sincos(aabb.center(), half, 0.0, 1.0))
    }
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Polygon2 {
    pub vertices: Vec<Vec2>,
    pub aabb: Aabb2,
}

impl Polygon2 {
    pub fn new(mut vertices: Vec<Vec2>) -> Option<Self> {
        if vertices.len() < 3 {
            return None;
        }
        if vertices
            .iter()
            .any(|v| !v.x.is_finite() || !v.y.is_finite())
        {
            return None;
        }
        let area = signed_area_f64(&vertices);
        if !area.is_finite() || area.abs() < 1e-5 {
            return None;
        }
        if area < 0.0 {
            vertices.reverse();
        }
        if polygon_self_intersects(&vertices) {
            return None;
        }
        let mut aabb = Aabb2::EMPTY;
        for &v in &vertices {
            aabb.include_point(v);
        }
        Some(Self { vertices, aabb })
    }

    pub fn from_arrays(pts: &[[f32; 2]]) -> Option<Self> {
        Self::new(pts.iter().copied().map(Vec2::from_array).collect())
    }

    pub fn contains_point(&self, p: Vec2) -> bool {
        if !self.aabb.contains(p) {
            return false;
        }
        let n = self.vertices.len();
        let mut inside = false;
        let mut j = n - 1;
        for i in 0..n {
            let vi = self.vertices[i];
            let vj = self.vertices[j];
            if point_on_segment(p, vj, vi, 1e-5) {
                return true;
            }
            let intersects = ((vi.y > p.y) != (vj.y > p.y))
                && (p.x < (vj.x - vi.x) * (p.y - vi.y) / (vj.y - vi.y) + vi.x);
            if intersects {
                inside = !inside;
            }
            j = i;
        }
        inside
    }

    pub fn distance_to_boundary(&self, p: Vec2) -> f32 {
        let n = self.vertices.len();
        let mut min_sq = f32::INFINITY;
        for i in 0..n {
            let a = self.vertices[i];
            let b = self.vertices[(i + 1) % n];
            let d = point_segment_distance_sq(p, a, b);
            if d < min_sq {
                min_sq = d;
            }
        }
        sqrt_f32(min_sq)
    }

    pub fn contains_obb(&self, obb: Obb2) -> bool {
        if !self.aabb.intersects(obb.aabb()) {
            return false;
        }
        if !self.contains_point(obb.center) {
            return false;
        }
        let corners = obb.corners();
        for c in corners {
            if !self.contains_point(c) {
                return false;
            }
        }
        for k in 0..4 {
            let mid = corners[k].add_vec(corners[(k + 1) % 4]).scale(0.5);
            if !self.contains_point(mid) {
                return false;
            }
        }
        for &v in &self.vertices {
            if obb.signed_distance_to_point(v) < -1e-4 {
                return false;
            }
        }
        let n = self.vertices.len();
        for i in 0..n {
            let a = self.vertices[i];
            let b = self.vertices[(i + 1) % n];
            let edge_mid = a.add_vec(b).scale(0.5);
            if obb.signed_distance_to_point(edge_mid) < -1e-4 {
                return false;
            }
            for k in 0..4 {
                let c0 = corners[k];
                let c1 = corners[(k + 1) % 4];
                if segments_strictly_intersect(a, b, c0, c1) {
                    return false;
                }
            }
        }
        true
    }

    pub fn intersects_obb(&self, obb: Obb2) -> bool {
        if !self.aabb.intersects(obb.aabb()) {
            return false;
        }
        let corners = obb.corners();
        for c in corners {
            if self.contains_point(c) {
                return true;
            }
        }
        for &v in &self.vertices {
            if obb.contains_point(v) {
                return true;
            }
        }
        let n = self.vertices.len();
        for i in 0..n {
            let a = self.vertices[i];
            let b = self.vertices[(i + 1) % n];
            for k in 0..4 {
                let c0 = corners[k];
                let c1 = corners[(k + 1) % 4];
                if segments_intersect(a, b, c0, c1) {
                    return true;
                }
            }
        }
        false
    }
}

pub fn signed_area(verts: &[Vec2]) -> f32 {
    signed_area_f64(verts) as f32
}

pub fn signed_area_f64(verts: &[Vec2]) -> f64 {
    let n = verts.len();
    let mut sum = 0.0f64;
    for i in 0..n {
        let a = verts[i];
        let b = verts[(i + 1) % n];
        sum += (a.x as f64) * (b.y as f64) - (a.y as f64) * (b.x as f64);
    }
    0.5 * sum
}

fn polygon_self_intersects(verts: &[Vec2]) -> bool {
    let n = verts.len();
    for i in 0..n {
        let a = verts[i];
        let b = verts[(i + 1) % n];
        for j in (i + 2)..n {
            if i == 0 && j == n - 1 {
                continue;
            }
            let c = verts[j];
            let d = verts[(j + 1) % n];
            if segments_intersect(a, b, c, d) {
                return true;
            }
        }
    }
    false
}

#[inline]
pub fn point_segment_distance_sq(p: Vec2, a: Vec2, b: Vec2) -> f32 {
    let ab = b.sub_vec(a);
    let len_sq = ab.norm_sq();
    if len_sq < 1e-12 {
        return p.distance_sq(a);
    }
    let t = (p.sub_vec(a).dot(ab) / len_sq).clamp(0.0, 1.0);
    let proj = a.add_vec(ab.scale(t));
    p.distance_sq(proj)
}

#[inline]
fn point_on_segment(p: Vec2, a: Vec2, b: Vec2, eps: f32) -> bool {
    point_segment_distance_sq(p, a, b) <= eps * eps
}

#[inline]
fn segments_strictly_intersect(a: Vec2, b: Vec2, c: Vec2, d: Vec2) -> bool {
    let ab = b.sub_vec(a);
    let cd = d.sub_vec(c);
    let d1 = ab.cross(c.sub_vec(a));
    let d2 = ab.cross(d.sub_vec(a));
    let d3 = cd.cross(a.sub_vec(c));
    let d4 = cd.cross(b.sub_vec(c));
    ((d1 > 1e-6 && d2 < -1e-6) || (d1 < -1e-6 && d2 > 1e-6))
        && ((d3 > 1e-6 && d4 < -1e-6) || (d3 < -1e-6 && d4 > 1e-6))
}

#[inline]
pub fn segments_intersect(a: Vec2, b: Vec2, c: Vec2, d: Vec2) -> bool {
    let ab = b.sub_vec(a);
    let cd = d.sub_vec(c);
    let d1 = ab.cross(c.sub_vec(a));
    let d2 = ab.cross(d.sub_vec(a));
    let d3 = cd.cross(a.sub_vec(c));
    let d4 = cd.cross(b.sub_vec(c));
    if ((d1 > 0.0 && d2 < 0.0) || (d1 < 0.0 && d2 > 0.0))
        && ((d3 > 0.0 && d4 < 0.0) || (d3 < 0.0 && d4 > 0.0))
    {
        return true;
    }
    point_on_segment(c, a, b, 1e-5)
        || point_on_segment(d, a, b, 1e-5)
        || point_on_segment(a, c, d, 1e-5)
        || point_on_segment(b, c, d, 1e-5)
}
