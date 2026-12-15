use ovo_schema::geom::{Aabb2, Vec2};

#[derive(Clone, Debug)]
pub struct DynamicSpatialHash {
    origin: Vec2,
    cell_size: f32,
    inv_cell_size: f32,
    cols: usize,
    rows: usize,
    cell_counts: Vec<u32>,
    cell_offsets: Vec<u32>,
    cell_cursor: Vec<u32>,
    entity_cells: Vec<u32>,
    entity_ids: Vec<u32>,
}

impl DynamicSpatialHash {
    pub fn new(bounds: Aabb2, cell_size: f32, entity_capacity: usize) -> Self {
        let size = bounds.size();
        let inv = 1.0 / cell_size.max(0.5);
        let cols = ((size.x * inv).ceil() as usize).max(1);
        let rows = ((size.y * inv).ceil() as usize).max(1);
        let total = cols * rows;
        Self {
            origin: bounds.min,
            cell_size: cell_size.max(0.5),
            inv_cell_size: inv,
            cols,
            rows,
            cell_counts: vec![0; total],
            cell_offsets: vec![0; total + 1],
            cell_cursor: vec![0; total],
            entity_cells: Vec::with_capacity(entity_capacity),
            entity_ids: Vec::with_capacity(entity_capacity),
        }
    }

    #[inline]
    fn cell_coords(&self, x: f32, y: f32) -> (usize, usize) {
        let cx = (((x - self.origin.x) * self.inv_cell_size).floor() as isize)
            .clamp(0, self.cols as isize - 1) as usize;
        let cy = (((y - self.origin.y) * self.inv_cell_size).floor() as isize)
            .clamp(0, self.rows as isize - 1) as usize;
        (cx, cy)
    }

    pub fn rebuild(&mut self, xs: &[f32], ys: &[f32]) {
        let n = xs.len();
        debug_assert_eq!(n, ys.len());
        self.cell_counts.fill(0);
        self.entity_cells.resize(n, 0);
        self.entity_ids.resize(n, 0);

        for i in 0..n {
            let (cx, cy) = self.cell_coords(xs[i], ys[i]);
            let cell = cy * self.cols + cx;
            self.entity_cells[i] = cell as u32;
            self.cell_counts[cell] += 1;
        }

        let mut acc = 0u32;
        for (i, &c) in self.cell_counts.iter().enumerate() {
            self.cell_offsets[i] = acc;
            self.cell_cursor[i] = acc;
            acc += c;
        }
        self.cell_offsets[self.cell_counts.len()] = acc;

        for i in 0..n {
            let cell = self.entity_cells[i] as usize;
            let pos = self.cell_cursor[cell] as usize;
            self.entity_ids[pos] = i as u32;
            self.cell_cursor[cell] += 1;
        }
    }

    #[inline]
    pub fn query_aabb(&self, aabb: Aabb2, mut f: impl FnMut(u32)) {
        let (x0, y0) = self.cell_coords(aabb.min.x, aabb.min.y);
        let (x1, y1) = self.cell_coords(aabb.max.x, aabb.max.y);
        for y in y0..=y1 {
            let row = y * self.cols;
            for x in x0..=x1 {
                let c = row + x;
                let s = self.cell_offsets[c] as usize;
                let e = self.cell_offsets[c + 1] as usize;
                for &id in &self.entity_ids[s..e] {
                    f(id);
                }
            }
        }
    }

    #[inline]
    pub fn query_radius(&self, center: Vec2, radius: f32, f: impl FnMut(u32)) {
        let r = Vec2::new(radius, radius);
        self.query_aabb(Aabb2::new(center - r, center + r), f);
    }

    #[inline]
    pub fn cell_size(&self) -> f32 {
        self.cell_size
    }
}
