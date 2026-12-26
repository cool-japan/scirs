//! A space tree for the Barnes-Hut approximation of the repulsive forces in t-SNE
//!
//! A cell is the bounding box of its points. It is divided at the middle of every axis, so that a
//! cell has up to `2^D` children (a quadtree in two dimensions, an octree in three). Seen from a
//! point outside, a cell that is small compared with its distance counts as one heavy point at the
//! mean of its points.

use super::kernel;
use scirs2_core::ndarray::Array2;

/// A cell with at most this many points is not divided
const LEAF_SIZE: usize = 4;

/// One cell: the points `order[start..end]`
#[derive(Debug, Clone)]
struct Cell<const D: usize> {
    start: usize,
    end: usize,
    /// Mean of the points
    mean: [f64; D],
    /// Longest side of the bounding box
    size: f64,
    /// The children lie one after the other; an empty range is a leaf
    first_child: usize,
    n_children: usize,
}

/// Space tree over the rows of an embedding with `D` columns
#[derive(Debug, Clone)]
pub(super) struct SpatialTree<const D: usize> {
    points: Vec<[f64; D]>,
    /// The points in the order of the cells
    order: Vec<usize>,
    /// Where a point stands in `order`
    position: Vec<usize>,
    cells: Vec<Cell<D>>,
}

impl<const D: usize> SpatialTree<D> {
    /// Build the tree. The first `D` columns of `embedding` are the coordinates; they have to be
    /// finite.
    pub(super) fn new(embedding: &Array2<f64>) -> Self {
        let n = embedding.nrows();
        let points: Vec<[f64; D]> = (0..n)
            .map(|i| std::array::from_fn(|k| embedding[[i, k]]))
            .collect();
        let mut tree = SpatialTree {
            points,
            order: (0..n).collect(),
            position: vec![0; n],
            cells: Vec::new(),
        };
        if n > 0 {
            let root = tree.cell(0, n).0;
            tree.cells.push(root);
        }
        // Every cell appends its children, so this visits all of them. There is no recursion,
        // because the depth depends on the data.
        let mut next = 0;
        while next < tree.cells.len() {
            tree.divide(next);
            next += 1;
        }
        for (place, &i) in tree.order.iter().enumerate() {
            tree.position[i] = place;
        }
        tree
    }

    /// The cell over `order[start..end]`, and the middle of its bounding box
    fn cell(&self, start: usize, end: usize) -> (Cell<D>, [f64; D]) {
        let mut low = [f64::INFINITY; D];
        let mut high = [f64::NEG_INFINITY; D];
        let mut sum = [0.0; D];
        for &i in &self.order[start..end] {
            for (k, &v) in self.points[i].iter().enumerate() {
                low[k] = low[k].min(v);
                high[k] = high[k].max(v);
                sum[k] += v;
            }
        }
        let count = (end - start) as f64;
        let size = (0..D).map(|k| high[k] - low[k]).fold(0.0, f64::max);
        let cell = Cell {
            start,
            end,
            mean: sum.map(|s| s / count),
            size,
            first_child: 0,
            n_children: 0,
        };
        (
            cell,
            std::array::from_fn(|k| low[k] + (high[k] - low[k]) / 2.0),
        )
    }

    /// Divide the cell with the number `at`, unless it is small or its points are all the same
    fn divide(&mut self, at: usize) {
        let (start, end) = (self.cells[at].start, self.cells[at].end);
        if end - start <= LEAF_SIZE || self.cells[at].size <= 0.0 {
            return;
        }
        let middle = self.cell(start, end).1;
        let part = |p: &[f64; D]| -> usize {
            (0..D).fold(0, |bits, k| bits | (usize::from(p[k] > middle[k]) << k))
        };
        let mut members: Vec<Vec<usize>> = vec![Vec::new(); 1 << D];
        for &i in &self.order[start..end] {
            members[part(&self.points[i])].push(i);
        }
        if members.iter().any(|m| m.len() == end - start) {
            // The points differ in the last bit only, the middle does not separate them.
            return;
        }
        let first_child = self.cells.len();
        let mut from = start;
        for m in members.iter().filter(|m| !m.is_empty()) {
            let to = from + m.len();
            self.order[from..to].copy_from_slice(m);
            let child = self.cell(from, to).0;
            self.cells.push(child);
            from = to;
        }
        self.cells[at].first_child = first_child;
        self.cells[at].n_children = self.cells.len() - first_child;
    }

    /// The sums over all other points `j` of `w`, and of `w * u * (y_i - y_j)`, where `u` and `w`
    /// are the factors of [`kernel`].
    ///
    /// A cell counts as one point if its size is less than `angle` times its distance; with
    /// `angle = 0` the sums are exact.
    pub(super) fn repulsion(&self, i: usize, angle: f64, dof: f64) -> (Vec<f64>, f64) {
        let y = self.points[i];
        let place = self.position[i];
        let mut force = vec![0.0; D];
        let mut sum_w = 0.0;
        let mut add = |other: &[f64; D], count: f64| {
            let diff: [f64; D] = std::array::from_fn(|k| y[k] - other[k]);
            let (u, w) = kernel(diff.iter().map(|v| v * v).sum(), dof);
            sum_w += count * w;
            for (f, v) in force.iter_mut().zip(diff) {
                *f += count * w * u * v;
            }
        };
        let mut open = vec![0];
        while let Some(at) = open.pop() {
            let cell = &self.cells[at];
            let inside = (cell.start..cell.end).contains(&place);
            if !inside {
                let d2: f64 = (0..D).map(|k| (y[k] - cell.mean[k]).powi(2)).sum();
                if cell.size * cell.size < angle * angle * d2 {
                    add(&cell.mean, (cell.end - cell.start) as f64);
                    continue;
                }
            }
            if cell.n_children == 0 {
                for &j in self.order[cell.start..cell.end].iter().filter(|&&j| j != i) {
                    add(&self.points[j], 1.0);
                }
            } else {
                open.extend(cell.first_child..cell.first_child + cell.n_children);
            }
        }
        (force, sum_w)
    }
}
