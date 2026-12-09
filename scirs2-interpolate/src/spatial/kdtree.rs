//! Exact k-d tree for nearest-neighbour, k-nearest-neighbour and radius queries.
//!
//! This is the one k-d tree of the crate.  It stores every point in exactly one leaf bucket, keeps
//! the bounding box of every node, and answers
//!
//! * [`nearest_neighbor`](KdTree::nearest_neighbor),
//! * [`k_nearest_neighbors`](KdTree::k_nearest_neighbors) (with an optional distance bound in
//!   [`k_nearest_neighbors_optimized`](KdTree::k_nearest_neighbors_optimized)),
//! * radius queries ([`points_within_radius`](KdTree::points_within_radius)),
//!
//! exactly: the distances are the values of the documented formula bit for bit and the answer
//! does not depend on the leaf size.  See [`search_common`](super::search_common) for the full
//! contract (tie rule: smallest index wins; radius boundary included; NaN is an error; empty
//! trees, `k = 0` and `k > n` are defined).
//!
//! Besides the default Euclidean distance the tree supports the Manhattan, Chebyshev, general
//! Minkowski and squared Euclidean distances ([`Metric`]) and per-coordinate scales
//! ([`KdTree::with_scaling`]), i.e. weighted metrics such as `sqrt(sum (s_k (a_k - b_k))^2)`.
//!
//! # Construction
//!
//! A node splits its points at the median position along the coordinate with the largest
//! (scaled) spread; a node whose points all coincide, or that holds at most `leaf_size` points,
//! is a leaf.  The tree is therefore balanced (depth `log2(n / leaf_size)`), except that a leaf
//! of identical points can be larger than `leaf_size`.  Construction is `O(n log n)`.
//!
//! # Search
//!
//! Queries traverse the tree with an explicit stack, nearest child first.  A subtree is skipped
//! only when the distance from the query to its bounding box *strictly exceeds* the current k-th
//! distance (or the radius); equal distances are visited because a point at the k-th distance can
//! still win by its index.  The bound is computed with the same operations as a distance to a
//! point, so by monotonicity of rounding it never exceeds the computed distance of any point
//! inside; no tolerance is involved.  For uniformly distributed low-dimensional data a query
//! visits `O(log n)` leaves ([`QueryStats`] counts the work).
//!
//! # SciPy
//!
//! | here | `scipy.spatial.cKDTree` |
//! |---|---|
//! | `k_nearest_neighbors(q, k)` | `query(q, k)`; nearest first; fewer entries instead of `inf` padding when `k > n`; ties by smallest index (SciPy: unspecified) |
//! | `nearest_neighbor(q)` | `query(q, 1)` |
//! | `points_within_radius(q, r)` | `query_ball_point(q, r, return_sorted=True)` with the distances; the boundary `d == r` is included (as in SciPy) |
//! | `k_nearest_neighbors_optimized(q, k, Some(d))` | `query(q, k, distance_upper_bound=d)` but the bound is inclusive (`d_i <= d`), SciPy's is exclusive (`d_i < d`) |
//! | `Metric::{Manhattan, Euclidean, Chebyshev, Minkowski(p)}` | `p = 1, 2, inf, p` |
//! | `with_scaling(.., scales)` | scaling the data and the query by `scales` before building |
//!
//! # Example
//!
//! ```rust
//! use scirs2_core::ndarray::Array2;
//! use scirs2_interpolate::spatial::kdtree::KdTree;
//!
//! let points = Array2::from_shape_vec((5, 2), vec![
//!     0.0, 0.0,
//!     1.0, 0.0,
//!     0.0, 1.0,
//!     1.0, 1.0,
//!     0.5, 0.5,
//! ]).expect("shape");
//! let kdtree = KdTree::new(points).expect("build");
//!
//! let (idx, distance) = kdtree.nearest_neighbor(&[0.6, 0.6]).expect("query");
//! assert_eq!(idx, 4);
//! assert!((distance - 0.02_f64.sqrt()).abs() < 1e-15);
//!
//! // two corners are equally far from (0.5, 0.0): the smaller index comes first
//! let two = kdtree.k_nearest_neighbors(&[0.5, 0.0], 2).expect("query");
//! assert_eq!(two[0].0, 0);
//! assert_eq!(two[1].0, 1);
//! ```

use scirs2_core::ndarray::{Array2, ArrayBase, ArrayView1, Data, Ix2};
use scirs2_core::numeric::Float;
use std::fmt::Debug;

use super::metric::{Kernel, Metric};
use super::search_common::{
    check_finite_data, check_max_distance, check_query, check_radius, sort_neighbours,
    KnnCollector, QueryStats,
};
use crate::error::{InterpolateError, InterpolateResult};

/// A node: the points `order[start..end]`; children are `0` for a leaf (the root is never a
/// child).
#[derive(Debug, Clone)]
struct KdNode {
    start: usize,
    end: usize,
    left: usize,
    right: usize,
}

/// Exact k-d tree; see the [module documentation](self).
#[derive(Debug, Clone)]
pub struct KdTree<F>
where
    F: Float,
{
    /// The points, row-major (standard layout)
    points: Array2<F>,
    /// Point indices; every node owns a contiguous range
    order: Vec<usize>,
    nodes: Vec<KdNode>,
    /// Bounding boxes: lower corner of node `i` at `2 i dim`, upper corner at `(2 i + 1) dim`
    boxes: Vec<F>,
    kernel: Kernel<F>,
    dim: usize,
    leaf_size: usize,
}

impl<F> KdTree<F>
where
    F: Float,
{
    /// Builds a tree with the default leaf size (10) and the Euclidean distance.
    ///
    /// # Errors
    ///
    /// Zero-dimensional points or a non-finite coordinate.  A point set with zero rows is
    /// accepted and gives an empty tree.
    pub fn new<S>(points: ArrayBase<S, Ix2>) -> InterpolateResult<Self>
    where
        S: Data<Elem = F>,
    {
        Self::with_leaf_size(points, 10)
    }

    /// Builds a tree with at most `leaf_size` points per leaf (`leaf_size >= 1`) and the
    /// Euclidean distance.
    ///
    /// # Errors
    ///
    /// `leaf_size == 0`, zero-dimensional points or a non-finite coordinate.
    pub fn with_leaf_size<S>(points: ArrayBase<S, Ix2>, leaf_size: usize) -> InterpolateResult<Self>
    where
        S: Data<Elem = F>,
    {
        Self::build(points, leaf_size, Metric::Euclidean, &[])
    }

    /// Builds a tree for another distance function.
    ///
    /// See [`Metric`] for the formulas; the reported distances, the radius of radius queries and
    /// `max_distance` are all in the units of that distance.
    pub fn with_metric<S>(
        points: ArrayBase<S, Ix2>,
        leaf_size: usize,
        metric: Metric,
    ) -> InterpolateResult<Self>
    where
        S: Data<Elem = F>,
    {
        Self::build(points, leaf_size, metric, &[])
    }

    /// Builds a tree for a weighted distance: coordinate `k` of every difference is multiplied by
    /// `scales[k]` (finite and positive) before the metric is applied, e.g. `Euclidean` gives
    /// `sqrt(sum (scales[k] (a_k - b_k))^2)`.  Queries are given in the original, unscaled
    /// coordinates.
    pub fn with_scaling<S>(
        points: ArrayBase<S, Ix2>,
        leaf_size: usize,
        metric: Metric,
        scales: &[F],
    ) -> InterpolateResult<Self>
    where
        S: Data<Elem = F>,
    {
        if scales.is_empty() {
            return Err(InterpolateError::InvalidValue(
                "scales must have one entry per coordinate".to_string(),
            ));
        }
        Self::build(points, leaf_size, metric, scales)
    }

    fn build<S>(
        points: ArrayBase<S, Ix2>,
        leaf_size: usize,
        metric: Metric,
        scales: &[F],
    ) -> InterpolateResult<Self>
    where
        S: Data<Elem = F>,
    {
        if leaf_size == 0 {
            return Err(InterpolateError::InvalidValue(
                "leaf_size must be at least 1".to_string(),
            ));
        }
        let dim = points.ncols();
        if dim == 0 {
            return Err(InterpolateError::InvalidValue(
                "Points must have at least one coordinate".to_string(),
            ));
        }
        let points: Array2<F> = points.as_standard_layout().into_owned();
        check_finite_data(points.iter().copied(), "Points array")?;
        let kernel = Kernel::new(metric, dim, scales)?;
        let n = points.nrows();
        let mut tree = Self {
            points,
            order: (0..n).collect(),
            nodes: Vec::new(),
            boxes: Vec::new(),
            kernel,
            dim,
            leaf_size,
        };
        if n > 0 {
            tree.nodes.reserve(2 * n / leaf_size + 1);
            tree.build_node(0, n);
        }
        Ok(tree)
    }

    /// Row `i` of the point array.
    #[inline]
    fn row(&self, i: usize) -> &[F] {
        match self.points.as_slice() {
            Some(flat) => &flat[i * self.dim..(i + 1) * self.dim],
            // unreachable: the constructor stores the points in standard layout
            None => &[],
        }
    }

    fn build_node(&mut self, start: usize, end: usize) -> usize {
        let id = self.nodes.len();
        let dim = self.dim;
        let mut low = vec![F::infinity(); dim];
        let mut high = vec![F::neg_infinity(); dim];
        for &index in &self.order[start..end] {
            let point = self.row(index);
            for k in 0..dim {
                if point[k] < low[k] {
                    low[k] = point[k];
                }
                if point[k] > high[k] {
                    high[k] = point[k];
                }
            }
        }
        let mut split = 0;
        let mut widest = F::zero();
        for k in 0..dim {
            let extent = self.kernel.extent(k, low[k], high[k]);
            if extent > widest {
                widest = extent;
                split = k;
            }
        }
        self.boxes.extend_from_slice(&low);
        self.boxes.extend_from_slice(&high);
        self.nodes.push(KdNode {
            start,
            end,
            left: 0,
            right: 0,
        });
        if end - start > self.leaf_size && widest > F::zero() {
            let mid = start + (end - start) / 2;
            {
                let flat = self.points.as_slice().unwrap_or(&[]);
                self.order[start..end].select_nth_unstable_by(mid - start, |&a, &b| {
                    flat[a * dim + split]
                        .partial_cmp(&flat[b * dim + split])
                        .unwrap_or(std::cmp::Ordering::Equal)
                        .then(a.cmp(&b))
                });
            }
            let left = self.build_node(start, mid);
            let right = self.build_node(mid, end);
            self.nodes[id].left = left;
            self.nodes[id].right = right;
        }
        id
    }

    /// Lower bound (reported units) of the distance from `query` to the points of node `id`.
    #[inline]
    fn node_bound(&self, id: usize, query: &[F]) -> F {
        let low = &self.boxes[2 * id * self.dim..(2 * id + 1) * self.dim];
        let high = &self.boxes[(2 * id + 1) * self.dim..(2 * id + 2) * self.dim];
        self.kernel.box_distance(query, low, high)
    }

    // ------------------------------------------------------------------ accessors

    /// Number of points.
    pub fn len(&self) -> usize {
        self.points.nrows()
    }

    /// `true` for a tree built from zero points.
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Dimension of the points.
    pub fn dim(&self) -> usize {
        self.dim
    }

    /// The points the tree was built from (row `i` is the point with index `i`).
    pub fn points(&self) -> &Array2<F> {
        &self.points
    }

    /// Maximum number of points of a leaf (a leaf of identical points can be larger).
    pub fn leaf_size(&self) -> usize {
        self.leaf_size
    }

    /// The distance function of the tree.
    pub fn metric(&self) -> Metric {
        self.kernel.metric()
    }

    /// The per-coordinate scales of the distance (all ones for an unscaled tree).
    pub fn scales(&self) -> &[F] {
        self.kernel.scales()
    }

    /// The distance of the tree between two points, by the formula of the module documentation.
    ///
    /// # Errors
    ///
    /// A point of the wrong dimension.
    pub fn distance(&self, a: &[F], b: &[F]) -> InterpolateResult<F> {
        if a.len() != self.dim || b.len() != self.dim {
            return Err(InterpolateError::DimensionMismatch(format!(
                "Points must have dimension {}",
                self.dim
            )));
        }
        Ok(self.kernel.distance(a, b))
    }

    // ------------------------------------------------------------------ queries

    /// The nearest point to `query` as `(index, distance)`; among equidistant points the one
    /// with the smallest index.
    ///
    /// # Errors
    ///
    /// Wrong query dimension, a non-finite query coordinate, or an empty tree.
    pub fn nearest_neighbor(&self, query: &[F]) -> InterpolateResult<(usize, F)> {
        self.nearest_neighbor_with_stats(query).map(|(r, _)| r)
    }

    /// [`nearest_neighbor`](Self::nearest_neighbor) together with the work counters.
    pub fn nearest_neighbor_with_stats(
        &self,
        query: &[F],
    ) -> InterpolateResult<((usize, F), QueryStats)> {
        check_query(query, self.dim, "KD-tree")?;
        if self.is_empty() {
            return Err(InterpolateError::InvalidState(
                "KD-tree is empty".to_string(),
            ));
        }
        let mut stats = QueryStats::default();
        let found = self.search_knn(query, 1, None, &mut stats);
        match found.first() {
            Some(&(idx, d)) => Ok(((idx, d), stats)),
            None => Err(InterpolateError::InvalidState(
                "KD-tree is empty".to_string(),
            )),
        }
    }

    /// The `k` nearest points as `(index, distance)`, nearest first, ordered by
    /// `(distance, index)`.  `k = 0` gives an empty list, `k > len()` returns every point.
    ///
    /// # Errors
    ///
    /// Wrong query dimension or a non-finite query coordinate.  An empty tree answers with an
    /// empty list.
    pub fn k_nearest_neighbors(&self, query: &[F], k: usize) -> InterpolateResult<Vec<(usize, F)>> {
        self.k_nearest_neighbors_with_stats(query, k)
            .map(|(r, _)| r)
    }

    /// [`k_nearest_neighbors`](Self::k_nearest_neighbors) together with the work counters.
    pub fn k_nearest_neighbors_with_stats(
        &self,
        query: &[F],
        k: usize,
    ) -> InterpolateResult<(Vec<(usize, F)>, QueryStats)> {
        check_query(query, self.dim, "KD-tree")?;
        let mut stats = QueryStats::default();
        let found = self.search_knn(query, k, None, &mut stats);
        Ok((found, stats))
    }

    /// The `k` nearest points whose distance is at most `max_distance` (inclusive), as
    /// [`k_nearest_neighbors`](Self::k_nearest_neighbors); `None` means no bound.  The bound
    /// prunes the search from the start.
    ///
    /// # Errors
    ///
    /// As `k_nearest_neighbors`, and a negative or NaN `max_distance`.
    pub fn k_nearest_neighbors_optimized(
        &self,
        query: &[F],
        k: usize,
        max_distance: Option<F>,
    ) -> InterpolateResult<Vec<(usize, F)>> {
        check_query(query, self.dim, "KD-tree")?;
        check_max_distance(max_distance)?;
        let mut stats = QueryStats::default();
        Ok(self.search_knn(query, k, max_distance, &mut stats))
    }

    /// All points whose distance to `query` is at most `radius` (boundary included), as
    /// `(index, distance)` ordered by `(distance, index)`.  `radius = 0` returns the points that
    /// coincide with the query, `radius = +inf` every point.
    ///
    /// # Errors
    ///
    /// Wrong query dimension, a non-finite query coordinate, a negative or NaN radius.  An empty
    /// tree answers with an empty list.
    pub fn points_within_radius(
        &self,
        query: &[F],
        radius: F,
    ) -> InterpolateResult<Vec<(usize, F)>> {
        self.points_within_radius_with_stats(query, radius)
            .map(|(r, _)| r)
    }

    /// [`points_within_radius`](Self::points_within_radius) together with the work counters.
    pub fn points_within_radius_with_stats(
        &self,
        query: &[F],
        radius: F,
    ) -> InterpolateResult<(Vec<(usize, F)>, QueryStats)> {
        check_query(query, self.dim, "KD-tree")?;
        check_radius(radius)?;
        let mut stats = QueryStats::default();
        let mut results = Vec::new();
        if !self.is_empty() {
            let mut stack = vec![0_usize];
            while let Some(id) = stack.pop() {
                if self.node_bound(id, query) > radius {
                    continue;
                }
                stats.nodes_visited += 1;
                let node = &self.nodes[id];
                if node.left == 0 {
                    stats.leaves_visited += 1;
                    for &index in &self.order[node.start..node.end] {
                        let d = self.kernel.distance(self.row(index), query);
                        stats.distance_evaluations += 1;
                        if d <= radius {
                            results.push((index, d));
                        }
                    }
                } else {
                    stack.push(node.right);
                    stack.push(node.left);
                }
            }
        }
        sort_neighbours(&mut results);
        Ok((results, stats))
    }

    /// Alias of [`points_within_radius`](Self::points_within_radius).
    pub fn radius_neighbors(&self, query: &[F], radius: F) -> InterpolateResult<Vec<(usize, F)>> {
        self.points_within_radius(query, radius)
    }

    /// [`radius_neighbors`](Self::radius_neighbors) for a query given as an array view (the view
    /// need not be contiguous).
    pub fn radius_neighbors_view(
        &self,
        query: &ArrayView1<F>,
        radius: F,
    ) -> InterpolateResult<Vec<(usize, F)>> {
        let query = query.to_vec();
        self.points_within_radius(&query, radius)
    }

    /// Indices of the `k` nearest points (the indices of
    /// [`k_nearest_neighbors`](Self::k_nearest_neighbors), without the distances).
    pub fn query_nearest(
        &self,
        query: &ArrayView1<F>,
        k: usize,
    ) -> InterpolateResult<scirs2_core::ndarray::Array1<usize>> {
        let query = query.to_vec();
        let neighbors = self.k_nearest_neighbors(&query, k)?;
        Ok(neighbors.iter().map(|&(idx, _)| idx).collect())
    }

    /// The traversal shared by every k-nearest query.
    fn search_knn(
        &self,
        query: &[F],
        k: usize,
        max_distance: Option<F>,
        stats: &mut QueryStats,
    ) -> Vec<(usize, F)> {
        if k == 0 || self.is_empty() {
            return Vec::new();
        }
        let mut collector = KnnCollector::new(k);
        let mut stack: Vec<(F, usize)> = Vec::with_capacity(64);
        stack.push((self.node_bound(0, query), 0));
        while let Some((bound, id)) = stack.pop() {
            // prune only when the whole node is strictly beyond what can still be accepted
            let limit = match collector.worst() {
                Some(w) => Some(w),
                None => max_distance,
            };
            if let Some(limit) = limit {
                if bound > limit {
                    continue;
                }
            }
            stats.nodes_visited += 1;
            let node = &self.nodes[id];
            if node.left == 0 {
                stats.leaves_visited += 1;
                for &index in &self.order[node.start..node.end] {
                    let d = self.kernel.distance(self.row(index), query);
                    stats.distance_evaluations += 1;
                    if max_distance.is_none_or(|m| d <= m) {
                        collector.offer(d, index);
                    }
                }
            } else {
                let to_left = self.node_bound(node.left, query);
                let to_right = self.node_bound(node.right, query);
                // the nearer child is visited first (popped last pushed)
                if to_left <= to_right {
                    stack.push((to_right, node.right));
                    stack.push((to_left, node.left));
                } else {
                    stack.push((to_left, node.left));
                    stack.push((to_right, node.right));
                }
            }
        }
        collector.into_sorted()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use scirs2_core::ndarray::arr2;

    fn five_points() -> Array2<f64> {
        arr2(&[[0.0, 0.0], [1.0, 0.0], [0.0, 1.0], [1.0, 1.0], [0.5, 0.5]])
    }

    #[test]
    fn test_kdtree_creation() {
        let kdtree = KdTree::new(five_points()).expect("build");
        assert_eq!(kdtree.len(), 5);
        assert_eq!(kdtree.dim(), 2);
        assert!(!kdtree.is_empty());
    }

    #[test]
    fn test_nearest_neighbor() {
        let kdtree = KdTree::new(five_points()).expect("build");
        for i in 0..5 {
            let point = kdtree.points().row(i).to_vec();
            let (idx, dist) = kdtree.nearest_neighbor(&point).expect("query");
            assert_eq!(idx, i);
            assert_eq!(dist, 0.0);
        }
        let (idx, _) = kdtree.nearest_neighbor(&[0.6, 0.6]).expect("query");
        assert_eq!(idx, 4);
        let (idx, _) = kdtree.nearest_neighbor(&[0.9, 0.1]).expect("query");
        assert_eq!(idx, 1);
    }

    #[test]
    fn test_k_nearest_neighbors() {
        let kdtree = KdTree::new(five_points()).expect("build");
        let neighbors = kdtree.k_nearest_neighbors(&[0.6, 0.6], 3).expect("query");
        assert_eq!(neighbors.len(), 3);
        assert_eq!(neighbors[0].0, 4);
        assert_eq!(neighbors[1].0, 3);
    }

    #[test]
    fn test_points_within_radius() {
        let kdtree = KdTree::new(five_points()).expect("build");
        let results = kdtree
            .points_within_radius(&[0.0, 0.0], 0.75)
            .expect("query");
        assert_eq!(results.iter().map(|r| r.0).collect::<Vec<_>>(), vec![0, 4]);
        assert_eq!(results[0].1, 0.0);
    }

    #[test]
    fn leaf_keeps_every_point() {
        // 30 points in one dimension with leaf size 10: the old tree dropped most of the points
        let pts = Array2::from_shape_fn((30, 1), |(i, _)| i as f64);
        let tree = KdTree::with_leaf_size(pts, 10).expect("build");
        for i in 0..30 {
            let (idx, d) = tree.nearest_neighbor(&[i as f64 + 0.25]).expect("query");
            assert_eq!(idx, i);
            assert_eq!(d, 0.25);
        }
    }

    #[test]
    fn ties_prefer_the_smallest_index() {
        let pts = arr2(&[[1.0], [-1.0], [1.0], [-1.0], [3.0]]);
        let tree = KdTree::with_leaf_size(pts, 1).expect("build");
        let two = tree.k_nearest_neighbors(&[0.0], 3).expect("query");
        assert_eq!(two.iter().map(|r| r.0).collect::<Vec<_>>(), vec![0, 1, 2]);
    }

    #[test]
    fn empty_and_degenerate_inputs() {
        let empty = KdTree::new(Array2::<f64>::zeros((0, 3))).expect("empty tree");
        assert!(empty.is_empty());
        assert!(empty.nearest_neighbor(&[0.0, 0.0, 0.0]).is_err());
        assert!(empty
            .k_nearest_neighbors(&[0.0; 3], 4)
            .expect("k")
            .is_empty());
        assert!(empty
            .points_within_radius(&[0.0; 3], 1.0)
            .expect("r")
            .is_empty());
        assert!(KdTree::new(Array2::<f64>::zeros((3, 0))).is_err());
        assert!(KdTree::with_leaf_size(five_points(), 0).is_err());
        let tree = KdTree::new(five_points()).expect("build");
        assert!(tree
            .k_nearest_neighbors(&[0.0, 0.0], 0)
            .expect("k0")
            .is_empty());
        assert_eq!(
            tree.k_nearest_neighbors(&[0.0, 0.0], 99)
                .expect("k99")
                .len(),
            5
        );
        assert!(tree.nearest_neighbor(&[f64::NAN, 0.0]).is_err());
        assert!(tree.points_within_radius(&[0.0, 0.0], f64::NAN).is_err());
        assert!(tree.points_within_radius(&[0.0, 0.0], -1.0).is_err());
        assert!(tree.nearest_neighbor(&[0.0]).is_err());
        let bad = arr2(&[[0.0, f64::NAN], [1.0, 1.0]]);
        assert!(KdTree::new(bad).is_err());
        // radius zero finds the coinciding point
        let zero = tree.points_within_radius(&[1.0, 1.0], 0.0).expect("r0");
        assert_eq!(zero, vec![(3, 0.0)]);
    }
}
