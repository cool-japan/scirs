//! Exact ball tree for nearest-neighbour, k-nearest-neighbour and radius queries.
//!
//! A ball tree organises points into nested balls (centre and radius).  It is a second exact
//! index next to the [`KdTree`](super::KdTree) for the Euclidean distance; the two return the
//! same answers (see [`search_common`](super::search_common) for the contract: distances are the
//! values of `sqrt(sum (p_i - q_i)^2)` bit for bit, ties go to the smallest index, the radius
//! boundary is included, NaN is an error).  The ball tree is useful when the data lie near a
//! lower-dimensional manifold or are strongly clustered, where balls fit the data better than
//! axis-aligned boxes; for uniformly distributed low-dimensional data the k-d tree is faster.
//!
//! # Construction
//!
//! A node splits its points at the median position along the coordinate of largest spread (so the
//! tree is balanced, depth `log2(n / leafsize)`); the ball of a node is centred at the centroid of
//! its points with a radius that is the largest computed distance of a point to the centre.  A
//! node with at most `leafsize` points, or whose points all coincide, is a leaf.
//!
//! # Search
//!
//! A subtree is skipped when the lower bound `d(q, centre) - radius` of the distance to its points
//! *strictly exceeds* the current k-th distance (or the radius).  Because `d(q, centre)` and the
//! radius are floating point numbers, the bound is lowered by a rounding margin of
//! `4 (dim + 2) eps` (relative) so that it can never exceed the computed distance of a point of
//! the ball: the pruning is rigorous, not heuristic.
//!
//! # Example
//!
//! ```rust
//! use scirs2_core::ndarray::Array2;
//! use scirs2_interpolate::spatial::balltree::BallTree;
//!
//! let points = Array2::from_shape_vec((5, 3), vec![
//!     0.0, 0.0, 0.0,
//!     1.0, 0.0, 0.0,
//!     0.0, 1.0, 0.0,
//!     0.0, 0.0, 1.0,
//!     0.5, 0.5, 0.5,
//! ]).expect("shape");
//! let ball_tree = BallTree::new(points).expect("build");
//! let (idx, _distance) = ball_tree.nearest_neighbor(&[0.6, 0.6, 0.6]).expect("query");
//! assert_eq!(idx, 4);
//! ```

use scirs2_core::ndarray::{Array2, ArrayView1};
use scirs2_core::numeric::{Float, NumCast};
use std::cmp::Reverse;
use std::collections::BinaryHeap;

use super::search_common::{
    check_finite_data, check_max_distance, check_query, check_radius, sort_neighbours, Candidate,
    KnnCollector, QueryStats,
};
use crate::error::{InterpolateError, InterpolateResult};

/// A node: the points `order[start..end]` inside the ball `(centre, radius)`; children are `0`
/// for a leaf.
#[derive(Debug, Clone)]
struct BallNode<F> {
    start: usize,
    end: usize,
    left: usize,
    right: usize,
    radius: F,
}

/// Exact ball tree; see the [module documentation](self).
#[derive(Debug, Clone)]
pub struct BallTree<F>
where
    F: Float,
{
    points: Array2<F>,
    order: Vec<usize>,
    nodes: Vec<BallNode<F>>,
    /// Centre of node `i` at `i * dim`
    centres: Vec<F>,
    dim: usize,
    leafsize: usize,
    /// Relative rounding margin of the pruning bound
    margin: F,
}

/// Sequential Euclidean distance, `sqrt(sum (a_i - b_i)^2)`.
#[inline]
fn euclid<F: Float>(a: &[F], b: &[F]) -> F {
    let mut s = F::zero();
    for k in 0..a.len().min(b.len()) {
        let d = a[k] - b[k];
        s = s + d * d;
    }
    s.sqrt()
}

impl<F> BallTree<F>
where
    F: Float,
{
    /// Builds a tree with the default leaf size (10).
    ///
    /// # Errors
    ///
    /// Zero-dimensional points or a non-finite coordinate.  A point set with zero rows is
    /// accepted and gives an empty tree.
    pub fn new(points: Array2<F>) -> InterpolateResult<Self> {
        Self::with_leafsize(points, 10)
    }

    /// Builds a tree with at most `leafsize` points per leaf (`leafsize >= 1`).
    ///
    /// # Errors
    ///
    /// `leafsize == 0`, zero-dimensional points or a non-finite coordinate.
    pub fn with_leafsize(points: Array2<F>, leafsize: usize) -> InterpolateResult<Self> {
        if leafsize == 0 {
            return Err(InterpolateError::InvalidValue(
                "leafsize must be at least 1".to_string(),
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
        let n = points.nrows();
        let factor = <F as NumCast>::from(4.0 * (dim as f64 + 2.0)).unwrap_or_else(F::one);
        let mut tree = Self {
            points,
            order: (0..n).collect(),
            nodes: Vec::new(),
            centres: Vec::new(),
            dim,
            leafsize,
            margin: factor * F::epsilon(),
        };
        if n > 0 {
            tree.nodes.reserve(2 * n / leafsize + 1);
            tree.build_node(0, n);
        }
        Ok(tree)
    }

    #[inline]
    fn row(&self, i: usize) -> &[F] {
        match self.points.as_slice() {
            Some(flat) => &flat[i * self.dim..(i + 1) * self.dim],
            // unreachable: the constructor stores the points in standard layout
            None => &[],
        }
    }

    fn centre(&self, id: usize) -> &[F] {
        &self.centres[id * self.dim..(id + 1) * self.dim]
    }

    fn build_node(&mut self, start: usize, end: usize) -> usize {
        let id = self.nodes.len();
        let dim = self.dim;
        let count = <F as NumCast>::from(end - start).unwrap_or_else(F::one);
        let mut centre = vec![F::zero(); dim];
        let mut low = vec![F::infinity(); dim];
        let mut high = vec![F::neg_infinity(); dim];
        for &index in &self.order[start..end] {
            let point = self.row(index);
            for k in 0..dim {
                // divide first: the sum of finite numbers must not overflow
                centre[k] = centre[k] + point[k] / count;
                if point[k] < low[k] {
                    low[k] = point[k];
                }
                if point[k] > high[k] {
                    high[k] = point[k];
                }
            }
        }
        let mut radius = F::zero();
        for &index in &self.order[start..end] {
            let d = euclid(self.row(index), &centre);
            if d > radius {
                radius = d;
            }
        }
        let mut split = 0;
        let mut widest = F::zero();
        for k in 0..dim {
            let extent = high[k] - low[k];
            if extent > widest {
                widest = extent;
                split = k;
            }
        }
        self.centres.extend_from_slice(&centre);
        self.nodes.push(BallNode {
            start,
            end,
            left: 0,
            right: 0,
            radius,
        });
        if end - start > self.leafsize && widest > F::zero() {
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

    /// Lower bound of the computed distance from `query` to any point of node `id`.
    #[inline]
    fn node_bound(&self, id: usize, query: &[F]) -> F {
        let dqc = euclid(query, self.centre(id));
        let one = F::one();
        let bound = dqc * (one - self.margin) - self.nodes[id].radius * (one + self.margin);
        if bound > F::zero() {
            bound
        } else {
            F::zero()
        }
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

    /// The points the tree was built from.
    pub fn points(&self) -> &Array2<F> {
        &self.points
    }

    // ------------------------------------------------------------------ queries

    /// The nearest point as `(index, distance)`; among equidistant points the smallest index.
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
        check_query(query, self.dim, "Ball Tree")?;
        if self.is_empty() {
            return Err(InterpolateError::InvalidState(
                "Ball Tree is empty".to_string(),
            ));
        }
        let mut stats = QueryStats::default();
        let found = self.search_knn(query, 1, None, &mut stats);
        match found.first() {
            Some(&(idx, d)) => Ok(((idx, d), stats)),
            None => Err(InterpolateError::InvalidState(
                "Ball Tree is empty".to_string(),
            )),
        }
    }

    /// The `k` nearest points, nearest first, ordered by `(distance, index)`; `k = 0` gives an
    /// empty list, `k > len()` every point.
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
        check_query(query, self.dim, "Ball Tree")?;
        let mut stats = QueryStats::default();
        let found = self.search_knn(query, k, None, &mut stats);
        Ok((found, stats))
    }

    /// The `k` nearest points within `max_distance` (inclusive); `None` means no bound.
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
        check_query(query, self.dim, "Ball Tree")?;
        check_max_distance(max_distance)?;
        let mut stats = QueryStats::default();
        Ok(self.search_knn(query, k, max_distance, &mut stats))
    }

    /// All points within `radius` (boundary included) ordered by `(distance, index)`;
    /// `radius = 0` returns the points that coincide with the query.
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
        check_query(query, self.dim, "Ball Tree")?;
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
                        let d = euclid(self.row(index), query);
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

    /// Approximate k-nearest search that computes at most `max_checks` point distances.
    ///
    /// Nodes are expanded best first (smallest lower bound); the best `k` of the examined points
    /// are returned, ordered by `(distance, index)`, with their exact distances.  The result is
    /// exact when `max_checks >= len()` (and often when it is much smaller); with a smaller
    /// budget it can miss true neighbours, and it holds fewer than `k` entries when fewer points
    /// were examined.  `max_checks = 0` returns an empty list.
    ///
    /// # Errors
    ///
    /// Wrong query dimension or a non-finite query coordinate.
    pub fn approximate_k_nearest_neighbors(
        &self,
        query: &[F],
        k: usize,
        max_checks: usize,
    ) -> InterpolateResult<Vec<(usize, F)>> {
        check_query(query, self.dim, "Ball Tree")?;
        if k == 0 || self.is_empty() || max_checks == 0 {
            return Ok(Vec::new());
        }
        if max_checks >= self.len() {
            return self.k_nearest_neighbors(query, k);
        }
        let mut collector = KnnCollector::new(k);
        let mut checks = 0usize;
        let mut queue: BinaryHeap<Reverse<Candidate<F>>> = BinaryHeap::new();
        queue.push(Reverse(Candidate {
            dist: self.node_bound(0, query),
            index: 0,
        }));
        while let Some(Reverse(Candidate {
            dist: bound,
            index: id,
        })) = queue.pop()
        {
            if checks >= max_checks {
                break;
            }
            if let Some(w) = collector.worst() {
                if bound > w {
                    break;
                }
            }
            let node = &self.nodes[id];
            if node.left == 0 {
                for &index in &self.order[node.start..node.end] {
                    if checks >= max_checks {
                        break;
                    }
                    collector.offer(euclid(self.row(index), query), index);
                    checks += 1;
                }
            } else {
                for child in [node.left, node.right] {
                    queue.push(Reverse(Candidate {
                        dist: self.node_bound(child, query),
                        index: child,
                    }));
                }
            }
        }
        Ok(collector.into_sorted())
    }

    /// The traversal shared by every exact k-nearest query.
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
                    let d = euclid(self.row(index), query);
                    stats.distance_evaluations += 1;
                    if max_distance.is_none_or(|m| d <= m) {
                        collector.offer(d, index);
                    }
                }
            } else {
                let to_left = self.node_bound(node.left, query);
                let to_right = self.node_bound(node.right, query);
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
        arr2(&[
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0],
            [0.5, 0.5, 0.5],
        ])
    }

    #[test]
    fn test_balltree_creation() {
        let balltree = BallTree::new(five_points()).expect("build");
        assert_eq!(balltree.len(), 5);
        assert_eq!(balltree.dim(), 3);
        assert!(!balltree.is_empty());
    }

    #[test]
    fn test_nearest_neighbor() {
        let balltree = BallTree::new(five_points()).expect("build");
        for i in 0..5 {
            let point = balltree.points().row(i).to_vec();
            let (idx, dist) = balltree.nearest_neighbor(&point).expect("query");
            assert_eq!(idx, i);
            assert_eq!(dist, 0.0);
        }
        let (idx, _) = balltree.nearest_neighbor(&[0.6, 0.6, 0.6]).expect("query");
        assert_eq!(idx, 4);
        let (idx, _) = balltree.nearest_neighbor(&[0.9, 0.1, 0.1]).expect("query");
        assert_eq!(idx, 1);
    }

    #[test]
    fn test_k_nearest_neighbors_and_radius() {
        let balltree = BallTree::new(five_points()).expect("build");
        let neighbors = balltree
            .k_nearest_neighbors(&[0.6, 0.6, 0.6], 3)
            .expect("query");
        assert_eq!(neighbors.len(), 3);
        assert_eq!(neighbors[0].0, 4);
        let results = balltree
            .points_within_radius(&[0.0, 0.0, 0.0], 0.9)
            .expect("query");
        assert_eq!(results.iter().map(|r| r.0).collect::<Vec<_>>(), vec![0, 4]);
    }

    #[test]
    fn identical_points_build_and_answer() {
        let pts = Array2::from_elem((200, 2), 0.5);
        let tree = BallTree::with_leafsize(pts, 4).expect("build");
        let near = tree.k_nearest_neighbors(&[0.0, 0.0], 3).expect("query");
        assert_eq!(near.iter().map(|r| r.0).collect::<Vec<_>>(), vec![0, 1, 2]);
        let all = tree.points_within_radius(&[0.5, 0.5], 0.0).expect("query");
        assert_eq!(all.len(), 200);
    }

    #[test]
    fn empty_and_degenerate_inputs() {
        let empty = BallTree::new(Array2::<f64>::zeros((0, 2))).expect("empty");
        assert!(empty.nearest_neighbor(&[0.0, 0.0]).is_err());
        assert!(empty
            .k_nearest_neighbors(&[0.0, 0.0], 3)
            .expect("k")
            .is_empty());
        assert!(BallTree::with_leafsize(five_points(), 0).is_err());
        let tree = BallTree::new(five_points()).expect("build");
        assert!(tree
            .k_nearest_neighbors(&[0.0; 3], 0)
            .expect("k0")
            .is_empty());
        assert_eq!(
            tree.k_nearest_neighbors(&[0.0; 3], 50).expect("k50").len(),
            5
        );
        assert!(tree.nearest_neighbor(&[f64::NAN, 0.0, 0.0]).is_err());
        assert!(tree.points_within_radius(&[0.0; 3], -0.5).is_err());
        assert!(tree
            .k_nearest_neighbors_optimized(&[0.0; 3], 2, Some(f64::NAN))
            .is_err());
    }
}
