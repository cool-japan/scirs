//! Shared building blocks of the exact spatial search structures
//! ([`KdTree`](super::KdTree), [`BallTree`](super::BallTree), the indexes of
//! [`enhanced_search`](super::enhanced_search) and the brute-force fallbacks).
//!
//! # The contract every exact structure of this module follows
//!
//! * **Distance.**  The distance of a data point `p` to a query `q` is computed by the sequential
//!   formula of the [`Metric`](super::Metric) of the structure, in coordinate order starting from
//!   zero; for the default Euclidean metric it is `sqrt(sum_i (p_i - q_i)^2)`.  The value that is
//!   reported is exactly the value of that formula (bit for bit), whatever the shape of the tree.
//! * **Order and ties.**  Results are ordered by `(reported distance, index)`.  Among points at the
//!   same reported distance the one with the **smallest index** comes first, and when the last
//!   place of a k-nearest query is shared by several points, the smallest indices are kept.
//!   The answer therefore does not depend on the leaf size or on the shape of the tree.
//! * **Radius.**  A radius query returns exactly the points whose reported distance is `<= r`: the
//!   boundary is included, as in `scipy.spatial.cKDTree.query_ball_point`.  SciPy 1.17.0
//!   compares the squared distance with `r * r` for `p = 2` (checked: with `r = sqrt(s)` rounded,
//!   SciPy drops the point in about 30 % of random cases where `r * r < s`), these structures
//!   compare the reported distance `sqrt(s)` with `r`; the two rules differ only for a point
//!   whose distance equals `r` up to one rounding.  `r = 0` is allowed (it returns the points that coincide with the
//!   query); a negative or NaN radius is an error.
//! * **Edge cases.**  `k = 0` returns an empty list; `k` larger than the number of points returns
//!   all points; a tree built from zero points answers every k-nearest and radius query with an
//!   empty list, and `nearest_neighbor` with an error (there is no neighbour).
//! * **Non-finite numbers.**  A NaN or infinite coordinate in the data (at construction) or in a
//!   query, a NaN radius, a NaN `max_distance` and a NaN or non-positive scale are errors, never a
//!   silently wrong answer.  (Coordinates are required to be finite so that every distance is a
//!   well-defined number; distances that overflow to `+inf` are still ordered by index.)
//!
//! `k_nearest_neighbors` corresponds to `scipy.spatial.cKDTree.query(x, k)` (nearest first; SciPy
//! 1.17.0 pads with `inf` distances and index `n` when `k > n`, these structures return fewer
//! entries; among equidistant points SciPy's choice is unspecified, e.g. for the four points at
//! distance 1 of `(0, 0)` and `k = 3` it returned indices `[1, 2, 3]`, these structures return
//! `[0, 1, 2]`).  `query(.., distance_upper_bound=d)` excludes points at distance exactly `d`
//! (verified), the `max_distance` of `k_nearest_neighbors_optimized` includes them.

use crate::error::{InterpolateError, InterpolateResult};
use scirs2_core::numeric::Float;
use std::cmp::Ordering;
use std::collections::BinaryHeap;

/// Counters of the work done by one query of a tree.
///
/// Returned by the `*_with_stats` methods of [`KdTree`](super::KdTree) and
/// [`BallTree`](super::BallTree); a pruned subtree is not counted.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct QueryStats {
    /// Nodes (inner nodes and leaves) whose region was examined.
    pub nodes_visited: usize,
    /// Leaves whose points were scanned.
    pub leaves_visited: usize,
    /// Point-to-query distance evaluations.
    pub distance_evaluations: usize,
}

/// `(distance, index)` ordered lexicographically (the distance first).
#[derive(Debug, Clone, Copy)]
pub(crate) struct Candidate<F> {
    pub(crate) dist: F,
    pub(crate) index: usize,
}

impl<F: Float> PartialEq for Candidate<F> {
    fn eq(&self, other: &Self) -> bool {
        self.cmp(other) == Ordering::Equal
    }
}

impl<F: Float> Eq for Candidate<F> {}

impl<F: Float> PartialOrd for Candidate<F> {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl<F: Float> Ord for Candidate<F> {
    fn cmp(&self, other: &Self) -> Ordering {
        // distances are never NaN (finite inputs); a NaN would be ordered after every number
        self.dist
            .partial_cmp(&other.dist)
            .unwrap_or_else(|| self.dist.is_nan().cmp(&other.dist.is_nan()))
            .then(self.index.cmp(&other.index))
    }
}

/// Keeps the `k` smallest `(distance, index)` pairs offered to it.
#[derive(Debug)]
pub(crate) struct KnnCollector<F: Float> {
    k: usize,
    heap: BinaryHeap<Candidate<F>>,
}

impl<F: Float> KnnCollector<F> {
    pub(crate) fn new(k: usize) -> Self {
        Self {
            k,
            heap: BinaryHeap::with_capacity(k.min(1 << 16) + 1),
        }
    }

    /// `true` when `k` candidates are held.
    pub(crate) fn is_full(&self) -> bool {
        self.heap.len() >= self.k
    }

    /// Largest held `(distance)` once the collector is full: every point with a larger distance
    /// is irrelevant; points at exactly this distance can still replace a larger index.
    pub(crate) fn worst(&self) -> Option<F> {
        if self.is_full() {
            self.heap.peek().map(|c| c.dist)
        } else {
            None
        }
    }

    /// Offers a point; it is kept when it precedes the current k-th in `(distance, index)` order.
    pub(crate) fn offer(&mut self, dist: F, index: usize) {
        if self.k == 0 {
            return;
        }
        let cand = Candidate { dist, index };
        if self.heap.len() < self.k {
            self.heap.push(cand);
        } else if let Some(top) = self.heap.peek() {
            if cand < *top {
                self.heap.pop();
                self.heap.push(cand);
            }
        }
    }

    /// The held pairs as `(index, distance)`, nearest first.
    pub(crate) fn into_sorted(self) -> Vec<(usize, F)> {
        let mut v = self.heap.into_vec();
        v.sort();
        v.into_iter().map(|c| (c.index, c.dist)).collect()
    }
}

/// Sorts `(index, distance)` pairs by `(distance, index)`.
pub(crate) fn sort_neighbours<F: Float>(v: &mut [(usize, F)]) {
    v.sort_by(|a, b| {
        a.1.partial_cmp(&b.1)
            .unwrap_or_else(|| a.1.is_nan().cmp(&b.1.is_nan()))
            .then(a.0.cmp(&b.0))
    });
}

/// Rejects NaN and infinite coordinates of a data set.
pub(crate) fn check_finite_data<F: Float>(
    values: impl Iterator<Item = F>,
    what: &str,
) -> InterpolateResult<()> {
    for (i, v) in values.enumerate() {
        if !v.is_finite() {
            return Err(InterpolateError::InvalidValue(format!(
                "{what} contains a non-finite value (NaN or infinity) at flat position {i}"
            )));
        }
    }
    Ok(())
}

/// Validates a query: dimension and finiteness.
pub(crate) fn check_query<F: Float>(
    query: &[F],
    dim: usize,
    structure: &str,
) -> InterpolateResult<()> {
    if query.len() != dim {
        return Err(InterpolateError::DimensionMismatch(format!(
            "Query dimension {} doesn't match {structure} dimension {dim}",
            query.len()
        )));
    }
    if let Some(pos) = query.iter().position(|v| !v.is_finite()) {
        return Err(InterpolateError::InvalidValue(format!(
            "Query coordinate {pos} is not finite (NaN or infinity)"
        )));
    }
    Ok(())
}

/// Validates a radius: not NaN, not negative (`+inf` selects every point).
pub(crate) fn check_radius<F: Float>(radius: F) -> InterpolateResult<()> {
    if radius.is_nan() || radius < F::zero() {
        return Err(InterpolateError::InvalidValue(
            "Radius must be non-negative and not NaN".to_string(),
        ));
    }
    Ok(())
}

/// Validates an optional `max_distance` (same rule as a radius).
pub(crate) fn check_max_distance<F: Float>(max_distance: Option<F>) -> InterpolateResult<()> {
    match max_distance {
        Some(d) => check_radius(d).map_err(|_| {
            InterpolateError::InvalidValue(
                "max_distance must be non-negative and not NaN".to_string(),
            )
        }),
        None => Ok(()),
    }
}
