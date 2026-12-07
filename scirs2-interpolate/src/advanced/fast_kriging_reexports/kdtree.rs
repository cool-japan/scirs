//! A k-d tree over the sample points for exact nearest-neighbour and radius
//! queries in a weighted Euclidean metric `d(a, b)² = Σ (w_k (a_k − b_k))²`.
//!
//! Distances are compared as squared distances; equal distances are ordered
//! by the index of the point, so the answer of a query does not depend on
//! the shape of the tree.  A subtree is skipped only when the distance to
//! its bounding box — computed with the same operations as a distance to a
//! point, hence never larger than the distance to a point inside — rules
//! every point of it out.

use super::common::PointSet;
use crate::advanced::enhanced_kriging::EnhancedKrigingFloat;
use std::cmp::Ordering;

/// Largest number of points in a leaf
const LEAF_SIZE: usize = 8;

#[derive(Debug, Clone)]
struct Node {
    /// The node owns `order[start..end]`
    start: usize,
    end: usize,
    /// Children (0 for a leaf: the root is never a child)
    left: usize,
    right: usize,
}

/// k-d tree over a [`PointSet`] (the points themselves are not stored)
#[derive(Debug, Clone)]
pub(super) struct KdTree<F> {
    dim: usize,
    /// Weight of every coordinate
    weights: Vec<F>,
    /// Point indices; every node owns a contiguous range
    order: Vec<usize>,
    nodes: Vec<Node>,
    /// Bounding box of node `i`: lower corner at `2 i dim`, upper corner at
    /// `(2 i + 1) dim`
    boxes: Vec<F>,
}

/// `a` before `b` in the order (squared distance, index)
fn precedes<F: EnhancedKrigingFloat>(a: (F, usize), b: (F, usize)) -> bool {
    a.0 < b.0 || (a.0 == b.0 && a.1 < b.1)
}

impl<F: EnhancedKrigingFloat> KdTree<F> {
    /// Tree over `points` for the metric with the given coordinate weights
    pub(super) fn new(points: &PointSet<F>, weights: Vec<F>) -> Self {
        let n = points.len();
        let mut tree = Self {
            dim: points.dim,
            weights,
            order: (0..n).collect(),
            nodes: Vec::new(),
            boxes: Vec::new(),
        };
        if n > 0 {
            tree.build(points, 0, n);
        }
        tree
    }

    fn build(&mut self, points: &PointSet<F>, start: usize, end: usize) -> usize {
        let id = self.nodes.len();
        let mut low = vec![F::infinity(); self.dim];
        let mut high = vec![F::neg_infinity(); self.dim];
        for &index in &self.order[start..end] {
            let point = points.point(index);
            for k in 0..self.dim {
                low[k] = low[k].min(point[k]);
                high[k] = high[k].max(point[k]);
            }
        }
        let mut split = 0;
        let mut widest = F::zero();
        for k in 0..self.dim {
            let extent = (high[k] - low[k]) * self.weights[k];
            if extent > widest {
                widest = extent;
                split = k;
            }
        }
        self.boxes.extend_from_slice(&low);
        self.boxes.extend_from_slice(&high);
        self.nodes.push(Node {
            start,
            end,
            left: 0,
            right: 0,
        });
        if end - start > LEAF_SIZE && widest > F::zero() {
            let mid = start + (end - start) / 2;
            self.order[start..end].select_nth_unstable_by(mid - start, |&a, &b| {
                points.point(a)[split]
                    .partial_cmp(&points.point(b)[split])
                    .unwrap_or(Ordering::Equal)
                    .then(a.cmp(&b))
            });
            let left = self.build(points, start, mid);
            let right = self.build(points, mid, end);
            self.nodes[id].left = left;
            self.nodes[id].right = right;
        }
        id
    }

    /// Squared distance between two points
    pub(super) fn distance_sq(&self, a: &[F], b: &[F]) -> F {
        let mut total = F::zero();
        for k in 0..self.dim {
            let u = (a[k] - b[k]) * self.weights[k];
            total += u * u;
        }
        total
    }

    /// Squared distance from `query` to the bounding box of a node
    fn box_distance_sq(&self, id: usize, query: &[F]) -> F {
        let low = &self.boxes[2 * id * self.dim..(2 * id + 1) * self.dim];
        let high = &self.boxes[(2 * id + 1) * self.dim..(2 * id + 2) * self.dim];
        let mut total = F::zero();
        for k in 0..self.dim {
            let gap = if query[k] < low[k] {
                low[k] - query[k]
            } else if query[k] > high[k] {
                query[k] - high[k]
            } else {
                F::zero()
            };
            let u = gap * self.weights[k];
            total += u * u;
        }
        total
    }

    /// The `count` points nearest to `query` as `(squared distance, index)`,
    /// nearest first, equal distances by index.
    pub(super) fn nearest(
        &self,
        points: &PointSet<F>,
        query: &[F],
        count: usize,
    ) -> Vec<(F, usize)> {
        let mut best: Vec<(F, usize)> = Vec::with_capacity(count + 1);
        if count == 0 || self.nodes.is_empty() {
            return best;
        }
        let mut stack = vec![(self.box_distance_sq(0, query), 0_usize)];
        while let Some((bound, id)) = stack.pop() {
            if best.len() == count && bound > best[count - 1].0 {
                continue;
            }
            let node = &self.nodes[id];
            if node.left == 0 {
                for &index in &self.order[node.start..node.end] {
                    let candidate = (self.distance_sq(query, points.point(index)), index);
                    if best.len() < count || precedes(candidate, best[count - 1]) {
                        let position = best.partition_point(|&kept| precedes(kept, candidate));
                        best.insert(position, candidate);
                        best.truncate(count);
                    }
                }
            } else {
                let to_left = self.box_distance_sq(node.left, query);
                let to_right = self.box_distance_sq(node.right, query);
                // the nearer child is visited first
                if to_left <= to_right {
                    stack.push((to_right, node.right));
                    stack.push((to_left, node.left));
                } else {
                    stack.push((to_left, node.left));
                    stack.push((to_right, node.right));
                }
            }
        }
        best
    }

    /// Every point with squared distance to `query` below `radius_sq`, as
    /// `(squared distance, index)` in ascending order of the index.
    pub(super) fn within(
        &self,
        points: &PointSet<F>,
        query: &[F],
        radius_sq: F,
    ) -> Vec<(F, usize)> {
        let mut found = Vec::new();
        if self.nodes.is_empty() {
            return found;
        }
        let mut stack = vec![0_usize];
        while let Some(id) = stack.pop() {
            if self.box_distance_sq(id, query) >= radius_sq {
                continue;
            }
            let node = &self.nodes[id];
            if node.left == 0 {
                for &index in &self.order[node.start..node.end] {
                    let d = self.distance_sq(query, points.point(index));
                    if d < radius_sq {
                        found.push((d, index));
                    }
                }
            } else {
                stack.push(node.left);
                stack.push(node.right);
            }
        }
        found.sort_unstable_by_key(|&(_, index)| index);
        found
    }
}
