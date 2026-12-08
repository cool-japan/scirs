//! An exact k-d tree for nearest-neighbour queries in any `Lp` norm (private helper of
//! [`scattered_nd`](super) and [`griddata`](crate::griddata)).
//!
//! * Every data point is stored in exactly one leaf (leaf buckets hold up to `LEAF` points).
//! * Results are ordered by `(distance, index)`: among equidistant points the one with the
//!   **smallest index** wins, so the result is deterministic and equal to a brute-force scan
//!   that keeps the first minimum.
//! * Pruning uses the distance to the splitting plane, which is a lower bound of the `Lp`
//!   distance for every `p > 0` and for the Chebyshev distance, so the search is exact for all
//!   of them.  A branch is skipped only when its bound exceeds the current worst distance by a
//!   relative `1e-12`, which covers the rounding of the distance computation.

use std::cmp::Ordering;
use std::collections::BinaryHeap;

const LEAF: usize = 12;

/// The norm in which distances are measured.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) enum Norm {
    /// `sqrt(sum (a_i - b_i)^2)`
    L2,
    /// `sum |a_i - b_i|`
    L1,
    /// `max |a_i - b_i|`
    LInf,
    /// `(sum |a_i - b_i|^p)^(1/p)`
    Lp(f64),
}

impl Norm {
    pub(crate) fn distance(self, a: &[f64], b: &[f64]) -> f64 {
        match self {
            Norm::L2 => a
                .iter()
                .zip(b.iter())
                .map(|(x, y)| (x - y) * (x - y))
                .sum::<f64>()
                .sqrt(),
            Norm::L1 => a.iter().zip(b.iter()).map(|(x, y)| (x - y).abs()).sum(),
            Norm::LInf => a
                .iter()
                .zip(b.iter())
                .map(|(x, y)| (x - y).abs())
                .fold(0.0, f64::max),
            Norm::Lp(p) => a
                .iter()
                .zip(b.iter())
                .map(|(x, y)| (x - y).abs().powf(p))
                .sum::<f64>()
                .powf(1.0 / p),
        }
    }
}

#[derive(Debug, Clone)]
enum Node {
    Leaf {
        start: usize,
        end: usize,
    },
    Split {
        axis: usize,
        value: f64,
        left: usize,
        right: usize,
    },
}

/// Exact k-d tree over `n` points of `R^dim`.
#[derive(Debug, Clone)]
pub(crate) struct ExactKdTree {
    dim: usize,
    points: Vec<f64>,
    perm: Vec<usize>,
    nodes: Vec<Node>,
}

#[derive(Clone, Copy, PartialEq)]
struct Candidate {
    dist: f64,
    index: usize,
}

impl Eq for Candidate {}

impl PartialOrd for Candidate {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for Candidate {
    fn cmp(&self, other: &Self) -> Ordering {
        // total order on (dist, index); NaN distances sort last
        self.dist
            .partial_cmp(&other.dist)
            .unwrap_or_else(|| self.dist.is_nan().cmp(&other.dist.is_nan()))
            .then(self.index.cmp(&other.index))
    }
}

impl ExactKdTree {
    /// Builds the tree; `points` is row-major `n x dim` and must be finite and non-empty.
    pub(crate) fn new(points: &[f64], n: usize, dim: usize) -> Self {
        let mut tree = Self {
            dim,
            points: points.to_vec(),
            perm: (0..n).collect(),
            nodes: Vec::new(),
        };
        if n > 0 {
            tree.build(0, n, 0);
        }
        tree
    }

    fn build(&mut self, start: usize, end: usize, depth: usize) -> usize {
        let node_id = self.nodes.len();
        if end - start <= LEAF {
            self.nodes.push(Node::Leaf { start, end });
            return node_id;
        }
        // split along the axis of largest spread
        let mut axis = depth % self.dim;
        let mut best_spread = -1.0;
        for k in 0..self.dim {
            let mut lo = f64::INFINITY;
            let mut hi = f64::NEG_INFINITY;
            for &i in &self.perm[start..end] {
                let v = self.points[i * self.dim + k];
                lo = lo.min(v);
                hi = hi.max(v);
            }
            if hi - lo > best_spread {
                best_spread = hi - lo;
                axis = k;
            }
        }
        if best_spread <= 0.0 {
            // all points coincide: one (large) leaf
            self.nodes.push(Node::Leaf { start, end });
            return node_id;
        }
        let dim = self.dim;
        let mid = start + (end - start) / 2;
        {
            let points = &self.points;
            self.perm[start..end].select_nth_unstable_by(mid - start, |&a, &b| {
                points[a * dim + axis]
                    .partial_cmp(&points[b * dim + axis])
                    .unwrap_or(Ordering::Equal)
            });
        }
        let value = self.points[self.perm[mid] * dim + axis];
        // points equal to the split value may be on both sides: queries visit both sides when
        // the plane distance is zero, so the tree stays exact
        self.nodes.push(Node::Split {
            axis,
            value,
            left: 0,
            right: 0,
        });
        let left = self.build(start, mid, depth + 1);
        let right = self.build(mid, end, depth + 1);
        if let Node::Split {
            left: l, right: r, ..
        } = &mut self.nodes[node_id]
        {
            *l = left;
            *r = right;
        }
        node_id
    }

    fn search(
        &self,
        node: usize,
        q: &[f64],
        norm: Norm,
        k: usize,
        heap: &mut BinaryHeap<Candidate>,
    ) {
        match &self.nodes[node] {
            Node::Leaf { start, end } => {
                for &i in &self.perm[*start..*end] {
                    let d = norm.distance(&self.points[i * self.dim..(i + 1) * self.dim], q);
                    let cand = Candidate { dist: d, index: i };
                    if heap.len() < k {
                        heap.push(cand);
                    } else if let Some(worst) = heap.peek() {
                        if cand < *worst {
                            heap.pop();
                            heap.push(cand);
                        }
                    }
                }
            }
            Node::Split {
                axis,
                value,
                left,
                right,
            } => {
                let delta = q[*axis] - *value;
                let (near, far) = if delta < 0.0 {
                    (*left, *right)
                } else {
                    (*right, *left)
                };
                self.search(near, q, norm, k, heap);
                let plane = delta.abs();
                let visit_far = if heap.len() < k {
                    true
                } else {
                    heap.peek().is_none_or(|w| plane <= w.dist * (1.0 + 1e-12))
                };
                if visit_far {
                    self.search(far, q, norm, k, heap);
                }
            }
        }
    }

    /// The `k` nearest points to `q` as `(index, distance)`, ordered by `(distance, index)`.
    pub(crate) fn k_nearest(&self, q: &[f64], k: usize, norm: Norm) -> Vec<(usize, f64)> {
        let k = k.min(self.perm.len());
        if k == 0 || self.nodes.is_empty() {
            return Vec::new();
        }
        let mut heap = BinaryHeap::with_capacity(k + 1);
        self.search(0, q, norm, k, &mut heap);
        let mut out: Vec<Candidate> = heap.into_vec();
        out.sort();
        out.into_iter().map(|c| (c.index, c.dist)).collect()
    }

    /// The nearest point to `q` (ties: smallest index) as `(index, distance)`.
    pub(crate) fn nearest(&self, q: &[f64], norm: Norm) -> Option<(usize, f64)> {
        self.k_nearest(q, 1, norm).into_iter().next()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn matches_brute_force_including_ties() {
        // a lattice has many exact ties
        let mut pts = Vec::new();
        for i in 0..9 {
            for j in 0..9 {
                pts.push(i as f64);
                pts.push(j as f64);
            }
        }
        let n = pts.len() / 2;
        let tree = ExactKdTree::new(&pts, n, 2);
        for norm in [Norm::L2, Norm::L1, Norm::LInf, Norm::Lp(3.0)] {
            for qi in 0..40 {
                let q = [0.5 * (qi % 7) as f64 - 0.25, 0.5 * (qi % 5) as f64 + 0.5];
                let mut all: Vec<(usize, f64)> = (0..n)
                    .map(|i| (i, norm.distance(&pts[2 * i..2 * i + 2], &q)))
                    .collect();
                all.sort_by(|a, b| {
                    a.1.partial_cmp(&b.1)
                        .unwrap_or(Ordering::Equal)
                        .then(a.0.cmp(&b.0))
                });
                let got = tree.k_nearest(&q, 7, norm);
                assert_eq!(got.len(), 7);
                for (g, w) in got.iter().zip(all.iter()) {
                    assert_eq!(g.0, w.0, "{norm:?} query {q:?}");
                }
            }
        }
    }
}
