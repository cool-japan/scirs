//! Kriging with a hierarchical off-diagonal low-rank (HODLR) factorization
//! of the covariance matrix.
//!
//! # Structure
//!
//! The sample points are bisected recursively: a set of more than
//! `leaf_size` points is sorted along its coordinate of largest extent (in
//! units of the length scales; equal coordinates by index) and cut in the
//! middle.  In the resulting order the covariance matrix of a set is
//!
//! ```text
//! K = [ K_aa   K_ab ]        K_ab ≈ U Vᵀ
//!     [ K_ba   K_bb ]
//! ```
//!
//! with the diagonal blocks of the same form recursively, down to dense
//! leaves (which carry the nugget).
//!
//! # Compression
//!
//! Every off-diagonal block `B = K_ab` (`n_a × n_b`) is replaced by a cross
//! approximation `U Vᵀ` with `|B − U Vᵀ|_F <= tol · max(|B|_F, floor)`,
//! `floor = (σ² + nugget) √(min(n_a, n_b) / levels)`.  The floors add up to
//! at most the norm of the diagonal of `K`, so that, when every block meets
//! its bound, `|K − K̃|_F <= tol · |K|_F` for the compressed matrix `K̃`.
//!
//! * Rows and columns that cannot hold significant entries are left out
//!   first.  The correlation functions decrease with the distance and two
//!   points are at least as far apart as their coordinates along the cut,
//!   so every entry of a row is at most `σ² ρ(gap)` for the (scaled) gap
//!   between its point and the other side; rows and columns are dropped,
//!   farthest first, as long as the entries dropped stay below `tol ·
//!   floor / 2` in the Frobenius norm.  The rest, the *band* next to the
//!   cut, is compressed to `tol / 2`.  For a covariance of short range the
//!   band is a small part of the block.
//! * A band of at most [`DENSE_BLOCK_LIMIT`] entries is formed and
//!   compressed by Gaussian elimination with complete pivoting, stopped as
//!   soon as the Frobenius norm of the residual — which is computed, not
//!   estimated — meets the bound: the bound is guaranteed (up to the
//!   rounding of the elimination, `O(rank · ε |B|)`).
//! * A larger band is never formed.  It is compressed by adaptive cross
//!   approximation with rook pivoting, started at the point nearest to the
//!   cut.  The usual stopping criterion (the last term is below the
//!   tolerance times the norm of the approximation) is only an estimate,
//!   and fails for blocks whose significant entries are localized;
//!   therefore the residual is then evaluated on a sample of `rank + 8`
//!   rows and as many columns (half of them the ones nearest to the cut,
//!   half spread evenly over the block, both changing from round to round;
//!   all of them when there are no more), every sampled row or column whose
//!   residual norm exceeds its share `(tol / 2) · max(|U Vᵀ|_F, floor) /
//!   √n_a` (`√n_b`) becomes a new pivot, and the approximation is accepted
//!   after two consecutive rounds without such a row or column.  For these
//!   bands the bound is enforced on the sample only: it is not a guarantee.
//!
//! # Factorization
//!
//! `K̃ = W Wᵀ` is factored symmetrically, bottom-up.  A leaf is factored by
//! Cholesky.  For a node with children `a` and `b` (`W_a W_aᵀ = K̃_aa`,
//! `W_b W_bᵀ = K̃_bb`), with the thin QR factorizations `W_a⁻¹ U = Q_a R_a`,
//! `W_b⁻¹ V = Q_b R_b` and `S = R_a R_bᵀ`:
//!
//! ```text
//! K̃ = diag(W_a, W_b) (I + Q [0 S; Sᵀ 0] Qᵀ) diag(W_a, W_b)ᵀ,    Q = diag(Q_a, Q_b)
//!   = W Wᵀ,    W = diag(W_a, W_b) (I + Q (T − I) Qᵀ),    T Tᵀ = [I S; Sᵀ I]
//! ```
//!
//! (the Woodbury identity in square-root form: Cholesky of a `2 rank × 2
//! rank` matrix, no explicit inverse).  `T` exists exactly when `K̃` is
//! positive definite; a compression error that destroys the positive
//! definiteness (`tol · |K|_F` not small against the smallest eigenvalue of
//! `K`, which is at least the nugget) is reported as an error.  The
//! whitening `Ω = W⁻¹` is applied recursively: `Ω x = (I + Q (T⁻¹ − I) Qᵀ)
//! [Ω_a x_a; Ω_b x_b]`.
//!
//! With `leaf_size >= n` the tree is a single leaf and the method is the
//! dense Cholesky solve.

use super::common::{
    dot, subtract_scaled, thin_qr, CovarianceModel, LowerFactor, PointSet, Trend, TrendFit,
    NOT_POSITIVE_DEFINITE_ADVICE,
};
use crate::advanced::enhanced_kriging::EnhancedKrigingFloat;
use crate::error::{InterpolateError, InterpolateResult};
use scirs2_core::ndarray::{Array1, Array2};
use std::cmp::Ordering;

/// Off-diagonal blocks with at most this many significant entries are
/// formed and compressed with a computed (not estimated) residual
pub(super) const DENSE_BLOCK_LIMIT: usize = 1 << 20;

/// Rows (columns) sampled by a verification round beyond the current rank
const VERIFICATION_EXTRA: usize = 8;

/// Largest number of row changes of one rook-pivoting search
const ROOK_STEPS: usize = 4;

/// A node of the bisection tree: it owns the positions `start..end` of the
/// tree order; an inner node is cut at `mid` along coordinate `axis`
#[derive(Debug, Clone)]
pub(super) struct TreeNode {
    pub(super) start: usize,
    pub(super) mid: usize,
    pub(super) end: usize,
    /// Children (0 for a leaf: the root is never a child)
    pub(super) left: usize,
    pub(super) right: usize,
    axis: usize,
}

/// A low-rank block `U Vᵀ`, both factors stored by columns
#[derive(Debug, Clone)]
pub(super) struct LowRank<F> {
    pub(super) u: Vec<Vec<F>>,
    pub(super) v: Vec<Vec<F>>,
}

impl<F> LowRank<F> {
    /// The zero block
    fn zero() -> Self {
        Self {
            u: Vec::new(),
            v: Vec::new(),
        }
    }
}

/// The bisection tree with its compressed off-diagonal blocks
#[derive(Debug, Clone)]
pub(super) struct Compression<F> {
    /// `order[position]` is the sample point at a position of the tree order
    pub(super) order: Vec<usize>,
    /// Nodes, every parent before its children
    pub(super) nodes: Vec<TreeNode>,
    /// The block `K[start..mid, mid..end]` of every inner node (empty for a
    /// leaf)
    pub(super) blocks: Vec<LowRank<F>>,
}

fn build_tree<F: EnhancedKrigingFloat>(
    cov: &CovarianceModel<F>,
    points: &PointSet<F>,
    leaf_size: usize,
    order: &mut [usize],
    nodes: &mut Vec<TreeNode>,
    span: (usize, usize),
) -> (usize, usize) {
    let (start, end) = span;
    let id = nodes.len();
    nodes.push(TreeNode {
        start,
        mid: end,
        end,
        left: 0,
        right: 0,
        axis: 0,
    });
    if end - start <= leaf_size.max(1) {
        return (id, 0);
    }
    let mut axis = 0;
    let mut widest = F::neg_infinity();
    for k in 0..points.dim {
        let mut low = F::infinity();
        let mut high = F::neg_infinity();
        for &i in &order[start..end] {
            low = low.min(points.point(i)[k]);
            high = high.max(points.point(i)[k]);
        }
        let extent = (high - low) * cov.inverse_scales[k];
        if extent > widest {
            widest = extent;
            axis = k;
        }
    }
    order[start..end].sort_unstable_by(|&a, &b| {
        points.point(a)[axis]
            .partial_cmp(&points.point(b)[axis])
            .unwrap_or(Ordering::Equal)
            .then(a.cmp(&b))
    });
    let mid = start + (end - start) / 2;
    let (left, left_levels) = build_tree(cov, points, leaf_size, order, nodes, (start, mid));
    let (right, right_levels) = build_tree(cov, points, leaf_size, order, nodes, (mid, end));
    let node = &mut nodes[id];
    node.mid = mid;
    node.left = left;
    node.right = right;
    node.axis = axis;
    (id, 1 + left_levels.max(right_levels))
}

/// Gaussian elimination with complete pivoting of an explicit block
/// (`n_rows × n_cols`, row after row), stopped when the Frobenius norm of
/// the residual is at most `tolerance · max(|block|_F, floor)`.
pub(super) fn compress_dense<F: EnhancedKrigingFloat>(
    mut residual: Vec<F>,
    n_rows: usize,
    n_cols: usize,
    tolerance: F,
    floor: F,
) -> LowRank<F> {
    let mut low_rank = LowRank::zero();
    // squared norm of the residual, its largest entry and where it is
    let mut norm_sq = F::zero();
    let mut largest = F::zero();
    let mut at = 0;
    for (index, &value) in residual.iter().enumerate() {
        norm_sq += value * value;
        if value.abs() > largest {
            largest = value.abs();
            at = index;
        }
    }
    let reference = norm_sq.sqrt().max(floor);
    let target = tolerance * reference * tolerance * reference;
    while norm_sq > target && largest > F::zero() && low_rank.u.len() < n_rows.min(n_cols) {
        let (pivot_row, pivot_col) = (at / n_cols, at % n_cols);
        let pivot = residual[at];
        let u: Vec<F> = (0..n_rows)
            .map(|i| residual[i * n_cols + pivot_col] / pivot)
            .collect();
        let v: Vec<F> = residual[pivot_row * n_cols..(pivot_row + 1) * n_cols].to_vec();
        // eliminate, and measure what is left in the same pass
        norm_sq = F::zero();
        largest = F::zero();
        for (i, row) in residual.chunks_exact_mut(n_cols).enumerate() {
            if i == pivot_row {
                row.iter_mut().for_each(|entry| *entry = F::zero());
                continue;
            }
            let factor = u[i];
            for j in 0..n_cols {
                let value = if j == pivot_col {
                    F::zero()
                } else {
                    row[j] - factor * v[j]
                };
                row[j] = value;
                norm_sq += value * value;
                if value.abs() > largest {
                    largest = value.abs();
                    at = i * n_cols + j;
                }
            }
        }
        low_rank.u.push(u);
        low_rank.v.push(v);
    }
    low_rank
}

/// Adaptive cross approximation of a block that is not formed
struct CrossApproximation<'a, F> {
    cov: &'a CovarianceModel<F>,
    points: &'a PointSet<F>,
    /// Sample points of the rows and of the columns
    rows: &'a [usize],
    cols: &'a [usize],
    terms: LowRank<F>,
    used_rows: Vec<bool>,
    used_cols: Vec<bool>,
    /// `|U Vᵀ|_F²`
    norm_sq: F,
}

/// Index of the largest absolute value among the entries not yet used
fn largest_unused<F: EnhancedKrigingFloat>(values: &[F], used: &[bool]) -> Option<usize> {
    let mut best = None;
    let mut largest = F::zero();
    for (index, (&value, &taken)) in values.iter().zip(used.iter()).enumerate() {
        if !taken && value.abs() > largest {
            largest = value.abs();
            best = Some(index);
        }
    }
    best
}

impl<F: EnhancedKrigingFloat> CrossApproximation<'_, F> {
    fn residual_row(&self, i: usize) -> Vec<F> {
        let x = self.points.point(self.rows[i]);
        let mut row: Vec<F> = self
            .cols
            .iter()
            .map(|&c| self.cov.between(x, self.points.point(c)))
            .collect();
        for (u, v) in self.terms.u.iter().zip(self.terms.v.iter()) {
            subtract_scaled(&mut row, u[i], v);
        }
        row
    }

    fn residual_col(&self, j: usize) -> Vec<F> {
        let x = self.points.point(self.cols[j]);
        let mut col: Vec<F> = self
            .rows
            .iter()
            .map(|&r| self.cov.between(self.points.point(r), x))
            .collect();
        for (u, v) in self.terms.u.iter().zip(self.terms.v.iter()) {
            subtract_scaled(&mut col, v[j], u);
        }
        col
    }

    /// Adds the cross through a pivot found by rook pivoting from row `i`
    /// (whose residual is `row`): the pivot is the largest entry of its row
    /// and — unless the search is cut short — of its column.  Returns the
    /// norm of the new term, or `None` when the row holds no pivot.
    fn add_cross(&mut self, mut i: usize, mut row: Vec<F>) -> Option<F> {
        let mut step = 0;
        let (j, col) = loop {
            let Some(j) = largest_unused(&row, &self.used_cols) else {
                self.used_rows[i] = true;
                return None;
            };
            let col = self.residual_col(j);
            step += 1;
            match largest_unused(&col, &self.used_rows) {
                Some(better)
                    if better != i && col[better].abs() > col[i].abs() && step < ROOK_STEPS =>
                {
                    i = better;
                    row = self.residual_row(i);
                }
                _ => break (j, col),
            }
        };
        let pivot = col[i];
        if pivot == F::zero() || !pivot.is_finite() {
            self.used_rows[i] = true;
            return None;
        }
        let u: Vec<F> = col.iter().map(|&value| value / pivot).collect();
        let v = row;
        let mut cross_terms = F::zero();
        for (old_u, old_v) in self.terms.u.iter().zip(self.terms.v.iter()) {
            cross_terms += dot(old_u, &u) * dot(old_v, &v);
        }
        let term_sq = dot(&u, &u) * dot(&v, &v);
        self.norm_sq += cross_terms + cross_terms + term_sq;
        self.terms.u.push(u);
        self.terms.v.push(v);
        self.used_rows[i] = true;
        self.used_cols[j] = true;
        Some(term_sq.sqrt())
    }
}

/// Rows sampled by verification round `round` (counted from 1) of a block
/// side with `n` rows and current rank `rank`: half of the sample from the
/// rows nearest to the cut (`nearest`, a different stretch every round),
/// half spread evenly (with an offset that changes every round).
fn verification_sample(n: usize, rank: usize, round: usize, nearest: &[usize]) -> Vec<usize> {
    if rank + VERIFICATION_EXTRA >= n {
        return (0..n).collect();
    }
    let size = rank + VERIFICATION_EXTRA;
    let half = size.div_ceil(2);
    let mut sample = Vec::with_capacity(size + half);
    let first = ((round - 1) * half) % n;
    sample.extend((0..half).map(|offset| nearest[(first + offset) % n]));
    let stride = (n / (size / 2).max(1)).max(1);
    let offset = (round * 7919) % stride;
    sample.extend((offset..n).step_by(stride));
    sample.sort_unstable();
    sample.dedup();
    sample
}

/// Adaptive cross approximation with rook pivoting and sampled verification
/// of the block between the sample points `rows` and `cols`, cut along
/// coordinate `axis` (`rows` on the lower side).
fn compress_cross<F: EnhancedKrigingFloat>(
    cov: &CovarianceModel<F>,
    points: &PointSet<F>,
    sides: (&[usize], &[usize]),
    axis: usize,
    tolerance: F,
    floor: F,
) -> LowRank<F> {
    let (rows, cols) = sides;
    let (n_rows, n_cols) = (rows.len(), cols.len());
    let coordinate = |index: usize| points.point(index)[axis];
    let by_coordinate = |a: &usize, b: &usize, side: &[usize]| {
        coordinate(side[*a])
            .partial_cmp(&coordinate(side[*b]))
            .unwrap_or(Ordering::Equal)
            .then(side[*a].cmp(&side[*b]))
    };
    // rows nearest to the cut first (largest coordinate), columns likewise
    // (smallest coordinate)
    let mut nearest_rows: Vec<usize> = (0..n_rows).collect();
    nearest_rows.sort_unstable_by(|a, b| by_coordinate(b, a, rows));
    let mut nearest_cols: Vec<usize> = (0..n_cols).collect();
    nearest_cols.sort_unstable_by(|a, b| by_coordinate(a, b, cols));

    let mut cross = CrossApproximation {
        cov,
        points,
        rows,
        cols,
        terms: LowRank::zero(),
        used_rows: vec![false; n_rows],
        used_cols: vec![false; n_cols],
        norm_sq: F::zero(),
    };
    let max_rank = n_rows.min(n_cols);
    let share = |n: usize| F::from_usize(n).unwrap_or_else(F::one).sqrt();
    // candidate pivot rows, the most promising last; a row that comes from an
    // offending column is used whatever the norm of its own residual
    let mut pending: Vec<(usize, bool)> = vec![(nearest_rows[0], true)];
    let mut last_term = F::infinity();
    let mut round = 0;
    let mut clean_rounds = 0;
    while cross.terms.u.len() < max_rank {
        let reference = cross.norm_sq.max(F::zero()).sqrt().max(floor);
        let row_bound = tolerance * reference / share(n_rows);
        let (i, row) = if let Some((i, forced)) = pending.pop() {
            if cross.used_rows[i] {
                continue;
            }
            let row = cross.residual_row(i);
            if !forced && dot(&row, &row).sqrt() <= row_bound {
                continue;
            }
            (i, row)
        } else {
            // the usual choice: the largest entry of the last column, as
            // long as the last term is not small
            let usual = match cross.terms.u.last() {
                Some(last) if last_term > tolerance * reference => {
                    largest_unused(last, &cross.used_rows)
                }
                _ => None,
            };
            if let Some(i) = usual {
                (i, cross.residual_row(i))
            } else {
                // the estimate says "converged" (or the last column leads
                // nowhere): look at the residual
                round += 1;
                let rank = cross.terms.u.len();
                let mut offenders: Vec<(F, usize, bool)> = Vec::new();
                for i in verification_sample(n_rows, rank, round, &nearest_rows) {
                    if cross.used_rows[i] {
                        continue;
                    }
                    let row = cross.residual_row(i);
                    let norm = dot(&row, &row).sqrt();
                    if norm > row_bound {
                        offenders.push((norm, i, false));
                    }
                }
                let col_bound = tolerance * reference / share(n_cols);
                for j in verification_sample(n_cols, rank, round, &nearest_cols) {
                    if cross.used_cols[j] {
                        continue;
                    }
                    let col = cross.residual_col(j);
                    let norm = dot(&col, &col).sqrt();
                    if norm > col_bound {
                        if let Some(i) = largest_unused(&col, &cross.used_rows) {
                            offenders.push((norm, i, true));
                        }
                    }
                }
                if offenders.is_empty() {
                    clean_rounds += 1;
                    if clean_rounds >= 2 {
                        break;
                    }
                } else {
                    clean_rounds = 0;
                    offenders.sort_unstable_by(|a, b| {
                        a.0.partial_cmp(&b.0)
                            .unwrap_or(Ordering::Equal)
                            .then(b.1.cmp(&a.1))
                    });
                    pending = offenders
                        .into_iter()
                        .map(|(_, i, forced)| (i, forced))
                        .collect();
                }
                continue;
            }
        };
        if let Some(term) = cross.add_cross(i, row) {
            last_term = term;
            clean_rounds = 0;
        }
    }
    cross.terms
}

/// The rows of a block that can hold significant entries: `side.0` are the
/// sample points of the rows, `side.1` the number of columns, `cut` the
/// coordinate along which the block is cut and the coordinate of the
/// nearest point of the other side.
///
/// Every correlation function decreases with the distance, and the scaled
/// distance of two points is at least that of their coordinates along the
/// cut, so every entry of row `i` is at most `b_i = σ² ρ(gap_i)`.  The rows
/// with the smallest bounds are left out as long as the entries left out,
/// bounded by `Σ columns · b_i²`, stay below `budget_sq` in the squared
/// Frobenius norm.  Returns the rows kept, ascending.
fn significant<F: EnhancedKrigingFloat>(
    cov: &CovarianceModel<F>,
    points: &PointSet<F>,
    side: (&[usize], usize),
    cut: (usize, F),
    budget_sq: F,
) -> Vec<usize> {
    let (members, other_len) = side;
    let (axis, nearest_other) = cut;
    let width = F::from_usize(other_len).unwrap_or_else(F::one);
    let mut bounds: Vec<(F, usize)> = members
        .iter()
        .enumerate()
        .map(|(local, &index)| {
            let gap = (points.point(index)[axis] - nearest_other).abs() * cov.inverse_scales[axis];
            (cov.at_distance(gap), local)
        })
        .collect();
    bounds.sort_unstable_by(|a, b| {
        a.0.partial_cmp(&b.0)
            .unwrap_or(Ordering::Equal)
            .then(a.1.cmp(&b.1))
    });
    let mut left_out = F::zero();
    let mut first_kept = 0;
    for &(bound, _) in &bounds {
        left_out += width * bound * bound;
        if left_out > budget_sq {
            break;
        }
        first_kept += 1;
    }
    let mut kept: Vec<usize> = bounds[first_kept..]
        .iter()
        .map(|&(_, local)| local)
        .collect();
    kept.sort_unstable();
    kept
}

/// The vector of length `len` with `values` at the positions `at`
fn scatter<F: EnhancedKrigingFloat>(values: &[F], at: &[usize], len: usize) -> Vec<F> {
    let mut out = vec![F::zero(); len];
    for (&value, &position) in values.iter().zip(at.iter()) {
        out[position] = value;
    }
    out
}

/// Compresses the block between the sample points `sides.0` (rows, on the
/// lower side of the cut along coordinate `axis`) and `sides.1` (columns)
/// to `|B − U Vᵀ|_F <= tolerance · max(|B|_F, floor)` for `bound =
/// (tolerance, floor)`: rows and columns without significant entries are
/// left out, the rest is compressed explicitly when it has at most
/// `dense_limit` entries and by cross approximation otherwise.
pub(super) fn compress_block<F: EnhancedKrigingFloat>(
    cov: &CovarianceModel<F>,
    points: &PointSet<F>,
    sides: (&[usize], &[usize]),
    axis: usize,
    bound: (F, F),
    dense_limit: usize,
) -> LowRank<F> {
    let (rows, cols) = sides;
    let (tolerance, floor) = bound;
    // half of the bound for the entries that are dropped, half for the
    // compression of the rest
    let half = tolerance / (F::one() + F::one());
    let dropped_sq = half * floor * half * floor / (F::one() + F::one());
    let coordinate = |index: usize| points.point(index)[axis];
    let lowest_col = cols
        .iter()
        .fold(F::infinity(), |m, &c| m.min(coordinate(c)));
    let highest_row = rows
        .iter()
        .fold(F::neg_infinity(), |m, &r| m.max(coordinate(r)));
    let near_rows = significant(
        cov,
        points,
        (rows, cols.len()),
        (axis, lowest_col),
        dropped_sq,
    );
    let near_cols = significant(
        cov,
        points,
        (cols, rows.len()),
        (axis, highest_row),
        dropped_sq,
    );
    let band_rows: Vec<usize> = near_rows.iter().map(|&i| rows[i]).collect();
    let band_cols: Vec<usize> = near_cols.iter().map(|&j| cols[j]).collect();
    let band = if band_rows.is_empty() || band_cols.is_empty() {
        LowRank::zero()
    } else if band_rows.len() * band_cols.len() <= dense_limit {
        let mut entries = Vec::with_capacity(band_rows.len() * band_cols.len());
        for &r in &band_rows {
            let x = points.point(r);
            entries.extend(band_cols.iter().map(|&c| cov.between(x, points.point(c))));
        }
        compress_dense(entries, band_rows.len(), band_cols.len(), half, floor)
    } else {
        compress_cross(cov, points, (&band_rows, &band_cols), axis, half, floor)
    };
    LowRank {
        u: band
            .u
            .iter()
            .map(|u| scatter(u, &near_rows, rows.len()))
            .collect(),
        v: band
            .v
            .iter()
            .map(|v| scatter(v, &near_cols, cols.len()))
            .collect(),
    }
}

impl<F: EnhancedKrigingFloat> Compression<F> {
    /// Bisects the points and compresses every off-diagonal block to the
    /// relative tolerance `tolerance`; blocks of more than `dense_limit`
    /// (significant) entries are compressed without being formed.
    pub(super) fn new(
        cov: &CovarianceModel<F>,
        points: &PointSet<F>,
        leaf_size: usize,
        tolerance: F,
        dense_limit: usize,
    ) -> Self {
        let n = points.len();
        let mut order: Vec<usize> = (0..n).collect();
        let mut nodes = Vec::new();
        let (_, levels) = build_tree(cov, points, leaf_size, &mut order, &mut nodes, (0, n));
        let level_count = F::from_usize(levels.max(1)).unwrap_or_else(F::one);
        let mut blocks = Vec::with_capacity(nodes.len());
        for node in &nodes {
            if node.left == 0 {
                blocks.push(LowRank::zero());
                continue;
            }
            let rows = &order[node.start..node.mid];
            let cols = &order[node.mid..node.end];
            let smaller = F::from_usize(rows.len().min(cols.len())).unwrap_or_else(F::one);
            let floor = (cov.sigma_sq + cov.nugget) * (smaller / level_count).sqrt();
            blocks.push(compress_block(
                cov,
                points,
                (rows, cols),
                node.axis,
                (tolerance, floor),
                dense_limit,
            ));
        }
        Self {
            order,
            nodes,
            blocks,
        }
    }

    /// Largest rank of an off-diagonal block
    pub(super) fn max_rank(&self) -> usize {
        self.blocks.iter().map(|b| b.u.len()).max().unwrap_or(0)
    }
}

/// A factored node: `W` of the points it owns
#[derive(Debug, Clone)]
enum Factor<F> {
    /// Cholesky factor of a leaf
    Leaf(LowerFactor<F>),
    /// `diag(W_a, W_b) (I + Q (T − I) Qᵀ)`
    Split {
        left: usize,
        right: usize,
        /// Number of points of the left child
        left_len: usize,
        q_left: Vec<Vec<F>>,
        q_right: Vec<Vec<F>>,
        /// `T`
        middle: LowerFactor<F>,
    },
}

/// `x ← Ω x` for the node `id`, whose points `x` holds
fn whiten<F: EnhancedKrigingFloat>(factors: &[Option<Factor<F>>], id: usize, x: &mut [F]) {
    match &factors[id] {
        None => {}
        Some(Factor::Leaf(factor)) => factor.forward(x),
        Some(Factor::Split {
            left,
            right,
            left_len,
            q_left,
            q_right,
            middle,
        }) => {
            let (a, b) = x.split_at_mut(*left_len);
            whiten(factors, *left, a);
            whiten(factors, *right, b);
            if q_left.is_empty() && q_right.is_empty() {
                return;
            }
            let mut coefficients: Vec<F> = q_left.iter().map(|q| dot(q, a)).collect();
            coefficients.extend(q_right.iter().map(|q| dot(q, b)));
            let mut solved = coefficients.clone();
            middle.forward(&mut solved);
            for (t, q) in q_left.iter().enumerate() {
                subtract_scaled(a, coefficients[t] - solved[t], q);
            }
            let shift = q_left.len();
            for (t, q) in q_right.iter().enumerate() {
                subtract_scaled(b, coefficients[shift + t] - solved[shift + t], q);
            }
        }
    }
}

/// The fitted HODLR model
#[derive(Debug, Clone)]
pub(super) struct HodlrModel<F> {
    /// `order[position]` is the sample point at a position of the tree order
    order: Vec<usize>,
    /// Factor of every node (always present after the fit)
    factors: Vec<Option<Factor<F>>>,
    trend: Trend<F>,
    /// Trend fit in the tree order
    fit: TrendFit<F>,
    max_rank: usize,
}

impl<F: EnhancedKrigingFloat> HodlrModel<F> {
    /// Compresses, factors and fits the model.
    pub(super) fn new(
        cov: &CovarianceModel<F>,
        trend: Trend<F>,
        points: &PointSet<F>,
        values: &[F],
        leaf_size: usize,
        tolerance: F,
    ) -> InterpolateResult<Self> {
        let compression = Compression::new(cov, points, leaf_size, tolerance, DENSE_BLOCK_LIMIT);
        Self::from_compression(cov, trend, points, values, compression)
    }

    /// Factors a compressed matrix and fits the model.
    pub(super) fn from_compression(
        cov: &CovarianceModel<F>,
        trend: Trend<F>,
        points: &PointSet<F>,
        values: &[F],
        compression: Compression<F>,
    ) -> InterpolateResult<Self> {
        let max_rank = compression.max_rank();
        let Compression {
            order,
            nodes,
            blocks,
        } = compression;
        let n = order.len();
        let mut factors: Vec<Option<Factor<F>>> = vec![None; nodes.len()];
        // children have larger indices than their parent
        for (id, (node, block)) in nodes.iter().zip(blocks).enumerate().rev() {
            let factor = if node.left == 0 {
                let members = &order[node.start..node.end];
                let m = members.len();
                let mut matrix = Array2::zeros((m, m));
                for i in 0..m {
                    matrix[[i, i]] = cov.sigma_sq + cov.nugget;
                    for j in 0..i {
                        let c = cov.between(points.point(members[i]), points.point(members[j]));
                        matrix[[i, j]] = c;
                        matrix[[j, i]] = c;
                    }
                }
                Factor::Leaf(LowerFactor::cholesky(&matrix).ok_or_else(|| {
                    InterpolateError::NumericalInstability {
                        message: format!(
                            "HODLR kriging: the covariance matrix of a leaf of {m} points is not \
                         positive definite to working precision (coincident or nearly \
                         coincident points): {NOT_POSITIVE_DEFINITE_ADVICE}"
                        ),
                    }
                })?)
            } else {
                let LowRank { mut u, mut v } = block;
                for column in u.iter_mut() {
                    whiten(&factors, node.left, column);
                }
                for column in v.iter_mut() {
                    whiten(&factors, node.right, column);
                }
                let left_len = node.mid - node.start;
                let right_len = node.end - node.mid;
                let rank = u.len();
                let (q_left, r_left) = thin_qr(u, left_len);
                let (q_right, r_right) = thin_qr(v, right_len);
                let (k_left, k_right) = (q_left.len(), q_right.len());
                let size = k_left + k_right;
                let mut middle = Array2::zeros((size, size));
                for a in 0..size {
                    middle[[a, a]] = F::one();
                }
                for a in 0..k_left {
                    for b in 0..k_right {
                        let s = dot(
                            &r_left[a * rank..(a + 1) * rank],
                            &r_right[b * rank..(b + 1) * rank],
                        );
                        middle[[a, k_left + b]] = s;
                        middle[[k_left + b, a]] = s;
                    }
                }
                let middle = if size == 0 {
                    LowerFactor::empty()
                } else {
                    LowerFactor::cholesky(&middle).ok_or_else(|| {
                        InterpolateError::NumericalInstability {
                            message: format!(
                                "HODLR kriging: the compressed covariance matrix is not positive \
                             definite (block of {left_len} x {right_len} points, rank {rank}): \
                             decrease the HODLR tolerance or increase the nugget"
                            ),
                        }
                    })?
                };
                Factor::Split {
                    left: node.left,
                    right: node.right,
                    left_len,
                    q_left,
                    q_right,
                    middle,
                }
            };
            factors[id] = Some(factor);
        }

        let p = trend.len();
        let rows: Vec<Vec<F>> = order.iter().map(|&i| trend.at(points.point(i))).collect();
        let mut whitened_trend = vec![F::zero(); n * p];
        let mut column = vec![F::zero(); n];
        for j in 0..p {
            for (entry, row) in column.iter_mut().zip(rows.iter()) {
                *entry = row[j];
            }
            whiten(&factors, 0, &mut column);
            for (i, &value) in column.iter().enumerate() {
                whitened_trend[i * p + j] = value;
            }
        }
        let mut whitened_values: Vec<F> = order.iter().map(|&i| values[i]).collect();
        whiten(&factors, 0, &mut whitened_values);
        let fit = TrendFit::new(whitened_trend, whitened_values)?;
        Ok(Self {
            order,
            factors,
            trend,
            fit,
            max_rank,
        })
    }

    /// Largest rank of an off-diagonal block
    pub(super) fn max_rank(&self) -> usize {
        self.max_rank
    }

    /// `x ← Ω x` for a vector in the tree order
    #[cfg(test)]
    pub(super) fn whiten_in_tree_order(&self, x: &mut [F]) {
        whiten(&self.factors, 0, x);
    }

    /// Prediction and variance of the noise-free field at `query`
    pub(super) fn predict(
        &self,
        cov: &CovarianceModel<F>,
        points: &PointSet<F>,
        query: &[F],
    ) -> (F, F) {
        let mut cross: Vec<F> = self
            .order
            .iter()
            .map(|&i| cov.between(query, points.point(i)))
            .collect();
        whiten(&self.factors, 0, &mut cross);
        self.fit
            .predict(&cross, &self.trend.at(query), cov.sigma_sq)
    }

    /// Trend coefficients of the monomials of the original coordinates
    pub(super) fn trend_coefficients(&self) -> InterpolateResult<Array1<F>> {
        self.trend.raw_coefficients(self.fit.beta())
    }
}
