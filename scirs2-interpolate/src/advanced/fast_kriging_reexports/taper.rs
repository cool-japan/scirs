//! Kriging with a tapered covariance, solved exactly by a sparse Cholesky
//! factorization.
//!
//! The covariance `C(x, x')` is multiplied by a compactly supported
//! correlation function of the Euclidean distance of the (unscaled)
//! coordinates, `ψ(|x − x'| / range)` with the Wendland function of
//! smoothness C²
//!
//! ```text
//! ψ(t) = (1 − t)₊^(l + 1) ((l + 1) t + 1),      l = max(3, ⌊dim / 2⌋ + 2)
//! ```
//!
//! which is positive definite in `dim` dimensions (the classical `(1 − t)⁴
//! (4 t + 1)` up to three dimensions; the degree grows with the dimension
//! because that function is not positive definite beyond three), so the
//! product is a valid covariance.  Its matrix
//! `K̃` is sparse: only sample points closer than `range` are coupled.
//!
//! `K̃ + nugget I` is factored once, `P K̃ Pᵀ = L Lᵀ`, with the elimination
//! order `P` of a geometric nested dissection: the points are cut by a slab
//! of width `range` orthogonal to the coordinate of largest extent — points
//! on the two sides of the slab are not coupled —, the two sides are ordered
//! recursively and the slab is eliminated last.  The factorization is the
//! up-looking sparse Cholesky algorithm on the elimination tree; a pivot
//! that is not positive beyond its rounding error is an error.  The
//! whitening is `Ω = L⁻¹ P`; for a query only the columns on the paths of
//! the elimination tree above its neighbours take part in the solve.

use super::common::{CovarianceModel, PointSet, Trend, TrendFit, NOT_POSITIVE_DEFINITE_ADVICE};
use super::kdtree::KdTree;
use crate::advanced::enhanced_kriging::EnhancedKrigingFloat;
use crate::error::{InterpolateError, InterpolateResult};
use scirs2_core::ndarray::Array1;

/// "No parent" in the elimination tree
const ROOT: usize = usize::MAX;

/// Subsets of at most this many points are not dissected further
const DISSECTION_LEAF: usize = 8;

/// The Wendland function of smoothness C² that is positive definite in `dim`
/// dimensions — `(1 − t)₊^(l + 1) ((l + 1) t + 1)` with `l = max(3, ⌊dim /
/// 2⌋ + 2)` — at the distance `t` relative to its support
pub(super) fn wendland<F: EnhancedKrigingFloat>(t: F, dim: usize) -> F {
    if t.is_nan() || t >= F::one() {
        return F::zero();
    }
    let exponent = (dim / 2 + 2).max(3) + 1;
    let base = F::one() - t;
    let mut power = F::one();
    for _ in 0..exponent {
        power *= base;
    }
    let slope = F::from_usize(exponent).unwrap_or_else(F::one);
    power * (slope * t + F::one())
}

/// Elimination order of a geometric nested dissection: `order[k]` is the
/// point eliminated at step `k`.
///
/// A set of points is cut along its coordinate of largest extent at the
/// median (at the midpoint when one side of the median cut would be empty):
/// the points within `range / 2` of the cut form the separator, which is
/// eliminated after the two sides.  A set whose extent does not exceed
/// `range`, or of at most [`DISSECTION_LEAF`] points, is ordered by index.
pub(super) fn nested_dissection<F: EnhancedKrigingFloat>(
    points: &PointSet<F>,
    range: F,
) -> Vec<usize> {
    let n = points.len();
    let half = range / (F::one() + F::one());
    let mut order = vec![0_usize; n];
    // (points of the subset, first position of the subset in the order)
    let mut stack: Vec<(Vec<usize>, usize)> = vec![((0..n).collect(), 0)];
    while let Some((subset, first)) = stack.pop() {
        let mut split = None;
        if subset.len() > DISSECTION_LEAF {
            let mut widest = F::zero();
            let mut bounds = (F::zero(), F::zero());
            let mut axis = 0;
            for k in 0..points.dim {
                let mut low = F::infinity();
                let mut high = F::neg_infinity();
                for &i in &subset {
                    low = low.min(points.point(i)[k]);
                    high = high.max(points.point(i)[k]);
                }
                if high - low > widest {
                    widest = high - low;
                    bounds = (low, high);
                    axis = k;
                }
            }
            if widest > range {
                let mut coordinates: Vec<F> =
                    subset.iter().map(|&i| points.point(i)[axis]).collect();
                let middle = coordinates.len() / 2;
                coordinates.select_nth_unstable_by(middle, |a, b| {
                    a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal)
                });
                let median = coordinates[middle];
                let cut = if bounds.0 <= median - half && bounds.1 > median + half {
                    median
                } else {
                    bounds.0 / (F::one() + F::one()) + bounds.1 / (F::one() + F::one())
                };
                split = Some((axis, cut));
            }
        }
        match split {
            None => {
                let mut sorted = subset;
                sorted.sort_unstable();
                for (offset, index) in sorted.into_iter().enumerate() {
                    order[first + offset] = index;
                }
            }
            Some((axis, cut)) => {
                let mut below = Vec::new();
                let mut above = Vec::new();
                let mut separator = Vec::new();
                for &i in &subset {
                    let x = points.point(i)[axis];
                    if x <= cut - half {
                        below.push(i);
                    } else if x > cut + half {
                        above.push(i);
                    } else {
                        separator.push(i);
                    }
                }
                if below.is_empty() || above.is_empty() {
                    // rounding at the cut: no dissection of this subset
                    let mut sorted = subset;
                    sorted.sort_unstable();
                    for (offset, index) in sorted.into_iter().enumerate() {
                        order[first + offset] = index;
                    }
                    continue;
                }
                separator.sort_unstable();
                let after_sides = first + below.len() + above.len();
                for (offset, index) in separator.into_iter().enumerate() {
                    order[after_sides + offset] = index;
                }
                let second = first + below.len();
                stack.push((below, first));
                stack.push((above, second));
            }
        }
    }
    order
}

/// Sparse lower-triangular Cholesky factor in compressed-column storage
#[derive(Debug, Clone)]
pub(super) struct SparseCholesky<F> {
    n: usize,
    /// Column `j` occupies `col_ptr[j]..col_ptr[j + 1]`; its first entry is
    /// the diagonal and the row indices ascend
    col_ptr: Vec<usize>,
    row_idx: Vec<usize>,
    values: Vec<F>,
    /// Parent of every column in the elimination tree ([`ROOT`] for a root)
    parent: Vec<usize>,
}

/// Nonzero pattern of row `k` of the factor (without the diagonal), in an
/// order in which every column comes after the columns it depends on:
/// written to `stack[top..n]`, `top` returned.
fn row_pattern(
    k: usize,
    column_rows: &[usize],
    parent: &[usize],
    flag: &mut [usize],
    stack: &mut [usize],
    path: &mut Vec<usize>,
) -> usize {
    let mut top = stack.len();
    flag[k] = k;
    for &row in column_rows {
        if row >= k {
            continue;
        }
        path.clear();
        let mut i = row;
        while flag[i] != k {
            path.push(i);
            flag[i] = k;
            i = parent[i];
        }
        while let Some(node) = path.pop() {
            top -= 1;
            stack[top] = node;
        }
    }
    top
}

impl<F: EnhancedKrigingFloat> SparseCholesky<F> {
    /// Factors the symmetric matrix whose upper triangle (entries `(i, k)`
    /// with `i <= k`) is given by columns.  Returns the index of the first
    /// pivot that is not positive beyond its rounding error as the error.
    pub(super) fn factor(
        n: usize,
        upper_ptr: &[usize],
        upper_rows: &[usize],
        upper_values: &[F],
    ) -> Result<Self, usize> {
        // elimination tree
        let mut parent = vec![ROOT; n];
        let mut ancestor = vec![ROOT; n];
        for k in 0..n {
            for &row in &upper_rows[upper_ptr[k]..upper_ptr[k + 1]] {
                let mut i = row;
                while i < k {
                    let next = ancestor[i];
                    ancestor[i] = k;
                    if next == ROOT {
                        parent[i] = k;
                        break;
                    }
                    i = next;
                }
            }
        }
        // column counts from the row patterns
        let mut flag = vec![ROOT; n];
        let mut stack = vec![0_usize; n];
        let mut path = Vec::new();
        let mut counts = vec![1_usize; n];
        for k in 0..n {
            let rows = &upper_rows[upper_ptr[k]..upper_ptr[k + 1]];
            let top = row_pattern(k, rows, &parent, &mut flag, &mut stack, &mut path);
            for &j in &stack[top..] {
                counts[j] += 1;
            }
        }
        let mut col_ptr = vec![0_usize; n + 1];
        for j in 0..n {
            col_ptr[j + 1] = col_ptr[j] + counts[j];
        }
        let total = col_ptr[n];
        let mut row_idx = vec![0_usize; total];
        let mut values = vec![F::zero(); total];
        // next free slot of every column (the first slot is the diagonal)
        let mut next: Vec<usize> = col_ptr[..n].to_vec();
        let mut x = vec![F::zero(); n];
        flag.iter_mut().for_each(|f| *f = ROOT);
        for k in 0..n {
            let range = upper_ptr[k]..upper_ptr[k + 1];
            let rows = &upper_rows[range.clone()];
            let top = row_pattern(k, rows, &parent, &mut flag, &mut stack, &mut path);
            for (&row, &value) in rows.iter().zip(upper_values[range].iter()) {
                if row <= k {
                    x[row] = value;
                }
            }
            let diagonal = x[k];
            let mut pivot = diagonal;
            x[k] = F::zero();
            let mut terms = 0_usize;
            for &j in &stack[top..] {
                let l_kj = x[j] / values[col_ptr[j]];
                x[j] = F::zero();
                for slot in col_ptr[j] + 1..next[j] {
                    x[row_idx[slot]] -= values[slot] * l_kj;
                }
                pivot -= l_kj * l_kj;
                row_idx[next[j]] = k;
                values[next[j]] = l_kj;
                next[j] += 1;
                terms += 1;
            }
            // every term of the pivot is bounded by the diagonal entry
            let noise = diagonal * F::epsilon() * F::from_usize(terms + 2).unwrap_or_else(F::one);
            if !pivot.is_finite() || pivot <= noise {
                return Err(k);
            }
            row_idx[next[k]] = k;
            values[next[k]] = pivot.sqrt();
            next[k] += 1;
        }
        Ok(Self {
            n,
            col_ptr,
            row_idx,
            values,
            parent,
        })
    }

    /// Number of stored entries of the factor
    pub(super) fn nonzeros(&self) -> usize {
        self.values.len()
    }

    /// Solves `L v = b` in place for a dense right-hand side
    pub(super) fn forward(&self, x: &mut [F]) {
        for j in 0..self.n {
            let start = self.col_ptr[j];
            let xj = x[j] / self.values[start];
            x[j] = xj;
            for slot in start + 1..self.col_ptr[j + 1] {
                x[self.row_idx[slot]] -= self.values[slot] * xj;
            }
        }
    }

    /// Solves `L v = b` in place for a right-hand side that is zero outside
    /// `nonzeros`: only the columns on the paths of the elimination tree
    /// from the nonzeros to the roots are visited.  They are returned (in
    /// ascending order) in `reach`; the solution is zero elsewhere.
    /// `marks` must not contain `stamp`.
    pub(super) fn forward_sparse(
        &self,
        nonzeros: &[usize],
        x: &mut [F],
        marks: &mut [usize],
        stamp: usize,
        reach: &mut Vec<usize>,
    ) {
        reach.clear();
        for &start in nonzeros {
            let mut j = start;
            while j != ROOT && marks[j] != stamp {
                marks[j] = stamp;
                reach.push(j);
                j = self.parent[j];
            }
        }
        reach.sort_unstable();
        for &j in reach.iter() {
            let start = self.col_ptr[j];
            let xj = x[j] / self.values[start];
            x[j] = xj;
            for slot in start + 1..self.col_ptr[j + 1] {
                x[self.row_idx[slot]] -= self.values[slot] * xj;
            }
        }
    }
}

/// The tapered covariance matrix of the sample points (with the nugget on
/// the diagonal) in compressed-row storage: row `i` lists every sample point
/// closer than `range`, itself included, in ascending order.
pub(super) struct TaperedMatrix<F> {
    pub(super) row_ptr: Vec<usize>,
    pub(super) col_idx: Vec<usize>,
    pub(super) values: Vec<F>,
}

/// Assembles the tapered covariance matrix with a radius search per point.
pub(super) fn tapered_matrix<F: EnhancedKrigingFloat>(
    cov: &CovarianceModel<F>,
    points: &PointSet<F>,
    tree: &KdTree<F>,
    range: F,
) -> TaperedMatrix<F> {
    let n = points.len();
    let mut row_ptr = Vec::with_capacity(n + 1);
    let mut col_idx = Vec::new();
    let mut values = Vec::new();
    row_ptr.push(0);
    for i in 0..n {
        let centre = points.point(i);
        for (distance_sq, j) in tree.within(points, centre, range * range) {
            let value = if i == j {
                cov.sigma_sq + cov.nugget
            } else {
                cov.between(centre, points.point(j))
                    * wendland(distance_sq.sqrt() / range, points.dim)
            };
            col_idx.push(j);
            values.push(value);
        }
        row_ptr.push(col_idx.len());
    }
    TaperedMatrix {
        row_ptr,
        col_idx,
        values,
    }
}

/// Buffers of the sparse solves of one call of `predict`
pub(super) struct TaperWorkspace<F> {
    x: Vec<F>,
    marks: Vec<usize>,
    stamp: usize,
    nonzeros: Vec<usize>,
    reach: Vec<usize>,
}

/// The fitted tapered model
#[derive(Debug, Clone)]
pub(super) struct TaperModel<F> {
    range: F,
    /// Tree in the Euclidean metric of the unscaled coordinates
    tree: KdTree<F>,
    /// Position of every sample point in the elimination order
    position: Vec<usize>,
    factor: SparseCholesky<F>,
    trend: Trend<F>,
    /// Trend fit in the elimination order
    fit: TrendFit<F>,
    /// Number of coupled pairs of distinct sample points
    pairs: usize,
}

impl<F: EnhancedKrigingFloat> TaperModel<F> {
    /// Fits kriging with the tapered covariance.
    pub(super) fn new(
        cov: &CovarianceModel<F>,
        trend: Trend<F>,
        points: &PointSet<F>,
        values: &[F],
        range: F,
    ) -> InterpolateResult<Self> {
        let n = points.len();
        let tree = KdTree::new(points, vec![F::one(); points.dim]);
        let matrix = tapered_matrix(cov, points, &tree, range);
        let pairs = (matrix.col_idx.len() - n) / 2;

        let order = nested_dissection(points, range);
        let mut position = vec![0_usize; n];
        for (k, &index) in order.iter().enumerate() {
            position[index] = k;
        }
        // upper triangle of the permuted matrix, by columns
        let mut upper_ptr = Vec::with_capacity(n + 1);
        let mut upper_rows = Vec::new();
        let mut upper_values = Vec::new();
        upper_ptr.push(0);
        for (k, &index) in order.iter().enumerate() {
            for slot in matrix.row_ptr[index]..matrix.row_ptr[index + 1] {
                let row = position[matrix.col_idx[slot]];
                if row <= k {
                    upper_rows.push(row);
                    upper_values.push(matrix.values[slot]);
                }
            }
            upper_ptr.push(upper_rows.len());
        }
        let factor =
            SparseCholesky::factor(n, &upper_ptr, &upper_rows, &upper_values).map_err(|pivot| {
                InterpolateError::NumericalInstability {
                    message: format!(
                    "tapered kriging: the tapered covariance matrix is not positive definite to \
                     working precision (pivot of sample point {}; coincident or nearly \
                     coincident points): {NOT_POSITIVE_DEFINITE_ADVICE}",
                    order[pivot]
                ),
                }
            })?;

        let p = trend.len();
        let rows: Vec<Vec<F>> = order.iter().map(|&i| trend.at(points.point(i))).collect();
        let mut whitened_trend = vec![F::zero(); n * p];
        let mut column = vec![F::zero(); n];
        for j in 0..p {
            for (entry, row) in column.iter_mut().zip(rows.iter()) {
                *entry = row[j];
            }
            factor.forward(&mut column);
            for (i, &value) in column.iter().enumerate() {
                whitened_trend[i * p + j] = value;
            }
        }
        let mut whitened_values: Vec<F> = order.iter().map(|&i| values[i]).collect();
        factor.forward(&mut whitened_values);
        let fit = TrendFit::new(whitened_trend, whitened_values)?;
        Ok(Self {
            range,
            tree,
            position,
            factor,
            trend,
            fit,
            pairs,
        })
    }

    /// Number of coupled pairs of distinct sample points (off-diagonal
    /// nonzeros of the tapered covariance matrix, counted once)
    pub(super) fn pairs(&self) -> usize {
        self.pairs
    }

    /// Number of stored entries of the Cholesky factor
    pub(super) fn factor_nonzeros(&self) -> usize {
        self.factor.nonzeros()
    }

    /// Buffers for [`TaperModel::predict`]
    pub(super) fn workspace(&self) -> TaperWorkspace<F> {
        let n = self.position.len();
        TaperWorkspace {
            x: vec![F::zero(); n],
            marks: vec![ROOT; n],
            stamp: 0,
            nonzeros: Vec::new(),
            reach: Vec::new(),
        }
    }

    /// Prediction and variance of the noise-free field at `query`
    pub(super) fn predict(
        &self,
        cov: &CovarianceModel<F>,
        points: &PointSet<F>,
        query: &[F],
        work: &mut TaperWorkspace<F>,
    ) -> (F, F) {
        work.nonzeros.clear();
        for (distance_sq, j) in self.tree.within(points, query, self.range * self.range) {
            let value = cov.between(query, points.point(j))
                * wendland(distance_sq.sqrt() / self.range, points.dim);
            if value != F::zero() {
                let row = self.position[j];
                work.x[row] = value;
                work.nonzeros.push(row);
            }
        }
        self.factor.forward_sparse(
            &work.nonzeros,
            &mut work.x,
            &mut work.marks,
            work.stamp,
            &mut work.reach,
        );
        work.stamp += 1;
        let result =
            self.fit
                .predict_sparse(&work.reach, &work.x, &self.trend.at(query), cov.sigma_sq);
        for &row in &work.reach {
            work.x[row] = F::zero();
        }
        result
    }

    /// Trend coefficients of the monomials of the original coordinates
    pub(super) fn trend_coefficients(&self) -> InterpolateResult<Array1<F>> {
        self.trend.raw_coefficients(self.fit.beta())
    }
}
