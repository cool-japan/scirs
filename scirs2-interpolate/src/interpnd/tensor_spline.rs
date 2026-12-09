//! Tensor-product evaluation engines of [`super::RegularGridInterpolator`].
//!
//! * [`TensorSpline`]: the interpolating tensor-product B-spline of degree `k` (not-a-knot
//!   knots) of `scipy.interpolate.RegularGridInterpolator` methods `slinear` / `cubic` /
//!   `quintic`.  The coefficients are obtained by applying the 1-D interpolation
//!   [`make_interp_bspline`] along every axis in turn (the tensor-product interpolant is the
//!   composition of the 1-D interpolation operators, which is also how SciPy's
//!   `make_ndbspl` defines it, there solved as one sparse system); an evaluation contracts the
//!   `(k + 1)^d` coefficients that are non-zero at the query with the per-axis basis values.
//!   Outside the grid the polynomial pieces of the first / last knot interval are continued
//!   (SciPy's `NdBSpline(extrapolate=True)`).
//! * [`pchip_fold`]: SciPy's `method="pchip"`: `PchipInterpolator` applied along the last axis
//!   first and folded axis by axis towards the first one.  PCHIP is local (the value in a cell
//!   depends on the data of the cell and one neighbour node on each side), so the fold only
//!   touches a window of at most four nodes per axis: the result is identical to folding the
//!   complete fibres (SciPy's approach) but costs `4^d` instead of `n^(d-1)` work per query.

use crate::bspline_modules::core::{basis_values, find_interval};
use crate::bspline_modules::{make_interp_bspline, ExtrapolateMode as BSplineExtrapolate};
use crate::error::{InterpolateError, InterpolateResult};
use crate::interp1d::pchip::{PchipExtrapolateMode, PchipInterpolator};
use crate::traits::InterpolationFloat;
use scirs2_core::ndarray::{Array1, ArrayD};

/// Row-major strides (in elements) of an array of the given shape.
pub(super) fn row_major_strides(shape: &[usize]) -> Vec<usize> {
    let mut strides = vec![1usize; shape.len()];
    for a in (0..shape.len().saturating_sub(1)).rev() {
        strides[a] = strides[a + 1] * shape[a + 1];
    }
    strides
}

/// Tensor-product interpolating B-spline of degree `degree` on a rectilinear grid.
#[derive(Debug, Clone)]
pub(super) struct TensorSpline<F> {
    degree: usize,
    /// Knot vector of every axis (from [`make_interp_bspline`], not-a-knot).
    knots: Vec<Array1<F>>,
    /// B-spline coefficients, row-major, same shape as the grid.
    coeffs: Vec<F>,
    strides: Vec<usize>,
}

impl<F: InterpolationFloat> TensorSpline<F> {
    /// Build the interpolant of `values` (shape = lengths of `points`, strictly increasing
    /// finite axes).  Fails with the error of the 1-D construction if an axis has fewer than
    /// `degree + 1` points or the data are not finite.
    pub(super) fn new(
        points: &[Array1<F>],
        values: &ArrayD<F>,
        degree: usize,
    ) -> InterpolateResult<Self> {
        let shape: Vec<usize> = points.iter().map(Array1::len).collect();
        let strides = row_major_strides(&shape);
        let mut coeffs: Vec<F> = values.iter().copied().collect();
        let total = coeffs.len();
        let mut knots: Vec<Array1<F>> = vec![Array1::zeros(0); points.len()];

        for (axis, x) in points.iter().enumerate() {
            let n = shape[axis];
            let stride = strides[axis];
            let outer = total / (n * stride);

            // The 1-D interpolation is linear in the data: its coefficient operator K (columns =
            // coefficients of the interpolant of the unit vectors) is built with n calls of
            // `make_interp_bspline` and applied to every fibre, instead of one banded solve per
            // fibre (a 60^3 grid has 3600 fibres per axis).
            let mut operator = vec![F::zero(); n * n];
            let mut unit = Array1::<F>::zeros(n);
            for j in 0..n {
                unit[j] = F::one();
                let spline = make_interp_bspline(
                    &x.view(),
                    &unit.view(),
                    degree,
                    BSplineExtrapolate::Extrapolate,
                )?;
                unit[j] = F::zero();
                let c = spline.coefficients();
                if c.len() != n {
                    return Err(InterpolateError::ComputationError(format!(
                        "axis {axis}: the 1-D interpolating spline has {} coefficients for \
                         {n} data points",
                        c.len()
                    )));
                }
                for i in 0..n {
                    operator[i * n + j] = c[i];
                }
                if knots[axis].is_empty() {
                    knots[axis] = spline.knot_vector().clone();
                }
            }

            let mut fibre = vec![F::zero(); n];
            for o in 0..outer {
                for s in 0..stride {
                    let base = o * n * stride + s;
                    for (j, slot) in fibre.iter_mut().enumerate() {
                        *slot = coeffs[base + j * stride];
                    }
                    for i in 0..n {
                        let row = &operator[i * n..(i + 1) * n];
                        let mut acc = F::zero();
                        for (kij, &yj) in row.iter().zip(&fibre) {
                            acc += *kij * yj;
                        }
                        coeffs[base + i * stride] = acc;
                    }
                }
            }
        }
        Ok(Self {
            degree,
            knots,
            coeffs,
            strides,
        })
    }

    /// Value of the tensor spline at `x` (one coordinate per axis, finite).
    pub(super) fn evaluate(&self, x: &[F]) -> F {
        let k = self.degree;
        let d = self.knots.len();
        let mut offsets = Vec::with_capacity(d);
        let mut weights: Vec<Vec<F>> = Vec::with_capacity(d);
        for (axis, &xa) in x.iter().enumerate().take(d) {
            let t = self.knots[axis].view();
            let span = find_interval(&t, k, xa);
            weights.push(basis_values(&t, k, span, xa));
            offsets.push((span - k) * self.strides[axis]);
        }
        let mut digits = vec![0usize; d];
        let mut total = F::zero();
        loop {
            let mut offset = 0usize;
            let mut weight = F::one();
            for axis in 0..d {
                offset += offsets[axis] + digits[axis] * self.strides[axis];
                weight *= weights[axis][digits[axis]];
            }
            total += weight * self.coeffs[offset];
            // advance the odometer over (k + 1)^d terms
            let mut axis = d;
            loop {
                if axis == 0 {
                    return total;
                }
                axis -= 1;
                digits[axis] += 1;
                if digits[axis] <= k {
                    break;
                }
                digits[axis] = 0;
            }
        }
    }
}

/// Index `i` of the grid cell `[g[i], g[i + 1])` that contains `x`, clipped to the first / last
/// cell outside the grid (the last cell is closed on the right); `0` for a one-point axis.
/// `x` must not be NaN.
pub(super) fn find_cell<F: InterpolationFloat>(g: &Array1<F>, x: F) -> usize {
    let n = g.len();
    if n < 2 {
        return 0;
    }
    let slice = g.as_slice();
    let count = match slice {
        Some(s) => s.partition_point(|&v| v <= x),
        None => g.iter().take_while(|&&v| v <= x).count(),
    };
    count.saturating_sub(1).min(n - 2)
}

/// Fold `PchipInterpolator` over the axes (last axis innermost), see the module documentation.
///
/// `values` is the row-major data array (`strides` its strides), `q` the query (finite).
pub(super) fn pchip_fold<F: InterpolationFloat>(
    points: &[Array1<F>],
    values: &[F],
    strides: &[usize],
    q: &[F],
) -> InterpolateResult<F> {
    // per axis: window [lo, hi] of nodes that determine the cubic piece of the query's cell
    let mut windows = Vec::with_capacity(points.len());
    let mut window_x = Vec::with_capacity(points.len());
    for (axis, g) in points.iter().enumerate() {
        let n = g.len();
        let cell = find_cell(g, q[axis]);
        let lo = cell.saturating_sub(1);
        let hi = (cell + 2).min(n - 1);
        windows.push((lo, hi));
        window_x.push(g.slice(scirs2_core::ndarray::s![lo..=hi]).to_owned());
    }
    fold_axis(0, 0, &windows, &window_x, values, strides, q)
}

fn fold_axis<F: InterpolationFloat>(
    axis: usize,
    base: usize,
    windows: &[(usize, usize)],
    window_x: &[Array1<F>],
    values: &[F],
    strides: &[usize],
    q: &[F],
) -> InterpolateResult<F> {
    if axis == windows.len() {
        return Ok(values[base]);
    }
    let (lo, hi) = windows[axis];
    let mut ys = Array1::<F>::zeros(hi - lo + 1);
    for (j, idx) in (lo..=hi).enumerate() {
        ys[j] = fold_axis(
            axis + 1,
            base + idx * strides[axis],
            windows,
            window_x,
            values,
            strides,
            q,
        )?;
    }
    let pchip = PchipInterpolator::new(&window_x[axis].view(), &ys.view(), true)?
        .with_extrapolate_mode(PchipExtrapolateMode::Polynomial);
    pchip.evaluate(q[axis])
}
