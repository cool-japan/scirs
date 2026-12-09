//! Bivariate (tensor-product) splines, the counterparts of SciPy's FITPACK-based classes
//!
//! * [`RectBivariateSpline`] — `scipy.interpolate.RectBivariateSpline`: interpolation
//!   (`s = 0`) or smoothing (`s > 0`) of data on a rectangular grid (FITPACK `regrid`).
//! * [`LSQBivariateSpline`] — `scipy.interpolate.LSQBivariateSpline`: weighted least-squares
//!   fit of scattered data with given interior knots (FITPACK `surfit`, `iopt = -1`).
//! * [`SmoothBivariateSpline`] — `scipy.interpolate.SmoothBivariateSpline`: smoothing spline
//!   of scattered data with automatic knot placement (FITPACK `surfit`, `iopt = 0`).
//! * [`BivariateSpline`] — the common representation `(tx, ty, c, kx, ky)` with evaluation,
//!   partial derivatives and integrals (FITPACK `bispev`, `parder`, `dblint`).
//!
//! The fits are line-by-line ports of the FITPACK routines that SciPy 1.17.0 calls, so the
//! knots, coefficients and residuals are SciPy's (verified in
//! `tests/bivariate_reference.rs`).  Computations run in `f64`; `f32` data are converted.
//!
//! Evaluation semantics (shared by all types, as in SciPy):
//! * `evaluate(x, y, true)` evaluates on the grid `x x y`; `x` and `y` must be
//!   non-decreasing (SciPy checks `diff >= 0`).  `evaluate(x, y, false)` evaluates at the
//!   points `(x[i], y[i])` (a length-1 argument is broadcast) and returns an `(n, 1)` array;
//!   `ev` returns the same values as a 1-D array.
//! * A point outside the base rectangle is evaluated at the nearest point of the rectangle
//!   (FITPACK clamps the arguments); it is neither extrapolated nor an error.  NaN gives NaN.
//! * Derivatives of every order are available: orders below the degree are SciPy's
//!   (`parder`); order equal to the degree is the piecewise-constant derivative (the piece
//!   to the right of a knot, the last piece at the right end) and higher orders are zero —
//!   SciPy raises `ValueError` for `dx >= kx` instead.
//! * `integral(xa, xb, ya, yb)` integrates over the rectangle intersected with the base
//!   rectangle; reversed bounds change the sign (FITPACK `dblint`).

use scirs2_core::ndarray::{Array1, Array2, ArrayView1, ArrayView2};
use scirs2_core::numeric::{Float, FromPrimitive};
use std::fmt::Debug;

use crate::error::{InterpolateError, InterpolateResult};

pub mod bspline_eval;
mod fitpack;
mod regrid;
mod surfit;

use bspline_eval::{
    bispev_grid, bispev_points, check_tck, dblint, derivative_tck, f64_of, to_f64_vec,
};

/// Trait for all bivariate spline interpolators
pub trait BivariateInterpolator<F: Float + FromPrimitive + Debug + std::fmt::Display> {
    /// Evaluate the spline: on the grid `x x y` (`grid = true`; `x`, `y` non-decreasing,
    /// result `(x.len(), y.len())`) or at the points `(x[i], y[i])` (`grid = false`, result
    /// `(n, 1)`).
    fn evaluate(
        &self,
        x: &ArrayView1<F>,
        y: &ArrayView1<F>,
        grid: bool,
    ) -> InterpolateResult<Array2<F>>;

    /// Evaluate the partial derivative `d^(dx+dy) s / dx^dx dy^dy` (see [`evaluate`](Self::evaluate)).
    fn evaluate_derivative(
        &self,
        x: &ArrayView1<F>,
        y: &ArrayView1<F>,
        dx: usize,
        dy: usize,
        grid: bool,
    ) -> InterpolateResult<Array2<F>>;

    /// Integral of the spline over `[xa, xb] x [ya, yb]` (intersected with the base
    /// rectangle; reversed bounds change the sign).
    fn integral(&self, xa: F, xb: F, ya: F, yb: F) -> InterpolateResult<F>;
}

/// Status of a FITPACK `surfit` fit (SciPy returns the spline in every case and issues a
/// `UserWarning` for the cases marked "warning").
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SurfaceFitStatus {
    /// `ier = 0`: a smoothing spline with `|fp - s| <= 0.001 s`, or the least-squares spline
    /// with the given knots (`LSQBivariateSpline`).
    Normal,
    /// `ier = -1`: an interpolating spline (`fp = 0`).
    Interpolating,
    /// `ier = -2`: the weighted least-squares polynomial (no interior knots) already has
    /// `fp <= s`.
    LeastSquaresPolynomial,
    /// `ier < -2` (warning): the system was rank deficient; the coefficients are the
    /// minimum-norm least-squares solution (rank determined with `eps`).
    RankDeficient {
        /// numerical rank
        rank: usize,
        /// number of coefficients
        coefficients: usize,
    },
    /// `ier = 1` (warning): the maximum number of knots (`nxest`, `nyest`) was reached
    /// before `fp <= s`; the spline is the least-squares spline with the current knots.
    StorageExceeded,
    /// `ier = 2` (warning): the smoothing-parameter iteration failed (`s` too small).
    IterationFailed,
    /// `ier = 3` (warning): the maximum number of iterations (20) was reached.
    MaxIterations,
    /// `ier = 4` (warning): no more knots can be added (more coefficients than data points).
    TooManyCoefficients,
    /// `ier = 5` (warning): no more knots can be added (a new knot would coincide with an old
    /// one).
    KnotCoincides,
}

impl SurfaceFitStatus {
    fn from_ier(ier: i32, coefficients: usize) -> Self {
        match ier {
            0 => Self::Normal,
            -1 => Self::Interpolating,
            -2 => Self::LeastSquaresPolynomial,
            1 => Self::StorageExceeded,
            2 => Self::IterationFailed,
            3 => Self::MaxIterations,
            4 => Self::TooManyCoefficients,
            5 => Self::KnotCoincides,
            r => Self::RankDeficient {
                rank: r.unsigned_abs() as usize,
                coefficients,
            },
        }
    }

    /// FITPACK's `ier` for this status.
    pub fn fitpack_ier(&self) -> i32 {
        match self {
            Self::Normal => 0,
            Self::Interpolating => -1,
            Self::LeastSquaresPolynomial => -2,
            Self::RankDeficient { rank, .. } => -(*rank as i32),
            Self::StorageExceeded => 1,
            Self::IterationFailed => 2,
            Self::MaxIterations => 3,
            Self::TooManyCoefficients => 4,
            Self::KnotCoincides => 5,
        }
    }

    /// Whether SciPy issues a warning for this status (the fit did not reach its goal).
    pub fn is_warning(&self) -> bool {
        !matches!(
            self,
            Self::Normal | Self::Interpolating | Self::LeastSquaresPolynomial
        )
    }
}

/// A tensor-product B-spline `s(x, y) = sum_ij c[i * (ny-ky-1) + j] B_i(x) B_j(y)` with
/// knots `tx`, `ty` and degrees `kx`, `ky` (SciPy `BivariateSpline` /
/// `_DerivedBivariateSpline`).
#[derive(Debug, Clone)]
pub struct BivariateSpline<
    F: Float + FromPrimitive + Debug + std::fmt::Display + crate::traits::InterpolationFloat,
> {
    tx: Array1<F>,
    ty: Array1<F>,
    c: Array1<F>,
    kx: usize,
    ky: usize,
    fp: Option<F>,
}

impl<F: Float + FromPrimitive + Debug + std::fmt::Display + crate::traits::InterpolationFloat>
    BivariateSpline<F>
{
    /// A spline from its knots, coefficients (`(nx-kx-1) * (ny-ky-1)` values, y index
    /// fastest) and degrees (`0..=5`).  `fp` is the residual reported by
    /// [`get_residual`](Self::get_residual).
    ///
    /// # Errors
    /// Inconsistent lengths, knots that are not finite and non-decreasing, an empty base
    /// interval, a degree above 5.
    pub fn from_tck(
        tx: Array1<F>,
        ty: Array1<F>,
        c: Array1<F>,
        kx: usize,
        ky: usize,
        fp: Option<F>,
    ) -> InterpolateResult<Self> {
        let txf = to_f64_vec(tx.iter().copied());
        let tyf = to_f64_vec(ty.iter().copied());
        let cf = to_f64_vec(c.iter().copied());
        check_tck(&txf, &tyf, &cf, kx, ky).map_err(InterpolateError::invalid_input)?;
        if cf.iter().any(|v| v.is_nan()) {
            return Err(InterpolateError::invalid_input(
                "the coefficients must not be NaN".to_string(),
            ));
        }
        Ok(Self {
            tx,
            ty,
            c,
            kx,
            ky,
            fp,
        })
    }

    fn from_f64_parts(
        tx: &[f64],
        ty: &[f64],
        c: &[f64],
        kx: usize,
        ky: usize,
        fp: Option<f64>,
    ) -> InterpolateResult<Self> {
        let conv = |v: &[f64]| -> InterpolateResult<Array1<F>> {
            v.iter()
                .map(|&a| {
                    F::from_f64(a).ok_or_else(|| {
                        InterpolateError::ComputationError(format!(
                            "{a} is not representable in the target float type"
                        ))
                    })
                })
                .collect::<InterpolateResult<Vec<F>>>()
                .map(Array1::from_vec)
        };
        let fp = match fp {
            Some(v) => Some(F::from_f64(v).ok_or_else(|| {
                InterpolateError::ComputationError("residual not representable".to_string())
            })?),
            None => None,
        };
        Ok(Self {
            tx: conv(tx)?,
            ty: conv(ty)?,
            c: conv(c)?,
            kx,
            ky,
            fp,
        })
    }

    /// The knots `(tx, ty)` (SciPy `get_knots()`): `tx[..=kx]` and `tx[nx-kx-1..]` are the
    /// ends of the base interval, the rest are the interior knots.
    pub fn get_knots(&self) -> (&Array1<F>, &Array1<F>) {
        (&self.tx, &self.ty)
    }

    /// The coefficients (SciPy `get_coeffs()`), `(nx-kx-1) * (ny-ky-1)` values, y index
    /// fastest.
    pub fn get_coeffs(&self) -> &Array1<F> {
        &self.c
    }

    /// The weighted sum of squared residuals of the fit (SciPy `get_residual()`); `None` for
    /// a spline that was not fitted to data (built with [`from_tck`](Self::from_tck) without
    /// a residual, or a partial derivative).
    pub fn get_residual(&self) -> Option<F> {
        self.fp
    }

    /// The degrees `(kx, ky)`.
    pub fn degrees(&self) -> (usize, usize) {
        (self.kx, self.ky)
    }

    /// The base rectangle `[tx[kx], tx[nx-kx-1], ty[ky], ty[ny-ky-1]]`.
    pub fn bounds(&self) -> [F; 4] {
        let nx = self.tx.len();
        let ny = self.ty.len();
        [
            self.tx[self.kx],
            self.tx[nx - self.kx - 1],
            self.ty[self.ky],
            self.ty[ny - self.ky - 1],
        ]
    }

    fn parts(&self) -> (Vec<f64>, Vec<f64>, Vec<f64>) {
        (
            to_f64_vec(self.tx.iter().copied()),
            to_f64_vec(self.ty.iter().copied()),
            to_f64_vec(self.c.iter().copied()),
        )
    }

    /// The spline of `d^(dx+dy) s / dx^dx dy^dy` (SciPy `partial_derivative(dx, dy)`, FITPACK
    /// `pardtc`): degrees `(kx-dx, ky-dy)`, knots `tx[dx..nx-dx]`, `ty[dy..ny-dy]`.
    ///
    /// SciPy requires `dx < kx` and `dy < ky`; here `dx <= kx`, `dy <= ky` are allowed (a
    /// degree-0 result is the piecewise-constant derivative).
    ///
    /// # Errors
    /// `dx > kx` or `dy > ky`.
    pub fn partial_derivative(&self, dx: usize, dy: usize) -> InterpolateResult<Self> {
        if dx > self.kx || dy > self.ky {
            return Err(InterpolateError::invalid_input(format!(
                "derivative order ({dx}, {dy}) exceeds the degrees ({}, {})",
                self.kx, self.ky
            )));
        }
        if dx == 0 && dy == 0 {
            return Ok(self.clone());
        }
        let (tx, ty, c) = self.parts();
        let (dtx, dty, dc) = derivative_tck(&tx, &ty, &c, self.kx, self.ky, dx, dy);
        Self::from_f64_parts(&dtx, &dty, &dc, self.kx - dx, self.ky - dy, None)
    }

    /// Values of `d^(dx+dy) s / dx^dx dy^dy` at the points `(x[i], y[i])` (SciPy
    /// `ev(xi, yi, dx, dy)`); a length-1 argument is broadcast against the other.
    ///
    /// # Errors
    /// Lengths that differ and are not 1.
    pub fn ev(
        &self,
        x: &ArrayView1<F>,
        y: &ArrayView1<F>,
        dx: usize,
        dy: usize,
    ) -> InterpolateResult<Array1<F>> {
        let (xs, ys) = broadcast(x, y)?;
        let vals = self.values(&xs, &ys, dx, dy, false)?;
        Ok(Array1::from_vec(vals))
    }

    /// f64 values on the grid (`grid`) or at the points.
    fn values(
        &self,
        xs: &[f64],
        ys: &[f64],
        dx: usize,
        dy: usize,
        grid: bool,
    ) -> InterpolateResult<Vec<F>> {
        let count = if grid { xs.len() * ys.len() } else { xs.len() };
        if dx > self.kx || dy > self.ky {
            return Ok(vec![F::zero(); count]);
        }
        let (tx, ty, c) = self.parts();
        let (tx, ty, c, kx, ky) = if dx == 0 && dy == 0 {
            (tx, ty, c, self.kx, self.ky)
        } else {
            let (a, b, d) = derivative_tck(&tx, &ty, &c, self.kx, self.ky, dx, dy);
            (a, b, d, self.kx - dx, self.ky - dy)
        };
        let raw = if grid {
            bispev_grid(&tx, &ty, &c, kx, ky, xs, ys)
        } else {
            bispev_points(&tx, &ty, &c, kx, ky, xs, ys)
        };
        Ok(raw
            .into_iter()
            .map(|v| F::from_f64(v).unwrap_or_else(F::nan))
            .collect())
    }

    fn evaluate_impl(
        &self,
        x: &ArrayView1<F>,
        y: &ArrayView1<F>,
        dx: usize,
        dy: usize,
        grid: bool,
    ) -> InterpolateResult<Array2<F>> {
        if grid {
            if x.is_empty() || y.is_empty() {
                return Ok(Array2::zeros((x.len(), y.len())));
            }
            for (name, v) in [("x", x), ("y", y)] {
                // SciPy: `np.all(np.diff(v) >= 0)` (equal neighbours allowed, NaN rejected)
                let sorted = v.iter().zip(v.iter().skip(1)).all(|(&a, &b)| b >= a);
                if !sorted {
                    return Err(InterpolateError::invalid_input(format!(
                        "{name} must be sorted in increasing order when `grid` is true"
                    )));
                }
            }
            let xs = to_f64_vec(x.iter().copied());
            let ys = to_f64_vec(y.iter().copied());
            let vals = self.values(&xs, &ys, dx, dy, true)?;
            Array2::from_shape_vec((x.len(), y.len()), vals)
                .map_err(|e| InterpolateError::ComputationError(format!("shape: {e}")))
        } else {
            let (xs, ys) = broadcast(x, y)?;
            let n = xs.len();
            let vals = self.values(&xs, &ys, dx, dy, false)?;
            Array2::from_shape_vec((n, 1), vals)
                .map_err(|e| InterpolateError::ComputationError(format!("shape: {e}")))
        }
    }
}

/// Points `(x[i], y[i])` as f64 vectors, broadcasting a length-1 argument.
fn broadcast<F: Float>(
    x: &ArrayView1<F>,
    y: &ArrayView1<F>,
) -> InterpolateResult<(Vec<f64>, Vec<f64>)> {
    let xs = to_f64_vec(x.iter().copied());
    let ys = to_f64_vec(y.iter().copied());
    match (xs.len(), ys.len()) {
        (a, b) if a == b => Ok((xs, ys)),
        (1, b) => Ok((vec![xs[0]; b], ys)),
        (a, 1) => Ok((xs, vec![ys[0]; a])),
        (a, b) => Err(InterpolateError::invalid_input(format!(
            "x and y have {a} and {b} points; pointwise evaluation needs equal lengths (or one of length 1)"
        ))),
    }
}

impl<F: Float + FromPrimitive + Debug + std::fmt::Display + crate::traits::InterpolationFloat>
    BivariateInterpolator<F> for BivariateSpline<F>
{
    fn evaluate(
        &self,
        x: &ArrayView1<F>,
        y: &ArrayView1<F>,
        grid: bool,
    ) -> InterpolateResult<Array2<F>> {
        self.evaluate_impl(x, y, 0, 0, grid)
    }

    fn evaluate_derivative(
        &self,
        x: &ArrayView1<F>,
        y: &ArrayView1<F>,
        dx: usize,
        dy: usize,
        grid: bool,
    ) -> InterpolateResult<Array2<F>> {
        self.evaluate_impl(x, y, dx, dy, grid)
    }

    fn integral(&self, xa: F, xb: F, ya: F, yb: F) -> InterpolateResult<F> {
        let r = [f64_of(xa), f64_of(xb), f64_of(ya), f64_of(yb)];
        if r.iter().any(|v| v.is_nan()) {
            return Err(InterpolateError::invalid_input(
                "integration bounds must not be NaN".to_string(),
            ));
        }
        let (tx, ty, c) = self.parts();
        let v = dblint(&tx, &ty, &c, self.kx, self.ky, r);
        F::from_f64(v).ok_or_else(|| {
            InterpolateError::ComputationError("integral not representable".to_string())
        })
    }
}

/// Delegates `BivariateInterpolator` and the accessors to the wrapped [`BivariateSpline`].
macro_rules! delegate_spline {
    ($ty:ident) => {
        impl<
                F: Float
                    + FromPrimitive
                    + Debug
                    + std::fmt::Display
                    + crate::traits::InterpolationFloat,
            > BivariateInterpolator<F> for $ty<F>
        {
            fn evaluate(
                &self,
                x: &ArrayView1<F>,
                y: &ArrayView1<F>,
                grid: bool,
            ) -> InterpolateResult<Array2<F>> {
                self.spline.evaluate(x, y, grid)
            }

            fn evaluate_derivative(
                &self,
                x: &ArrayView1<F>,
                y: &ArrayView1<F>,
                dx: usize,
                dy: usize,
                grid: bool,
            ) -> InterpolateResult<Array2<F>> {
                self.spline.evaluate_derivative(x, y, dx, dy, grid)
            }

            fn integral(&self, xa: F, xb: F, ya: F, yb: F) -> InterpolateResult<F> {
                self.spline.integral(xa, xb, ya, yb)
            }
        }

        impl<
                F: Float
                    + FromPrimitive
                    + Debug
                    + std::fmt::Display
                    + crate::traits::InterpolationFloat,
            > $ty<F>
        {
            /// The underlying tensor-product spline.
            pub fn get_spline(&self) -> &BivariateSpline<F> {
                &self.spline
            }

            /// The knots `(tx, ty)` (SciPy `get_knots()`).
            pub fn get_knots(&self) -> (&Array1<F>, &Array1<F>) {
                self.spline.get_knots()
            }

            /// The coefficients (SciPy `get_coeffs()`).
            pub fn get_coeffs(&self) -> &Array1<F> {
                self.spline.get_coeffs()
            }

            /// The weighted sum of squared residuals (SciPy `get_residual()`).
            pub fn get_residual(&self) -> Option<F> {
                self.spline.get_residual()
            }

            /// Values of `d^(dx+dy) s / dx^dx dy^dy` at the points `(xi[i], yi[i])` (SciPy
            /// `ev(xi, yi, dx, dy)`).
            pub fn ev(
                &self,
                xi: &ArrayView1<F>,
                yi: &ArrayView1<F>,
                dx: usize,
                dy: usize,
            ) -> InterpolateResult<Array1<F>> {
                self.spline.ev(xi, yi, dx, dy)
            }

            /// The partial-derivative spline (SciPy `partial_derivative(dx, dy)`).
            pub fn partial_derivative(
                &self,
                dx: usize,
                dy: usize,
            ) -> InterpolateResult<BivariateSpline<F>> {
                self.spline.partial_derivative(dx, dy)
            }
        }
    };
}

fn check_degree(name: &str, k: usize) -> InterpolateResult<()> {
    if (1..=5).contains(&k) {
        Ok(())
    } else {
        Err(InterpolateError::invalid_input(format!(
            "{name} must satisfy 1 <= {name} <= 5, got {k}"
        )))
    }
}

fn finite_all(name: &str, v: &[f64]) -> InterpolateResult<()> {
    if v.iter().all(|a| a.is_finite()) {
        Ok(())
    } else {
        Err(InterpolateError::invalid_input(format!(
            "{name} must be finite (no NaN or infinity)"
        )))
    }
}

fn bbox_f64<F: Float>(bbox: [F; 4]) -> [f64; 4] {
    [
        f64_of(bbox[0]),
        f64_of(bbox[1]),
        f64_of(bbox[2]),
        f64_of(bbox[3]),
    ]
}

/// FITPACK's invariant for a fitted spline: `k + 1` end knots at the box ends and interior
/// knots strictly increasing and strictly inside the box (`fpknot` / `surfit` guarantee it).
/// A violation is reported as an error instead of returning an invalid spline.
fn check_fitted_knots(
    t: &[f64],
    k: usize,
    lo: f64,
    hi: f64,
    name: &str,
    routine: &str,
) -> InterpolateResult<()> {
    let n = t.len();
    let ends = t[..=k].iter().all(|&v| v == lo) && t[n - k - 1..].iter().all(|&v| v == hi);
    let interior = t[k..n - k].windows(2).all(|w| w[1] > w[0]);
    if ends && interior && t.iter().all(|v| v.is_finite()) {
        Ok(())
    } else {
        Err(InterpolateError::ComputationError(format!(
            "{routine}: the fit produced an invalid knot vector in {name} (interior knots not strictly increasing inside the box)"
        )))
    }
}

// ---------------------------------------------------------------------------
// RectBivariateSpline
// ---------------------------------------------------------------------------

/// Bivariate spline approximation over a rectangular mesh (SciPy `RectBivariateSpline`,
/// FITPACK `regrid`).
///
/// With `s = 0` the spline interpolates `z[[i, j]]` at `(x[i], y[j])`; its knots are the
/// ends of the bounding box (multiplicity `k + 1`) and the interior knots
/// `x[(k+1)/2 .. mx-(k+1)/2]` for odd degree, the midpoints of consecutive data points for
/// even degree.  With `s > 0` knots are added until the sum of squared residuals is at most
/// `s`, then the smoothing parameter is iterated until it is `s` (within 0.1 %).
#[derive(Debug, Clone)]
pub struct RectBivariateSpline<
    F: Float + FromPrimitive + Debug + std::fmt::Display + crate::traits::InterpolationFloat,
> {
    spline: BivariateSpline<F>,
}

impl<F: Float + FromPrimitive + Debug + std::fmt::Display + crate::traits::InterpolationFloat>
    RectBivariateSpline<F>
{
    /// `RectBivariateSpline(x, y, z, bbox, kx, ky, s)` with SciPy's `maxit = 20`.
    ///
    /// * `x`, `y` — strictly increasing coordinates, at least `kx + 1` / `ky + 1` of them;
    /// * `z` — values, shape `(x.len(), y.len())`;
    /// * `bbox` — `[xb, xe, yb, ye]`, must contain the data; `None` = `[x[0], x[-1], y[0], y[-1]]`;
    /// * `kx`, `ky` — degrees, `1..=5`;
    /// * `s` — smoothing factor `>= 0`; `None` = 0 (interpolation).
    ///
    /// # Errors
    /// The inputs SciPy rejects (unsorted or repeated coordinates, too few points, shape
    /// mismatch, a box that does not contain the data, a degree outside `1..=5`, `s < 0`),
    /// non-finite input (SciPy silently returns NaN coefficients for NaN in `z`), and a
    /// smoothing fit that FITPACK reports as failed (`ier` 1, 2 or 3; SciPy raises
    /// `ValueError`).
    pub fn new(
        x: &ArrayView1<F>,
        y: &ArrayView1<F>,
        z: &ArrayView2<F>,
        bbox: Option<[F; 4]>,
        kx: usize,
        ky: usize,
        s: Option<F>,
    ) -> InterpolateResult<Self> {
        Self::new_with_maxit(x, y, z, bbox, kx, ky, s, 20)
    }

    /// As [`new`](Self::new) with SciPy's `maxit` (maximum number of iterations of the
    /// smoothing parameter).
    #[allow(clippy::too_many_arguments)]
    pub fn new_with_maxit(
        x: &ArrayView1<F>,
        y: &ArrayView1<F>,
        z: &ArrayView2<F>,
        bbox: Option<[F; 4]>,
        kx: usize,
        ky: usize,
        s: Option<F>,
        maxit: usize,
    ) -> InterpolateResult<Self> {
        let xs = to_f64_vec(x.iter().copied());
        let ys = to_f64_vec(y.iter().copied());
        finite_all("x", &xs)?;
        finite_all("y", &ys)?;
        if xs.windows(2).any(|w| w[1] <= w[0]) {
            return Err(InterpolateError::invalid_input(
                "x must be strictly increasing".to_string(),
            ));
        }
        if ys.windows(2).any(|w| w[1] <= w[0]) {
            return Err(InterpolateError::invalid_input(
                "y must be strictly increasing".to_string(),
            ));
        }
        if z.shape()[0] != xs.len() {
            return Err(InterpolateError::invalid_input(
                "x dimension of z must have same number of elements as x".to_string(),
            ));
        }
        if z.shape()[1] != ys.len() {
            return Err(InterpolateError::invalid_input(
                "y dimension of z must have same number of elements as y".to_string(),
            ));
        }
        check_degree("kx", kx)?;
        check_degree("ky", ky)?;
        if xs.len() <= kx || ys.len() <= ky {
            return Err(InterpolateError::invalid_input(format!(
                "at least kx + 1 = {} x values and ky + 1 = {} y values are needed, got {} and {}",
                kx + 1,
                ky + 1,
                xs.len(),
                ys.len()
            )));
        }
        let zs: Vec<f64> = z.iter().map(|&v| f64_of(v)).collect();
        finite_all("z", &zs)?;
        let s = match s {
            Some(v) => f64_of(v),
            None => 0.0,
        };
        if s.is_nan() || s < 0.0 || s.is_infinite() {
            return Err(InterpolateError::invalid_input(
                "s should be s >= 0.0".to_string(),
            ));
        }
        let mx = xs.len();
        let my = ys.len();
        let b = match bbox {
            Some(b) => bbox_f64(b),
            None => [xs[0], xs[mx - 1], ys[0], ys[my - 1]],
        };
        finite_all("bbox", &b)?;
        if b[0] > xs[0] || b[1] < xs[mx - 1] || b[2] > ys[0] || b[3] < ys[my - 1] {
            return Err(InterpolateError::invalid_input(
                "the bounding box must contain the data: xb <= x[0], x[-1] <= xe, yb <= y[0], y[-1] <= ye"
                    .to_string(),
            ));
        }
        // z in row-major order (y index fastest), as FITPACK expects
        let mut zrow = Vec::with_capacity(mx * my);
        for i in 0..mx {
            for j in 0..my {
                zrow.push(f64_of(z[[i, j]]));
            }
        }
        let fit = regrid::regrid(&xs, &ys, &zrow, b, kx, ky, s, maxit);
        match fit.ier {
            -2..=0 => {}
            1 => {
                return Err(InterpolateError::ComputationError(
                    "RectBivariateSpline: the required storage space exceeds the available storage space (FITPACK ier = 1)"
                        .to_string(),
                ))
            }
            2 => {
                return Err(InterpolateError::ComputationError(
                    "RectBivariateSpline: a theoretically impossible result was found during the iteration for fp = s: s too small (FITPACK ier = 2)"
                        .to_string(),
                ))
            }
            3 => {
                return Err(InterpolateError::ComputationError(format!(
                    "RectBivariateSpline: the maximal number of iterations maxit = {maxit} for finding a smoothing spline with fp = s has been reached: s too small (FITPACK ier = 3)"
                )))
            }
            regrid::BREAKDOWN => {
                let hint = if kx % 2 == 1 && fit.tx.len() == mx + kx + 1 {
                    " after all x-knots were placed (SciPy's fpregr defect for odd kx; SciPy returns an invalid spline here); use another s or an even kx"
                } else {
                    ""
                };
                return Err(InterpolateError::ComputationError(format!(
                    "RectBivariateSpline: the knot placement broke down (non-finite residual){hint}"
                )));
            }
            other => {
                return Err(InterpolateError::ComputationError(format!(
                    "RectBivariateSpline: FITPACK regrid returned ier = {other}"
                )))
            }
        }
        // SciPy's fpregr, for odd kx, falls through from its `onlyxknots` branch to the reset of
        // the interior y-knots although fewer y-knots are in use, and returns a non-monotone ty
        // (reproduced faithfully by the port, see `regrid.rs`): an error here, not a spline
        let routine = "RectBivariateSpline (FITPACK regrid)";
        check_fitted_knots(&fit.tx, kx, b[0], b[1], "x", routine)?;
        check_fitted_knots(&fit.ty, ky, b[2], b[3], "y", routine).map_err(|e| {
            if kx % 2 == 1 && fit.tx.len() == mx + kx + 1 && fit.ty.len() < my + ky + 1 {
                InterpolateError::ComputationError(format!(
                    "{e}: this is SciPy's fpregr defect for odd kx once all x-knots are placed (SciPy returns the invalid spline silently); use another s or an even kx"
                ))
            } else {
                e
            }
        })?;
        let spline =
            BivariateSpline::from_f64_parts(&fit.tx, &fit.ty, &fit.c, kx, ky, Some(fit.fp))?;
        Ok(Self { spline })
    }
}

delegate_spline!(RectBivariateSpline);

// ---------------------------------------------------------------------------
// Scattered data: shared validation
// ---------------------------------------------------------------------------

struct Scattered {
    x: Vec<f64>,
    y: Vec<f64>,
    z: Vec<f64>,
    w: Vec<f64>,
}

#[allow(clippy::too_many_arguments)]
fn scattered_input<F: Float>(
    x: &ArrayView1<F>,
    y: &ArrayView1<F>,
    z: &ArrayView1<F>,
    w: Option<&ArrayView1<F>>,
    kx: usize,
    ky: usize,
    eps: f64,
) -> InterpolateResult<Scattered> {
    if x.len() != y.len() || x.len() != z.len() {
        return Err(InterpolateError::invalid_input(
            "x, y, and z should have a same length".to_string(),
        ));
    }
    let xs = to_f64_vec(x.iter().copied());
    let ys = to_f64_vec(y.iter().copied());
    let zs = to_f64_vec(z.iter().copied());
    finite_all("x", &xs)?;
    finite_all("y", &ys)?;
    finite_all("z", &zs)?;
    let ws = match w {
        Some(w) => {
            if w.len() != x.len() {
                return Err(InterpolateError::invalid_input(
                    "x, y, z, and w should have a same length".to_string(),
                ));
            }
            let ws = to_f64_vec(w.iter().copied());
            // FITPACK surfit requires w > 0 (SciPy only checks w >= 0 and then returns an
            // unusable result with a warning for w = 0)
            if !ws.iter().all(|&v| v > 0.0 && v.is_finite()) {
                return Err(InterpolateError::invalid_input(
                    "the weights must be positive and finite".to_string(),
                ));
            }
            ws
        }
        None => vec![1.0; xs.len()],
    };
    if !(eps > 0.0 && eps < 1.0) {
        return Err(InterpolateError::invalid_input(
            "eps should be between (0, 1)".to_string(),
        ));
    }
    check_degree("kx", kx)?;
    check_degree("ky", ky)?;
    if xs.len() < (kx + 1) * (ky + 1) {
        return Err(InterpolateError::invalid_input(
            "The length of x, y and z should be at least (kx+1) * (ky+1)".to_string(),
        ));
    }
    Ok(Scattered {
        x: xs,
        y: ys,
        z: zs,
        w: ws,
    })
}

fn check_box(d: &Scattered, b: [f64; 4]) -> InterpolateResult<()> {
    finite_all("bbox", &b)?;
    if !(b[0] < b[1] && b[2] < b[3]) {
        return Err(InterpolateError::invalid_input(
            "the bounding box must satisfy xb < xe and yb < ye".to_string(),
        ));
    }
    let inside =
        d.x.iter()
            .zip(d.y.iter())
            .all(|(&x, &y)| x >= b[0] && x <= b[1] && y >= b[2] && y <= b[3]);
    if !inside {
        return Err(InterpolateError::invalid_input(
            "the bounding box must contain every data point".to_string(),
        ));
    }
    Ok(())
}

fn data_box(d: &Scattered) -> [f64; 4] {
    let mn = |v: &[f64]| v.iter().copied().fold(f64::INFINITY, f64::min);
    let mx = |v: &[f64]| v.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    [mn(&d.x), mx(&d.x), mn(&d.y), mx(&d.y)]
}

// ---------------------------------------------------------------------------
// SmoothBivariateSpline
// ---------------------------------------------------------------------------

/// Smoothing bivariate spline of scattered data (SciPy `SmoothBivariateSpline`, FITPACK
/// `surfit` with `iopt = 0`).
///
/// Knots are added (at residual-weighted means of the data in the panel with the largest
/// residual) until the weighted sum of squared residuals `fp = sum (w_i (z_i - s(x_i,
/// y_i)))^2` is at most `s`, then the smoothing parameter is iterated until `fp = s` within
/// 0.1 %.  When that is not possible the result is still returned (as SciPy does, which
/// warns): check [`status`](Self::status).
#[derive(Debug, Clone)]
pub struct SmoothBivariateSpline<
    F: Float + FromPrimitive + Debug + std::fmt::Display + crate::traits::InterpolationFloat,
> {
    spline: BivariateSpline<F>,
    status: SurfaceFitStatus,
}

/// Builder for [`SmoothBivariateSpline`] (the arguments of SciPy's constructor).
pub struct SmoothBivariateSplineBuilder<
    'a,
    F: Float + FromPrimitive + Debug + std::fmt::Display + crate::traits::InterpolationFloat,
> {
    x: &'a ArrayView1<'a, F>,
    y: &'a ArrayView1<'a, F>,
    z: &'a ArrayView1<'a, F>,
    w: Option<&'a ArrayView1<'a, F>>,
    bbox: Option<[F; 4]>,
    kx: usize,
    ky: usize,
    s: Option<F>,
    eps: Option<F>,
}

impl<
        'a,
        F: Float + FromPrimitive + Debug + std::fmt::Display + crate::traits::InterpolationFloat,
    > SmoothBivariateSplineBuilder<'a, F>
{
    /// Data points `(x[i], y[i], z[i])` (any order); defaults as in SciPy: weights 1,
    /// `bbox` = data range, `kx = ky = 3`, `s = len(x)`, `eps = 1e-16`.
    pub fn new(
        x: &'a ArrayView1<'a, F>,
        y: &'a ArrayView1<'a, F>,
        z: &'a ArrayView1<'a, F>,
    ) -> Self {
        Self {
            x,
            y,
            z,
            w: None,
            bbox: None,
            kx: 3,
            ky: 3,
            s: None,
            eps: None,
        }
    }

    /// Positive weights `w` (residuals are weighted with `w_i`, not `w_i^2`).
    pub fn with_weights(mut self, w: &'a ArrayView1<'a, F>) -> Self {
        self.w = Some(w);
        self
    }

    /// The approximation domain `[xb, xe, yb, ye]` (must contain the data).
    pub fn with_bbox(mut self, bbox: [F; 4]) -> Self {
        self.bbox = Some(bbox);
        self
    }

    /// Degrees `kx`, `ky` (`1..=5`).
    pub fn with_degrees(mut self, kx: usize, ky: usize) -> Self {
        self.kx = kx;
        self.ky = ky;
        self
    }

    /// Smoothing factor `s >= 0` (default: the number of data points, SciPy's default).
    pub fn with_smoothing(mut self, s: F) -> Self {
        self.s = Some(s);
        self
    }

    /// Threshold `eps` in `(0, 1)` for the numerical rank (default `1e-16`).
    pub fn with_epsilon(mut self, eps: F) -> Self {
        self.eps = Some(eps);
        self
    }

    /// Fit the spline.
    ///
    /// # Errors
    /// The inputs SciPy rejects (length mismatch, negative weights, `eps` outside `(0, 1)`,
    /// fewer than `(kx+1)(ky+1)` points, degrees outside `1..=5`, `s < 0`), and inputs
    /// FITPACK rejects that SciPy passes on with only a warning (zero weights, data outside
    /// `bbox`, non-finite values).
    pub fn build(self) -> InterpolateResult<SmoothBivariateSpline<F>> {
        let eps = self.eps.map(f64_of).unwrap_or(1e-16);
        let d = scattered_input(self.x, self.y, self.z, self.w, self.kx, self.ky, eps)?;
        let m = d.x.len();
        let s = match self.s {
            Some(v) => f64_of(v),
            None => m as f64,
        };
        if s.is_nan() || s < 0.0 || s.is_infinite() {
            return Err(InterpolateError::invalid_input(
                "s should be s >= 0.0".to_string(),
            ));
        }
        let b = match self.bbox {
            Some(b) => bbox_f64(b),
            None => data_box(&d),
        };
        check_box(&d, b)?;
        // SciPy's f2py default: nxest = max(kx + 1 + sqrt(m / 2), 2 (kx + 1)) (integer m / 2)
        let root = ((m / 2) as f64).sqrt();
        let nxest = (((self.kx + 1) as f64 + root) as usize).max(2 * (self.kx + 1));
        let nyest = (((self.ky + 1) as f64 + root) as usize).max(2 * (self.ky + 1));
        let fit = surfit::surfit(&surfit::SurfitInput {
            iopt: 0,
            x: &d.x,
            y: &d.y,
            z: &d.z,
            w: &d.w,
            bbox: b,
            kx: self.kx,
            ky: self.ky,
            s,
            nxest,
            nyest,
            eps,
            tx: &[],
            ty: &[],
        });
        let ncof = fit.c.len();
        let routine = "SmoothBivariateSpline (FITPACK surfit)";
        if fit.ier == 10 {
            return Err(InterpolateError::ComputationError(format!(
                "{routine}: the fit broke down (non-finite residual)"
            )));
        }
        check_fitted_knots(&fit.tx, self.kx, b[0], b[1], "x", routine)?;
        check_fitted_knots(&fit.ty, self.ky, b[2], b[3], "y", routine)?;
        let spline = BivariateSpline::from_f64_parts(
            &fit.tx,
            &fit.ty,
            &fit.c,
            self.kx,
            self.ky,
            Some(fit.fp),
        )?;
        Ok(SmoothBivariateSpline {
            spline,
            status: SurfaceFitStatus::from_ier(fit.ier, ncof),
        })
    }
}

impl<F: Float + FromPrimitive + Debug + std::fmt::Display + crate::traits::InterpolationFloat>
    SmoothBivariateSpline<F>
{
    /// A smoothing spline with SciPy's defaults (`kx = ky = 3`, `s = len(x)`).
    pub fn new<'a>(
        x: &'a ArrayView1<'a, F>,
        y: &'a ArrayView1<'a, F>,
        z: &'a ArrayView1<'a, F>,
    ) -> InterpolateResult<Self> {
        SmoothBivariateSplineBuilder::new(x, y, z).build()
    }

    /// The outcome of the fit (SciPy reports the warning cases with a `UserWarning`).
    pub fn status(&self) -> SurfaceFitStatus {
        self.status
    }
}

delegate_spline!(SmoothBivariateSpline);

// ---------------------------------------------------------------------------
// LSQBivariateSpline
// ---------------------------------------------------------------------------

/// Weighted least-squares bivariate spline of scattered data with given interior knots
/// (SciPy `LSQBivariateSpline`, FITPACK `surfit` with `iopt = -1`): minimises
/// `sum (w_i (z_i - s(x_i, y_i)))^2`.  A rank-deficient system (e.g. a knot panel without
/// data) is solved in the minimum-norm sense with the rank determined by `eps`; see
/// [`status`](Self::status).
#[derive(Debug, Clone)]
pub struct LSQBivariateSpline<
    F: Float + FromPrimitive + Debug + std::fmt::Display + crate::traits::InterpolationFloat,
> {
    spline: BivariateSpline<F>,
    status: SurfaceFitStatus,
}

impl<F: Float + FromPrimitive + Debug + std::fmt::Display + crate::traits::InterpolationFloat>
    LSQBivariateSpline<F>
{
    /// `LSQBivariateSpline(x, y, z, tx, ty, w, bbox, kx, ky, eps)`.
    ///
    /// * `tx`, `ty` — interior knots, strictly increasing and strictly inside the box;
    /// * `w` — positive weights (default 1);
    /// * `bbox` — `[xb, xe, yb, ye]` containing the data; `None` =
    ///   `[min(x, tx), max(x, tx), min(y, ty), max(y, ty)]` as SciPy documents it (SciPy's
    ///   wrapper actually computes its default from a zero-padded knot array and can give a
    ///   different box; pass `bbox` for SciPy-identical results);
    /// * `eps` — rank threshold in `(0, 1)` (default `1e-16`).
    ///
    /// # Errors
    /// The inputs SciPy / FITPACK reject (see [`SmoothBivariateSplineBuilder::build`]) and
    /// interior knots that are not strictly increasing or not strictly inside the box.
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        x: &ArrayView1<F>,
        y: &ArrayView1<F>,
        z: &ArrayView1<F>,
        tx: &ArrayView1<F>,
        ty: &ArrayView1<F>,
        w: Option<&ArrayView1<F>>,
        bbox: Option<[F; 4]>,
        kx: usize,
        ky: usize,
        eps: Option<F>,
    ) -> InterpolateResult<Self> {
        let eps = eps.map(f64_of).unwrap_or(1e-16);
        let d = scattered_input(x, y, z, w, kx, ky, eps)?;
        let txi = to_f64_vec(tx.iter().copied());
        let tyi = to_f64_vec(ty.iter().copied());
        finite_all("tx", &txi)?;
        finite_all("ty", &tyi)?;
        let b = match bbox {
            Some(b) => bbox_f64(b),
            None => {
                let db = data_box(&d);
                let mn = |v: &[f64], a: f64| v.iter().copied().fold(a, f64::min);
                let mx = |v: &[f64], a: f64| v.iter().copied().fold(a, f64::max);
                [
                    mn(&txi, db[0]),
                    mx(&txi, db[1]),
                    mn(&tyi, db[2]),
                    mx(&tyi, db[3]),
                ]
            }
        };
        check_box(&d, b)?;
        let full = |interior: &[f64], k: usize, lo: f64, hi: f64, name: &str| {
            let mut t = vec![lo; k + 1];
            t.extend_from_slice(interior);
            t.extend(std::iter::repeat_n(hi, k + 1));
            // surfit: t(k+1) = lo < t(k+2) < ... < t(n-k) = hi
            let ok = t[k..t.len() - k].windows(2).all(|w| w[1] > w[0]);
            if ok {
                Ok(t)
            } else {
                Err(InterpolateError::invalid_input(format!(
                    "the interior knots {name} must be strictly increasing and strictly inside the bounding box"
                )))
            }
        };
        let tx_full = full(&txi, kx, b[0], b[1], "tx")?;
        let ty_full = full(&tyi, ky, b[2], b[3], "ty")?;
        let fit = surfit::surfit(&surfit::SurfitInput {
            iopt: -1,
            x: &d.x,
            y: &d.y,
            z: &d.z,
            w: &d.w,
            bbox: b,
            kx,
            ky,
            s: 0.0,
            nxest: tx_full.len(),
            nyest: ty_full.len(),
            eps,
            tx: &tx_full,
            ty: &ty_full,
        });
        let ncof = fit.c.len();
        let routine = "LSQBivariateSpline (FITPACK surfit)";
        if fit.ier == 10 {
            return Err(InterpolateError::ComputationError(format!(
                "{routine}: the fit broke down (non-finite residual)"
            )));
        }
        check_fitted_knots(&fit.tx, kx, b[0], b[1], "x", routine)?;
        check_fitted_knots(&fit.ty, ky, b[2], b[3], "y", routine)?;
        let spline =
            BivariateSpline::from_f64_parts(&fit.tx, &fit.ty, &fit.c, kx, ky, Some(fit.fp))?;
        Ok(Self {
            spline,
            status: SurfaceFitStatus::from_ier(fit.ier, ncof),
        })
    }

    /// The outcome of the fit: `Normal`, or `RankDeficient` (SciPy warns).
    pub fn status(&self) -> SurfaceFitStatus {
        self.status
    }
}

delegate_spline!(LSQBivariateSpline);

#[cfg(test)]
mod tests;
