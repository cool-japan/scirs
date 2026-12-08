//! Core cubic spline data structures and implementations
//!
//! This module contains the main `CubicSpline` struct and `CubicSplineBuilder` struct
//! along with their core implementations. These provide the fundamental data structures
//! for cubic spline interpolation.

use super::algorithms::*;
use super::types::SplineBoundaryCondition;
use crate::error::{InterpolateError, InterpolateResult};
use crate::numerical_stability_modules::extended_exponent::{
    difference, with_slices, HermitePieces, KnotSlopes, Segment,
};
use crate::traits::InterpolationFloat;
use scirs2_core::ndarray::{Array1, Array2, ArrayView1};
use std::sync::OnceLock;

/// A cubic spline interpolator
///
/// This struct represents a constructed cubic spline that can be used for interpolation
/// and derivative computation. Each spline consists of piecewise cubic polynomials that
/// maintain C² continuity (continuous function, first, and second derivatives).
///
/// # Type Parameters
///
/// * `F` - The floating point type (f32 or f64)
///
/// # Structure
///
/// The spline stores:
/// - `x`: The sorted x coordinates of the data points
/// - `y`: The y coordinates of the data points
/// - `coeffs`: Polynomial coefficients for each segment
///
/// Each row of `coeffs` contains [a, b, c, d] representing the cubic polynomial:
/// ```text
/// y(x) = a + b*(x-x_i) + c*(x-x_i)² + d*(x-x_i)³
/// ```
///
/// # Range
///
/// The knot slopes `S'(x_i)` (units `y / x`) can lie outside the floating-point range
/// although the spline does not.  They are computed and kept in the scaled form of
/// `numerical_stability_modules::extended_exponent`, and every evaluation, derivative and
/// integral is computed from that form:
///
/// * construction succeeds for all finite data with strictly increasing `x` (and finite
///   end-condition values), whatever the spacing of the knots: every pivot of the slope
///   system is at least as large as an off-diagonal entry of its row, see
///   `spline_modules::systems`;
/// * a result is returned whenever it is representable and is
///   [`InterpolateError::Overflow`] when it is not (a spline may overshoot its data, and a
///   derivative or an integral has other units than the data);
/// * multiplying all abscissae and all ordinates by powers of two scales every result by
///   the corresponding power of two exactly, as long as inputs and results are normal
///   numbers;
/// * a NaN argument of an evaluation, a derivative or an integral is
///   [`InterpolateError::InvalidInput`].
///
/// # Accuracy
///
/// The spline is held as its first derivatives at the knots (they define the pieces:
/// values, first derivatives, integrals) and, computed on the first call that needs
/// them, its second derivatives at the knots (second and third derivative,
/// `S''(x) = M_i + u (M_{i+1} - M_i)`).  Each set is the solution of its own tridiagonal
/// (periodic: cyclic) diagonally dominant system, solved by elimination without row
/// interchanges.  With `eps` the unit roundoff of `F`:
///
/// * a knot value `v_i` (slope or second derivative) has an error of a few
///   `eps kappa_i`, `kappa = |A^-1| (|A| |v| + |b|)`: `eps` times the sum of the absolute
///   values of what contributes to it -- the terms of its own right-hand side and, through
///   couplings that decay from knot to knot, those of its neighbours;
/// * a value, derivative or integral has an error of a few `eps` times the terms of its
///   formula in absolute value plus the `kappa` of the knot values it uses.
///
/// This holds for graded knots (gaps that differ by any number of orders of magnitude)
/// and for every end condition; neither the largest gap nor the largest secant of the
/// data set enters unless it belongs to a neighbour.  The limits:
///
/// * a knot value that is much smaller than its `kappa`, because the contributions of its
///   neighbours cancel, has no relative accuracy (it is returned with an absolute error of
///   a few `eps kappa_i`).  This was met for second derivatives of periodic splines only,
///   where a knot is reached both ways around the period.  Example, in `f32`: the periodic
///   spline through `x = [-1196.0143, -3.3228758e-7, 0, 1566454.2]`,
///   `y = [-1.9002516, 1.8006293, 0.5732905, -1.9002516]` has `S''(x_0) = 9.9e-9`, the sum
///   of the contributions `+3.5` and `-3.5` of the two knots at the tiny gap
///   (`kappa = 66`); `0` is returned;
/// * the third derivative on an interval is `(M_{i+1} - M_i) / h_i`: where the second
///   derivative changes by less than `eps (|M_i| + |M_{i+1}|)` over the interval, nothing
///   of it is left (at the ends of a not-a-knot spline, where two or three pieces are one
///   cubic, the longest of them is used);
/// * the end slope of a not-a-knot spline is that of a cubic pinned down by the next two
///   knots: its `kappa` contains the factor `h_0 / max(h_1, h_2)`, and with it every value
///   on the first interval, when that interval is long compared with the two after it;
/// * [`coeffs`](Self::coeffs) (the power basis in `x - x_i`) is derived from the slopes
///   for inspection; its quadratic and cubic coefficients are differences that cancel on an
///   interval that is short compared with its neighbours.  Nothing is computed from them.
///
/// # Examples
///
/// ```rust
/// use scirs2_core::ndarray::array;
/// use scirs2_interpolate::spline::CubicSpline;
///
/// let x = array![0.0, 1.0, 2.0, 3.0];
/// let y = array![0.0, 1.0, 4.0, 9.0];
///
/// let spline = CubicSpline::new(&x.view(), &y.view()).expect("Operation failed");
/// let value = spline.evaluate(1.5).expect("Operation failed");
/// ```
#[derive(Debug, Clone)]
pub struct CubicSpline<F: InterpolationFloat> {
    /// X coordinates (must be sorted)
    x: Array1<F>,
    /// Y coordinates
    y: Array1<F>,
    /// Coefficients for cubic polynomials (n-1 segments, 4 coefficients each)
    /// Each row represents [a, b, c, d] for a segment
    /// y(x) = a + b*(x-x_i) + c*(x-x_i)^2 + d*(x-x_i)^3
    /// Computed from `slopes` on the first call of [`coeffs`](Self::coeffs); nothing else
    /// reads them.
    coeffs: OnceLock<Array2<F>>,
    /// First derivative `S'(x_i)` at every knot, in a form that holds it whatever its size
    /// (it may lie outside the floating-point range).
    slopes: KnotSlopes<F>,
    /// The scaled end slopes `h_i S'(x_i)`, `h_i S'(x_{i+1})` of every interval.  Together
    /// with `x` and `y` this is the cubic Hermite form of the spline, which (unlike
    /// `coeffs`) can be evaluated for any knot spacing and any magnitude of the data.  All
    /// evaluation goes through this form.
    pieces: HermitePieces<F>,
    /// Whether the spline was built with periodic boundary conditions.  For such a
    /// spline `x_n` is the same point as `x_0`, so (as in SciPy) one-sided
    /// derivatives at `x_n` are taken from the first piece.
    periodic: bool,
    /// The boundary condition the spline was built with (the knot second derivatives are
    /// computed from it on demand).
    bc: SplineBoundaryCondition<F>,
    /// Second derivative `S''(x_i)` at every knot, from its own linear system (see
    /// `spline_modules::systems`), computed on the first call that needs a second or third
    /// derivative.  `None` only if that system could not be solved (it always can for the
    /// data a spline is built from); the second derivative of the Hermite form of the
    /// pieces is used then.
    moments: OnceLock<Option<KnotSlopes<F>>>,
}

/// Builder for cubic splines with custom boundary conditions
///
/// This builder allows for flexible construction of cubic splines with different
/// boundary conditions. It uses the builder pattern to provide a fluent API
/// for spline configuration.
///
/// # Examples
///
/// ```rust
/// use scirs2_core::ndarray::array;
/// use scirs2_interpolate::spline::{CubicSpline, SplineBoundaryCondition};
///
/// let x = array![0.0, 1.0, 2.0, 3.0];
/// let y = array![0.0, 1.0, 4.0, 9.0];
///
/// let spline = CubicSpline::builder()
///     .x(x)
///     .y(y)
///     .boundary_condition(SplineBoundaryCondition::NotAKnot)
///     .build()
///     .expect("doc example: should succeed");
/// ```
#[derive(Debug, Clone)]
pub struct CubicSplineBuilder<F: InterpolationFloat> {
    x: Option<Array1<F>>,
    y: Option<Array1<F>>,
    boundary_condition: SplineBoundaryCondition<F>,
}

impl<F: InterpolationFloat> CubicSplineBuilder<F> {
    /// Create a new builder with default settings
    ///
    /// Default boundary condition is Natural (zero second derivative at endpoints).
    pub fn new() -> Self {
        Self {
            x: None,
            y: None,
            boundary_condition: SplineBoundaryCondition::Natural,
        }
    }

    /// Set the x coordinates
    ///
    /// # Arguments
    ///
    /// * `x` - Array of x coordinates (must be sorted in ascending order)
    ///
    /// # Returns
    ///
    /// The builder with x coordinates set
    pub fn x(mut self, x: Array1<F>) -> Self {
        self.x = Some(x);
        self
    }

    /// Set the y coordinates
    ///
    /// # Arguments
    ///
    /// * `y` - Array of y coordinates (must have same length as x)
    ///
    /// # Returns
    ///
    /// The builder with y coordinates set
    pub fn y(mut self, y: Array1<F>) -> Self {
        self.y = Some(y);
        self
    }

    /// Set the boundary condition
    ///
    /// # Arguments
    ///
    /// * `bc` - The boundary condition to use
    ///
    /// # Returns
    ///
    /// The builder with boundary condition set
    pub fn boundary_condition(mut self, bc: SplineBoundaryCondition<F>) -> Self {
        self.boundary_condition = bc;
        self
    }

    /// Build the spline
    ///
    /// # Returns
    ///
    /// A new `CubicSpline` object or an error if construction fails
    ///
    /// # Errors
    ///
    /// Returns an error if:
    /// - x or y coordinates are not set
    /// - Arrays have different lengths
    /// - Insufficient points for the boundary condition
    /// - x coordinates are not sorted
    /// - the data are not finite (`InvalidInput`).  For finite data with strictly
    ///   increasing `x` the construction does not fail, whatever the spacing of the knots;
    ///   `NumericalInstability`, with a message that names the knot spacing, is the report
    ///   should a pivot of the knot system vanish, which the elimination excludes (every
    ///   pivot is at least as large as an off-diagonal entry of its row)
    pub fn build(self) -> InterpolateResult<CubicSpline<F>> {
        let x = self
            .x
            .ok_or_else(|| InterpolateError::invalid_input("x coordinates not set".to_string()))?;
        let y = self
            .y
            .ok_or_else(|| InterpolateError::invalid_input("y coordinates not set".to_string()))?;

        CubicSpline::with_boundary_condition(&x.view(), &y.view(), self.boundary_condition)
    }
}

impl<F: InterpolationFloat> Default for CubicSplineBuilder<F> {
    fn default() -> Self {
        Self::new()
    }
}

impl<F: InterpolationFloat + ToString> CubicSpline<F> {
    /// Create a new builder for cubic splines
    ///
    /// # Returns
    ///
    /// A new `CubicSplineBuilder` instance
    pub fn builder() -> CubicSplineBuilder<F> {
        CubicSplineBuilder::new()
    }

    /// Create a new cubic spline with natural boundary conditions
    ///
    /// Natural boundary conditions set the second derivative to zero at both endpoints,
    /// which minimizes the total curvature of the spline.
    ///
    /// # Arguments
    ///
    /// * `x` - The x coordinates (must be sorted in ascending order)
    /// * `y` - The y coordinates (must have the same length as x)
    ///
    /// # Returns
    ///
    /// A new `CubicSpline` object
    ///
    /// # Errors
    ///
    /// Returns an error if:
    /// - Arrays have different lengths
    /// - Less than 2 points provided (two points give the straight line, as in SciPy)
    /// - x coordinates are not sorted
    /// - the data are not finite (`InvalidInput`).  For finite data with strictly
    ///   increasing `x` the construction does not fail, whatever the spacing of the knots;
    ///   `NumericalInstability`, with a message that names the knot spacing, is the report
    ///   should a pivot of the knot system vanish, which the elimination excludes (every
    ///   pivot is at least as large as an off-diagonal entry of its row)
    ///
    /// # Examples
    ///
    /// ```rust
    /// use scirs2_core::ndarray::array;
    /// use scirs2_interpolate::spline::CubicSpline;
    ///
    /// let x = array![0.0, 1.0, 2.0, 3.0];
    /// let y = array![0.0, 1.0, 4.0, 9.0];
    ///
    /// let spline = CubicSpline::new(&x.view(), &y.view()).expect("Operation failed");
    ///
    /// // Interpolate at x = 1.5
    /// let y_interp = spline.evaluate(1.5).expect("Operation failed");
    /// println!("Interpolated value at x=1.5: {}", y_interp);
    /// ```
    pub fn new(x: &ArrayView1<F>, y: &ArrayView1<F>) -> InterpolateResult<Self> {
        Self::with_boundary_condition(x, y, SplineBoundaryCondition::Natural)
    }

    /// Get the x coordinates
    ///
    /// # Returns
    ///
    /// Reference to the array of x coordinates
    pub fn x(&self) -> &Array1<F> {
        &self.x
    }

    /// Get the y coordinates
    ///
    /// # Returns
    ///
    /// Reference to the array of y coordinates
    pub fn y(&self) -> &Array1<F> {
        &self.y
    }

    /// Get the polynomial coefficients
    ///
    /// # Returns
    ///
    /// Reference to the 2D array of polynomial coefficients
    /// Shape: (n-1, 4) where n is the number of data points
    /// Each row contains [a, b, c, d] for the polynomial in that segment
    ///
    /// For knot spacings far from 1 (around 1e±100), or data at the ends of the
    /// floating-point range, an entry may over- or underflow (`±inf` / `0`); the spline
    /// itself is still evaluated correctly, because nothing is computed from these
    /// coefficients.  They are for inspection: the array is built on the first call.
    pub fn coeffs(&self) -> &Array2<F> {
        self.coeffs.get_or_init(|| {
            power_basis_coefficients(&self.x.view(), &self.y.view(), &self.slopes.to_vec())
        })
    }

    /// Knots and ordinates of segment `idx`.
    #[inline]
    pub(crate) fn segment(&self, idx: usize) -> Segment<F> {
        Segment {
            index: idx,
            xl: self.x[idx],
            xr: self.x[idx + 1],
            yl: self.y[idx],
            yr: self.y[idx + 1],
        }
    }

    /// The scaled end slopes of all segments.
    #[inline]
    pub(crate) fn pieces(&self) -> &HermitePieces<F> {
        &self.pieces
    }

    /// The scaled Hermite form of segment `idx`.
    pub(crate) fn hermite_piece(&self, idx: usize) -> HermitePiece<'_, F> {
        HermitePiece::new(
            &self.pieces,
            self.moments(),
            self.segment(idx),
            self.segment(self.third_derivative_piece(idx)),
        )
    }

    /// The piece from whose knot second derivatives the third derivative of piece `idx` is
    /// taken: the piece itself, except at the ends of a not-a-knot spline.  There the first
    /// two (the last two; with four points all three) pieces are one cubic by the end
    /// condition, and the longest of them is used: the difference `M_{j+1} - M_j` of the
    /// knot values of a short interval cancels, while over the longest interval of the
    /// group it is as large as it can be.
    #[inline]
    pub(crate) fn third_derivative_piece(&self, idx: usize) -> usize {
        let pieces = self.x.len() - 1;
        if pieces < 3 || !matches!(self.bc, SplineBoundaryCondition::NotAKnot) {
            return idx;
        }
        let (first, last) = if pieces == 3 {
            (0, 2)
        } else if idx <= 1 {
            (0, 1)
        } else if idx + 2 >= pieces {
            (pieces - 2, pieces - 1)
        } else {
            return idx;
        };
        let gap = |i: usize| difference(self.x[i], self.x[i + 1]);
        let mut longest = first;
        for i in first + 1..=last {
            if gap(i) > gap(longest) {
                longest = i;
            }
        }
        longest
    }

    /// The knot second derivatives `S''(x_i)` (computed on the first call).
    #[inline]
    pub(crate) fn moments(&self) -> Option<&KnotSlopes<F>> {
        self.moments
            .get_or_init(|| spline_knot_moments(&self.x.view(), &self.y.view(), self.bc).ok())
            .as_ref()
    }

    /// Whether the spline was built with periodic boundary conditions
    pub fn is_periodic(&self) -> bool {
        self.periodic
    }

    /// Create a new cubic spline with not-a-knot boundary conditions
    ///
    /// Not-a-knot boundary conditions force the third derivative to be continuous
    /// at the second and second-to-last data points, providing maximum smoothness.
    ///
    /// # Arguments
    ///
    /// * `x` - The x coordinates (must be sorted in ascending order)
    /// * `y` - The y coordinates (must have the same length as x)
    ///
    /// # Returns
    ///
    /// A new `CubicSpline` object
    ///
    /// # Errors
    ///
    /// Returns an error if:
    /// - Arrays have different lengths
    /// - Less than 2 points provided (two points give the straight line and three
    ///   points the interpolating parabola, as in SciPy)
    /// - x coordinates are not sorted
    /// - the data are not finite (`InvalidInput`).  For finite data with strictly
    ///   increasing `x` the construction does not fail, whatever the spacing of the knots;
    ///   `NumericalInstability`, with a message that names the knot spacing, is the report
    ///   should a pivot of the knot system vanish, which the elimination excludes (every
    ///   pivot is at least as large as an off-diagonal entry of its row)
    pub fn new_not_a_knot(x: &ArrayView1<F>, y: &ArrayView1<F>) -> InterpolateResult<Self> {
        Self::with_boundary_condition(x, y, SplineBoundaryCondition::NotAKnot)
    }

    /// Create a cubic spline with custom boundary conditions
    ///
    /// This is the most general constructor that supports all boundary condition types.
    ///
    /// # Arguments
    ///
    /// * `x` - The x coordinates (must be sorted in ascending order)
    /// * `y` - The y coordinates (must have the same length as x)
    /// * `bc` - The boundary condition to use
    ///
    /// # Returns
    ///
    /// A new `CubicSpline` object
    ///
    /// # Errors
    ///
    /// Returns an error if:
    /// - Arrays have different lengths
    /// - Insufficient points for the chosen boundary condition
    /// - x coordinates are not sorted
    /// - the data are not finite (`InvalidInput`).  For finite data with strictly
    ///   increasing `x` the construction does not fail, whatever the spacing of the knots;
    ///   `NumericalInstability`, with a message that names the knot spacing, is the report
    ///   should a pivot of the knot system vanish, which the elimination excludes (every
    ///   pivot is at least as large as an off-diagonal entry of its row)
    /// - Invalid boundary condition parameters
    pub fn with_boundary_condition(
        x: &ArrayView1<F>,
        y: &ArrayView1<F>,
        bc: SplineBoundaryCondition<F>,
    ) -> InterpolateResult<Self> {
        // Check inputs
        if x.len() != y.len() {
            return Err(InterpolateError::invalid_input(
                "x and y arrays must have the same length".to_string(),
            ));
        }

        // Check minimum points based on boundary condition
        // Two points suffice for every condition except parabolic runout, whose two
        // end equations coincide when there is a single interval (as in SciPy, where
        // n = 2 gives a line / Hermite cubic / constant).
        let min_points = match bc {
            SplineBoundaryCondition::ParabolicRunout => 3,
            _ => 2,
        };

        if x.len() < min_points {
            return Err(InterpolateError::insufficient_points(
                min_points,
                x.len(),
                &format!("cubic spline with {:?} boundary condition", bc),
            ));
        }

        // Check that x is sorted
        for i in 1..x.len() {
            if x[i] <= x[i - 1] {
                return Err(InterpolateError::invalid_input(
                    "x values must be sorted in ascending order".to_string(),
                ));
            }
        }

        // Validate periodic boundary condition
        if let SplineBoundaryCondition::Periodic = bc {
            // Same acceptance rule as SciPy:
            // np.allclose(y[0], y[-1], rtol=1e-15, atol=1e-15).
            let tol = F::from_f64(1e-15).ok_or_else(|| {
                InterpolateError::ComputationError(
                    "Failed to convert constant 1e-15 to float type".to_string(),
                )
            })?;
            let first = y[0];
            let last = y[y.len() - 1];
            let close = (first - last).abs() <= tol + tol * last.abs();
            if !close {
                return Err(InterpolateError::invalid_input(
                    "For periodic boundary conditions, first and last y values must be equal \
                     (within machine precision)"
                        .to_string(),
                ));
            }
        }

        // Knot slopes for the boundary condition (the only unknowns), in extended-exponent
        // form, and the scaled Hermite pieces built from them.  The power-basis
        // coefficients are derived on demand (`coeffs`).
        let slopes = spline_knot_slopes(x, y, bc)?;
        let pieces = with_slices(x, y, |xs, ys| HermitePieces::new(xs, ys, &slopes));

        Ok(CubicSpline {
            x: x.to_owned(),
            y: y.to_owned(),
            coeffs: OnceLock::new(),
            slopes,
            pieces,
            periodic: matches!(bc, SplineBoundaryCondition::Periodic),
            bc,
            moments: OnceLock::new(),
        })
    }
}
