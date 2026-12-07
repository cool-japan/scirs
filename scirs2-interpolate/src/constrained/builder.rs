//! Builder and construction methods for constrained splines
//!
//! This module contains the construction methods of [`ConstrainedSpline`]
//! (interpolation, least squares, penalized fitting) and the general
//! [`ConstrainedSplineBuilder`].  Every method solves one convex quadratic program, see the
//! [module documentation](super).

use crate::bspline::{BSpline, ExtrapolateMode};
use crate::error::{InterpolateError, InterpolateResult};
use scirs2_core::ndarray::{Array1, ArrayView1};
use scirs2_core::numeric::{Float, FromPrimitive};
use std::fmt::{Debug, Display};
use std::ops::{Add, Div, Mul, Sub};

use super::solver::{fit, ConstraintSpec, FitSpec, FixedCondition};
use super::types::{BoundaryCondition, ConstrainedSpline, Constraint, KnotPlacement};

/// Method used for fitting the constrained spline
///
/// Each method is a convex quadratic program in the B-spline coefficients `c` (see the
/// [module documentation](super)):
///
/// * `LeastSquares`: minimise `Σ w_i (s(x_i) - y_i)²`;
/// * `Penalized`: minimise `Σ w_i (s(x_i) - y_i)² + λ ∫ (s'')² dx`
///   (`∫ (s')²` for degree 1);
/// * `Interpolation`: `s(x_i) = y_i` as equality constraints, and among the feasible
///   splines the one with the smallest `∫ (s'')² dx` (`∫ (s')²` for degree 1).
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum FittingMethod {
    /// Least squares fitting
    LeastSquares,

    /// Exact interpolation (passes through all data points)
    Interpolation,

    /// Penalized spline fitting (smooths the data)
    Penalized,
}

fn to_f64<T: Float>(v: T, what: &str) -> InterpolateResult<f64> {
    v.to_f64().ok_or_else(|| {
        InterpolateError::invalid_input(format!("{what} cannot be converted to f64"))
    })
}

/// General builder of constrained splines
///
/// It exposes every option of the quadratic program: constraints, the fitting method, the
/// knot placement, weights, the smoothing parameter, fixed values / derivatives at points
/// and boundary conditions.
///
/// ```
/// use scirs2_core::ndarray::array;
/// use scirs2_interpolate::constrained::{
///     BoundaryCondition, ConstrainedSplineBuilder, Constraint, FittingMethod,
/// };
///
/// let x = array![0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0];
/// let y = array![0.0, 0.3, 1.1, 1.0, 2.2, 2.4, 3.5];
///
/// // noisy increasing data: smooth, increasing fit through the point (0, 0) with natural ends
/// let spline = ConstrainedSplineBuilder::new(&x.view(), &y.view())
///     .degree(3)
///     .method(FittingMethod::Penalized)
///     .num_knots(3)
///     .lambda(1e-3)
///     .constraint(Constraint::monotone_increasing(None, None))
///     .fix_value(0.0, 0.0)
///     .left_boundary(BoundaryCondition::Natural)
///     .right_boundary(BoundaryCondition::Natural)
///     .build()
///     .expect("feasible");
/// assert!(spline.derivative(0.0, 1).expect("derivative") >= -1e-9);
/// ```
#[derive(Debug, Clone)]
pub struct ConstrainedSplineBuilder<T>
where
    T: Float + FromPrimitive + Debug + Display,
{
    x: Array1<T>,
    y: Array1<T>,
    weights: Option<Array1<T>>,
    constraints: Vec<Constraint<T>>,
    degree: usize,
    method: FittingMethod,
    num_knots: Option<usize>,
    knots: KnotPlacement,
    lambda: Option<T>,
    fixed: Vec<(T, usize, T)>,
    left: BoundaryCondition,
    right: BoundaryCondition,
    extrapolate: ExtrapolateMode,
}

impl<T> ConstrainedSplineBuilder<T>
where
    T: Float
        + FromPrimitive
        + Debug
        + Display
        + Add<Output = T>
        + Sub<Output = T>
        + Mul<Output = T>
        + Div<Output = T>
        + std::ops::AddAssign
        + std::ops::SubAssign
        + std::ops::MulAssign
        + std::ops::DivAssign
        + std::ops::RemAssign
        + 'static
        + std::fmt::LowerExp,
{
    /// Start a builder for the data `(x, y)` (`x` strictly increasing).
    ///
    /// Defaults: cubic spline, interpolation, no constraints, [`KnotPlacement::Auto`],
    /// unit weights, no fixed conditions, no boundary conditions,
    /// [`ExtrapolateMode::Extrapolate`].
    pub fn new(x: &ArrayView1<T>, y: &ArrayView1<T>) -> Self {
        Self {
            x: x.to_owned(),
            y: y.to_owned(),
            weights: None,
            constraints: Vec::new(),
            degree: 3,
            method: FittingMethod::Interpolation,
            num_knots: None,
            knots: KnotPlacement::Auto,
            lambda: None,
            fixed: Vec::new(),
            left: BoundaryCondition::None,
            right: BoundaryCondition::None,
            extrapolate: ExtrapolateMode::Extrapolate,
        }
    }

    /// Degree of the spline (`>= 1`, default 3)
    pub fn degree(mut self, degree: usize) -> Self {
        self.degree = degree;
        self
    }

    /// Fitting method (default [`FittingMethod::Interpolation`])
    pub fn method(mut self, method: FittingMethod) -> Self {
        self.method = method;
        self
    }

    /// Add one constraint
    pub fn constraint(mut self, constraint: Constraint<T>) -> Self {
        self.constraints.push(constraint);
        self
    }

    /// Replace the list of constraints
    pub fn constraints(mut self, constraints: Vec<Constraint<T>>) -> Self {
        self.constraints = constraints;
        self
    }

    /// Number of equally spaced interior knots for least squares / penalized fitting with
    /// [`KnotPlacement::Auto`] (no effect for interpolation or explicit knots)
    pub fn num_knots(mut self, num_knots: usize) -> Self {
        self.num_knots = Some(num_knots);
        self
    }

    /// Knot placement (default [`KnotPlacement::Auto`])
    pub fn knots(mut self, knots: KnotPlacement) -> Self {
        self.knots = knots;
        self
    }

    /// Smoothing parameter `λ >= 0` of penalized fitting (required for
    /// [`FittingMethod::Penalized`], no effect for the other methods)
    pub fn lambda(mut self, lambda: T) -> Self {
        self.lambda = Some(lambda);
        self
    }

    /// Positive weights `w_i` of the data in the least-squares term (least squares and
    /// penalized fitting; interpolation reproduces every data point exactly, so weights
    /// have no effect on it)
    pub fn weights(mut self, weights: &ArrayView1<T>) -> Self {
        self.weights = Some(weights.to_owned());
        self
    }

    /// Fix the value of the spline at `x` (an equality constraint)
    pub fn fix_value(mut self, x: T, value: T) -> Self {
        self.fixed.push((x, 0, value));
        self
    }

    /// Fix the derivative of order `order` (`1 <= order <= degree`) of the spline at `x`.
    /// At a knot where the derivative jumps the right-hand piece is meant (the left-hand
    /// piece at the right end of the data).
    pub fn fix_derivative(mut self, x: T, order: usize, value: T) -> Self {
        self.fixed.push((x, order, value));
        self
    }

    /// Boundary condition at the left end of the data
    pub fn left_boundary(mut self, bc: BoundaryCondition) -> Self {
        self.left = bc;
        self
    }

    /// Boundary condition at the right end of the data
    pub fn right_boundary(mut self, bc: BoundaryCondition) -> Self {
        self.right = bc;
        self
    }

    /// The same boundary condition at both ends (`FirstDerivative(v)` / `SecondDerivative(v)`
    /// then fix that derivative to `v` at both ends)
    pub fn boundary_conditions(mut self, bc: BoundaryCondition) -> Self {
        self.left = bc;
        self.right = bc;
        self
    }

    /// Extrapolation mode of the resulting B-spline outside the data range.  The constraints
    /// are only enforced on the data range; the continuation outside it is NOT constrained.
    pub fn extrapolate(mut self, mode: ExtrapolateMode) -> Self {
        self.extrapolate = mode;
        self
    }

    /// Solve the quadratic program and build the spline.
    ///
    /// Errors: invalid input; an infeasible problem (the message starts with
    /// `infeasible constrained fit` and names the reason: contradictory data, a violated
    /// constraint, or a knot space that is too small); a non-unique minimiser (reduced
    /// Hessian singular, e.g. too many knots for least squares); a solver failure.  A spline
    /// that violates the data or a constraint is never returned.
    pub fn build(self) -> InterpolateResult<ConstrainedSpline<T>> {
        let n = self.x.len();
        let xs: Vec<f64> = self
            .x
            .iter()
            .map(|&v| to_f64(v, "x"))
            .collect::<InterpolateResult<_>>()?;
        let ys: Vec<f64> = self
            .y
            .iter()
            .map(|&v| to_f64(v, "y"))
            .collect::<InterpolateResult<_>>()?;
        if n != ys.len() {
            return Err(InterpolateError::IndexError(format!(
                "x and y arrays must have the same length: {} vs {}",
                n,
                ys.len()
            )));
        }
        let ws: Option<Vec<f64>> = match &self.weights {
            Some(w) => Some(
                w.iter()
                    .map(|&v| to_f64(v, "weight"))
                    .collect::<InterpolateResult<_>>()?,
            ),
            None => None,
        };
        let lambda = match (self.method, self.lambda) {
            (FittingMethod::Penalized, None) => {
                return Err(InterpolateError::invalid_input(
                    "penalized fitting needs a smoothing parameter: call lambda(..)".to_string(),
                ))
            }
            (FittingMethod::Penalized, Some(l)) => to_f64(l, "lambda")?,
            _ => 0.0,
        };
        let mut specs = Vec::with_capacity(self.constraints.len());
        for c in &self.constraints {
            specs.push(ConstraintSpec {
                kind: c.constraint_type,
                x_min: c.x_min.map(|v| to_f64(v, "x_min")).transpose()?,
                x_max: c.x_max.map(|v| to_f64(v, "x_max")).transpose()?,
                parameter: c.parameter.map(|v| to_f64(v, "bound")).transpose()?,
            });
        }
        let mut fixed = Vec::with_capacity(self.fixed.len());
        for &(x, order, value) in &self.fixed {
            fixed.push(FixedCondition {
                x: to_f64(x, "fixed x")?,
                order,
                value: to_f64(value, "fixed value")?,
            });
        }
        let out = fit(&FitSpec {
            x: &xs,
            y: &ys,
            weights: ws.as_deref(),
            degree: self.degree,
            method: self.method,
            knots: &self.knots,
            num_knots: self.num_knots,
            lambda,
            constraints: &specs,
            fixed: &fixed,
            left: self.left,
            right: self.right,
        })?;

        let conv = |v: f64| {
            T::from_f64(v).ok_or_else(|| {
                InterpolateError::ComputationError(
                    "a computed value cannot be represented in the spline's scalar type"
                        .to_string(),
                )
            })
        };
        let knots: Array1<T> = out
            .knots
            .iter()
            .map(|&v| conv(v))
            .collect::<InterpolateResult<Vec<T>>>()?
            .into();
        let coeffs: Array1<T> = out
            .coefficients
            .iter()
            .map(|&v| conv(v))
            .collect::<InterpolateResult<Vec<T>>>()?
            .into();
        let bspline = BSpline::new(&knots.view(), &coeffs.view(), self.degree, self.extrapolate)?;
        Ok(ConstrainedSpline {
            bspline,
            constraints: self.constraints,
            method: self.method,
            diagnostics: out.diagnostics,
        })
    }
}

impl<T> ConstrainedSpline<T>
where
    T: Float
        + FromPrimitive
        + Debug
        + Display
        + Add<Output = T>
        + Sub<Output = T>
        + Mul<Output = T>
        + Div<Output = T>
        + std::ops::AddAssign
        + std::ops::SubAssign
        + std::ops::MulAssign
        + std::ops::DivAssign
        + std::ops::RemAssign
        + 'static
        + std::fmt::LowerExp,
{
    /// Create a new constrained spline by interpolating the data
    ///
    /// The spline satisfies `s(x_i) = y_i` exactly and the constraints everywhere on their
    /// regions; among all such splines of the default interpolation space
    /// ([`KnotPlacement::Auto`]: knots at every interior data abscissa and at every interval
    /// midpoint) it has the smallest `∫ (s'')² dx` (`∫ (s')²` for degree 1).  If the data
    /// cannot be interpolated under the constraints (for instance non-monotone data with a
    /// monotonicity constraint) an error is returned, the message starts with
    /// `infeasible constrained fit` and names the reason.
    ///
    /// # Arguments
    ///
    /// * `x` - The x coordinates of the data points (strictly increasing)
    /// * `y` - The y coordinates of the data points
    /// * `constraints` - List of constraints to apply
    /// * `degree` - Degree of the B-spline (3 for cubic splines)
    /// * `extrapolate` - Extrapolation mode outside the data range (the constraints are not
    ///   enforced there)
    ///
    /// # Returns
    ///
    /// A new constrained spline that interpolates the data points while satisfying constraints
    ///
    /// # Examples
    ///
    /// ```
    /// use scirs2_core::ndarray::array;
    /// use scirs2_interpolate::constrained::{ConstrainedSpline, Constraint};
    /// use scirs2_interpolate::bspline::ExtrapolateMode;
    ///
    /// // Create monotonically increasing data
    /// let x = array![0.0, 1.0, 2.0, 3.0, 4.0, 5.0];
    /// let y = array![0.0, 0.8, 1.5, 1.9, 2.3, 2.5];
    ///
    /// // Create a constraint for the entire domain
    /// let constraint = Constraint::<f64>::monotone_increasing(None, None);
    ///
    /// // Create a constrained spline
    /// let spline = ConstrainedSpline::<f64>::interpolate(
    ///     &x.view(),
    ///     &y.view(),
    ///     vec![constraint],
    ///     3, // cubic spline
    ///     ExtrapolateMode::Extrapolate,
    /// ).expect("Operation failed");
    ///
    /// // It interpolates and is monotone everywhere (not just at the data)
    /// assert!((spline.evaluate(2.0).expect("eval") - 1.5).abs() < 1e-12);
    /// assert!(spline.check_coefficient_conditions().expect("check"));
    /// ```
    pub fn interpolate(
        x: &ArrayView1<T>,
        y: &ArrayView1<T>,
        constraints: Vec<Constraint<T>>,
        degree: usize,
        extrapolate: ExtrapolateMode,
    ) -> InterpolateResult<Self> {
        ConstrainedSplineBuilder::new(x, y)
            .constraints(constraints)
            .degree(degree)
            .method(FittingMethod::Interpolation)
            .extrapolate(extrapolate)
            .build()
    }

    /// Create a new constrained spline using least squares fitting
    ///
    /// Minimises `Σ (s(x_i) - y_i)²` over the splines of degree `degree` with `num_knots`
    /// equally spaced interior knots that satisfy the constraints everywhere on their
    /// regions.  The minimiser must be unique (at most as many coefficients as data points
    /// and the data must determine all of them), otherwise an error is returned.
    ///
    /// # Arguments
    ///
    /// * `x` - The x coordinates of the data points
    /// * `y` - The y coordinates of the data points
    /// * `constraints` - List of constraints to apply
    /// * `num_knots` - Number of interior knots
    /// * `degree` - Degree of the B-spline (3 for cubic splines)
    /// * `extrapolate` - Extrapolation mode
    ///
    /// # Returns
    ///
    /// A new constrained spline that fits the data using least squares
    pub fn least_squares(
        x: &ArrayView1<T>,
        y: &ArrayView1<T>,
        constraints: Vec<Constraint<T>>,
        num_knots: usize,
        degree: usize,
        extrapolate: ExtrapolateMode,
    ) -> InterpolateResult<Self> {
        ConstrainedSplineBuilder::new(x, y)
            .constraints(constraints)
            .degree(degree)
            .method(FittingMethod::LeastSquares)
            .num_knots(num_knots)
            .extrapolate(extrapolate)
            .build()
    }

    /// Create a new constrained spline using penalized fitting
    ///
    /// Minimises `Σ (s(x_i) - y_i)² + λ ∫ (s'')² dx` (`∫ (s')²` for degree 1) over the
    /// constrained splines with `num_knots` equally spaced interior knots.  For `λ > 0`
    /// and at least two data points the minimiser is unique.
    ///
    /// # Arguments
    ///
    /// * `x` - The x coordinates of the data points
    /// * `y` - The y coordinates of the data points
    /// * `constraints` - List of constraints to apply
    /// * `num_knots` - Number of interior knots
    /// * `degree` - Degree of the B-spline (3 for cubic splines)
    /// * `lambda` - Smoothing parameter `λ >= 0` (higher values produce smoother curves)
    /// * `extrapolate` - Extrapolation mode
    ///
    /// # Returns
    ///
    /// A new constrained spline that fits the data with smoothing
    pub fn penalized(
        x: &ArrayView1<T>,
        y: &ArrayView1<T>,
        constraints: Vec<Constraint<T>>,
        num_knots: usize,
        degree: usize,
        lambda: T,
        extrapolate: ExtrapolateMode,
    ) -> InterpolateResult<Self> {
        ConstrainedSplineBuilder::new(x, y)
            .constraints(constraints)
            .degree(degree)
            .method(FittingMethod::Penalized)
            .num_knots(num_knots)
            .lambda(lambda)
            .extrapolate(extrapolate)
            .build()
    }
}
