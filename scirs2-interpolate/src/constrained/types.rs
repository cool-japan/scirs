//! Core types and data structures for constrained splines
//!
//! This module contains the fundamental types used throughout the constrained
//! spline implementation, including constraint types, constraint structures,
//! and the main ConstrainedSpline struct.

use crate::bspline::BSpline;
use scirs2_core::numeric::{Float, FromPrimitive};
use std::fmt::{Debug, Display};
use std::ops::{Add, Div, Mul, Sub};

/// Types of constraints that can be applied to a spline
///
/// Every constraint is enforced on its whole region through linear inequalities on the
/// B-spline coefficients (the control-polygon property of B-splines, see the
/// [module documentation](super)); the inequalities are non-strict (`>=` / `<=`), a
/// "monotone increasing" spline may have zero slope.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum ConstraintType {
    /// Monotonically increasing constraint (f'(x) >= 0)
    MonotoneIncreasing,

    /// Monotonically decreasing constraint (f'(x) <= 0)
    MonotoneDecreasing,

    /// Convexity constraint (f''(x) >= 0)
    Convex,

    /// Concavity constraint (f''(x) <= 0)
    Concave,

    /// Positivity constraint (f(x) >= 0)
    Positive,

    /// Upper bound constraint (f(x) <= upper_bound)
    UpperBound,

    /// Lower bound constraint (f(x) >= lower_bound)
    LowerBound,
}

/// A constraint on a spline with a specific region of application
#[derive(Debug, Clone)]
pub struct Constraint<T: Float + FromPrimitive + Debug + Display> {
    /// Type of constraint
    pub(crate) constraint_type: ConstraintType,

    /// Start of the region where the constraint applies (None = start of data)
    pub(crate) x_min: Option<T>,

    /// End of the region where the constraint applies (None = end of data)
    pub(crate) x_max: Option<T>,

    /// Additional parameter for constraints that need it (e.g., bounds)
    pub(crate) parameter: Option<T>,
}

/// Represents the region where a constraint applies
///
/// Use it with [`Constraint::in_region`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum ConstraintRegion {
    /// Apply constraint globally across the entire domain
    Global,
    /// Apply constraint everywhere in the interval `[start, end]`
    Interval {
        /// Start of the interval
        start: f64,
        /// End of the interval
        end: f64,
    },
    /// Kept for compatibility only: a constraint that holds at isolated points cannot be
    /// stated as a guarantee on a region.  [`Constraint::in_region`] treats it like
    /// [`ConstraintRegion::Global`] (the constraint is enforced everywhere, which implies it
    /// at any chosen points).  The payload is ignored.
    Points(usize),
}

impl<T: Float + FromPrimitive + Debug + Display> Constraint<T> {
    /// The type of this constraint
    pub fn constraint_type(&self) -> ConstraintType {
        self.constraint_type
    }

    /// Start of the region (`None` = start of the data)
    pub fn x_min(&self) -> Option<T> {
        self.x_min
    }

    /// End of the region (`None` = end of the data)
    pub fn x_max(&self) -> Option<T> {
        self.x_max
    }

    /// Bound of an upper / lower bound constraint
    pub fn parameter(&self) -> Option<T> {
        self.parameter
    }

    /// Set the region of the constraint from a [`ConstraintRegion`]
    pub fn in_region(mut self, region: ConstraintRegion) -> Self {
        match region {
            ConstraintRegion::Global => {
                self.x_min = None;
                self.x_max = None;
            }
            ConstraintRegion::Interval { start, end } => {
                self.x_min = T::from_f64(start);
                self.x_max = T::from_f64(end);
            }
            ConstraintRegion::Points(_) => {
                self.x_min = None;
                self.x_max = None;
            }
        }
        self
    }

    /// Create a new monotonically increasing constraint
    ///
    /// # Arguments
    ///
    /// * `x_min` - Start of the region where the constraint applies (None = start of data)
    /// * `x_max` - End of the region where the constraint applies (None = end of data)
    ///
    /// # Returns
    ///
    /// A new monotonically increasing constraint
    pub fn monotone_increasing(x_min: Option<T>, x_max: Option<T>) -> Self {
        Constraint {
            constraint_type: ConstraintType::MonotoneIncreasing,
            x_min,
            x_max,
            parameter: None,
        }
    }

    /// Create a new monotonically decreasing constraint
    ///
    /// # Arguments
    ///
    /// * `x_min` - Start of the region where the constraint applies (None = start of data)
    /// * `x_max` - End of the region where the constraint applies (None = end of data)
    ///
    /// # Returns
    ///
    /// A new monotonically decreasing constraint
    pub fn monotone_decreasing(x_min: Option<T>, x_max: Option<T>) -> Self {
        Constraint {
            constraint_type: ConstraintType::MonotoneDecreasing,
            x_min,
            x_max,
            parameter: None,
        }
    }

    /// Create a new convexity constraint
    ///
    /// # Arguments
    ///
    /// * `x_min` - Start of the region where the constraint applies (None = start of data)
    /// * `x_max` - End of the region where the constraint applies (None = end of data)
    ///
    /// # Returns
    ///
    /// A new convexity constraint
    pub fn convex(x_min: Option<T>, x_max: Option<T>) -> Self {
        Constraint {
            constraint_type: ConstraintType::Convex,
            x_min,
            x_max,
            parameter: None,
        }
    }

    /// Create a new concavity constraint
    ///
    /// # Arguments
    ///
    /// * `x_min` - Start of the region where the constraint applies (None = start of data)
    /// * `x_max` - End of the region where the constraint applies (None = end of data)
    ///
    /// # Returns
    ///
    /// A new concavity constraint
    pub fn concave(x_min: Option<T>, x_max: Option<T>) -> Self {
        Constraint {
            constraint_type: ConstraintType::Concave,
            x_min,
            x_max,
            parameter: None,
        }
    }

    /// Create a new positivity constraint
    ///
    /// # Arguments
    ///
    /// * `x_min` - Start of the region where the constraint applies (None = start of data)
    /// * `x_max` - End of the region where the constraint applies (None = end of data)
    ///
    /// # Returns
    ///
    /// A new positivity constraint
    pub fn positive(x_min: Option<T>, x_max: Option<T>) -> Self {
        Constraint {
            constraint_type: ConstraintType::Positive,
            x_min,
            x_max,
            parameter: None,
        }
    }

    /// Create a new upper bound constraint
    ///
    /// # Arguments
    ///
    /// * `x_min` - Start of the region where the constraint applies (None = start of data)
    /// * `x_max` - End of the region where the constraint applies (None = end of data)
    /// * `upper_bound` - Maximum allowed value for the spline
    ///
    /// # Returns
    ///
    /// A new upper bound constraint
    pub fn upper_bound(x_min: Option<T>, x_max: Option<T>, upperbound: T) -> Self {
        Constraint {
            constraint_type: ConstraintType::UpperBound,
            x_min,
            x_max,
            parameter: Some(upperbound),
        }
    }

    /// Create a new lower bound constraint
    ///
    /// # Arguments
    ///
    /// * `x_min` - Start of the region where the constraint applies (None = start of data)
    /// * `x_max` - End of the region where the constraint applies (None = end of data)
    /// * `lower_bound` - Minimum allowed value for the spline
    ///
    /// # Returns
    ///
    /// A new lower bound constraint
    pub fn lower_bound(x_min: Option<T>, x_max: Option<T>, lowerbound: T) -> Self {
        Constraint {
            constraint_type: ConstraintType::LowerBound,
            x_min,
            x_max,
            parameter: Some(lowerbound),
        }
    }
}

/// Constrained spline with various possible constraints
///
/// The coefficients are the exact solution of a convex quadratic program (see the
/// [module documentation](super)): the constraints hold everywhere on their regions, not
/// only at sample points.
#[derive(Debug, Clone)]
pub struct ConstrainedSpline<T>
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
        + 'static,
{
    /// The underlying B-spline representation
    pub(crate) bspline: BSpline<T>,

    /// List of constraints applied to the spline
    pub(crate) constraints: Vec<Constraint<T>>,

    /// Fitting method used
    pub(crate) method: super::builder::FittingMethod,

    /// Report of the quadratic program that produced the coefficients
    pub(crate) diagnostics: FitDiagnostics,
}

/// Boundary conditions for constrained splines
///
/// They are equality constraints of the quadratic program and are set with
/// [`ConstrainedSplineBuilder::left_boundary`](super::ConstrainedSplineBuilder::left_boundary),
/// `right_boundary` and `boundary_conditions` (the plain `interpolate` / `least_squares` /
/// `penalized` constructors impose none).
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum BoundaryCondition {
    /// No specific boundary condition
    None,
    /// First derivative at the boundary equals this value (degree >= 1)
    FirstDerivative(f64),
    /// Second derivative at the boundary equals this value (degree >= 2)
    SecondDerivative(f64),
    /// Natural boundary (second derivative = 0, degree >= 2)
    Natural,
    /// Periodic: `s^(j)(a) = s^(j)(b)` for `j = 0 .. degree - 1`; it must be given for both
    /// ends (for an interpolating fit the first and last data value must then be equal,
    /// otherwise the problem is reported as infeasible)
    Periodic,
}

/// Placement of the knots of the spline basis
///
/// All knot vectors are clamped (end knots of multiplicity `degree + 1` at the first and
/// last data abscissa).
#[derive(Debug, Clone, PartialEq, Default)]
pub enum KnotPlacement {
    /// The documented default of each fitting method:
    ///
    /// * least squares / penalized: `num_knots` equally spaced interior knots in the open
    ///   data range (default count: `(n - degree - 1) / 2` for least squares, `n - degree - 1`
    ///   for penalized fitting, `n` = number of data points);
    /// * interpolation: every interior data abscissa and the midpoint of every data
    ///   interval (`2n - 3` interior knots, `2n + degree - 2` coefficients).  The space is
    ///   rich enough that, besides interpolating, the coefficients still have freedom for the
    ///   constraints and for the smoothness objective.
    #[default]
    Auto,
    /// The not-a-knot knot vector of `scipy.interpolate.make_interp_spline` (`n`
    /// coefficients).  Interpolation only.  The interpolation conditions then determine the
    /// spline completely, so the constraints cannot change it: they are only checked, and
    /// the fit is reported as infeasible when the interpolant violates one.
    NotAKnot,
    /// Explicit interior knots (strictly inside the data range, non-decreasing, each of
    /// multiplicity at most `degree`)
    Interior(Vec<f64>),
}

/// One active inequality of the optimum, see [`FitDiagnostics`]
#[derive(Debug, Clone, PartialEq)]
pub struct ActiveConstraint {
    /// Index of the constraint in the list given to the builder
    pub constraint_index: usize,
    /// Type of that constraint
    pub constraint_type: ConstraintType,
    /// Index of the coefficient condition inside the constraint: the index `j` of the
    /// coefficient of the derivative B-spline (monotonicity: `k (c_{j+1} - c_j) / (t_{j+k+1} - t_{j+1})`;
    /// convexity: the `j`-th coefficient of the second derivative, for degree 1 the kink
    /// `j`; positivity and bounds: `c_j`)
    pub row_index: usize,
    /// Lagrange multiplier (>= 0) of the condition, scaled to the unit-norm row of the
    /// internally normalised problem; only its sign / size relative to other multipliers is
    /// meaningful
    pub multiplier: f64,
}

/// Report of the quadratic program solved for a constrained spline
#[derive(Debug, Clone)]
pub struct FitDiagnostics {
    /// Optimal value of the objective in the units of the data: `sum w_i (s(x_i) - y_i)^2`
    /// for least squares, plus `lambda * int s''^2` for penalized fitting, and
    /// `int (s^(d))^2` (`d = min(2, degree)`) for interpolation
    pub objective: f64,
    /// Number of spline coefficients
    pub num_coefficients: usize,
    /// Number of linearly independent equality constraints (interpolation conditions, fixed
    /// values / derivatives, boundary conditions)
    pub num_equalities: usize,
    /// Number of inequality conditions on the coefficients
    pub num_inequalities: usize,
    /// Active inequalities (those holding with equality at the optimum, multiplier >= 0)
    pub active: Vec<ActiveConstraint>,
    /// Largest scaled KKT residual of the solution certificate
    pub kkt_residual: f64,
    /// Number of dual active-set iterations
    pub iterations: usize,
}
