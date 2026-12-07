//! Constrained splines with monotonicity, convexity, positivity and bound constraints
//!
//! A constrained spline `s(x) = Σ_j c_j B_j(x)` is expanded on a clamped B-spline basis and
//! its coefficients are the exact solution of a convex quadratic program (QP).  Unlike
//! sampling-based approaches the constraints hold **everywhere** on their region, not only
//! at sample points.
//!
//! # Constraints as linear inequalities on the coefficients
//!
//! A B-spline with non-negative coefficients is non-negative (control-polygon /
//! variation-diminishing property), and the derivative of a degree-`k` spline with knots `t`
//! is the degree-`k-1` spline with coefficients `k (c_{j+1} - c_j) / (t_{j+k+1} - t_{j+1})`.
//! For a region `[a, b]` the following linear inequalities in `c` are therefore imposed, for
//! every coefficient whose basis function has support overlapping `(a, b)` in a set of
//! positive length:
//!
//! | constraint | inequality |
//! |---|---|
//! | monotone increasing / decreasing | first-derivative coefficients `>= 0` / `<= 0` |
//! | convex / concave | second-derivative coefficients `>= 0` / `<= 0` (degree 1: the slope never decreases / increases across a knot) |
//! | positive, lower bound `ℓ` | `c_j >= 0` / `c_j >= ℓ` |
//! | upper bound `u` | `c_j <= u` |
//!
//! These conditions are **sufficient for every degree**, so the constraint holds on the whole
//! region.  They are also **necessary** (the feasible set of splines is not reduced) in the
//! low-degree cases where the corresponding derivative or the spline itself is a
//! piecewise-linear or piecewise-constant function whose B-spline coefficients are its knot
//! (Greville) values: monotonicity for degrees 1 and 2, convexity for degrees 1, 2 and 3, and
//! value constraints (positivity, bounds) for degree 1 (for simple interior knots and a region
//! that is a union of knot spans).  For higher degrees the conditions are slightly
//! conservative: a spline whose derivative is non-negative but has a negative coefficient is
//! excluded; adding knots shrinks that gap.  Fixed values, fixed derivatives, boundary
//! conditions and (for interpolation) the data themselves are linear equalities.
//!
//! The guarantee holds on the data range; with `ExtrapolateMode::Extrapolate` the polynomial
//! continuation outside it is not constrained.  Constraints are non-strict (`>=`): a
//! "monotone increasing" spline may be flat somewhere.  Rounding: the solver enforces the
//! conditions to about `1e-11` of the (normalised) coefficient scale.
//!
//! # The three fitting methods
//!
//! With the penalty `P(s) = ∫ (s^(d))² dx`, `d = min(2, k)` (the curvature `∫ s''²` for
//! degree `k >= 2`; for degree 1, where `s''` vanishes almost everywhere, the slope energy
//! `∫ s'²`), computed exactly by Gauss–Legendre quadrature on every knot span:
//!
//! * **least squares**: minimise `Σ w_i (s(x_i) - y_i)²`;
//! * **penalized**: minimise `Σ w_i (s(x_i) - y_i)² + λ P(s)`;
//! * **interpolation**: `s(x_i) = y_i` (equalities) and, among all feasible splines, the
//!   one with the smallest `P(s)`.  If the data cannot be interpolated under the
//!   constraints the problem is infeasible and an error naming the reason is returned (a
//!   spline that violates the data or a constraint is never returned).
//!
//! # Knots
//!
//! All knot vectors are clamped (multiplicity `k + 1` at the first and last abscissa).  The
//! interior knots are, see [`KnotPlacement`]:
//!
//! * interpolation (default): every interior data abscissa plus the midpoint of every data
//!   interval, `2n - 3` interior knots and `2n + k - 2` coefficients, so that the equalities
//!   leave freedom for the constraints and the smoothness objective;
//! * least squares / penalized (default): `num_knots` equally spaced interior knots;
//! * `KnotPlacement::NotAKnot` (interpolation): the not-a-knot vector of
//!   `scipy.interpolate.make_interp_spline`, which makes the interpolant unique (the
//!   constraints are then only checked);
//! * `KnotPlacement::Interior(..)`: explicit interior knots.
//!
//! Without constraints the interpolation default is the minimal-`P` interpolant of the
//! refined space (the natural cubic spline for `k = 3`), which is *not* the not-a-knot
//! interpolant; use `KnotPlacement::NotAKnot` to reproduce `make_interp_bspline`.
//!
//! # The quadratic program solver
//!
//! `min ½cᵀHc + gᵀc  s.t.  Ec = e, Gc >= h` is solved exactly: the equalities are
//! eliminated through a pivoted QR factorisation (null-space method, consistent redundant
//! rows allowed), the reduced Hessian must be positive definite, and the inequalities are
//! handled by the dual active-set method of Goldfarb and Idnani, which terminates finitely.
//! There is no penalty approximation, no regularisation and no iteration cap that returns an
//! unconverged point.  The result is certified by the KKT conditions before it is returned.
//! Infeasible problems are detected and reported with the offending condition; a singular
//! reduced Hessian (a non-unique minimiser, e.g. least squares with more coefficients than
//! data) is an error rather than a minimum-norm choice.
//!
//! Possible constraints include monotonicity, convexity / concavity, positivity, range
//! constraints (min / max values), fixed values and fixed derivatives at specific points (see
//! [`ConstrainedSplineBuilder`]).
//!
//! These methods are particularly useful for:
//! - Economic modeling (utility functions, demand curves)
//! - Physical models with known constraints
//! - Cumulative distribution functions
//! - Probability density functions
//! - Yield curves and term structures
//!
//! # Module Structure
//!
//! - `types`: Core types like `ConstraintType`, `Constraint`, `BoundaryCondition`, `KnotPlacement`
//! - `builder`: [`ConstrainedSplineBuilder`] and the `interpolate` / `least_squares` / `penalized` constructors
//! - `solver`: assembly of the quadratic programs
//! - `qp`, `basis`, `linalg`: the QP solver, the B-spline basis machinery and dense kernels
//! - `utils`: evaluation, constraint checking and reports
//! - `convenience`: High-level convenience functions for common use cases

mod basis;
pub mod builder;
pub mod convenience;
mod linalg;
mod qp;
pub(crate) mod solver;
pub mod types;
pub mod utils;

// Re-export the main public types and functions
pub use builder::{ConstrainedSplineBuilder, FittingMethod};
pub use convenience::{
    concave_spline, convex_spline, monotone_convex_spline, monotone_decreasing_spline,
    monotone_increasing_spline, positive_spline,
};
pub use types::{
    ActiveConstraint, BoundaryCondition, ConstrainedSpline, Constraint, ConstraintRegion,
    ConstraintType, FitDiagnostics, KnotPlacement,
};
pub use utils::{ConstraintSatisfactionSummary, ConstraintViolationInfo};
