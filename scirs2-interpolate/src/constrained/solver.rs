//! Assembly and solution of the constrained spline quadratic programs
//!
//! The spline is `s(x) = Σ_j c_j B_j(x)` on a clamped knot vector.  Every fitting method is a
//! convex quadratic program in `c` (see the module documentation of [`super`] for the full
//! formulation); this file builds its data and hands it to the exact solver of [`super::qp`].
//!
//! # Internal normalisation
//!
//! Before the program is built the abscissae are mapped to `u = (x - x_0) / L`
//! (`L = x_n - x_0`) and the ordinates are divided by `σ = max |y_i|` (`σ = 1` for all-zero
//! data).  All tolerances of the solver refer to this normalised problem; coefficients and
//! knots are mapped back before they are returned.  Under this map the penalised objective
//! keeps its form with `λ̃ = λ L^{1 - 2d}` (`d` = order of the penalised derivative).

use scirs2_core::ndarray::{Array1, Array2};

use crate::error::{InterpolateError, InterpolateResult};

use super::basis::{
    basis_row, clamped_knots, derivative_map, design_matrix, penalty_order, roughness_matrix,
};
use super::builder::FittingMethod;
use super::linalg::{matmul_tn, matvec, matvec_t};
use super::qp::{solve_qp, QpFailure, QpProblem};
use super::types::{
    ActiveConstraint, BoundaryCondition, ConstraintType, FitDiagnostics, KnotPlacement,
};

/// A constraint in `f64`.
#[derive(Debug, Clone)]
pub(crate) struct ConstraintSpec {
    pub kind: ConstraintType,
    pub x_min: Option<f64>,
    pub x_max: Option<f64>,
    pub parameter: Option<f64>,
}

/// A fixed value (`order = 0`) or fixed derivative of the spline at a point.
#[derive(Debug, Clone, Copy)]
pub(crate) struct FixedCondition {
    pub x: f64,
    pub order: usize,
    pub value: f64,
}

/// Everything needed to fit one constrained spline.
pub(crate) struct FitSpec<'a> {
    pub x: &'a [f64],
    pub y: &'a [f64],
    pub weights: Option<&'a [f64]>,
    pub degree: usize,
    pub method: FittingMethod,
    pub knots: &'a KnotPlacement,
    pub num_knots: Option<usize>,
    pub lambda: f64,
    pub constraints: &'a [ConstraintSpec],
    pub fixed: &'a [FixedCondition],
    pub left: BoundaryCondition,
    pub right: BoundaryCondition,
}

/// Result of a fit, in the units of the data.
pub(crate) struct FitOutput {
    pub knots: Vec<f64>,
    pub coefficients: Vec<f64>,
    pub diagnostics: FitDiagnostics,
}

/// One inequality row `row · c >= rhs` with its provenance.
pub(crate) struct IneqRow {
    pub constraint_index: usize,
    pub kind: ConstraintType,
    pub row_index: usize,
    pub row: Array1<f64>,
    pub rhs: f64,
}

fn err_infeasible(msg: String) -> InterpolateError {
    InterpolateError::ComputationError(format!("infeasible constrained fit: {msg}"))
}

fn err_input(msg: String) -> InterpolateError {
    InterpolateError::invalid_input(msg)
}

/// Whether the coefficient `j` / derivative coefficient with support `(lo, hi)` takes part in
/// a constraint on the region `(a, b)`.
fn overlaps(lo: f64, hi: f64, a: f64, b: f64) -> bool {
    hi > lo && lo < b && hi > a
}

/// The coefficient conditions that imply the constraint `kind` on `[a, b]` for the spline
/// with knots `t`, degree `k` and `m` coefficients (all in the same coordinates as `a`, `b`).
///
/// Each returned entry `(row_index, row, rhs)` means `row · c >= rhs`.
pub(crate) fn coefficient_rows(
    t: &[f64],
    k: usize,
    m: usize,
    kind: ConstraintType,
    a: f64,
    b: f64,
    bound: f64,
) -> Vec<(usize, Array1<f64>, f64)> {
    let mut out = Vec::new();
    match kind {
        ConstraintType::MonotoneIncreasing | ConstraintType::MonotoneDecreasing => {
            let sign = if kind == ConstraintType::MonotoneIncreasing {
                1.0
            } else {
                -1.0
            };
            let d1 = derivative_map(t, k, m, 1);
            for j in 0..m.saturating_sub(1) {
                if overlaps(t[j + 1], t[j + k + 1], a, b) {
                    out.push((j, d1.row(j).mapv(|v| sign * v), 0.0));
                }
            }
        }
        ConstraintType::Convex | ConstraintType::Concave => {
            let sign = if kind == ConstraintType::Convex {
                1.0
            } else {
                -1.0
            };
            if k >= 2 {
                let d2 = derivative_map(t, k, m, 2);
                for j in 0..m.saturating_sub(2) {
                    if overlaps(t[j + 2], t[j + k + 1], a, b) {
                        out.push((j, d2.row(j).mapv(|v| sign * v), 0.0));
                    }
                }
            } else {
                // degree 1: s'' is a sum of point masses at the knots, convexity means that the
                // slopes do not decrease across every interior knot
                let d1 = derivative_map(t, k, m, 1);
                for j in 0..m.saturating_sub(2) {
                    let tau = t[j + 2];
                    if t[j + 2] > t[j + 1] && t[j + 3] > t[j + 2] && a < tau && tau < b {
                        let row = (&d1.row(j + 1) - &d1.row(j)).mapv(|v| sign * v);
                        out.push((j, row, 0.0));
                    }
                }
            }
        }
        ConstraintType::Positive | ConstraintType::LowerBound => {
            for j in 0..m {
                if overlaps(t[j], t[j + k + 1], a, b) {
                    let mut row = Array1::<f64>::zeros(m);
                    row[j] = 1.0;
                    out.push((j, row, bound));
                }
            }
        }
        ConstraintType::UpperBound => {
            for j in 0..m {
                if overlaps(t[j], t[j + k + 1], a, b) {
                    let mut row = Array1::<f64>::zeros(m);
                    row[j] = -1.0;
                    out.push((j, row, -bound));
                }
            }
        }
    }
    out
}

/// Interior knots for the not-a-knot interpolation space (those of
/// `scipy.interpolate.make_interp_spline`), `n - k - 1` of them.
fn not_a_knot_interior(u: &[f64], k: usize) -> Vec<f64> {
    let n = u.len();
    if k == 0 {
        return Vec::new();
    }
    if k % 2 == 1 {
        let s = k.div_ceil(2);
        u[s..n - s].to_vec()
    } else {
        let mids: Vec<f64> = (0..n - 1).map(|i| 0.5 * (u[i] + u[i + 1])).collect();
        let s = k / 2;
        mids[s..n - 1 - s].to_vec()
    }
}

/// Default interior knots of the interpolation space: every interior abscissa and the
/// midpoint of every data interval.
fn refined_interior(u: &[f64]) -> Vec<f64> {
    let n = u.len();
    let mut v: Vec<f64> = Vec::with_capacity(2 * n);
    v.extend(u.iter().take(n - 1).skip(1));
    for i in 0..n - 1 {
        v.push(0.5 * (u[i] + u[i + 1]));
    }
    v.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    v
}

/// Boundary-condition equalities, appended to `eq`.
#[allow(clippy::too_many_arguments)]
fn boundary_rows(
    left: BoundaryCondition,
    right: BoundaryCondition,
    t: &[f64],
    k: usize,
    m: usize,
    len: f64,
    sigma: f64,
    eq: &mut Vec<(String, Array1<f64>, f64)>,
) -> InterpolateResult<()> {
    let periodic =
        matches!(left, BoundaryCondition::Periodic) || matches!(right, BoundaryCondition::Periodic);
    if periodic {
        if !(matches!(left, BoundaryCondition::Periodic)
            && matches!(right, BoundaryCondition::Periodic))
        {
            return Err(err_input(
                "BoundaryCondition::Periodic must be given for both the left and the right end"
                    .to_string(),
            ));
        }
        for j in 0..k {
            let dmap = if j > 0 {
                Some(derivative_map(t, k, m, j))
            } else {
                None
            };
            let r0 = basis_row(t, k, m, 0.0, j, dmap.as_ref());
            let r1 = basis_row(t, k, m, 1.0, j, dmap.as_ref());
            eq.push((
                format!("periodic boundary condition on derivative {j}"),
                &r0 - &r1,
                0.0,
            ));
        }
        return Ok(());
    }
    for (side, bc, at) in [("left", left, 0.0), ("right", right, 1.0)] {
        let (order, value) = match bc {
            BoundaryCondition::None => continue,
            BoundaryCondition::FirstDerivative(v) => (1, v),
            BoundaryCondition::SecondDerivative(v) => (2, v),
            BoundaryCondition::Natural => (2, 0.0),
            BoundaryCondition::Periodic => continue,
        };
        if order > k {
            return Err(err_input(format!(
                "the {side} boundary condition fixes a derivative of order {order}, which needs a spline of degree at least {order}"
            )));
        }
        if !value.is_finite() {
            return Err(err_input(format!(
                "the {side} boundary condition value is not finite"
            )));
        }
        let dmap = derivative_map(t, k, m, order);
        let row = basis_row(t, k, m, at, order, Some(&dmap));
        let rhs = value * len.powi(order as i32) / sigma;
        eq.push((
            format!("{side} boundary condition (derivative of order {order} = {value})"),
            row,
            rhs,
        ));
    }
    Ok(())
}

/// Explain why the data themselves contradict a constraint (interpolation only).
fn explain_data_conflict(spec: &FitSpec<'_>) -> Option<String> {
    let x = spec.x;
    let y = spec.y;
    let n = x.len();
    let scale = y.iter().fold(0.0_f64, |m, v| m.max(v.abs())).max(1.0);
    let tol = 1e-12 * scale;
    let x0 = x[0];
    let xn = x[n - 1];
    for (ci, c) in spec.constraints.iter().enumerate() {
        let a = c.x_min.unwrap_or(x0);
        let b = c.x_max.unwrap_or(xn);
        let inside: Vec<usize> = (0..n).filter(|&i| x[i] >= a && x[i] <= b).collect();
        match c.kind {
            ConstraintType::MonotoneIncreasing => {
                for w in inside.windows(2) {
                    if w[1] == w[0] + 1 && y[w[1]] < y[w[0]] - tol {
                        return Some(format!(
                            "constraint {ci} (monotone increasing): the data decrease from y = {} at x = {} to y = {} at x = {}, so no increasing spline interpolates them",
                            y[w[0]], x[w[0]], y[w[1]], x[w[1]]
                        ));
                    }
                }
            }
            ConstraintType::MonotoneDecreasing => {
                for w in inside.windows(2) {
                    if w[1] == w[0] + 1 && y[w[1]] > y[w[0]] + tol {
                        return Some(format!(
                            "constraint {ci} (monotone decreasing): the data increase from y = {} at x = {} to y = {} at x = {}, so no decreasing spline interpolates them",
                            y[w[0]], x[w[0]], y[w[1]], x[w[1]]
                        ));
                    }
                }
            }
            ConstraintType::Convex | ConstraintType::Concave => {
                let sign = if c.kind == ConstraintType::Convex {
                    1.0
                } else {
                    -1.0
                };
                for w in inside.windows(3) {
                    if w[1] == w[0] + 1 && w[2] == w[1] + 1 {
                        let s0 = (y[w[1]] - y[w[0]]) / (x[w[1]] - x[w[0]]);
                        let s1 = (y[w[2]] - y[w[1]]) / (x[w[2]] - x[w[1]]);
                        if sign * (s1 - s0) < -tol / (x[w[2]] - x[w[0]]) {
                            return Some(format!(
                                "constraint {ci} ({:?}): the slopes of the data ({s0} then {s1} around x = {}) violate it, so no such spline interpolates them",
                                c.kind, x[w[1]]
                            ));
                        }
                    }
                }
            }
            ConstraintType::Positive | ConstraintType::LowerBound => {
                let bound = if c.kind == ConstraintType::Positive {
                    0.0
                } else {
                    c.parameter.unwrap_or(0.0)
                };
                for &i in &inside {
                    if y[i] < bound - tol {
                        return Some(format!(
                            "constraint {ci} ({:?}): the data value y = {} at x = {} is below the bound {bound}",
                            c.kind, y[i], x[i]
                        ));
                    }
                }
            }
            ConstraintType::UpperBound => {
                let bound = c.parameter.unwrap_or(0.0);
                for &i in &inside {
                    if y[i] > bound + tol {
                        return Some(format!(
                            "constraint {ci} (upper bound): the data value y = {} at x = {} is above the bound {bound}",
                            y[i], x[i]
                        ));
                    }
                }
            }
        }
    }
    None
}

/// Fit a constrained spline.
pub(crate) fn fit(spec: &FitSpec<'_>) -> InterpolateResult<FitOutput> {
    let n = spec.x.len();
    let k = spec.degree;
    if spec.y.len() != n {
        return Err(InterpolateError::IndexError(format!(
            "x and y arrays must have the same length: {} vs {}",
            n,
            spec.y.len()
        )));
    }
    if k == 0 {
        return Err(err_input(
            "constrained splines need degree >= 1 (derivative constraints are meaningless for piecewise constants)"
                .to_string(),
        ));
    }
    if n < k + 1 {
        return Err(InterpolateError::IndexError(format!(
            "Need at least {} points for degree {} spline",
            k + 1,
            k
        )));
    }
    for i in 0..n {
        if !spec.x[i].is_finite() || !spec.y[i].is_finite() {
            return Err(err_input("x and y must be finite numbers".to_string()));
        }
        if i > 0 && spec.x[i] <= spec.x[i - 1] {
            return Err(InterpolateError::IndexError(
                "x values must be strictly increasing".to_string(),
            ));
        }
    }
    if let Some(w) = spec.weights {
        if w.len() != n || w.iter().any(|v| !(v.is_finite() && *v > 0.0)) {
            return Err(err_input(
                "weights must have one finite positive entry per data point".to_string(),
            ));
        }
    }
    if !(spec.lambda.is_finite() && spec.lambda >= 0.0) {
        return Err(err_input(
            "the smoothing parameter lambda must be finite and non-negative".to_string(),
        ));
    }

    // ---- normalisation ------------------------------------------------------------------
    let x0 = spec.x[0];
    let xn = spec.x[n - 1];
    let len = xn - x0;
    let sigma = {
        let mx = spec.y.iter().fold(0.0_f64, |m, v| m.max(v.abs()));
        if mx > 0.0 {
            mx
        } else {
            1.0
        }
    };
    let u: Vec<f64> = spec.x.iter().map(|&x| (x - x0) / len).collect();
    let yn: Vec<f64> = spec.y.iter().map(|&y| y / sigma).collect();

    // ---- knots ----------------------------------------------------------------------------
    let interior: Vec<f64> = match spec.knots {
        KnotPlacement::NotAKnot => {
            if spec.method != FittingMethod::Interpolation {
                return Err(err_input(
                    "KnotPlacement::NotAKnot is only available for interpolation".to_string(),
                ));
            }
            not_a_knot_interior(&u, k)
        }
        KnotPlacement::Interior(v) => {
            let mut out = Vec::with_capacity(v.len());
            for (i, &kn) in v.iter().enumerate() {
                if !kn.is_finite() || kn <= x0 || kn >= xn {
                    return Err(err_input(format!(
                        "interior knot {kn} must lie strictly inside the data range ({x0}, {xn})"
                    )));
                }
                if i > 0 && kn < v[i - 1] {
                    return Err(err_input(
                        "interior knots must be non-decreasing".to_string(),
                    ));
                }
                out.push((kn - x0) / len);
            }
            let mut run = 1;
            for i in 1..out.len() {
                if out[i] == out[i - 1] {
                    run += 1;
                    if run > k {
                        return Err(err_input(format!(
                            "an interior knot may have multiplicity at most the degree ({k})"
                        )));
                    }
                } else {
                    run = 1;
                }
            }
            out
        }
        KnotPlacement::Auto => match spec.method {
            FittingMethod::Interpolation => refined_interior(&u),
            FittingMethod::LeastSquares | FittingMethod::Penalized => {
                let default = if spec.method == FittingMethod::LeastSquares {
                    (n - k - 1) / 2
                } else {
                    n - k - 1
                };
                let cnt = spec.num_knots.unwrap_or(default);
                (1..=cnt).map(|i| i as f64 / (cnt as f64 + 1.0)).collect()
            }
        },
    };
    let t = clamped_knots(0.0, 1.0, &interior, k);
    let m = interior.len() + k + 1;

    // ---- equalities -------------------------------------------------------------------------
    let mut eq: Vec<(String, Array1<f64>, f64)> = Vec::new();
    let amat = design_matrix(&t, k, m, &u, 0);
    if spec.method == FittingMethod::Interpolation {
        // indexes several arrays in step; an iterator would not be clearer
        #[allow(clippy::needless_range_loop)]
        for i in 0..n {
            eq.push((
                format!("interpolation condition at x = {}", spec.x[i]),
                amat.row(i).to_owned(),
                yn[i],
            ));
        }
    }
    for fc in spec.fixed {
        if !fc.x.is_finite() || fc.x < x0 || fc.x > xn || !fc.value.is_finite() {
            return Err(err_input(format!(
                "fixed condition at x = {} must lie inside the data range [{x0}, {xn}] and have a finite value",
                fc.x
            )));
        }
        if fc.order > k {
            return Err(err_input(format!(
                "a derivative of order {} cannot be fixed for a spline of degree {k}",
                fc.order
            )));
        }
        let dmap = if fc.order > 0 {
            Some(derivative_map(&t, k, m, fc.order))
        } else {
            None
        };
        let row = basis_row(&t, k, m, (fc.x - x0) / len, fc.order, dmap.as_ref());
        let rhs = fc.value * len.powi(fc.order as i32) / sigma;
        eq.push((
            format!("fixed derivative of order {} at x = {}", fc.order, fc.x),
            row,
            rhs,
        ));
    }
    boundary_rows(spec.left, spec.right, &t, k, m, len, sigma, &mut eq)?;

    // ---- inequalities --------------------------------------------------------------------------
    let mut ineq: Vec<IneqRow> = Vec::new();
    for (ci, c) in spec.constraints.iter().enumerate() {
        let a_x = c.x_min.unwrap_or(x0);
        let b_x = c.x_max.unwrap_or(xn);
        if !(a_x.is_finite() && b_x.is_finite()) || a_x > b_x {
            return Err(err_input(format!(
                "constraint {ci}: invalid region [{a_x}, {b_x}]"
            )));
        }
        let a = ((a_x - x0) / len).max(0.0);
        let b = ((b_x - x0) / len).min(1.0);
        let bound = match c.kind {
            ConstraintType::Positive => 0.0,
            ConstraintType::UpperBound | ConstraintType::LowerBound => {
                let p = c.parameter.ok_or_else(|| {
                    err_input(format!("constraint {ci} ({:?}) needs a bound", c.kind))
                })?;
                if !p.is_finite() {
                    return Err(err_input(format!(
                        "constraint {ci}: the bound is not finite"
                    )));
                }
                p / sigma
            }
            _ => 0.0,
        };
        if a >= b {
            return Err(err_input(format!(
                "constraint {ci}: the region [{a_x}, {b_x}] has no overlap of positive length with the data range [{x0}, {xn}]"
            )));
        }
        let rows = coefficient_rows(&t, k, m, c.kind, a, b, bound);
        for (row_index, row, rhs) in rows {
            ineq.push(IneqRow {
                constraint_index: ci,
                kind: c.kind,
                row_index,
                row,
                rhs,
            });
        }
    }

    // ---- objective --------------------------------------------------------------------------------
    let ones: Vec<f64>;
    let w: &[f64] = match spec.weights {
        Some(w) => w,
        None => {
            ones = vec![1.0; n];
            &ones
        }
    };
    let d = penalty_order(k);
    let lam_n = spec.lambda * len.powi(1 - 2 * d as i32);
    let rough = if spec.method == FittingMethod::LeastSquares {
        None
    } else {
        Some(roughness_matrix(&t, k, m))
    };
    let (h, g): (Array2<f64>, Array1<f64>) = match spec.method {
        FittingMethod::Interpolation => {
            let r = rough
                .as_ref()
                .map(|r| r * 2.0)
                .unwrap_or_else(|| Array2::zeros((m, m)));
            (r, Array1::zeros(m))
        }
        FittingMethod::LeastSquares | FittingMethod::Penalized => {
            let mut wa = amat.clone();
            for i in 0..n {
                for j in 0..m {
                    wa[[i, j]] *= w[i];
                }
            }
            let mut h = matmul_tn(&amat, &wa) * 2.0;
            if let (FittingMethod::Penalized, Some(r)) = (spec.method, rough.as_ref()) {
                h = h + r * (2.0 * lam_n);
            }
            let wy = Array1::from_iter((0..n).map(|i| w[i] * yn[i]));
            let g = matvec_t(&amat, &wy) * (-2.0);
            (h, g)
        }
    };

    // ---- solve ----------------------------------------------------------------------------------------
    let neq = eq.len();
    let mut eq_m = Array2::<f64>::zeros((neq, m));
    let mut eq_r = Array1::<f64>::zeros(neq);
    for (i, (_, row, rhs)) in eq.iter().enumerate() {
        for j in 0..m {
            eq_m[[i, j]] = row[j];
        }
        eq_r[i] = *rhs;
    }
    let nin = ineq.len();
    let mut in_m = Array2::<f64>::zeros((nin, m));
    let mut in_r = Array1::<f64>::zeros(nin);
    for (i, r) in ineq.iter().enumerate() {
        for j in 0..m {
            in_m[[i, j]] = r.row[j];
        }
        in_r[i] = r.rhs;
    }
    if spec.method == FittingMethod::Interpolation && m < n {
        return Err(err_infeasible(format!(
            "the spline space has only {m} coefficients for {n} interpolation conditions; \
             use more knots (KnotPlacement::Auto) or fewer data points"
        )));
    }
    let sol = match solve_qp(&QpProblem {
        h: &h,
        g: &g,
        eq: &eq_m,
        eq_rhs: &eq_r,
        ineq: &in_m,
        ineq_rhs: &in_r,
    }) {
        Ok(s) => s,
        Err(QpFailure::InconsistentEquality { row, residual }) => {
            let label = eq.get(row).map(|e| e.0.clone()).unwrap_or_default();
            let mut msg = format!(
                "the equality conditions contradict each other (violated by {residual:.3e} in normalised units at: {label})"
            );
            if spec.method == FittingMethod::Interpolation && n > m {
                msg.push_str("; there are more data points than coefficients");
            }
            return Err(err_infeasible(msg));
        }
        Err(QpFailure::InfeasibleInequality { row }) => {
            let r = ineq.get(row);
            let which = match r {
                Some(r) => format!(
                    "constraint {} ({:?}), coefficient condition {}",
                    r.constraint_index, r.kind, r.row_index
                ),
                None => "an inequality condition".to_string(),
            };
            let mut msg = format!(
                "no spline of degree {k} on this knot vector ({m} coefficients) satisfies all conditions: {which} cannot be met together with the data / equality conditions and the other constraints"
            );
            if spec.method == FittingMethod::Interpolation {
                if let Some(why) = explain_data_conflict(spec) {
                    msg = why;
                } else {
                    msg.push_str(
                        "; the coefficient conditions are sufficient but slightly conservative for degree >= 3, more knots enlarge the feasible set",
                    );
                }
            }
            return Err(err_infeasible(msg));
        }
        Err(QpFailure::NotUnique { reduced_dim }) => {
            return Err(InterpolateError::ComputationError(format!(
                "the constrained fit has no unique solution: the reduced Hessian of the objective is singular on the {reduced_dim} free coefficients ({m} coefficients for {n} data points). \
                 Use fewer interior knots, more data, or penalized fitting with lambda > 0"
            )));
        }
        Err(QpFailure::NoConvergence { iterations }) => {
            return Err(InterpolateError::ComputationError(format!(
                "the active-set solver did not converge after {iterations} iterations"
            )));
        }
        Err(QpFailure::Numerical(msg)) => {
            return Err(InterpolateError::ComputationError(format!(
                "the quadratic program could not be certified: {msg}"
            )));
        }
    };

    // ---- objective value in the units of the data ---------------------------------------------------
    let c = &sol.x;
    let s_at = matvec(&amat, c);
    let mut fit_term = 0.0;
    for i in 0..n {
        let r = s_at[i] - yn[i];
        fit_term += w[i] * r * r;
    }
    let rough_term = match rough.as_ref() {
        Some(r) => {
            let rc = matvec(r, c);
            c.iter().zip(rc.iter()).map(|(a, b)| a * b).sum::<f64>()
        }
        None => 0.0,
    };
    let objective = match spec.method {
        FittingMethod::LeastSquares => sigma * sigma * fit_term,
        FittingMethod::Penalized => sigma * sigma * (fit_term + lam_n * rough_term),
        FittingMethod::Interpolation => sigma * sigma * len.powi(1 - 2 * d as i32) * rough_term,
    };

    let active = sol
        .active
        .iter()
        .filter_map(|&(ri, mult)| {
            ineq.get(ri).map(|r| ActiveConstraint {
                constraint_index: r.constraint_index,
                constraint_type: r.kind,
                row_index: r.row_index,
                multiplier: mult,
            })
        })
        .collect();

    let mut knots: Vec<f64> = t.iter().map(|&v| x0 + len * v).collect();
    let tl = knots.len();
    for i in 0..=k {
        knots[i] = x0;
        knots[tl - 1 - i] = xn;
    }
    let coefficients: Vec<f64> = c.iter().map(|&v| v * sigma).collect();

    Ok(FitOutput {
        knots,
        coefficients,
        diagnostics: FitDiagnostics {
            objective,
            num_coefficients: m,
            num_equalities: sol.equality_rank,
            num_inequalities: nin,
            active,
            kkt_residual: sol.kkt_residual,
            iterations: sol.iterations,
        },
    })
}
