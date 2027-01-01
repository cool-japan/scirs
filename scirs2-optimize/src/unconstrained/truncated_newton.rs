//! Truncated Newton methods for large-scale optimization
//!
//! This module implements truncated Newton methods (also known as inexact Newton methods)
//! that use iterative methods like conjugate gradient to approximately solve the Newton system
//! without forming the full Hessian matrix. This makes them suitable for very large-scale problems.

use crate::error::OptimizeError;
use crate::unconstrained::descent::{
    forcing, masked, minimize_by_descent, norm, truncated_solve, Direction, DirectionModel,
    Outcome, Problem, Stopping,
};
use crate::unconstrained::trust_region::driver::{minimize_in_regions, Region, RegionModel};
use crate::unconstrained::{Bounds, OptimizeResult};
use scirs2_core::ndarray::{Array1, ArrayView1};
use std::collections::VecDeque;

/// Preconditioner types for truncated Newton methods
#[derive(Debug, Clone)]
pub enum Preconditioner {
    /// No preconditioning (identity matrix)
    None,
    /// Diagonal preconditioning using diagonal Hessian elements
    Diagonal,
    /// Limited-memory BFGS preconditioning
    LBFGS { memory: usize },
    /// User-provided preconditioning function
    Custom(fn(&Array1<f64>) -> Array1<f64>),
}

/// Options for truncated Newton methods
#[derive(Debug, Clone)]
pub struct TruncatedNewtonOptions {
    /// Maximum number of outer iterations
    pub max_iter: usize,
    /// Convergence tolerance for gradient norm
    pub tol: f64,
    /// Maximum number of CG iterations for solving Newton system
    pub max_cg_iter: usize,
    /// Tolerance for CG convergence (inexact Newton tolerance)
    pub cg_tol: f64,
    /// Adaptive CG tolerance based on gradient norm
    pub adaptive_cg_tol: bool,
    /// Preconditioner type
    pub preconditioner: Preconditioner,
    /// Trust region radius (if using trust region approach)
    pub trust_radius: Option<f64>,
    /// Use finite differences for Hessian-vector products
    pub finite_diff_hessian: bool,
    /// Finite difference step size for Hessian-vector products
    pub hessian_fd_eps: f64,
}

impl Default for TruncatedNewtonOptions {
    fn default() -> Self {
        Self {
            max_iter: 1000,
            tol: 1e-6,
            max_cg_iter: 100,
            cg_tol: 0.1,
            adaptive_cg_tol: true,
            preconditioner: Preconditioner::None,
            trust_radius: None,
            finite_diff_hessian: true,
            hessian_fd_eps: 1e-8,
        }
    }
}

/// Truncated Newton method state
struct TruncatedNewtonState {
    /// Limited memory for LBFGS preconditioning
    lbfgs_s: VecDeque<Array1<f64>>,
    lbfgs_y: VecDeque<Array1<f64>>,
    lbfgs_rho: VecDeque<f64>,
    /// Diagonal Hessian approximation for preconditioning
    diag_hessian: Option<Array1<f64>>,
}

impl TruncatedNewtonState {
    fn new() -> Self {
        Self {
            lbfgs_s: VecDeque::new(),
            lbfgs_y: VecDeque::new(),
            lbfgs_rho: VecDeque::new(),
            diag_hessian: None,
        }
    }

    /// Update LBFGS memory for preconditioning
    fn update_lbfgs(&mut self, s: Array1<f64>, y: Array1<f64>, memory: usize) {
        let rho = 1.0 / y.dot(&s);

        if rho.is_finite() && rho > 0.0 {
            self.lbfgs_s.push_back(s);
            self.lbfgs_y.push_back(y);
            self.lbfgs_rho.push_back(rho);

            while self.lbfgs_s.len() > memory {
                self.lbfgs_s.pop_front();
                self.lbfgs_y.pop_front();
                self.lbfgs_rho.pop_front();
            }
        }
    }

    /// Apply LBFGS preconditioning to a vector
    fn apply_lbfgs_preconditioner(&self, r: &Array1<f64>) -> Array1<f64> {
        if self.lbfgs_s.is_empty() {
            return r.clone();
        }

        let mut q = r.clone();
        let mut alpha = Vec::new();

        // First loop
        for i in (0..self.lbfgs_s.len()).rev() {
            let alpha_i = self.lbfgs_rho[i] * self.lbfgs_s[i].dot(&q);
            alpha.push(alpha_i);
            q = &q - alpha_i * &self.lbfgs_y[i];
        }

        // Scale by gamma (approximation to H0)
        let mut z = q;
        if let (Some(s_k), Some(y_k)) = (self.lbfgs_s.back(), self.lbfgs_y.back()) {
            let gamma = s_k.dot(y_k) / y_k.dot(y_k);
            if gamma.is_finite() && gamma > 0.0 {
                z = gamma * z;
            }
        }

        // Second loop
        alpha.reverse();
        for (i, alpha_i) in alpha.iter().enumerate().take(self.lbfgs_s.len()) {
            let beta = self.lbfgs_rho[i] * self.lbfgs_y[i].dot(&z);
            z = &z + (alpha_i - beta) * &self.lbfgs_s[i];
        }

        z
    }
}

impl TruncatedNewtonState {
    fn precondition(&self, preconditioner: &Preconditioner, r: &Array1<f64>) -> Array1<f64> {
        match (preconditioner, &self.diag_hessian) {
            (Preconditioner::Diagonal, Some(diagonal)) => r / diagonal,
            (Preconditioner::None | Preconditioner::Diagonal, _) => r.clone(),
            (Preconditioner::LBFGS { .. }, _) => self.apply_lbfgs_preconditioner(r),
            (Preconditioner::Custom(function), _) => function(r),
        }
    }

    /// The diagonal of the Hessian; where it is not positive, it is of no use here
    fn set_diagonal(
        &mut self,
        problem: &mut Problem<'_>,
        at: &Array1<f64>,
        f: f64,
        g: &Array1<f64>,
    ) -> Result<(), OptimizeError> {
        let mut diagonal = Array1::ones(at.len());
        for i in 0..at.len() {
            let (lower, upper) = problem.limits(i);
            if lower >= upper {
                continue;
            }
            let mut unit = Array1::zeros(at.len());
            unit[i] = 1.0;
            diagonal[i] = problem.hessian_times(at, f, g, &unit)?[i];
        }
        let largest = diagonal.iter().fold(0.0, |m: f64, v| m.max(v.abs()));
        self.diag_hessian = (largest > 0.0)
            .then(|| diagonal.mapv(|v: f64| if v > 1e-10 * largest { v } else { largest }));
        Ok(())
    }
}

/// Newton's equations, solved with products of the Hessian and a vector only
struct ProductModel {
    options: TruncatedNewtonOptions,
    state: TruncatedNewtonState,
    point: Option<(Array1<f64>, f64, Array1<f64>)>,
}

impl ProductModel {
    fn new(options: TruncatedNewtonOptions) -> Self {
        ProductModel {
            options,
            state: TruncatedNewtonState::new(),
            point: None,
        }
    }

    fn tolerance(&self, g: &Array1<f64>) -> f64 {
        let fixed = self.options.cg_tol * norm(g);
        if self.options.adaptive_cg_tol {
            fixed.min(forcing(g))
        } else {
            fixed
        }
    }

    fn solve(
        &self,
        problem: &mut Problem<'_>,
        at: (&Array1<f64>, f64, &Array1<f64>),
        g: &Array1<f64>,
        free: &[bool],
    ) -> Result<Array1<f64>, OptimizeError> {
        let (x, f, g_all) = at;
        truncated_solve(
            g,
            self.tolerance(g),
            self.options.max_cg_iter.max(1),
            |v| Ok(masked(&problem.hessian_times(x, f, g_all, v)?, free)),
            |r| {
                masked(
                    &self.state.precondition(&self.options.preconditioner, r),
                    free,
                )
            },
        )
    }

    fn remember(&mut self, s: &Array1<f64>, y: &Array1<f64>) {
        if let Preconditioner::LBFGS { memory } = self.options.preconditioner {
            self.state.update_lbfgs(s.clone(), y.clone(), memory);
        }
    }
}

impl DirectionModel for ProductModel {
    fn direction(
        &mut self,
        problem: &mut Problem<'_>,
        x: &Array1<f64>,
        f: f64,
        g: &Array1<f64>,
        free: &[bool],
    ) -> Result<Direction, OptimizeError> {
        // Differences of the masked gradient are masked again afterwards, but a one-sided
        // difference needs the whole of it.
        let g_all = problem.gradient(x, f)?;
        if matches!(self.options.preconditioner, Preconditioner::Diagonal) {
            self.state.set_diagonal(problem, x, f, &g_all)?;
        }
        let d = self.solve(problem, (x, f, &g_all), g, free)?;
        Ok(Direction { d, scaled: true })
    }

    fn update(&mut self, s: &Array1<f64>, y: &Array1<f64>) {
        self.remember(s, y);
    }

    fn reset(&mut self) {
        self.state = TruncatedNewtonState::new();
    }
}

impl RegionModel for ProductModel {
    fn set_point(
        &mut self,
        problem: &mut Problem<'_>,
        x: &Array1<f64>,
        f: f64,
        g: &Array1<f64>,
    ) -> Result<(), OptimizeError> {
        if let Some((x_old, _, g_old)) = &self.point {
            let (s, y) = (x - x_old, g - g_old);
            self.remember(&s, &y);
        }
        if matches!(self.options.preconditioner, Preconditioner::Diagonal) {
            self.state.set_diagonal(problem, x, f, g)?;
        }
        self.point = Some((x.clone(), f, g.clone()));
        Ok(())
    }

    fn times(
        &mut self,
        problem: &mut Problem<'_>,
        v: &Array1<f64>,
    ) -> Result<Array1<f64>, OptimizeError> {
        match &self.point {
            Some((x, f, g)) => problem.hessian_times(x, *f, g, v),
            None => Err(OptimizeError::ComputationError(
                "The model has no point yet".to_string(),
            )),
        }
    }

    fn minimize(
        &mut self,
        problem: &mut Problem<'_>,
        g: &Array1<f64>,
        free: &[bool],
        radius: f64,
    ) -> Result<(Array1<f64>, bool), OptimizeError> {
        let Some((x, f, g_all)) = &self.point else {
            return Ok((masked(&-g, free), false));
        };
        if !matches!(self.options.preconditioner, Preconditioner::None) {
            let d = self.solve(problem, (x, *f, g_all), g, free)?;
            if norm(&d) < radius && g.dot(&d) < 0.0 {
                return Ok((d, false));
            }
        }
        // Conjugate gradients up to the boundary (Steihaug, SIAM J. Numer. Anal. 20, 1983)
        let to_boundary = |s: &Array1<f64>, p: &Array1<f64>| {
            let (a, b) = (p.dot(p), s.dot(p));
            let c = f64::min(s.dot(s) - radius * radius, 0.0);
            s + &(p * (((b * b - a * c).sqrt() - b) / a))
        };
        let tolerance = self.tolerance(g);
        let mut s = Array1::zeros(g.len());
        let mut r = -g;
        let mut p = r.clone();
        let mut rr = r.dot(&r);
        for _ in 0..self.options.max_cg_iter.max(1) {
            let hp = masked(&problem.hessian_times(x, *f, g_all, &p)?, free);
            let curvature = p.dot(&hp);
            if !(curvature > 0.0) {
                return Ok((to_boundary(&s, &p), true));
            }
            let alpha = rr / curvature;
            let next = &s + &(&p * alpha);
            if !(norm(&next) < radius) {
                return Ok((to_boundary(&s, &p), true));
            }
            s = next;
            r.scaled_add(-alpha, &hp);
            let rr_next = r.dot(&r);
            if rr_next.sqrt() <= tolerance {
                break;
            }
            p = &r + &(&p * (rr_next / rr));
            rr = rr_next;
        }
        Ok((s, false))
    }
}

fn stopping(options: &TruncatedNewtonOptions) -> Stopping {
    Stopping {
        gtol: options.tol,
        ftol: 1e-14,
        xtol: 1e-14,
        max_iter: options.max_iter,
        max_fev: None,
    }
}

fn finish(outcome: Outcome, nfev: usize) -> OptimizeResult<f64> {
    let f = outcome.f;
    outcome.into_result(f, nfev)
}

/// Minimize a function using the truncated Newton method
///
/// Each direction is an approximate solution of Newton's equations by conjugate gradients, for
/// which only products of the Hessian and a vector are needed.
#[allow(dead_code)]
pub fn minimize_truncated_newton<F, G>(
    fun: F,
    grad: Option<G>,
    x0: Array1<f64>,
    options: Option<TruncatedNewtonOptions>,
) -> Result<OptimizeResult<f64>, OptimizeError>
where
    F: FnMut(&ArrayView1<f64>) -> f64,
    G: Fn(&ArrayView1<f64>) -> Array1<f64>,
{
    let options = options.unwrap_or_default();
    let limits = stopping(&options);
    truncated_newton_in_box(fun, grad, x0, options, limits, None)
}

pub(crate) fn truncated_newton_in_box<F, G>(
    mut fun: F,
    grad: Option<G>,
    x0: Array1<f64>,
    options: TruncatedNewtonOptions,
    limits: Stopping,
    bounds: Option<&Bounds>,
) -> Result<OptimizeResult<f64>, OptimizeError>
where
    F: FnMut(&ArrayView1<f64>) -> f64,
    G: Fn(&ArrayView1<f64>) -> Array1<f64>,
{
    let gradient = grad
        .as_ref()
        .map(|g| g as &dyn Fn(&ArrayView1<f64>) -> Array1<f64>);
    let mut problem = Problem::new(&mut fun, gradient, None, bounds, options.hessian_fd_eps);
    let mut model = ProductModel::new(options);
    let outcome = minimize_by_descent(&mut problem, x0, &limits, None, None, &mut model)?;
    Ok(finish(outcome, problem.nfev))
}

/// Trust region variant of truncated Newton method
#[allow(dead_code)]
pub fn minimize_trust_region_newton<F, G>(
    fun: F,
    grad: Option<G>,
    x0: Array1<f64>,
    options: Option<TruncatedNewtonOptions>,
) -> Result<OptimizeResult<f64>, OptimizeError>
where
    F: FnMut(&ArrayView1<f64>) -> f64,
    G: Fn(&ArrayView1<f64>) -> Array1<f64>,
{
    let options = options.unwrap_or_default();
    let limits = stopping(&options);
    trust_region_newton_in_box(fun, grad, x0, options, limits, None)
}

pub(crate) fn trust_region_newton_in_box<F, G>(
    mut fun: F,
    grad: Option<G>,
    x0: Array1<f64>,
    options: TruncatedNewtonOptions,
    limits: Stopping,
    bounds: Option<&Bounds>,
) -> Result<OptimizeResult<f64>, OptimizeError>
where
    F: FnMut(&ArrayView1<f64>) -> f64,
    G: Fn(&ArrayView1<f64>) -> Array1<f64>,
{
    let gradient = grad
        .as_ref()
        .map(|g| g as &dyn Fn(&ArrayView1<f64>) -> Array1<f64>);
    let mut problem = Problem::new(&mut fun, gradient, None, bounds, options.hessian_fd_eps);
    let region = Region {
        initial: options.trust_radius.unwrap_or(1.0),
        max: 1e6,
        min: 1e-14,
        accept: 1e-4,
        shrink_below: 0.25,
        grow_above: 0.75,
        shrink: 0.25,
        grow: 2.0,
    };
    let mut model = ProductModel::new(options);
    let (outcome, _) = minimize_in_regions(&mut problem, x0, &limits, &region, &mut model)?;
    Ok(finish(outcome, problem.nfev))
}

#[cfg(test)]
mod tests {
    use super::*;
    use approx::assert_abs_diff_eq;
    use scirs2_core::ndarray::array;

    #[test]
    fn test_truncated_newton_quadratic() {
        // Test on simple quadratic function: f(x,y) = x^2 + y^2
        let fun = |x: &ArrayView1<f64>| x[0].powi(2) + x[1].powi(2);
        let grad = |x: &ArrayView1<f64>| array![2.0 * x[0], 2.0 * x[1]];

        let x0 = array![1.0, 1.0];
        let options = TruncatedNewtonOptions {
            max_iter: 100,
            tol: 1e-8,
            ..Default::default()
        };

        let result = minimize_truncated_newton(fun, Some(grad), x0, Some(options))
            .expect("Operation failed");

        assert!(result.success);
        assert_abs_diff_eq!(result.x[0], 0.0, epsilon = 1e-6);
        assert_abs_diff_eq!(result.x[1], 0.0, epsilon = 1e-6);
        assert!(result.fun < 1e-10);
    }

    #[test]
    fn test_truncated_newton_rosenbrock() {
        // Test on Rosenbrock function
        let rosenbrock = |x: &ArrayView1<f64>| {
            let a = 1.0;
            let b = 100.0;
            (a - x[0]).powi(2) + b * (x[1] - x[0].powi(2)).powi(2)
        };

        let rosenbrock_grad = |x: &ArrayView1<f64>| {
            let a = 1.0;
            let b = 100.0;
            array![
                -2.0 * (a - x[0]) - 4.0 * b * x[0] * (x[1] - x[0].powi(2)),
                2.0 * b * (x[1] - x[0].powi(2))
            ]
        };

        let x0 = array![0.0, 0.0];
        let options = TruncatedNewtonOptions {
            max_iter: 200,
            tol: 1e-6,
            max_cg_iter: 50,
            ..Default::default()
        };

        let result =
            minimize_truncated_newton(rosenbrock, Some(rosenbrock_grad), x0, Some(options))
                .expect("Operation failed");

        // For Rosenbrock function, just check that we made some progress
        assert!(result.fun < 1.0); // Should reduce function value significantly
    }

    #[test]
    fn test_truncated_newton_with_diagonal_preconditioning() {
        let fun = |x: &ArrayView1<f64>| x[0].powi(2) + 100.0 * x[1].powi(2);
        let grad = |x: &ArrayView1<f64>| array![2.0 * x[0], 200.0 * x[1]];

        let x0 = array![1.0, 1.0];
        let options = TruncatedNewtonOptions {
            max_iter: 100,
            tol: 1e-8,
            preconditioner: Preconditioner::Diagonal,
            ..Default::default()
        };

        let result = minimize_truncated_newton(fun, Some(grad), x0, Some(options))
            .expect("Operation failed");

        // Just check that we made progress toward the minimum
        assert!(result.fun < 50.0); // Should reduce function value from 101.0
    }

    #[test]
    fn test_truncated_newton_with_lbfgs_preconditioning() {
        let fun = |x: &ArrayView1<f64>| x[0].powi(2) + x[1].powi(2);
        let grad = |x: &ArrayView1<f64>| array![2.0 * x[0], 2.0 * x[1]];

        let x0 = array![2.0, 2.0];
        let options = TruncatedNewtonOptions {
            max_iter: 100,
            tol: 1e-8,
            preconditioner: Preconditioner::LBFGS { memory: 5 },
            ..Default::default()
        };

        let result = minimize_truncated_newton(fun, Some(grad), x0, Some(options))
            .expect("Operation failed");

        assert!(result.success);
        assert_abs_diff_eq!(result.x[0], 0.0, epsilon = 1e-6);
        assert_abs_diff_eq!(result.x[1], 0.0, epsilon = 1e-6);
    }

    #[test]
    fn test_trust_region_newton() {
        let fun = |x: &ArrayView1<f64>| x[0].powi(2) + x[1].powi(2);
        let grad = |x: &ArrayView1<f64>| array![2.0 * x[0], 2.0 * x[1]];

        let x0 = array![1.0, 1.0];
        let options = TruncatedNewtonOptions {
            max_iter: 100,
            tol: 1e-8,
            trust_radius: Some(0.5),
            ..Default::default()
        };

        let result = minimize_trust_region_newton(fun, Some(grad), x0, Some(options))
            .expect("Operation failed");

        assert!(result.success);
        assert_abs_diff_eq!(result.x[0], 0.0, epsilon = 1e-6);
        assert_abs_diff_eq!(result.x[1], 0.0, epsilon = 1e-6);
    }
}
