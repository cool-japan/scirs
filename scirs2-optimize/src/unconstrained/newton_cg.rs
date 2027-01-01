//! Newton-CG (Inexact Newton method with CG inner solver) for unconstrained optimization
//!
//! This module implements the Newton-CG method, which solves the Newton equation
//! `H * p = -g` inexactly using the Conjugate Gradient (CG) method. This avoids
//! forming the full Hessian by instead using Hessian-vector products (HVPs),
//! which can be computed efficiently via finite differences or automatic differentiation.
//!
//! ## References
//!
//! - Nocedal & Wright, "Numerical Optimization", 2nd ed., §7.1 (inexact Newton methods)
//! - Nash, "A survey of truncated-Newton methods", 2000
//! - Steihaug, "The conjugate gradient method and trust regions in large scale optimization", 1983

use crate::error::OptimizeError;
use crate::unconstrained::descent::{
    forcing, masked, minimize_by_descent, norm, shifted_newton_direction, truncated_solve,
    Direction, DirectionModel, Outcome, Problem, Search, Stopping,
};
use crate::unconstrained::result::OptimizeResult;
use crate::unconstrained::Bounds;
use scirs2_core::ndarray::{Array1, ArrayView1};

// ─── Traits ──────────────────────────────────────────────────────────────────

/// Trait for Hessian-vector product oracles.
///
/// Implementors provide the product `H(x) * v` for a given point `x` and
/// direction vector `v`, without ever materialising the full Hessian matrix.
pub trait HVPFunction: Send + Sync {
    /// Compute the Hessian-vector product `H(x) * v`.
    ///
    /// # Arguments
    /// * `x` – current iterate (length `n`)
    /// * `v` – direction vector (length `n`)
    ///
    /// # Returns
    /// `H(x) * v` as a `Vec<f64>` of length `n`.
    fn hvp(&self, x: &[f64], v: &[f64]) -> Result<Vec<f64>, OptimizeError>;
}

// ─── Finite-difference HVP ───────────────────────────────────────────────────

/// Finite-difference Hessian-vector product approximation.
///
/// Uses the second-order central difference formula:
/// ```text
/// H(x) * v ≈ (∇f(x + ε v) - ∇f(x - ε v)) / (2 ε)
/// ```
/// which requires two gradient evaluations per HVP call and has error O(ε²).
pub struct FiniteDiffHVP<F>
where
    F: Fn(&ArrayView1<f64>) -> f64 + Send + Sync,
{
    /// Objective function
    pub fun: F,
    /// Finite-difference step size (default: √(machine epsilon) ≈ 1.49e-8)
    pub step: f64,
}

impl<F> FiniteDiffHVP<F>
where
    F: Fn(&ArrayView1<f64>) -> f64 + Send + Sync,
{
    /// Create a new finite-difference HVP oracle.
    pub fn new(fun: F, step: f64) -> Self {
        Self { fun, step }
    }

    /// Create with the default step size `sqrt(eps_mach)`.
    pub fn with_default_step(fun: F) -> Self {
        Self {
            fun,
            step: f64::EPSILON.sqrt(),
        }
    }
}

impl<F> HVPFunction for FiniteDiffHVP<F>
where
    F: Fn(&ArrayView1<f64>) -> f64 + Send + Sync,
{
    fn hvp(&self, x: &[f64], v: &[f64]) -> Result<Vec<f64>, OptimizeError> {
        let n = x.len();
        if v.len() != n {
            return Err(OptimizeError::ValueError(
                "x and v must have the same length".to_string(),
            ));
        }

        // Normalise v to get a unit direction; scale result back afterwards.
        let v_norm = v.iter().map(|vi| vi * vi).sum::<f64>().sqrt();
        if v_norm < 1e-300 {
            return Ok(vec![0.0; n]);
        }

        // ε proportional to ‖x‖ for scale-invariance.
        // The outer perturbation must be large enough so that the amplification
        // of inner-gradient rounding errors (≈ eps_mach / (2·eps)) stays below
        // the desired HVP tolerance. Using eps_mach^{1/3} (≈ 6e-6) introduces
        // rounding-dominated errors of O(eps_mach / eps) ≈ 7e-4 for x≈1.
        // A value of 1e-3·‖x‖ gives truncation error O(eps²) ≈ 1e-6 for smooth f
        // while keeping rounding amplification at O(eps_mach / (1e-3)) ≈ 2e-13.
        let x_norm = x.iter().map(|xi| xi * xi).sum::<f64>().sqrt().max(1.0);
        let outer_step = 1e-3; // large enough to avoid rounding amplification
        let eps = outer_step * x_norm;

        let mut x_plus = Array1::from(x.to_vec());
        let mut x_minus = Array1::from(x.to_vec());
        for i in 0..n {
            x_plus[i] += eps * v[i] / v_norm;
            x_minus[i] -= eps * v[i] / v_norm;
        }

        // Compute directional gradient via finite differences on f
        // H v ≈ (g(x + ε v̂) - g(x - ε v̂)) / (2ε)  ← uses gradient differences
        // But here we do it directly on f via the second-order central diff:
        // (d²f/dα²)|_{α=0} in direction v̂ ≈ (f(x+εv̂) - 2f(x) + f(x-εv̂)) / ε²
        // We can recover H v by evaluating directional 2nd derivative but that
        // only gives a scalar. For the full HVP we use the gradient-difference formula.

        // Gradient at x + ε v̂
        let grad_plus = finite_diff_grad_internal(&self.fun, &x_plus.view(), self.step)?;
        // Gradient at x - ε v̂
        let grad_minus = finite_diff_grad_internal(&self.fun, &x_minus.view(), self.step)?;

        let hvp: Vec<f64> = grad_plus
            .iter()
            .zip(grad_minus.iter())
            .map(|(gp, gm)| v_norm * (gp - gm) / (2.0 * eps))
            .collect();

        Ok(hvp)
    }
}

/// Internal gradient computation using central differences.
fn finite_diff_grad_internal<F>(
    fun: &F,
    x: &ArrayView1<f64>,
    step: f64,
) -> Result<Vec<f64>, OptimizeError>
where
    F: Fn(&ArrayView1<f64>) -> f64,
{
    let n = x.len();
    let mut grad = vec![0.0; n];
    let mut x_tmp = x.to_owned();

    for i in 0..n {
        let h = step * (1.0 + x[i].abs());
        let orig = x_tmp[i];

        x_tmp[i] = orig + h;
        let fp = fun(&x_tmp.view());
        x_tmp[i] = orig - h;
        let fm = fun(&x_tmp.view());
        x_tmp[i] = orig;

        if !fp.is_finite() || !fm.is_finite() {
            return Err(OptimizeError::ComputationError(
                "Non-finite function value in HVP gradient computation".to_string(),
            ));
        }
        grad[i] = (fp - fm) / (2.0 * h);
    }

    Ok(grad)
}

// ─── Truncated Conjugate Gradient ────────────────────────────────────────────

/// Options for the Truncated CG solver used inside Newton-CG.
#[derive(Debug, Clone)]
pub struct TruncatedCGOptions {
    /// Forcing term η for the relative residual stopping criterion:
    /// stop when ‖r‖ ≤ η ‖g‖. Typical values: 1e-4 … 0.5.
    pub eta: f64,
    /// Maximum number of CG iterations (default: n, the problem dimension)
    pub max_iter: Option<usize>,
    /// Minimum step-length threshold; terminate if ‖p‖ < threshold (stagnation guard)
    pub min_step_norm: f64,
    /// Whether to use Steihaug's trust-region CG termination (negative curvature detection)
    pub use_negative_curvature_detection: bool,
    /// Trust-region radius (only meaningful when `use_negative_curvature_detection = true`)
    pub trust_radius: f64,
}

impl Default for TruncatedCGOptions {
    fn default() -> Self {
        Self {
            // eta = 0.5 stops CG after 1 iteration for well-scaled problems because
            // the relative residual tolerance (eta * ‖g‖) is met immediately.
            // Using eta = 0.1 allows CG to reach the exact Newton direction in the
            // typical case where n ≤ 10, and still terminates early for large systems.
            eta: 0.1,
            max_iter: None,
            min_step_norm: 1e-12,
            use_negative_curvature_detection: true,
            trust_radius: 1e10,
        }
    }
}

/// Result from `TruncatedCG::solve`.
#[derive(Debug, Clone)]
pub struct TruncatedCGResult {
    /// The Newton step direction (solution to H p = -g)
    pub step: Array1<f64>,
    /// Final residual norm
    pub residual_norm: f64,
    /// Number of HVP matrix-vector products performed
    pub num_hvp: usize,
    /// Whether CG converged to requested tolerance
    pub converged: bool,
    /// Whether negative curvature was encountered
    pub hit_negative_curvature: bool,
}

/// Truncated Conjugate Gradient solver for the Newton equation `H p = -g`.
///
/// Implements Steihaug's algorithm (Algorithm 7.2 in Nocedal & Wright) which
/// additionally monitors for negative curvature and trust-region boundary hits.
pub struct TruncatedCG {
    /// Configuration
    pub options: TruncatedCGOptions,
}

impl TruncatedCG {
    /// Create with given options.
    pub fn new(options: TruncatedCGOptions) -> Self {
        Self { options }
    }

    /// Create with defaults.
    pub fn default_solver() -> Self {
        Self {
            options: TruncatedCGOptions::default(),
        }
    }

    /// Solve `H p = -g` approximately using CG.
    ///
    /// The HVP oracle `hvp_fn` provides `H * v` without materialising `H`.
    ///
    /// # Arguments
    /// * `x`      – current iterate (needed by the HVP oracle)
    /// * `g`      – gradient at `x`
    /// * `hvp_fn` – HVP oracle
    pub fn solve<H: HVPFunction>(
        &self,
        x: &[f64],
        g: &[f64],
        hvp_fn: &H,
    ) -> Result<TruncatedCGResult, OptimizeError> {
        let n = g.len();
        let max_iter = self.options.max_iter.unwrap_or(n.max(1));
        let g_norm = g.iter().map(|gi| gi * gi).sum::<f64>().sqrt();

        // Trivial case
        if g_norm < 1e-300 {
            return Ok(TruncatedCGResult {
                step: Array1::zeros(n),
                residual_norm: 0.0,
                num_hvp: 0,
                converged: true,
                hit_negative_curvature: false,
            });
        }

        let tol = self.options.eta * g_norm;
        let delta = self.options.trust_radius;

        // Initialise: p = 0, r = -g (residual of H p + g = 0), d = r
        let mut p = vec![0.0f64; n];
        let mut r: Vec<f64> = g.iter().map(|gi| -gi).collect();
        let mut d = r.clone(); // search direction = residual (steepest descent)

        let mut r_dot_r: f64 = r.iter().map(|ri| ri * ri).sum();
        let mut num_hvp = 0;
        let mut hit_neg_curv = false;

        for _ in 0..max_iter {
            // Compute H * d
            let hd = hvp_fn.hvp(x, &d)?;
            num_hvp += 1;

            // Curvature: d^T H d
            let d_hd: f64 = d.iter().zip(hd.iter()).map(|(di, hdi)| di * hdi).sum();

            if self.options.use_negative_curvature_detection && d_hd <= 0.0 {
                // Negative or zero curvature – return along d towards trust boundary
                hit_neg_curv = true;
                if delta < 1e10 {
                    // Step to trust-region boundary in direction d
                    let d_norm_sq: f64 = d.iter().map(|di| di * di).sum();
                    let p_dot_d: f64 = p.iter().zip(d.iter()).map(|(pi, di)| pi * di).sum();
                    let p_norm_sq: f64 = p.iter().map(|pi| pi * pi).sum();
                    // solve ‖p + τ d‖ = δ for τ ≥ 0
                    let disc = p_dot_d * p_dot_d + d_norm_sq * (delta * delta - p_norm_sq);
                    let tau = if disc >= 0.0 {
                        (-p_dot_d + disc.sqrt()) / d_norm_sq.max(1e-300)
                    } else {
                        0.0
                    };
                    for i in 0..n {
                        p[i] += tau * d[i];
                    }
                }
                break;
            }

            let alpha = r_dot_r / d_hd.max(1e-300);

            // Tentative new iterate
            let p_new: Vec<f64> = p
                .iter()
                .zip(d.iter())
                .map(|(pi, di)| pi + alpha * di)
                .collect();

            // Trust-region boundary check
            let p_new_norm_sq: f64 = p_new.iter().map(|pi| pi * pi).sum();
            if self.options.use_negative_curvature_detection && p_new_norm_sq >= delta * delta {
                // Step to trust boundary
                let d_norm_sq: f64 = d.iter().map(|di| di * di).sum();
                let p_dot_d: f64 = p.iter().zip(d.iter()).map(|(pi, di)| pi * di).sum();
                let p_norm_sq: f64 = p.iter().map(|pi| pi * pi).sum();
                let disc = p_dot_d * p_dot_d + d_norm_sq * (delta * delta - p_norm_sq);
                let tau = if disc >= 0.0 {
                    (-p_dot_d + disc.sqrt()) / d_norm_sq.max(1e-300)
                } else {
                    0.0
                };
                for i in 0..n {
                    p[i] += tau * d[i];
                }
                break;
            }

            p = p_new;

            // Update residual: r_new = r - alpha * H d
            let mut r_new = vec![0.0f64; n];
            for i in 0..n {
                r_new[i] = r[i] - alpha * hd[i];
            }

            let r_new_dot_r_new: f64 = r_new.iter().map(|ri| ri * ri).sum();
            let r_norm = r_new_dot_r_new.sqrt();

            if r_norm <= tol {
                r = r_new;
                r_dot_r = r_new_dot_r_new;
                break;
            }

            let beta = r_new_dot_r_new / r_dot_r.max(1e-300);
            for i in 0..n {
                d[i] = r_new[i] + beta * d[i];
            }
            r = r_new;
            r_dot_r = r_new_dot_r_new;
        }

        let residual_norm = r.iter().map(|ri| ri * ri).sum::<f64>().sqrt();
        let converged = residual_norm <= tol || !hit_neg_curv;

        Ok(TruncatedCGResult {
            step: Array1::from(p),
            residual_norm,
            num_hvp,
            converged,
            hit_negative_curvature: hit_neg_curv,
        })
    }
}

// ─── NewtonCG convergence result ─────────────────────────────────────────────

/// Convergence result returned by `NewtonCG::minimize`.
#[derive(Debug, Clone)]
pub struct NewtonCGResult {
    /// Solution vector
    pub x: Array1<f64>,
    /// Objective function value at solution
    pub f_val: f64,
    /// Gradient at solution
    pub gradient: Array1<f64>,
    /// Gradient norm at each outer iteration (convergence history)
    pub grad_norm_history: Vec<f64>,
    /// Number of outer Newton iterations
    pub n_iter: usize,
    /// Total number of function evaluations
    pub n_fev: usize,
    /// Total number of HVP evaluations
    pub n_hvp: usize,
    /// Whether the method converged
    pub converged: bool,
    /// Termination message
    pub message: String,
}

// ─── NewtonCG struct ─────────────────────────────────────────────────────────

/// Options for the Newton-CG solver.
#[derive(Debug, Clone)]
pub struct NewtonCGOptions {
    /// Gradient tolerance for convergence (outer loop)
    pub gtol: f64,
    /// Function value tolerance for convergence (outer loop)
    pub ftol: f64,
    /// Maximum number of outer Newton iterations
    pub max_iter: usize,
    /// Finite-difference step size for gradient/HVP computation
    pub eps: f64,
    /// Options forwarded to the inner Truncated CG solver
    pub cg_options: TruncatedCGOptions,
    /// Without effect: every step is searched, since a full step need not lead downhill
    pub use_line_search: bool,
    /// Line-search Armijo sufficient-decrease constant
    pub c1: f64,
    /// Without effect: the search interpolates instead of shrinking by a fixed factor
    pub backtrack_rho: f64,
    /// Box bounds (optional)
    pub bounds: Option<Bounds>,
}

impl Default for NewtonCGOptions {
    fn default() -> Self {
        Self {
            gtol: 1e-5,
            ftol: 1e-8,
            max_iter: 200,
            eps: f64::EPSILON.sqrt(),
            cg_options: TruncatedCGOptions::default(),
            use_line_search: true,
            c1: 1e-4,
            backtrack_rho: 0.5,
            bounds: None,
        }
    }
}

/// Inexact Newton method with Conjugate Gradient inner solver.
///
/// At each outer iteration the Newton equation
/// ```text
/// H(xₖ) pₖ = -∇f(xₖ)
/// ```
/// is solved approximately by the Truncated CG method. The resulting step is
/// then accepted or rejected via a backtracking line search.
pub struct NewtonCG {
    /// Configuration
    pub options: NewtonCGOptions,
}

impl NewtonCG {
    /// Create with given options.
    pub fn new(options: NewtonCGOptions) -> Self {
        Self { options }
    }

    /// Create with defaults.
    pub fn default_solver() -> Self {
        Self {
            options: NewtonCGOptions::default(),
        }
    }

    /// Minimise a function using the Newton-CG method.
    ///
    /// # Arguments
    /// * `fun`    – objective function `f: ℝⁿ → ℝ`
    /// * `x0`     – initial iterate
    /// * `hvp_fn` – HVP oracle (can be a `FiniteDiffHVP`)
    pub fn minimize<F, H>(
        &self,
        mut fun: F,
        x0: &[f64],
        hvp_fn: &H,
    ) -> Result<NewtonCGResult, OptimizeError>
    where
        F: FnMut(&ArrayView1<f64>) -> f64,
        H: HVPFunction,
    {
        self.run(&mut fun, x0, Some(hvp_fn))
    }

    /// Without an oracle the products come from differences that respect the bounds.
    fn run<H: HVPFunction>(
        &self,
        fun: &mut dyn FnMut(&ArrayView1<f64>) -> f64,
        x0: &[f64],
        hvp_fn: Option<&H>,
    ) -> Result<NewtonCGResult, OptimizeError> {
        let opts = &self.options;
        let mut problem = Problem::new(fun, None, None, opts.bounds.as_ref(), opts.eps);
        let mut model = InexactNewton {
            options: opts,
            hvp_fn,
            grad_norms: Vec::new(),
            n_hvp: 0,
        };
        let outcome = minimize_by_descent(
            &mut problem,
            Array1::from(x0.to_vec()),
            &stopping(opts.gtol, opts.ftol, opts.max_iter),
            None,
            None,
            &mut model,
        )?;
        let (grad_norms, n_hvp) = (model.grad_norms, model.n_hvp);
        Ok(NewtonCGResult::new(outcome, &problem, grad_norms, n_hvp))
    }
}

fn stopping(gtol: f64, ftol: f64, max_iter: usize) -> Stopping {
    Stopping {
        gtol,
        ftol,
        xtol: 1e-8,
        max_iter,
        max_fev: None,
    }
}

impl NewtonCGResult {
    fn new(
        outcome: Outcome,
        problem: &Problem<'_>,
        mut grad_norm_history: Vec<f64>,
        n_hvp: usize,
    ) -> Self {
        let free = problem.free(&outcome.x, &outcome.g);
        grad_norm_history.push(norm(&masked(&outcome.g, &free)));
        NewtonCGResult {
            x: outcome.x,
            f_val: outcome.f,
            gradient: outcome.g,
            grad_norm_history,
            n_iter: outcome.nit,
            n_fev: problem.nfev,
            n_hvp,
            converged: outcome.success,
            message: outcome.message,
        }
    }
}

/// The step of the truncated conjugate gradients as a direction
struct InexactNewton<'a, H> {
    options: &'a NewtonCGOptions,
    hvp_fn: Option<&'a H>,
    grad_norms: Vec<f64>,
    n_hvp: usize,
}

/// The part of the Hessian that belongs to the free variables
struct FreePart<A> {
    free: Vec<bool>,
    apply: A,
}

impl<A> FreePart<A>
where
    A: FnMut(&[f64]) -> Result<Vec<f64>, OptimizeError>,
{
    fn times(&mut self, v: &Array1<f64>) -> Result<Array1<f64>, OptimizeError> {
        Ok(masked(
            &Array1::from((self.apply)(&v.to_vec())?),
            &self.free,
        ))
    }
}

impl<H: HVPFunction> DirectionModel for InexactNewton<'_, H> {
    fn direction(
        &mut self,
        problem: &mut Problem<'_>,
        x: &Array1<f64>,
        f: f64,
        g: &Array1<f64>,
        free: &[bool],
    ) -> Result<Direction, OptimizeError> {
        self.grad_norms.push(norm(g));
        let cg = &self.options.cg_options;
        let at = x.to_vec();
        let g_all = if self.hvp_fn.is_none() {
            problem.gradient(x, f)?
        } else {
            g.clone()
        };
        let hvp_fn = self.hvp_fn;
        let n_hvp = &mut self.n_hvp;
        let mut part = FreePart {
            free: free.to_vec(),
            apply: |v: &[f64]| {
                *n_hvp += 1;
                match hvp_fn {
                    Some(oracle) => oracle.hvp(&at, v),
                    None => problem
                        .hessian_times(x, f, &g_all, &Array1::from(v.to_vec()))
                        .map(|hv| hv.to_vec()),
                }
            },
        };
        // With a fixed relative accuracy the convergence would remain linear.
        let tolerance = (cg.eta * norm(g)).min(forcing(g));
        let mut d = truncated_solve(
            g,
            tolerance,
            cg.max_iter.unwrap_or(2 * g.len()).max(1),
            |v| part.times(v),
            Array1::clone,
        )?;
        let length = norm(&d);
        if length > cg.trust_radius {
            d *= cg.trust_radius / length;
        }
        Ok(Direction { d, scaled: true })
    }

    fn update(&mut self, _s: &Array1<f64>, _y: &Array1<f64>) {}

    fn reset(&mut self) {}

    fn search(&self) -> Search {
        Search {
            decrease: self.options.c1,
            ..Search::default()
        }
    }
}

// ─── DampedNewton ─────────────────────────────────────────────────────────────

/// Newton method with step damping and a backtracking line search.
///
/// Unlike `NewtonCG`, this variant assembles the **full finite-difference Hessian**
/// and solves the linear system exactly (via Cholesky with a diagonal regularisation
/// fall-back). It is therefore only suitable for small-to-medium problems.
pub struct DampedNewton {
    /// Convergence tolerance on the gradient norm
    pub gtol: f64,
    /// Maximum outer iterations
    pub max_iter: usize,
    /// Finite-difference step for Hessian and gradient
    pub eps: f64,
    /// Levenberg–Marquardt regularisation: add λI to the Hessian when it is
    /// not sufficiently positive definite (λ starts here)
    pub lambda_init: f64,
    /// Armijo constant for backtracking line search
    pub c1: f64,
    /// Without effect: the search interpolates instead of shrinking by a fixed factor
    pub rho: f64,
    /// Box bounds
    pub bounds: Option<Bounds>,
}

impl Default for DampedNewton {
    fn default() -> Self {
        Self {
            gtol: 1e-5,
            max_iter: 200,
            eps: f64::EPSILON.sqrt(),
            lambda_init: 1e-4,
            c1: 1e-4,
            rho: 0.5,
            bounds: None,
        }
    }
}

impl DampedNewton {
    /// Minimise a function.
    pub fn minimize<F>(&self, mut fun: F, x0: &[f64]) -> Result<NewtonCGResult, OptimizeError>
    where
        F: FnMut(&ArrayView1<f64>) -> f64,
    {
        let mut problem = Problem::new(&mut fun, None, None, self.bounds.as_ref(), self.eps);
        let mut model = ShiftedNewton {
            c1: self.c1,
            lambda: self.lambda_init,
            grad_norms: Vec::new(),
        };
        let outcome = minimize_by_descent(
            &mut problem,
            Array1::from(x0.to_vec()),
            &stopping(self.gtol, 1e-14, self.max_iter),
            None,
            None,
            &mut model,
        )?;
        let grad_norms = model.grad_norms;
        Ok(NewtonCGResult::new(outcome, &problem, grad_norms, 0))
    }
}

/// Newton's direction with the full Hessian, shifted where it is not positive definite
struct ShiftedNewton {
    c1: f64,
    lambda: f64,
    grad_norms: Vec<f64>,
}

impl DirectionModel for ShiftedNewton {
    fn direction(
        &mut self,
        problem: &mut Problem<'_>,
        x: &Array1<f64>,
        _f: f64,
        g: &Array1<f64>,
        free: &[bool],
    ) -> Result<Direction, OptimizeError> {
        self.grad_norms.push(norm(g));
        let hess = problem.hessian(x)?;
        Ok(Direction {
            d: shifted_newton_direction(&hess, g, free, self.lambda),
            scaled: true,
        })
    }

    fn update(&mut self, _s: &Array1<f64>, _y: &Array1<f64>) {}

    fn reset(&mut self) {}

    fn search(&self) -> Search {
        Search {
            decrease: self.c1,
            ..Search::default()
        }
    }
}

/// Wrapper that integrates `NewtonCG` into the standard `OptimizeResult` API.
pub fn minimize_newton_cg_advanced<F>(
    fun: F,
    x0: &[f64],
    options: Option<NewtonCGOptions>,
) -> Result<OptimizeResult<f64>, OptimizeError>
where
    F: Fn(&ArrayView1<f64>) -> f64 + Send + Sync + Clone,
{
    let opts = options.unwrap_or_default();
    let solver = NewtonCG::new(opts);
    let result = solver.run(
        &mut |x: &ArrayView1<f64>| fun(x),
        x0,
        None::<&FiniteDiffHVP<F>>,
    )?;

    Ok(OptimizeResult {
        x: result.x.clone(),
        fun: result.f_val,
        nit: result.n_iter,
        func_evals: result.n_fev,
        nfev: result.n_fev,
        success: result.converged,
        message: result.message,
        jacobian: Some(result.gradient),
        hessian: None,
    })
}

// ─── Tests ────────────────────────────────────────────────────────────────────

#[cfg(test)]
mod tests {
    use super::*;
    use approx::assert_abs_diff_eq;

    fn rosenbrock(x: &ArrayView1<f64>) -> f64 {
        (1.0 - x[0]).powi(2) + 100.0 * (x[1] - x[0].powi(2)).powi(2)
    }

    fn quadratic(x: &ArrayView1<f64>) -> f64 {
        x[0] * x[0] + 4.0 * x[1] * x[1]
    }

    #[test]
    fn test_finite_diff_hvp_quadratic() {
        // f(x) = x₀² + 4 x₁²  => H = diag(2, 8)
        let hvp_oracle = FiniteDiffHVP::with_default_step(quadratic);
        let x = vec![1.0, 1.0];
        let v = vec![1.0, 0.0];
        let hv = hvp_oracle.hvp(&x, &v).expect("HVP failed");
        assert_abs_diff_eq!(hv[0], 2.0, epsilon = 1e-4);
        assert_abs_diff_eq!(hv[1], 0.0, epsilon = 1e-4);
    }

    #[test]
    fn test_truncated_cg_quadratic() {
        // H = diag(2, 8), g = (2, 8) at (1,1) => optimal step = (-1, -1)
        let hvp_oracle = FiniteDiffHVP::with_default_step(quadratic);
        let x = vec![1.0, 1.0];
        let g = vec![2.0, 8.0];
        let cg = TruncatedCG::default_solver();
        let result = cg.solve(&x, &g, &hvp_oracle).expect("CG failed");
        assert_abs_diff_eq!(result.step[0], -1.0, epsilon = 1e-3);
        assert_abs_diff_eq!(result.step[1], -1.0, epsilon = 1e-3);
    }

    #[test]
    fn test_newton_cg_quadratic() {
        let hvp = FiniteDiffHVP::with_default_step(quadratic);
        let solver = NewtonCG::default_solver();
        let result = solver
            .minimize(quadratic, &[2.0, 1.0], &hvp)
            .expect("NewtonCG failed");
        assert!(result.converged);
        assert_abs_diff_eq!(result.x[0], 0.0, epsilon = 1e-5);
        assert_abs_diff_eq!(result.x[1], 0.0, epsilon = 1e-5);
    }

    #[test]
    fn test_newton_cg_rosenbrock() {
        let hvp = FiniteDiffHVP::with_default_step(rosenbrock);
        let mut opts = NewtonCGOptions::default();
        opts.max_iter = 300;
        opts.gtol = 1e-4;
        let solver = NewtonCG::new(opts);
        let result = solver
            .minimize(rosenbrock, &[0.5, 0.5], &hvp)
            .expect("Newton-CG failed");
        assert!(result.converged);
        assert_abs_diff_eq!(result.x[0], 1.0, epsilon = 1e-3);
        assert_abs_diff_eq!(result.x[1], 1.0, epsilon = 1e-3);
    }

    #[test]
    fn test_damped_newton_quadratic() {
        let solver = DampedNewton::default();
        let result = solver
            .minimize(quadratic, &[2.0, 1.0])
            .expect("DampedNewton failed");
        assert!(result.converged);
        assert_abs_diff_eq!(result.x[0], 0.0, epsilon = 1e-4);
        assert_abs_diff_eq!(result.x[1], 0.0, epsilon = 1e-4);
    }

    #[test]
    fn test_newton_cg_with_bounds() {
        // Minimum of (x+1)² + (y+1)² is at (-1,-1) but bounds = [0,∞)²
        // So constrained minimum should be at (0,0)
        let f = |x: &ArrayView1<f64>| (x[0] + 1.0).powi(2) + (x[1] + 1.0).powi(2);
        let hvp = FiniteDiffHVP::with_default_step(f);
        let mut opts = NewtonCGOptions::default();
        opts.bounds = Some(Bounds::new(&[(Some(0.0), None), (Some(0.0), None)]));
        let solver = NewtonCG::new(opts);
        let result = solver.minimize(f, &[0.5, 0.5], &hvp).expect("failed");
        assert_abs_diff_eq!(result.x[0], 0.0, epsilon = 0.1);
        assert_abs_diff_eq!(result.x[1], 0.0, epsilon = 0.1);
    }
}
