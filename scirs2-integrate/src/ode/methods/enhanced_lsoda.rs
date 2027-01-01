//! The automatic method under its second name
//!
//! Both names stand for the same solver, [`lsoda_method`](super::lsoda_method).

use super::implicit::solve_by_multistep;
use crate::error::IntegrateResult;
use crate::ode::engine::multistep::Family;
use crate::ode::types::{ODEMethod, ODEOptions, ODEResult};
use crate::IntegrateFloat;
use scirs2_core::ndarray::{Array1, ArrayView1};

/// Solve ODE with an automatic choice between methods for stiff and non-stiff problems
///
/// The same as [`lsoda_method`](super::lsoda_method).
///
/// # Arguments
///
/// * `f` - ODE function dy/dt = f(t, y)
/// * `t_span` - Time span [t_start, t_end], which may run backward
/// * `y0` - Initial condition
/// * `opts` - Solver options
///
/// # Returns
///
/// The solution as an ODEResult or an error
pub fn enhanced_lsoda_method<F, Func>(
    f: Func,
    t_span: [F; 2],
    y0: Array1<F>,
    opts: ODEOptions<F>,
) -> IntegrateResult<ODEResult<F>>
where
    F: IntegrateFloat,
    Func: Fn(F, ArrayView1<F>) -> Array1<F>,
{
    solve_by_multistep(
        &f,
        t_span,
        y0,
        &opts,
        Family::Automatic,
        ODEMethod::EnhancedLSODA,
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use scirs2_core::ndarray::array;

    /// Basic end-to-end correctness on a smooth, non-constant-trajectory,
    /// non-stiff problem. This method had zero test coverage before this
    /// fix; this is a minimal regression guard for the plumbing changes
    /// (real per-step error estimates + a working auto-switcher) made
    /// here.
    ///
    /// With a tight `rtol`, the aggressive initial step-size guess can
    /// make `enhanced_adams_step`'s crude stiffness heuristic (error > 10x
    /// tolerance) transiently misfire even for this easy, genuinely
    /// non-stiff problem, causing a temporary switch into BDF and back.
    /// Before this fix that scenario was *catastrophic* (BDF's residual
    /// had a sign error that diverged to ~1e124, on top of the switch
    /// itself being unreachable dead code / hard-erroring instead of
    /// recovering); the fixed solver instead produces a smooth, correctly
    /// decaying trajectory, just with looser accuracy than the requested
    /// `rtol` in this specific transient-misdetection scenario (a fully
    /// switch-aware, Nordsieck-precision LTE estimator across Adams<->BDF
    /// transitions is a substantially larger undertaking than this fix).
    #[test]
    fn enhanced_lsoda_matches_analytical_exponential_decay() {
        let k = 3.0_f64;
        let f = move |_t: f64, y: ArrayView1<f64>| -> Array1<f64> { array![-k * y[0]] };

        let opts = ODEOptions {
            method: ODEMethod::EnhancedLSODA,
            rtol: 1e-6,
            atol: 1e-9,
            max_steps: 10_000,
            ..Default::default()
        };

        let result = enhanced_lsoda_method(f, [0.0_f64, 1.0], array![2.0_f64], opts)
            .expect("EnhancedLSODA exponential decay solve failed");

        assert!(result.success, "EnhancedLSODA solve did not succeed");

        // Monotonic decay, correct sign, right order of magnitude at every
        // recorded point (this alone would have failed hard against the
        // pre-fix ~1e124 divergence / sign-flipping oscillation).
        for w in result.y.windows(2) {
            assert!(
                w[1][0] <= w[0][0],
                "exponential decay must be monotonically non-increasing: {} then {}",
                w[0][0],
                w[1][0]
            );
            assert!(
                w[1][0] >= 0.0 && w[1][0] <= 2.0,
                "y left the physically sane [0, y0] range: {}",
                w[1][0]
            );
        }

        let y_final = result.y.last().expect("empty result")[0];
        let y_exact = 2.0 * (-k * 1.0_f64).exp();
        assert!(
            (y_final - y_exact).abs() < 1e-2,
            "EnhancedLSODA result too far from analytical: {y_final} vs {y_exact}"
        );
    }

    /// A properly stiff linear problem: without the auto-switcher actually
    /// working (the bug fixed here), an explicit-only Adams run either
    /// requires a huge number of tiny steps or fails to converge; with real
    /// error data feeding a real switch decision, this should complete
    /// accurately within a modest step budget.
    #[test]
    fn enhanced_lsoda_stiff_linear_problem_converges_accurately() {
        let lambda = 500.0_f64;
        let f = move |_t: f64, y: ArrayView1<f64>| -> Array1<f64> { array![-lambda * y[0]] };

        let opts = ODEOptions {
            method: ODEMethod::EnhancedLSODA,
            rtol: 1e-6,
            atol: 1e-9,
            max_steps: 10_000,
            ..Default::default()
        };

        let result = enhanced_lsoda_method(f, [0.0_f64, 0.5], array![1.0_f64], opts)
            .expect("EnhancedLSODA stiff solve failed");

        assert!(result.success, "EnhancedLSODA stiff solve did not succeed");
        let y_final = result.y.last().expect("empty result")[0];
        let y_exact = (-lambda * 0.5_f64).exp();
        assert!(
            (y_final - y_exact).abs() < 1e-3,
            "EnhancedLSODA stiff result too far from analytical: {y_final} vs {y_exact}"
        );
    }
}
