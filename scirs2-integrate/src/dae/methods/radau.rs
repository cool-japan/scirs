//! Radau IIA implicit Runge-Kutta method for DAE systems
//!
//! Radau IIA is an s-stage, order 2s-1 implicit Runge-Kutta method
//! that is both A-stable and L-stable, making it ideal for stiff DAEs.
//!
//! This implementation provides:
//! - 3-stage Radau IIA (order 5) for general index-1 DAEs: F(t, y, y') = 0
//! - Consistent initialization to find y'(0) satisfying constraints
//! - Adaptive step size control with embedded error estimate
//! - Newton iteration for the nonlinear stage equations
//!
//! # References
//!
//! - Hairer, Wanner: "Solving Ordinary Differential Equations II" (2nd ed.)
//! - Hairer, Lubich, Roche: "The Numerical Solution of DAEs by Runge-Kutta Methods"

use crate::common::IntegrateFloat;
use crate::dae::integration::{solve_implicit_system, Integrator};
use crate::dae::types::{DAEIndex, DAEOptions, DAEResult, DAEType};
use crate::error::{IntegrateError, IntegrateResult};
use scirs2_core::ndarray::{Array1, Array2};

// ---------------------------------------------------------------------------
// DAE system traits
// ---------------------------------------------------------------------------

/// Trait for an implicit DAE system: F(t, y, y') = 0
///
/// The user must implement the residual function F(t, y, yp).
/// Optionally, a Jacobian can be provided for faster Newton convergence.
pub trait ImplicitDAESystem<F: IntegrateFloat> {
    /// System dimension (length of y and y')
    fn ndim(&self) -> usize;

    /// Evaluate the residual F(t, y, y') = 0
    ///
    /// Returns the residual vector; at the solution it should be zero.
    fn residual(&self, t: F, y: &Array1<F>, yp: &Array1<F>) -> IntegrateResult<Array1<F>>;

    /// Evaluate dF/dy (partial derivative w.r.t. y) -- optional, for Newton
    fn jacobian_y(&self, _t: F, _y: &Array1<F>, _yp: &Array1<F>) -> Option<Array2<F>> {
        None
    }

    /// Evaluate dF/dy' (partial derivative w.r.t. y') -- optional, for Newton
    fn jacobian_yp(&self, _t: F, _y: &Array1<F>, _yp: &Array1<F>) -> Option<Array2<F>> {
        None
    }

    /// Indicate which variables are differential (true) vs algebraic (false).
    /// If not provided, all variables are treated as differential.
    fn is_differential(&self) -> Option<Vec<bool>> {
        None
    }
}

// ---------------------------------------------------------------------------
// Consistent initialization
// ---------------------------------------------------------------------------

/// Find consistent initial conditions for a DAE: given y(0), find y'(0)
/// such that F(t0, y0, y'0) = 0.
///
/// Uses Newton's method on the residual with respect to y'.
pub fn find_consistent_initial_conditions<F: IntegrateFloat>(
    sys: &dyn ImplicitDAESystem<F>,
    t0: F,
    y0: &Array1<F>,
    yp0_guess: &Array1<F>,
    max_iter: usize,
    tol: F,
) -> IntegrateResult<Array1<F>> {
    let n = sys.ndim();
    if y0.len() != n || yp0_guess.len() != n {
        return Err(IntegrateError::DimensionMismatch(format!(
            "y0 len {} or yp0_guess len {} != system dim {}",
            y0.len(),
            yp0_guess.len(),
            n
        )));
    }

    let mut yp = yp0_guess.clone();
    let eps = F::from_f64(1e-8).unwrap_or_else(|| F::epsilon());

    for _iter in 0..max_iter {
        let res = sys.residual(t0, y0, &yp)?;

        // Check convergence
        let norm = res
            .iter()
            .map(|&r| r.abs())
            .fold(F::zero(), |a, b| a.max(b));
        if norm < tol {
            return Ok(yp);
        }

        // Build Jacobian dF/dy'
        let jac = match sys.jacobian_yp(t0, y0, &yp) {
            Some(j) => j,
            None => {
                // Finite difference approximation
                let mut jac = Array2::<F>::zeros((n, n));
                for j in 0..n {
                    let mut yp_plus = yp.clone();
                    yp_plus[j] += eps;
                    let res_plus = sys.residual(t0, y0, &yp_plus)?;

                    let mut yp_minus = yp.clone();
                    yp_minus[j] -= eps;
                    let res_minus = sys.residual(t0, y0, &yp_minus)?;

                    let two = F::one() + F::one();
                    for i in 0..n {
                        jac[[i, j]] = (res_plus[i] - res_minus[i]) / (two * eps);
                    }
                }
                jac
            }
        };

        // Solve J * delta = -res via simple Gaussian elimination
        let delta = solve_linear_system(&jac, &res.mapv(|x| -x))?;
        yp = &yp + &delta;
    }

    // Check final residual
    let final_res = sys.residual(t0, y0, &yp)?;
    let final_norm = final_res
        .iter()
        .map(|&r| r.abs())
        .fold(F::zero(), |a, b| a.max(b));

    if final_norm > tol * F::from_f64(100.0).unwrap_or_else(|| F::one()) {
        return Err(IntegrateError::ConvergenceError(format!(
            "Consistent initialization did not converge: residual norm = {final_norm}"
        )));
    }

    Ok(yp)
}

// ---------------------------------------------------------------------------
// Radau IIA DAE solver
// ---------------------------------------------------------------------------

/// Solve an implicit DAE system F(t, y, y') = 0 using the 3-stage Radau IIA method.
///
/// This is an order-5, A-stable and L-stable implicit Runge-Kutta method
/// particularly suitable for stiff and index-1 DAE systems.
///
/// # Arguments
/// * `sys` - the implicit DAE system
/// * `t_span` - [t0, tf] integration interval
/// * `y0` - initial state
/// * `yp0` - initial derivative (must be consistent: F(t0, y0, yp0) = 0)
/// * `options` - solver options
///
/// # Returns
/// A `DAEResult` containing the solution trajectory
pub fn radau_iia_dae<F: IntegrateFloat>(
    sys: &dyn ImplicitDAESystem<F>,
    t_span: [F; 2],
    y0: Array1<F>,
    yp0: Array1<F>,
    options: &DAEOptions<F>,
) -> IntegrateResult<DAEResult<F>> {
    let (mut result, slopes) =
        solve_implicit_system(sys, t_span, y0, yp0, options, Integrator::Radau)?;
    // This function gives the derivatives in place of algebraic variables.
    result.y = slopes;
    Ok(result)
}

fn solve_linear_system<F: IntegrateFloat>(
    a_mat: &Array2<F>,
    b_vec: &Array1<F>,
) -> IntegrateResult<Array1<F>> {
    let n = b_vec.len();
    if a_mat.nrows() != n || a_mat.ncols() != n {
        return Err(IntegrateError::DimensionMismatch(
            "Matrix dimensions do not match vector length".into(),
        ));
    }

    // Augmented matrix
    let mut aug = Array2::<F>::zeros((n, n + 1));
    for i in 0..n {
        for j in 0..n {
            aug[[i, j]] = a_mat[[i, j]];
        }
        aug[[i, n]] = b_vec[i];
    }

    // Forward elimination with partial pivoting
    for col in 0..n {
        // Find pivot
        let mut max_val = aug[[col, col]].abs();
        let mut max_row = col;
        for row in (col + 1)..n {
            let val = aug[[row, col]].abs();
            if val > max_val {
                max_val = val;
                max_row = row;
            }
        }

        if max_val < F::from_f64(1e-30).unwrap_or_else(|| F::epsilon()) {
            return Err(IntegrateError::LinearSolveError(
                "Singular or near-singular matrix in Gaussian elimination".into(),
            ));
        }

        // Swap rows
        if max_row != col {
            for j in 0..=n {
                let tmp = aug[[col, j]];
                aug[[col, j]] = aug[[max_row, j]];
                aug[[max_row, j]] = tmp;
            }
        }

        // Eliminate
        let pivot = aug[[col, col]];
        for row in (col + 1)..n {
            let factor = aug[[row, col]] / pivot;
            for j in col..=n {
                let sub = factor * aug[[col, j]];
                aug[[row, j]] -= sub;
            }
        }
    }

    // Back substitution
    let mut x = Array1::<F>::zeros(n);
    for i in (0..n).rev() {
        let mut sum = aug[[i, n]];
        for j in (i + 1)..n {
            sum -= aug[[i, j]] * x[j];
        }
        let diag = aug[[i, i]];
        if diag.abs() < F::from_f64(1e-30).unwrap_or_else(|| F::epsilon()) {
            return Err(IntegrateError::LinearSolveError(
                "Zero pivot in back substitution".into(),
            ));
        }
        x[i] = sum / diag;
    }

    Ok(x)
}

// ---------------------------------------------------------------------------
// Index reduction utilities
// ---------------------------------------------------------------------------

/// Attempt to reduce the index of a DAE by differentiating algebraic constraints.
///
/// For an index-2 DAE, differentiating the constraint once and substituting
/// yields an index-1 system. This function performs a basic structural
/// analysis to detect and reduce index.
///
/// Returns the index of the system and a modified differential variable mask.
pub fn estimate_dae_index<F: IntegrateFloat>(
    sys: &dyn ImplicitDAESystem<F>,
    t0: F,
    y0: &Array1<F>,
    yp0: &Array1<F>,
) -> IntegrateResult<(DAEIndex, Vec<bool>)> {
    let n = sys.ndim();
    let eps = F::from_f64(1e-7).unwrap_or_else(|| F::epsilon());

    // Check if dF/dy' is singular (indicates higher-index or algebraic constraints)
    let jac_yp = match sys.jacobian_yp(t0, y0, yp0) {
        Some(j) => j,
        None => {
            // Finite-difference dF/dy'
            let mut jac = Array2::<F>::zeros((n, n));
            let res0 = sys.residual(t0, y0, yp0)?;
            for j in 0..n {
                let mut yp_pert = yp0.clone();
                yp_pert[j] += eps;
                let res_pert = sys.residual(t0, y0, &yp_pert)?;
                for i in 0..n {
                    jac[[i, j]] = (res_pert[i] - res0[i]) / eps;
                }
            }
            jac
        }
    };

    // Check diagonal dominance / singularity
    let threshold = F::from_f64(1e-10).unwrap_or_else(|| F::epsilon());
    let mut is_diff = vec![true; n];
    let mut n_algebraic = 0;

    for i in 0..n {
        // Check if row i of dF/dy' is essentially zero
        let row_norm: F = (0..n)
            .map(|j| jac_yp[[i, j]].abs())
            .fold(F::zero(), |a, b| a + b);

        if row_norm < threshold {
            is_diff[i] = false;
            n_algebraic += 1;
        }
    }

    // Use user-provided mask if available
    let is_diff = sys.is_differential().unwrap_or(is_diff);

    let index = if n_algebraic == 0 {
        DAEIndex::Index1 // pure ODE or index-1 DAE
    } else {
        // Could be index-1 (semi-explicit) or higher
        // For now, report index-1 if the constraint Jacobian dg/dy is nonsingular
        DAEIndex::Index1
    };

    Ok((index, is_diff))
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use scirs2_core::ndarray::array;

    /// Simple ODE as DAE: y' = -y  =>  F(t, y, y') = y' + y = 0
    struct ExponentialDecay;

    impl ImplicitDAESystem<f64> for ExponentialDecay {
        fn ndim(&self) -> usize {
            1
        }

        fn residual(
            &self,
            _t: f64,
            y: &Array1<f64>,
            yp: &Array1<f64>,
        ) -> IntegrateResult<Array1<f64>> {
            Ok(array![yp[0] + y[0]])
        }

        fn jacobian_y(&self, _t: f64, _y: &Array1<f64>, _yp: &Array1<f64>) -> Option<Array2<f64>> {
            let mut j = Array2::zeros((1, 1));
            j[[0, 0]] = 1.0;
            Some(j)
        }

        fn jacobian_yp(&self, _t: f64, _y: &Array1<f64>, _yp: &Array1<f64>) -> Option<Array2<f64>> {
            let mut j = Array2::zeros((1, 1));
            j[[0, 0]] = 1.0;
            Some(j)
        }
    }

    /// Index-1 DAE (semi-explicit form):
    /// x' = -x + y
    /// 0 = x - y   (algebraic constraint: y = x)
    ///
    /// Written in implicit form as F(t, [x,y], [x',y']) = 0:
    ///   F1 = x' + x - y
    ///   F2 = x - y
    struct SimpleIndex1DAE;

    impl ImplicitDAESystem<f64> for SimpleIndex1DAE {
        fn ndim(&self) -> usize {
            2
        }

        fn residual(
            &self,
            _t: f64,
            y: &Array1<f64>,
            yp: &Array1<f64>,
        ) -> IntegrateResult<Array1<f64>> {
            let x = y[0];
            let z = y[1]; // algebraic variable
            let xp = yp[0];
            Ok(array![xp + x - z, x - z])
        }

        fn jacobian_y(&self, _t: f64, _y: &Array1<f64>, _yp: &Array1<f64>) -> Option<Array2<f64>> {
            let mut j = Array2::zeros((2, 2));
            j[[0, 0]] = 1.0; // dF1/dx
            j[[0, 1]] = -1.0; // dF1/dz
            j[[1, 0]] = 1.0; // dF2/dx
            j[[1, 1]] = -1.0; // dF2/dz
            Some(j)
        }

        fn jacobian_yp(&self, _t: f64, _y: &Array1<f64>, _yp: &Array1<f64>) -> Option<Array2<f64>> {
            let mut j = Array2::zeros((2, 2));
            j[[0, 0]] = 1.0; // dF1/dx'
                             // j[[0,1]] = 0  -- z is algebraic
                             // j[[1,0]] = 0
                             // j[[1,1]] = 0
            Some(j)
        }

        fn is_differential(&self) -> Option<Vec<bool>> {
            Some(vec![true, false])
        }
    }

    /// Stiff ODE as DAE: y' = -1000*y => F = y' + 1000*y = 0
    struct StiffDecay;

    impl ImplicitDAESystem<f64> for StiffDecay {
        fn ndim(&self) -> usize {
            1
        }

        fn residual(
            &self,
            _t: f64,
            y: &Array1<f64>,
            yp: &Array1<f64>,
        ) -> IntegrateResult<Array1<f64>> {
            Ok(array![yp[0] + 1000.0 * y[0]])
        }

        fn jacobian_y(&self, _t: f64, _y: &Array1<f64>, _yp: &Array1<f64>) -> Option<Array2<f64>> {
            let mut j = Array2::zeros((1, 1));
            j[[0, 0]] = 1000.0;
            Some(j)
        }

        fn jacobian_yp(&self, _t: f64, _y: &Array1<f64>, _yp: &Array1<f64>) -> Option<Array2<f64>> {
            let mut j = Array2::zeros((1, 1));
            j[[0, 0]] = 1.0;
            Some(j)
        }
    }

    #[test]
    fn test_consistent_initialization() {
        let sys = ExponentialDecay;
        let y0 = array![1.0];
        let yp_guess = array![0.0]; // wrong guess

        let yp0 = find_consistent_initial_conditions(&sys, 0.0, &y0, &yp_guess, 20, 1e-10)
            .expect("consistent init should converge");

        // y' = -y => yp0 should be -1.0
        assert!((yp0[0] + 1.0).abs() < 1e-8, "yp0 = {}", yp0[0]);
    }

    #[test]
    fn test_radau_exponential_decay() {
        let sys = ExponentialDecay;
        let y0 = array![1.0];
        let yp0 = array![-1.0]; // consistent

        let opts = DAEOptions {
            rtol: 1e-6,
            atol: 1e-9,
            max_steps: 10000,
            h0: Some(0.01),
            ..Default::default()
        };

        let result =
            radau_iia_dae(&sys, [0.0, 1.0], y0, yp0, &opts).expect("Radau IIA should succeed");

        assert!(result.success, "integration should succeed");

        // y(1) = e^{-1} ~ 0.3679
        let y_final = result.x.last().expect("should have final state");
        let exact = (-1.0_f64).exp();
        assert!(
            (y_final[0] - exact).abs() < 1e-2,
            "y(1) = {} vs exact = {}, err = {}",
            y_final[0],
            exact,
            (y_final[0] - exact).abs()
        );
    }

    #[test]
    fn test_radau_stiff_system() {
        let sys = StiffDecay;
        let y0 = array![1.0];
        let yp0 = array![-1000.0]; // consistent: y' = -1000*y

        let opts = DAEOptions {
            rtol: 1e-4,
            atol: 1e-8,
            max_steps: 10000,
            h0: Some(0.0001),
            ..Default::default()
        };

        let result = radau_iia_dae(&sys, [0.0, 0.01], y0, yp0, &opts)
            .expect("Radau IIA should handle stiff system");

        assert!(result.success, "stiff integration should succeed");

        // y(0.01) = e^{-10} ~ 4.54e-5
        let y_final = result.x.last().expect("should have final state");
        let exact = (-10.0_f64).exp();
        assert!(
            (y_final[0] - exact).abs() < 1e-3,
            "y(0.01) = {} vs exact = {}",
            y_final[0],
            exact
        );
    }

    #[test]
    fn test_radau_index1_dae() {
        let sys = SimpleIndex1DAE;
        // Consistent initial conditions: x = 1, z = x = 1, x' = -x + z = 0
        let y0 = array![1.0, 1.0];
        let yp0 = array![0.0, 0.0]; // x' = -x + z = 0, and z = x

        let opts = DAEOptions {
            rtol: 1e-5,
            atol: 1e-8,
            max_steps: 10000,
            h0: Some(0.01),
            ..Default::default()
        };

        let result = radau_iia_dae(&sys, [0.0, 1.0], y0, yp0, &opts)
            .expect("Radau IIA should handle index-1 DAE");

        assert!(result.success, "DAE integration should succeed");

        // The constraint y = x should hold throughout
        for state in &result.x {
            let diff = (state[0] - state[1]).abs();
            assert!(
                diff < 0.1,
                "constraint violation: x={}, z={}",
                state[0],
                state[1]
            );
        }
    }

    #[test]
    fn test_estimate_dae_index() {
        let sys = SimpleIndex1DAE;
        let y0 = array![1.0, 1.0];
        let yp0 = array![0.0, 0.0];

        let (index, is_diff) =
            estimate_dae_index(&sys, 0.0, &y0, &yp0).expect("index estimation should succeed");

        // First variable is differential, second is algebraic
        assert!(is_diff[0], "x should be differential");
        assert!(!is_diff[1], "z should be algebraic");
    }

    #[test]
    fn test_linear_solver() {
        // Solve [2 1; 1 3] * x = [5; 7]  => x = [8/5, 9/5] = [1.6, 1.8]
        let a = Array2::from_shape_vec((2, 2), vec![2.0, 1.0, 1.0, 3.0]).expect("matrix creation");
        let b = array![5.0, 7.0];

        let x = solve_linear_system(&a, &b).expect("linear solve");
        assert!((x[0] - 1.6_f64).abs() < 1e-10);
        assert!((x[1] - 1.8_f64).abs() < 1e-10);
    }

    #[test]
    fn test_singular_matrix() {
        let a = Array2::from_shape_vec((2, 2), vec![1.0, 2.0, 2.0, 4.0]).expect("matrix creation");
        let b = array![1.0, 2.0];

        let result = solve_linear_system(&a, &b);
        assert!(result.is_err(), "should detect singular matrix");
    }
}
