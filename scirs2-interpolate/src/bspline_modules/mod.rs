//! B-spline modules - organized implementation of B-spline functionality
//!
//! This module provides a comprehensive B-spline implementation organized into
//! focused submodules for maintainability and performance.

/// Core type definitions and workspace management
pub mod types;

/// Core B-spline implementation with basic operations
pub mod core;

/// Advanced evaluation methods and optimization algorithms
pub mod evaluation;

/// Factory functions for creating B-splines with different configurations
pub mod factory;

/// Linear algebra solvers optimized for B-spline computations
pub mod solvers;

/// Floating-point numbers with an extended exponent (range-safe intermediate quantities)
pub(crate) mod extended;

/// Local evaluation, derivatives and integrals without intermediate overflow
mod range_safe;

/// Bit-identity tests of the plain fast paths against the extended-exponent paths
#[cfg(test)]
mod plain_path_tests;

// Re-export public API
pub use types::{
    BSplineWorkspace, BSplineWorkspaceBuilder, ExtrapolateMode, WorkspaceConfig,
    WorkspaceMemoryStats, WorkspaceProvider,
};

pub use core::BSpline;

pub use evaluation::EvaluationStats;

pub use factory::{
    gcv_smoothing_lambda, generate_knots, make_auto_bspline, make_interp_bspline, make_lsq_bspline,
    make_periodic_bspline, make_smoothing_bspline, make_smoothing_spline,
};

pub use solvers::{
    condition_number, lu_decomposition, matrix_multiply, matrix_vector_multiply,
    solve_least_squares, solve_linear_system, solve_multiple_rhs, solve_with_lu, transpose_matrix,
};

/// Convenience re-exports for common usage patterns
pub mod prelude {
    pub use super::core::BSpline;
    pub use super::evaluation::EvaluationStats;
    pub use super::factory::{generate_knots, make_interp_bspline, make_lsq_bspline};
    pub use super::types::{BSplineWorkspace, ExtrapolateMode};
}

/// Module version and feature information
pub mod info {
    /// Module version
    pub const VERSION: &str = "0.1.0";

    /// List of available features
    pub const FEATURES: &[&str] = &[
        "basic_evaluation",
        "fast_recursive",
        "workspace_optimization",
        "batch_processing",
        "adaptive_precision",
        "uncertainty_quantification",
        "parallel_evaluation",
        "memory_statistics",
        "structured_solvers",
        "auto_regularization",
    ];

    /// Get feature availability
    pub fn has_feature(feature: &str) -> bool {
        FEATURES.contains(&feature)
    }

    /// Get module information
    pub fn module_info() -> String {
        format!(
            "B-spline modules v{}\nFeatures: {}\nModules: types, core, evaluation, factory, solvers",
            VERSION,
            FEATURES.len()
        )
    }
}

#[cfg(test)]
mod integration_tests {
    use super::*;
    use scirs2_core::ndarray::array;

    #[test]
    fn test_complete_workflow() {
        // Test a complete B-spline workflow using the modular API
        let x = array![0.0, 1.0, 2.0, 3.0, 4.0];
        let y = array![0.0, 1.0, 4.0, 9.0, 16.0]; // y = x^2

        // Create interpolating B-spline
        let spline = make_interp_bspline(
            &x.view(),
            &y.view(),
            3, // cubic
            ExtrapolateMode::Extrapolate,
        );
        assert!(spline.is_ok());

        let spline = spline.expect("Operation failed");

        // Test evaluation
        let test_point = 2.5;
        let value = spline.evaluate(test_point);
        assert!(value.is_ok());

        // Test derivative
        let deriv = spline.derivative(test_point, 1);
        assert!(deriv.is_ok());

        // Test integration
        let integral = spline.integrate(0.0, 4.0);
        assert!(integral.is_ok());
    }

    #[test]
    fn test_workspace_optimization() {
        // Test workspace-based evaluation
        let x = array![0.0, 1.0, 2.0, 3.0, 4.0];
        let y = array![1.0, 2.0, 3.0, 2.0, 1.0];

        let spline = make_interp_bspline(&x.view(), &y.view(), 2, ExtrapolateMode::Extrapolate)
            .expect("Operation failed");

        let workspace = BSplineWorkspace::new();

        // Test workspace evaluation
        let value1 = spline.evaluate_with_workspace(1.5, &workspace);
        assert!(value1.is_ok());

        let value2 = spline.evaluate_with_workspace(2.5, &workspace);
        assert!(value2.is_ok());

        // Check that workspace recorded evaluations
        let stats = workspace.get_statistics();
        assert!(stats.evaluation_count >= 2);
    }

    #[test]
    fn test_advanced_evaluation() {
        let x = array![0.0, 1.0, 2.0, 3.0, 4.0, 5.0];
        let y = array![0.0, 1.0, 8.0, 27.0, 64.0, 125.0]; // y = x^3

        let spline = make_interp_bspline(&x.view(), &y.view(), 3, ExtrapolateMode::Extrapolate)
            .expect("Operation failed");

        // Test fast recursive evaluation
        let fast_value = spline.evaluate_fast_recursive(2.5);
        assert!(fast_value.is_ok());

        // Test batch evaluation
        let test_points = array![1.5, 2.5, 3.5];
        let batch_values = spline.evaluate_array(&test_points.view());
        assert!(batch_values.is_ok());
        assert_eq!(batch_values.expect("Operation failed").len(), 3);
    }

    #[test]
    fn test_factory_functions() {
        let x = array![0.0, 1.0, 2.0, 3.0, 4.0];
        let y = array![0.0, 1.0, 4.0, 9.0, 16.0];

        // Test knot generation
        let knots = generate_knots(&x.view(), 3, "clamped");
        assert!(knots.is_ok());

        // Test least-squares fitting
        let knots = knots.expect("Operation failed");
        let lsq_spline = make_lsq_bspline(
            &x.view(),
            &y.view(),
            &knots.view(),
            3,
            None,
            ExtrapolateMode::Extrapolate,
        );
        assert!(lsq_spline.is_ok());

        // Test automatic spline creation
        let auto_spline =
            make_auto_bspline(&x.view(), &y.view(), 3, 0.1, ExtrapolateMode::Extrapolate);
        assert!(auto_spline.is_ok());
    }

    #[test]
    fn test_solver_integration() {
        // Test that the linear solvers work correctly
        let a = array![[2.0, 1.0], [1.0, 3.0]];
        let b = array![1.0, 2.0];

        let solution = solve_linear_system(&a.view(), &b.view());
        assert!(solution.is_ok());

        // Test least squares solver
        let a_rect = array![[1.0, 1.0], [2.0, 1.0], [3.0, 1.0]]; // 3x2 matrix
        let b_rect = array![2.0, 3.0, 4.0];

        let lsq_solution = solve_least_squares(&a_rect.view(), &b_rect.view());
        assert!(lsq_solution.is_ok());
    }

    /// Constants below come from SciPy 1.17.0:
    /// `b = BSpline([0,0,0,1,1,1], [1,2,4], 2)`; `b.derivative(1)(0.25)`, `b.integrate(0, 1)`,
    /// `b.integrate(0.2, 0.7)`, `b(1.0)`, `b(1.5)`, `b(-0.5)` (extrapolate=True).
    #[test]
    fn test_derivative_integral_and_right_end_match_scipy() {
        let t = array![0.0f64, 0.0, 0.0, 1.0, 1.0, 1.0];
        let c = array![1.0f64, 2.0, 4.0];
        let b = BSpline::new(&t.view(), &c.view(), 2, ExtrapolateMode::Extrapolate)
            .expect("construction failed");
        assert!((b.derivative(0.25, 1).expect("derivative") - 2.5).abs() < 1e-14);
        assert!((b.integrate(0.0, 1.0).expect("integrate") - 2.3333333333333335).abs() < 1e-14);
        assert!((b.integrate(0.2, 0.7).expect("integrate") - 1.0616666666666663).abs() < 1e-14);
        assert!((b.evaluate(1.0).expect("evaluate") - 4.0).abs() < 1e-14);
        assert!((b.evaluate(1.5).expect("evaluate") - 6.25).abs() < 1e-14);
        assert!((b.evaluate(-0.5).expect("evaluate") - 0.25).abs() < 1e-14);
        // antiderivative: degree 3 on the extended knot vector, n + 1 coefficients, A(t[0]) = 0
        let anti = b.antiderivative(1).expect("antiderivative");
        assert_eq!(anti.degree(), 3);
        assert_eq!(anti.coefficients().len(), 4);
        assert_eq!(anti.knot_vector().len(), 8);
        assert_eq!(anti.evaluate(0.0).expect("evaluate"), 0.0);
    }

    /// `make_interp_spline([0, .1, .5, 1], [0, 1, 2, 3], 1)(0.3)` is 1.5 in SciPy 1.17.0
    /// (the knots of a linear interpolant are the data points).
    #[test]
    fn test_linear_interpolation_uses_data_points_as_knots() {
        let x = array![0.0f64, 0.1, 0.5, 1.0];
        let y = array![0.0f64, 1.0, 2.0, 3.0];
        let s = make_interp_bspline(&x.view(), &y.view(), 1, ExtrapolateMode::Extrapolate)
            .expect("interpolation failed");
        assert!((s.evaluate(0.3).expect("evaluate") - 1.5).abs() < 1e-14);
        assert_eq!(s.evaluate(1.0).expect("evaluate"), 3.0);
    }

    #[test]
    fn test_interpolation_errors_instead_of_fallbacks() {
        let x = array![0.0f64, 1.0, 2.0];
        let y = array![0.0f64, 1.0, f64::NAN];
        assert!(
            make_interp_bspline(&x.view(), &y.view(), 2, ExtrapolateMode::Extrapolate).is_err()
        );
        // too few points for the degree: an error, not a silently lower degree
        let y_ok = array![0.0f64, 1.0, 2.0];
        assert!(
            make_interp_bspline(&x.view(), &y_ok.view(), 3, ExtrapolateMode::Extrapolate).is_err()
        );
    }

    #[test]
    fn test_generate_knots_rejects_too_few_points() {
        let x = array![0.0f64, 1.0];
        assert!(generate_knots(&x.view(), 3, "clamped").is_err());
        assert!(generate_knots(&x.view(), 0, "average").is_err());
    }
}
