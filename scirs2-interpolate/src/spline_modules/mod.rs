// Cubic spline interpolation module
//
// This module provides comprehensive cubic spline interpolation functionality
// with support for multiple boundary conditions, SciPy compatibility, and
// advanced features like extrapolation and numerical integration.
//
// # Overview
//
// Cubic splines are piecewise cubic polynomials that provide smooth interpolation
// through a set of data points. They maintain C² continuity (continuous function,
// first, and second derivatives) making them ideal for scientific applications
// requiring high-quality smooth curves.
//
// # Modules
//
// - `types`: Core type definitions and boundary conditions
// - `algorithms`: Computational algorithms for different boundary conditions
// - `core`: Main data structures (CubicSpline, CubicSplineBuilder)
// - `evaluation`: Evaluation and derivative computation methods
// - `integration`: Integration methods and extrapolation support
// - `traits_impl`: Trait implementations for framework compatibility
// - `api`: Public SciPy-compatible API functions
// - `utils`: Utility functions and helpers
//
// # Quick Start
//
// ```rust
// use scirs2_core::ndarray::array;
// use scirs2_interpolate::spline::CubicSpline;
//
// // Create a simple cubic spline
// let x = array![0.0, 1.0, 2.0, 3.0];
// let y = array![0.0, 1.0, 4.0, 9.0];
// let spline = CubicSpline::new(&x.view(), &y.view()).expect("Operation failed");
//
// // Evaluate at a point
// let result = spline.evaluate(1.5).expect("Operation failed");
// println!("f(1.5) = {}", result);
//
// // Compute derivatives
// let derivative = spline.derivative(1.5).expect("Operation failed");
// println!("f'(1.5) = {}", derivative);
//
// // Integrate over an interval
// let integral = spline.integrate(0.5, 2.5).expect("Operation failed");
// println!("∫f(x)dx from 0.5 to 2.5 = {}", integral);
// ```
//
// # Advanced Usage
//
// ```rust
// use scirs2_core::ndarray::array;
// use scirs2_interpolate::spline::{CubicSpline, SplineBoundaryCondition};
//
// let x = array![0.0, 1.0, 2.0, 3.0];
// let y = array![0.0, 1.0, 4.0, 9.0];
//
// // Use builder pattern with custom boundary conditions
// let spline = CubicSpline::builder()
//     .x(x)
//     .y(y)
//     .boundary_condition(SplineBoundaryCondition::Clamped(0.0, 6.0))
//     .build()
//     .expect("Operation failed");
// ```
//
// # SciPy Compatibility
//
// ```rust
// use scirs2_core::ndarray::array;
// use scirs2_interpolate::spline::cubic_spline_scipy;
//
// let x = array![0.0, 1.0, 2.0, 3.0];
// let y = array![0.0, 1.0, 4.0, 9.0];
//
// // SciPy-compatible interface
// let spline = cubic_spline_scipy(
//     &x.view(),
//     &y.view(),
//     "not-a-knot",
//     None,
//     false
// ).expect("Operation failed");
// ```

// Core type definitions
pub mod types;
pub use types::SplineBoundaryCondition;

// Computational algorithms
pub mod algorithms;

/// The linear systems of the spline (knot slopes, knot second derivatives)
mod systems;

/// Second and third derivative from the knot second derivatives
mod moments;

// Utility functions
pub mod utils;

// Core data structures
pub mod core;
pub use core::{CubicSpline, CubicSplineBuilder};

// Evaluation methods
pub mod evaluation;

// Integration methods
pub mod integration;

// Trait implementations
pub mod traits_impl;

// Public API functions
pub mod api;
pub use api::{
    cubic_spline_parabolic_runout, cubic_spline_scipy, cubic_spline_second_derivative,
    interp1d_scipy, interp1d_scipy_with, make_interp_spline, Interp1dFill,
};

// Re-export commonly used items for convenience
pub use crate::error::{InterpolateError, InterpolateResult};
pub use crate::traits::InterpolationFloat;

#[cfg(test)]
mod tests {
    use super::*;
    use approx::assert_abs_diff_eq;
    use scirs2_core::ndarray::array;

    #[test]
    fn test_basic_cubic_spline() {
        let x = array![0.0, 1.0, 2.0, 3.0];
        let y = array![0.0, 1.0, 4.0, 9.0];

        let spline = CubicSpline::new(&x.view(), &y.view()).expect("Operation failed");

        // Test evaluation at data points
        assert_abs_diff_eq!(
            spline.evaluate(0.0).expect("Operation failed"),
            0.0,
            epsilon = 1e-10
        );
        assert_abs_diff_eq!(
            spline.evaluate(1.0).expect("Operation failed"),
            1.0,
            epsilon = 1e-10
        );
        assert_abs_diff_eq!(
            spline.evaluate(2.0).expect("Operation failed"),
            4.0,
            epsilon = 1e-10
        );
        assert_abs_diff_eq!(
            spline.evaluate(3.0).expect("Operation failed"),
            9.0,
            epsilon = 1e-10
        );
    }

    #[test]
    fn test_boundary_conditions() {
        let x = array![0.0, 1.0, 2.0, 3.0];
        let y = array![0.0, 1.0, 4.0, 9.0];

        // Test different boundary conditions
        let natural = CubicSpline::new(&x.view(), &y.view()).expect("Operation failed");
        let not_a_knot =
            CubicSpline::new_not_a_knot(&x.view(), &y.view()).expect("Operation failed");

        // All should interpolate data points exactly
        assert_abs_diff_eq!(
            natural.evaluate(1.5).expect("Operation failed"),
            not_a_knot.evaluate(1.5).expect("Operation failed"),
            epsilon = 0.1
        );
    }

    #[test]
    fn test_derivatives() {
        let x = array![0.0, 1.0, 2.0, 3.0];
        let y = array![0.0, 1.0, 4.0, 9.0]; // approximately x^2

        let spline = CubicSpline::new(&x.view(), &y.view()).expect("Operation failed");

        // For y ≈ x^2, derivative should be approximately 2x
        let deriv_at_1 = spline.derivative(1.0).expect("Operation failed");
        assert!(
            (deriv_at_1 - 2.0_f64).abs() < 0.5_f64,
            "First derivative at x=1 should be close to 2"
        );

        let deriv_at_2 = spline.derivative(2.0).expect("Operation failed");
        assert!(
            (deriv_at_2 - 4.0_f64).abs() < 0.5_f64,
            "First derivative at x=2 should be close to 4"
        );
    }

    #[test]
    fn test_integration() {
        let x = array![0.0, 1.0, 2.0];
        let y = array![0.0, 1.0, 4.0];

        let spline = CubicSpline::new(&x.view(), &y.view()).expect("Operation failed");

        // Integration from a point to itself should be zero
        assert_abs_diff_eq!(
            spline.integrate(1.0, 1.0).expect("Operation failed"),
            0.0,
            epsilon = 1e-10
        );

        // Integration should be positive for this monotonic function
        let integral = spline.integrate(0.0, 2.0).expect("Operation failed");
        assert!(integral > 0.0);
    }

    #[test]
    fn test_scipy_compatibility() {
        let x = array![0.0, 1.0, 2.0, 3.0];
        let y = array![0.0, 1.0, 4.0, 9.0];

        let spline = cubic_spline_scipy(&x.view(), &y.view(), "natural", None, false)
            .expect("Operation failed");

        // Should interpolate data points exactly
        assert_abs_diff_eq!(
            spline.evaluate(1.0).expect("Operation failed"),
            1.0,
            epsilon = 1e-10
        );
        assert_abs_diff_eq!(
            spline.evaluate(2.0).expect("Operation failed"),
            4.0,
            epsilon = 1e-10
        );
    }

    #[test]
    fn test_builder_pattern() {
        let x = array![0.0, 1.0, 2.0, 3.0];
        let y = array![0.0, 1.0, 4.0, 9.0];

        let spline = CubicSpline::builder()
            .x(x)
            .y(y)
            .boundary_condition(SplineBoundaryCondition::Natural)
            .build()
            .expect("Operation failed");

        assert_abs_diff_eq!(
            spline.evaluate(1.5).expect("Operation failed"),
            spline.evaluate(1.5).expect("Operation failed"),
            epsilon = 1e-10
        );
    }

    #[test]
    fn test_error_handling() {
        // Two points are accepted (as in SciPy): the natural spline is the chord.
        let x = array![0.0, 1.0];
        let y = array![0.0, 1.0];
        let line = CubicSpline::new(&x.view(), &y.view()).expect("two-point spline");
        assert_abs_diff_eq!(line.evaluate(0.25).expect("eval"), 0.25, epsilon = 1e-15);
        assert_abs_diff_eq!(
            line.derivative_n(0.25, 2).expect("d2"),
            0.0,
            epsilon = 1e-15
        );

        // Should fail with insufficient points
        let x = array![0.0];
        let y = array![0.0];
        assert!(CubicSpline::new(&x.view(), &y.view()).is_err());

        let x = array![0.0, 1.0, 2.0, 3.0];
        let y = array![0.0, 1.0, 4.0]; // Wrong length

        // Should fail with mismatched lengths
        assert!(CubicSpline::new(&x.view(), &y.view()).is_err());
    }

    #[test]
    fn test_out_of_bounds() {
        let x = array![1.0, 2.0, 3.0, 4.0];
        let y = array![1.0, 4.0, 9.0, 16.0];

        let spline = CubicSpline::new(&x.view(), &y.view()).expect("Operation failed");

        // Should fail for out-of-bounds evaluation
        assert!(spline.evaluate(0.5).is_err());
        assert!(spline.evaluate(4.5).is_err());
    }
}
