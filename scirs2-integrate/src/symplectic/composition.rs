//! Composition methods for symplectic integration
//!
//! This module provides tools for constructing higher-order symplectic
//! integrators by composing lower-order methods with carefully chosen
//! coefficients. This technique allows creating methods of arbitrary order.
//!
//! The composition follows the principle that if Φₕ is a symplectic integrator
//! of order p, then the composition:
//!
//! Ψₕ = Φ_{c₁h} ∘ Φ_{c₂h} ∘ ... ∘ Φ_{cₘh}
//!
//! with appropriate coefficients c₁, c₂, ..., cₘ, can achieve order p+2.

use crate::common::IntegrateFloat;
use crate::error::IntegrateResult;
use crate::symplectic::{HamiltonianFn, SymplecticIntegrator};
use scirs2_core::ndarray::Array1;

/// A symplectic integrator constructed by composition of a base method
#[derive(Debug, Clone)]
pub struct CompositionMethod<F: IntegrateFloat, S: SymplecticIntegrator<F>> {
    /// Base integrator
    base_method: S,
    /// Coefficients for the composition
    coefficients: Vec<F>,
}

impl<F: IntegrateFloat, S: SymplecticIntegrator<F>> CompositionMethod<F, S> {
    /// Create a new composition method from a base integrator and coefficients
    ///
    /// # Arguments
    ///
    /// * `base_method` - The base symplectic integrator
    /// * `coefficients` - Coefficients for the composition steps
    ///
    /// # Returns
    ///
    /// A new composition method
    pub fn new(_basemethod: S, coefficients: Vec<F>) -> Self {
        CompositionMethod {
            base_method: _basemethod,
            coefficients,
        }
    }

    /// Create a 4th-order composition from a 2nd-order base method
    ///
    /// This uses the standard 3-stage composition with coefficients:
    /// c₁ = c₃ = 1/(2-2^(1/3)), c₂ = -2^(1/3)/(2-2^(1/3))
    ///
    /// # Arguments
    ///
    /// * `base_method` - A second-order symplectic integrator
    ///
    /// # Returns
    ///
    /// A fourth-order symplectic integrator
    pub fn fourth_order(_basemethod: S) -> Self {
        // Constants for Yoshida 4th-order composition
        let two = F::one() + F::one();
        let two_to_third = two.powf(F::from_f64(1.0 / 3.0).expect("Operation failed"));
        let w1 = F::one() / (two - two_to_third);
        let w0 = -two_to_third / (two - two_to_third);

        // Coefficients: [w1, w0, w1]
        let coefficients = vec![w1, w0, w1];

        CompositionMethod {
            base_method: _basemethod,
            coefficients,
        }
    }

    /// Create a 6th-order composition from a 2nd-order base method
    ///
    /// This uses the standard 7-stage composition with optimized coefficients
    ///
    /// # Arguments
    ///
    /// * `base_method` - A second-order symplectic integrator
    ///
    /// # Returns
    ///
    /// A sixth-order symplectic integrator
    pub fn sixth_order(_basemethod: S) -> Self {
        // Coefficients for 6th-order composition _method (Yoshida 1990)
        let w1 = F::from_f64(0.784513610477560).expect("Operation failed");
        let w2 = F::from_f64(0.235573213359357).expect("Operation failed");
        let w3 = F::from_f64(-1.17767998417887).expect("Operation failed");
        // The centre stage (≈ 1.31518632068391) is fixed by consistency: the
        // stages must sum to one. Deriving it keeps that exact.
        let two = F::one() + F::one();
        let w4 = F::one() - two * (w1 + w2 + w3);

        // Create symmetric coefficients
        let coefficients = vec![w1, w2, w3, w4, w3, w2, w1];

        CompositionMethod {
            base_method: _basemethod,
            coefficients,
        }
    }

    /// Create an 8th-order composition method from a 2nd-order base method
    ///
    /// Uses the symmetric 15-stage composition of McLachlan (1995), "On the
    /// numerical integration of ordinary differential equations by symmetric
    /// composition methods", SIAM J. Sci. Comput. 16(1), as tabulated in
    /// Hairer, Lubich & Wanner, *Geometric Numerical Integration*, §V.3.2:
    /// stages `γ₁ … γ₇, γ₈, γ₇ … γ₁`.
    ///
    /// # Arguments
    ///
    /// * `base_method` - A second-order symplectic integrator
    ///
    /// # Returns
    ///
    /// An eighth-order symplectic integrator
    // The coefficients are transcribed with every published digit so they can
    // be compared against the paper; an `f64` keeps the first 17 of them.
    #[allow(clippy::excessive_precision)]
    pub fn eighth_order(_basemethod: S) -> Self {
        // γ₁ … γ₇; the outer seven stages on each side of the centre.
        let outer = [
            F::from_f64(0.741_670_364_350_612_953_448_227_80).expect("Operation failed"),
            F::from_f64(-0.409_100_825_800_031_593_997_300_10).expect("Operation failed"),
            F::from_f64(0.190_754_710_296_238_379_953_876_26).expect("Operation failed"),
            F::from_f64(-0.573_862_471_116_082_266_656_387_73).expect("Operation failed"),
            F::from_f64(0.299_064_181_303_655_923_844_463_54).expect("Operation failed"),
            F::from_f64(0.334_624_918_245_298_183_784_957_98).expect("Operation failed"),
            F::from_f64(0.315_293_092_396_766_596_632_056_66).expect("Operation failed"),
        ];

        // The centre stage γ₈ is fixed by consistency: the stages must sum to
        // one, or a step of size `dt` would not advance time by `dt`. Deriving
        // it (≈ -0.796_887_939_352_916_354) rather than typing it keeps the sum
        // exact in whatever precision `F` has.
        let two = F::one() + F::one();
        let outer_sum = outer.iter().fold(F::zero(), |acc, &gamma| acc + gamma);
        let centre = F::one() - two * outer_sum;

        // Symmetric coefficients [γ₁, …, γ₇, γ₈, γ₇, …, γ₁]: 15 stages.
        let mut coefficients = Vec::with_capacity(2 * outer.len() + 1);
        coefficients.extend_from_slice(&outer);
        coefficients.push(centre);
        coefficients.extend(outer.iter().rev().copied());

        CompositionMethod {
            base_method: _basemethod,
            coefficients,
        }
    }
}

impl<F: IntegrateFloat, S: SymplecticIntegrator<F>> SymplecticIntegrator<F>
    for CompositionMethod<F, S>
{
    fn step(
        &self,
        system: &dyn HamiltonianFn<F>,
        t: F,
        q: &Array1<F>,
        p: &Array1<F>,
        dt: F,
    ) -> IntegrateResult<(Array1<F>, Array1<F>)> {
        // Start with the initial state
        let mut t_current = t;
        let mut q_current = q.clone();
        let mut p_current = p.clone();

        // Apply each sub-step with its coefficient
        for &coef in &self.coefficients {
            let dt_sub = dt * coef;
            let (q_next, p_next) = self
                .base_method
                .step(system, t_current, &q_current, &p_current, dt_sub)?;

            q_current = q_next;
            p_current = p_next;
            t_current += dt_sub;
        }

        Ok((q_current, p_current))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::symplectic::leapfrog::StormerVerlet;
    use crate::symplectic::potential::SeparableHamiltonian;
    use scirs2_core::ndarray::array;

    /// A composition scheme advances time by exactly one step, so its stage
    /// coefficients sum to 1, and a symmetric scheme reads the same in both
    /// directions.
    #[test]
    fn test_composition_coefficients_are_consistent() {
        let fourth: CompositionMethod<f64, _> =
            CompositionMethod::fourth_order(StormerVerlet::new());
        let sixth: CompositionMethod<f64, _> = CompositionMethod::sixth_order(StormerVerlet::new());
        let eighth: CompositionMethod<f64, _> =
            CompositionMethod::eighth_order(StormerVerlet::new());

        for (name, coefficients, stages) in [
            ("fourth_order", &fourth.coefficients, 3_usize),
            ("sixth_order", &sixth.coefficients, 7),
            ("eighth_order", &eighth.coefficients, 15),
        ] {
            assert_eq!(coefficients.len(), stages, "{name}: stage count");

            let sum: f64 = coefficients.iter().sum();
            assert!(
                (sum - 1.0).abs() < 1e-14,
                "{name}: stage coefficients sum to {sum}, not 1"
            );

            for (front, back) in coefficients.iter().zip(coefficients.iter().rev()) {
                assert_eq!(front, back, "{name}: coefficients are not palindromic");
            }
        }
    }

    /// Error of one scheme on the harmonic oscillator at t = 1.
    ///
    /// The system carries analytic gradients: without them the forces come from
    /// finite differences, whose noise (~1e-10) would swamp the high-order errors.
    fn oscillator_error_at_one<S: SymplecticIntegrator<f64>>(method: &S, dt: f64) -> f64 {
        let system = SeparableHamiltonian::new(
            |_t, p| -> f64 { 0.5 * p.dot(p) },
            |_t, q| -> f64 { 0.5 * q.dot(q) },
        )
        .with_gradients(|_t, p| p.to_owned(), |_t, q| q.to_owned());
        let result = method
            .integrate(&system, 0.0, 1.0, dt, array![1.0], array![0.0])
            .expect("Test: integration failed");
        let idx = result.q.len() - 1;
        let q_error = result.q[idx][0] - 1.0_f64.cos();
        let p_error = result.p[idx][0] + 1.0_f64.sin();
        (q_error * q_error + p_error * p_error).sqrt()
    }

    /// The 4th-, 6th- and 8th-order schemes converge at their stated order.
    ///
    /// The observed order `log2(e(dt) / e(dt / 2))` is measured for dt = 0.25 -> 0.125,
    /// where even the 8th-order error (about 5e-13) is three decades above round-off (2e-16),
    /// and must lie within 0.35 of the nominal order.
    #[test]
    fn test_high_order_composition_convergence() {
        let fourth: CompositionMethod<f64, _> =
            CompositionMethod::fourth_order(StormerVerlet::new());
        let sixth: CompositionMethod<f64, _> = CompositionMethod::sixth_order(StormerVerlet::new());
        let eighth: CompositionMethod<f64, _> =
            CompositionMethod::eighth_order(StormerVerlet::new());

        for (name, method, nominal) in [
            ("fourth_order", &fourth, 4.0_f64),
            ("sixth_order", &sixth, 6.0),
            ("eighth_order", &eighth, 8.0),
        ] {
            let coarse = oscillator_error_at_one(method, 0.25);
            let fine = oscillator_error_at_one(method, 0.125);
            assert!(
                fine > 1e-14,
                "{name}: error {fine:e} at dt = 0.125 is too close to round-off to measure an order"
            );
            let observed = (coarse / fine).log2();
            assert!(
                (observed - nominal).abs() <= 0.35,
                "{name}: observed order {observed:.3}, nominal {nominal} \
                 (errors {coarse:e} -> {fine:e})"
            );
        }

        // A scheme whose stages do not sum to one integrates to the wrong
        // time; this is the check that catches it directly.
        assert!(
            oscillator_error_at_one(&eighth, 0.1) < 1e-9,
            "8th-order error at dt = 0.1 is {}",
            oscillator_error_at_one(&eighth, 0.1)
        );
    }

    /// Test error convergence rates for different order methods
    #[test]
    fn test_composition_convergence() {
        // Simple harmonic oscillator
        let system = SeparableHamiltonian::new(
            |_t, p| -> f64 { 0.5 * p.dot(p) },
            |_t, q| -> f64 { 0.5 * q.dot(q) },
        );

        // Initial state
        let q0 = array![1.0];
        let p0 = array![0.0];

        // Exact solution at t=1.0: q = cos(1.0), p = -sin(1.0)
        let q_exact = array![1.0_f64.cos()];
        let p_exact = array![-1.0_f64.sin()];

        // Create base 2nd-order method
        let base_method = StormerVerlet::new();

        // Create 4th-order method
        let fourth_order = CompositionMethod::fourth_order(base_method.clone());

        // Compare error convergence for different step sizes
        let dt_values = [0.1, 0.05, 0.025];

        let mut base_errors = Vec::new();
        let mut fourth_errors = Vec::new();

        for &dt in &dt_values {
            // Integrate to t=1.0 with base method
            let base_result = base_method
                .integrate(&system, 0.0, 1.0, dt, q0.clone(), p0.clone())
                .expect("Test: integration failed");

            // Compute error
            let idx = base_result.q.len() - 1;
            let q_base = &base_result.q[idx];
            let p_base = &base_result.p[idx];
            let base_error =
                ((q_base[0] - q_exact[0]).powi(2) + (p_base[0] - p_exact[0]).powi(2)).sqrt();
            base_errors.push(base_error);

            // Integrate with 4th-order method
            let fourth_result = fourth_order
                .integrate(&system, 0.0, 1.0, dt, q0.clone(), p0.clone())
                .expect("Test: integration failed");

            // Compute error
            let idx = fourth_result.q.len() - 1;
            let q_fourth = &fourth_result.q[idx];
            let p_fourth = &fourth_result.p[idx];
            let fourth_error =
                ((q_fourth[0] - q_exact[0]).powi(2) + (p_fourth[0] - p_exact[0]).powi(2)).sqrt();
            fourth_errors.push(fourth_error);
        }

        // Check convergence rate: when dt is halved, error should decrease by 2^p for p-th order method
        // For 2nd-order method, error ratio should be ~4
        // For 4th-order method, error ratio should be ~16
        for i in 0..dt_values.len() - 1 {
            let base_ratio = base_errors[i] / base_errors[i + 1];
            let fourth_ratio = fourth_errors[i] / fourth_errors[i + 1];

            // Allow some tolerance in ratio checks
            assert!(
                base_ratio > 3.5 && base_ratio < 4.5,
                "Base method convergence rate incorrect: {base_ratio}"
            );
            assert!(
                fourth_ratio > 12.0 && fourth_ratio < 20.0,
                "4th-order method convergence rate incorrect: {fourth_ratio}"
            );
        }

        // Check that 4th-order is more accurate than base method for same step size
        for i in 0..dt_values.len() {
            assert!(
                fourth_errors[i] < base_errors[i],
                "4th-order method should be more accurate than base method"
            );
        }
    }

    /// Test energy conservation over long time integration
    #[test]
    fn test_long_time_energy_conservation() {
        // Kepler problem (2D planetary orbit)
        let kepler = SeparableHamiltonian::new(
            |_t, p| -> f64 { 0.5 * p.dot(p) },
            |_t, q| -> f64 {
                let r = (q[0] * q[0] + q[1] * q[1]).sqrt();
                if r < 1e-10 {
                    0.0
                } else {
                    -1.0 / r
                }
            },
        );

        // Initial condition for elliptical orbit
        let q0 = array![1.0, 0.0];
        let p0 = array![0.0, 1.2]; // Slightly faster than circular orbit

        // Integration parameters
        let t0 = 0.0;
        let tf = 100.0; // Long integration time
        let dt = 0.1;

        // Base 2nd-order method
        let base_method = StormerVerlet::new();

        // 4th-order composition method
        let fourth_order = CompositionMethod::fourth_order(base_method.clone());

        // Integrate with both methods
        let base_result = base_method
            .integrate(&kepler, t0, tf, dt, q0.clone(), p0.clone())
            .expect("Test: integration failed");
        let fourth_result = fourth_order
            .integrate(&kepler, t0, tf, dt, q0.clone(), p0.clone())
            .expect("Test: integration failed");

        // Check energy conservation - 4th-order should be better
        if let (Some(base_error), Some(fourth_error)) = (
            base_result.energy_relative_error,
            fourth_result.energy_relative_error,
        ) {
            assert!(
                fourth_error < base_error,
                "4th-order method should have better energy conservation. Base: {base_error}, 4th-order: {fourth_error}"
            );
        }
    }
}
