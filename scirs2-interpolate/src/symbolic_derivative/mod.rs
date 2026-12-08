//! Symbolic derivative evaluation for spline types.
//!
//! This module provides analytic differentiation for the spline types in this crate.
//! The `Differentiable` trait returns a `PiecewisePolynomial<F>` for piecewise-cubic
//! types (PCHIP, Akima, CubicSpline) and a new `BSpline<T>` for B-splines.
//!
//! # B-spline derivative recurrence
//!
//! For a B-spline of degree `k` with knot vector `t` and coefficients `c`:
//!
//! ```text
//! c'_i = k * (c_{i+1} - c_i) / (t_{i+k+1} - t_{i+1}),  for 0 <= i < n-1
//! ```
//!
//! The derivative has degree `k-1`, knot vector `t[1..n+k]` (the first and last knot
//! dropped) and `n-1` coefficients; the coefficient is zero where the two knots in the
//! denominator coincide exactly.  Differentiating more than `k` times gives the zero
//! spline (degree 0, all coefficients zero) on the base interval of the original spline.
//!
//! # Piecewise-cubic derivative
//!
//! For each segment with local-coordinate polynomial
//! `a + b*(x - x_i) + c*(x - x_i)^2 + d*(x - x_i)^3`,
//! the `n`-th derivative reduces the degree by `n`.
//!
//! For `PchipInterpolator`, `AkimaSpline` and `CubicSpline` the pieces are taken in their
//! scaled Hermite form `y_i + u (h d_i + u (q2 + u q3))`, `u = (x - x_i) / h`, with
//! coefficients in extended-exponent form (see `spline_calculus`): no power of a knot
//! spacing and no slope `dy / dx` is formed as a plain number, so the derivative of any order
//! is obtained for every knot spacing and every magnitude of the data, and its values are
//! right whenever they are representable (`InterpolateError::Overflow` otherwise).

use crate::bspline::BSpline;
use crate::error::{InterpolateError, InterpolateResult};
use crate::numerical_stability_modules::extended_exponent::Xf;
use crate::spline_calculus::{piecewise_cubic_from_scaled, PiecewisePolynomial};
use crate::traits::InterpolationFloat;
use scirs2_core::ndarray::{Array1, Array2};
use scirs2_core::numeric::Zero;
use std::fmt::{Debug, Display};
use std::ops::{AddAssign, DivAssign, MulAssign, RemAssign, SubAssign};

// ---------------------------------------------------------------------------
// Differentiable trait
// ---------------------------------------------------------------------------

/// Trait for types that can be analytically differentiated.
///
/// `type Derivative` is the type returned by `derivative`.  For B-splines this is
/// another `BSpline`; for piecewise-cubic splines this is a `PiecewisePolynomial`.
pub trait Differentiable {
    /// The type of the derivative.
    type Derivative;

    /// Return the `order`-th analytic derivative.
    ///
    /// Order 0 returns a representation of the function itself.
    /// For finite-degree splines, sufficiently high order returns the zero polynomial.
    fn derivative(&self, order: usize) -> InterpolateResult<Self::Derivative>;
}

// ---------------------------------------------------------------------------
// BSpline<T> implementation
// ---------------------------------------------------------------------------

impl<T> Differentiable for BSpline<T>
where
    T: InterpolationFloat
        + Zero
        + AddAssign
        + SubAssign
        + MulAssign
        + DivAssign
        + RemAssign
        + Debug
        + Display
        + std::ops::Add<Output = T>
        + std::ops::Sub<Output = T>
        + std::ops::Mul<Output = T>
        + std::ops::Div<Output = T>,
{
    type Derivative = BSpline<T>;

    fn derivative(&self, order: usize) -> InterpolateResult<BSpline<T>> {
        // One implementation for all B-spline derivatives: degree k - order on the knots
        // t[order..len - order], the zero spline of degree 0 for order > k.
        self.derivative_bspline(order)
    }
}

// ---------------------------------------------------------------------------
// PiecewiseCubicDifferentiable — helper for piecewise-cubic splines
// ---------------------------------------------------------------------------

/// Differentiate a piecewise-cubic represented as coefficient matrix `(n_seg, 4)`.
///
/// Each segment is  `a + b*(x - x_i) + c*(x - x_i)^2 + d*(x - x_i)^3`.
/// `order` must be in `[1, 4]`; order >= 4 yields the zero polynomial.
///
/// The differentiated coefficients are formed in extended-exponent arithmetic, so the
/// result is right also when one of them is not representable (its entry in
/// [`PiecewisePolynomial::coeffs`] is then infinite; the values are unaffected).  The
/// *input* is a matrix of plain numbers: for an interpolant whose power-basis coefficients
/// themselves over- or underflow, use the [`Differentiable`] implementation of the
/// interpolant, which does not go through them.
pub fn differentiate_piecewise_cubic<F: InterpolationFloat>(
    breakpoints: &Array1<F>,
    coeffs: &Array2<F>,
    order: usize,
) -> InterpolateResult<PiecewisePolynomial<F>> {
    if order == 0 {
        // Return unchanged representation
        return PiecewisePolynomial::new(breakpoints.clone(), coeffs.clone());
    }

    let n_seg = coeffs.nrows();
    if n_seg == 0 {
        return Err(InterpolateError::invalid_input(
            "cannot differentiate empty piecewise polynomial".to_string(),
        ));
    }
    if coeffs.ncols() != 4 {
        return Err(InterpolateError::invalid_input(
            "differentiate_piecewise_cubic expects coefficients of shape (n_seg, 4)".to_string(),
        ));
    }

    if order >= 4 {
        // derivative of order >= 4 of a cubic = zero
        let zero_coeffs = Array2::<F>::zeros((n_seg, 1));
        return PiecewisePolynomial::new(breakpoints.clone(), zero_coeffs);
    }

    // After `order` differentiations the coefficient of x^j is (j+order)! / j! * c[j+order],
    // built one differentiation at a time.
    let cols = 4 - order;
    let mut power: Vec<Xf<F>> = Vec::with_capacity(n_seg * cols);
    for i in 0..n_seg {
        let mut work: Vec<Xf<F>> = (0..4).map(|j| Xf::new(coeffs[[i, j]])).collect();
        for _ in 0..order {
            let mut next = Vec::with_capacity(work.len() - 1);
            for (j, &c) in work.iter().enumerate().skip(1) {
                let factor = F::from_usize(j).ok_or_else(|| {
                    InterpolateError::ComputationError(
                        "Failed to convert derivative factor to float".to_string(),
                    )
                })?;
                next.push(c * Xf::new(factor));
            }
            work = next;
        }
        power.extend(work);
    }
    PiecewisePolynomial::from_power_basis(breakpoints.clone(), power, n_seg, cols)
}

// ---------------------------------------------------------------------------
// CubicSpline<F> implementation
// ---------------------------------------------------------------------------

use crate::spline::CubicSpline;

impl<F: InterpolationFloat> Differentiable for CubicSpline<F> {
    type Derivative = PiecewisePolynomial<F>;

    /// The same piecewise polynomial as `spline_calculus::spline_derivative(self, order)`.
    fn derivative(&self, order: usize) -> InterpolateResult<PiecewisePolynomial<F>> {
        crate::spline_calculus::spline_derivative(self, order)
    }
}

// ---------------------------------------------------------------------------
// AkimaSpline<F> implementation (colocated here; accesses via pub(crate) accessors)
// ---------------------------------------------------------------------------

use crate::advanced::akima::AkimaSpline;

impl<F: InterpolationFloat> Differentiable for AkimaSpline<F> {
    type Derivative = PiecewisePolynomial<F>;

    fn derivative(&self, order: usize) -> InterpolateResult<PiecewisePolynomial<F>> {
        let (breakpoints, rows) = self.scaled_power_coefficients();
        piecewise_cubic_from_scaled(breakpoints, &rows).differentiate(order)
    }
}

// ---------------------------------------------------------------------------
// PchipInterpolator implementation (generic F)
// ---------------------------------------------------------------------------

use crate::interp1d::pchip::PchipInterpolator;
use scirs2_core::numeric::FromPrimitive;

impl<F: InterpolationFloat + FromPrimitive> Differentiable for PchipInterpolator<F> {
    type Derivative = PiecewisePolynomial<F>;

    fn derivative(&self, order: usize) -> InterpolateResult<PiecewisePolynomial<F>> {
        // The Hermite pieces in their scaled power form (no division by a power of h)
        let (breakpoints, rows) = self.scaled_power_coefficients();
        piecewise_cubic_from_scaled(breakpoints, &rows).differentiate(order)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::bspline::BSpline;
    use crate::bspline_modules::ExtrapolateMode;
    use crate::interp1d::pchip::PchipInterpolator;
    use crate::spline::CubicSpline;
    use scirs2_core::ndarray::array;

    #[test]
    fn bspline_derivative_degree_decrease_by_one() {
        // Cubic B-spline => degree-2 derivative.
        // Use UFCS to avoid ambiguity with BSpline's own evaluate methods.
        let t = array![0.0f64, 0.0, 0.0, 0.0, 1.0, 2.0, 3.0, 3.0, 3.0, 3.0];
        let c = array![0.0f64, 1.0, 2.0, 1.0, 0.0, 1.0];
        let spline = BSpline::new(&t.view(), &c.view(), 3, ExtrapolateMode::Extrapolate)
            .expect("Construction failed");
        let d = Differentiable::derivative(&spline, 1usize).expect("Derivative failed");
        assert_eq!(d.degree(), 2, "degree should decrease by 1");
        assert_eq!(d.coefficients().len(), c.len() - 1);
    }

    #[test]
    fn second_derivative_of_constant_spline_is_zero() {
        let x = array![0.0f64, 1.0, 2.0, 3.0];
        let y = array![5.0f64, 5.0, 5.0, 5.0];
        let spline = CubicSpline::new(&x.view(), &y.view()).expect("Construction failed");
        // UFCS avoids calling CubicSpline::derivative(xnew: F).
        let d2 = Differentiable::derivative(&spline, 2usize).expect("2nd derivative failed");
        for &v in d2.coeffs().iter() {
            assert!(v.abs() < 1e-10, "Expected zero, got {}", v);
        }
    }

    #[test]
    fn cubic_spline_derivative_matches_analytic_for_x_cubed() {
        // f(x) = x^3; f'(x) = 3x^2; sample at {0,1,2,3}
        let x = array![0.0f64, 1.0, 2.0, 3.0];
        let y = array![0.0f64, 1.0, 8.0, 27.0];
        let spline = CubicSpline::new(&x.view(), &y.view()).expect("Construction failed");
        let d1 = Differentiable::derivative(&spline, 1usize).expect("1st derivative failed");
        // Check finite-difference agreement at interior points.
        for xi in [0.5, 1.0, 1.5, 2.0, 2.5] {
            let h = 1e-6;
            let fd = (spline.evaluate(xi + h).expect("eval+h")
                - spline.evaluate(xi - h).expect("eval-h"))
                / (2.0 * h);
            let symbolic = d1.evaluate(xi).expect("symbolic eval");
            assert!(
                (symbolic - fd).abs() < 1e-4,
                "xi={xi}: symbolic={symbolic}, fd={fd}"
            );
        }
    }

    #[test]
    fn pchip_derivative_preserves_monotonicity() {
        let x = array![0.0f64, 1.0, 2.0, 3.0, 4.0];
        let y = array![0.0f64, 1.0, 2.0, 3.0, 4.0]; // strictly increasing linear
        let pchip =
            PchipInterpolator::new(&x.view(), &y.view(), false).expect("Construction failed");
        let d1 = Differentiable::derivative(&pchip, 1usize).expect("1st derivative failed");
        for xi in [0.5f64, 1.5, 2.5, 3.5] {
            let v = d1.evaluate(xi).expect("eval");
            assert!((v - 1.0).abs() < 1e-10, "xi={xi}: derivative={v}");
        }
    }

    #[test]
    fn bspline_derivative_above_degree_is_the_zero_function() {
        // quadratic spline: derivative(3) used to return the 2nd derivative
        let t = array![0.0f64, 0.0, 0.0, 1.0, 1.0, 1.0];
        let c = array![1.0f64, 2.0, 4.0];
        let spline = BSpline::new(&t.view(), &c.view(), 2, ExtrapolateMode::Extrapolate)
            .expect("Construction failed");
        for order in [3usize, 4, 7] {
            let d = Differentiable::derivative(&spline, order).expect("Derivative failed");
            for x in [0.0, 0.25, 1.0, 1.7] {
                assert_eq!(d.evaluate(x).expect("eval"), 0.0, "order {order} x {x}");
            }
        }
        // SciPy 1.17.0: BSpline(t, c, 2).derivative(1)(0.25) = 2.5
        let d1 = Differentiable::derivative(&spline, 1).expect("Derivative failed");
        assert!((d1.evaluate(0.25).expect("eval") - 2.5).abs() < 1e-14);
    }

    /// Knots 1e-17 apart (below the machine epsilon) are not repeated knots.
    /// SciPy 1.17.0: `b = BSpline(1e-17 * [0,0,0,.5,1,1,1], [1,3,2,5], 2)`;
    /// `b.derivative(1)(2.5e-18) = 3e17`, `b.derivative(2)(2.5e-18) = -2e35`,
    /// `b(2.5e-18) = 2.375`, `b.derivative(1)(1e-17) = 1.2e18`.
    #[test]
    fn bspline_derivative_with_tiny_knot_spacing_matches_scipy() {
        let sc = 1e-17f64;
        let t = array![0.0f64, 0.0, 0.0, 0.5 * sc, sc, sc, sc];
        let c = array![1.0f64, 3.0, 2.0, 5.0];
        let spline = BSpline::new(&t.view(), &c.view(), 2, ExtrapolateMode::Extrapolate)
            .expect("Construction failed");
        let x = 0.25 * sc;
        let d1 = Differentiable::derivative(&spline, 1).expect("Derivative failed");
        let d2 = Differentiable::derivative(&spline, 2).expect("Derivative failed");
        let rel = |got: f64, want: f64| ((got - want) / want).abs();
        assert!(rel(d1.evaluate(x).expect("eval"), 3e17) < 1e-12);
        assert!(rel(d2.evaluate(x).expect("eval"), -2e35) < 1e-12);
        assert!(rel(spline.evaluate(x).expect("eval"), 2.375) < 1e-12);
        assert!(rel(d1.evaluate(sc).expect("eval"), 1.2e18) < 1e-12);
    }
}
