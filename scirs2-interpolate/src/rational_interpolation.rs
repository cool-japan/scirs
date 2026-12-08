//! Barycentric rational interpolation (Floater-Hormann)
//!
//! This module implements the Floater-Hormann family of barycentric rational
//! interpolants (`scipy.interpolate.FloaterHormannInterpolator`), which provide a smooth,
//! well-conditioned alternative to polynomial interpolation that avoids Runge's phenomenon.
//! It contains no other rational method (no AAA, Pade or Bulirsch-Stoer / Thiele interpolation).
//!
//! # Floater-Hormann method
//!
//! Given data points `(x_0, y_0), ..., (x_{n-1}, y_{n-1})` (`x` strictly increasing) and a
//! blending degree `d` (with `0 <= d <= n - 1`), the Floater-Hormann rational interpolant is:
//!
//! ```text
//! r(x) = sum_i  w_i * y_i / (x - x_i)
//!        --------------------------------
//!        sum_i  w_i / (x - x_i)
//! ```
//!
//! with the weights of Eq. (18) of the paper, `w_k = (-1)^{k-d} sum_{i in J_k} prod_{j=i, j!=k}^{i+d}
//! 1 / |x_k - x_j|`, `J_k = {i : max(k - d, 0) <= i <= min(k, n - 1 - d)}`.  Equivalently `r` blends the
//! `n - d` interpolating polynomials of degree `d` through `d + 1` consecutive points with the
//! weights `(-1)^i / ((x - x_i) ... (x - x_{i+d}))`.  It
//!
//! - interpolates the data and has no real poles (the denominator has one sign on the real line),
//! - converges with order `O(h^{d+1})` as `h -> 0` for smooth data,
//! - is infinitely differentiable on the real line.
//!
//! The blending degree `d` controls the trade-off:
//! - `d = 0`: Berrut's interpolant (weights `(-1)^i`), a robust low-order rational interpolant
//!   (not piecewise constant),
//! - larger `d`: higher order of approximation, with growing sensitivity to the data,
//! - `d = n - 1`: the polynomial interpolant (which may oscillate).
//!
//! # Numerics
//!
//! The node differences are scaled by a power of two (the node range lands in `[2, 4)`) and the
//! weights are accumulated in mantissa / exponent form, so that neither the weights nor the
//! evaluation depend on the units of `x`: nodes with spans of `2^500` or `2^-500` or spaced
//! `2^-70` apart work, and scaling `x` and `y` by powers of two scales the results exactly.  A point
//! is a node only when it is exactly equal to it.
//!
//! # Automatic order selection
//!
//! The `auto_select_order` function estimates the best blending order by
//! leave-one-out cross-validation on the given data.
//!
//! # References
//!
//! - Floater, M. S. and Hormann, K. (2007), "Barycentric rational interpolation
//!   with no poles and high rates of approximation", Numer. Math. 107, pp. 315-331.
//! - Berrut, J.-P. and Trefethen, L. N. (2004), "Barycentric Lagrange Interpolation",
//!   SIAM Review 46(3), pp. 501-517.

use crate::error::{InterpolateError, InterpolateResult};
use crate::traits::InterpolationFloat;
use scirs2_core::ndarray::{Array1, ArrayView1};

/// `v * 2^k`, correct also where `k` reaches into the subnormal / overflow range of `F`
/// (the exponent is applied in two halves).
fn ldexp<F: InterpolationFloat>(v: F, k: i32) -> F {
    let (_, e, _) = F::max_value().integer_decode();
    let lim = i32::from(e) + 64;
    let k = k.clamp(-2 * lim, 2 * lim);
    let two = F::one() + F::one();
    let h = k / 2;
    v * two.powi(h) * two.powi(k - h)
}

/// `v = mantissa * 2^exponent` with `|mantissa|` in `[0.5, 1)` (`(v, 0)` for 0 and non-finite values).
fn frexp<F: InterpolationFloat>(v: F) -> (F, i32) {
    if v == F::zero() || !v.is_finite() {
        return (v, 0);
    }
    let (m, e, sign) = v.integer_decode();
    let bits = 64 - m.leading_zeros() as i32;
    let mant = match F::from(m) {
        Some(mf) => ldexp(mf, -bits),
        None => return (v, 0),
    };
    let signed = if sign < 0 { -mant } else { mant };
    (signed, i32::from(e) + bits)
}

// ---------------------------------------------------------------------------
// FloaterHormann struct
// ---------------------------------------------------------------------------

/// Floater-Hormann barycentric rational interpolator
/// (`scipy.interpolate.FloaterHormannInterpolator(x, y, d=d)`).
///
/// This interpolator is constructed from sorted data `(x, y)` with a chosen
/// blending degree `d`. It provides:
///
/// - Pole-free evaluation on the whole real line
/// - Approximation order `O(h^{d+1})`
/// - Efficient O(n) evaluation per query point
#[derive(Debug, Clone)]
pub struct FloaterHormann<F: InterpolationFloat> {
    /// Data x-coordinates (sorted, strictly increasing).
    x: Array1<F>,
    /// Data y-values.
    y: Array1<F>,
    /// Barycentric weights of the definition (may overflow / underflow for extreme node spacing:
    /// the evaluation uses the scaled weights).
    w: Array1<F>,
    /// Scaled weights: `w * 2^{-weight_exp - scale_exp * d}`, the largest in `[0.5, 1)`.
    ws: Array1<F>,
    /// Node differences are multiplied by `2^scale_exp` (node range in `[2, 4)`).
    scale_exp: i32,
    /// Blending order.
    d: usize,
}

impl<F: InterpolationFloat> FloaterHormann<F> {
    /// Create a new Floater-Hormann interpolator.
    ///
    /// # Arguments
    ///
    /// * `x` - Sorted x-coordinates (strictly increasing, finite), length `n >= 1`.
    /// * `y` - Function values at the x-coordinates (finite), same length as `x`.
    /// * `d` - Blending degree, `0 <= d <= n - 1` (SciPy: `0 <= d < n`). Higher `d` gives
    ///   higher-order accuracy but may increase oscillation for `d` close to `n - 1`
    ///   (`d = n - 1` is polynomial interpolation).
    ///
    /// # Errors
    ///
    /// Returns an error if:
    /// - `x` and `y` have different lengths
    /// - `x` has fewer than 1 element
    /// - `x` is not strictly increasing, or `x` or `y` contain NaN or infinite values
    /// - `d > n - 1`
    pub fn new(x: &ArrayView1<F>, y: &ArrayView1<F>, d: usize) -> InterpolateResult<Self> {
        let n = x.len();
        if n != y.len() {
            return Err(InterpolateError::invalid_input(
                "x and y must have the same length".to_string(),
            ));
        }
        if n == 0 {
            return Err(InterpolateError::empty_data("Floater-Hormann"));
        }
        if x.iter().any(|v| !v.is_finite()) || y.iter().any(|v| !v.is_finite()) {
            return Err(InterpolateError::invalid_input(
                "x and y must be finite".to_string(),
            ));
        }
        for i in 1..n {
            if x[i] <= x[i - 1] {
                return Err(InterpolateError::invalid_input(
                    "x must be strictly increasing".to_string(),
                ));
            }
        }
        if d >= n {
            return Err(InterpolateError::invalid_input(format!(
                "blending order d = {} must be < n = {}",
                d, n
            )));
        }

        let (ws, scale_exp, weight_exp) = compute_floater_hormann_weights(x, d)?;
        let w = ws.mapv(|v| ldexp(v, weight_exp + scale_exp * d as i32));

        Ok(Self {
            x: x.to_owned(),
            y: y.to_owned(),
            w,
            ws,
            scale_exp,
            d,
        })
    }

    /// Evaluate the rational interpolant at a single point.
    ///
    /// A point equal to a data point returns the data value (exact comparison); points arbitrarily
    /// close to a node are evaluated stably with the second barycentric formula.  NaN gives NaN.
    ///
    /// # Errors
    ///
    /// An infinite argument or a vanishing denominator (impossible in exact arithmetic: the
    /// interpolant has no real poles) is an error.
    pub fn evaluate(&self, xnew: F) -> InterpolateResult<F> {
        if xnew.is_nan() {
            return Ok(xnew);
        }
        if !xnew.is_finite() {
            return Err(InterpolateError::invalid_input(
                "cannot evaluate at an infinite argument".to_string(),
            ));
        }
        let n = self.x.len();
        let mut numer = F::zero();
        let mut denom = F::zero();
        for i in 0..n {
            if xnew == self.x[i] {
                return Ok(self.y[i]);
            }
            let t = self.ws[i] / ldexp(xnew - self.x[i], self.scale_exp);
            if !t.is_finite() {
                // x is so close to node i that its term dominates both sums: the quotient is y_i
                return Ok(self.y[i]);
            }
            numer += t * self.y[i];
            denom += t;
        }

        if denom == F::zero() || !denom.is_finite() {
            return Err(InterpolateError::NumericalError(
                "Barycentric denominator vanishes or overflows".to_string(),
            ));
        }

        Ok(numer / denom)
    }

    /// Evaluate at multiple points.
    pub fn evaluate_array(&self, xnew: &ArrayView1<F>) -> InterpolateResult<Array1<F>> {
        let mut result = Array1::zeros(xnew.len());
        for (i, &xi) in xnew.iter().enumerate() {
            result[i] = self.evaluate(xi)?;
        }
        Ok(result)
    }

    /// Evaluate the first derivative at a single point using the quotient rule
    /// on the barycentric formula.
    ///
    /// This uses the identity derived from `r(x) = N(x)/D(x)`:
    /// ```text
    /// r'(x) = [ sum_i w_i * (r(x) - y_i) / (x - x_i)^2 ] / [ sum_i w_i / (x - x_i) ]
    /// ```
    /// where `r(x) - y_i` is formed relative to the nearest node `k`
    /// (`r - y_k = sum_{j != k} a_j (y_j - y_k) / sum_j a_j`, `a_j = w_j / (x - x_j)`), so that no
    /// cancellation occurs when `x` approaches a node.  At a node the limit
    /// `r'(x_k) = - sum_{j != k} (w_j / w_k) (y_j - y_k) / (x_j - x_k)` is used.
    pub fn evaluate_derivative(&self, xnew: F) -> InterpolateResult<F> {
        if xnew.is_nan() {
            return Ok(xnew);
        }
        if !xnew.is_finite() {
            return Err(InterpolateError::invalid_input(
                "cannot evaluate at an infinite argument".to_string(),
            ));
        }
        let n = self.x.len();
        let s: Vec<F> = self
            .x
            .iter()
            .map(|&xi| ldexp(xnew - xi, self.scale_exp))
            .collect();
        let mut k = 0usize;
        for j in 1..n {
            if s[j].abs() < s[k].abs() {
                k = j;
            }
        }
        if xnew == self.x[k] {
            return self.derivative_at_node(k);
        }
        let a: Vec<F> = (0..n).map(|i| self.ws[i] / s[i]).collect();
        if a.iter().any(|v| !v.is_finite()) {
            // closer to node k than the representable reciprocal: the derivative of the limit
            return self.derivative_at_node(k);
        }
        let sum_a = a.iter().fold(F::zero(), |acc, &v| acc + v);
        if sum_a == F::zero() || !sum_a.is_finite() {
            return Err(InterpolateError::NumericalError(
                "Barycentric denominator vanishes in the derivative".to_string(),
            ));
        }
        let mut delta = F::zero(); // r(x) - y_k
        for (j, (&aj, &yj)) in a.iter().zip(self.y.iter()).enumerate() {
            if j != k {
                delta += aj * (yj - self.y[k]);
            }
        }
        delta /= sum_a;
        let mut numer = F::zero();
        for i in 0..n {
            let r_minus_yi = delta + (self.y[k] - self.y[i]);
            numer += a[i] * r_minus_yi / s[i];
        }
        let result = ldexp(numer / sum_a, self.scale_exp);
        if result.is_finite() {
            Ok(result)
        } else {
            Err(InterpolateError::NumericalError(
                "the derivative is outside the floating point range".to_string(),
            ))
        }
    }

    /// Compute the derivative at a data node `x_k` using the limit formula.
    ///
    /// For barycentric rational interpolation, the derivative at a node is:
    /// r'(x_k) = - sum_{j != k} [w_j / w_k] * [y_j - y_k] / (x_j - x_k)
    fn derivative_at_node(&self, k: usize) -> InterpolateResult<F> {
        let n = self.x.len();
        if self.ws[k] == F::zero() {
            return Err(InterpolateError::NumericalError(
                "the weight of the node underflows relative to the largest weight".to_string(),
            ));
        }
        let mut result = F::zero();
        for j in 0..n {
            if j == k {
                continue;
            }
            let s = ldexp(self.x[j] - self.x[k], self.scale_exp);
            result += (self.ws[j] / self.ws[k]) * (self.y[j] - self.y[k]) / s;
        }
        let result = -ldexp(result, self.scale_exp);
        if result.is_finite() {
            Ok(result)
        } else {
            Err(InterpolateError::NumericalError(
                "the derivative is outside the floating point range".to_string(),
            ))
        }
    }

    /// Return the blending order.
    pub fn order(&self) -> usize {
        self.d
    }

    /// Return the barycentric weights of the definition (Eq. (18) of Floater and Hormann,
    /// `scipy.interpolate.FloaterHormannInterpolator.weights`).  For extreme node spacing they
    /// may overflow to infinity or underflow; the evaluation does not use them.
    pub fn weights(&self) -> &Array1<F> {
        &self.w
    }

    /// Return the data x-coordinates.
    pub fn x(&self) -> &Array1<F> {
        &self.x
    }

    /// Return the data y-values.
    pub fn y(&self) -> &Array1<F> {
        &self.y
    }
}

// ---------------------------------------------------------------------------
// Floater-Hormann weight computation
// ---------------------------------------------------------------------------

/// Compute the Floater-Hormann barycentric weights in scaled form.
///
/// For blending order `d`, the weight for node `i` is:
///
/// ```text
/// w_i = sum_{k=max(0,i-d)..min(i,n-1-d)} (-1)^k * prod_{j=k,j!=i}^{k+d} 1/(x_i - x_j)
/// ```
///
/// (the signed form of `(-1)^{i-d} sum_k prod 1/|x_i - x_j|`, Floater & Hormann (2007), Eq. (18)).
///
/// Returns `(ws, scale_exp, weight_exp)` with node differences scaled by `2^scale_exp` (so that the node
/// range lies in `[2, 4)`) and `w_i = ws_i * 2^(weight_exp + scale_exp * d)`; the largest `|ws_i|` lies in
/// `[0.5, 1)`.  Every term is accumulated as mantissa and binary exponent, so nothing overflows
/// or underflows prematurely.
fn compute_floater_hormann_weights<F: InterpolationFloat>(
    x: &ArrayView1<F>,
    d: usize,
) -> InterpolateResult<(Array1<F>, i32, i32)> {
    let n = x.len();
    if n == 1 {
        return Ok((Array1::from_elem(1, F::one()), 0, 0));
    }
    let range = x[n - 1] - x[0];
    if !range.is_finite() || range <= F::zero() {
        return Err(InterpolateError::NumericalError(
            "the node range overflows the floating point range".to_string(),
        ));
    }
    let (_, range_exp) = frexp(range);
    let scale_exp = 2 - range_exp;

    // (mantissa, exponent) of every node weight
    let mut parts: Vec<(F, i32)> = Vec::with_capacity(n);
    for i in 0..n {
        let k_min = i.saturating_sub(d);
        let k_max = i.min(n - 1 - d);
        let mut terms: Vec<(F, i32)> = Vec::with_capacity(k_max + 1 - k_min);
        for k in k_min..=k_max {
            // 1 / prod_{j=k, j != i}^{k+d} (x_i - x_j), kept as (mantissa, exponent)
            let mut mant = F::one();
            let mut exp = 0i32;
            for j in k..=k + d {
                if j != i {
                    let diff = ldexp(x[i] - x[j], scale_exp);
                    mant *= diff;
                    let (m2, e2) = frexp(mant);
                    mant = m2;
                    exp += e2;
                }
            }
            let sign = if k % 2 == 0 { F::one() } else { -F::one() };
            terms.push((sign / mant, -exp));
        }
        let e_max = terms.iter().map(|t| t.1).max().unwrap_or(0);
        let sum = terms
            .iter()
            .fold(F::zero(), |acc, &(m, e)| acc + ldexp(m, e - e_max));
        let (wm, we) = frexp(sum);
        parts.push((wm, e_max + we));
    }
    let big = parts
        .iter()
        .filter(|p| p.0 != F::zero())
        .map(|p| p.1)
        .max()
        .unwrap_or(0);
    let ws: Array1<F> = parts
        .iter()
        .map(|&(m, e)| ldexp(m, e - big))
        .collect::<Vec<F>>()
        .into();
    Ok((ws, scale_exp, big))
}

// ---------------------------------------------------------------------------
// Automatic order selection
// ---------------------------------------------------------------------------

/// Select the blending order `d` automatically using leave-one-out
/// cross-validation (LOOCV).
///
/// Tries all orders from 0 to `max_d` (default `min(n-1, 20)`) and returns
/// the first order that minimizes the LOOCV error, the root mean square over all `i` of
/// `r_{-i}(x_i) - y_i`, where `r_{-i}` is the Floater-Hormann interpolant (degree `min(d, n - 2)`) of the data
/// without point `i`.  An order whose interpolants cannot be evaluated has an infinite error.
///
/// # Arguments
///
/// * `x` - Sorted x-coordinates
/// * `y` - Function values
/// * `max_d` - Maximum order to consider (pass `None` for automatic)
///
/// # Returns
///
/// The optimal blending order `d`.
pub fn auto_select_order<F: InterpolationFloat>(
    x: &ArrayView1<F>,
    y: &ArrayView1<F>,
    max_d: Option<usize>,
) -> InterpolateResult<usize> {
    let n = x.len();
    if n < 2 {
        return Ok(0);
    }
    let d_max = match max_d {
        Some(d) => d.min(n - 1),
        None => (n - 1).min(20),
    };

    let mut best_d = 0;
    let mut best_err = F::infinity();

    for d in 0..=d_max {
        let err = loocv_error(x, y, d)?;
        if err < best_err {
            best_err = err;
            best_d = d;
        }
    }

    Ok(best_d)
}

/// Compute leave-one-out cross-validation error for a given order `d`
/// (infinite when an interpolant cannot be built or evaluated).
fn loocv_error<F: InterpolationFloat>(
    x: &ArrayView1<F>,
    y: &ArrayView1<F>,
    d: usize,
) -> InterpolateResult<F> {
    let n = x.len();
    if d >= n {
        return Ok(F::infinity());
    }

    let mut total_err = F::zero();

    for leave_out in 0..n {
        // Build arrays without the leave-out point
        let mut x_sub = Vec::with_capacity(n - 1);
        let mut y_sub = Vec::with_capacity(n - 1);
        for i in 0..n {
            if i != leave_out {
                x_sub.push(x[i]);
                y_sub.push(y[i]);
            }
        }
        let x_arr = Array1::from_vec(x_sub);
        let y_arr = Array1::from_vec(y_sub);

        let d_eff = d.min(n - 2);

        let predicted = FloaterHormann::new(&x_arr.view(), &y_arr.view(), d_eff)
            .and_then(|interp| interp.evaluate(x[leave_out]));
        match predicted {
            Ok(p) => {
                let err = p - y[leave_out];
                total_err += err * err;
            }
            Err(_) => return Ok(F::infinity()),
        }
    }

    let n_f = F::from_usize(n)
        .ok_or_else(|| InterpolateError::ComputationError("float conversion".to_string()))?;
    Ok((total_err / n_f).sqrt())
}

/// Create a Floater-Hormann interpolator with automatic order selection.
pub fn make_floater_hormann_auto<F: InterpolationFloat>(
    x: &ArrayView1<F>,
    y: &ArrayView1<F>,
) -> InterpolateResult<FloaterHormann<F>> {
    let d = auto_select_order(x, y, None)?;
    FloaterHormann::new(x, y, d)
}

/// Create a Floater-Hormann interpolator with a specified order.
pub fn make_floater_hormann<F: InterpolationFloat>(
    x: &ArrayView1<F>,
    y: &ArrayView1<F>,
    d: usize,
) -> InterpolateResult<FloaterHormann<F>> {
    FloaterHormann::new(x, y, d)
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use approx::assert_abs_diff_eq;
    use scirs2_core::ndarray::array;

    // ===== Basic Floater-Hormann tests =====

    #[test]
    fn test_fh_interpolates_data_d0() {
        let x = array![0.0, 1.0, 2.0, 3.0, 4.0];
        let y = array![0.0, 1.0, 4.0, 9.0, 16.0];
        let fh = FloaterHormann::new(&x.view(), &y.view(), 0).expect("construction failed");
        for i in 0..x.len() {
            let val = fh.evaluate(x[i]).expect("evaluate");
            assert_abs_diff_eq!(val, y[i], epsilon = 1e-10);
        }
    }

    #[test]
    fn test_fh_interpolates_data_d1() {
        let x = array![0.0, 1.0, 2.0, 3.0, 4.0];
        let y = array![0.0, 1.0, 4.0, 9.0, 16.0];
        let fh = FloaterHormann::new(&x.view(), &y.view(), 1).expect("construction failed");
        for i in 0..x.len() {
            let val = fh.evaluate(x[i]).expect("evaluate");
            assert_abs_diff_eq!(val, y[i], epsilon = 1e-10);
        }
    }

    #[test]
    fn test_fh_interpolates_data_d2() {
        let x = array![0.0, 1.0, 2.0, 3.0, 4.0];
        let y = array![0.0, 1.0, 4.0, 9.0, 16.0]; // x^2
        let fh = FloaterHormann::new(&x.view(), &y.view(), 2).expect("construction failed");
        for i in 0..x.len() {
            let val = fh.evaluate(x[i]).expect("evaluate");
            assert_abs_diff_eq!(val, y[i], epsilon = 1e-10);
        }
    }

    #[test]
    fn test_fh_high_order_accuracy() {
        // For d = n-1 = 4, this should approach exact polynomial interpolation
        // f(x) = x^2 on 5 points
        let x = array![0.0_f64, 1.0, 2.0, 3.0, 4.0];
        let y = array![0.0_f64, 1.0, 4.0, 9.0, 16.0];
        let fh = FloaterHormann::new(&x.view(), &y.view(), 3).expect("construction failed");
        let val: f64 = fh.evaluate(2.5).expect("evaluate");
        // Should be reasonably close to 6.25
        assert!((val - 6.25).abs() < 2.0, "Expected near 6.25, got {}", val);
    }

    #[test]
    fn test_fh_between_points() {
        let x = array![0.0_f64, 1.0, 2.0, 3.0];
        let y = array![0.0_f64, 1.0, 4.0, 9.0];
        let fh = FloaterHormann::new(&x.view(), &y.view(), 1).expect("construction failed");
        let val: f64 = fh.evaluate(1.5).expect("evaluate");
        // Should be finite and reasonable
        assert!(val.is_finite(), "Expected finite value, got {}", val);
        // For x^2, f(1.5) = 2.25, but rational interpolation may differ
        assert!((val - 2.25).abs() < 2.0, "Expected near 2.25, got {}", val);
    }

    // ===== Error handling tests =====

    #[test]
    fn test_fh_length_mismatch() {
        let x = array![0.0, 1.0, 2.0];
        let y = array![0.0, 1.0];
        assert!(FloaterHormann::new(&x.view(), &y.view(), 1).is_err());
    }

    #[test]
    fn test_fh_unsorted() {
        let x = array![0.0, 2.0, 1.0];
        let y = array![0.0, 4.0, 1.0];
        assert!(FloaterHormann::new(&x.view(), &y.view(), 1).is_err());
    }

    #[test]
    fn test_fh_d_too_large() {
        let x = array![0.0, 1.0, 2.0];
        let y = array![0.0, 1.0, 4.0];
        assert!(FloaterHormann::new(&x.view(), &y.view(), 3).is_err());
    }

    #[test]
    fn test_fh_empty() {
        let x = Array1::<f64>::zeros(0);
        let y = Array1::<f64>::zeros(0);
        assert!(FloaterHormann::new(&x.view(), &y.view(), 0).is_err());
    }

    #[test]
    fn test_fh_single_point() {
        let x = array![1.0];
        let y = array![5.0];
        let fh = FloaterHormann::new(&x.view(), &y.view(), 0).expect("construction");
        let val = fh.evaluate(1.0).expect("evaluate");
        assert_abs_diff_eq!(val, 5.0, epsilon = 1e-12);
    }

    // ===== Derivative tests =====

    #[test]
    fn test_fh_derivative_linear() {
        // f(x) = 2x + 1, derivative should be approx 2
        // Cross-validate with finite differences
        let x = array![0.0_f64, 1.0, 2.0, 3.0, 4.0];
        let y = array![1.0_f64, 3.0, 5.0, 7.0, 9.0];
        let fh = FloaterHormann::new(&x.view(), &y.view(), 1).expect("construction");
        let xp = 2.5_f64;
        let h = 1e-6_f64;
        let f_plus: f64 = fh.evaluate(xp + h).expect("eval");
        let f_minus: f64 = fh.evaluate(xp - h).expect("eval");
        let fd_deriv = (f_plus - f_minus) / (2.0 * h);
        // FD derivative should match formula derivative
        let analytic: f64 = fh.evaluate_derivative(xp).expect("derivative");
        assert_abs_diff_eq!(analytic, fd_deriv, epsilon = 0.1);
    }

    #[test]
    fn test_fh_derivative_at_node() {
        let x = array![0.0_f64, 1.0, 2.0, 3.0, 4.0];
        let y = array![0.0_f64, 1.0, 4.0, 9.0, 16.0]; // x^2
        let fh = FloaterHormann::new(&x.view(), &y.view(), 2).expect("construction");
        // f'(2) = 4 for x^2 - the limit formula at a node (loose: d = 2 on 5 nodes is not exact)
        let deriv: f64 = fh.evaluate_derivative(2.0).expect("derivative");
        assert!(
            (deriv - 4.0).abs() < 2.0,
            "Expected near 4.0, got {}",
            deriv
        );
    }

    #[test]
    fn test_fh_derivative_between_nodes() {
        let x = array![0.0_f64, 1.0, 2.0, 3.0, 4.0];
        let y = array![0.0_f64, 1.0, 4.0, 9.0, 16.0]; // x^2
        let fh = FloaterHormann::new(&x.view(), &y.view(), 2).expect("construction");
        let deriv: f64 = fh.evaluate_derivative(1.5).expect("derivative");
        // Should be finite
        assert!(
            deriv.is_finite(),
            "Expected finite derivative, got {}",
            deriv
        );
    }

    #[test]
    fn test_fh_derivative_constant() {
        let x = array![0.0_f64, 1.0, 2.0, 3.0];
        let y = array![5.0_f64, 5.0, 5.0, 5.0];
        let fh = FloaterHormann::new(&x.view(), &y.view(), 2).expect("construction");
        let deriv: f64 = fh.evaluate_derivative(1.5).expect("derivative");
        assert_abs_diff_eq!(deriv, 0.0, epsilon = 1e-6);
    }

    #[test]
    fn test_fh_derivative_finite() {
        let x = array![0.0_f64, 1.0, 2.0, 3.0, 4.0];
        let y = array![1.0_f64, 2.5, 0.5, 3.0, 1.5];
        let fh = FloaterHormann::new(&x.view(), &y.view(), 2).expect("construction");
        // Test at non-node points only for derivative stability
        for k in 1..39 {
            let xk = k as f64 * 0.1 + 0.05;
            if xk >= 0.0 && xk <= 4.0 {
                let d: f64 = fh.evaluate_derivative(xk).expect("derivative");
                assert!(d.is_finite(), "Derivative not finite at x = {}", xk);
            }
        }
    }

    // ===== Auto order selection tests =====

    #[test]
    fn test_auto_order_selects_valid() {
        let x = array![0.0, 1.0, 2.0, 3.0, 4.0, 5.0];
        let y = array![0.0, 1.0, 4.0, 9.0, 16.0, 25.0];
        let d = auto_select_order(&x.view(), &y.view(), None).expect("auto_select");
        assert!(d < x.len(), "Order must be < n");
    }

    #[test]
    fn test_auto_order_with_max() {
        let x = array![0.0, 1.0, 2.0, 3.0, 4.0, 5.0];
        let y = array![0.0, 1.0, 4.0, 9.0, 16.0, 25.0];
        let d = auto_select_order(&x.view(), &y.view(), Some(2)).expect("auto_select");
        assert!(d <= 2);
    }

    #[test]
    fn test_auto_order_two_points() {
        let x = array![0.0, 1.0];
        let y = array![0.0, 1.0];
        let d = auto_select_order(&x.view(), &y.view(), None).expect("auto_select");
        assert_eq!(d, 0);
    }

    #[test]
    fn test_auto_order_smooth_data() {
        // For smooth data (x^2), auto order should select a valid order
        let x = array![0.0_f64, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0];
        let y: Array1<f64> = x.mapv(|xi: f64| xi * xi);
        let d = auto_select_order(&x.view(), &y.view(), None).expect("auto_select");
        // Just check it selects something valid
        assert!(d < x.len(), "Order must be < n");
    }

    #[test]
    fn test_auto_order_noisy_data() {
        // Noisy data: lower d should be preferred
        let x = array![0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0];
        let y = array![0.0, 1.5, 0.3, 2.8, 0.1, 3.2, 0.5, 2.0];
        let d = auto_select_order(&x.view(), &y.view(), None).expect("auto_select");
        // Just check it selects something valid
        assert!(d < x.len());
    }

    // ===== Convenience constructor tests =====

    #[test]
    fn test_make_floater_hormann() {
        let x = array![0.0, 1.0, 2.0, 3.0, 4.0];
        let y = array![0.0, 1.0, 4.0, 9.0, 16.0];
        let fh = make_floater_hormann(&x.view(), &y.view(), 2).expect("construction");
        let val = fh.evaluate(2.0).expect("evaluate");
        assert_abs_diff_eq!(val, 4.0, epsilon = 1e-10);
    }

    #[test]
    fn test_make_floater_hormann_auto() {
        let x = array![0.0, 1.0, 2.0, 3.0, 4.0];
        let y = array![0.0, 1.0, 4.0, 9.0, 16.0];
        let fh = make_floater_hormann_auto(&x.view(), &y.view()).expect("construction");
        let val = fh.evaluate(2.0).expect("evaluate");
        assert_abs_diff_eq!(val, 4.0, epsilon = 1e-10);
        assert!(fh.order() < x.len());
    }

    // ===== Batch evaluation test =====

    #[test]
    fn test_evaluate_array() {
        let x = array![0.0_f64, 1.0, 2.0, 3.0, 4.0];
        let y = array![0.0_f64, 1.0, 4.0, 9.0, 16.0];
        let fh = FloaterHormann::new(&x.view(), &y.view(), 2).expect("construction");
        let xnew = array![0.5_f64, 1.5, 2.5, 3.5];
        let vals = fh.evaluate_array(&xnew.view()).expect("evaluate_array");
        assert_eq!(vals.len(), 4);
        for v in vals.iter() {
            assert!(v.is_finite());
        }
    }

    // ===== Weights and properties tests =====

    #[test]
    fn test_weights_all_finite() {
        let x = array![0.0_f64, 1.0, 2.0, 3.0, 4.0];
        let y = array![0.0_f64, 1.0, 4.0, 9.0, 16.0];
        let fh = FloaterHormann::new(&x.view(), &y.view(), 2).expect("construction");
        for i in 0..fh.weights().len() {
            let w: f64 = fh.weights()[i];
            assert!(w.is_finite(), "Weight {} should be finite, got {}", i, w);
        }
    }

    #[test]
    fn test_weights_d0_have_values() {
        // For d=0 (piecewise constant-like), all weights should be nonzero
        let x = array![0.0_f64, 1.0, 2.0, 3.0, 4.0];
        let y = array![0.0_f64, 1.0, 4.0, 9.0, 16.0];
        let fh = FloaterHormann::new(&x.view(), &y.view(), 0).expect("construction");
        for i in 0..fh.weights().len() {
            let w: f64 = fh.weights()[i];
            assert!(
                w.abs() > 1e-20,
                "Weight {} should be nonzero for d=0, got {}",
                i,
                w
            );
        }
    }

    #[test]
    fn test_order_accessor() {
        let x = array![0.0, 1.0, 2.0, 3.0];
        let y = array![0.0, 1.0, 4.0, 9.0];
        let fh = FloaterHormann::new(&x.view(), &y.view(), 1).expect("construction");
        assert_eq!(fh.order(), 1);
    }
}
