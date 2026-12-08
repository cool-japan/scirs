//! Hermite-Birkhoff Interpolation
//!
//! Generalized Hermite interpolation that matches function values and
//! selected derivatives at specified points. Unlike standard Hermite
//! interpolation which requires consecutive derivatives at each point,
//! Hermite-Birkhoff interpolation allows arbitrary derivative orders
//! to be specified independently at each node.
//!
//! ## Mathematical Background
//!
//! Given `n` nodes `x_0, x_1, ..., x_{n-1}` and an incidence matrix `E`
//! where `E[i][j] = 1` means the `j`-th derivative at node `x_i` is
//! specified, the interpolant is a polynomial `P(x)` of degree at most
//! `N - 1` (where `N` is the total number of conditions) satisfying:
//!
//! ```text
//! P^{(j)}(x_i) = y_{i,j}   for all (i,j) with E[i][j] = 1
//! ```
//!
//! The polynomial is unique when the `N x N` collocation matrix is nonsingular; a singular
//! condition set (Polya condition violated, repeated or dependent conditions) is an error.  For the
//! standard Hermite case (consecutive derivatives `0..m_i` at every node) the result is
//! `scipy.interpolate.KroghInterpolator` data.
//!
//! ## Polya Conditions
//!
//! For the Hermite-Birkhoff problem to be solvable, the Polya conditions
//! must be satisfied: for each `k = 0, 1, ..., N-1`, the number of
//! specified conditions of derivative order `<= k` must be `>= k + 1`.  They are necessary, not
//! sufficient: `f(0), f'(1), f(2)` satisfies them and is singular (degree 2 cannot match three
//! independent values of that kind).
//!
//! ## Numerics
//!
//! The collocation system is solved in the Chebyshev basis of the shifted, scaled variable
//! `u = (x - s) / r` (`s` the midpoint and `r` the half width of the node range, so that the nodes
//! lie in `[-1, 1]`) with row equilibration and LU with partial pivoting.  Compared with the
//! monomial basis about 0 this removes the dependence on the position and units of the nodes: the
//! result is invariant under scaling the points by `2^a` and the values by `2^b` (with
//! `y_{i,j} -> 2^{b - a j} y_{i,j}`) bit for bit.  A pivot below `64 N eps` of the (equilibrated)
//! column magnitude means that the collocation matrix is singular to working precision and is
//! reported as an error.

use crate::error::{InterpolateError, InterpolateResult};
use std::cmp::Ordering;

/// Represents a single interpolation condition: at a given point,
/// match a specific derivative order to a given value.
#[derive(Debug, Clone)]
pub struct InterpolationCondition {
    /// The point at which the condition applies.
    pub point: f64,
    /// The derivative order (0 = function value, 1 = first derivative, etc.).
    pub derivative_order: usize,
    /// The value that the derivative should take at this point.
    pub value: f64,
}

/// A Hermite-Birkhoff interpolator.
///
/// After fitting, this stores a polynomial that satisfies the given
/// interpolation conditions (function values and/or derivatives at
/// specified points).
///
/// # Examples
///
/// ```rust
/// use scirs2_interpolate::hermite_birkhoff::{HermiteBirkhoff, InterpolationCondition};
///
/// // Match value and first derivative at two points
/// let conditions = vec![
///     InterpolationCondition { point: 0.0, derivative_order: 0, value: 0.0 },
///     InterpolationCondition { point: 0.0, derivative_order: 1, value: 1.0 },
///     InterpolationCondition { point: 1.0, derivative_order: 0, value: 1.0 },
///     InterpolationCondition { point: 1.0, derivative_order: 1, value: 1.0 },
/// ];
///
/// let interp = HermiteBirkhoff::fit(&conditions).expect("should fit");
/// let val = interp.evaluate(0.5).expect("should evaluate");
/// // The polynomial should pass through (0, 0) and (1, 1)
/// assert!((interp.evaluate(0.0).expect("test") - 0.0).abs() < 1e-10);
/// assert!((interp.evaluate(1.0).expect("test") - 1.0).abs() < 1e-10);
/// ```
pub struct HermiteBirkhoff {
    /// Polynomial coefficients in monomial basis: c[0] + c[1]*x + c[2]*x^2 + ...
    coefficients: Vec<f64>,
    /// Chebyshev coefficients `b_m` of `P(x) = sum_m b_m T_m(u)`, `u = (x - shift) / scale`.
    cheb: Vec<f64>,
    shift: f64,
    scale: f64,
}

/// Check Polya conditions for the Hermite-Birkhoff problem.
///
/// The Polya conditions are necessary for solvability:
/// for each `k = 0, 1, ..., N-1`, the count of conditions with
/// derivative order `<= k` must be `>= k + 1`.
///
/// Returns `Ok(())` if conditions are satisfied, or an error describing
/// which condition fails.
pub fn check_polya_conditions(conditions: &[InterpolationCondition]) -> InterpolateResult<()> {
    let n = conditions.len();
    if n == 0 {
        return Err(InterpolateError::InsufficientData(
            "at least one condition is required".to_string(),
        ));
    }

    let max_deriv = conditions
        .iter()
        .map(|c| c.derivative_order)
        .max()
        .unwrap_or(0);

    for k in 0..n {
        let count = conditions
            .iter()
            .filter(|c| c.derivative_order <= k)
            .count();
        if count < k + 1 && k <= max_deriv {
            return Err(InterpolateError::InvalidValue(format!(
                "Polya condition violated: for k={}, need at least {} conditions \
                 with derivative order <= {}, but only {} found",
                k,
                k + 1,
                k,
                count
            )));
        }
    }

    Ok(())
}

/// Table `t[k][m] = T_m^{(k)}(u)` of the derivatives of the Chebyshev polynomials of the first
/// kind, `k = 0..=max_order`, `m = 0..n`, from
/// `T_{m+1}^{(k)} = 2 u T_m^{(k)} + 2 k T_m^{(k-1)} - T_{m-1}^{(k)}`.
fn chebyshev_derivative_table(u: f64, n: usize, max_order: usize) -> Vec<Vec<f64>> {
    let mut table = vec![vec![0.0_f64; n]; max_order + 1];
    for (k, row) in table.iter_mut().enumerate() {
        if n > 0 {
            row[0] = if k == 0 { 1.0 } else { 0.0 };
        }
        if n > 1 {
            row[1] = match k {
                0 => u,
                1 => 1.0,
                _ => 0.0,
            };
        }
    }
    for m in 1..n.saturating_sub(1) {
        for k in 0..=max_order {
            let lower = if k > 0 { table[k - 1][m] } else { 0.0 };
            table[k][m + 1] = 2.0 * u * table[k][m] + 2.0 * (k as f64) * lower - table[k][m - 1];
        }
    }
    table
}

/// Solve the dense system `a x = b` (row-major `n x n`) by LU with partial pivoting.  A pivot below
/// `64 n eps` times the largest entry of its (original) column is a singular matrix.  The rows
/// must have been equilibrated by the caller.
fn solve_system(a: &[Vec<f64>], b: &[f64]) -> InterpolateResult<Vec<f64>> {
    let n = b.len();
    if n == 0 {
        return Ok(vec![]);
    }
    let mut aug: Vec<Vec<f64>> = Vec::with_capacity(n);
    for i in 0..n {
        let mut row = Vec::with_capacity(n + 1);
        row.extend_from_slice(&a[i]);
        row.push(b[i]);
        aug.push(row);
    }
    let col_scale: Vec<f64> = (0..n)
        .map(|j| (0..n).fold(0.0_f64, |m, i| m.max(a[i][j].abs())))
        .collect();
    let tol_factor = 64.0 * n as f64 * f64::EPSILON;

    for col in 0..n {
        let mut max_abs = aug[col][col].abs();
        let mut max_row = col;
        for (row, r) in aug.iter().enumerate().skip(col + 1) {
            let abs_val = r[col].abs();
            if abs_val > max_abs {
                max_abs = abs_val;
                max_row = row;
            }
        }
        // a NaN pivot is rejected as well
        if max_abs.is_nan() || max_abs <= tol_factor * col_scale[col] {
            return Err(InterpolateError::LinalgError(
                "singular system in Hermite-Birkhoff interpolation (the conditions are dependent \
                 or incompatible: the collocation matrix is singular to working precision)"
                    .to_string(),
            ));
        }
        if max_row != col {
            aug.swap(col, max_row);
        }
        let pivot_row: Vec<f64> = aug[col][col..].to_vec();
        let pivot = pivot_row[0];
        for row in aug.iter_mut().skip(col + 1) {
            let factor = row[col] / pivot;
            if factor != 0.0 {
                for (dst, &src) in row[col..].iter_mut().zip(&pivot_row) {
                    *dst -= factor * src;
                }
            }
        }
    }

    let mut x = vec![0.0; n];
    for i in (0..n).rev() {
        let mut sum = aug[i][n];
        for j in (i + 1)..n {
            sum -= aug[i][j] * x[j];
        }
        x[i] = sum / aug[i][i];
    }
    Ok(x)
}

/// Monomial coefficients (in `x`) of `sum_m b_m T_m((x - shift) / scale)`.
fn monomial_coefficients(cheb: &[f64], shift: f64, scale: f64) -> Vec<f64> {
    let n = cheb.len();
    // Chebyshev -> monomial in u: T_{m+1} = 2 u T_m - T_{m-1}
    let mut in_u = vec![0.0_f64; n];
    let mut t_prev = vec![0.0_f64; n];
    let mut t_curr = vec![0.0_f64; n];
    t_prev[0] = 1.0;
    in_u[0] += cheb[0] * 1.0;
    if n > 1 {
        t_curr[1] = 1.0;
        in_u[1] += cheb[1];
    }
    for (m, &cm) in cheb.iter().enumerate().skip(2) {
        let mut t_next = vec![0.0_f64; n];
        for k in 0..n - 1 {
            t_next[k + 1] += 2.0 * t_curr[k];
        }
        for k in 0..n {
            t_next[k] -= t_prev[k];
        }
        for k in 0..n {
            in_u[k] += cm * t_next[k];
        }
        t_prev = t_curr;
        t_curr = t_next;
    }
    // u = (x - shift) / scale: sum_k a_k u^k = sum_k a_k scale^{-k} (x - shift)^k, binomial expansion
    let mut out = vec![0.0_f64; n];
    let mut binom_row = vec![1.0_f64];
    for (k, &a_k) in in_u.iter().enumerate() {
        let factor = a_k / scale.powi(k as i32);
        // (x - shift)^k = sum_j binom(k, j) x^j (-shift)^{k-j}
        for (j, &bj) in binom_row.iter().enumerate() {
            out[j] += factor * bj * (-shift).powi((k - j) as i32);
        }
        // next row of Pascal's triangle
        let mut next = vec![1.0_f64; binom_row.len() + 1];
        for j in 1..binom_row.len() {
            next[j] = binom_row[j - 1] + binom_row[j];
        }
        binom_row = next;
    }
    out
}

impl HermiteBirkhoff {
    /// Fit a Hermite-Birkhoff interpolant to the given conditions.
    ///
    /// Each condition specifies a point, a derivative order, and a value.
    /// The resulting polynomial has degree at most `N - 1` where `N` is
    /// the number of conditions.
    ///
    /// # Arguments
    ///
    /// * `conditions` - A slice of interpolation conditions specifying
    ///   function values and/or derivatives at various points.
    ///
    /// # Errors
    ///
    /// Returns an error if:
    /// - No conditions are provided
    /// - A point or value is not finite, or the same derivative is given twice at a point
    /// - The Polya conditions are violated
    /// - The collocation matrix is singular (dependent conditions)
    pub fn fit(conditions: &[InterpolationCondition]) -> InterpolateResult<Self> {
        let n = conditions.len();
        if n == 0 {
            return Err(InterpolateError::InsufficientData(
                "at least one interpolation condition is required".to_string(),
            ));
        }
        if conditions
            .iter()
            .any(|c| !c.point.is_finite() || !c.value.is_finite())
        {
            return Err(InterpolateError::InvalidInput {
                message: "Hermite-Birkhoff conditions must have finite points and values"
                    .to_string(),
            });
        }
        // the same (point, order) twice: the collocation matrix has two equal rows
        let mut order: Vec<usize> = (0..n).collect();
        order.sort_by(|&a, &b| {
            conditions[a]
                .point
                .partial_cmp(&conditions[b].point)
                .unwrap_or(Ordering::Equal)
                .then(
                    conditions[a]
                        .derivative_order
                        .cmp(&conditions[b].derivative_order),
                )
        });
        for pair in order.windows(2) {
            let (p, q) = (&conditions[pair[0]], &conditions[pair[1]]);
            if p.point == q.point && p.derivative_order == q.derivative_order {
                return Err(InterpolateError::InvalidInput {
                    message: format!(
                        "the condition on derivative {} at x = {} is given twice",
                        p.derivative_order, p.point
                    ),
                });
            }
        }
        check_polya_conditions(conditions)?;

        let lo = conditions.iter().fold(f64::INFINITY, |m, c| m.min(c.point));
        let hi = conditions
            .iter()
            .fold(f64::NEG_INFINITY, |m, c| m.max(c.point));
        let shift = 0.5 * lo + 0.5 * hi;
        let half = 0.5 * hi - 0.5 * lo;
        let scale = if half > 0.0 { half } else { 1.0 };
        let max_order = conditions
            .iter()
            .map(|c| c.derivative_order)
            .max()
            .unwrap_or(0);

        // Row i: sum_m b_m T_m^{(j_i)}(u_i) = y_i r^{j_i}   (P^{(j)}(x) = r^{-j} sum_m b_m T_m^{(j)}(u)),
        // equilibrated by the largest entry of the row.
        let mut matrix: Vec<Vec<f64>> = Vec::with_capacity(n);
        let mut rhs: Vec<f64> = Vec::with_capacity(n);
        for cond in conditions {
            let u = (cond.point - shift) / scale;
            let table = chebyshev_derivative_table(u, n, max_order.min(n));
            let j = cond.derivative_order;
            let mut row: Vec<f64> = if j < table.len() {
                table[j].clone()
            } else {
                vec![0.0; n]
            };
            let mut value = cond.value * scale.powi(j as i32);
            let big = row.iter().fold(0.0_f64, |m, v| m.max(v.abs()));
            if !big.is_finite() || big <= 0.0 || !value.is_finite() {
                return Err(InterpolateError::LinalgError(
                    "singular system in Hermite-Birkhoff interpolation (a condition involves a \
                     derivative of order at least the number of conditions, or overflows)"
                        .to_string(),
                ));
            }
            for v in row.iter_mut() {
                *v /= big;
            }
            value /= big;
            matrix.push(row);
            rhs.push(value);
        }

        let cheb = solve_system(&matrix, &rhs)?;
        let coefficients = monomial_coefficients(&cheb, shift, scale);

        Ok(HermiteBirkhoff {
            coefficients,
            cheb,
            shift,
            scale,
        })
    }

    /// Fit using the explicit specification of points, derivative orders, and values.
    ///
    /// This is a convenience method that builds conditions from parallel arrays.
    ///
    /// # Arguments
    ///
    /// * `points` - The interpolation nodes.
    /// * `derivative_orders` - The derivative order for each condition.
    /// * `values` - The target values for each condition.
    ///
    /// All three slices must have the same length.
    pub fn fit_from_arrays(
        points: &[f64],
        derivative_orders: &[usize],
        values: &[f64],
    ) -> InterpolateResult<Self> {
        if points.len() != derivative_orders.len() || points.len() != values.len() {
            return Err(InterpolateError::DimensionMismatch(format!(
                "points ({}), derivative_orders ({}), and values ({}) must have the same length",
                points.len(),
                derivative_orders.len(),
                values.len()
            )));
        }

        let conditions: Vec<InterpolationCondition> = points
            .iter()
            .zip(derivative_orders.iter())
            .zip(values.iter())
            .map(|((&p, &d), &v)| InterpolationCondition {
                point: p,
                derivative_order: d,
                value: v,
            })
            .collect();

        Self::fit(&conditions)
    }

    /// Evaluate the interpolating polynomial at `x` (Clenshaw recurrence in the Chebyshev
    /// basis of the scaled variable).
    pub fn evaluate(&self, x: f64) -> InterpolateResult<f64> {
        if self.cheb.is_empty() {
            return Err(InterpolateError::InvalidState(
                "interpolator has no coefficients".to_string(),
            ));
        }
        let u = (x - self.shift) / self.scale;
        let n = self.cheb.len();
        // Clenshaw: b_k = c_k + 2 u b_{k+1} - b_{k+2}; P = c_0 + u b_1 - b_2
        let mut b1 = 0.0_f64;
        let mut b2 = 0.0_f64;
        for k in (1..n).rev() {
            let b0 = self.cheb[k] + 2.0 * u * b1 - b2;
            b2 = b1;
            b1 = b0;
        }
        Ok(self.cheb[0] + u * b1 - b2)
    }

    /// Evaluate the `k`-th derivative of the interpolating polynomial at `x`.
    pub fn evaluate_derivative(&self, x: f64, k: usize) -> InterpolateResult<f64> {
        if self.cheb.is_empty() {
            return Err(InterpolateError::InvalidState(
                "interpolator has no coefficients".to_string(),
            ));
        }
        if k == 0 {
            return self.evaluate(x);
        }
        let n = self.cheb.len();
        if k >= n {
            return Ok(0.0);
        }
        let u = (x - self.shift) / self.scale;
        let table = chebyshev_derivative_table(u, n, k);
        let result: f64 = self
            .cheb
            .iter()
            .zip(&table[k])
            .skip(k)
            .map(|(c, t)| c * t)
            .sum();
        Ok(result / self.scale.powi(k as i32))
    }

    /// Return the polynomial degree.
    pub fn degree(&self) -> usize {
        if self.coefficients.is_empty() {
            0
        } else {
            self.coefficients.len() - 1
        }
    }

    /// Return the polynomial coefficients (monomial basis in `x`, lowest degree first).
    ///
    /// These are obtained by expanding the internal Chebyshev representation; they are exactly as
    /// well determined as the problem allows (for nodes far from the origin or many conditions the
    /// monomial coefficients are ill-conditioned, [`evaluate`](Self::evaluate) is not affected).
    pub fn coefficients(&self) -> &[f64] {
        &self.coefficients
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_standard_hermite_value_and_derivative() {
        // Match value + first derivative at two points
        // f(0) = 0, f'(0) = 1, f(1) = 0, f'(1) = -1
        // This is satisfied by f(x) = x(1-x) = x - x^2 => f'(x) = 1 - 2x
        // f(0) = 0, f'(0) = 1, f(1) = 0, f'(1) = -1
        let conditions = vec![
            InterpolationCondition {
                point: 0.0,
                derivative_order: 0,
                value: 0.0,
            },
            InterpolationCondition {
                point: 0.0,
                derivative_order: 1,
                value: 1.0,
            },
            InterpolationCondition {
                point: 1.0,
                derivative_order: 0,
                value: 0.0,
            },
            InterpolationCondition {
                point: 1.0,
                derivative_order: 1,
                value: -1.0,
            },
        ];

        let interp = HermiteBirkhoff::fit(&conditions).expect("test: fit should succeed");

        // Check at data points
        let v0 = interp.evaluate(0.0).expect("test: should evaluate");
        let v1 = interp.evaluate(1.0).expect("test: should evaluate");
        assert!(v0.abs() < 1e-10, "f(0) should be 0, got {}", v0);
        assert!(v1.abs() < 1e-10, "f(1) should be 0, got {}", v1);

        // Check derivative
        let d0 = interp
            .evaluate_derivative(0.0, 1)
            .expect("test: should evaluate derivative");
        let d1 = interp
            .evaluate_derivative(1.0, 1)
            .expect("test: should evaluate derivative");
        assert!((d0 - 1.0).abs() < 1e-10, "f'(0) should be 1, got {}", d0);
        assert!((d1 + 1.0).abs() < 1e-10, "f'(1) should be -1, got {}", d1);

        // Check at midpoint: f(0.5) should be 0.25
        let v_mid = interp.evaluate(0.5).expect("test: should evaluate");
        assert!(
            (v_mid - 0.25).abs() < 1e-10,
            "f(0.5) should be 0.25, got {}",
            v_mid
        );
    }

    #[test]
    fn test_higher_order_derivative_interpolation() {
        // Fit: f(0) = 1, f'(0) = 0, f''(0) = -1
        // This gives f(x) = 1 - x^2/2 (Taylor of cos)
        let conditions = vec![
            InterpolationCondition {
                point: 0.0,
                derivative_order: 0,
                value: 1.0,
            },
            InterpolationCondition {
                point: 0.0,
                derivative_order: 1,
                value: 0.0,
            },
            InterpolationCondition {
                point: 0.0,
                derivative_order: 2,
                value: -1.0,
            },
        ];

        let interp = HermiteBirkhoff::fit(&conditions).expect("test: fit should succeed");

        // f(x) = 1 + 0*x + (-1/2)*x^2
        let v0 = interp.evaluate(0.0).expect("test: should evaluate");
        assert!((v0 - 1.0).abs() < 1e-10, "f(0) should be 1");

        let v1 = interp.evaluate(1.0).expect("test: should evaluate");
        assert!((v1 - 0.5).abs() < 1e-10, "f(1) should be 0.5, got {}", v1);

        let d2 = interp
            .evaluate_derivative(0.5, 2)
            .expect("test: should evaluate");
        assert!(
            (d2 + 1.0).abs() < 1e-10,
            "f''(0.5) should be -1, got {}",
            d2
        );
    }

    #[test]
    fn test_pure_lagrange_interpolation() {
        // Only function values (derivative_order = 0 everywhere) = Lagrange
        // f(0) = 0, f(1) = 1, f(2) = 4 => f(x) = x^2
        let conditions = vec![
            InterpolationCondition {
                point: 0.0,
                derivative_order: 0,
                value: 0.0,
            },
            InterpolationCondition {
                point: 1.0,
                derivative_order: 0,
                value: 1.0,
            },
            InterpolationCondition {
                point: 2.0,
                derivative_order: 0,
                value: 4.0,
            },
        ];

        let interp = HermiteBirkhoff::fit(&conditions).expect("test: fit should succeed");

        // Check intermediate point: f(1.5) = 2.25
        let v = interp.evaluate(1.5).expect("test: should evaluate");
        assert!((v - 2.25).abs() < 1e-10, "f(1.5) should be 2.25, got {}", v);
    }

    #[test]
    fn test_fit_from_arrays() {
        let points = [0.0, 0.0, 1.0, 1.0];
        let derivs = [0, 1, 0, 1];
        let values = [0.0, 1.0, 1.0, 0.0];

        let interp = HermiteBirkhoff::fit_from_arrays(&points, &derivs, &values)
            .expect("test: fit_from_arrays should succeed");

        let v0 = interp.evaluate(0.0).expect("test: should evaluate");
        let v1 = interp.evaluate(1.0).expect("test: should evaluate");
        assert!(v0.abs() < 1e-10);
        assert!((v1 - 1.0).abs() < 1e-10);
    }

    #[test]
    fn test_polya_conditions_checker() {
        // Valid: two function values
        let valid = vec![
            InterpolationCondition {
                point: 0.0,
                derivative_order: 0,
                value: 0.0,
            },
            InterpolationCondition {
                point: 1.0,
                derivative_order: 0,
                value: 1.0,
            },
        ];
        assert!(check_polya_conditions(&valid).is_ok());

        // Empty should fail
        let empty: Vec<InterpolationCondition> = vec![];
        assert!(check_polya_conditions(&empty).is_err());
    }

    #[test]
    fn test_mixed_derivative_orders_at_different_points() {
        // f(0) = 0 (value at 0)
        // f'(1) = 2 (derivative at 1)
        // f(2) = 4 (value at 2)
        //
        // Polynomial of degree 2: f(x) = ax^2 + bx + c
        // f(0) = c = 0
        // f'(1) = 2a + b = 2
        // f(2) = 4a + 2b + c = 4
        // => c = 0, b = 2 - 2a, 4a + 2(2-2a) = 4 => 4 = 4, so we need
        // another condition or accept the family. With 3 conditions, degree 2:
        // c = 0, 2a+b = 2, 4a+2b = 4 => 4a+2b=4 and 2(2a+b)=4 => same equation!
        // System is underdetermined. Let's use a well-posed problem instead.
        let conditions = vec![
            InterpolationCondition {
                point: 0.0,
                derivative_order: 0,
                value: 1.0,
            },
            InterpolationCondition {
                point: 0.0,
                derivative_order: 1,
                value: 0.0,
            },
            InterpolationCondition {
                point: 1.0,
                derivative_order: 0,
                value: 2.0,
            },
            InterpolationCondition {
                point: 1.0,
                derivative_order: 1,
                value: 4.0,
            },
            InterpolationCondition {
                point: 2.0,
                derivative_order: 0,
                value: 9.0,
            },
        ];

        let interp = HermiteBirkhoff::fit(&conditions).expect("test: fit should succeed");

        // Verify conditions
        let v0 = interp.evaluate(0.0).expect("test: should evaluate");
        assert!((v0 - 1.0).abs() < 1e-8, "f(0) should be 1, got {}", v0);
        let d0 = interp
            .evaluate_derivative(0.0, 1)
            .expect("test: should evaluate");
        assert!(d0.abs() < 1e-8, "f'(0) should be 0, got {}", d0);
        let v2 = interp.evaluate(2.0).expect("test: should evaluate");
        assert!((v2 - 9.0).abs() < 1e-8, "f(2) should be 9, got {}", v2);
    }

    #[test]
    fn test_error_on_mismatched_arrays() {
        let result = HermiteBirkhoff::fit_from_arrays(&[0.0, 1.0], &[0], &[0.0, 1.0]);
        assert!(result.is_err());
    }
}
