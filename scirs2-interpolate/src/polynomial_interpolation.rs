//! Classical polynomial interpolation methods
//!
//! This module provides a rich set of univariate and bivariate polynomial
//! interpolation algorithms:
//!
//! - **Newton divided differences**: the divided-difference table
//!   `c[k] = [x_0, ..., x_k] f` of the nodes in the order given
//!   ([`newton_divided_differences`]) and Horner evaluation of a given Newton form
//!   ([`newton_polynomial`]).
//! - **Lagrange form**: direct O(n^2) evaluation of the interpolating polynomial
//!   ([`lagrange_interpolate`], SciPy's `scipy.interpolate.lagrange` returns the
//!   `numpy.poly1d` of the same polynomial; this crate returns its value at one point).
//! - **Chebyshev nodes**: placement of interpolation nodes on `[a,b]`
//!   to minimise Runge's phenomenon and nearly minimise the maximum error of
//!   the interpolating polynomial (`numpy.polynomial.chebyshev.chebpts1` mapped to `[a, b]`).
//! - **Bivariate polynomial fit**: least-squares fitting of a 2-D polynomial
//!   `p(x,y) = sum_{i<=deg_x, j<=deg_y} c_ij x^i y^j` to scattered data
//!   (`numpy.polynomial.polynomial.polyvander2d` + `numpy.linalg.lstsq`).
//! - **Vandermonde matrix**: explicit construction of the 1-D or 2-D
//!   Vandermonde system matrix (`numpy.vander(x, degree + 1, increasing=True)`).
//! - **Krogh / Hermite interpolation** ([`KroghInterpolator`], [`krogh_interpolate`]):
//!   `scipy.interpolate.KroghInterpolator`, with repeated nodes meaning derivative data.
//!
//! ## Numerical remarks
//!
//! - All algorithms are implemented to avoid panics and `unwrap()`; errors are
//!   propagated via `InterpolateResult`.  Nodes must be finite and pairwise distinct (exact
//!   equality is the only coincidence test: no absolute epsilon is involved, so the results do not
//!   depend on the units of the nodes and are invariant under scaling by powers of two).
//! - Polynomial interpolation is ill-conditioned for many equispaced nodes: the value at `t`
//!   is determined from the data only up to the factor `sum_i |l_i(t)| |y_i| / |p(t)|`.  Measured
//!   against exact (mpmath) values, [`lagrange_interpolate`] stays within
//!   `16 (n + 1) eps * sum_i |l_i(t)| |y_i|` of the exact polynomial.
//! - The Newton form is *not* stable in the order of the nodes: Horner evaluation of divided
//!   differences taken in the given order loses digits beyond the bound above, for equispaced
//!   nodes (a Runge example with 16 nodes is off by `1e-11` where the conditioning allows
//!   `1e-15`) and also for Chebyshev nodes listed monotonically (16 nodes: `1e-12` against
//!   `1e-15`).  [`newton_divided_differences`] and [`newton_polynomial`] are accurate for what
//!   they compute (the table, resp. the evaluation of a given table) but the pair is not a stable
//!   way to interpolate; [`make_newton_polynomial`] therefore returns the interpolating
//!   polynomial evaluated in the stable Lagrange form, and so should callers that only want values.
//!
//! ## References
//!
//! - Atkinson, K.E. (1989). *An Introduction to Numerical Analysis*, 2nd ed.
//!   Wiley. Chapters 3-4.
//! - Burden, R.L. & Faires, J.D. (2010). *Numerical Analysis*, 9th ed.
//!   Brooks/Cole.
//! - Higham, N.J. (2004). "The numerical stability of barycentric Lagrange interpolation",
//!   IMA J. Numer. Anal. 24(4).

use crate::error::{InterpolateError, InterpolateResult};
use crate::hermite_birkhoff::{HermiteBirkhoff, InterpolationCondition};
use scirs2_core::ndarray::Array2;
use std::cmp::Ordering;
use std::f64::consts::PI;

/// Nodes must be finite and pairwise distinct (exact comparison, no tolerance).
fn check_nodes(x: &[f64], who: &str) -> InterpolateResult<()> {
    if x.iter().any(|v| !v.is_finite()) {
        return Err(InterpolateError::InvalidInput {
            message: format!("{who}: nodes must be finite"),
        });
    }
    let mut order: Vec<usize> = (0..x.len()).collect();
    order.sort_by(|&a, &b| x[a].partial_cmp(&x[b]).unwrap_or(Ordering::Equal));
    for pair in order.windows(2) {
        if x[pair[0]] == x[pair[1]] {
            let (i, j) = (pair[0].min(pair[1]), pair[0].max(pair[1]));
            return Err(InterpolateError::InvalidInput {
                message: format!("Duplicate nodes x[{i}] = x[{j}] = {} in {who}", x[i]),
            });
        }
    }
    Ok(())
}

fn check_values(y: &[f64], who: &str) -> InterpolateResult<()> {
    if y.iter().any(|v| !v.is_finite()) {
        return Err(InterpolateError::InvalidInput {
            message: format!("{who}: data values must be finite"),
        });
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// Newton divided differences
// ---------------------------------------------------------------------------

/// Compute the Newton divided-difference table for nodes `x` and values `y`.
///
/// Returns the **leading coefficients** of the Newton form, i.e., `c[k]` is
/// the `k`-th divided difference `[x_0, …, x_k]f`.  The polynomial is
///
/// ```text
/// p(t) = c[0] + c[1](t-x[0]) + c[2](t-x[0])(t-x[1]) + ...
/// ```
///
/// # Arguments
///
/// * `x` – Distinct interpolation nodes, length `n`.
/// * `y` – Function values at those nodes, length `n`.
///
/// # Errors
///
/// Returns an error if `x` and `y` have different lengths, if there are
/// fewer than 1 point, if a node or value is not finite, or if any two nodes are equal
/// (exact comparison).
///
/// The error of the `k`-th difference is at most `~3 k eps * sum_j |y_j| / prod_{i != j} |x_j - x_i|`.
///
/// # Example
///
/// ```rust
/// use scirs2_interpolate::polynomial_interpolation::newton_divided_differences;
///
/// let x = vec![0.0_f64, 1.0, 2.0];
/// let y = vec![1.0_f64, 0.0, 1.0];   // f(t) = t² - 2t + 1 = (t-1)²
/// let dd = newton_divided_differences(&x, &y).expect("doc example: should succeed");
/// // dd[0] = f[x0] = 1.0
/// // dd[1] = f[x0,x1] = -1.0
/// // dd[2] = f[x0,x1,x2] = 1.0
/// assert!((dd[2] - 1.0).abs() < 1e-12);
/// ```
pub fn newton_divided_differences(x: &[f64], y: &[f64]) -> InterpolateResult<Vec<f64>> {
    let n = x.len();
    if n == 0 {
        return Err(InterpolateError::InsufficientData(
            "newton_divided_differences requires at least one node".to_string(),
        ));
    }
    if n != y.len() {
        return Err(InterpolateError::DimensionMismatch(format!(
            "x has {n} elements but y has {} elements",
            y.len()
        )));
    }

    check_nodes(x, "Newton divided differences")?;
    check_values(y, "Newton divided differences")?;

    // Work table: dd[k] will hold [x_k, …, x_n-1] f after the k-th pass.
    let mut dd: Vec<f64> = y.to_vec();

    for pass in 1..n {
        // Update in-place from the end so we don't need a temporary copy.
        for k in (pass..n).rev() {
            let denom = x[k] - x[k - pass];
            // denom != 0 guaranteed by the check above (all nodes distinct)
            dd[k] = (dd[k] - dd[k - 1]) / denom;
        }
    }

    // The leading coefficients are now dd[0], dd[1], ..., dd[n-1].
    Ok(dd)
}

// ---------------------------------------------------------------------------
// Newton polynomial evaluation
// ---------------------------------------------------------------------------

/// Evaluate the Newton interpolating polynomial at `t` using Horner's rule.
///
/// # Arguments
///
/// * `x_data`   – Interpolation nodes used to build `dd_table`.
/// * `dd_table` – The divided-difference coefficients returned by
///   `newton_divided_differences`.
/// * `t`        – Query point.
///
/// # Errors
///
/// Returns an error if `x_data` is empty or if `x_data.len() != dd_table.len()`.
///
/// The rounding error of the Horner evaluation is at most `~2 n eps * sum_k |c_k| prod_{j<k} |t - x_j|`
/// for the given table; whether that is small compared with `|p(t)|` depends on the node order (see
/// the module documentation).
///
/// # Example
///
/// ```rust
/// use scirs2_interpolate::polynomial_interpolation::{
///     newton_divided_differences, newton_polynomial,
/// };
///
/// let x = vec![0.0_f64, 1.0, 2.0];
/// let y = vec![1.0_f64, 0.0, 1.0];
/// let dd = newton_divided_differences(&x, &y).expect("doc example: should succeed");
/// let val = newton_polynomial(&x, &dd, 0.5).expect("doc example: should succeed");
/// assert!((val - 0.25).abs() < 1e-10); // (0.5-1)^2 = 0.25
/// ```
pub fn newton_polynomial(x_data: &[f64], dd_table: &[f64], t: f64) -> InterpolateResult<f64> {
    let n = x_data.len();
    if n == 0 {
        return Err(InterpolateError::InsufficientData(
            "newton_polynomial requires at least one node".to_string(),
        ));
    }
    if n != dd_table.len() {
        return Err(InterpolateError::DimensionMismatch(format!(
            "x_data has {n} nodes but dd_table has {} entries",
            dd_table.len()
        )));
    }

    // Horner's rule: p = c[n-1]; p = c[n-2] + p*(t - x[n-2]); ...
    let mut p = dd_table[n - 1];
    for k in (0..n - 1).rev() {
        p = dd_table[k] + p * (t - x_data[k]);
    }
    Ok(p)
}

// ---------------------------------------------------------------------------
// Lagrange form
// ---------------------------------------------------------------------------

/// Product form `sum_i y_i prod_{j != i} (t - x_j) / (x_i - x_j)` for validated nodes.
///
/// Every factor is a ratio of differences, so the evaluation is invariant under scaling the nodes
/// by powers of two, and each `l_i(t)` is accurate to `~3 n eps` relative, which gives the bound
/// `16 (n + 1) eps sum_i |l_i(t)| |y_i|` of the sum.
fn lagrange_product_form(x_data: &[f64], y_data: &[f64], t: f64) -> f64 {
    let n = x_data.len();
    let mut result = 0.0_f64;
    for i in 0..n {
        let mut li = 1.0_f64;
        for j in 0..n {
            if j != i {
                li *= (t - x_data[j]) / (x_data[i] - x_data[j]);
            }
        }
        result += y_data[i] * li;
    }
    result
}

/// Evaluate the Lagrange interpolating polynomial at `t`.
///
/// This is the value of `scipy.interpolate.lagrange(x_data, y_data)(t)` (SciPy returns the
/// `numpy.poly1d`, built from monomial coefficients, which is inaccurate beyond about 20 nodes;
/// this function evaluates the Lagrange form directly).
///
/// Complexity: O(n²).  The result is within `16 (n + 1) eps sum_i |l_i(t)| |y_i|` of the exact
/// polynomial value (condition number `sum_i |l_i(t)| |y_i| / |p(t)|`), at a node it is exactly
/// the data value, and it is invariant (bit for bit) under scaling the nodes and `t` by a power
/// of two and the values by another.
///
/// # Arguments
///
/// * `x_data`  – Interpolation nodes, finite and pairwise distinct.
/// * `y_data`  – Function values at those nodes.
/// * `t`       – Query point.
///
/// # Errors
///
/// Returns an error if lengths differ, the input is empty, a node or value is not finite, or two
/// nodes are equal (exact comparison).
///
/// # Example
///
/// ```rust
/// use scirs2_interpolate::polynomial_interpolation::lagrange_interpolate;
///
/// let x = vec![0.0_f64, 1.0, 2.0];
/// let y = vec![0.0_f64, 1.0, 4.0];   // p(t) = t²
/// let val = lagrange_interpolate(&x, &y, 1.5).expect("doc example: should succeed");
/// assert!((val - 2.25).abs() < 1e-10);
/// ```
pub fn lagrange_interpolate(x_data: &[f64], y_data: &[f64], t: f64) -> InterpolateResult<f64> {
    let n = x_data.len();
    if n == 0 {
        return Err(InterpolateError::InsufficientData(
            "lagrange_interpolate requires at least one node".to_string(),
        ));
    }
    if n != y_data.len() {
        return Err(InterpolateError::DimensionMismatch(format!(
            "x_data has {n} elements but y_data has {} elements",
            y_data.len()
        )));
    }
    check_nodes(x_data, "Lagrange interpolation")?;
    check_values(y_data, "Lagrange interpolation")?;
    Ok(lagrange_product_form(x_data, y_data, t))
}

// ---------------------------------------------------------------------------
// Chebyshev nodes
// ---------------------------------------------------------------------------

/// Compute `n` Chebyshev nodes of the first kind on the interval `[a, b]`.
///
/// The nodes are
///
/// ```text
/// x_k = (a + b) / 2  +  (b - a) / 2 · cos((2k + 1)π / (2n)),   k = 0, …, n-1
/// ```
///
/// These nodes nearly minimise the Lebesgue constant and dramatically reduce
/// the Runge phenomenon compared to uniformly spaced nodes.
///
/// # Arguments
///
/// * `a`, `b` – Interval endpoints, must satisfy `a < b`.
/// * `n`      – Number of nodes, must be at least 1.
///
/// # Errors
///
/// Returns an error if `n == 0` or if `a`, `b` are not finite with `a < b`.
///
/// # Example
///
/// ```rust
/// use scirs2_interpolate::polynomial_interpolation::chebyshev_nodes;
///
/// let nodes = chebyshev_nodes(-1.0, 1.0, 5).expect("doc example: should succeed");
/// assert_eq!(nodes.len(), 5);
/// // All nodes should lie in (-1, 1)
/// for &x in &nodes {
///     assert!(x > -1.0 && x < 1.0);
/// }
/// ```
pub fn chebyshev_nodes(a: f64, b: f64, n: usize) -> InterpolateResult<Vec<f64>> {
    if n == 0 {
        return Err(InterpolateError::InvalidInput {
            message: "chebyshev_nodes requires n >= 1".to_string(),
        });
    }
    // spelled out: NaN fails `a < b` as well
    if !a.is_finite() || !b.is_finite() || a >= b || !(b - a).is_finite() {
        return Err(InterpolateError::InvalidInput {
            message: format!("chebyshev_nodes requires finite a < b, got a={a}, b={b}"),
        });
    }

    let mid = (a + b) * 0.5;
    let half = (b - a) * 0.5;
    let nf = n as f64;

    let nodes: Vec<f64> = (0..n)
        .map(|k| mid + half * ((2.0 * k as f64 + 1.0) * PI / (2.0 * nf)).cos())
        .collect();

    Ok(nodes)
}

// ---------------------------------------------------------------------------
// Vandermonde matrix (1-D)
// ---------------------------------------------------------------------------

/// Construct the 1-D Vandermonde matrix for nodes `x` up to degree `degree`.
///
/// The matrix has shape `(n, degree + 1)` where entry `[i, j] = x[i]^j`.
///
/// # Arguments
///
/// * `x`      – Node values, length `n`.
/// * `degree` – Maximum polynomial degree. Column `j` corresponds to `x^j`.
///
/// # Errors
///
/// Returns an error if `x` is empty.
///
/// # Example
///
/// ```rust
/// use scirs2_interpolate::polynomial_interpolation::vandermonde_matrix;
///
/// let x = vec![0.0_f64, 1.0, 2.0];
/// let v = vandermonde_matrix(&x, 2).expect("doc example: should succeed");
/// // v[[0,0]]=1, v[[0,1]]=0, v[[0,2]]=0
/// // v[[1,0]]=1, v[[1,1]]=1, v[[1,2]]=1
/// assert!((v[[2, 2]] - 4.0).abs() < 1e-12); // 2^2 = 4
/// ```
pub fn vandermonde_matrix(x: &[f64], degree: usize) -> InterpolateResult<Array2<f64>> {
    let n = x.len();
    if n == 0 {
        return Err(InterpolateError::InsufficientData(
            "vandermonde_matrix requires at least one node".to_string(),
        ));
    }

    let cols = degree + 1;
    let mut mat = Array2::zeros((n, cols));
    for i in 0..n {
        let mut xpow = 1.0_f64;
        for j in 0..cols {
            mat[[i, j]] = xpow;
            xpow *= x[i];
        }
    }
    Ok(mat)
}

// ---------------------------------------------------------------------------
// Bivariate polynomial fit
// ---------------------------------------------------------------------------

/// Fit a bivariate polynomial `p(x, y)` to scattered 2-D data `(X, Y) → Z`
/// using least squares.
///
/// The polynomial has the form
///
/// ```text
/// p(x, y) = Σ_{0 ≤ i ≤ degree_x, 0 ≤ j ≤ degree_y}  c_{ij}  x^i  y^j
/// ```
///
/// The number of terms is `(degree_x + 1) * (degree_y + 1)`.  At least this
/// many data points must be provided.
///
/// Returns `(coefficients, residual_rms)` where:
/// - `coefficients` is a matrix of shape `(degree_x + 1, degree_y + 1)` with
///   `c[i, j]` being the coefficient of `x^i y^j`.
/// - `residual_rms` is the root-mean-square of the least-squares residuals.
///
/// # Arguments
///
/// * `x_data`   – x-coordinates of the data points, length `m`.
/// * `y_data`   – y-coordinates of the data points, length `m`.
/// * `z_data`   – Function values `z = f(x, y)`, length `m`.
/// * `degree_x` – Maximum degree in `x`.
/// * `degree_y` – Maximum degree in `y`.
///
/// # Errors
///
/// Returns an error if `x_data`, `y_data`, `z_data` have different lengths,
/// if `m < (degree_x+1)*(degree_y+1)`, or if the Vandermonde system is
/// numerically singular.
///
/// # Example
///
/// ```rust
/// use scirs2_core::ndarray::Array1;
/// use scirs2_interpolate::polynomial_interpolation::bivariate_polynomial;
///
/// // Data from f(x,y) = x + y
/// let x = vec![0.0_f64, 1.0, 0.0, 1.0];
/// let y = vec![0.0_f64, 0.0, 1.0, 1.0];
/// let z = vec![0.0_f64, 1.0, 1.0, 2.0];
///
/// let (coeffs, rms) = bivariate_polynomial(&x, &y, &z, 1, 1).expect("doc example: should succeed");
/// assert!(rms < 1e-10);
/// // c[1,0] ≈ 1.0 (coefficient of x)
/// // c[0,1] ≈ 1.0 (coefficient of y)
/// assert!((coeffs[[1, 0]] - 1.0).abs() < 1e-8);
/// assert!((coeffs[[0, 1]] - 1.0).abs() < 1e-8);
/// ```
pub fn bivariate_polynomial(
    x_data: &[f64],
    y_data: &[f64],
    z_data: &[f64],
    degree_x: usize,
    degree_y: usize,
) -> InterpolateResult<(Array2<f64>, f64)> {
    let m = x_data.len();
    if m == 0 {
        return Err(InterpolateError::InsufficientData(
            "bivariate_polynomial requires at least one data point".to_string(),
        ));
    }
    if y_data.len() != m || z_data.len() != m {
        return Err(InterpolateError::DimensionMismatch(format!(
            "x_data, y_data, z_data must all have the same length (x: {}, y: {}, z: {})",
            m,
            y_data.len(),
            z_data.len()
        )));
    }

    let n_terms = (degree_x + 1) * (degree_y + 1);
    if m < n_terms {
        return Err(InterpolateError::InsufficientData(format!(
            "bivariate_polynomial needs at least {} data points for degree ({degree_x},{degree_y}), got {m}",
            n_terms
        )));
    }

    if x_data
        .iter()
        .chain(y_data)
        .chain(z_data)
        .any(|v| !v.is_finite())
    {
        return Err(InterpolateError::InvalidInput {
            message: "bivariate_polynomial: data must be finite".to_string(),
        });
    }

    // Build the Vandermonde matrix A of shape (m, n_terms).
    // Column ordering: (i,j) with i in 0..=degree_x, j in 0..=degree_y,
    // stored in row-major order: col = i * (degree_y + 1) + j
    let n_cols = n_terms;
    let mut a = vec![0.0_f64; m * n_cols];

    for row in 0..m {
        let xv = x_data[row];
        let yv = y_data[row];
        let mut xpow = 1.0_f64;
        for i in 0..=degree_x {
            let mut ypow = 1.0_f64;
            for j in 0..=degree_y {
                let col = i * (degree_y + 1) + j;
                a[row * n_cols + col] = xpow * ypow;
                ypow *= yv;
            }
            xpow *= xv;
        }
    }

    // Equilibrate the columns (the monomials x^i y^j have wildly different magnitudes, and the
    // rank decision below must not depend on the units of x and y): A^ = A diag(1/|A_j|).
    // Scaling x, y by powers of two scales |A_j| by the same power of two, so A^ is unchanged bit
    // for bit and so are the coefficients (up to that power of two).
    let col_norms = column_norms(&a, m, n_cols);
    for (j, &cn) in col_norms.iter().enumerate() {
        if !cn.is_finite() || cn <= 0.0 {
            return Err(InterpolateError::LinalgError(format!(
                "bivariate_polynomial: the design matrix column of x^{} y^{} is zero or not representable; \
                 reduce the polynomial degree or rescale the data",
                j / (degree_y + 1),
                j % (degree_y + 1)
            )));
        }
    }
    for row in 0..m {
        for (j, &cn) in col_norms.iter().enumerate() {
            a[row * n_cols + j] /= cn;
        }
    }

    // Solve the least-squares problem A^ c^ = z by Householder QR; rank deficiency is an error.
    let c_hat = least_squares_qr(&a, m, n_cols, z_data)?;

    // Residual RMS (in the equilibrated variables: the same residual)
    let mut ss = 0.0_f64;
    for row in 0..m {
        let mut pred = 0.0_f64;
        for col in 0..n_cols {
            pred += a[row * n_cols + col] * c_hat[col];
        }
        let r = z_data[row] - pred;
        ss += r * r;
    }
    let rms = (ss / m as f64).sqrt();
    let c: Vec<f64> = c_hat
        .iter()
        .zip(&col_norms)
        .map(|(ch, cn)| ch / cn)
        .collect();

    // Reshape c into (degree_x+1) × (degree_y+1) matrix
    let mut coeffs = Array2::zeros((degree_x + 1, degree_y + 1));
    for i in 0..=degree_x {
        for j in 0..=degree_y {
            coeffs[[i, j]] = c[i * (degree_y + 1) + j];
        }
    }

    Ok((coeffs, rms))
}

/// Evaluate the bivariate polynomial given its coefficient matrix at `(x, y)`.
///
/// `coeffs[[i, j]]` is the coefficient of `x^i y^j`.
///
/// # Arguments
///
/// * `coeffs` – Coefficient matrix of shape `(degree_x+1, degree_y+1)`.
/// * `x`, `y` – Query point.
///
/// # Example
///
/// ```rust
/// use scirs2_core::ndarray::Array2;
/// use scirs2_interpolate::polynomial_interpolation::eval_bivariate_polynomial;
///
/// // p(x,y) = 1 + 2x + 3y
/// let mut c = Array2::zeros((2, 2));
/// c[[0, 0]] = 1.0;
/// c[[1, 0]] = 2.0;
/// c[[0, 1]] = 3.0;
/// let val = eval_bivariate_polynomial(&c, 2.0, 3.0);
/// assert!((val - 14.0).abs() < 1e-12); // 1 + 4 + 9 = 14
/// ```
pub fn eval_bivariate_polynomial(coeffs: &Array2<f64>, x: f64, y: f64) -> f64 {
    let dx = coeffs.nrows();
    let dy = coeffs.ncols();
    let mut result = 0.0_f64;
    let mut xpow = 1.0_f64;
    for i in 0..dx {
        let mut ypow = 1.0_f64;
        for j in 0..dy {
            result += coeffs[[i, j]] * xpow * ypow;
            ypow *= y;
        }
        xpow *= x;
    }
    result
}

// ---------------------------------------------------------------------------
// Internal: Householder QR least-squares solver
// ---------------------------------------------------------------------------

/// Euclidean norms of the columns of the row-major `nrows x ncols` matrix, computed with a
/// per-column scale so that neither the squares overflow nor underflow.
fn column_norms(a: &[f64], nrows: usize, ncols: usize) -> Vec<f64> {
    (0..ncols)
        .map(|j| {
            let big = (0..nrows).fold(0.0_f64, |m, i| m.max(a[i * ncols + j].abs()));
            if big == 0.0 || !big.is_finite() {
                return big;
            }
            let ss: f64 = (0..nrows)
                .map(|i| {
                    let v = a[i * ncols + j] / big;
                    v * v
                })
                .sum();
            big * ss.sqrt()
        })
        .collect()
}

/// Solve the overdetermined / square system `A x = b` in the least-squares
/// sense using Householder QR factorisation.
///
/// `a` is stored row-major with shape `(nrows, ncols)` (`nrows >= ncols`, columns of comparable
/// norm - the caller equilibrates them).  The numerical rank is decided relative to the largest
/// diagonal entry of `R` (`|r_kk| <= max(nrows, ncols) eps max_j |r_jj|` means rank deficient,
/// the criterion NumPy's `lstsq` applies to the singular values); a rank-deficient system is an
/// error.  Returns the coefficient vector of length `ncols`.
#[allow(clippy::needless_range_loop)] // dense matrix kernel: the column index addresses every row
fn least_squares_qr(
    a_flat: &[f64],
    nrows: usize,
    ncols: usize,
    b: &[f64],
) -> InterpolateResult<Vec<f64>> {
    if a_flat.len() != nrows * ncols || b.len() != nrows || nrows < ncols {
        return Err(InterpolateError::DimensionMismatch(format!(
            "least squares: a system of {nrows} equations in {ncols} unknowns is not valid"
        )));
    }

    let mut a: Vec<Vec<f64>> = (0..nrows)
        .map(|i| a_flat[i * ncols..(i + 1) * ncols].to_vec())
        .collect();
    let mut rhs: Vec<f64> = b.to_vec();

    for k in 0..ncols {
        let big = (k..nrows).fold(0.0_f64, |m, i| m.max(a[i][k].abs()));
        if big == 0.0 {
            return Err(InterpolateError::LinalgError(format!(
                "least squares: the design matrix is rank deficient (column {k} is a combination \
                 of the previous ones)"
            )));
        }
        let col_norm = {
            let ss: f64 = (k..nrows)
                .map(|i| {
                    let v = a[i][k] / big;
                    v * v
                })
                .sum();
            big * ss.sqrt()
        };
        let sigma = if a[k][k] >= 0.0 { col_norm } else { -col_norm };

        // Householder vector v = x + sigma e_1, H = I - beta v v^T
        let mut v: Vec<f64> = (k..nrows).map(|i| a[i][k]).collect();
        v[0] += sigma;
        let vmax = v.iter().fold(0.0_f64, |m, x| m.max(x.abs()));
        for x in v.iter_mut() {
            *x /= vmax;
        }
        let v_norm_sq: f64 = v.iter().map(|x| x * x).sum();
        let beta = 2.0 / v_norm_sq;

        for j in k..ncols {
            let dot: f64 = (k..nrows).map(|i| v[i - k] * a[i][j]).sum();
            let c = beta * dot;
            for i in k..nrows {
                a[i][j] -= c * v[i - k];
            }
        }
        let dot_rhs: f64 = (k..nrows).map(|i| v[i - k] * rhs[i]).sum();
        let c = beta * dot_rhs;
        for i in k..nrows {
            rhs[i] -= c * v[i - k];
        }
    }

    // Rank decision from the diagonal of R (relative to its largest entry)
    let r_max = (0..ncols).fold(0.0_f64, |m, k| m.max(a[k][k].abs()));
    let tol = nrows.max(ncols) as f64 * f64::EPSILON * r_max;
    if let Some(k) = (0..ncols).find(|&k| a[k][k].abs() <= tol) {
        return Err(InterpolateError::LinalgError(format!(
            "least squares: the design matrix is numerically rank deficient (|r_{k}{k}| = {:.2e} <= {:.2e}); \
             reduce the polynomial degree or add more distinct data points",
            a[k][k].abs(),
            tol
        )));
    }

    // Back substitution R x = Q^T b
    let mut x = vec![0.0_f64; ncols];
    for k in (0..ncols).rev() {
        let mut s = rhs[k];
        for j in (k + 1)..ncols {
            s -= a[k][j] * x[j];
        }
        x[k] = s / a[k][k];
    }

    Ok(x)
}

// ---------------------------------------------------------------------------
// Convenience constructors / wrappers
// ---------------------------------------------------------------------------

/// The interpolating polynomial through `(x, y)` as a closure.
///
/// The polynomial is the one whose Newton form has the divided differences of
/// [`newton_divided_differences`]; it is evaluated in the Lagrange form (see
/// [`lagrange_interpolate`]), which meets the bound `16 (n + 1) eps sum_i |l_i(t)| |y_i|` for
/// every node set, whereas Horner evaluation of the divided differences in the order of the nodes does
/// not (see the module documentation).  Use [`newton_divided_differences`] +
/// [`newton_polynomial`] when the Newton coefficients themselves are wanted.
///
/// # Errors
///
/// Returns an error if the lengths differ, the input is empty, a node or value is not finite or two
/// nodes are equal.  The closure returns NaN for a NaN argument.
pub fn make_newton_polynomial(x: Vec<f64>, y: &[f64]) -> InterpolateResult<impl Fn(f64) -> f64> {
    if x.is_empty() {
        return Err(InterpolateError::InsufficientData(
            "make_newton_polynomial requires at least one node".to_string(),
        ));
    }
    if x.len() != y.len() {
        return Err(InterpolateError::DimensionMismatch(format!(
            "x has {} elements but y has {} elements",
            x.len(),
            y.len()
        )));
    }
    check_nodes(&x, "make_newton_polynomial")?;
    check_values(y, "make_newton_polynomial")?;
    let y_owned = y.to_vec();
    Ok(move |t: f64| lagrange_product_form(&x, &y_owned, t))
}

/// Compute Chebyshev nodes on `[a, b]` and use them together with supplied
/// function values to build a Newton interpolating polynomial (divided differences of `f` at
/// the nodes of [`chebyshev_nodes`], in that order).  The Newton form of these nodes is *not* a
/// numerically stable way to evaluate the interpolant for many nodes (see the module
/// documentation); [`lagrange_interpolate`] on the returned nodes is.
///
/// # Arguments
///
/// * `a`, `b` – Interval.
/// * `n`      – Degree + 1 (number of nodes).
/// * `f`      – Function to sample at the Chebyshev nodes.
///
/// # Errors
///
/// Propagates errors from `chebyshev_nodes` and `newton_divided_differences`.
pub fn chebyshev_newton_polynomial(
    a: f64,
    b: f64,
    n: usize,
    f: &dyn Fn(f64) -> f64,
) -> InterpolateResult<(Vec<f64>, Vec<f64>)> {
    let nodes = chebyshev_nodes(a, b, n)?;
    let values: Vec<f64> = nodes.iter().map(|&xi| f(xi)).collect();
    let dd = newton_divided_differences(&nodes, &values)?;
    Ok((nodes, dd))
}

// ---------------------------------------------------------------------------
// Krogh (Hermite) interpolation
// ---------------------------------------------------------------------------

/// Polynomial interpolation with derivative data at repeated nodes
/// (`scipy.interpolate.KroghInterpolator`).
///
/// `xi` lists the nodes; a node that occurs `m` times (the occurrences must be adjacent) means that the
/// corresponding `m` entries of `yi` are the value and the first `m - 1` derivatives there:
/// `xi = [0, 0, 1, 1, 1]`, `yi = [f(0), f'(0), f(1), f'(1), f''(1)]`.  The interpolant is the
/// unique polynomial of degree at most `N - 1` (`N = xi.len()`) with these Hermite data.
///
/// SciPy builds the Newton form of the nodes in the order given, which loses accuracy for many
/// nodes (SciPy warns beyond about 30); this implementation solves the collocation problem in a
/// well-conditioned basis of the scaled variable (see [`HermiteBirkhoff`]), so it is invariant under
/// scaling the nodes by powers of two and is accurate to the conditioning of the Hermite problem.
///
/// # Example
///
/// ```rust
/// use scirs2_interpolate::polynomial_interpolation::KroghInterpolator;
///
/// // f(x) = x^3: values and derivatives at 0 and 1
/// let xi = [0.0, 0.0, 1.0, 1.0];
/// let yi = [0.0, 0.0, 1.0, 3.0];
/// let k = KroghInterpolator::new(&xi, &yi).expect("doc example: should succeed");
/// assert!((k.evaluate(0.5).expect("doc example") - 0.125).abs() < 1e-14);
/// assert!((k.derivative(0.5, 1).expect("doc example") - 0.75).abs() < 1e-13);
/// ```
pub struct KroghInterpolator {
    fit: HermiteBirkhoff,
    n: usize,
}

impl KroghInterpolator {
    /// Build the interpolant of the nodes `xi` and data `yi` (see the type documentation for
    /// the layout of repeated nodes).
    ///
    /// # Errors
    ///
    /// Returns an error for empty input, mismatching lengths, non-finite nodes or data, and for equal
    /// nodes that are not adjacent (SciPy: "Elements of `xi` can't be equal").
    pub fn new(xi: &[f64], yi: &[f64]) -> InterpolateResult<Self> {
        let n = xi.len();
        if n == 0 {
            return Err(InterpolateError::InsufficientData(
                "KroghInterpolator requires at least one node".to_string(),
            ));
        }
        if yi.len() != n {
            return Err(InterpolateError::DimensionMismatch(format!(
                "xi has {n} elements but yi has {} elements",
                yi.len()
            )));
        }
        check_values(xi, "KroghInterpolator")?;
        check_values(yi, "KroghInterpolator")?;
        let mut conditions = Vec::with_capacity(n);
        let mut seen: Vec<f64> = Vec::new();
        let mut pos = 0usize;
        while pos < n {
            let mut end = pos;
            while end + 1 < n && xi[end + 1] == xi[pos] {
                end += 1;
            }
            if seen.contains(&xi[pos]) {
                return Err(InterpolateError::InvalidInput {
                    message: format!(
                        "KroghInterpolator: the node {} is repeated but not adjacent",
                        xi[pos]
                    ),
                });
            }
            seen.push(xi[pos]);
            for (order, k) in (pos..=end).enumerate() {
                conditions.push(InterpolationCondition {
                    point: xi[pos],
                    derivative_order: order,
                    value: yi[k],
                });
            }
            pos = end + 1;
        }
        let fit = HermiteBirkhoff::fit(&conditions)?;
        Ok(Self { fit, n })
    }

    /// Value of the interpolating polynomial at `x`.
    pub fn evaluate(&self, x: f64) -> InterpolateResult<f64> {
        self.fit.evaluate(x)
    }

    /// Derivative of the given order (`.derivative(x, der)` of SciPy; order 0 is the value).
    pub fn derivative(&self, x: f64, der: usize) -> InterpolateResult<f64> {
        self.fit.evaluate_derivative(x, der)
    }

    /// The derivatives of order `0..n_der` at `x` (`.derivatives(x, n_der)` of SciPy).
    pub fn derivatives(&self, x: f64, n_der: usize) -> InterpolateResult<Vec<f64>> {
        (0..n_der).map(|k| self.derivative(x, k)).collect()
    }

    /// Values at several points.
    pub fn evaluate_array(&self, x: &[f64]) -> InterpolateResult<Vec<f64>> {
        x.iter().map(|&v| self.evaluate(v)).collect()
    }

    /// Degree of the interpolating polynomial (`N - 1`).
    pub fn degree(&self) -> usize {
        self.n - 1
    }
}

/// Convenience function: the `der`-th derivative (0 = value) at the points `x` of the Krogh
/// interpolant of `(xi, yi)` (`scipy.interpolate.krogh_interpolate(xi, yi, x, der)`).
pub fn krogh_interpolate(
    xi: &[f64],
    yi: &[f64],
    x: &[f64],
    der: usize,
) -> InterpolateResult<Vec<f64>> {
    let k = KroghInterpolator::new(xi, yi)?;
    x.iter().map(|&v| k.derivative(v, der)).collect()
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    // ---- Newton divided differences ---

    #[test]
    fn test_newton_dd_quadratic() {
        // p(t) = (t-1)² = t² - 2t + 1
        let x = vec![0.0_f64, 1.0, 2.0];
        let y = vec![1.0_f64, 0.0, 1.0];
        let dd = newton_divided_differences(&x, &y).expect("test: should succeed");
        // dd[0] = 1, dd[1] = -1, dd[2] = 1
        assert!((dd[0] - 1.0).abs() < 1e-12, "dd[0]={}", dd[0]);
        assert!((dd[1] - (-1.0)).abs() < 1e-12, "dd[1]={}", dd[1]);
        assert!((dd[2] - 1.0).abs() < 1e-12, "dd[2]={}", dd[2]);
    }

    #[test]
    fn test_newton_dd_constant() {
        let x = vec![0.0, 1.0, 2.0, 3.0];
        let y = vec![5.0, 5.0, 5.0, 5.0]; // constant function
        let dd = newton_divided_differences(&x, &y).expect("test: should succeed");
        assert!((dd[0] - 5.0).abs() < 1e-12);
        for k in 1..dd.len() {
            assert!(dd[k].abs() < 1e-10, "Higher dd[{k}]={} should be 0", dd[k]);
        }
    }

    #[test]
    fn test_newton_dd_duplicate_nodes_error() {
        let x = vec![0.0, 1.0, 1.0];
        let y = vec![0.0, 1.0, 2.0];
        assert!(newton_divided_differences(&x, &y).is_err());
    }

    #[test]
    fn test_newton_dd_length_mismatch() {
        let x = vec![0.0, 1.0];
        let y = vec![0.0, 1.0, 2.0];
        assert!(newton_divided_differences(&x, &y).is_err());
    }

    // ---- Newton polynomial evaluation ---

    #[test]
    fn test_newton_polynomial_quadratic() {
        let x = vec![0.0, 1.0, 2.0];
        let y = vec![1.0, 0.0, 1.0]; // (t-1)^2
        let dd = newton_divided_differences(&x, &y).expect("test: should succeed");

        for &(t, expected) in &[(0.0, 1.0), (0.5, 0.25), (1.0, 0.0), (1.5, 0.25), (2.0, 1.0)] {
            let val = newton_polynomial(&x, &dd, t).expect("test: should succeed");
            assert!(
                (val - expected).abs() < 1e-10,
                "newton_polynomial({t}) = {val}, expected {expected}"
            );
        }
    }

    // ---- Lagrange ---

    #[test]
    fn test_lagrange_linear() {
        let x = vec![0.0, 1.0];
        let y = vec![0.0, 2.0]; // f(t) = 2t
        for &t in &[0.0, 0.25, 0.5, 1.0] {
            let val = lagrange_interpolate(&x, &y, t).expect("test: should succeed");
            assert!((val - 2.0 * t).abs() < 1e-12, "t={t}: val={val}");
        }
    }

    #[test]
    fn test_lagrange_quadratic() {
        let x = vec![0.0, 1.0, 2.0];
        let y = vec![0.0, 1.0, 4.0]; // f(t) = t^2
        let val = lagrange_interpolate(&x, &y, 1.5).expect("test: should succeed");
        assert!((val - 2.25).abs() < 1e-10, "val={val}");
    }

    #[test]
    fn test_lagrange_exact_at_nodes() {
        let x = vec![-1.0, 0.0, 1.0, 2.0];
        let y = vec![1.0, 0.0, 1.0, 4.0];
        for i in 0..x.len() {
            let val = lagrange_interpolate(&x, &y, x[i]).expect("test: should succeed");
            assert!(
                (val - y[i]).abs() < 1e-10,
                "Node {i}: val={val}, expected={}",
                y[i]
            );
        }
    }

    // ---- Chebyshev nodes ---

    #[test]
    fn test_chebyshev_nodes_count() {
        for n in 1..=10 {
            let nodes = chebyshev_nodes(-1.0, 1.0, n).expect("test: should succeed");
            assert_eq!(nodes.len(), n);
        }
    }

    #[test]
    fn test_chebyshev_nodes_bounds() {
        let nodes = chebyshev_nodes(-2.0, 3.0, 10).expect("test: should succeed");
        for &x in &nodes {
            assert!(x > -2.0 && x < 3.0, "Node {x} out of (-2, 3)");
        }
    }

    #[test]
    fn test_chebyshev_nodes_symmetry() {
        // Chebyshev nodes on [-1,1] are symmetric around 0
        let nodes = chebyshev_nodes(-1.0, 1.0, 5).expect("test: should succeed");
        let mut sorted = nodes.clone();
        sorted.sort_by(|a, b| a.partial_cmp(b).expect("test: should succeed"));
        for k in 0..sorted.len() / 2 {
            assert!(
                (sorted[k] + sorted[sorted.len() - 1 - k]).abs() < 1e-12,
                "Asymmetry at k={k}"
            );
        }
    }

    #[test]
    fn test_chebyshev_bad_interval() {
        assert!(chebyshev_nodes(1.0, 0.0, 5).is_err()); // a >= b
        assert!(chebyshev_nodes(0.0, 0.0, 5).is_err()); // a == b
        assert!(chebyshev_nodes(0.0, 1.0, 0).is_err()); // n == 0
    }

    // ---- Vandermonde matrix ---

    #[test]
    fn test_vandermonde_basic() {
        let x = vec![0.0_f64, 1.0, 2.0];
        let v = vandermonde_matrix(&x, 2).expect("test: should succeed");
        assert_eq!(v.shape(), &[3, 3]);
        assert!((v[[0, 0]] - 1.0).abs() < 1e-12); // 0^0
        assert!((v[[2, 2]] - 4.0).abs() < 1e-12); // 2^2
    }

    #[test]
    fn test_vandermonde_degree_0() {
        let x = vec![3.0_f64, 7.0];
        let v = vandermonde_matrix(&x, 0).expect("test: should succeed");
        assert_eq!(v.shape(), &[2, 1]);
        assert!((v[[0, 0]] - 1.0).abs() < 1e-12);
        assert!((v[[1, 0]] - 1.0).abs() < 1e-12);
    }

    // ---- Bivariate polynomial ---

    #[test]
    fn test_bivariate_linear() {
        // f(x,y) = x + y  →  c[1,0] = 1, c[0,1] = 1
        let x = vec![0.0, 1.0, 0.0, 1.0, 0.5];
        let y = vec![0.0, 0.0, 1.0, 1.0, 0.5];
        let z: Vec<f64> = x.iter().zip(y.iter()).map(|(xi, yi)| xi + yi).collect();
        let (coeffs, rms) = bivariate_polynomial(&x, &y, &z, 1, 1).expect("test: should succeed");
        assert!(rms < 1e-8, "RMS={rms}");
        assert!(
            (coeffs[[1, 0]] - 1.0).abs() < 1e-6,
            "c[1,0]={}",
            coeffs[[1, 0]]
        );
        assert!(
            (coeffs[[0, 1]] - 1.0).abs() < 1e-6,
            "c[0,1]={}",
            coeffs[[0, 1]]
        );
    }

    #[test]
    fn test_bivariate_eval() {
        let mut c = Array2::zeros((2, 2));
        c[[0, 0]] = 1.0;
        c[[1, 0]] = 2.0;
        c[[0, 1]] = 3.0;
        // p(2,3) = 1 + 2*2 + 3*3 = 14
        let val = eval_bivariate_polynomial(&c, 2.0, 3.0);
        assert!((val - 14.0).abs() < 1e-12, "val={val}");
    }

    #[test]
    fn test_bivariate_too_few_points() {
        let x = vec![0.0, 1.0];
        let y = vec![0.0, 1.0];
        let z = vec![0.0, 1.0];
        // degree 1,1 needs 4 points
        assert!(bivariate_polynomial(&x, &y, &z, 1, 1).is_err());
    }

    #[test]
    fn test_chebyshev_newton_polynomial_approx() {
        // Approximate sin on [0, pi] with 8 Chebyshev nodes
        let (nodes, dd) = chebyshev_newton_polynomial(0.0, std::f64::consts::PI, 8, &f64::sin)
            .expect("test: should succeed");
        // Check a few interior points
        for &t in &[0.3, 0.8, 1.5, 2.0, 2.7] {
            let val = newton_polynomial(&nodes, &dd, t).expect("test: should succeed");
            let expected = t.sin();
            assert!(
                (val - expected).abs() < 1e-5,
                "sin({t}) ≈ {val}, expected {expected}"
            );
        }
    }

    #[test]
    fn test_make_newton_polynomial() {
        let x = vec![0.0, 1.0, 2.0, 3.0];
        let y = vec![0.0, 1.0, 4.0, 9.0]; // n^2
        let poly = make_newton_polynomial(x, &y).expect("test: should succeed");
        assert!((poly(2.5) - 6.25).abs() < 1e-8, "poly(2.5)={}", poly(2.5));
    }
}
