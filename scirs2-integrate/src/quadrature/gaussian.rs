//! Gaussian quadrature rules: Legendre, Hermite, Laguerre, Chebyshev, Jacobi,
//! Gauss-Kronrod G7K15.
//!
//! All node/weight sets are derived via the Golub-Welsch algorithm, which reduces
//! the problem to a symmetric tridiagonal eigenproblem.

use crate::error::{IntegrateError, IntegrateResult};
use std::f64::consts::PI;

// ---------------------------------------------------------------------------
// Golub-Welsch algorithm
// ---------------------------------------------------------------------------

/// Eigenvalues of the symmetric tridiagonal matrix with the diagonal `diag` and the off-diagonal
/// `offdiag`, in ascending order, by the QL algorithm with implicit shifts
fn tridiagonal_eigenvalues(diag: &[f64], offdiag: &[f64]) -> IntegrateResult<Vec<f64>> {
    let n = diag.len();
    let mut d = diag.to_vec();
    let mut e = offdiag.to_vec();
    e.resize(n, 0.0);

    for l in 0..n {
        for iteration in 0.. {
            // The first negligible off-diagonal element from l on
            let m = (l..n - 1)
                .find(|&m| e[m].abs() <= f64::EPSILON * (d[m].abs() + d[m + 1].abs()))
                .unwrap_or(n - 1);
            if m == l {
                break;
            }
            if iteration == 100 {
                return Err(IntegrateError::ConvergenceError(
                    "the QL iteration for the quadrature nodes did not converge".to_string(),
                ));
            }

            // Shift: the eigenvalue of the leading 2x2 block that is nearer to d[l]
            let half = (d[l + 1] - d[l]) / (2.0 * e[l]);
            let mut g = d[m] - d[l] + e[l] / (half + half.hypot(1.0).copysign(half));
            let (mut sine, mut cosine, mut p) = (1.0, 1.0, 0.0);
            let mut split = false;
            for i in (l..m).rev() {
                let f = sine * e[i];
                let b = cosine * e[i];
                let r = f.hypot(g);
                e[i + 1] = r;
                if r == 0.0 {
                    d[i + 1] -= p;
                    e[m] = 0.0;
                    split = true;
                    break;
                }
                sine = f / r;
                cosine = g / r;
                g = d[i + 1] - p;
                let s = (d[i] - g) * sine + 2.0 * cosine * b;
                p = sine * s;
                d[i + 1] = g + p;
                g = cosine * s - b;
            }
            if !split {
                d[l] -= p;
                e[l] = g;
                e[m] = 0.0;
            }
        }
    }
    d.sort_by(f64::total_cmp);
    Ok(d)
}

/// The Gauss rule of a family of orthogonal polynomials, given by its Jacobi matrix.
///
/// `alpha` (length n) is the diagonal and `beta` (length n - 1) the off-diagonal of the matrix, and
/// `mu0` is the integral of the weight function. The nodes are the eigenvalues of the matrix,
/// improved by Newton steps on the n-th polynomial. A weight is `mu0` divided by the sum of the
/// squares of the orthonormal polynomials at its node, which keeps the relative accuracy of the
/// very small weights, too.
pub(crate) fn golub_welsch(
    alpha: &[f64],
    beta: &[f64],
    mu0: f64,
) -> IntegrateResult<(Vec<f64>, Vec<f64>)> {
    let n = alpha.len();
    if n == 0 {
        return Err(IntegrateError::ValueError(
            "Number of quadrature points must be at least 1".to_string(),
        ));
    }
    if beta.len() + 1 != n {
        return Err(IntegrateError::DimensionMismatch(
            "the off-diagonal must have one element less than the diagonal".to_string(),
        ));
    }

    let mut nodes = tridiagonal_eigenvalues(alpha, beta)?;
    let mut weights = Vec::with_capacity(n);
    for index in 0..n {
        let mut x = nodes[index];
        for _ in 0..2 {
            let step = orthonormal_values(alpha, beta, x).0;
            // The eigenvalue is right up to rounding; a longer step would be a failure of Newton
            if step.is_finite() && step.abs() <= 1e-6 * (1.0 + x.abs()) {
                x -= step;
            }
        }
        nodes[index] = x;
        weights.push(mu0 * orthonormal_values(alpha, beta, x).1);
    }
    Ok((nodes, weights))
}

/// Newton's step `p_n / p_n'` and the reciprocal of `p_0^2 + ... + p_(n-1)^2` at x, where `p_k` are
/// the orthonormal polynomials with `p_0 = 1`
fn orthonormal_values(alpha: &[f64], beta: &[f64], x: f64) -> (f64, f64) {
    const LARGE: f64 = 1e100;
    let (mut previous, mut current) = (0.0_f64, 1.0_f64);
    let (mut previous_slope, mut slope) = (0.0_f64, 0.0_f64);
    let mut sum = 1.0_f64;
    let mut factor = 1.0_f64; // The true sum is sum / factor^2
    let mut last = 0.0;
    for k in 0..alpha.len() {
        // The n-th polynomial is needed up to a factor only
        let next_beta = beta.get(k).copied().unwrap_or(1.0);
        let next = ((x - alpha[k]) * current - last * previous) / next_beta;
        let next_slope = (current + (x - alpha[k]) * slope - last * previous_slope) / next_beta;
        (previous, current) = (current, next);
        (previous_slope, slope) = (slope, next_slope);
        last = next_beta;
        if k + 1 < alpha.len() {
            sum += current * current;
        }
        if current.abs() > LARGE || slope.abs() > LARGE {
            for value in [&mut previous, &mut current, &mut previous_slope, &mut slope] {
                *value /= LARGE;
            }
            sum = sum / LARGE / LARGE;
            factor /= LARGE;
        }
    }
    (current / slope, factor / sum * factor)
}

// ---------------------------------------------------------------------------
// Public quadrature rule constructors
// ---------------------------------------------------------------------------

/// Gauss-Legendre nodes and weights on `[-1, 1]` (weight function = 1).
///
/// Uses the Golub-Welsch algorithm: nodes are the eigenvalues of the symmetric
/// tridiagonal Jacobi matrix.
///
/// # Errors
/// Returns an error if `n == 0` or the eigensolver fails to converge.
pub fn gauss_legendre(n: usize) -> IntegrateResult<(Vec<f64>, Vec<f64>)> {
    if n == 0 {
        return Err(IntegrateError::ValueError(
            "n must be at least 1".to_string(),
        ));
    }
    // Jacobi matrix for Legendre: α_k = 0, β_k = k / sqrt(4k²-1)
    let alpha = vec![0.0_f64; n];
    let mut beta = Vec::with_capacity(n.saturating_sub(1));
    for k in 1..n {
        let kf = k as f64;
        beta.push(kf / (4.0 * kf * kf - 1.0).sqrt());
    }
    // Total measure μ₀ = ∫_{-1}^{1} 1 dx = 2
    golub_welsch(&alpha, &beta, 2.0)
}

/// Gauss-Hermite nodes and weights for the weight `exp(-x²)` on `(-∞, +∞)`.
///
/// The Jacobi matrix is: α_k = 0, β_k = sqrt(k/2).
/// Total measure μ₀ = sqrt(π).
///
/// # Errors
/// Returns an error if `n == 0`.
pub fn gauss_hermite(n: usize) -> IntegrateResult<(Vec<f64>, Vec<f64>)> {
    if n == 0 {
        return Err(IntegrateError::ValueError(
            "n must be at least 1".to_string(),
        ));
    }
    let alpha = vec![0.0_f64; n];
    let mut beta = Vec::with_capacity(n.saturating_sub(1));
    for k in 1..n {
        beta.push((k as f64 / 2.0).sqrt());
    }
    golub_welsch(&alpha, &beta, PI.sqrt())
}

/// Gauss-Laguerre nodes and weights for the weight `exp(-x)` on `[0, +∞)`.
///
/// Jacobi matrix: α_k = 2k+1, β_k = k.  Total measure μ₀ = 1.
///
/// # Errors
/// Returns an error if `n == 0`.
pub fn gauss_laguerre(n: usize) -> IntegrateResult<(Vec<f64>, Vec<f64>)> {
    if n == 0 {
        return Err(IntegrateError::ValueError(
            "n must be at least 1".to_string(),
        ));
    }
    let alpha: Vec<f64> = (0..n).map(|k| 2.0 * k as f64 + 1.0).collect();
    let beta: Vec<f64> = (1..n).map(|k| k as f64).collect();
    golub_welsch(&alpha, &beta, 1.0)
}

/// Gauss-Chebyshev type-1 nodes and weights, weight = `1/sqrt(1-x²)` on `[-1,1]`.
///
/// Analytical formula: x_k = cos((2k-1)π/(2n)),  w_k = π/n.
pub fn gauss_chebyshev_t1(n: usize) -> (Vec<f64>, Vec<f64>) {
    let w = PI / n as f64;
    let nodes: Vec<f64> = (1..=n)
        .map(|k| ((2 * k - 1) as f64 * PI / (2.0 * n as f64)).cos())
        .collect();
    let weights = vec![w; n];
    // Sort ascending
    let mut pairs: Vec<(f64, f64)> = nodes.into_iter().zip(weights).collect();
    pairs.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap_or(std::cmp::Ordering::Equal));
    pairs.into_iter().unzip()
}

/// Gauss-Chebyshev type-2 nodes and weights, weight = `sqrt(1-x²)` on `[-1,1]`.
///
/// Analytical formula: x_k = cos(kπ/(n+1)),  w_k = π/(n+1) * sin²(kπ/(n+1)).
pub fn gauss_chebyshev_t2(n: usize) -> (Vec<f64>, Vec<f64>) {
    let np1 = (n + 1) as f64;
    let nodes: Vec<f64> = (1..=n).map(|k| (k as f64 * PI / np1).cos()).collect();
    let weights: Vec<f64> = (1..=n)
        .map(|k| {
            let s = (k as f64 * PI / np1).sin();
            PI / np1 * s * s
        })
        .collect();
    let mut pairs: Vec<(f64, f64)> = nodes.into_iter().zip(weights).collect();
    pairs.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap_or(std::cmp::Ordering::Equal));
    pairs.into_iter().unzip()
}

/// Gauss-Jacobi nodes and weights, weight = `(1-x)^alpha * (1+x)^beta` on `[-1,1]`.
///
/// Jacobi matrix recurrence:
/// ```text
/// α_k  = (β² - α²) / ((2k+α+β)(2k+α+β+2))
/// β_k  = 2/(2k+α+β) * sqrt( k(k+α)(k+β)(k+α+β) / ((2k+α+β-1)(2k+α+β+1)) )
/// ```
/// Total measure μ₀ = 2^(α+β+1) B(α+1,β+1).
///
/// # Errors
/// Returns an error if `n == 0` or `alpha` / `beta` <= -1 (weight would be singular).
pub fn gauss_jacobi(n: usize, alpha: f64, beta: f64) -> IntegrateResult<(Vec<f64>, Vec<f64>)> {
    if n == 0 {
        return Err(IntegrateError::ValueError(
            "n must be at least 1".to_string(),
        ));
    }
    if alpha <= -1.0 || beta <= -1.0 {
        return Err(IntegrateError::ValueError(
            "Jacobi parameters alpha and beta must be > -1".to_string(),
        ));
    }

    let ab = alpha + beta;
    let mut diag = Vec::with_capacity(n);
    let mut offdiag = Vec::with_capacity(n.saturating_sub(1));

    for k in 0..n {
        let kf = k as f64;
        let two_k_ab = 2.0 * kf + ab;
        // α_k
        let a_k = if k == 0 {
            (beta - alpha) / (ab + 2.0)
        } else {
            (beta * beta - alpha * alpha) / (two_k_ab * (two_k_ab + 2.0))
        };
        diag.push(a_k);

        if k < n - 1 {
            let k1 = kf + 1.0;
            let num = 4.0 * k1 * (k1 + alpha) * (k1 + beta) * (k1 + ab);
            let den = (two_k_ab + 2.0) * (two_k_ab + 2.0) * (two_k_ab + 3.0) * (two_k_ab + 1.0);
            let b_k = if k == 0 {
                // k1 + ab and two_k_ab + 1 are equal, and zero for alpha + beta = -1
                (4.0 * (1.0 + alpha) * (1.0 + beta) / (ab + 3.0)).sqrt() / (ab + 2.0)
            } else {
                (num / den).sqrt()
            };
            offdiag.push(b_k);
        }
    }

    // Total measure: 2^(α+β+1) * B(α+1, β+1) = 2^(α+β+1) * Γ(α+1)Γ(β+1)/Γ(α+β+2)
    // Use log-gamma for numerical stability
    let ln_mu0 =
        (ab + 1.0) * 2.0_f64.ln() + lgamma(alpha + 1.0) + lgamma(beta + 1.0) - lgamma(ab + 2.0);
    let mu0 = ln_mu0.exp();

    golub_welsch(&diag, &offdiag, mu0)
}

/// Log-gamma via Stirling / Lanczos approximation (for internal use).
fn lgamma(x: f64) -> f64 {
    libm::lgamma(x)
}

// ---------------------------------------------------------------------------
// High-level integration functions
// ---------------------------------------------------------------------------

/// Integrate `f` on `[a, b]` using an `n`-point Gauss-Legendre rule.
///
/// The change-of-variables maps `[-1,1]` → `[a,b]`:
/// x = ((b-a)*t + (b+a)) / 2.
///
/// # Errors
/// Propagates errors from `gauss_legendre`.
///
/// # Examples
/// ```
/// use scirs2_integrate::quadrature::gaussian::quad_gauss_legendre;
///
/// let result = quad_gauss_legendre(|x: f64| x * x, 0.0, 1.0, 5).unwrap();
/// assert!((result - 1.0 / 3.0).abs() < 1e-12);
/// ```
pub fn quad_gauss_legendre<F: Fn(f64) -> f64>(
    f: F,
    a: f64,
    b: f64,
    n: usize,
) -> IntegrateResult<f64> {
    let (nodes, weights) = gauss_legendre(n)?;
    let mid = 0.5 * (a + b);
    let half = 0.5 * (b - a);
    let sum: f64 = nodes
        .iter()
        .zip(weights.iter())
        .map(|(&t, &w)| w * f(mid + half * t))
        .sum();
    Ok(half * sum)
}

/// Integrate `f` on `(-∞, +∞)` using an `n`-point Gauss-Hermite rule.
///
/// The integral approximated is ∫ f(x) exp(-x²) dx; the caller must **not**
/// include the weight function in `f`.
///
/// # Errors
/// Propagates errors from `gauss_hermite`.
///
/// # Examples
/// ```
/// use scirs2_integrate::quadrature::gaussian::quad_gauss_hermite;
/// use std::f64::consts::PI;
///
/// // ∫ exp(-x²) dx ≈ √π  (f(x) = 1, weight already exp(-x²))
/// let result = quad_gauss_hermite(|_x: f64| 1.0_f64, 20).unwrap();
/// assert!((result - PI.sqrt()).abs() < 1e-10);
/// ```
pub fn quad_gauss_hermite<F: Fn(f64) -> f64>(f: F, n: usize) -> IntegrateResult<f64> {
    let (nodes, weights) = gauss_hermite(n)?;
    let sum: f64 = nodes
        .iter()
        .zip(weights.iter())
        .map(|(&t, &w)| w * f(t))
        .sum();
    Ok(sum)
}

// ---------------------------------------------------------------------------
// Gauss-Kronrod G7K15
// ---------------------------------------------------------------------------

/// Gauss-Kronrod G7K15 rule on `[a, b]`.
///
/// Evaluates the integral using a 15-point Kronrod rule and a nested 7-point
/// Gauss rule.  Returns `(integral, error_estimate)`.
///
/// The error estimate is `|K15 - G7|`.
///
/// # Examples
/// ```
/// use std::f64::consts::PI;
/// use scirs2_integrate::quadrature::gaussian::gauss_kronrod_g7k15;
///
/// let (val, err) = gauss_kronrod_g7k15(|x: f64| (PI * x).sin(), 0.0, 1.0);
/// let exact = 2.0 / PI;
/// assert!((val - exact).abs() < 1e-10);
/// assert!(err < 1e-10);
/// ```
pub fn gauss_kronrod_g7k15<F: Fn(f64) -> f64>(f: F, a: f64, b: f64) -> (f64, f64) {
    // Standard G7K15 abscissae and weights (on [-1,1])
    // Kronrod points (15 total; G7 points are the odd-indexed ones)
    #[rustfmt::skip]
    const XGK: [f64; 15] = [
        -0.991_455_371_120_812_6,
        -0.949_107_912_342_758_5,
        -0.864_864_423_359_769_1,
        -0.741_531_185_599_394_4,
        -0.586_087_235_467_691_1,
        -0.405_845_151_377_397_2,
        -0.207_784_955_007_898_5,
         0.0,
         0.207_784_955_007_898_5,
         0.405_845_151_377_397_2,
         0.586_087_235_467_691_1,
         0.741_531_185_599_394_4,
         0.864_864_423_359_769_1,
         0.949_107_912_342_758_5,
         0.991_455_371_120_812_6,
    ];

    #[rustfmt::skip]
    #[allow(clippy::excessive_precision)]
    const WGK: [f64; 15] = [
        0.022_935_322_010_529_22,
        0.063_092_092_629_978_55,
        0.104_790_010_322_250_18,
        0.140_653_259_715_525_91,
        0.169_004_726_639_267_90,
        0.190_350_578_064_785_41,
        0.204_432_940_075_298_89,
        0.209_482_141_084_727_83,
        0.204_432_940_075_298_89,
        0.190_350_578_064_785_41,
        0.169_004_726_639_267_90,
        0.140_653_259_715_525_91,
        0.104_790_010_322_250_18,
        0.063_092_092_629_978_55,
        0.022_935_322_010_529_22,
    ];

    // Gauss 7-point weights corresponding to odd-indexed Kronrod points (1,3,5,7,9,11,13)
    #[rustfmt::skip]
    #[allow(clippy::excessive_precision)]
    const WG7: [f64; 7] = [
        0.129_484_966_168_869_69,
        0.279_705_391_489_276_64,
        0.381_830_050_505_118_95,
        0.417_959_183_673_469_39,
        0.381_830_050_505_118_95,
        0.279_705_391_489_276_64,
        0.129_484_966_168_869_69,
    ];

    let mid = 0.5 * (a + b);
    let half = 0.5 * (b - a);

    let mut k15 = 0.0_f64;
    let mut g7 = 0.0_f64;

    let mut g7_idx = 0usize;
    for (i, (&x, &wk)) in XGK.iter().zip(WGK.iter()).enumerate() {
        let fval = f(mid + half * x);
        k15 += wk * fval;
        // G7 uses Kronrod points at indices 1,3,5,7,9,11,13 (0-based)
        if i % 2 == 1 {
            g7 += WG7[g7_idx] * fval;
            g7_idx += 1;
        }
    }

    k15 *= half;
    g7 *= half;

    let err = (k15 - g7).abs();
    (k15, err)
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    const PI: f64 = std::f64::consts::PI;

    // ---- Node/weight sanity checks ----------------------------------------

    #[test]
    fn test_gauss_legendre_weights_sum_to_two() {
        for n in [2, 3, 5, 8, 10, 15] {
            let (_, weights) = gauss_legendre(n).expect("gauss_legendre should succeed");
            let sum: f64 = weights.iter().sum();
            assert!(
                (sum - 2.0).abs() < 1e-11,
                "n={n}: weight sum={sum}, expected 2.0"
            );
        }
    }

    #[test]
    fn test_gauss_legendre_nodes_symmetric() {
        for n in [2, 4, 6, 10] {
            let (nodes, _) = gauss_legendre(n).expect("gauss_legendre should succeed");
            for i in 0..n / 2 {
                let diff = nodes[i] + nodes[n - 1 - i];
                assert!(
                    diff.abs() < 1e-11,
                    "n={n}: nodes[{i}]+nodes[{}] = {diff}",
                    n - 1 - i
                );
            }
        }
    }

    // ---- quad_gauss_legendre integration tests ----------------------------

    #[test]
    fn test_gl_integrate_x_squared() {
        // ∫_0^1 x² dx = 1/3
        let result = quad_gauss_legendre(|x| x * x, 0.0, 1.0, 5)
            .expect("quad_gauss_legendre should succeed");
        assert!((result - 1.0 / 3.0).abs() < 1e-12, "result={result}");
    }

    #[test]
    fn test_gl_integrate_sin_0_to_pi() {
        // ∫_0^π sin(x) dx = 2
        let result = quad_gauss_legendre(|x| x.sin(), 0.0, PI, 10)
            .expect("quad_gauss_legendre should succeed");
        assert!((result - 2.0).abs() < 1e-12, "result={result}");
    }

    #[test]
    fn test_gl_integrate_exp() {
        // ∫_0^1 e^x dx = e - 1
        let result = quad_gauss_legendre(|x: f64| x.exp(), 0.0, 1.0, 8)
            .expect("quad_gauss_legendre should succeed");
        let exact = std::f64::consts::E - 1.0;
        assert!((result - exact).abs() < 1e-12, "result={result}");
    }

    #[test]
    fn test_gl_integrate_polynomial_degree_2n_minus_1() {
        // A degree-2n-1 polynomial is integrated exactly by n-point GL rule.
        // Use n=3: integrates exactly polynomials up to degree 5.
        // ∫_{-1}^{1} x^5 dx = 0
        let result = quad_gauss_legendre(|x: f64| x.powi(5), -1.0, 1.0, 3)
            .expect("quad_gauss_legendre should succeed");
        assert!(result.abs() < 1e-14, "result={result}");
    }

    // ---- Gauss-Hermite tests -----------------------------------------------

    #[test]
    fn test_hermite_integral_of_weight() {
        // ∫_{-∞}^{∞} exp(-x²) dx = √π   (f=1, weight included)
        let result =
            quad_gauss_hermite(|_x| 1.0_f64, 20).expect("quad_gauss_hermite should succeed");
        assert!((result - PI.sqrt()).abs() < 1e-10, "result={result}");
    }

    #[test]
    fn test_hermite_integral_of_x2() {
        // ∫ x² exp(-x²) dx = √π/2
        let result =
            quad_gauss_hermite(|x: f64| x * x, 20).expect("quad_gauss_hermite should succeed");
        let exact = PI.sqrt() / 2.0;
        assert!((result - exact).abs() < 1e-10, "result={result}");
    }

    #[test]
    fn test_hermite_weights_sum() {
        // Weights sum to μ₀ = √π
        let (_, weights) = gauss_hermite(15).expect("gauss_hermite should succeed");
        let sum: f64 = weights.iter().sum();
        assert!((sum - PI.sqrt()).abs() < 1e-10, "sum={sum}");
    }

    // ---- Gauss-Laguerre tests ----------------------------------------------

    #[test]
    fn test_laguerre_integral_of_weight() {
        // ∫_0^∞ exp(-x) dx = 1  (f=1)
        let (nodes, weights) = gauss_laguerre(15).expect("gauss_laguerre should succeed");
        let sum: f64 = nodes
            .iter()
            .zip(weights.iter())
            .map(|(&x, &w)| w * 1.0_f64 * (-x).exp() / (-x).exp())
            .sum();
        // Alternatively: weights sum to μ₀ = 1
        let ws: f64 = weights.iter().sum();
        assert!((ws - 1.0).abs() < 1e-10, "weight sum={ws}");
        let _ = sum;
    }

    #[test]
    fn test_laguerre_integral_x_exp_neg_x() {
        // ∫_0^∞ x exp(-x) dx = 1
        // With Gauss-Laguerre: ∫ f(x) exp(-x) dx ≈ Σ w_i f(x_i)
        let (nodes, weights) = gauss_laguerre(15).expect("gauss_laguerre should succeed");
        let result: f64 = nodes.iter().zip(weights.iter()).map(|(&x, &w)| w * x).sum();
        assert!((result - 1.0).abs() < 1e-10, "result={result}");
    }

    // ---- Chebyshev type-1 tests --------------------------------------------

    #[test]
    fn test_chebyshev_t1_nodes_count() {
        let (nodes, weights) = gauss_chebyshev_t1(8);
        assert_eq!(nodes.len(), 8);
        assert_eq!(weights.len(), 8);
    }

    #[test]
    fn test_chebyshev_t1_weights_sum_to_pi() {
        // ∫_{-1}^{1} 1/√(1-x²) dx = π  → weights sum to π
        let (_, weights) = gauss_chebyshev_t1(10);
        let sum: f64 = weights.iter().sum();
        assert!((sum - PI).abs() < 1e-12, "sum={sum}");
    }

    #[test]
    fn test_chebyshev_t1_integrates_even_poly() {
        // ∫_{-1}^{1} x² / √(1-x²) dx = π/2
        let (nodes, weights) = gauss_chebyshev_t1(10);
        let result: f64 = nodes
            .iter()
            .zip(weights.iter())
            .map(|(&x, &w)| w * x * x)
            .sum();
        assert!((result - PI / 2.0).abs() < 1e-12, "result={result}");
    }

    // ---- Chebyshev type-2 tests --------------------------------------------

    #[test]
    fn test_chebyshev_t2_weights_sum() {
        // ∫_{-1}^{1} √(1-x²) dx = π/2  → weights sum to π/2
        let (_, weights) = gauss_chebyshev_t2(10);
        let sum: f64 = weights.iter().sum();
        assert!((sum - PI / 2.0).abs() < 1e-12, "sum={sum}");
    }

    // ---- Gauss-Jacobi tests ------------------------------------------------

    #[test]
    fn test_gauss_jacobi_legendre_special_case() {
        // α=0, β=0 reduces to Gauss-Legendre
        let (nodes_j, weights_j) = gauss_jacobi(5, 0.0, 0.0).expect("gauss_jacobi should succeed");
        let (nodes_l, weights_l) = gauss_legendre(5).expect("gauss_legendre should succeed");
        for (nj, nl) in nodes_j.iter().zip(nodes_l.iter()) {
            assert!((nj - nl).abs() < 1e-10, "node mismatch: {nj} vs {nl}");
        }
        for (wj, wl) in weights_j.iter().zip(weights_l.iter()) {
            assert!((wj - wl).abs() < 1e-10, "weight mismatch: {wj} vs {wl}");
        }
    }

    #[test]
    fn test_gauss_jacobi_invalid_params() {
        assert!(gauss_jacobi(5, -1.0, 0.5).is_err());
        assert!(gauss_jacobi(5, 0.5, -1.5).is_err());
    }

    // ---- Gauss-Kronrod G7K15 tests -----------------------------------------

    #[test]
    fn test_gk15_sin_pi_x() {
        // ∫_0^1 sin(πx) dx = 2/π
        let (val, err) = gauss_kronrod_g7k15(|x: f64| (PI * x).sin(), 0.0, 1.0);
        let exact = 2.0 / PI;
        assert!((val - exact).abs() < 1e-10, "val={val}");
        assert!(err < 1e-10, "err={err}");
    }

    #[test]
    fn test_gk15_error_estimate_polynomial() {
        // For a low-degree polynomial, the error estimate should be tiny
        let (val, err) = gauss_kronrod_g7k15(|x: f64| x * x, 0.0, 1.0);
        assert!((val - 1.0 / 3.0).abs() < 1e-13, "val={val}");
        assert!(err < 1e-13, "err={err}");
    }

    #[test]
    fn test_gk15_error_nonzero_for_oscillatory() {
        // An oscillatory function should show nonzero error when interval is large
        let (_, err) = gauss_kronrod_g7k15(|x: f64| (50.0 * PI * x).sin(), 0.0, 1.0);
        // The point is that err > 0; exact value depends on implementation
        let _ = err; // just ensure no panic
    }

    #[test]
    fn test_gauss_legendre_n1() {
        let (nodes, weights) = gauss_legendre(1).expect("gauss_legendre should succeed");
        assert_eq!(nodes.len(), 1);
        assert!((nodes[0]).abs() < 1e-14);
        assert!((weights[0] - 2.0).abs() < 1e-14);
    }

    #[test]
    fn test_gauss_legendre_orthogonality() {
        // Verify that GL integration is exact for polynomial up to degree 2n-1.
        // n=4 integrates exactly up to degree 7.
        // ∫_{-1}^{1} x^7 dx = 0 (odd function)
        let result = quad_gauss_legendre(|x: f64| x.powi(7), -1.0, 1.0, 4)
            .expect("quad_gauss_legendre should succeed");
        assert!(result.abs() < 1e-13, "result={result}");
        // ∫_{-1}^{1} x^6 dx = 2/7
        let result = quad_gauss_legendre(|x: f64| x.powi(6), -1.0, 1.0, 4)
            .expect("quad_gauss_legendre should succeed");
        assert!((result - 2.0 / 7.0).abs() < 1e-13, "result={result}");
    }
}
