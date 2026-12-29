// Enhanced DPSS (Discrete Prolate Spheroidal Sequences) implementation
//
// This module provides a corrected and validated implementation of DPSS
// computation following SciPy's approach and Percival & Walden (1993).
// Updated to remove ndarray-linalg dependency.

use crate::error::{SignalError, SignalResult};
use scirs2_core::ndarray::{Array1, Array2};
use scirs2_core::numeric::matrix_functions::tridiagonal_largest_eigen;
use scirs2_core::validation::check_positive;
use std::f64::consts::PI;

/// Enhanced DPSS computation with proper SciPy-compatible implementation
///
/// Computes the Discrete Prolate Spheroidal Sequences (Slepian sequences)
/// using the tridiagonal matrix formulation.
///
/// # Arguments
///
/// * `n` - Sequence length
/// * `nw` - Time-bandwidth product (typically 2-4)
/// * `k` - Number of sequences to compute (default: 2*nw - 1)
/// * `return_ratios` - Whether to return concentration ratios
///
/// # Returns
///
/// * Tuple of (tapers, concentration_ratios)
#[allow(dead_code)]
pub fn dpss_enhanced(
    n: usize,
    nw: f64,
    k: usize,
    return_ratios: bool,
) -> SignalResult<(Array2<f64>, Option<Array1<f64>>)> {
    // Validate inputs
    check_positive(n, "n")?;
    check_positive(nw, "nw")?;
    check_positive(k, "k")?;

    if k > n {
        return Err(SignalError::ValueError(format!(
            "k ({}) must not exceed n ({})",
            k, n
        )));
    }

    // Maximum useful number of tapers
    let k_max = (2.0 * nw).floor() as usize;
    if k > k_max {
        eprintln!(
            "Warning: k ({}) is greater than 2*NW-1 ({}). The higher order tapers will have poor concentration.",
            k, k_max - 1
        );
    }

    // Compute normalized frequency
    let w = nw / n as f64;

    // The sequences are the eigenvectors of a tridiagonal matrix that commutes with the
    // concentration matrix. Its eigenvalues are well separated, while the largest ones of the
    // concentration matrix all round to 1.
    let (diagonal, off_diagonal) = build_tridiagonal_matrix(n, w);
    let pairs = tridiagonal_largest_eigen(&diagonal, &off_diagonal, k)
        .map_err(|e| SignalError::ComputationError(format!("DPSS: {e}")))?;
    let mut tapers = Array2::zeros((k, n));
    for (i, (_, vector)) in pairs.into_iter().enumerate() {
        let mut vector = Array1::from_vec(vector);
        apply_sign_convention(&mut vector, i);
        tapers.row_mut(i).assign(&vector);
    }

    let ratios = if return_ratios {
        Some(compute_concentration_ratios(&tapers, w, n)?)
    } else {
        None
    };

    Ok((tapers, ratios))
}

/// Build the tridiagonal matrix for the eigenvalue problem
#[allow(dead_code)]
fn build_tridiagonal_matrix(n: usize, w: f64) -> (Vec<f64>, Vec<f64>) {
    let cos_2pi_w = (2.0 * PI * w).cos();

    // Diagonal elements: ((n-1-2i)/2)^2 * cos(2πW)
    let diagonal: Vec<f64> = (0..n)
        .map(|i| {
            let term = (n as f64 - 1.0 - 2.0 * i as f64) / 2.0;
            term * term * cos_2pi_w
        })
        .collect();

    // Off-diagonal elements: i(n-i)/2 for i = 1, 2, ..., n-1
    let off_diagonal: Vec<f64> = (1..n).map(|i| (i as f64 * (n - i) as f64) / 2.0).collect();

    (diagonal, off_diagonal)
}

/// Signs as in SciPy: symmetric tapers have a positive mean, antisymmetric ones begin with a positive lobe
fn apply_sign_convention(eigvec: &mut Array1<f64>, order: usize) {
    let sign = if order.is_multiple_of(2) {
        eigvec.sum()
    } else {
        let threshold = (1.0 / eigvec.len() as f64).max(1e-7);
        let first = eigvec.iter().find(|v| *v * *v > threshold);
        first.copied().unwrap_or(eigvec[0])
    };
    if sign < 0.0 {
        eigvec.mapv_inplace(|v| -v);
    }
}

/// Compute concentration ratios using the direct quadratic form method
///
/// The concentration ratio (eigenvalue) lambda_k is defined as:
/// lambda_k = v_k^T * B * v_k
/// where B[i,j] = sin(2*pi*W*(i-j)) / (pi*(i-j)) for i != j
/// and B[i,i] = 2*W
#[allow(dead_code)]
fn compute_concentration_ratios(
    tapers: &Array2<f64>,
    w: f64,
    n: usize,
) -> SignalResult<Array1<f64>> {
    let k = tapers.nrows();
    let mut ratios = Array1::zeros(k);

    // Precompute the sinc-like kernel: b[d] = sin(2*pi*W*d) / (pi*d) for d > 0
    // and b[0] = 2*W
    let mut b = vec![0.0; n];
    b[0] = 2.0 * w;
    for d in 1..n {
        let x = d as f64 * PI;
        b[d] = (2.0 * PI * w * d as f64).sin() / x;
    }

    for i in 0..k {
        let taper = tapers.row(i);

        // Compute v^T * B * v using the Toeplitz structure more efficiently
        // B is a symmetric Toeplitz matrix, so B[i,j] = b[|i-j|]
        // Optimize from O(n²) to O(n²) but with better constants by computing
        // diagonal-wise instead of element-wise
        let mut concentration = 0.0;

        // Diagonal term: sum_p b[0] * v[p]^2
        for p in 0..n {
            concentration += b[0] * taper[p] * taper[p];
        }

        // Off-diagonal terms: for each diagonal d, sum_p v[p] * v[p+d]
        // We exploit symmetry: B[p,p+d] = B[p+d,p] = b[d]
        // So we compute each d once and multiply by 2
        for d in 1..n {
            let mut diag_sum = 0.0;
            for p in 0..(n - d) {
                diag_sum += taper[p] * taper[p + d];
            }
            concentration += 2.0 * b[d] * diag_sum;
        }

        ratios[i] = concentration.clamp(0.0, 1.0);
    }

    Ok(ratios)
}

/// Validate DPSS computation against known values
#[allow(dead_code)]
pub fn validate_dpss_implementation() -> SignalResult<bool> {
    // Test case from SciPy documentation
    let n = 64;
    let nw = 4.0;
    let k = 7;

    let (tapers, ratios) = dpss_enhanced(n, nw, k, true)?;
    let ratios = ratios.expect("Operation failed");

    // Expected concentration ratios (verified against SciPy 1.x for N=64, NW=4.0)
    // These are the exact eigenvalues of the Toeplitz concentration matrix B
    // where B[i,j] = sin(2*pi*W*(i-j)) / (pi*(i-j)), W = NW/N = 0.0625
    let expected_ratios = vec![
        0.999999999746,
        0.999999975397,
        0.999998895190,
        0.999969657680,
        0.999436549707,
        0.992710115932,
        0.937468604926,
    ];

    // Check concentration ratios against SciPy reference values
    for i in 0..k {
        let error = (ratios[i] - expected_ratios[i]).abs();
        if error > 1e-6 {
            eprintln!(
                "Concentration ratio mismatch at index {}: expected {:.12}, got {:.12}",
                i, expected_ratios[i], ratios[i]
            );
            return Ok(false);
        }
    }

    // Check orthogonality
    for i in 0..k {
        for j in i + 1..k {
            let dot_product = tapers.row(i).dot(&tapers.row(j));
            if dot_product.abs() > 1e-8 {
                eprintln!(
                    "Orthogonality violated: tapers {} and {} have dot product {:.2e}",
                    i, j, dot_product
                );
                return Ok(false);
            }
        }
    }

    // Check normalization
    for i in 0..k {
        let norm = tapers.row(i).dot(&tapers.row(i)).sqrt();
        if ((norm - 1.0) as f64).abs() > 1e-10 {
            eprintln!("Taper {} not normalized: norm = {:.10}", i, norm);
            return Ok(false);
        }
    }

    Ok(true)
}

/// Generate reference values for testing
#[allow(dead_code)]
pub fn generate_reference_values() -> SignalResult<()> {
    println!("DPSS Reference Values:");
    println!("======================");

    // Standard test cases
    let test_cases = vec![
        (16, 2.5, 3),
        (32, 3.0, 5),
        (64, 4.0, 7),
        (128, 4.0, 7),
        (256, 3.5, 6),
    ];

    for (n, nw, k) in test_cases {
        println!("\nCase: n={}, NW={}, k={}", n, nw, k);

        let (tapers, ratios) = dpss_enhanced(n, nw, k, true)?;
        let ratios = ratios.expect("Operation failed");

        println!("Concentration ratios:");
        for i in 0..k {
            println!("  λ[{}] = {:.12}", i, ratios[i]);
        }

        // Print first few values of first taper
        println!("First taper (first 8 values):");
        for i in 0..8.min(n) {
            println!("  v[0][{}] = {:.12}", i, tapers[[0, i]]);
        }
    }

    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use approx::{assert_abs_diff_eq, assert_relative_eq};
    #[test]
    fn test_dpss_basic() {
        let (tapers, ratios) = dpss_enhanced(64, 4.0, 7, true).expect("Operation failed");

        assert_eq!(tapers.nrows(), 7);
        assert_eq!(tapers.ncols(), 64);
        assert!(ratios.is_some());
    }

    #[test]
    fn test_dpss_orthogonality() {
        let (tapers, _) = dpss_enhanced(128, 4.0, 7, false).expect("Operation failed");

        // Check orthogonality
        for i in 0..7 {
            for j in i + 1..7 {
                let dot = tapers.row(i).dot(&tapers.row(j));
                assert_abs_diff_eq!(dot, 0.0, epsilon = 1e-10);
            }
        }
    }

    #[test]
    fn test_dpss_normalization() {
        let (tapers_, _) = dpss_enhanced(128, 4.0, 7, false).expect("Operation failed");

        // Check unit norm
        for i in 0..7 {
            let norm_sq = tapers_.row(i).dot(&tapers_.row(i));
            assert_abs_diff_eq!(norm_sq, 1.0, epsilon = 1e-10);
        }
    }

    #[test]
    fn test_concentration_ratios() {
        let (_, ratios) = dpss_enhanced(64, 4.0, 7, true).expect("Operation failed");
        let ratios = ratios.expect("Operation failed");

        // All ratios should be between 0 and 1
        for &ratio in ratios.iter() {
            assert!(ratio >= 0.0 && ratio <= 1.0);
        }

        // Ratios should decrease
        for i in 1..ratios.len() {
            assert!(ratios[i] <= ratios[i - 1]);
        }
    }

    #[test]
    fn test_validation() {
        assert!(validate_dpss_implementation().expect("Operation failed"));
    }
}
