//! `FactorAnalysis` against the maximum likelihood fit of a reference (Python: the likelihood of
//! the covariance matrix with the divisor `n`, maximized by L-BFGS-B from several starts, and
//! scikit-learn 1.9.1 `FactorAnalysis`; the same data as in the tests of `scirs2-stats`).
//!
//! The model fits the covariance matrix with the divisor `n - 1`, so its estimates are larger by
//! the factor `n / (n - 1)`; the factor is taken out before the comparison.

use scirs2_core::ndarray::Array2;
use scirs2_transform::{FactorAnalysis, RotationMethod};

const ONE_X: [f64; 120] = [
    -1.198, -0.792, 0.531, -0.565, 0.684, 0.552, -0.438, 0.326, 1.628, 1.025, -0.51, 1.85, -0.018,
    -0.192, -0.686, 0.006, -1.575, -1.126, 0.728, -0.008, 0.116, -0.721, -0.281, -0.225, 0.316,
    1.127, 0.109, -0.391, -1.579, -0.724, 0.408, -1.172, 0.519, -0.253, 0.326, 0.808, 2.558, 1.174,
    -0.75, 1.143, -0.453, -0.35, -0.521, -0.877, 0.194, -0.238, 0.21, 0.379, -1.911, -1.124, 0.61,
    -0.431, 0.131, 0.738, -0.054, -0.415, -1.712, -0.47, 0.855, -1.698, -0.433, -0.476, 1.225,
    -0.856, 1.132, 0.333, 0.629, 0.68, -0.112, -0.957, 0.535, -1.379, 0.89, 1.249, -1.167, 1.185,
    1.693, 0.545, -1.013, 0.685, 0.235, -0.087, -0.543, 0.003, 0.04, -0.257, -0.301, 0.773, 1.188,
    1.368, -1.301, 0.683, 0.23, -0.397, 0.848, -0.508, -0.4, -0.529, -0.081, -0.062, -1.431,
    -0.646, 0.653, -1.355, -0.009, 0.055, 0.458, -0.428, 1.459, 0.174, -0.414, 0.347, 0.056, 0.642,
    0.073, -0.186, -1.486, -1.031, -0.094, -0.376,
];
const ONE_COVARIANCE: [f64; 16] = [
    1.2162140653893938,
    0.6402051379348866,
    -0.46241547755601536,
    0.6722775669130097,
    0.6402051379348866,
    0.5535394634373489,
    -0.28103784037766877,
    0.40858371899262175,
    -0.46241547755601536,
    -0.28103784037766877,
    0.4092694447501852,
    -0.2951170247540281,
    0.6722775669130097,
    0.40858371899262175,
    -0.2951170247540281,
    0.6669404231856695,
];
const ONE_PSI: [f64; 4] = [
    0.16283006487848406,
    0.16444809842759317,
    0.20627787303498227,
    0.23788783955494325,
];

#[test]
fn maximum_likelihood() {
    let x = Array2::from_shape_vec((30, 4), ONE_X.to_vec()).expect("shape");
    for rotation in [RotationMethod::None, RotationMethod::Varimax] {
        let r = FactorAnalysis::new(1)
            .with_rotation(rotation)
            .fit_transform(&x)
            .expect("fit");
        let c = r.loadings.dot(&r.loadings.t()) + Array2::from_diag(&r.uniquenesses);
        for ((i, j), value) in c.indexed_iter() {
            let expected = ONE_COVARIANCE[4 * i + j];
            let error = (value * 29.0 / 30.0 - expected).abs();
            assert!(error < 1e-3, "{i} {j}: {value} instead of {expected}");
        }
        for (a, b) in r.uniquenesses.iter().zip(&ONE_PSI) {
            assert!(
                (a * 29.0 / 30.0 / b - 1.0).abs() < 1e-3,
                "{a} instead of {b}"
            );
        }
    }
}
