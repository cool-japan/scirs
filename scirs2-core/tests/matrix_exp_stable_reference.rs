//! `matrix_exp_stable` against reference values (mpmath, 120 digits).

use scirs2_core::ndarray::{array, Array2};
use scirs2_core::numeric::stable_algorithms::matrix_exp_stable;

fn relative_error(x: &Array2<f64>, expected: &Array2<f64>) -> f64 {
    let sum = |a: &Array2<f64>| a.iter().map(|x| x.abs()).sum::<f64>();
    sum(&(x - expected)) / sum(expected)
}

#[test]
fn reference_values() {
    let a = array![[12.0, -7.0, 3.0], [4.0, -15.0, 6.0], [-3.0, 11.0, 7.0]];
    let expected = array![
        [25499.723177028744, 4999.128093521962, 28787.45026157546],
        [-2161.5899343027772, 2383.738270317337, 4055.6893494984442],
        [-27165.65598358599, 6624.533335085746, -3017.8292563900627]
    ];
    let error = relative_error(&matrix_exp_stable(&a.view(), None).expect("exp"), &expected);
    assert!(error < 1e-13, "relative error {error:.2e}");
}

/// A norm of 1/2 was not scaled, and the series ended after the ninth power.
#[test]
fn rotation_by_half_a_radian() {
    let (s, c) = 0.5_f64.sin_cos();
    let e = matrix_exp_stable(&array![[0.0, 0.5], [-0.5, 0.0]].view(), None).expect("exp");
    let error = relative_error(&e, &array![[c, s], [-s, c]]);
    assert!(error < 1e-15, "relative error {error:.2e}");
}
