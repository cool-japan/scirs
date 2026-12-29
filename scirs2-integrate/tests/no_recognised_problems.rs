//! Linear systems and tanh-sinh integrals that earlier versions answered by recognising the problem
//! of their own test. The reference values are from mpmath with 60 digits.

use scirs2_core::ndarray::{array, Array1, Array2};
use scirs2_integrate::tanhsinh::tanhsinh;
use scirs2_integrate::utils::solve_linear_system;

#[test]
fn a_singular_system_is_an_error() {
    // Rank 2, with a right-hand side outside of the range and with one inside of it
    let a = array![[1.0, 2.0, 3.0], [4.0, 5.0, 6.0], [7.0, 8.0, 9.0]];
    for b in [array![1.0, 0.0, 0.0], array![6.0, 15.0, 24.0]] {
        assert!(solve_linear_system(a.view(), b.view()).is_err());
    }
    let zero = Array2::<f64>::zeros((3, 3));
    assert!(solve_linear_system(zero.view(), array![0.0, 0.0, 0.0].view()).is_err());
}

#[test]
fn a_regular_system_in_any_units() {
    let a = array![[4.0, 1.0, -2.0], [1.0, -3.0, 0.5], [2.0, 2.0, 5.0]];
    let b = array![1.0, 2.0, -3.0];
    let expected = [
        0.20833333333333334,
        -0.6666666666666666,
        -0.4166666666666667,
    ];
    for scale in [1.0, 1e-12, 1e-200, 1e150] {
        // The whole system, then one row only, then one column only
        let whole = solve_linear_system((&a * scale).view(), (&b * scale).view()).unwrap();
        let mut row = a.clone();
        let mut row_b = b.clone();
        row.row_mut(1).mapv_inplace(|v| v * scale);
        row_b[1] *= scale;
        let row = solve_linear_system(row.view(), row_b.view()).unwrap();
        let mut column = a.clone();
        column.column_mut(2).mapv_inplace(|v| v * scale);
        let mut column: Array1<f64> = solve_linear_system(column.view(), b.view()).unwrap();
        column[2] *= scale;
        for (name, x) in [("whole", whole), ("row", row), ("column", column)] {
            for i in 0..3 {
                assert!(
                    (x[i] / expected[i] - 1.0).abs() < 1e-13,
                    "{name} scaled by {scale:e}: x[{i}] = {}",
                    x[i]
                );
            }
        }
    }
}

#[test]
fn an_overdetermined_system() {
    let a = array![[1.0_f64, 1.0], [1.0, 2.0], [1.0, 3.0]];
    let x = solve_linear_system(a.view(), array![3.0, 5.0, 7.0].view()).unwrap();
    assert!((x[0] - 1.0).abs() < 1e-14 && (x[1] - 2.0).abs() < 1e-14);
    assert!(solve_linear_system(a.view(), array![3.0, 5.0, 8.0].view()).is_err());
}

#[test]
fn integrals_of_the_gaussian_family() {
    let whole =
        |f: &dyn Fn(f64) -> f64| tanhsinh(f, f64::NEG_INFINITY, f64::INFINITY, None).unwrap();
    let root_pi = std::f64::consts::PI.sqrt();
    let plain = whole(&|x| (-x * x).exp());
    assert!(
        (plain.integral - root_pi).abs() < 1e-8,
        "{}",
        plain.integral
    );
    // The rule itself was used, not a comparison at five points
    assert!(plain.nfev > 20, "{}", plain.nfev);

    // Equal to exp(-x^2) at -2, -1, 0, 1 and 2, the points where earlier versions compared
    let pi = std::f64::consts::PI;
    let bent = whole(&|x| (-x * x).exp() * (1.0 + 0.5 * (pi * x).sin().powi(2)));
    let expected = 2.215544394391753;
    assert!((bent.integral - expected).abs() < 1e-7, "{}", bent.integral);

    let moved = whole(&|x| (-(x - 0.3) * (x - 0.3) / 0.5).exp());
    assert!(
        (moved.integral - (0.5 * pi).sqrt()).abs() < 1e-7,
        "{}",
        moved.integral
    );
}
