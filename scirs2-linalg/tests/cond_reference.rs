//! Condition numbers against NumPy 2.4.6 `numpy.linalg.cond` and, for invertible matrices,
//! mpmath with 60 digits.

// the reference values are written as the other programs printed them
#![allow(clippy::excessive_precision, clippy::approx_constant)]

use scirs2_core::ndarray::{array, Array2};
use scirs2_linalg::{compat, cond, iterative_refinement::condition_number_svd, norms_advanced};

fn hilbert(n: usize) -> Array2<f64> {
    Array2::from_shape_fn((n, n), |(i, j)| 1.0 / (i + j + 1) as f64)
}

const NORMS: [&str; 4] = ["2", "fro", "1", "inf"];

#[test]
fn invertible_matrices() {
    let general = array![[4.0, 1.0, -2.0], [0.5, -3.0, 1.0], [2.0, 0.25, 1.5]];
    let g = [
        2.5395421197327788,
        3.9449974090348484,
        4.875,
        4.5791666666666667,
    ];
    let cases = [
        (general.clone(), g, 1e-14),
        (&general * 1e-200, g, 1e-14),
        (&general * 1e200, g, 1e-14),
        (
            hilbert(4),
            [
                15513.738738930456,
                15613.793559641667,
                28374.99999999611,
                28374.99999999611,
            ],
            1e-10,
        ),
        (
            hilbert(8),
            [
                15257575698.870047,
                15493618033.216426,
                33872791001.155114,
                33872791001.155114,
            ],
            1e-5,
        ),
        (
            hilbert(11),
            [
                522127187451945.94,
                533036627605025.64,
                1231482252169705.5,
                1231482252169705.5,
            ],
            0.1,
        ),
        (array![[1.0, 0.0], [0.0, 1e-14]], [1e14; 4], 1e-14),
        (
            array![[1e-300, 0.0], [0.0, 1e-300]],
            [1.0, 2.0, 1.0, 1.0],
            1e-14,
        ),
        (
            array![[1.0, 1.0], [1.0, 1.0 + 1e-13]],
            [
                40031996687739.742,
                40031996687739.742,
                40031996687741.742,
                40031996687741.742,
            ],
            0.01,
        ),
    ];
    for (a, expected, tolerance) in cases {
        for (p, e) in NORMS.iter().zip(expected) {
            let c = cond(&a.view(), Some(p), None).expect("cond");
            assert!(
                (c / e - 1.0).abs() < tolerance,
                "norm {p}: {c:e} instead of {e:e}\n{a}"
            );
        }
        let others = [
            ("compat", compat::cond(&a).expect("cond"), expected[0]),
            (
                "svd",
                condition_number_svd(&a.view()).expect("cond"),
                expected[0],
            ),
            (
                "advanced 2",
                norms_advanced::cond(&a.view(), None).expect("cond"),
                expected[0],
            ),
            (
                "advanced 1",
                norms_advanced::cond(&a.view(), Some(1.0)).expect("cond"),
                expected[2],
            ),
            (
                "advanced inf",
                norms_advanced::cond(&a.view(), Some(f64::INFINITY)).expect("cond"),
                expected[3],
            ),
        ];
        for (name, c, e) in others {
            assert!(
                (c / e - 1.0).abs() < tolerance,
                "{name}: {c:e} instead of {e:e}\n{a}"
            );
        }
    }
}

/// NumPy gives infinity where the arithmetic shows the zero, and 5.0e16 to 8.6e17 for the
/// second matrix, whose smallest singular value is a rounding error.
#[test]
fn singular_matrices() {
    let zero = Array2::<f64>::zeros((2, 2));
    let row = array![[1.0, 2.0], [0.0, 0.0]];
    for p in NORMS {
        assert_eq!(
            cond(&zero.view(), Some(p), None).expect("cond"),
            f64::INFINITY
        );
        assert_eq!(
            cond(&row.view(), Some(p), None).expect("cond"),
            f64::INFINITY
        );
        for a in [
            array![[1.0, 2.0, 3.0], [4.0, 5.0, 6.0], [7.0, 8.0, 9.0]],
            array![[1.0, 1.0, 1.0], [1.0, 1.0, 1.0], [1.0, 1.0, 1.0]],
        ] {
            let c = cond(&a.view(), Some(p), None).expect("cond");
            assert!(c > 1e15, "norm {p}: {c:e}");
            let c = cond(&a.mapv(|x| x as f32).view(), Some(p), None).expect("cond");
            assert!(c > 5e6, "norm {p}, f32: {c:e}");
        }
    }
    assert_eq!(compat::cond(&zero).expect("cond"), f64::INFINITY);
    assert_eq!(compat::cond(&row).expect("cond"), f64::INFINITY);
    assert_eq!(
        condition_number_svd(&row.view()).expect("cond"),
        f64::INFINITY
    );
}

#[test]
fn input_that_has_no_condition_number() {
    assert!(cond(&array![[1.0, f64::NAN], [0.0, 1.0]].view(), None, None).is_err());
    assert!(cond(&array![[1.0, f64::INFINITY], [0.0, 1.0]].view(), None, None).is_err());
    assert!(cond(&Array2::<f64>::zeros((0, 0)).view(), None, None).is_err());
    assert!(cond(&array![[1.0, 0.0], [0.0, 1.0]].view(), Some("3"), None).is_err());
}
