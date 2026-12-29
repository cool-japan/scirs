//! The exponential of constant 2 x 2 and 3 x 3 matrices against closed forms and reference
//! values (mpmath, 120 digits).

use scirs2_symbolic::cas::{expm_2x2, expm_3x3};
use scirs2_symbolic::eml::eval::{eval_real, EvalCtx};
use scirs2_symbolic::eml::op::LoweredOp;

fn value(op: &LoweredOp) -> f64 {
    eval_real(op, &EvalCtx::new(&[])).expect("a constant")
}

#[test]
fn two_by_two() {
    let (s, c) = 1.5_f64.sin_cos();
    let e = 1.0_f64.exp();
    let cases = [
        // complex eigenvalues: a rotation
        ([[0.0, 1.5], [-1.5, 0.0]], [[c, s], [-s, c]]),
        // a defective eigenvalue
        ([[1.0, 1.0], [0.0, 1.0]], [[e, e], [0.0, e]]),
        // two real eigenvalues
        (
            [[1.0, 2.0], [3.0, 4.0]],
            [
                [51.968956198705, 74.73656456700321],
                [112.10484685050481, 164.07380304920983],
            ],
        ),
    ];
    for (m, expected) in cases {
        let x = expm_2x2(&m.map(|row| row.map(LoweredOp::Const)));
        for i in 0..2 {
            for j in 0..2 {
                let error = (value(&x[i][j]) - expected[i][j]).abs();
                assert!(
                    error < 1e-15 * 1000.0,
                    "{m:?} ({i}, {j}): {}",
                    value(&x[i][j])
                );
            }
        }
    }
}

#[test]
fn three_by_three() {
    let m = [[1.0, -2.0, 0.5], [2.0, 1.0, 0.25], [0.0, 0.5, 3.0]];
    let expected = [
        [-0.9091958485864331, -2.16341922670002, 1.8859693320370563],
        [2.7612479046387093, -0.6102815096170884, 3.9321280557119755],
        [2.3913147117547577, 3.081626687914435, 21.281484089059685],
    ];
    let x = expm_3x3(&m.map(|row| row.map(LoweredOp::Const))).expect("constants");
    for i in 0..3 {
        for j in 0..3 {
            assert!((value(&x[i][j]) - expected[i][j]).abs() < 1e-13);
        }
    }
}
