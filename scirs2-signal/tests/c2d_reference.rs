//! Zero-order hold of `x'' + 0.6 x' + 25 x = 2 u` with a step of 0.5 against reference values
//! (mpmath, 120 digits: exponential of the augmented matrix).

use scirs2_signal::lti::design::{c2d, ss};

#[test]
fn zero_order_hold_of_an_oscillator() {
    let system = ss(
        vec![0.0, 1.0, -25.0, -0.6],
        vec![0.0, 2.0],
        vec![1.0, 0.0],
        vec![0.0],
        Some(false),
    )
    .expect("system");
    let discrete = c2d(&system, 0.5).expect("c2d");
    let a = [
        -0.6560748943078156,
        0.10382911863624708,
        -2.595727965906177,
        -0.7183723654895638,
    ];
    let b = [0.13248599154462526, 0.20765823727249416];
    for (x, y) in discrete.a.iter().zip(a).chain(discrete.b.iter().zip(b)) {
        assert!((x - y).abs() < 1e-14 * 2.6, "{x} instead of {y}");
    }
}
