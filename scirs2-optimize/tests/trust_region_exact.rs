//! With the exact step of a quadratic function the minimum is reached almost at once.

use scirs2_core::ndarray::{Array1, ArrayView1};
use scirs2_optimize::unconstrained::{minimize_trust_exact, Options};

#[test]
fn coupled_quadratic_function() {
    let n = 7;
    let target = |i: usize| (i as f64 * 1.7).sin();
    let function = |x: &ArrayView1<f64>| -> f64 {
        let d: Vec<f64> = (0..n).map(|i| x[i] - target(i)).collect();
        let square: f64 = d
            .iter()
            .enumerate()
            .map(|(i, v)| (1.0 + i as f64) * v * v)
            .sum();
        let coupling: f64 = d.windows(2).map(|w| 1.2 * w[0] * w[1]).sum();
        square + coupling + 0.3 * d[0] * d[n - 1]
    };
    let options = Options {
        trust_radius: Some(100.0),
        ..Default::default()
    };
    let result = minimize_trust_exact(function, Array1::zeros(n), &options).expect("a minimum");
    assert!(result.nit <= 4, "{} iterations", result.nit);
    for (i, value) in result.x.iter().enumerate() {
        assert!((value - target(i)).abs() < 1e-5, "{i}: {value}");
    }
}
