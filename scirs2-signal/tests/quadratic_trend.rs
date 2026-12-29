//! Fit of a parabola over an abscissa far from zero, such as a year or a time stamp

use scirs2_signal::features::quadratic_regression;

#[test]
fn abscissa_far_from_zero() {
    for (start, step) in [(0.0, 1.0), (2000.0, 1.0), (1e5, 0.01), (0.0, 1e-6)] {
        let x: Vec<f64> = (0..50).map(|i| start + step * f64::from(i)).collect();
        let y: Vec<f64> = x
            .iter()
            .map(|x| ((x - start) / step - 20.0).powi(2))
            .collect();
        let (_, _, r_squared) = quadratic_regression(&x, &y);
        assert!(
            (r_squared - 1.0).abs() < 1e-6,
            "{start} {step}: {r_squared}"
        );
    }
}
