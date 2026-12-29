//! Eigenvalues in the analysis of fixed points, compared with `numpy.linalg.eigvals`

use scirs2_core::ndarray::{array, Array1, Array2};
use scirs2_core::numeric::Complex64;
use scirs2_integrate::analysis::{
    BifurcationAnalyzer, BifurcationType, StabilityAnalyzer, StabilityType,
};
use scirs2_integrate::ode::utils::mass_matrix::is_singular;

fn matrix() -> Array2<f64> {
    Array2::from_shape_fn((4, 4), |(i, j)| {
        ((3 * i * i + 5 * j + i * j) as f64).sin() - if i == j { 1.5 } else { 0.0 }
    })
}

#[test]
fn eigenvalues_and_vectors_of_a_fixed_point() {
    let expected = [
        (-0.3040831304015811, 1.0911901670297492),
        (-0.3040831304015811, -1.0911901670297492),
        (-1.7734638138160523, 0.16735549317162565),
        (-1.7734638138160523, -0.16735549317162565),
    ];
    let mut analyzer = StabilityAnalyzer::new(4);
    analyzer.integration_time = 1.0;
    let system = |x: &Array1<f64>| matrix().dot(x);
    let result = analyzer
        .analyze_stability(system, &[(-1.0, 1.0); 4])
        .expect("a linear system");
    let point = &result.fixed_points[0];
    for (re, im) in expected {
        let near = |z: &Complex64| (z - Complex64::new(re, im)).norm() < 1e-6;
        assert_eq!(
            point.eigenvalues.iter().filter(|z| near(z)).count(),
            1,
            "{point:?}"
        );
    }
    let wide = matrix().mapv(|x| Complex64::new(x, 0.0));
    for (k, value) in point.eigenvalues.iter().enumerate() {
        let v = point.eigenvectors.column(k);
        assert!((v.iter().map(|x| x.norm_sqr()).sum::<f64>() - 1.0).abs() < 1e-12);
        let rest = wide.dot(&v) - v.mapv(|x| x * value);
        assert!(rest.iter().all(|x| x.norm() < 1e-6), "{rest}");
    }
}

#[test]
fn a_rotation_is_a_center() {
    let mut analyzer = StabilityAnalyzer::new(2);
    (analyzer.integration_time, analyzer.basin_grid_size) = (1.0, 2);
    let system = |x: &Array1<f64>| array![2.0 * x[1], -0.5 * x[0]];
    let result = analyzer
        .analyze_stability(system, &[(-1.0, 1.0); 2])
        .expect("a linear system");
    assert_eq!(result.fixed_points[0].stability, StabilityType::Center);
}

/// The pair `p +- i` of the first two equations crosses the axis at `p = 0`.
#[test]
fn hopf_bifurcation() {
    let analyzer = BifurcationAnalyzer::new(3, (-0.5, 0.52), 35);
    let system = |x: &Array1<f64>, p: f64| {
        let r = x[0] * x[0] + x[1] * x[1];
        array![
            p * x[0] - x[1] - x[0] * r,
            x[0] + p * x[1] - x[1] * r,
            x[0] - x[2]
        ]
    };
    let points = analyzer
        .continuation_analysis(system, &Array1::zeros(3))
        .expect("an analysis");
    let hopf: Vec<_> = points
        .iter()
        .filter(|p| p.bifurcation_type == BifurcationType::Hopf)
        .collect();
    assert_eq!(hopf.len(), 1, "{points:?}");
    assert!(hopf[0].parameter_value.abs() < 0.04);
}

/// The Hilbert matrix of order five has the condition number 476607.25 (`numpy.linalg.cond`).
#[test]
fn condition_of_a_mass_matrix() {
    let hilbert = Array2::from_shape_fn((5, 5), |(i, j)| 1.0 / (i + j + 1) as f64);
    for unit in [1.0, 1e-9] {
        let hilbert = &hilbert * unit;
        assert!(is_singular(hilbert.view(), Some(476600.0)));
        assert!(!is_singular(hilbert.view(), Some(476610.0)));
    }
    let singular = Array2::from_shape_fn((4, 4), |(i, j)| (4 * i + j) as f64);
    assert!(is_singular(singular.view(), None));
}
