//! Spectral methods for Poisson's equation against exact solutions

use scirs2_core::ndarray::Array1;
use scirs2_integrate::pde::spectral::{
    chebyshev_inverse_transform, chebyshev_points, chebyshev_transform, legendre_diff_matrix,
    legendre_inverse_transform, legendre_points, legendre_transform, ChebyshevSpectralSolver1D,
    FourierSpectralSolver1D, LegendreSpectralSolver1D, SpectralElementOptions,
    SpectralElementPoisson2D, SpectralOptions,
};
use scirs2_integrate::pde::{BoundaryCondition, BoundaryConditionType, BoundaryLocation, Domain};
use std::f64::consts::PI;

/// The condition of a kind that holds for the value and the derivative along the axis
fn condition(
    bc_type: BoundaryConditionType,
    (dimension, location): (usize, BoundaryLocation),
    [value, slope]: [f64; 2],
) -> BoundaryCondition<f64> {
    let side = if location == BoundaryLocation::Lower {
        -1.0
    } else {
        1.0
    };
    let coefficients = [1.5, side * 0.7, 1.5 * value + side * 0.7 * slope];
    BoundaryCondition {
        bc_type,
        location,
        dimension,
        value: match bc_type {
            BoundaryConditionType::Neumann => slope,
            _ => value,
        },
        coefficients: Some(coefficients),
    }
}

const KINDS: [BoundaryConditionType; 3] = [
    BoundaryConditionType::Dirichlet,
    BoundaryConditionType::Neumann,
    BoundaryConditionType::Robin,
];
const ENDS: [BoundaryLocation; 2] = [BoundaryLocation::Lower, BoundaryLocation::Upper];

/// Points and weights for 3 to 5 points are 0, ±1/√5, ±√(3/7) with 4/3, 5/6, 32/45, 49/90.
#[test]
fn legendre_grid() {
    let inner: [(usize, usize, f64, f64); 4] = [
        (3, 1, 0.0, 4.0 / 3.0),
        (4, 2, 0.2f64.sqrt(), 5.0 / 6.0),
        (5, 2, 0.0, 32.0 / 45.0),
        (5, 3, (3.0f64 / 7.0).sqrt(), 49.0 / 90.0),
    ];
    for (n, k, point, weight) in inner {
        let (x, w) = legendre_points(n);
        assert!(
            (x[k] - point).abs() + (w[k] - weight).abs() < 1e-14,
            "{n}, {k}"
        );
    }
    for n in 2..40 {
        let (x, w) = legendre_points(n);
        assert!(x.windows(2).into_iter().all(|p| p[0] < p[1]));
        // Exact up to the degree 2n - 3
        for degree in 0..2 * n - 2 {
            let sum: f64 = x
                .iter()
                .zip(&w)
                .map(|(x, w)| w * x.powi(degree as i32))
                .sum();
            let exact = if degree % 2 == 0 {
                2.0 / (degree + 1) as f64
            } else {
                0.0
            };
            assert!((sum - exact).abs() < 1e-13, "{n}, {degree}: {sum}");
        }
        let k = (n - 1) as i32;
        let slope = legendre_diff_matrix(n).dot(&x.mapv(|x| x.powi(k)));
        let error: f64 = (0..n)
            .map(|i| (slope[i] - f64::from(k) * x[i].powi(k - 1)).abs())
            .sum();
        assert!(error < 1e-11 * (n * n) as f64, "{n}: {error:e}");
    }
}

#[test]
fn transforms() {
    for n in 2..12 {
        // 1 + 2 T1 and 1 + 2 P1, and the last polynomial of the basis
        let x = chebyshev_points(n);
        let c = chebyshev_transform(&x.mapv(|x| 1.0 + 2.0 * x).view());
        assert!((c[0] - 1.0).abs() + (c[1] - 2.0).abs() < 1e-14, "{c}");
        let mut unit = Array1::zeros(n);
        unit[n - 1] = 1.0;
        let back = chebyshev_transform(&chebyshev_inverse_transform(&unit.view()).view());
        assert!((&back - &unit).mapv(f64::abs).sum() < 1e-13);

        let (x, _) = legendre_points(n);
        let c = legendre_transform(&x.mapv(|x| 1.0 + 2.0 * x).view());
        assert!((c[0] - 1.0).abs() + (c[1] - 2.0).abs() < 1e-13, "{c}");
        let back = legendre_transform(&legendre_inverse_transform(&unit.view(), None).view());
        assert!((&back - &unit).mapv(f64::abs).sum() < 1e-13);
    }
    let elsewhere = Array1::from_vec(vec![0.5, -0.3]);
    let c = Array1::from_vec(vec![1.0, 2.0, 4.0]);
    let values = legendre_inverse_transform(&c.view(), Some(&elsewhere.view()));
    for (x, value) in elsewhere.iter().zip(&values) {
        assert!((value - (1.0 + 2.0 * x + 2.0 * (3.0 * x * x - 1.0))).abs() < 1e-14);
    }
}

/// u'' = exp(x) sin x on [-1, 1.5] with u = -exp(x) cos(x) / 2
#[test]
fn polynomial_solvers_in_one_dimension() {
    let u = |x: f64| -0.5 * x.exp() * x.cos();
    let slope = |x: f64| -0.5 * x.exp() * (x.cos() - x.sin());
    for lower in KINDS {
        for upper in KINDS {
            if [lower, upper] == [BoundaryConditionType::Neumann; 2] {
                continue;
            }
            let conditions = vec![
                condition(lower, (0, ENDS[0]), [u(-1.0), slope(-1.0)]),
                condition(upper, (0, ENDS[1]), [u(1.5), slope(1.5)]),
            ];
            let domain = Domain::new(vec![-1.0..1.5], vec![20]).expect("a domain");
            let options = SpectralOptions {
                num_modes: 20,
                ..Default::default()
            };
            macro_rules! check {
                ($solver:ident) => {
                    let found = $solver::new(
                        domain.clone(),
                        |x: f64| x.exp() * x.sin(),
                        conditions.clone(),
                        Some(options.clone()),
                    )
                    .expect("a solver")
                    .solve()
                    .expect("a solution");
                    let error: f64 = found
                        .grid
                        .iter()
                        .zip(&found.u)
                        .map(|(x, v)| (v - u(*x)).abs())
                        .sum();
                    assert!(error < 1e-9, "{lower:?} {upper:?}: {error:e}");
                };
            }
            check!(ChebyshevSpectralSolver1D);
            check!(LegendreSpectralSolver1D);
        }
    }
}

/// u'' = -sin x + 4 cos 2x on a period, for even and odd numbers of points
#[test]
fn fourier_solver() {
    let periodic = ENDS
        .map(|end| condition(BoundaryConditionType::Periodic, (0, end), [0.0, 0.0]))
        .to_vec();
    for num_modes in [15, 16, 21] {
        for use_real_transform in [true, false] {
            for use_dealiasing in [true, false] {
                let options = SpectralOptions {
                    num_modes,
                    use_real_transform,
                    use_dealiasing,
                    ..Default::default()
                };
                let domain = Domain::new(vec![0.0..2.0 * PI], vec![num_modes]).expect("a domain");
                let source = |x: f64| -x.sin() + 4.0 * (2.0 * x).cos();
                let found =
                    FourierSpectralSolver1D::new(domain, source, periodic.clone(), Some(options))
                        .expect("a solver")
                        .solve()
                        .expect("a solution");
                let exact = |x: f64| x.sin() - (2.0 * x).cos();
                let error: f64 = found
                    .grid
                    .iter()
                    .zip(&found.u)
                    .map(|(x, v)| (v - exact(*x)).abs())
                    .sum();
                assert!(error < 1e-12, "{num_modes}: {error:e}");
            }
        }
    }
}

/// `1 + sin(1.3 x + 0.4) sin(0.9 y + 1.1)` on [1, 3] × [-1, 0.5] with a Robin condition on each side
#[test]
fn spectral_elements() {
    for order in 6..9 {
        let waves = [(1.3, 0.4), (0.9, 1.1)];
        let (x0, x1, y0, y1) = (1.0, 3.0, -1.0, 0.5);
        let wave = move |k: usize, s: f64| {
            let (frequency, phase) = waves[k];
            let (sine, cosine) = (frequency * s + phase).sin_cos();
            [sine, frequency * cosine]
        };
        let mut conditions = Vec::new();
        for (dimension, ends) in [[x0, x1], [y0, y1]].into_iter().enumerate() {
            for (k, end) in ends.into_iter().enumerate() {
                let [value, slope] = wave(dimension, end);
                // a (u - 1) + b u' = 0
                conditions.push(BoundaryCondition {
                    bc_type: BoundaryConditionType::Robin,
                    location: ENDS[k],
                    dimension,
                    value: 0.0,
                    coefficients: Some([slope, -value, slope]),
                });
            }
        }
        let sum: f64 = waves.iter().map(|w| w.0 * w.0).sum();
        let source = move |x: f64, y: f64| -sum * wave(0, x)[0] * wave(1, y)[0];
        let options = SpectralElementOptions {
            order,
            nx: 3,
            ny: 2,
            ..Default::default()
        };
        let domain = Domain::new(vec![x0..x1, y0..y1], vec![5, 5]).expect("a domain");
        let found = SpectralElementPoisson2D::new(domain, source, conditions, Some(options))
            .expect("a solver")
            .solve()
            .expect("a solution");
        for ((x, y), u) in found.nodes.iter().zip(&found.u) {
            let exact = 1.0 + wave(0, *x)[0] * wave(1, *y)[0];
            assert!((u - exact).abs() < 1e-6, "({x}, {y}): {u} {exact}");
        }
    }
}

fn unit_square(order: usize, elements: usize, conditions: &[BoundaryCondition<f64>]) -> f64 {
    let options = SpectralElementOptions {
        order,
        nx: elements,
        ny: elements,
        ..Default::default()
    };
    let source = |x: f64, y: f64| -2.0 * PI * PI * (PI * x).sin() * (PI * y).sin();
    let domain = Domain::new(vec![0.0..1.0; 2], vec![5, 5]).expect("a domain");
    let found = SpectralElementPoisson2D::new(domain, source, conditions.to_vec(), Some(options))
        .expect("a solver")
        .solve()
        .expect("a solution");
    let errors = found
        .nodes
        .iter()
        .zip(&found.u)
        .map(|((x, y), u)| (u - (PI * x).sin() * (PI * y).sin()).abs());
    errors.sum::<f64>() / found.u.len() as f64
}

#[test]
fn spectral_elements_converge() {
    let zero: Vec<_> = (0..4)
        .map(|k| condition(KINDS[0], (k / 2, ENDS[k % 2]), [0.0, 0.0]))
        .collect();
    let by_order: Vec<f64> = [2, 4, 6, 8].map(|p| unit_square(p, 2, &zero)).to_vec();
    for pair in by_order.windows(2) {
        assert!(pair[1] < pair[0] / 30.0, "{by_order:?}");
    }
    assert!(by_order[3] < 1e-8);
    let by_size = [unit_square(3, 2, &zero), unit_square(3, 4, &zero)];
    assert!(by_size[0] / by_size[1] > 10.0, "{by_size:?}");
}

/// Linear solutions with Dirichlet and Neumann conditions, and a problem without a unique solution
#[test]
fn spectral_elements_with_given_slopes() {
    let (left, up) = ((0, ENDS[0]), (1, ENDS[1]));
    for across in [false, true] {
        let axis = usize::from(across);
        let conditions = vec![
            condition(KINDS[0], (axis, ENDS[0]), [2.0, 0.0]),
            condition(KINDS[1], (axis, ENDS[1]), [0.0, -3.0]),
            condition(KINDS[1], (1 - axis, ENDS[0]), [0.0, 0.0]),
            condition(KINDS[1], (1 - axis, ENDS[1]), [0.0, 0.0]),
        ];
        let domain = Domain::new(vec![1.0..2.0, 1.0..3.0], vec![5, 5]).expect("a domain");
        let found = SpectralElementPoisson2D::new(domain, |_, _| 0.0, conditions, None)
            .expect("a solver")
            .solve()
            .expect("a solution");
        for ((x, y), u) in found.nodes.iter().zip(&found.u) {
            let s = if across { y } else { x };
            assert!((u - (2.0 - 3.0 * (s - 1.0))).abs() < 1e-11);
        }
    }
    let slopes: Vec<_> = [left, (0, ENDS[1]), (1, ENDS[0]), up]
        .map(|side| condition(KINDS[1], side, [0.0, 0.0]))
        .to_vec();
    let domain = Domain::new(vec![0.0..1.0; 2], vec![5, 5]).expect("a domain");
    let solver = SpectralElementPoisson2D::new(domain, |_, _| 1.0, slopes, None).expect("a solver");
    assert!(solver.solve().is_err());
}
