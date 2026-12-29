//! Quasi-Monte Carlo integration and sensitivity indices, judged by closed forms

use scirs2_core::ndarray::{array, Array1, Array2, ArrayView1};
use scirs2_integrate::autodiff::sensitivity::{
    compute_sensitivities, MorrisScreening, SobolAnalysis, SobolSensitivity, EFAST,
};
use scirs2_integrate::monte_carlo::quasi_monte_carlo as net;
use scirs2_integrate::qmc::{
    qmc_quad, qmc_quad_parallel, Faure, Halton, QRNGEngine, RandomGenerator, Sobol,
};
use scirs2_integrate::quadrature::cubature::quasi_monte_carlo;
use scirs2_integrate::quasi_monte_carlo as plain;
use scirs2_integrate::quasi_monte_carlo::QmcSequence as _;
use scirs2_integrate::specialized::finance::monte_carlo::sobol_sequence;
use scirs2_integrate::IntegrateResult;
use std::f64::consts::PI;

/// Mean of prod (1/2 + x_j), which is 1 for the uniform distribution
fn product_error(points: &Array2<f64>) -> f64 {
    let sum: f64 = points
        .rows()
        .into_iter()
        .map(|p| p.iter().map(|x| 0.5 + x).product::<f64>())
        .sum();
    (sum / points.nrows() as f64 - 1.0).abs()
}

#[test]
fn sobol_generators_in_ten_dimensions() {
    // The error of 8,192 random points is about 0.013.
    let n = 8192;
    let errors = [
        (
            "quasi_monte_carlo",
            product_error(&plain::SobolSequence::new(10).generate(n)),
        ),
        ("monte_carlo", {
            use net::QmcSequence as _;
            let mut sequence = net::SobolSequence::new(10).expect("sequence");
            product_error(&sequence.generate(n))
        }),
        ("finance", product_error(&sobol_sequence(n, 10, 0))),
        ("qmc", product_error(&Sobol::new(10, Some(1)).random(n))),
    ];
    for (name, error) in errors {
        assert!(error < 5e-3, "{name}: {error:e}");
    }
    let bounds = [(0.0, 1.0); 10];
    let (value, _) = quasi_monte_carlo(|p| p.iter().map(|x| 0.5 + x).product::<f64>(), &bounds, n)
        .expect("integral");
    assert!((value - 1.0).abs() < 5e-3, "cubature: {value}");
    // More than 21 coordinates
    assert_eq!(plain::SobolSequence::new(30).generate(2).ncols(), 30);
}

#[test]
fn engines_with_different_seeds_are_independent() {
    // The first point is uniform over the seeds: the standard error of the mean is
    // 0.0065, that of the variance 0.0017.
    let engines: [(&str, Box<dyn QRNGEngine>); 4] = [
        ("Sobol", Box::new(Sobol::new(3, Some(0)))),
        ("Halton", Box::new(Halton::new(3, Some(0)))),
        ("Faure", Box::new(Faure::new(3, Some(0)))),
        ("random", Box::new(RandomGenerator::new(3, Some(0)))),
    ];
    for (name, engine) in engines {
        let points: Vec<Array2<f64>> = (0..2000)
            .map(|seed| engine.new_from_seed(seed).random(1))
            .collect();
        for d in 0..3 {
            let mean = points.iter().map(|p| p[[0, d]]).sum::<f64>() / 2000.0;
            let variance = points
                .iter()
                .map(|p| (p[[0, d]] - mean).powi(2))
                .sum::<f64>()
                / 2000.0;
            assert!((mean - 0.5).abs() < 0.033, "{name} {d}: {mean}");
            assert!(
                (variance - 1.0 / 12.0).abs() < 0.009,
                "{name} {d}: {variance}"
            );
        }
        assert_eq!(
            engine.new_from_seed(5).random(9),
            engine.new_from_seed(5).random(9),
            "{name}"
        );
    }
}

#[test]
fn standard_error_covers_the_error() {
    // Integral of exp(x + y) over [0, 1] x [0, 2]
    let exact = (1_f64.exp() - 1.0) * (2_f64.exp() - 1.0);
    let f = |x: ArrayView1<f64>| (x[0] + x[1]).exp();
    let (a, b) = (array![0.0, 0.0], array![1.0, 2.0]);
    for i in 0..3 {
        let engine: Box<dyn QRNGEngine> = match i {
            0 => Box::new(Sobol::new(2, Some(1))),
            1 => Box::new(Halton::new(2, Some(1))),
            _ => Box::new(Faure::new(2, Some(1))),
        };
        let r = qmc_quad(f, &a, &b, Some(16), Some(1024), Some(engine), false).expect("integral");
        assert!(r.standard_error > 0.0 && r.standard_error < 1e-3 * exact);
        let error = (r.integral - exact).abs();
        assert!(error < 5.0 * r.standard_error, "{i}: {error:e} {r}");
    }
}

#[test]
fn logarithm_of_a_small_integral() {
    // SciPy: log of the integral of exp(-1000 - x^2 - y) over the unit square
    let expected = -1_000.750_600_698;
    let f = |x: ArrayView1<f64>| -1000.0 - x[0] * x[0] - x[1];
    let (a, b) = (array![0.0, 0.0], array![1.0, 1.0]);
    let one = qmc_quad(f, &a, &b, None, None, None, true).expect("integral");
    let many = qmc_quad_parallel(f, &a, &b, None, None, None, true, Some(2)).expect("integral");
    for r in [one, many] {
        assert!((r.integral - expected).abs() < 2e-3, "{r}");
        // The logarithm of the absolute error, which is a small part of the value
        assert!(
            r.standard_error < -1005.0 && r.standard_error > -1025.0,
            "{r}"
        );
    }
    assert!(qmc_quad(f, &b, &a, None, None, None, true).is_ok());
    assert!(qmc_quad(
        f,
        &array![1.0, 0.0],
        &array![0.0, 1.0],
        None,
        None,
        None,
        true
    )
    .is_err());
}

#[test]
fn star_discrepancy_is_exact() {
    // A Python program that visits all corners: 0.5. Points on the border count.
    let points = array![[0.1, 0.5], [0.7, 0.5], [1.0, 0.2]];
    let value = plain::star_discrepancy(&points).expect("value");
    assert!((value - 0.5).abs() < 1e-14, "{value}");
    // Five equal coordinates: the discrepancy is not the one of a coordinate.
    let diagonal = Array2::from_shape_fn((100, 5), |(i, _)| (i as f64 + 0.5) / 100.0);
    let value = plain::star_discrepancy(&diagonal).expect("value");
    // max of x - x^5 is 4 / 5^(5/4) = 0.535
    assert!((value - 0.535).abs() < 0.01, "{value}");
}

fn names() -> Vec<String> {
    ["a", "b", "c"].map(String::from).to_vec()
}

/// The function of Ishigami and Homma with a = 7 and b = 0.1
fn ishigami(x: ArrayView1<f64>) -> IntegrateResult<f64> {
    Ok(x[0].sin() + 7.0 * x[1].sin().powi(2) + 0.1 * x[2].powi(4) * x[0].sin())
}

#[test]
fn sobol_indices_of_the_ishigami_function() {
    let mut analysis = SobolAnalysis::new(4096, vec![(-PI, PI); 3]);
    analysis.with_seed(1);
    let indices = analysis
        .compute_indices(ishigami, names())
        .expect("indices");
    // Closed form
    for (name, first, total) in [
        ("a", 0.313_9, 0.557_6),
        ("b", 0.442_4, 0.442_4),
        ("c", 0.0, 0.243_7),
    ] {
        let (s, t) = (indices.first_order[name], indices.total[name]);
        assert!((s - first).abs() < 0.03, "{name}: {s}");
        assert!((t - total).abs() < 0.03, "{name}: {t}");
    }
}

#[test]
fn efast_indices_of_the_ishigami_function() {
    let indices = EFAST::new(1025, vec![(-PI, PI); 3])
        .compute_indices(ishigami, names())
        .expect("indices");
    // SALib 1.5 with the same number of points: 0.31, 0.44 and 0.02
    for (name, first) in [("a", 0.313_9), ("b", 0.442_4), ("c", 0.0)] {
        assert!(
            (indices[name] - first).abs() < 0.03,
            "{name}: {}",
            indices[name]
        );
    }
    assert!(EFAST::new(64, vec![(0.0, 1.0); 3])
        .compute_indices(ishigami, names())
        .is_err());
}

#[test]
fn sobol_indices_of_an_initial_value_problem() {
    // y' = -k y, y(0) = c, k in [0, 1], c in [1, 2]; y(t) = c exp(-k t)
    let analysis = SobolSensitivity::new(vec![(0.0, 1.0), (1.0, 2.0)], 512);
    let times = array![0.0, 0.7, 2.0];
    let (first, total) = analysis
        .compute_indices(
            |_t, y: ArrayView1<f64>, p: ArrayView1<f64>| array![-p[0] * y[0]],
            |p: ArrayView1<f64>| array![p[1]],
            (0.0, 2.0),
            times.view(),
            None,
        )
        .expect("indices");
    for (i, &t) in times.iter().enumerate() {
        // Variance of the product of two independent factors
        let (e1, e2) = if t == 0.0 {
            (1.0, 1.0)
        } else {
            (
                (1.0 - f64::exp(-t)) / t,
                (1.0 - f64::exp(-2.0 * t)) / (2.0 * t),
            )
        };
        let (vk, vc) = (e2 - e1 * e1, 1.0 / 12.0);
        let variance = vk * (vc + 2.25) + vc * e1 * e1;
        let expected = [
            (vk * 2.25 / variance, vk * (vc + 2.25) / variance),
            (vc * e1 * e1 / variance, vc * e2 / variance),
        ];
        for (p, (s, st)) in expected.into_iter().enumerate() {
            assert!(
                (first[&p][i] - s).abs() < 0.05,
                "{p} {t}: {} {s}",
                first[&p][i]
            );
            assert!(
                (total[&p][i] - st).abs() < 0.05,
                "{p} {t}: {} {st}",
                total[&p][i]
            );
        }
    }
}

#[test]
fn sensitivities_at_given_times() {
    // y' = -a y + b: the sensitivities have a closed form
    let system = |_t: f64, y: ArrayView1<f64>, p: ArrayView1<f64>| array![-p[0] * y[0] + p[1]];
    let (a, b) = (0.8_f64, 0.3_f64);
    let times = array![0.0, 0.5, 1.5, 3.0];
    let options = scirs2_integrate::ode::ODEOptions {
        rtol: 1e-9,
        atol: 1e-11,
        max_steps: 10_000,
        ..Default::default()
    };
    let analysis = compute_sensitivities(
        system,
        |_| Array1::zeros(2),
        vec!["a".into(), "b".into()],
        array![a, b].view(),
        array![2.0].view(),
        (0.0, 3.0),
        Some(times.view()),
        Some(options),
    )
    .expect("sensitivities");
    assert_eq!(analysis.t_eval, times);
    for (i, &t) in times.iter().enumerate() {
        let decay = f64::exp(-a * t);
        let y = 2.0 * decay + b / a * (1.0 - decay);
        let by_a = -2.0 * t * decay - b / (a * a) * (1.0 - decay) + b / a * t * decay;
        let by_b = (1.0 - decay) / a;
        assert!((analysis.nominal_solution[[i, 0]] - y).abs() < 1e-6);
        assert!((analysis.sensitivities[0].sensitivity[[i, 0]] - by_a).abs() < 1e-5);
        assert!((analysis.sensitivities[1].sensitivity[[i, 0]] - by_b).abs() < 1e-5);
    }
}

#[test]
fn elementary_effects_of_a_product() {
    // f = 3 x + x y on the unit square: the effect of x is 3 + y, that of y is x.
    // The mean over the grid is 3.5 and 0.5, and neither is constant.
    let morris = MorrisScreening::new(vec![(0.0, 1.0); 2], 4000, 0.25);
    let effects = morris
        .compute_effects_named(
            |p: ArrayView1<f64>| Ok(3.0 * p[0] + p[0] * p[1]),
            vec!["x".into(), "y".into()],
        )
        .expect("effects");
    assert!((effects["x"].0 - 3.5).abs() < 0.05, "{:?}", effects["x"]);
    assert!((effects["y"].0 - 0.5).abs() < 0.05, "{:?}", effects["y"]);
    assert!(effects["x"].1 > 0.2 && effects["y"].1 > 0.2);
}
