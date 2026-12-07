//! Unit tests of the enhanced kriging models: structural properties that
//! need no reference table.  The numbers are pinned against mpmath in
//! `tests/universal_kriging_reference.rs`.

use super::trend::exponent_vectors;
use super::*;
use crate::advanced::kriging::KrigingInterpolator;
use scirs2_core::ndarray::array;

fn sample_points() -> Array2<f64> {
    Array2::from_shape_vec(
        (9, 2),
        vec![
            0.05, 0.10, 0.90, 0.15, 0.20, 0.85, 0.75, 0.80, 0.45, 0.40, 0.30, 0.55, 0.65, 0.25,
            0.10, 0.50, 0.95, 0.60,
        ],
    )
    .expect("9 x 2 points")
}

fn sample_values() -> Array1<f64> {
    array![0.3, 1.1, -0.4, 2.0, 0.9, 0.1, 1.4, -0.2, 1.7]
}

fn queries() -> Array2<f64> {
    Array2::from_shape_vec(
        (5, 2),
        vec![0.5, 0.5, 0.05, 0.10, 0.33, 0.71, 1.4, -0.3, 0.8, 0.2],
    )
    .expect("5 x 2 queries")
}

#[test]
fn builders_have_the_documented_defaults() {
    let model = EnhancedKriging::builder()
        .points(sample_points())
        .values(sample_values())
        .build()
        .expect("valid model");
    assert_eq!(model.trend_function(), TrendFunction::Constant);
    assert_eq!(
        model.anisotropic_cov().cov_fn,
        CovarianceFunction::SquaredExponential
    );
    assert_eq!(model.anisotropic_cov().length_scales, array![1.0, 1.0]);
    assert_eq!(model.anisotropic_cov().nugget, 1e-10);
    assert!(model.use_exact_computation());
    assert!(!model.compute_full_covariance());
    assert_eq!(model.n_samples(), 0);
    assert!(model.priors().is_none());

    let bayes = BayesianKrigingBuilder::<f64>::new();
    assert_eq!(bayes.n_samples(), 1000);
    assert!(bayes.optimize_parameters());
    assert!(bayes.length_scale_prior().is_none());
}

#[test]
fn trend_bases_are_in_the_documented_order() {
    assert_eq!(
        exponent_vectors(TrendFunction::Constant, 3).expect("basis"),
        vec![vec![0, 0, 0]]
    );
    assert_eq!(
        exponent_vectors(TrendFunction::Linear, 2).expect("basis"),
        vec![vec![0, 0], vec![1, 0], vec![0, 1]]
    );
    assert_eq!(
        exponent_vectors(TrendFunction::Quadratic, 2).expect("basis"),
        vec![
            vec![0, 0],
            vec![1, 0],
            vec![0, 1],
            vec![2, 0],
            vec![1, 1],
            vec![0, 2]
        ]
    );
    // 1, y, y², x, x y, x²
    assert_eq!(
        exponent_vectors(TrendFunction::Custom(2), 2).expect("basis"),
        vec![
            vec![0, 0],
            vec![0, 1],
            vec![0, 2],
            vec![1, 0],
            vec![1, 1],
            vec![2, 0]
        ]
    );
    assert_eq!(
        exponent_vectors(TrendFunction::Custom(0), 4)
            .expect("basis")
            .len(),
        1
    );
    // C(3 + 4, 4) monomials of degree <= 4 in three coordinates
    assert_eq!(
        exponent_vectors(TrendFunction::Custom(4), 3)
            .expect("basis")
            .len(),
        35
    );
    assert!(exponent_vectors(TrendFunction::Custom(40), 6).is_err());
}

/// A constant trend with an isotropic covariance is ordinary kriging: the
/// same numbers as `KrigingInterpolator`, by a different route (QR of the
/// whitened trend instead of the closed formulas).
#[test]
fn constant_trend_is_ordinary_kriging() {
    for (cov_fn, nugget) in [
        (CovarianceFunction::Exponential, 0.0),
        (CovarianceFunction::Matern32, 0.02),
        (CovarianceFunction::Matern52, 0.0),
        (CovarianceFunction::SquaredExponential, 1e-6),
        (CovarianceFunction::RationalQuadratic, 0.1),
    ] {
        let ordinary = KrigingInterpolator::new(
            &sample_points().view(),
            &sample_values().view(),
            cov_fn,
            1.3,
            0.4,
            nugget,
            1.7,
        )
        .expect("valid model");
        let enhanced = EnhancedKriging::builder()
            .points(sample_points())
            .values(sample_values())
            .cov_fn(cov_fn)
            .length_scales(array![0.4])
            .sigma_sq(1.3)
            .nugget(nugget)
            .extra_params(1.7)
            .build()
            .expect("valid model");
        let want = ordinary.predict(&queries().view()).expect("prediction");
        let got = enhanced.predict(&queries().view()).expect("prediction");
        for i in 0..queries().nrows() {
            assert!(
                (got.value[i] - want.value[i]).abs() < 1e-11,
                "{cov_fn:?} value {i}: {} vs {}",
                got.value[i],
                want.value[i]
            );
            assert!(
                (got.variance[i] - want.variance[i]).abs() < 1e-11,
                "{cov_fn:?} variance {i}: {} vs {}",
                got.variance[i],
                want.variance[i]
            );
        }
        let beta = enhanced.trend_coeffs().expect("trend coefficient");
        assert!((beta[0] - ordinary.mean()).abs() < 1e-11);
    }
}

/// Rotating the principal axes by a right angle exchanges the two ranges.
#[test]
fn right_angle_rotation_swaps_the_ranges() {
    let build = |scales: Array1<f64>, angle: Option<f64>| {
        let mut builder = EnhancedKriging::builder()
            .points(sample_points())
            .values(sample_values())
            .cov_fn(CovarianceFunction::Matern32)
            .length_scales(scales)
            .nugget(0.0);
        if let Some(angle) = angle {
            builder = builder.angles(array![angle]);
        }
        builder.build().expect("valid model")
    };
    let plain = build(array![0.2, 0.7], None)
        .predict(&queries().view())
        .expect("prediction");
    let rotated = build(array![0.7, 0.2], Some(std::f64::consts::FRAC_PI_2))
        .predict(&queries().view())
        .expect("prediction");
    let zero_angle = build(array![0.2, 0.7], Some(0.0))
        .predict(&queries().view())
        .expect("prediction");
    for i in 0..queries().nrows() {
        assert!((plain.value[i] - rotated.value[i]).abs() < 1e-11);
        assert!((plain.variance[i] - rotated.variance[i]).abs() < 1e-11);
        assert_eq!(plain.value[i], zero_angle.value[i]);
    }
    // a genuinely oblique axis changes the model
    let oblique = build(array![0.7, 0.2], Some(0.5))
        .predict(&queries().view())
        .expect("prediction");
    assert!((plain.value[0] - oblique.value[0]).abs() > 1e-3);
}

/// Rotating the points and the principal axes together changes nothing.
#[test]
fn the_model_is_invariant_under_a_common_rotation() {
    let angle = 0.83_f64;
    let (sin, cos) = angle.sin_cos();
    let rotate = |points: &Array2<f64>| {
        let mut out = points.clone();
        for mut row in out.rows_mut() {
            let (x, y) = (row[0], row[1]);
            row[0] = cos * x - sin * y;
            row[1] = sin * x + cos * y;
        }
        out
    };
    let base = EnhancedKriging::builder()
        .points(sample_points())
        .values(sample_values())
        .cov_fn(CovarianceFunction::Matern52)
        .length_scales(array![0.25, 0.6])
        .angles(array![0.3])
        .nugget(0.01)
        .trend_fn(TrendFunction::Linear)
        .build()
        .expect("valid model");
    let turned = EnhancedKriging::builder()
        .points(rotate(&sample_points()))
        .values(sample_values())
        .cov_fn(CovarianceFunction::Matern52)
        .length_scales(array![0.25, 0.6])
        .angles(array![0.3 + angle])
        .nugget(0.01)
        .trend_fn(TrendFunction::Linear)
        .build()
        .expect("valid model");
    let want = base.predict(&queries().view()).expect("prediction");
    let got = turned
        .predict(&rotate(&queries()).view())
        .expect("prediction");
    for i in 0..queries().nrows() {
        assert!((got.value[i] - want.value[i]).abs() < 1e-11, "value {i}");
        assert!(
            (got.variance[i] - want.variance[i]).abs() < 1e-11,
            "variance {i}"
        );
    }
    assert!((base.log_marginal_likelihood() - turned.log_marginal_likelihood()).abs() < 1e-10);
}

/// Data that are exactly a polynomial of the trend's degree are reproduced
/// everywhere, with zero kriging weights and the polynomial's coefficients.
#[test]
fn a_polynomial_of_the_trend_degree_is_reproduced() {
    let polynomial = |x: f64, y: f64| 1.5 - 2.0 * x + 0.5 * y + 3.0 * x * x - x * y + 0.25 * y * y;
    let points = sample_points();
    let values = Array1::from_iter(points.rows().into_iter().map(|p| polynomial(p[0], p[1])));
    let model = EnhancedKriging::builder()
        .points(points)
        .values(values)
        .cov_fn(CovarianceFunction::Exponential)
        .length_scales(array![0.5])
        .nugget(0.0)
        .trend_fn(TrendFunction::Quadratic)
        .build()
        .expect("valid model");
    // 1, x, y, x², x y, y²
    let want = [1.5, -2.0, 0.5, 3.0, -1.0, 0.25];
    let beta = model.trend_coeffs().expect("trend coefficients");
    for (i, &w) in want.iter().enumerate() {
        assert!((beta[i] - w).abs() < 1e-10, "coefficient {i}: {}", beta[i]);
    }
    assert!(model.weights().iter().all(|w| w.abs() < 1e-10));
    let far = array![[3.0, -2.0], [0.5, 0.5], [-10.0, 7.0]];
    let prediction = model.predict(&far.view()).expect("prediction");
    for (i, row) in far.rows().into_iter().enumerate() {
        let exact = polynomial(row[0], row[1]);
        assert!(
            (prediction.value[i] - exact).abs() < 1e-9 * exact.abs().max(1.0),
            "query {i}: {} vs {exact}",
            prediction.value[i]
        );
    }
    let basis = model.basis_functions().expect("trend matrix");
    assert_eq!(basis.dim(), (9, 6));
    assert_eq!(basis[[0, 4]], 0.05 * 0.10);
}

/// Moving the origin far away changes neither the predictions nor the
/// variances: the trend is solved in coordinates normalized to the data.
#[test]
fn predictions_do_not_depend_on_the_origin() {
    let shift = [3.0e6, -7.0e6];
    let moved = |points: &Array2<f64>| {
        let mut out = points.clone();
        for mut row in out.rows_mut() {
            row[0] += shift[0];
            row[1] += shift[1];
        }
        out
    };
    let build = |points: Array2<f64>| {
        EnhancedKriging::builder()
            .points(points)
            .values(sample_values())
            .cov_fn(CovarianceFunction::Matern32)
            .length_scales(array![0.5])
            .nugget(1e-3)
            .trend_fn(TrendFunction::Quadratic)
            .build()
            .expect("valid model")
    };
    let want = build(sample_points())
        .predict(&queries().view())
        .expect("prediction");
    let got = build(moved(&sample_points()))
        .predict(&moved(&queries()).view())
        .expect("prediction");
    // the shifted coordinates carry the data to 16 - 7 = 9 digits
    for i in 0..queries().nrows() {
        assert!((got.value[i] - want.value[i]).abs() < 1e-7, "value {i}");
        assert!(
            (got.variance[i] - want.variance[i]).abs() < 1e-7,
            "variance {i}"
        );
    }
}

/// A normal trend prior tends to the flat prior as its standard deviation
/// grows and to fixed coefficients as it shrinks.
#[test]
fn normal_trend_prior_has_the_right_limits() {
    let build = |trend_coeffs_prior: Option<ParameterPrior<f64>>| {
        let mut builder = EnhancedKriging::builder()
            .points(sample_points())
            .values(sample_values())
            .cov_fn(CovarianceFunction::Matern32)
            .length_scales(array![0.4])
            .nugget(0.01)
            .trend_fn(TrendFunction::Linear);
        if let Some(trend_coeffs_prior) = trend_coeffs_prior {
            builder = builder.priors(KrigingPriors {
                sigma_sq_prior: ParameterPrior::Fixed(1.0),
                length_scale_prior: ParameterPrior::Fixed(0.4),
                nugget_prior: ParameterPrior::Fixed(0.01),
                trend_coeffs_prior,
            });
        }
        builder
            .build()
            .expect("valid model")
            .predict(&queries().view())
            .expect("prediction")
    };
    let flat = build(None);
    let uniform = build(Some(ParameterPrior::Uniform(-1.0, 1.0)));
    let wide = build(Some(ParameterPrior::Normal(0.3, 1e7)));
    let fixed = build(Some(ParameterPrior::Fixed(0.3)));
    let narrow = build(Some(ParameterPrior::Normal(0.3, 1e-7)));
    for i in 0..queries().nrows() {
        assert_eq!(flat.value[i], uniform.value[i]);
        assert!((flat.value[i] - wide.value[i]).abs() < 1e-9);
        assert!((flat.variance[i] - wide.variance[i]).abs() < 1e-9);
        // the stacked system of the narrow prior has condition number 1e7
        assert!((fixed.value[i] - narrow.value[i]).abs() < 1e-7);
        assert!((fixed.variance[i] - narrow.variance[i]).abs() < 1e-7);
        // knowing the trend can only reduce the variance
        assert!(fixed.variance[i] <= flat.variance[i] + 1e-12);
    }
}

#[test]
fn the_joint_covariance_is_symmetric_with_the_variances_on_its_diagonal() {
    let model = EnhancedKriging::builder()
        .points(sample_points())
        .values(sample_values())
        .cov_fn(CovarianceFunction::Matern52)
        .length_scales(array![0.3, 0.5])
        .nugget(0.0)
        .trend_fn(TrendFunction::Linear)
        .build()
        .expect("valid model");
    let prediction = model.predict(&queries().view()).expect("prediction");
    let (mean, covariance) = model
        .predict_with_covariance(&queries().view())
        .expect("prediction");
    for i in 0..queries().nrows() {
        assert_eq!(mean[i], prediction.value[i]);
        assert_eq!(covariance[[i, i]], prediction.variance[i]);
        for j in 0..queries().nrows() {
            assert_eq!(covariance[[i, j]], covariance[[j, i]]);
            // Cauchy-Schwarz
            assert!(
                covariance[[i, j]].abs()
                    <= (covariance[[i, i]] * covariance[[j, j]]).sqrt() + 1e-12
            );
        }
    }
    // the second query is a sample point: no nugget, no uncertainty
    assert!(prediction.variance[1] < 1e-12);
    assert!((prediction.value[1] - 0.3).abs() < 1e-12);
}

/// The estimated covariance parameters are a local maximum of the marginal
/// likelihood: moving any one of them by one percent does not increase it.
#[test]
fn estimated_parameters_maximize_the_marginal_likelihood() {
    let points = Array2::from_shape_fn((24, 1), |(i, _)| 0.17 * i as f64 + 0.03 * (i % 3) as f64);
    let values = Array1::from_shape_fn(24, |i| {
        let x = points[[i, 0]];
        (1.3 * x).sin() + 0.3 * x + 0.05 * ((7 * i) % 5) as f64
    });
    let fitted = |length_scale: f64, sigma_sq: f64, nugget: f64, optimize: bool| {
        EnhancedKriging::builder()
            .points(points.clone())
            .values(values.clone())
            .cov_fn(CovarianceFunction::Matern52)
            .length_scales(array![length_scale])
            .sigma_sq(sigma_sq)
            .nugget(nugget)
            .optimize_parameters(optimize)
            .build()
            .expect("valid model")
    };
    let model = fitted(1.0, 1.0, 1e-4, true);
    let cov = model.anisotropic_cov();
    let (length_scale, sigma_sq, nugget) = (cov.length_scales[0], cov.sigma_sq, cov.nugget);
    let best = model.log_marginal_likelihood();
    assert!(best >= fitted(1.0, 1.0, 1e-4, false).log_marginal_likelihood());
    for factor in [0.99, 1.01] {
        for (l, s, n) in [
            (length_scale * factor, sigma_sq, nugget),
            (length_scale, sigma_sq * factor, nugget),
            (length_scale, sigma_sq, nugget * factor),
        ] {
            let nearby = fitted(l, s, n, false).log_marginal_likelihood();
            assert!(
                nearby <= best + 1e-9,
                "({l}, {s}, {n}) has likelihood {nearby} above the optimum {best}"
            );
        }
    }
}

#[test]
fn parameters_without_a_prior_keep_their_values() {
    let model = BayesianKrigingBuilder::new()
        .points(sample_points())
        .values(sample_values())
        .cov_fn(CovarianceFunction::Matern32)
        .sigma_sq(0.8)
        .nugget(0.05)
        .with_length_scale_prior(0.05, 3.0)
        .build()
        .expect("valid model");
    let cov = model.anisotropic_cov();
    assert_eq!(cov.sigma_sq, 0.8);
    assert_eq!(cov.nugget, 0.05);
    assert!(cov.length_scales[0] >= 0.05 && cov.length_scales[0] <= 3.0);
    assert_eq!(cov.length_scales[0], cov.length_scales[1]);
    assert_eq!(model.n_samples(), 1000);

    // switched off: everything as given
    let untouched = BayesianKrigingBuilder::new()
        .points(sample_points())
        .values(sample_values())
        .length_scales(array![0.3, 0.6])
        .with_length_scale_prior(0.05, 3.0)
        .with_optimization(false)
        .build()
        .expect("valid model");
    assert_eq!(untouched.anisotropic_cov().length_scales, array![0.3, 0.6]);
}

#[test]
fn invalid_input_is_rejected() {
    let base = || {
        EnhancedKriging::builder()
            .points(sample_points())
            .values(sample_values())
            .nugget(0.01)
    };
    assert!(base().build().is_ok());
    assert!(EnhancedKrigingBuilder::<f64>::new().build().is_err());
    assert!(base().values(array![1.0, 2.0]).build().is_err());
    assert!(base().length_scales(array![1.0, 2.0, 3.0]).build().is_err());
    assert!(base().length_scales(array![1.0, -2.0]).build().is_err());
    assert!(base().length_scales(array![1.0, f64::NAN]).build().is_err());
    assert!(base().angles(array![0.1, 0.2]).build().is_err());
    assert!(base().angles(array![f64::INFINITY]).build().is_err());
    assert!(base().sigma_sq(0.0).build().is_err());
    assert!(base().nugget(-1.0).build().is_err());
    assert!(base().use_exact_computation(false).build().is_err());
    assert!(base()
        .cov_fn(CovarianceFunction::RationalQuadratic)
        .extra_params(0.0)
        .build()
        .is_err());
    // 9 points cannot carry the 10 monomials of a cubic in two coordinates
    assert!(base().trend_fn(TrendFunction::Custom(3)).build().is_err());
    let gamma_trend = KrigingPriors {
        sigma_sq_prior: ParameterPrior::Fixed(1.0),
        length_scale_prior: ParameterPrior::Fixed(1.0),
        nugget_prior: ParameterPrior::Fixed(0.01),
        trend_coeffs_prior: ParameterPrior::Gamma(2.0, 1.0),
    };
    assert!(base().priors(gamma_trend).build().is_err());
    let bad_bounds = KrigingPriors {
        sigma_sq_prior: ParameterPrior::Uniform(2.0, 1.0),
        length_scale_prior: ParameterPrior::Fixed(1.0),
        nugget_prior: ParameterPrior::Fixed(0.01),
        trend_coeffs_prior: ParameterPrior::Uniform(0.0, 1.0),
    };
    assert!(base().priors(bad_bounds).build().is_err());

    // points on a line cannot determine a plane
    let collinear =
        Array2::from_shape_fn((6, 2), |(i, j)| (i as f64) * if j == 0 { 1.0 } else { 2.0 });
    let on_a_line = EnhancedKriging::builder()
        .points(collinear)
        .values(array![0.0, 1.0, 0.5, 2.0, 1.5, 3.0])
        .cov_fn(CovarianceFunction::Exponential)
        .trend_fn(TrendFunction::Linear)
        .build();
    assert!(on_a_line.is_err());

    // coincident points need a nugget
    let mut doubled = sample_points();
    doubled[[1, 0]] = doubled[[0, 0]];
    doubled[[1, 1]] = doubled[[0, 1]];
    let singular = EnhancedKriging::builder()
        .points(doubled.clone())
        .values(sample_values())
        .cov_fn(CovarianceFunction::Matern32)
        .nugget(0.0)
        .build();
    assert!(singular.is_err());
    assert!(EnhancedKriging::builder()
        .points(doubled)
        .values(sample_values())
        .cov_fn(CovarianceFunction::Matern32)
        .nugget(0.05)
        .build()
        .is_ok());

    let model = base().build().expect("valid model");
    assert!(model.predict(&array![[0.0, 0.0, 0.0]].view()).is_err());
    for level in [0.0, 1.0, -0.1, 1.5, f64::NAN] {
        assert!(model
            .predict_bayesian(&queries().view(), &[level], 0)
            .is_err());
    }
    let no_extras = model
        .predict_bayesian(&queries().view(), &[], 0)
        .expect("prediction");
    assert!(no_extras.quantiles.is_none() && no_extras.posterior_samples.is_none());
    assert_eq!(
        no_extras.log_marginal_likelihood,
        model.log_marginal_likelihood()
    );
}

#[test]
fn single_precision_models_work() {
    let points =
        Array2::from_shape_vec((5, 1), vec![0.0_f32, 1.0, 2.0, 3.5, 5.0]).expect("5 x 1 points");
    let values = array![1.0_f32, 3.0, 2.0, 4.5, 6.0];
    let model = EnhancedKriging::builder()
        .points(points.clone())
        .values(values.clone())
        .cov_fn(CovarianceFunction::Exponential)
        .length_scales(array![1.5_f32])
        .nugget(0.0)
        .trend_fn(TrendFunction::Linear)
        .build()
        .expect("valid model");
    let prediction = model.predict(&points.view()).expect("prediction");
    for i in 0..5 {
        assert!((prediction.value[i] - values[i]).abs() < 1e-4);
        assert!(prediction.variance[i] < 1e-4);
    }
    let result = model
        .predict_bayesian(&array![[2.7_f32]].view(), &[0.1, 0.9], 16)
        .expect("prediction");
    let quantiles = result.quantiles.expect("quantiles");
    assert!(quantiles[0].1[0] < result.mean[0] && result.mean[0] < quantiles[1].1[0]);
    assert_eq!(result.posterior_samples.expect("samples").dim(), (16, 1));
}
