//! Reference-accuracy tests for universal kriging with anisotropic
//! covariances (`scirs2_interpolate::advanced::enhanced_kriging`).
//!
//! Reference data: `tests/data/universal_kriging_reference.json`, generated
//! by `scripts/reference_values/gen_interpolate_universal_kriging.py`
//! (mpmath 1.3.0 at 60 digits, every case solved by two formulations that
//! must agree to 1e-40; the maximum-a-posteriori cases by SciPy 1.17.0 on an
//! independent float64 implementation of the objective).  Every input in
//! the JSON is the `repr` of an IEEE double, so the data parsed here are
//! bit-identical to the ones the generator used.
//!
//! The model is solved by a Cholesky factorization of the covariance matrix
//! `K` and a QR factorization of the whitened trend matrix, both backward
//! stable: the error of a prediction is bounded by a small multiple of
//! `cond(K) · cond(whitened trend) · eps` relative to the size of the data.
//! Both condition numbers are recorded in the JSON and the tolerances below
//! are `TOLERANCE_FACTOR` times their product times `eps`.

use scirs2_core::ndarray::{Array1, Array2};
use scirs2_interpolate::advanced::enhanced_kriging::{
    BayesianKrigingBuilder, EnhancedKriging, KrigingPriors, ParameterPrior, TrendFunction,
};
use scirs2_interpolate::advanced::kriging::CovarianceFunction;
use serde_json::Value;

const REFERENCE_JSON: &str = include_str!("data/universal_kriging_reference.json");

/// Multiple of `cond(K) · cond(whitened trend) · eps` allowed in a result
const TOLERANCE_FACTOR: f64 = 4.0;

fn load() -> Value {
    serde_json::from_str(REFERENCE_JSON).expect("reference JSON must parse")
}

fn section<'a>(doc: &'a Value, key: &str) -> &'a Vec<Value> {
    doc.get(key)
        .and_then(Value::as_array)
        .unwrap_or_else(|| panic!("missing section {key}"))
}

fn text<'a>(row: &'a Value, key: &str) -> &'a str {
    row.get(key)
        .and_then(Value::as_str)
        .unwrap_or_else(|| panic!("missing string field {key}"))
}

fn number(value: &Value) -> f64 {
    let s = value
        .as_str()
        .unwrap_or_else(|| panic!("expected a number written as a string, got {value}"));
    s.parse::<f64>()
        .unwrap_or_else(|e| panic!("cannot parse {s}: {e}"))
}

fn num(row: &Value, key: &str) -> f64 {
    number(
        row.get(key)
            .unwrap_or_else(|| panic!("missing field {key}")),
    )
}

fn list(row: &Value, key: &str) -> Vec<f64> {
    row.get(key)
        .and_then(Value::as_array)
        .unwrap_or_else(|| panic!("missing list {key}"))
        .iter()
        .map(number)
        .collect()
}

fn matrix(row: &Value, key: &str) -> Array2<f64> {
    let rows = row
        .get(key)
        .and_then(Value::as_array)
        .unwrap_or_else(|| panic!("missing matrix {key}"));
    let width = rows[0].as_array().map_or(0, Vec::len);
    let flat: Vec<f64> = rows
        .iter()
        .flat_map(|r| {
            r.as_array()
                .unwrap_or_else(|| panic!("row of {key} is not a list"))
                .iter()
                .map(number)
        })
        .collect();
    Array2::from_shape_vec((rows.len(), width), flat).expect("rectangular matrix")
}

fn covariance_of(name: &str) -> CovarianceFunction {
    match name {
        "squared_exponential" => CovarianceFunction::SquaredExponential,
        "exponential" => CovarianceFunction::Exponential,
        "matern32" => CovarianceFunction::Matern32,
        "matern52" => CovarianceFunction::Matern52,
        "rational_quadratic" => CovarianceFunction::RationalQuadratic,
        other => panic!("unknown covariance {other}"),
    }
}

fn trend_of(row: &Value) -> TrendFunction {
    let trend = row.get("trend").expect("trend");
    match text(trend, "kind") {
        "constant" => TrendFunction::Constant,
        "linear" => TrendFunction::Linear,
        "quadratic" => TrendFunction::Quadratic,
        "custom" => {
            let degree = trend
                .get("degree")
                .and_then(Value::as_u64)
                .expect("degree of a custom trend");
            TrendFunction::Custom(usize::try_from(degree).expect("small degree"))
        }
        other => panic!("unknown trend {other}"),
    }
}

/// The model of a `cases` row, with the parameters of the row (nothing is
/// estimated)
fn model_of(case: &Value) -> EnhancedKriging<f64> {
    let sigma_sq = num(case, "sigma_sq");
    let nugget = num(case, "nugget");
    let mut builder = EnhancedKriging::builder()
        .points(matrix(case, "points"))
        .values(Array1::from(list(case, "values")))
        .cov_fn(covariance_of(text(case, "covariance")))
        .length_scales(Array1::from(list(case, "length_scales")))
        .sigma_sq(sigma_sq)
        .nugget(nugget)
        .extra_params(num(case, "alpha"))
        .trend_fn(trend_of(case));
    let angles = list(case, "angles");
    if !angles.is_empty() {
        builder = builder.angles(Array1::from(angles));
    }
    let prior = case.get("trend_prior").expect("trend prior");
    let trend_prior = match text(prior, "kind") {
        "flat" => None,
        "normal" => Some(ParameterPrior::Normal(
            num(prior, "mean"),
            num(prior, "std"),
        )),
        "fixed" => Some(ParameterPrior::Fixed(num(prior, "value"))),
        other => panic!("unknown trend prior {other}"),
    };
    if let Some(trend_coeffs_prior) = trend_prior {
        // the covariance parameters are not estimated: their priors are unused
        builder = builder.priors(KrigingPriors {
            sigma_sq_prior: ParameterPrior::Fixed(sigma_sq),
            length_scale_prior: ParameterPrior::Fixed(1.0),
            nugget_prior: ParameterPrior::Fixed(nugget),
            trend_coeffs_prior,
        });
    }
    builder
        .build()
        .unwrap_or_else(|e| panic!("{}: construction failed: {e}", text(case, "name")))
}

fn plain(row: &Value, key: &str) -> f64 {
    let s = text(row, key);
    s.parse::<f64>()
        .unwrap_or_else(|e| panic!("cannot parse {key}={s}: {e}"))
}

/// `TOLERANCE_FACTOR · cond(K) · cond(whitened trend) · eps`
fn tolerance_of(case: &Value) -> f64 {
    TOLERANCE_FACTOR
        * plain(case, "condition_number")
        * plain(case, "trend_condition")
        * f64::EPSILON
}

#[test]
fn predictions_covariances_and_trend_match_the_dense_solve() {
    let doc = load();
    let cases = section(&doc, "cases");
    assert!(cases.len() >= 13, "only {} cases", cases.len());

    let mut failures = Vec::new();
    let mut checks = 0_usize;
    for case in cases {
        let name = text(case, "name");
        let model = model_of(case);
        let queries = matrix(case, "queries");
        let values = list(case, "values");
        let sigma_sq = num(case, "sigma_sq");
        let tolerance = tolerance_of(case);
        let scale = values.iter().fold(1.0_f64, |m, v| m.max(v.abs()));

        let want_values = list(case, "predictions");
        let want_covariance = matrix(case, "covariance_matrix");
        let covariance_scale = want_covariance.iter().fold(sigma_sq, |m, v| m.max(v.abs()));

        let prediction = model
            .predict(&queries.view())
            .unwrap_or_else(|e| panic!("{name}: prediction failed: {e}"));
        let (joint_mean, joint_covariance) = model
            .predict_with_covariance(&queries.view())
            .unwrap_or_else(|e| panic!("{name}: joint prediction failed: {e}"));

        let mut worst_value = 0.0_f64;
        let mut worst_covariance = 0.0_f64;
        for i in 0..want_values.len() {
            checks += 2;
            let value_err = ((prediction.value[i] - want_values[i]) / scale).abs();
            let variance_err =
                ((prediction.variance[i] - want_covariance[[i, i]]) / covariance_scale).abs();
            worst_value = worst_value.max(value_err);
            worst_covariance = worst_covariance.max(variance_err);
            if value_err.is_nan() || value_err > tolerance {
                failures.push(format!(
                    "{name} query {i}: value {:e}, want {:e}",
                    prediction.value[i], want_values[i]
                ));
            }
            if variance_err.is_nan() || variance_err > tolerance {
                failures.push(format!(
                    "{name} query {i}: variance {:e}, want {:e}",
                    prediction.variance[i],
                    want_covariance[[i, i]]
                ));
            }
            assert!(
                prediction.variance[i] >= 0.0,
                "{name} query {i}: negative variance"
            );
            assert_eq!(
                joint_mean[i], prediction.value[i],
                "{name}: the two predictions differ"
            );
            for j in 0..want_values.len() {
                checks += 1;
                let err =
                    ((joint_covariance[[i, j]] - want_covariance[[i, j]]) / covariance_scale).abs();
                worst_covariance = worst_covariance.max(err);
                if err.is_nan() || err > tolerance {
                    failures.push(format!(
                        "{name} covariance ({i}, {j}): {:e}, want {:e}",
                        joint_covariance[[i, j]],
                        want_covariance[[i, j]]
                    ));
                }
            }
        }

        // trend coefficients: each one is a sum of terms of the recorded size
        let want_beta = list(case, "beta");
        let beta_scale: Vec<f64> = case
            .get("beta_scale")
            .and_then(Value::as_array)
            .expect("beta_scale")
            .iter()
            .map(number)
            .collect();
        let beta = model.trend_coeffs().expect("trend coefficients");
        assert_eq!(
            beta.len(),
            want_beta.len(),
            "{name}: number of trend coefficients"
        );
        let mut worst_beta = 0.0_f64;
        for i in 0..want_beta.len() {
            checks += 1;
            let err = ((beta[i] - want_beta[i]) / beta_scale[i].max(f64::MIN_POSITIVE)).abs();
            worst_beta = worst_beta.max(err);
            if err.is_nan() || err > tolerance {
                failures.push(format!(
                    "{name} trend coefficient {i}: {:e}, want {:e}",
                    beta[i], want_beta[i]
                ));
            }
        }

        // log marginal likelihood: a sum of n logarithms and a quadratic form
        checks += 1;
        let want_lml = num(case, "log_marginal_likelihood");
        let lml = model.log_marginal_likelihood();
        let lml_err = (lml - want_lml).abs() / (values.len() as f64).max(want_lml.abs());
        if lml_err.is_nan() || lml_err > tolerance {
            failures.push(format!(
                "{name} log marginal likelihood: {lml:e}, want {want_lml:e}"
            ));
        }

        println!(
            "[{name}] worst errors: value {worst_value:.2e}, covariance {worst_covariance:.2e}, \
             trend coefficient {worst_beta:.2e}, log likelihood {lml_err:.2e} (tolerance \
             {tolerance:.2e})"
        );
    }
    for line in failures.iter().take(20) {
        println!("    {line}");
    }
    assert!(
        failures.is_empty(),
        "{} of {checks} universal kriging checks failed",
        failures.len()
    );
}

/// The quantiles of `predict_bayesian` are those of the normal posterior:
/// `mean + sqrt(variance) Φ⁻¹(level)`.
#[test]
fn quantiles_are_those_of_the_normal_posterior() {
    let doc = load();
    let levels_table = doc.get("normal_quantiles").expect("normal quantiles");
    let levels: Vec<(f64, f64)> = levels_table
        .as_object()
        .expect("object of levels")
        .iter()
        .map(|(level, z)| {
            (
                level.parse::<f64>().expect("level"),
                if z.as_str() == Some("0") {
                    0.0
                } else {
                    number(z)
                },
            )
        })
        .collect();
    assert_eq!(levels.len(), 5);
    let probabilities: Vec<f64> = levels.iter().map(|&(p, _)| p).collect();

    let mut checks = 0_usize;
    let mut worst = 0.0_f64;
    for case in section(&doc, "cases") {
        let name = text(case, "name");
        let model = model_of(case);
        let queries = matrix(case, "queries");
        let values = list(case, "values");
        let scale = values.iter().fold(1.0_f64, |m, v| m.max(v.abs()));
        let sigma_sq = num(case, "sigma_sq");
        let tolerance = tolerance_of(case);
        let want_values = list(case, "predictions");
        let want_covariance = matrix(case, "covariance_matrix");
        let covariance_scale = want_covariance.iter().fold(sigma_sq, |m, v| m.max(v.abs()));

        let result = model
            .predict_bayesian(&queries.view(), &probabilities, 0)
            .unwrap_or_else(|e| panic!("{name}: prediction failed: {e}"));
        assert!(result.posterior_samples.is_none());
        let quantiles = result.quantiles.expect("quantiles were requested");
        assert_eq!(quantiles.len(), levels.len());
        for (k, &(level, z)) in levels.iter().enumerate() {
            assert_eq!(quantiles[k].0, level);
            for i in 0..want_values.len() {
                checks += 1;
                let want = want_values[i] + want_covariance[[i, i]].max(0.0).sqrt() * z;
                // |sqrt(a) - sqrt(b)| <= sqrt(|a - b|): an error `t` in the
                // variance moves the quantile by at most |z| sqrt(t)
                let allowed = tolerance * scale + z.abs() * (tolerance * covariance_scale).sqrt();
                let err = (quantiles[k].1[i] - want).abs();
                worst = worst.max(err / allowed);
                assert!(
                    err <= allowed,
                    "{name} level {level} query {i}: {:e}, want {want:e}",
                    quantiles[k].1[i]
                );
            }
        }
    }
    println!("{checks} quantiles checked, worst error {worst:.2e} of the allowance");
}

/// Posterior samples: reproducible for a seed, and with the mean and the
/// covariance of the posterior.  The sample size and the seed are fixed, so
/// the test is deterministic; the bounds are six standard errors.
#[test]
fn posterior_samples_have_the_posterior_moments() {
    let doc = load();
    let case = section(&doc, "cases")
        .iter()
        .find(|c| text(c, "name") == "quadratic_2d_matern52_nugget")
        .expect("case");
    let queries = matrix(case, "queries");
    let want_mean = list(case, "predictions");
    let want_covariance = matrix(case, "covariance_matrix");
    let n_query = want_mean.len();
    let n_samples = 20_000_usize;

    let builder = |joint: bool, seed: u64| {
        EnhancedKriging::builder()
            .points(matrix(case, "points"))
            .values(Array1::from(list(case, "values")))
            .cov_fn(covariance_of(text(case, "covariance")))
            .length_scales(Array1::from(list(case, "length_scales")))
            .sigma_sq(num(case, "sigma_sq"))
            .nugget(num(case, "nugget"))
            .trend_fn(trend_of(case))
            .compute_full_covariance(joint)
            .seed(seed)
            .build()
            .expect("valid model")
    };
    let draw = |joint: bool, seed: u64| {
        builder(joint, seed)
            .predict_bayesian(&queries.view(), &[], n_samples)
            .expect("prediction")
            .posterior_samples
            .expect("samples were requested")
    };

    let joint = draw(true, 7);
    assert_eq!(joint.dim(), (n_samples, n_query));
    assert_eq!(
        joint,
        draw(true, 7),
        "the same seed must give the same samples"
    );
    assert_ne!(joint, draw(true, 8), "another seed must give other samples");

    let n = n_samples as f64;
    for (samples, is_joint) in [(joint, true), (draw(false, 7), false)] {
        let mean: Vec<f64> = (0..n_query)
            .map(|i| samples.column(i).iter().sum::<f64>() / n)
            .collect();
        for i in 0..n_query {
            let standard_error = (want_covariance[[i, i]] / n).sqrt();
            assert!(
                (mean[i] - want_mean[i]).abs() <= 6.0 * standard_error + 1e-12,
                "joint = {is_joint}, query {i}: sample mean {} vs {}",
                mean[i],
                want_mean[i]
            );
            for j in 0..n_query {
                let sample_covariance = samples
                    .column(i)
                    .iter()
                    .zip(samples.column(j).iter())
                    .map(|(&a, &b)| (a - mean[i]) * (b - mean[j]))
                    .sum::<f64>()
                    / (n - 1.0);
                // independent sampling keeps the marginals only
                let want = if is_joint || i == j {
                    want_covariance[[i, j]]
                } else {
                    0.0
                };
                let standard_error =
                    ((want_covariance[[i, i]] * want_covariance[[j, j]] + want * want) / n).sqrt();
                assert!(
                    (sample_covariance - want).abs() <= 6.0 * standard_error + 1e-12,
                    "joint = {is_joint}, covariance ({i}, {j}): sample {sample_covariance} vs \
                     {want}"
                );
            }
        }
    }
}

fn prior_of(row: &Value) -> ParameterPrior<f64> {
    match text(row, "kind") {
        "uniform" => ParameterPrior::Uniform(num(row, "low"), num(row, "high")),
        "normal" => ParameterPrior::Normal(num(row, "mean"), num(row, "std")),
        "gamma" => ParameterPrior::Gamma(num(row, "shape"), num(row, "scale")),
        "inverse_gamma" => ParameterPrior::InverseGamma(num(row, "shape"), num(row, "scale")),
        "fixed" => ParameterPrior::Fixed(num(row, "value")),
        other => panic!("unknown prior {other}"),
    }
}

/// Logarithm of a prior density up to its normalizing constant, as the
/// generator defines it
fn log_prior(prior: &ParameterPrior<f64>, x: f64) -> f64 {
    match *prior {
        ParameterPrior::Uniform(low, high) => {
            if (low..=high).contains(&x) {
                0.0
            } else {
                f64::NEG_INFINITY
            }
        }
        ParameterPrior::Normal(mean, std) => -(x - mean) * (x - mean) / (2.0 * std * std),
        ParameterPrior::Gamma(shape, scale) => (shape - 1.0) * x.ln() - x / scale,
        ParameterPrior::InverseGamma(shape, scale) => -(shape + 1.0) * x.ln() - scale / x,
        ParameterPrior::Fixed(_) => 0.0,
    }
}

/// Maximum-a-posteriori covariance parameters: the objective reached must
/// be at least the one of the SciPy optimum (to the accuracy of the float64
/// reference), at the same place.
#[test]
fn map_estimates_reach_the_reference_optimum() {
    let doc = load();
    let cases = section(&doc, "map");
    assert_eq!(cases.len(), 3);
    for case in cases {
        let name = text(case, "name");
        let priors_row = case.get("priors").expect("priors");
        let length_prior = prior_of(priors_row.get("length_scale").expect("length scale prior"));
        let sigma_prior = prior_of(priors_row.get("sigma_sq").expect("sigma_sq prior"));
        let nugget_prior = prior_of(priors_row.get("nugget").expect("nugget prior"));

        let ratios = list(case, "length_scale_ratios");
        let mut builder = BayesianKrigingBuilder::new()
            .points(matrix(case, "points"))
            .values(Array1::from(list(case, "values")))
            .cov_fn(covariance_of(text(case, "covariance")))
            .extra_params(num(case, "alpha"))
            .trend_fn(trend_of(case))
            .length_scales(Array1::from(ratios.clone()))
            .with_priors(KrigingPriors {
                sigma_sq_prior: sigma_prior.clone(),
                length_scale_prior: length_prior.clone(),
                nugget_prior: nugget_prior.clone(),
                trend_coeffs_prior: ParameterPrior::Uniform(f64::NEG_INFINITY, f64::INFINITY),
            });
        let angles = list(case, "angles");
        if !angles.is_empty() {
            builder = builder.angles(Array1::from(angles));
        }
        let model = builder
            .build()
            .unwrap_or_else(|e| panic!("{name}: estimation failed: {e}"));

        let cov = model.anisotropic_cov();
        let length_scale = (cov.length_scales.iter().map(|l| l.ln()).sum::<f64>()
            / cov.length_scales.len() as f64)
            .exp();
        // the anisotropy ratios are kept
        for (i, &ratio) in ratios.iter().enumerate() {
            let geometric_mean =
                (ratios.iter().map(|r| r.ln()).sum::<f64>() / ratios.len() as f64).exp();
            assert!(
                (cov.length_scales[i] / length_scale - ratio / geometric_mean).abs() < 1e-12,
                "{name}: anisotropy ratio {i} changed"
            );
        }

        let objective = model.log_marginal_likelihood()
            + log_prior(&length_prior, length_scale)
            + log_prior(&sigma_prior, cov.sigma_sq)
            + log_prior(&nugget_prior, cov.nugget);
        let (want_length, want_sigma, want_nugget) = (
            num(case, "length_scale"),
            num(case, "sigma_sq"),
            num(case, "nugget"),
        );
        let want_objective = num(case, "log_marginal_likelihood")
            + log_prior(&length_prior, want_length)
            + log_prior(&sigma_prior, want_sigma)
            + log_prior(&nugget_prior, want_nugget);
        println!(
            "[{name}] length scale {length_scale:.9} (want {want_length:.9}), sigma_sq {:.9} \
             (want {want_sigma:.9}), nugget {:.9e} (want {want_nugget:.9e}), objective \
             {objective:.12} (want {want_objective:.12})",
            cov.sigma_sq, cov.nugget
        );
        assert!(
            objective >= want_objective - 1e-8 * want_objective.abs().max(1.0),
            "{name}: objective {objective} below the reference optimum {want_objective}"
        );
        for (label, got, want) in [
            ("length scale", length_scale, want_length),
            ("sigma_sq", cov.sigma_sq, want_sigma),
            ("nugget", cov.nugget, want_nugget),
        ] {
            assert!(
                (got / want - 1.0).abs() < 1e-4,
                "{name}: {label} {got} differs from the reference optimum {want}"
            );
        }
        if let ParameterPrior::Fixed(value) = nugget_prior {
            assert_eq!(cov.nugget, value, "{name}: a fixed parameter moved");
        }
    }
}
