//! Bayesian linear regression and its workflow against references from mpmath (ratios of marginal
//! likelihoods for LOO, quadrature over the posterior for WAIC and DIC) and SciPy.

use scirs2_core::ndarray::{array, Array1, Array2, Axis};
use scirs2_stats::advanced_integration::BayesianAnalysisWorkflow;
use scirs2_stats::bayesian::BayesianLinearRegression;

const MEAN: [f64; 2] = [1.36400312613385, -0.782170650917155];
/// Covariance of the coefficients, noise included
const COVARIANCE: [[f64; 2]; 2] = [
    [0.009146482705219231, -0.0011794733355610203],
    [-0.0011794733355610203, 0.011831824513226083],
];

fn data() -> (Array2<f64>, Array1<f64>) {
    let x = Array2::from_shape_fn((12, 2), |(i, j)| match j {
        0 => (i * 7 % 11) as f64 / 3.0 - 1.5,
        _ => ((i * i + 3) % 7) as f64 / 2.0 - 1.0,
    });
    let noise = array![0.31, -0.22, 0.05, 0.4, -0.37, 0.18, -0.09, -0.41, 0.27, 0.11, -0.33, 0.9];
    let y = &x.column(0) * 1.5 - &x.column(1) * 0.8 + 2.0 + noise;
    (x, y)
}

fn assert_close(found: f64, expected: f64, tolerance: f64) {
    assert!((found - expected).abs() < tolerance, "{found} {expected}");
}

#[test]
fn regression_and_prediction() {
    let (x, y) = data();
    let model = BayesianLinearRegression::new(2, true).expect("model");
    let fit = model.fit(x.view(), y.view()).expect("fit");
    assert_close(fit.posterior_mean[0], MEAN[0], 1e-12);
    assert_close(fit.posterior_mean[1], MEAN[1], 1e-12);
    assert_close(fit.log_marginal_likelihood, -33.9957906641189, 1e-10);

    let place = array![[2.5, -1.25]];
    let prediction = model
        .predict_with_credible_interval(place.view(), &fit, 0.95)
        .expect("prediction");
    assert_close(prediction.mean[0], 6.4477650329568, 1e-12);
    assert_close(prediction.variance[0], 0.250817538721916, 1e-12);
    let (lower, upper) = prediction.credible_interval.expect("interval");
    assert_close(lower[0], 5.451652851820711, 1e-9);
    assert_close(upper[0], 7.44387721409289, 1e-9);
}

/// The determinant of the prior precision, `1e-6^60`, is less than the smallest number.
#[test]
fn many_features() {
    let x = Array2::from_shape_fn((80, 60), |(i, j)| ((i * (j + 3) + j * j) as f64).sin());
    let y = Array1::from_shape_fn(80, |i| (i as f64).cos());
    let model = BayesianLinearRegression::new(60, true).expect("model");
    let fit = model.fit(x.view(), y.view()).expect("fit");
    assert!(fit.log_marginal_likelihood.is_finite());
}

#[test]
fn information_criteria() {
    let (x, y) = data();
    let result = BayesianAnalysisWorkflow::new()
        .without_mcmc()
        .analyze(x.view(), y.view())
        .expect("workflow");
    assert_close(result.model_metrics.waic, 16.991560276222, 1e-9);
    assert_close(result.model_metrics.dic, 15.556250084497, 1e-9);
    assert_close(result.model_metrics.loo_ic, 18.8571923956773, 1e-9);
}

#[test]
fn samples_have_the_closed_form_distribution() {
    let (x, y) = data();
    let count = 200_000;
    let result = BayesianAnalysisWorkflow::new()
        .with_mcmc(count, 100)
        .with_seed(7)
        .analyze(x.view(), y.view())
        .expect("workflow");

    let covariance = |samples: &Array2<f64>, i: usize, j: usize| {
        let mean = samples.mean_axis(Axis(0)).expect("mean");
        let a = &samples.column(i) - mean[i];
        let b = &samples.column(j) - mean[j];
        a.dot(&b) / count as f64
    };
    let samples = result.mcmc_samples.expect("samples");
    for i in 0..2 {
        let mean = samples.column(i).sum() / count as f64;
        assert_close(mean, MEAN[i], 0.002);
        for (j, expected) in COVARIANCE[i].iter().enumerate() {
            assert_close(covariance(&samples, i, j), *expected, 0.0004);
        }
    }

    // Observations at the rows of x: Student's t distribution, whose variance `predict` gives
    let model = BayesianLinearRegression::new(2, true).expect("model");
    let fit = model.fit(x.view(), y.view()).expect("fit");
    let prediction = model
        .predict_with_credible_interval(x.view(), &fit, 0.9)
        .expect("prediction");
    let (lower, upper) = prediction.credible_interval.expect("interval");
    let samples = result.predictive_samples.expect("predictive samples");
    for i in 0..x.nrows() {
        let column = samples.column(i);
        assert_close(column.sum() / count as f64, prediction.mean[i], 0.006);
        let variance = covariance(&samples, i, i);
        assert_close(variance / prediction.variance[i], 1.0, 0.03);
        let inside = column.iter().filter(|v| (lower[i]..upper[i]).contains(*v));
        assert_close(inside.count() as f64 / count as f64, 0.9, 0.004);
    }
    // Two places share the draw of the parameters: v (1/n + x_0 V x_1) with centred rows
    let centred = &x - &x.mean_axis(Axis(0)).expect("mean");
    let v = Array2::from(COVARIANCE.to_vec());
    let noise = fit.posterior_beta / (fit.posterior_alpha - 1.0);
    let along = v.dot(&centred.row(1));
    let expected = noise / 12.0 + centred.row(0).dot(&along);
    assert_close(covariance(&samples, 0, 1), expected, 0.002);
}
