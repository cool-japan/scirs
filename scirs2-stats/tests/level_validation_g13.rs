//! G13: a confidence level / significance level that is turned into a
//! normal quantile must satisfy `0 < level < 1` (NaN invalid). Functions
//! returning `Result` reject invalid levels with an error naming the
//! parameter; functions returning bare values give NaN bounds. Valid levels
//! keep giving finite, ordered intervals (checked against closed forms where
//! the interval is `estimate +- z * se`).

use scirs2_core::ndarray::{array, Array1, Array2};
use scirs2_stats::survival::aft::{AftDistribution, AftModel};
use scirs2_stats::survival::competing_risks::CumulativeIncidenceFunction;
use scirs2_stats::survival::kaplan_meier::KaplanMeierEstimator as KmEstimator;
use scirs2_stats::survival::nelson_aalen::NelsonAalenEstimator;

const INVALID: [f64; 6] = [0.0, 1.0, -0.1, 1.5, 95.0, f64::NAN];
const Z95: f64 = 1.959963984540054;

fn times() -> Vec<f64> {
    vec![
        1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0, 11.0, 12.0,
    ]
}

fn events() -> Vec<bool> {
    vec![
        true, false, true, true, false, true, true, true, false, true, false, true,
    ]
}

fn assert_err_names<T>(result: Result<T, scirs2_stats::error::StatsError>, name: &str, v: f64) {
    match result {
        Ok(_) => panic!("{name} = {v} accepted"),
        Err(e) => assert!(e.to_string().contains(name), "{name} = {v}: {e}"),
    }
}

fn assert_valid_interval(lo: f64, hi: f64) {
    assert!(lo.is_finite() && hi.is_finite() && lo <= hi, "({lo}, {hi})");
}

#[test]
fn bare_survival_intervals_give_nan_for_invalid_alpha() {
    let (t, e) = (times(), events());
    let km = KmEstimator::fit(&t, &e).expect("km");
    let na = NelsonAalenEstimator::fit(&t, &e).expect("na");
    let ev: Vec<u8> = vec![1, 0, 2, 1, 0, 1, 2, 1, 0, 1, 0, 2];
    let cifs = CumulativeIncidenceFunction::fit(&t, &ev).expect("cif");
    for a in [0.01, 0.05, 0.1, 0.5] {
        let (lo, hi) = km.confidence_interval(5.5, a);
        assert_valid_interval(lo, hi);
        let (lo, hi) = na.confidence_interval(5.5, a);
        assert_valid_interval(lo, hi);
        let (lo, hi) = cifs[0].confidence_interval(6.5, a);
        assert_valid_interval(lo, hi);
    }
    // Narrower at larger alpha.
    let w = |a: f64| {
        let (lo, hi) = km.confidence_interval(5.5, a);
        hi - lo
    };
    assert!(w(0.01) > w(0.05) && w(0.05) > w(0.2));
    for a in INVALID {
        let (lo, hi) = km.confidence_interval(5.5, a);
        assert!(lo.is_nan() && hi.is_nan(), "KM alpha {a}: ({lo}, {hi})");
        let (lo, hi) = na.confidence_interval(5.5, a);
        assert!(lo.is_nan() && hi.is_nan(), "NA alpha {a}: ({lo}, {hi})");
        let (lo, hi) = cifs[0].confidence_interval(6.5, a);
        assert!(lo.is_nan() && hi.is_nan(), "CIF alpha {a}: ({lo}, {hi})");
        // Also outside the observed range, where the estimate is degenerate.
        let (lo, hi) = km.confidence_interval(0.5, a);
        assert!(lo.is_nan() && hi.is_nan());
    }
}

#[test]
fn survival_api_rejects_invalid_alpha() {
    let (t, e) = (times(), events());
    let km = scirs2_stats::survival_api::KMCurve::fit(&t, &e).expect("km");
    let na = scirs2_stats::survival_api::NACurve::fit(&t, &e).expect("na");
    let (lo, hi) = km.confidence_interval(5.5, 0.05).expect("valid");
    assert_valid_interval(lo, hi);
    let (lo, hi) = na.confidence_interval(5.5, 0.05).expect("valid");
    assert_valid_interval(lo, hi);
    for a in INVALID {
        assert_err_names(km.confidence_interval(5.5, a), "alpha", a);
        assert_err_names(na.confidence_interval(5.5, a), "alpha", a);
    }
}

#[test]
fn legacy_and_enhanced_kaplan_meier_reject_invalid_levels() {
    let ta = Array1::from(times());
    let ea = Array1::from(events());
    let leg = scirs2_stats::survival::KaplanMeierEstimator::fit(ta.view(), ea.view(), Some(0.9))
        .expect("legacy 0.9");
    let (lo, hi) = leg.confidence_intervals.expect("intervals");
    assert!(lo
        .iter()
        .zip(hi.iter())
        .all(|(l, h)| l <= h && l.is_finite()));
    let enh = scirs2_stats::EnhancedKaplanMeier::fit(&ta.view(), &ea.view(), Some(0.9))
        .expect("enhanced 0.9");
    assert!(enh.confidence_intervals.is_some());
    for c in INVALID {
        assert_err_names(
            scirs2_stats::survival::KaplanMeierEstimator::fit(ta.view(), ea.view(), Some(c)),
            "confidence_level",
            c,
        );
        assert_err_names(
            scirs2_stats::EnhancedKaplanMeier::fit(&ta.view(), &ea.view(), Some(c)),
            "confidence_level",
            c,
        );
    }
}

#[test]
fn cox_coefficient_intervals_reject_invalid_levels() {
    let model = scirs2_stats::survival::ExtendedCoxModel {
        coefficients: array![0.7, -0.2],
        covariance_matrix: array![[0.04, 0.0], [0.0, 0.09]],
        log_likelihood: -10.0,
        stratumbaseline_hazards: Vec::new(),
        strata: None,
        n_strata: 1,
        time_varying_indices: Vec::new(),
        n_iter: 1,
    };
    let ci = model.coefficient_confidence_intervals(0.95).expect("0.95");
    assert!((ci[[0, 0]] - (0.7 - Z95 * 0.2)).abs() < 1e-14);
    assert!((ci[[1, 1]] - (-0.2 + Z95 * 0.3)).abs() < 1e-14);
    for c in INVALID {
        assert_err_names(
            model.coefficient_confidence_intervals(c),
            "confidence_level",
            c,
        );
    }
}

#[test]
fn aft_quantile_probability() {
    let t = times();
    let e = events();
    let x = Array2::from_shape_fn((12, 1), |(i, _)| (i % 3) as f64);
    let xn = array![[0.0], [1.0]];
    for dist in [
        AftDistribution::LogNormal,
        AftDistribution::Weibull,
        AftDistribution::LogLogistic,
    ] {
        let model = AftModel::fit(&t, &e, &x, dist).expect("aft");
        let med = model.predict_quantile(&xn, 0.5);
        assert!(med.iter().all(|v| v.is_finite() && *v > 0.0));
        let q25 = model.predict_quantile(&xn, 0.25);
        assert!(q25.iter().zip(med.iter()).all(|(a, b)| a < b));
        assert!(model.predict_quantile(&xn, 0.0).iter().all(|v| *v == 0.0));
        assert!(model
            .predict_quantile(&xn, 1.0)
            .iter()
            .all(|v| *v == f64::INFINITY));
        for q in [-0.1, 1.5, 95.0, f64::NAN] {
            assert!(model.predict_quantile(&xn, q).iter().all(|v| v.is_nan()));
        }
    }
}

#[test]
fn effect_size_intervals_reject_invalid_levels() {
    let x = array![2.1, 3.4, 1.9, 5.6, 4.4, 3.3, 2.8, 4.9];
    let y = array![1.1, 2.0, 2.2, 3.1, 1.7, 2.9, 2.4, 1.5];
    let d = scirs2_stats::effect_size::cohens_d_ci(&x.view(), &y.view(), 0.95).expect("d");
    assert!(d.ci_lower.is_some());
    let r = scirs2_stats::effect_size::correlation_ci(0.5, 30, 0.95).expect("r");
    // Fisher z interval at 95%.
    let z = 0.5f64.atanh();
    let half = Z95 / (27.0f64).sqrt();
    let lo = r.ci_lower.expect("lower");
    assert!((lo - (z - half).tanh()).abs() < 1e-12);
    for c in INVALID {
        assert_err_names(
            scirs2_stats::effect_size::cohens_d_ci(&x.view(), &y.view(), c),
            "confidence_level",
            c,
        );
        assert_err_names(
            scirs2_stats::effect_size::correlation_ci(0.5, 30, c),
            "confidence_level",
            c,
        );
    }
}

#[test]
fn bootstrap_and_sampling_reject_invalid_levels() {
    let data = array![2.1, 3.4, 1.9, 5.6, 4.4, 3.3, 2.8, 4.9, 3.1, 3.7, 6.2, 2.2];
    let mean = |s: &[f64]| s.iter().sum::<f64>() / s.len() as f64;
    let bca = scirs2_stats::bca_bootstrap(&data.view(), mean, Some(300), Some(0.9), Some(7))
        .expect("bca");
    assert_valid_interval(bca.ci.ci_lower, bca.ci.ci_upper);
    let stat = |s: &scirs2_core::ndarray::ArrayView1<f64>| Ok(s.sum() / s.len() as f64);
    let ok = scirs2_stats::sampling::bootstrap_confidence_intervals(
        &data.view(),
        stat,
        200,
        0.9,
        Some(11),
    );
    assert!(ok.is_ok());
    for c in INVALID {
        assert_err_names(
            scirs2_stats::bca_bootstrap(&data.view(), mean, Some(50), Some(c), Some(7)),
            "confidence_level",
            c,
        );
        assert_err_names(
            scirs2_stats::sampling::bootstrap_confidence_intervals(
                &data.view(),
                stat,
                50,
                c,
                Some(11),
            ),
            "confidence_level",
            c,
        );
    }
}

#[test]
fn extreme_value_and_outliers_reject_invalid_levels() {
    let ext: Vec<f64> = (1..=50)
        .map(|i| ((i * 37) % 23) as f64 * 0.3 + i as f64 * 0.1)
        .collect();
    let (lo, hi) = scirs2_stats::extreme_value::return_level_ci(&ext, 10.0, 0.1).expect("rl");
    assert_valid_interval(lo, hi);
    assert!(scirs2_stats::extreme_value::value_at_risk(&ext, 0.95).is_ok());
    let esd_data = array![1.0, 2.0, 3.0, 2.5, 1.5, 2.2, 30.0, 2.1, 1.8, -20.0, 2.4];
    let esd = scirs2_stats::generalized_esd_test(&esd_data.view(), 3, Some(0.05)).expect("esd");
    assert!(esd.critical_values.iter().all(|v: &f64| v.is_finite()));
    for a in INVALID {
        assert_err_names(
            scirs2_stats::extreme_value::return_level_ci(&ext, 10.0, a),
            "alpha",
            a,
        );
        assert_err_names(
            scirs2_stats::extreme_value::value_at_risk(&ext, a),
            "confidence",
            a,
        );
        assert_err_names(
            scirs2_stats::extreme_value::conditional_var(&ext, a),
            "confidence",
            a,
        );
        assert_err_names(
            scirs2_stats::generalized_esd_test(&esd_data.view(), 3, Some(a)),
            "alpha",
            a,
        );
    }
}

#[test]
fn icc_rejects_invalid_levels() {
    let data = array![
        [9.0, 10.0, 8.0],
        [7.5, 8.0, 7.0],
        [6.0, 5.5, 6.5],
        [5.0, 5.0, 4.5],
        [8.0, 7.5, 8.0],
    ];
    for model in 1..=3u8 {
        let (v, [lo, hi]): (f64, [f64; 2]) =
            scirs2_stats::icc(&data.view(), model, Some(0.9)).expect("icc");
        assert!(v.is_finite() && lo <= hi);
        for c in INVALID {
            assert_err_names(
                scirs2_stats::icc(&data.view(), model, Some(c)),
                "conf_level",
                c,
            );
        }
    }
}

fn regression_data() -> (Array2<f64>, Array1<f64>) {
    let n = 20;
    let x = Array2::from_shape_fn((n, 2), |(i, j)| {
        let v = (i as f64 + 0.5)
            * if j == 0 {
                0.618_033_988_75
            } else {
                0.754_877_666
            };
        (v - v.floor()) * 4.0
    });
    let y = Array1::from_shape_fn(n, |i| {
        1.0 + 2.0 * x[[i, 0]] - x[[i, 1]] + ((i * 7 % 5) as f64 - 2.0) * 0.1
    });
    (x, y)
}

#[test]
fn regression_fits_reject_invalid_levels() {
    use scirs2_stats::{elastic_net, huber_regression, lasso_regression, ridge_regression};
    let (x, y) = regression_data();
    let (xv, yv) = (x.view(), y.view());
    let ridge =
        ridge_regression(&xv, &yv, Some(0.1), None, None, None, None, Some(0.9)).expect("ridge");
    // CI = estimate +- z * se.
    let z90 = 1.6448536269514722;
    let half = ridge.conf_intervals[[1, 1]] - ridge.coefficients[1];
    assert!((half - z90 * ridge.std_errors[1]).abs() <= 1e-12 * half.abs());
    assert!(lasso_regression(&xv, &yv, Some(0.01), None, None, None, None, Some(0.9)).is_ok());
    assert!(elastic_net(
        &xv,
        &yv,
        Some(0.01),
        Some(0.5),
        None,
        None,
        None,
        None,
        Some(0.9)
    )
    .is_ok());
    assert!(huber_regression(&xv, &yv, None, None, None, None, None, Some(0.9)).is_ok());
    let groups = [0usize, 1];
    assert!(scirs2_stats::group_lasso(
        &xv,
        &yv,
        &groups,
        Some(0.01),
        None,
        None,
        None,
        None,
        Some(0.9)
    )
    .is_ok());
    for v in INVALID {
        let c = Some(v);
        assert_err_names(
            ridge_regression(&xv, &yv, Some(0.1), None, None, None, None, c),
            "conf_level",
            v,
        );
        assert_err_names(
            lasso_regression(&xv, &yv, Some(0.01), None, None, None, None, c),
            "conf_level",
            v,
        );
        assert_err_names(
            elastic_net(&xv, &yv, Some(0.01), Some(0.5), None, None, None, None, c),
            "conf_level",
            v,
        );
        assert_err_names(
            scirs2_stats::group_lasso(&xv, &yv, &groups, Some(0.01), None, None, None, None, c),
            "conf_level",
            v,
        );
        assert_err_names(
            huber_regression(&xv, &yv, None, None, None, None, None, c),
            "conf_level",
            v,
        );
    }
}

#[test]
fn theilslopes_rejects_invalid_levels() {
    let x = array![1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0];
    let y = array![1.2, 1.9, 3.3, 3.9, 5.2, 5.8, 7.1, 8.3];
    let res = scirs2_stats::theilslopes(&x.view(), &y.view(), Some(0.9), None).expect("ts");
    assert!(res.slope_low <= res.slope && res.slope <= res.slope_high);
    for c in INVALID {
        assert_err_names(
            scirs2_stats::theilslopes(&x.view(), &y.view(), Some(c), None),
            "alpha",
            c,
        );
    }
}
