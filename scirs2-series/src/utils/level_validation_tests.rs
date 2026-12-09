//! Confidence-level / significance-level validation at the public entry points.
//!
//! Every public routine that turns a user-supplied level into a normal multiplier must either
//! (a) return an `Err` that names the parameter and shows the offending value, or (b) for the
//! handful of routines whose return type cannot carry an error, return NaN bounds (documented in
//! their rustdoc). Never a substituted level, a zero-width interval or a 37-sigma interval.
//!
//! For valid levels the half-width of every symmetric interval is proportional to the exact
//! normal quantile, so the ratio of two half-widths is the ratio of two exact quantiles:
//!   python3 -c "from mpmath import mp, mpf, erfinv; mp.dps = 50;
//!     q = lambda p: mp.sqrt(2) * erfinv(2 * mpf(p) - 1);
//!     print(mp.nstr(q(0.975) / q(0.95), 20))"      # mpmath 1.3.0 -> 1.1915734947021387426

use crate::error::{Result, TimeSeriesError};
use scirs2_core::ndarray::Array1;

/// z_{0.975} / z_{0.95}, see the module comment.
const Z_RATIO_95_90: f64 = 1.1915734947021387;

/// Level classes that must be rejected by every `(0, 1)` confidence-level parameter.
/// `95.0` is the "percentage instead of a fraction" mistake.
const BAD_CONFIDENCE_LEVELS: [f64; 7] = [0.0, -0.1, 1.0, 1.5, 95.0, f64::NAN, f64::INFINITY];

/// Same classes for a significance level `alpha`, a parameter with the same open interval.
const BAD_ALPHAS: [f64; 7] = [0.0, -0.05, 1.0, 1.5, 95.0, f64::NAN, f64::NEG_INFINITY];

fn series(n: usize) -> Array1<f64> {
    Array1::from_iter((0..n).map(|i| {
        let t = i as f64;
        10.0 + 0.05 * t
            + 3.0 * (2.0 * std::f64::consts::PI * t / 12.0).sin()
            + 0.4 * (t * 1.3).cos()
    }))
}

fn assert_ratio(half_wide: f64, half_narrow: f64, what: &str) {
    let ratio = half_wide / half_narrow;
    assert!(
        ((ratio - Z_RATIO_95_90) / Z_RATIO_95_90).abs() < 1e-12,
        "{what}: half-width ratio {ratio}, want {Z_RATIO_95_90}"
    );
}

/// An `Err` must name the parameter and show the offending value.
fn assert_rejects<T: std::fmt::Debug>(res: Result<T>, param: &str, value: f64, what: &str) {
    match res {
        Ok(v) => panic!("{what}: {param} = {value} was accepted and returned {v:?}"),
        Err(err) => {
            let text = err.to_string();
            assert!(
                text.contains(param),
                "{what}: error does not name `{param}`: {text}"
            );
            let shown = format!("{value}");
            assert!(
                text.contains(&shown),
                "{what}: error does not show the value `{shown}`: {text}"
            );
            assert!(
                matches!(
                    err,
                    TimeSeriesError::InvalidInput(_) | TimeSeriesError::InvalidParameter { .. }
                ),
                "{what}: unexpected error variant {err:?}"
            );
        }
    }
}

// --------------------------------------------------------------------------------------------
// Err-returning entry points
// --------------------------------------------------------------------------------------------

#[test]
fn ets_forecast_with_confidence() {
    let data = series(40);
    let model = crate::ets::ets(&data, "additive", "none", None).expect("fit");
    let (_, lo95, hi95) = model.forecast_with_confidence(3, 0.95).expect("0.95");
    let (_, lo90, hi90) = model.forecast_with_confidence(3, 0.90).expect("0.90");
    assert_ratio(hi95[0] - lo95[0], hi90[0] - lo90[0], "ets");
    for bad in BAD_CONFIDENCE_LEVELS {
        assert_rejects(
            model.forecast_with_confidence(3, bad),
            "confidence_level",
            bad,
            "ets",
        );
    }
}

#[test]
fn arima_forecast_with_confidence() {
    let data = series(40);
    let model = crate::arima_models::arima(&data, 1, 0, 0).expect("fit");
    let r95 = model
        .forecast_with_confidence(3, &data, 0.95)
        .expect("0.95");
    let r90 = model
        .forecast_with_confidence(3, &data, 0.90)
        .expect("0.90");
    assert_ratio(
        r95.upper_ci[0] - r95.lower_ci[0],
        r90.upper_ci[0] - r90.lower_ci[0],
        "arima",
    );
    for bad in BAD_CONFIDENCE_LEVELS {
        assert_rejects(
            model.forecast_with_confidence(3, &data, bad),
            "confidence_level",
            bad,
            "arima",
        );
    }
}

#[test]
fn moving_average_forecast_conf_level() {
    let data = series(40);
    let r95 = crate::forecasting::moving_average_forecast(&data, 5, 3, 0.95).expect("0.95");
    let r90 = crate::forecasting::moving_average_forecast(&data, 5, 3, 0.90).expect("0.90");
    assert_ratio(
        r95.upper_ci[0] - r95.lower_ci[0],
        r90.upper_ci[0] - r90.lower_ci[0],
        "moving_average_forecast",
    );
    for bad in BAD_CONFIDENCE_LEVELS {
        assert_rejects(
            crate::forecasting::moving_average_forecast(&data, 5, 3, bad),
            "conf_level",
            bad,
            "moving_average_forecast",
        );
    }
}

#[test]
fn arima_forecast_conf_level() {
    let data = series(40);
    let params = crate::forecasting::ArimaParams {
        p: 1,
        d: 0,
        q: 0,
        ..Default::default()
    };
    let r95 = crate::forecasting::arima_forecast(&data, &params, 3, 0.95).expect("0.95");
    let r90 = crate::forecasting::arima_forecast(&data, &params, 3, 0.90).expect("0.90");
    assert_ratio(
        r95.upper_ci[0] - r95.lower_ci[0],
        r90.upper_ci[0] - r90.lower_ci[0],
        "arima_forecast",
    );
    for bad in BAD_CONFIDENCE_LEVELS {
        assert_rejects(
            crate::forecasting::arima_forecast(&data, &params, 3, bad),
            "conf_level",
            bad,
            "arima_forecast",
        );
    }
}

#[test]
fn lstm_predict_with_uncertainty() {
    use crate::forecasting::neural::{LSTMForecaster, NeuralForecaster};
    let data = series(50);
    let mut model = LSTMForecaster::<f64>::with_default_config();
    model.fit(&data).expect("fit");
    let r95 = model.predict_with_uncertainty(2, 0.95).expect("0.95");
    let r90 = model.predict_with_uncertainty(2, 0.90).expect("0.90");
    assert_ratio(
        r95.upper_ci[0] - r95.lower_ci[0],
        r90.upper_ci[0] - r90.lower_ci[0],
        "lstm",
    );
    for bad in BAD_CONFIDENCE_LEVELS {
        assert_rejects(
            model.predict_with_uncertainty(2, bad),
            "confidence_level",
            bad,
            "lstm",
        );
    }
}

#[test]
fn transformer_predict_with_uncertainty() {
    use crate::forecasting::neural::{NeuralForecaster, TransformerForecaster};
    let data = series(50);
    let mut model = TransformerForecaster::<f64>::with_default_config();
    model.fit(&data).expect("fit");
    let r95 = model.predict_with_uncertainty(2, 0.95).expect("0.95");
    let r90 = model.predict_with_uncertainty(2, 0.90).expect("0.90");
    assert_ratio(
        r95.upper_ci[0] - r95.lower_ci[0],
        r90.upper_ci[0] - r90.lower_ci[0],
        "transformer",
    );
    for bad in BAD_CONFIDENCE_LEVELS {
        assert_rejects(
            model.predict_with_uncertainty(2, bad),
            "confidence_level",
            bad,
            "transformer",
        );
    }
}

#[test]
fn nbeats_predict_with_uncertainty() {
    use crate::forecasting::neural::{
        NBeatsConfig, NBeatsForecaster, NeuralConfig, NeuralForecaster,
    };
    let data = series(50);
    // The default configuration (30 stacks of width 512) is far too slow for a unit test.
    let mut model = NBeatsForecaster::<f64>::new(NBeatsConfig {
        base: NeuralConfig {
            epochs: 2,
            ..NeuralConfig::default()
        },
        num_stacks: 2,
        layer_width: 8,
        ..NBeatsConfig::default()
    });
    model.fit(&data).expect("fit");
    let r95 = model.predict_with_uncertainty(2, 0.95).expect("0.95");
    let r90 = model.predict_with_uncertainty(2, 0.90).expect("0.90");
    assert_ratio(
        r95.upper_ci[0] - r95.lower_ci[0],
        r90.upper_ci[0] - r90.lower_ci[0],
        "nbeats",
    );
    for bad in BAD_CONFIDENCE_LEVELS {
        assert_rejects(
            model.predict_with_uncertainty(2, bad),
            "confidence_level",
            bad,
            "nbeats",
        );
    }
}

#[test]
fn neural_forecast_tft_predict_interval() {
    use crate::neural_forecast::tft::{TFTConfig, TFTModel};
    use crate::neural_forecast::NeuralForecastModel;
    let cfg = TFTConfig {
        lookback: 8,
        horizon: 2,
        model_dim: 4,
        num_heads: 2,
        epochs: 2,
        ..TFTConfig::default()
    };
    let mut model = TFTModel::<f64>::new(cfg).expect("config");
    model.fit(&series(50)).expect("fit");
    let r95 = model.predict_interval(2, 0.95).expect("0.95");
    let r90 = model.predict_interval(2, 0.90).expect("0.90");
    assert_ratio(
        r95.upper_ci[0] - r95.lower_ci[0],
        r90.upper_ci[0] - r90.lower_ci[0],
        "tft",
    );
    for bad in BAD_CONFIDENCE_LEVELS {
        assert_rejects(model.predict_interval(2, bad), "confidence", bad, "tft");
    }
}

#[test]
fn tbats_and_bats_alpha() {
    use crate::bats::{BatsConfig, BatsModel};
    use crate::tbats::{Tbats, TbatsConfig};
    let data: Vec<f64> = (0..42)
        .map(|i| 5.0 + (i % 7) as f64 * 0.7 + (i as f64 * 0.37).sin() * 0.3)
        .collect();
    let tbats = Tbats::fit(
        &data,
        TbatsConfig {
            use_box_cox: Some(false),
            use_trend: Some(false),
            seasonal_periods: vec![7.0],
            ..Default::default()
        },
    )
    .expect("tbats fit");
    let bats = BatsModel::fit(
        &data,
        BatsConfig {
            use_box_cox: Some(false),
            use_trend: Some(false),
            seasonal_periods: vec![7],
            ..Default::default()
        },
    )
    .expect("bats fit");
    for bad in BAD_ALPHAS {
        assert_rejects(tbats.forecast_with_ci(3, bad), "alpha", bad, "tbats");
        assert_rejects(tbats.predict(3, bad), "alpha", bad, "tbats.predict");
        assert_rejects(bats.predict(3, bad), "alpha", bad, "bats.predict");
    }
    let (_, lo05, hi05) = bats.predict(3, 0.05).expect("0.05");
    let (_, lo10, hi10) = bats.predict(3, 0.10).expect("0.10");
    assert_ratio(hi05[0] - lo05[0], hi10[0] - lo10[0], "bats");
}

#[test]
fn enhanced_ar_forecast_with_intervals() {
    use crate::enhanced_arma::{EnhancedARModel, EstimationMethod, ForecastOptions};
    let data = series(60);
    let mut model = EnhancedARModel::<f64>::new(2).expect("new");
    model.fit(&data, EstimationMethod::YuleWalker).expect("fit");
    let opts = |level: f64| ForecastOptions {
        confidence_level: level,
        ..ForecastOptions::default()
    };
    let r95 = model
        .forecast_with_intervals(&data, 3, &opts(0.95))
        .expect("0.95");
    let r90 = model
        .forecast_with_intervals(&data, 3, &opts(0.90))
        .expect("0.90");
    let (lo95, hi95) = (r95.lower_bounds.expect("lo"), r95.upper_bounds.expect("hi"));
    let (lo90, hi90) = (r90.lower_bounds.expect("lo"), r90.upper_bounds.expect("hi"));
    assert_ratio(hi95[0] - lo95[0], hi90[0] - lo90[0], "enhanced_ar");
    for bad in BAD_CONFIDENCE_LEVELS {
        assert_rejects(
            model.forecast_with_intervals(&data, 3, &opts(bad)),
            "confidence_level",
            bad,
            "enhanced_ar",
        );
    }
}

#[test]
fn gesd_alpha() {
    use crate::anomaly::statistical::GESD;
    let mut data: Vec<f64> = (0..100).map(|i| (i as f64 * 0.7).sin()).collect();
    data[50] = 1000.0;
    let ok = GESD::new(3, 0.05).test(&data).expect("alpha 0.05");
    assert!(ok.n_outliers >= 1);
    for bad in BAD_ALPHAS {
        assert_rejects(GESD::new(3, bad).test(&data), "alpha", bad, "gesd");
    }
}

#[test]
fn parametric_var_levels() {
    use crate::financial::portfolio::risk::portfolio_var_parametric;
    use crate::financial::risk::metrics::parametric_var;
    // portfolio_var_parametric(value, mean, std, c, T=1) = value * std * Phi^-1(c) for mean = 0
    //   python3 -c "from mpmath import mp, mpf, erfinv; mp.dps = 50;
    //     print(mp.nstr(1000 * mpf('0.02') * mp.sqrt(2) * erfinv(2 * mpf('0.95') - 1), 20))"
    //   -> 32.897072539029444 (mpmath 1.3.0)
    let var = portfolio_var_parametric(1000.0_f64, 0.0, 0.02, 0.95, 1).expect("0.95");
    assert!(((var - 32.897072539029444) / 32.897072539029444).abs() < 1e-12);

    // parametric_var = -(mean + Phi^-1(1 - c) * std); for c = 0.95 and the data below
    let returns = Array1::from(vec![0.01, -0.02, 0.015, -0.01, 0.005]);
    let mean = 0.0_f64; // sum = 0
    let std = (returns.iter().map(|r: &f64| r * r).sum::<f64>() / 4.0).sqrt();
    let want = -(mean - 1.6448536269514722 * std);
    let got = parametric_var(&returns, 0.95_f64).expect("0.95");
    assert!(
        ((got - want) / want).abs() < 1e-12,
        "got {got}, want {want}"
    );

    for bad in BAD_CONFIDENCE_LEVELS {
        assert_rejects(
            portfolio_var_parametric(1000.0_f64, 0.0, 0.02, bad, 1),
            "confidence_level",
            bad,
            "portfolio_var_parametric",
        );
        assert_rejects(
            parametric_var(&returns, bad),
            "confidence_level",
            bad,
            "parametric_var",
        );
    }
}

#[test]
fn cross_correlation_confidence_level() {
    use crate::correlation::{CorrelationAnalyzer, CrossCorrelationConfig};
    let x = series(80);
    let y = x.mapv(|v| v * 0.5 + 1.0);
    let analyzer = CorrelationAnalyzer::new();
    let cfg = |level: f64| CrossCorrelationConfig {
        max_lag: 3,
        confidence_level: Some(level),
        ..CrossCorrelationConfig::default()
    };
    let r95 = analyzer
        .cross_correlation(&x, &y, &cfg(0.95))
        .expect("0.95");
    let r90 = analyzer
        .cross_correlation(&x, &y, &cfg(0.90))
        .expect("0.90");
    let (l95, u95) = (
        r95.confidence_lower.expect("l"),
        r95.confidence_upper.expect("u"),
    );
    let (l90, u90) = (
        r90.confidence_lower.expect("l"),
        r90.confidence_upper.expect("u"),
    );
    assert_ratio(u95[0] - l95[0], u90[0] - l90[0], "cross_correlation");
    for bad in BAD_CONFIDENCE_LEVELS {
        assert_rejects(
            analyzer.cross_correlation(&x, &y, &cfg(bad)),
            "confidence_level",
            bad,
            "cross_correlation",
        );
    }
}

// --------------------------------------------------------------------------------------------
// Bare-return entry points: NaN bounds, never a sentinel
// --------------------------------------------------------------------------------------------

#[test]
fn fitted_ets_prediction_intervals_nan_for_invalid_level() {
    use crate::neural_forecast::simple_api::{
        EtsErrorType, EtsModel, EtsSeasonalType, EtsTrendType,
    };
    let data: Vec<f64> = series(48).to_vec();
    let fitted = EtsModel::new(
        EtsErrorType::Additive,
        EtsTrendType::None,
        EtsSeasonalType::None,
        1,
    )
    .fit(&data)
    .expect("fit");
    let i95 = fitted.prediction_intervals(3, 0.95);
    let i90 = fitted.prediction_intervals(3, 0.90);
    assert_ratio(i95[0].1 - i95[0].0, i90[0].1 - i90[0].0, "FittedEts");
    for bad in BAD_CONFIDENCE_LEVELS {
        let got = fitted.prediction_intervals(3, bad);
        assert_eq!(got.len(), 3);
        for (lo, hi) in got {
            assert!(lo.is_nan() && hi.is_nan(), "level {bad}: ({lo}, {hi})");
        }
    }
}

#[test]
fn evt_return_level_ci_nan_for_invalid_level() {
    use crate::evt::{return_level_ci, GevDistribution};
    let gev = GevDistribution {
        mu: 0.0,
        sigma: 1.0,
        xi: 0.1,
    };
    let (lo95, est95, hi95) = return_level_ci(&gev, 50.0, 100, 0.95);
    let (lo90, _, hi90) = return_level_ci(&gev, 50.0, 100, 0.90);
    assert_ratio(hi95 - lo95, hi90 - lo90, "return_level_ci");
    for bad in BAD_CONFIDENCE_LEVELS {
        let (lo, est, hi) = return_level_ci(&gev, 50.0, 100, bad);
        assert!(lo.is_nan() && hi.is_nan(), "level {bad}: ({lo}, {hi})");
        assert_eq!(
            est, est95,
            "the point estimate does not depend on the level"
        );
    }
}

#[test]
fn causal_impact_confidence_level() {
    use crate::causality::CausalityTester;
    use scirs2_core::ndarray::Array2;
    let n = 50;
    let y = Array1::from_iter((0..n).map(|i| {
        let base = i as f64 + 0.5 * (i as f64 * 0.1).sin();
        if i < 30 {
            base
        } else {
            base + 10.0
        }
    }));
    let x = Array2::from_shape_vec((n, 1), (0..n).map(|i| (i * i % 7) as f64).collect())
        .expect("shape");
    let tester = CausalityTester::new();
    let r95 = tester
        .causal_impact_analysis(&y, &x, 30, 0.95)
        .expect("0.95");
    let r90 = tester
        .causal_impact_analysis(&y, &x, 30, 0.90)
        .expect("0.90");
    assert_ratio(
        r95.predicted_upper[0] - r95.predicted_lower[0],
        r90.predicted_upper[0] - r90.predicted_lower[0],
        "causal_impact",
    );
    for bad in BAD_CONFIDENCE_LEVELS {
        assert_rejects(
            tester.causal_impact_analysis(&y, &x, 30, bad),
            "confidence_level",
            bad,
            "causal_impact",
        );
    }
}
