//! The nine Hyndman-Fan quantiles against `numpy.quantile`
//! (`tests/data/quantile_numpy.json`; `SCIRS2_QUANTILE_TABLE` may name a larger
//! table in the same format).

use scirs2_core::ndarray::{array, Array1};
use scirs2_stats::{percentile, quantile, QuantileInterpolation};
use serde_json::Value;

const METHODS: [(&str, QuantileInterpolation); 9] = [
    ("inverted_cdf", QuantileInterpolation::InvertedCdf),
    (
        "averaged_inverted_cdf",
        QuantileInterpolation::AveragedInvertedCdf,
    ),
    (
        "closest_observation",
        QuantileInterpolation::ClosestObservation,
    ),
    (
        "interpolated_inverted_cdf",
        QuantileInterpolation::InterpolatedInvertedCdf,
    ),
    ("hazen", QuantileInterpolation::Hazen),
    ("weibull", QuantileInterpolation::Weibull),
    ("linear", QuantileInterpolation::Linear),
    ("median_unbiased", QuantileInterpolation::MedianUnbiased),
    ("normal_unbiased", QuantileInterpolation::NormalUnbiased),
];

fn floats(v: &Value) -> Vec<f64> {
    let values = v.as_array().expect("array").iter();
    values.map(|v| v.as_f64().expect("number")).collect()
}

#[test]
fn all_nine_methods_match_numpy() {
    let path = std::env::var("SCIRS2_QUANTILE_TABLE").unwrap_or_else(|_| {
        concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/tests/data/quantile_numpy.json"
        )
        .to_string()
    });
    let text = std::fs::read_to_string(path).expect("reference table");
    let table: Value = serde_json::from_str(&text).expect("JSON");
    let probabilities = floats(&table["p"]);
    for case in table["cases"].as_array().expect("cases") {
        let n = case["n"].as_u64().expect("n");
        // Unsorted on purpose
        let x: Array1<f64> = (1..=n).rev().map(|i| (i * i) as f64 - 3.0).collect();
        let (_, method) = *METHODS
            .iter()
            .find(|(name, _)| Some(*name) == case["method"].as_str())
            .expect("method");
        for (&p, want) in probabilities.iter().zip(floats(&case["want"])) {
            let got = quantile(&x.view(), p, method).expect("quantile");
            assert!(
                (got - want).abs() <= 1e-12 * (1.0 + want.abs()),
                "n={n} p={p} {method:?}: {got} instead of {want}"
            );
        }
    }
}

#[test]
fn invalid_probabilities_and_special_data() {
    let x = array![3.0, 1.0, 2.0];
    let unbounded = array![f64::NEG_INFINITY, 1.0, f64::INFINITY, f64::INFINITY];
    let with_nan = array![1.0, f64::NAN, 2.0];
    for (_, method) in METHODS {
        for p in [f64::NAN, -1e-9, 1.0 + 1e-9, f64::INFINITY] {
            assert!(quantile(&x.view(), p, method).is_err(), "{method:?} {p}");
            assert!(percentile(&x.view(), 100.0 * p, method).is_err());
        }
        assert!(quantile(&with_nan.view(), 0.5, method)
            .expect("nan")
            .is_nan());
        let lowest = quantile(&unbounded.view(), 0.0, method).expect("lowest");
        let highest = quantile(&unbounded.view(), 1.0, method).expect("highest");
        assert_eq!((lowest, highest), (f64::NEG_INFINITY, f64::INFINITY));
        // f32 positions are computed in f32
        let single = array![1.0f32, 2.0, 3.0, 4.0];
        let got = quantile(&single.view(), 0.5, method).expect("f32");
        assert!((1.99..=2.51).contains(&got), "{method:?}: {got}");
    }
}
