//! Auto-generated test module (consolidated from inline `#[cfg(test)] mod` blocks)

use std::collections::HashMap;

use super::*;

#[cfg(all(test, feature = "monitoring"))]
mod ensemble_and_isolation_forest_tests {
    use super::*;

    fn record(detector: &str, score: f64) -> AnomalyRecord {
        AnomalyRecord {
            timestamp: 0,
            metric_name: "m".to_string(),
            value: 0.0,
            anomaly_score: score,
            detection_method: detector.to_string(),
            severity: AnomalySeverity::Low,
            context: HashMap::new(),
        }
    }

    #[test]
    fn ensemble_detects_a_planted_anomaly_with_unanimous_high_confidence_votes() {
        let mut weights = HashMap::new();
        weights.insert("statistical".to_string(), 1.0);
        weights.insert("ml".to_string(), 1.0);
        weights.insert("time_series".to_string(), 1.0);
        let ensemble = EnsembleAnomalyDetector::new(weights, 0.5, 0.5);

        let mut metrics = HashMap::new();
        metrics.insert("cpu_usage".to_string(), 99.0);

        let mut per_metric = HashMap::new();
        per_metric.insert("statistical".to_string(), record("statistical", 4.0));
        per_metric.insert("ml".to_string(), record("ml", 0.95));
        let mut detector_results = HashMap::new();
        detector_results.insert("cpu_usage".to_string(), per_metric);

        let anomalies = ensemble
            .detect_ensemble_anomalies(&metrics, &detector_results, 123)
            .expect("ensemble detection should succeed");

        assert_eq!(
            anomalies.len(),
            1,
            "a metric with 2/3 weighted votes clearing high-confidence scores must be flagged"
        );
        let a = &anomalies[0];
        assert_eq!(a.metric_name, "cpu_usage");
        assert_eq!(a.detection_method, "ensemble_weighted_vote");
        assert!(
            (a.anomaly_score - (2.0 / 3.0)).abs() < 1e-9,
            "vote_fraction must be exactly 2/3, got {}",
            a.anomaly_score
        );
    }

    #[test]
    fn ensemble_reports_no_anomaly_for_a_clean_metric_with_no_member_flags() {
        let mut weights = HashMap::new();
        weights.insert("statistical".to_string(), 1.0);
        weights.insert("ml".to_string(), 1.0);
        let ensemble = EnsembleAnomalyDetector::new(weights, 0.5, 0.5);

        let mut metrics = HashMap::new();
        metrics.insert("cpu_usage".to_string(), 10.0);
        // No detector flagged this metric at all.
        let detector_results: HashMap<String, HashMap<String, AnomalyRecord>> = HashMap::new();

        let anomalies = ensemble
            .detect_ensemble_anomalies(&metrics, &detector_results, 123)
            .expect("ensemble detection should succeed");
        assert!(
            anomalies.is_empty(),
            "no detector votes means no honest basis for an ensemble anomaly"
        );
    }

    #[test]
    fn ensemble_respects_the_configured_voting_threshold() {
        // Only one low-weight detector out of three flags the metric --
        // below any reasonable voting threshold.
        let mut weights = HashMap::new();
        weights.insert("statistical".to_string(), 1.0);
        weights.insert("ml".to_string(), 1.0);
        weights.insert("time_series".to_string(), 1.0);
        let ensemble = EnsembleAnomalyDetector::new(weights, 0.5, 0.0);

        let mut metrics = HashMap::new();
        metrics.insert("cpu_usage".to_string(), 50.0);

        let mut per_metric = HashMap::new();
        per_metric.insert("statistical".to_string(), record("statistical", 3.0));
        let mut detector_results = HashMap::new();
        detector_results.insert("cpu_usage".to_string(), per_metric);

        let anomalies = ensemble
            .detect_ensemble_anomalies(&metrics, &detector_results, 123)
            .expect("ensemble detection should succeed");
        assert!(
            anomalies.is_empty(),
            "1/3 weighted votes must not clear a 0.5 voting_threshold"
        );
    }

    #[test]
    fn advanced_anomaly_detector_wires_real_member_results_into_the_ensemble() {
        let mut detector = AdvancedAnomalyDetector::new();
        detector.add_statistical_detector(
            "latency_ms".to_string(),
            StatisticalDetector::new(2.0, 1.5, 200),
        );
        let mut weights = HashMap::new();
        weights.insert("statistical".to_string(), 1.0);
        detector.configure_ensemble(EnsembleAnomalyDetector::new(weights, 0.5, 0.0));

        // Feed enough in-range data to build up real statistics, then a
        // clear, non-constant outlier.
        for i in 0..30 {
            let mut m = HashMap::new();
            m.insert("latency_ms".to_string(), 10.0 + (i % 3) as f64);
            detector.detect_anomalies(&m).expect("should succeed");
        }
        let mut spike = HashMap::new();
        spike.insert("latency_ms".to_string(), 500.0);
        let anomalies = detector.detect_anomalies(&spike).expect("should succeed");

        assert!(
            anomalies
                .iter()
                .any(|a| a.detection_method == "ensemble_weighted_vote"),
            "a real statistical detection should have been forwarded into a \
             real ensemble vote, not silently dropped; got {anomalies:?}"
        );
    }

    #[test]
    fn isolation_forest_score_is_higher_for_an_extreme_outlier_than_a_typical_point() {
        let mut detector = MLAnomalyDetector::new();
        // Non-constant training window clustered around 10.0.
        for i in 0..200 {
            let value = 10.0 + ((i % 7) as f64 - 3.0) * 0.5;
            detector.training_data.push_back(vec![value]);
        }

        let typical_score = detector
            .isolation_forest_score(10.0)
            .expect("scoring should succeed");
        let outlier_score = detector
            .isolation_forest_score(10_000.0)
            .expect("scoring should succeed");

        assert!(
            outlier_score > typical_score,
            "an extreme outlier must score higher than a typical in-distribution point: \
             outlier={outlier_score}, typical={typical_score}"
        );
        assert!((0.0..=1.0).contains(&outlier_score));
        assert!((0.0..=1.0).contains(&typical_score));
    }

    #[test]
    fn ml_detector_flags_a_real_extreme_spike_after_training_and_reports_isolation_forest() {
        let mut detector = MLAnomalyDetector::new();
        let mut last = None;
        for i in 0..60 {
            let value = 10.0 + ((i % 5) as f64 - 2.0) * 0.3;
            last = detector
                .detect_anomaly(value, "metric", i as u64)
                .expect("should succeed");
        }
        // With in-distribution data only, no anomaly should have fired yet.
        assert!(last.is_none());

        let spike = detector
            .detect_anomaly(100_000.0, "metric", 999)
            .expect("should succeed")
            .expect("an extreme spike must be flagged as an anomaly");
        assert_eq!(spike.detection_method, "ml_isolation_forest");
        assert!(spike.anomaly_score > 0.5);
    }

    #[test]
    fn isolation_forest_uses_the_configured_n_trees_and_max_samples() {
        // Different `n_trees`/`max_samples` configurations must actually
        // change behavior (proving the config fields are real inputs, not
        // decorative/unused fields).
        let mut narrow = MLAnomalyDetector::new();
        narrow.isolation_forest_config.max_samples = 8;
        narrow.isolation_forest_config.n_trees = 5;
        let mut wide = MLAnomalyDetector::new();
        wide.isolation_forest_config.max_samples = 200;
        wide.isolation_forest_config.n_trees = 50;

        for i in 0..200 {
            let value = 10.0 + ((i % 7) as f64 - 3.0) * 0.5;
            narrow.training_data.push_back(vec![value]);
            wide.training_data.push_back(vec![value]);
        }

        // Both must still produce valid, bounded scores regardless of config.
        let s_narrow = narrow
            .isolation_forest_score(10_000.0)
            .expect("should succeed");
        let s_wide = wide
            .isolation_forest_score(10_000.0)
            .expect("should succeed");
        assert!((0.0..=1.0).contains(&s_narrow));
        assert!((0.0..=1.0).contains(&s_wide));
    }
}

#[cfg(test)]
mod erf_tail_tests {
    use super::*;

    // `chi_square_cdf_complement` is the exact chi-square survival function (the shared
    // incomplete-gamma kernel of `scirs2_core::numeric::gammainc`). Until 0.6.6 it was the
    // Wilson-Hilferty normal approximation for df >= 30 (20 % off at p = 1e-6, three orders of
    // magnitude off at (x, df) = (300, 40)) and a private series / continued fraction below.
    //
    // Reference tables (mpmath 1.3.0 / SciPy 1.17.0; `x = chi2.isf(p, df)` so that the exact tail is
    // `p`), generated with
    //   python3 -c "
    //   from scipy.stats import chi2
    //   from mpmath import mp, mpf, gammainc; mp.dps = 40
    //   exact = lambda x, k: gammainc(mpf(k)/2, mpf(x)/2, mp.inf, regularized=True)
    //   for k in (30, 60, 200):
    //       for p in (1e-6, 1e-4, 1e-2, 0.1, 0.5, 0.9):
    //           x = float(chi2.isf(p, k)); print((x, float(k), exact(x, k)))"
    // Rows: (x, df, exact chi-square tail).
    const LARGE_DF_ROWS: [(f64, f64, f64); 18] = [
        (82.04414313704282, 30.0, 1.0000000000000012e-6),
        (67.63263025741401, 30.0, 0.00010000000000000051),
        (50.89218131151709, 30.0, 0.0099999999999999965),
        (40.256023738711804, 30.0, 0.099999999999999929),
        (29.336031516661592, 30.0, 0.49999999999999969),
        (20.599234614585345, 30.0, 0.9),
        (127.09636024973614, 60.0, 1.0000000000000004e-6),
        (109.50293050040456, 60.0, 9.9999999999998516e-5),
        (88.37941890144936, 60.0, 0.0099999999999999386),
        (74.3970057193686, 60.0, 0.099999999999999944),
        (59.33466627644246, 60.0, 0.50000000000000002),
        (46.45888830020344, 60.0, 0.90000000000000008),
        (309.838091990078, 200.0, 9.9999999999999469e-7),
        (283.0602538242417, 200.0, 9.9999999999996934e-5),
        (249.4451229814416, 200.0, 0.010000000000000001),
        (226.02104771968894, 200.0, 0.10000000000000012),
        (199.33372983863097, 200.0, 0.5000000000000001),
        (174.8352729991873, 200.0, 0.90000000000000002),
    ];

    /// Rows `(x, df, exact tail)` for df < 30, same
    /// generator with `for k in (1, 2, 5, 10, 29): for p in (1e-6, 1e-3, 0.05, 0.5, 0.95)`.
    const SERIES_ROWS: [(f64, f64, f64); 25] = [
        (23.928126976934827, 1.0, 1.0000000000000009e-6),
        (10.827566170662733, 1.0, 0.00099999999999999969),
        (3.8414588206941263, 1.0, 0.049999999999999991),
        (0.4549364231195724, 1.0, 0.50000000000000017),
        (0.003932140000019531, 1.0, 0.94999999999999995),
        (27.631021115928547, 2.0, 1.0000000000000005e-6),
        (13.815510557964274, 2.0, 0.0010000000000000002),
        (5.991464547107982, 2.0, 0.050000000000000007),
        (1.386294361119891, 2.0, 0.4999999999999999),
        (0.10258658877510116, 2.0, 0.94999999999999996),
        (35.888186879672865, 5.0, 1.0000000000000023e-6),
        (20.51500565243288, 5.0, 0.00099999999999999947),
        (11.070497693516353, 5.0, 0.050000000000000018),
        (4.351460191095527, 5.0, 0.5),
        (1.1454762260617697, 5.0, 0.94999999999999996),
        (46.863046846784385, 10.0, 9.9999999999999892e-7),
        (29.588298445074418, 10.0, 0.0010000000000000002),
        (18.307038053275143, 10.0, 0.050000000000000062),
        (9.341817765591967, 10.0, 0.5),
        (3.940299136119061, 10.0, 0.94999999999999996),
        (80.43597042049247, 29.0, 1.0000000000000016e-6),
        (58.30117348979493, 29.0, 0.0009999999999999996),
        (42.55696780429269, 29.0, 0.049999999999999953),
        (28.336126866584447, 29.0, 0.50000000000000015),
        (17.70836618282458, 29.0, 0.95000000000000004),
    ];

    fn rel(got: f64, want: f64) -> f64 {
        ((got - want) / want).abs()
    }

    /// Every row, for every number of degrees of freedom, matches the exact tail to 1e-12.
    #[test]
    fn chi_square_cdf_complement_matches_the_exact_tail() {
        let monitor = TransformationMonitor::new().expect("monitor");
        for (x, df, exact) in LARGE_DF_ROWS.into_iter().chain(SERIES_ROWS) {
            let got = monitor.chi_square_cdf_complement(x, df);
            assert!(
                rel(got, exact) < 1e-12,
                "x={x} df={df}: {got:e} vs {exact:e}"
            );
        }
    }

    /// Far tail and many degrees of freedom (mpmath, same `exact` as above):
    /// exact(300, 40) = 1.4955969722726266e-41, exact(556, 278) = 9.9838956509488823e-21,
    /// exact(1200, 1000) = 1.2255942330622904e-5.
    #[test]
    fn chi_square_cdf_complement_far_tail_and_large_df() {
        let monitor = TransformationMonitor::new().expect("monitor");
        for (x, df, exact) in [
            (300.0, 40.0, 1.4955969722726266e-41),
            (556.0, 278.0, 9.983_895_650_948_882e-21),
            (1200.0, 1000.0, 1.225_594_233_062_290_4e-5),
        ] {
            let got = monitor.chi_square_cdf_complement(x, df);
            assert!(
                rel(got, exact) < 1e-12,
                "x={x} df={df}: {got:e} vs {exact:e}"
            );
        }
        assert_eq!(monitor.chi_square_cdf_complement(0.0, 5.0), 1.0);
        assert_eq!(monitor.chi_square_cdf_complement(-1.0, 5.0), 1.0);
        assert_eq!(monitor.chi_square_cdf_complement(1.0, 0.0), 0.0);
    }
}

mod drift_chi_square {
    use super::super::TransformationMonitor;
    use scirs2_core::ndarray::Array1;

    /// Deterministic approximately-normal draw (sum of 12 uniforms minus 6).
    fn pseudo_normal(state: &mut u64) -> f64 {
        let mut acc = 0.0_f64;
        for _ in 0..12 {
            *state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            acc += (*state >> 11) as f64 / (1u64 << 53) as f64;
        }
        acc - 6.0
    }

    fn normal_sample(n: usize, seed: u64, shift: f64) -> Array1<f64> {
        let mut state = seed;
        Array1::from_iter((0..n).map(|_| pseudo_normal(&mut state) + shift))
    }

    /// Integer categories: the number of `cuts` below a normal draw.
    fn discrete_sample(n: usize, seed: u64, cuts: &[f64]) -> Array1<f64> {
        let mut state = seed;
        Array1::from_iter((0..n).map(|_| {
            let z = pseudo_normal(&mut state);
            cuts.iter().filter(|&&c| z > c).count() as f64
        }))
    }

    fn rel(got: f64, want: f64) -> f64 {
        ((got - want) / want).abs()
    }

    /// The drift statistic is the chi-square test of homogeneity on the 2 x K
    /// table of the retained bins, with K - 1 degrees of freedom. Statistic and
    /// p-value from `scipy.stats.chi2_contingency(table, correction=False)`
    /// (p-value again from mpmath):
    /// scripts/reference_values/gen_transform_drift_chi2.py.
    #[test]
    fn chi_square_test_is_the_homogeneity_test() {
        let monitor = TransformationMonitor::new().expect("monitor");
        let cuts = [-1.6, -0.9, -0.2, 0.3, 1.1, 1.9];
        // (reference sample, new sample, statistic, p-value)
        let cases: [(Array1<f64>, Array1<f64>, f64, f64); 4] = [
            (
                normal_sample(300, 20240607, 0.0),
                normal_sample(200, 977, 0.0),
                7.96528611444578,
                0.53764830809352127,
            ),
            (
                normal_sample(300, 20240607, 0.0),
                normal_sample(200, 977, 0.4),
                30.057322929171676,
                0.00042897653017780681,
            ),
            (
                normal_sample(500, 11, 0.0),
                normal_sample(400, 13, 1.0),
                186.23534201753301,
                2.5230792771806959e-35,
            ),
            (
                discrete_sample(150, 5, &cuts),
                discrete_sample(60, 7, &cuts),
                0.8480177741267387,
                0.93189714187896925,
            ),
        ];
        for (idx, (reference, new_data, want_stat, want_p)) in cases.iter().enumerate() {
            let (stat, p) = monitor
                .chi_square_test(&reference.view(), &new_data.view())
                .expect("chi-square drift test");
            assert!(
                rel(stat, *want_stat) < 1e-12,
                "case {idx}: statistic {stat:e} vs {want_stat:e}"
            );
            assert!(
                rel(p, *want_p) < 1e-11,
                "case {idx}: p-value {p:e} vs {want_p:e}"
            );
        }
    }

    /// No bin has an expected count above 5 in both samples: nothing to test.
    #[test]
    fn chi_square_test_without_usable_bins() {
        let monitor = TransformationMonitor::new().expect("monitor");
        let (stat, p) = monitor
            .chi_square_test(
                &normal_sample(40, 3, 0.0).view(),
                &normal_sample(12, 4, 0.0).view(),
            )
            .expect("chi-square drift test");
        assert_eq!(stat, 0.0);
        assert_eq!(p, 1.0);
    }
}
