//! Auto-generated module
//!
//! 🤖 Generated with [SplitRS](https://github.com/cool-japan/splitrs)

#[cfg(test)]
mod tests {
    use super::super::functions::{
        advanced_enhanced_real_time_identification, advanced_enhanced_system_identification,
    };
    use super::super::types::{
        AdvancedAdvancedMethod, AdvancedEnhancedSysIdConfig, AdvancedEnhancedSysIdResult,
        PerformanceMonitor, RealTimeConfig, RealTimeTracker,
    };
    use scirs2_core::ndarray::Array1;
    use std::f64::consts::PI;

    #[test]
    fn test_advanced_enhanced_system_identification() {
        let n = 200;
        let input: Array1<f64> =
            Array1::linspace(0.0, 10.0, n).mapv(|t| (2.0 * PI * 0.1 * t).sin());
        let mut output = Array1::zeros(n);
        for i in 1..n {
            output[i] = 0.8 * output[i - 1] + 0.5 * input[i - 1];
        }
        let config = AdvancedEnhancedSysIdConfig::default();
        let result = advanced_enhanced_system_identification(&input, &output, &config);
        assert!(result.is_ok());
        let id_result = result.expect("Operation failed");
        assert!(id_result.model_ensemble.models.len() > 0);
        assert!(
            id_result
                .performance_metrics
                .computational_metrics
                .total_time_ms
                > 0.0
        );
    }
    #[test]
    fn test_real_time_tracker() {
        let mut tracker = RealTimeTracker::default();
        let config = RealTimeConfig::default();
        let update = advanced_enhanced_real_time_identification(1.0, 0.8, &mut tracker, &config);
        assert!(update.is_ok());
        let param_update = update.expect("Operation failed");
        assert_eq!(
            param_update.new_parameters.len(),
            tracker.current_parameters.len()
        );
    }
    #[test]
    fn test_performance_monitor() {
        let mut monitor = PerformanceMonitor::new();
        monitor.record_method_time(AdvancedAdvancedMethod::DeepNeuralNetwork, 100.0);
        let metrics = monitor.finalize(150.0, 20.0, 3.0);
        // Nothing here uses SIMD instructions
        assert_eq!(metrics.computational_metrics.simd_acceleration_factor, 1.0);
        assert_eq!(
            metrics.computational_metrics.parameter_estimation_time,
            100.0
        );
        assert_eq!(metrics.computational_metrics.total_time_ms, 150.0);
    }

    fn noise(n: usize, mut state: u64) -> Array1<f64> {
        Array1::from_shape_fn(n, |_| {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            state as f64 / u64::MAX as f64 - 0.5
        })
    }

    /// `y = 1.2 y1 - 0.5 y2 + 0.7 u1 + 0.3 u2 + size e`, plus a level
    fn planted(n: usize, size: f64, level: f64) -> (Array1<f64>, Array1<f64>) {
        let (u, e) = (noise(n, 12345), noise(n, 999));
        let mut y = Array1::zeros(n);
        for t in 0..n {
            let at = |x: &Array1<f64>, k: usize| if t >= k { x[t - k] } else { 0.0 };
            let clean = 1.2 * at(&y, 1) - 0.5 * at(&y, 2) + 0.7 * at(&u, 1) + 0.3 * at(&u, 2);
            y[t] = clean + size * e[t];
        }
        (u, y.mapv(|y| y + level))
    }

    fn run(method: AdvancedAdvancedMethod, size: f64) -> AdvancedEnhancedSysIdResult {
        let (u, y) = planted(800, size, 5.0);
        let config = AdvancedEnhancedSysIdConfig {
            methods: vec![method],
            ..AdvancedEnhancedSysIdConfig::default()
        };
        advanced_enhanced_system_identification(&u, &y, &config).expect("identification")
    }

    #[test]
    fn planted_system_is_found_by_each_method() {
        // Impulse response of the planted system
        let mut h = vec![0.0, 0.7, 1.2 * 0.7 + 0.3];
        for t in 3..30 {
            h.push(1.2 * h[t - 1] - 0.5 * h[t - 2]);
        }
        for (method, clean, noisy) in [
            (AdvancedAdvancedMethod::BayesianIdentification, 1e-6, 0.04),
            (AdvancedAdvancedMethod::SINDY, 1e-6, 0.04),
            (AdvancedAdvancedMethod::GaussianProcess, 1e-3, 0.12),
        ] {
            for (size, bound) in [(0.0, clean), (0.3, noisy)] {
                let result = run(method, size);
                let mut pulse = Array1::zeros(30);
                pulse[0] = 1.0;
                let found =
                    crate::sysid_enhanced::core::simulate_model(&result.base_result.model, &pulse)
                        .expect("simulation");
                for (t, (found, h)) in found.iter().zip(&h).enumerate() {
                    assert!(
                        (found - h).abs() < bound,
                        "{method:?} {size} {t}: {found} {h}"
                    );
                }
                let prediction = &result.model_ensemble.ensemble_prediction;
                assert_eq!(prediction.len(), 800);
                assert!((prediction.sum() / 800.0 - 5.0).abs() < 0.1);
            }
        }
    }

    #[test]
    fn intervals_have_their_level() {
        let (_, y) = planted(800, 0.3, 5.0);
        let result = run(AdvancedAdvancedMethod::BayesianIdentification, 0.3);
        let intervals = &result.uncertainty_analysis.prediction_intervals;
        let inside = (0..800)
            .filter(|&t| intervals[[t, 0]] <= y[t] && y[t] <= intervals[[t, 1]])
            .count();
        // Uniform noise stays within 1.96 standard deviations
        assert!(inside >= 760, "{inside}");
        let width = intervals[[100, 1]] - intervals[[100, 0]];
        assert!(
            (width / (2.0 * 1.96 * 0.0075_f64.sqrt()) - 1.0).abs() < 0.05,
            "{width}"
        );
        for (posterior, planted) in result
            .uncertainty_analysis
            .posterior_distributions
            .iter()
            .zip([-1.2, 0.5, 0.7, 0.3])
        {
            let (level, low, high) = posterior.confidence_intervals[2];
            assert!(
                level == 0.99 && low < planted && planted < high,
                "{posterior:?}"
            );
        }
    }

    #[test]
    fn methods_without_implementation_are_refused() {
        let (u, y) = planted(100, 0.0, 0.0);
        for method in [
            AdvancedAdvancedMethod::DeepNeuralNetwork,
            AdvancedAdvancedMethod::PhysicsInformedNN,
            AdvancedAdvancedMethod::ReinforcementLearning,
            AdvancedAdvancedMethod::MultiFidelity,
            AdvancedAdvancedMethod::EvolutionaryOptimization,
        ] {
            let config = AdvancedEnhancedSysIdConfig {
                methods: vec![method],
                ..AdvancedEnhancedSysIdConfig::default()
            };
            assert!(advanced_enhanced_system_identification(&u, &y, &config).is_err());
        }
    }

    #[test]
    fn tracker_follows_a_change() {
        let (u, e) = (noise(1200, 12345), noise(1200, 999));
        let mut tracker = RealTimeTracker::with_parameters(3);
        let config = RealTimeConfig::default();
        let (mut y, mut changes) = (0.0, Vec::new());
        for t in 0..1200 {
            let gain = if t < 600 { 0.7 } else { -2.0 };
            y = 0.8 * y + 0.01 * e[t] + if t > 0 { gain * u[t - 1] } else { 0.0 };
            let update = advanced_enhanced_real_time_identification(u[t], y, &mut tracker, &config)
                .expect("update");
            if update.change_detected {
                changes.push(t);
            }
            if t == 599 || t == 1199 {
                for (found, planted) in update.new_parameters.iter().zip([-0.8, 0.0, gain]) {
                    assert!((found - planted).abs() < 0.01, "{}", update.new_parameters);
                }
            }
        }
        assert!((600..603).contains(&changes[0]), "{changes:?}");
        assert!((tracker.tracking_performance.stability_margin - 0.2).abs() < 0.01);
    }
}
