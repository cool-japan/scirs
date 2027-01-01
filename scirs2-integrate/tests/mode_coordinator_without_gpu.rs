//! The coordinator on a machine without a GPU. These tests are outside the library because its unit
//! tests are compiled with `cfg(test)`, which once selected another GPU context than users get.

use scirs2_core::ndarray::{Array1, ArrayView1};
use scirs2_integrate::error::IntegrateResult;
use scirs2_integrate::mode_coordinator::{
    AdvancedModeConfig, AdvancedModeCoordinator, AdvancedModeResult, PerformanceTargets,
};

/// y' = -y + cos t with y(0) = y0: y = (cos t + sin t) / 2 + (y0 - 1/2) exp(-t)
#[test]
fn integration_with_every_configuration() {
    let n = 1500;
    let start = Array1::from_shape_fn(n, |i| i as f64 / n as f64);
    let exact = |t: f64| start.mapv(|y| (t.cos() + t.sin()) / 2.0 + (y - 0.5) * (-t).exp());
    let ode = |t: f64, y: &ArrayView1<f64>| -> IntegrateResult<Array1<f64>> {
        Ok(y.mapv(|y| t.cos() - y))
    };
    for mask in 0..32 {
        let on = |k: usize| mask >> k & 1 == 1;
        let config = AdvancedModeConfig {
            enable_gpu: on(0),
            enable_memory_optimization: on(1),
            enable_simd: on(2),
            enable_adaptive_optimization: on(3),
            enable_neural_rl: on(4),
            performance_targets: PerformanceTargets::default(),
        };
        let coordinator = AdvancedModeCoordinator::<f64>::new(config).expect("a coordinator");
        let error = |t: f64, found: AdvancedModeResult<f64>| {
            let differences = (&found.solution - &exact(t)).mapv(f64::abs);
            differences.sum() / n as f64
        };
        let y = start.view();
        let found = coordinator.advanced_rk4_integration(0.0, &y, 0.01, ode);
        assert!(error(0.01, found.expect("ok")) < 1e-11, "{mask}");
        for end in [2.0, -1.0] {
            let found = coordinator.advanced_adaptive_integration(0.0, &y, end, 1e-8, 1e-8, ode);
            assert!(error(end, found.expect("ok")) < 1e-7, "{mask}");
            let found = coordinator.neural_rl_adaptive_integration(0.0, &y, end, 1e-8, 1e-8, ode);
            assert!(error(end, found.expect("ok")) < 1e-7, "{mask}");
        }
    }
}
