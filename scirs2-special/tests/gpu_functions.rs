//! Functions of arrays with the permission to use a GPU, against the functions of one number
#![cfg(feature = "gpu")]

use scirs2_core::ndarray::Array1;
use scirs2_special::gpu_dispatch::{
    batch_bessel_j0, batch_erf, batch_erfc, batch_erfinv, batch_gamma, batch_lgamma,
    GpuDispatchConfig,
};
use scirs2_special::gpu_ops::{digamma_gpu, erf_gpu, gamma_gpu, j0_gpu, log_gamma_gpu};
use scirs2_special::{digamma, erf, erfc, erfinv, gamma, gammaln, j0};

fn grid(first: f64, last: f64) -> Array1<f64> {
    Array1::linspace(first, last, 5000)
}

#[test]
fn double_precision_is_kept() {
    let x = grid(0.05, 20.0);
    let mut y = Array1::zeros(x.len());
    let check = |name: &str, f: fn(f64) -> f64, y: &Array1<f64>| {
        for (x, y) in x.iter().zip(y) {
            let expected = f(*x);
            assert!(
                (y - expected).abs() <= 1e-12 * (1.0 + expected.abs()),
                "{name}({x}): {y}"
            );
        }
    };
    gamma_gpu(&x.view(), &mut y.view_mut()).expect("gamma");
    check("gamma", gamma, &y);
    j0_gpu(&x.view(), &mut y.view_mut()).expect("j0");
    check("j0", j0, &y);
    erf_gpu(&x.view(), &mut y.view_mut()).expect("erf");
    check("erf", erf, &y);
    digamma_gpu(&x.view(), &mut y.view_mut()).expect("digamma");
    check("digamma", digamma, &y);
    log_gamma_gpu(&x.view(), &mut y.view_mut()).expect("log_gamma");
    check("log_gamma", gammaln, &y);
}

#[test]
fn gamma_of_single_precision() {
    let x = grid(0.05, 20.0).mapv(|x| x as f32);
    let mut y = Array1::zeros(x.len());
    gamma_gpu(&x.view(), &mut y.view_mut()).expect("gamma");
    for (x, y) in x.iter().zip(&y) {
        let expected = gamma(f64::from(*x));
        let error = (f64::from(*y) - expected).abs() / expected;
        assert!(error < 2e-5, "gamma({x}): {y} instead of {expected}");
    }
}

#[test]
fn batches() {
    let config = GpuDispatchConfig {
        allow_gpu: true,
        ..GpuDispatchConfig::default()
    };
    type Batch = fn(&[f64], &GpuDispatchConfig) -> Vec<f64>;
    type Case = (&'static str, Batch, fn(f64) -> f64, f64, f64);
    let functions: [Case; 6] = [
        ("gamma", batch_gamma, gamma, 0.05, 20.0),
        ("erf", batch_erf, erf, -4.0, 4.0),
        ("erfc", batch_erfc, erfc, -4.0, 4.0),
        ("erfinv", batch_erfinv, erfinv, -0.99, 0.99),
        ("j0", batch_bessel_j0, j0, -30.0, 30.0),
        ("lgamma", batch_lgamma, gammaln, 0.05, 50.0),
    ];
    for (name, batch, f, first, last) in functions {
        let x = grid(first, last);
        let y = batch(&x.to_vec(), &config);
        for (x, y) in x.iter().zip(&y) {
            let expected = f(*x);
            let error = (y - expected).abs() / (1.0 + expected.abs());
            assert!(error < 2e-5, "{name}({x}): {y} instead of {expected}");
        }
    }
}
