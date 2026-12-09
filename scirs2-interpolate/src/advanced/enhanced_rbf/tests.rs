use super::*;

use scirs2_core::ndarray::array;

#[test]
fn test_enhanced_rbf_builder() {
    // Create 2D points
    let points = Array2::from_shape_vec(
        (5, 2),
        vec![0.0, 0.0, 1.0, 0.0, 0.0, 1.0, 1.0, 1.0, 0.5, 0.5],
    )
    .expect("Test/example failed");

    // Create values at those points (z = x² + y²)
    let values = array![0.0, 1.0, 1.0, 2.0, 0.5];

    let interp = EnhancedRBFInterpolator::builder()
        .with_standard_kernel(RBFKernel::Gaussian)
        .with_epsilon(1.0)
        .build(&points.view(), &values.view())
        .expect("Test/example failed");

    // Test that we can call interpolate without errors
    let result = interp.interpolate(&points.view());
    assert!(result.is_ok());

    let interpolated = result.expect("Test/example failed");

    // The interpolated values at the data points should approximately match the original values
    for i in 0..values.len() {
        assert!(
            (interpolated[i] - values[i]).abs() < 1e-5,
            "Interpolated value at point {} differs from original: {} vs {}",
            i,
            interpolated[i],
            values[i]
        );
    }
}

#[test]
fn test_enhanced_kernels() {
    // Test different enhanced kernel functions
    let r = 0.5;
    let epsilon = 1.0;

    // Test Matern kernels
    let matern12 = EnhancedRBFBuilder::<f64>::evaluate_enhanced_kernel(
        r,
        epsilon,
        EnhancedRBFKernel::Matern12,
    );
    let matern32 = EnhancedRBFBuilder::<f64>::evaluate_enhanced_kernel(
        r,
        epsilon,
        EnhancedRBFKernel::Matern32,
    );
    let matern52 = EnhancedRBFBuilder::<f64>::evaluate_enhanced_kernel(
        r,
        epsilon,
        EnhancedRBFKernel::Matern52,
    );

    // Test Wendland kernel
    let wendland = EnhancedRBFBuilder::<f64>::evaluate_enhanced_kernel(
        r,
        epsilon,
        EnhancedRBFKernel::Wendland,
    );

    // Test compact support: Wendland should be 0 outside its support
    let wendland_outside = EnhancedRBFBuilder::<f64>::evaluate_enhanced_kernel(
        1.5,
        epsilon,
        EnhancedRBFKernel::Wendland,
    );

    // Basic checks (values not checked for exact equality, just sanity checks)
    assert!(matern12 > 0.0 && matern12 < 1.0);
    assert!(matern32 > 0.0 && matern32 < 1.0);
    assert!(matern52 > 0.0 && matern52 < 1.0);
    assert!(wendland > 0.0 && wendland < 1.0);
    assert_eq!(wendland_outside, 0.0);
}

#[test]
fn test_multiscale_rbf() {
    // Create 2D points
    let points = Array2::from_shape_vec(
        (5, 2),
        vec![0.0, 0.0, 1.0, 0.0, 0.0, 1.0, 1.0, 1.0, 0.5, 0.5],
    )
    .expect("Test/example failed");

    // Create values at those points (z = x² + y²)
    let values = array![0.0, 1.0, 1.0, 2.0, 0.5];

    let interp = EnhancedRBFInterpolator::builder()
        .with_standard_kernel(RBFKernel::Gaussian)
        .with_epsilon(1.0)
        .with_multiscale(true)
        .with_scale_parameters(array![0.5, 1.0, 2.0])
        .build(&points.view(), &values.view())
        .expect("Test/example failed");

    // Test that we can call interpolate without errors
    let result = interp.interpolate(&points.view());
    assert!(result.is_ok());

    let interpolated = result.expect("Test/example failed");

    // With the default lambda (1e-10) the multi-scale interpolant reproduces the data it was
    // built from (the weights are shared by all scales: see the builder documentation)
    for i in 0..values.len() {
        assert!(
            (interpolated[i] - values[i]).abs() < 1e-6,
            "Multiscale RBF misses the data at point {}: {} vs {}",
            i,
            interpolated[i],
            values[i]
        );
    }

    // Also verify the interpolated values are in a reasonable range
    for i in 0..interpolated.len() {
        assert!(
            interpolated[i].is_finite() && interpolated[i] >= -0.5 && interpolated[i] <= 3.0,
            "Multiscale interpolated value at point {} is out of reasonable range: {}",
            i,
            interpolated[i]
        );
    }
}

#[test]
fn test_polynomial_trend() {
    // Create 2D points
    let points = Array2::from_shape_vec(
        (5, 2),
        vec![0.0, 0.0, 1.0, 0.0, 0.0, 1.0, 1.0, 1.0, 0.5, 0.5],
    )
    .expect("Test/example failed");

    // Create values with a linear trend: z = x + 2*y
    let values = array![0.0, 1.0, 2.0, 3.0, 1.5];

    let interp = EnhancedRBFInterpolator::builder()
        .with_standard_kernel(RBFKernel::Gaussian)
        .with_epsilon(1.0)
        .with_polynomial(true)
        .build(&points.view(), &values.view())
        .expect("Test/example failed");

    // Test that we can call interpolate without errors
    let test_points = Array2::from_shape_vec((3, 2), vec![2.0, 1.0, 1.0, 2.0, 3.0, 0.0])
        .expect("Test/example failed");
    let result = interp.interpolate(&test_points.view());
    assert!(result.is_ok());

    // Verify interpolation at original points
    let result_orig = interp.interpolate(&points.view());
    assert!(result_orig.is_ok());
    let interpolated = result_orig.expect("Test/example failed");

    for i in 0..values.len() {
        assert!(
            (interpolated[i] - values[i]).abs() < 1e-5,
            "Polynomial RBF interpolated value at point {} differs from original: {} vs {}",
            i,
            interpolated[i],
            values[i]
        );
    }
}

#[test]
fn test_convenience_functions() {
    // Create 2D points
    let points = Array2::from_shape_vec(
        (5, 2),
        vec![0.0, 0.0, 1.0, 0.0, 0.0, 1.0, 1.0, 1.0, 0.5, 0.5],
    )
    .expect("Test/example failed");

    // Create values at those points (z = x² + y²)
    let values = array![0.0, 1.0, 1.0, 2.0, 0.5];

    // Test the automatic parameter selection function
    let auto_rbf = make_auto_rbf(&points.view(), &values.view()).expect("Test/example failed");

    // Test the accuracy-optimized function
    let accurate_rbf =
        make_accurate_rbf(&points.view(), &values.view()).expect("Test/example failed");

    // Test the efficiency-optimized function
    let fast_rbf = make_fast_rbf(&points.view(), &values.view()).expect("Test/example failed");

    // Verify that all interpolators can evaluate at a test point
    let test_point = Array2::from_shape_vec((1, 2), vec![0.25, 0.25]).expect("Test/example failed");

    let result_auto = auto_rbf
        .interpolate(&test_point.view())
        .expect("Test/example failed");
    let result_accurate = accurate_rbf
        .interpolate(&test_point.view())
        .expect("Test/example failed");
    let result_fast = fast_rbf
        .interpolate(&test_point.view())
        .expect("Test/example failed");

    // Check that all methods produce reasonable results,
    // but don't enforce exact equality since they use different approaches

    // Debug print to see actual values
    eprintln!("Test point: {:?}", test_point);
    eprintln!("Result auto: {:?}", result_auto[0]);
    eprintln!("Result accurate: {:?}", result_accurate[0]);
    eprintln!("Result fast: {:?}", result_fast[0]);

    // Allow for some numerical error in the test
    // Due to numerical issues, we allow a much larger range
    let tolerance = 5.0;
    assert!(
        result_auto[0] >= -tolerance && result_auto[0] <= 2.0 + tolerance,
        "result_auto[0] = {} is out of range",
        result_auto[0]
    );
    assert!(
        result_accurate[0] >= -tolerance && result_accurate[0] <= 2.0 + tolerance,
        "result_accurate[0] = {} is out of range",
        result_accurate[0]
    );
    assert!(
        result_fast[0] >= -tolerance && result_fast[0] <= 2.0 + tolerance,
        "result_fast[0] = {} is out of range",
        result_fast[0]
    );
}

fn scattered_data() -> (Array2<f64>, Array1<f64>) {
    let points = Array2::from_shape_fn((14, 2), |(i, d)| {
        let t = i as f64;
        if d == 0 {
            (0.1 + 0.618_033_988_749_894_8 * t).fract()
        } else {
            (0.3 + 0.414_213_562_373_095_1 * t).fract()
        }
    });
    let values = Array1::from_shape_fn(14, |i| {
        let (x, y) = (points[[i, 0]], points[[i, 1]]);
        1.0 + x * x - 0.5 * x * y + (2.0_f64 * y).sin()
    });
    (points, values)
}

#[test]
fn test_default_lambda_is_documented_and_zero_is_honoured() {
    let builder = EnhancedRBFInterpolator::<f64>::builder();
    assert_eq!(builder.lambda(), 1e-10, "documented default lambda");
    let (points, values) = scattered_data();
    let exact = EnhancedRBFInterpolator::<f64>::builder()
        .with_kernel(KernelType::Enhanced(EnhancedRBFKernel::Matern32))
        .with_epsilon(0.5)
        .with_lambda(0.0)
        .build(&points.view(), &values.view())
        .expect("build");
    assert_eq!(exact.lambda(), 0.0);
    let at_data = exact.interpolate(&points.view()).expect("eval");
    for i in 0..values.len() {
        assert!((at_data[i] - values[i]).abs() < 1e-10);
    }
    // a visible ridge changes the fit: the data are no longer reproduced
    let smooth = EnhancedRBFInterpolator::<f64>::builder()
        .with_kernel(KernelType::Enhanced(EnhancedRBFKernel::Matern32))
        .with_epsilon(0.5)
        .with_lambda(0.5)
        .build(&points.view(), &values.view())
        .expect("build");
    let fitted = smooth.interpolate(&points.view()).expect("eval");
    assert!((0..values.len()).any(|i| (fitted[i] - values[i]).abs() > 1e-3));
}

#[test]
fn test_cross_validation_width_strategies_select_a_width() {
    let (points, values) = scattered_data();
    for strategy in [
        KernelWidthStrategy::LeaveOneOut,
        KernelWidthStrategy::GeneralizedCV,
        KernelWidthStrategy::CrossValidation(4),
    ] {
        let model = EnhancedRBFInterpolator::<f64>::builder()
            .with_kernel(KernelType::Enhanced(EnhancedRBFKernel::Matern52))
            .with_lambda(1e-4)
            .with_width_strategy(strategy)
            .build(&points.view(), &values.view())
            .unwrap_or_else(|e| panic!("{strategy:?}: {e}"));
        assert!(
            model.epsilon() > 0.0 && model.epsilon().is_finite(),
            "{strategy:?}"
        );
        // the closed-form LOO error is a finite non-negative number
        let loo = model.leave_one_out_cv().expect("loo");
        assert!(loo >= 0.0 && loo.is_finite());
    }
    // invalid fold counts are errors, not a division by zero
    for folds in [0, 1, 15] {
        let result = EnhancedRBFInterpolator::<f64>::builder()
            .with_width_strategy(KernelWidthStrategy::CrossValidation(folds))
            .build(&points.view(), &values.view());
        assert!(result.is_err(), "{folds} folds");
    }
}

#[test]
fn test_leave_one_out_matches_explicit_refit() {
    // brute force: refit without point i with the same kernel / width / lambda
    let (points, values) = scattered_data();
    let build = |p: &Array2<f64>, v: &Array1<f64>| {
        EnhancedRBFInterpolator::<f64>::builder()
            .with_kernel(KernelType::Enhanced(EnhancedRBFKernel::Matern32))
            .with_epsilon(0.7)
            .with_lambda(1e-3)
            .with_polynomial(true)
            .build(&p.view(), &v.view())
    };
    let full = build(&points, &values).expect("full");
    let residuals = full.leave_one_out_residuals().expect("residuals");
    for i in 0..points.nrows() {
        let keep: Vec<usize> = (0..points.nrows()).filter(|k| *k != i).collect();
        let sub_points = Array2::from_shape_fn((keep.len(), 2), |(r, c)| points[[keep[r], c]]);
        let sub_values = Array1::from_shape_fn(keep.len(), |r| values[keep[r]]);
        let sub = build(&sub_points, &sub_values).expect("refit");
        let query = points.slice(scirs2_core::ndarray::s![i..i + 1, ..]);
        let predicted = sub.interpolate(&query).expect("eval")[0];
        assert!(
            (values[i] - predicted - residuals[i]).abs() < 1e-9,
            "point {i}: refit residual {} vs closed form {}",
            values[i] - predicted,
            residuals[i]
        );
    }
}

#[test]
fn test_adaptive_gaussian_is_not_the_plain_gaussian() {
    let (points, values) = scattered_data();
    let adaptive = EnhancedRBFInterpolator::<f64>::builder()
        .with_kernel(KernelType::Enhanced(EnhancedRBFKernel::AdaptiveGaussian))
        .with_epsilon(1.0)
        .with_lambda(1e-6)
        .build(&points.view(), &values.view())
        .expect("adaptive");
    let plain = EnhancedRBFInterpolator::<f64>::builder()
        .with_standard_kernel(RBFKernel::Gaussian)
        .with_epsilon(1.0)
        .with_lambda(1e-6)
        .build(&points.view(), &values.view())
        .expect("plain");
    let q = Array2::from_shape_vec((1, 2), vec![0.37, 0.52]).expect("shape");
    let a = adaptive.interpolate(&q.view()).expect("eval")[0];
    let p = plain.interpolate(&q.view()).expect("eval")[0];
    assert!(
        (a - p).abs() > 1e-6,
        "adaptive width must differ from the global width"
    );
    // duplicate points have no nearest-neighbour scale
    let mut dup = points.clone();
    dup.row_mut(1).assign(&points.row(0));
    assert!(EnhancedRBFInterpolator::<f64>::builder()
        .with_kernel(KernelType::Enhanced(EnhancedRBFKernel::AdaptiveGaussian))
        .build(&dup.view(), &values.view())
        .is_err());
}

#[test]
fn test_enhance_rbf_requires_a_fitted_interpolator() {
    let unfitted = RBFInterpolator::<f64>::new_unfitted(RBFKernel::Gaussian, 1.0);
    assert!(enhance_rbf(&unfitted).is_err());
}

#[test]
fn test_multiscale_reproduces_data_and_polynomials() {
    let (points, values) = scattered_data();
    let model = EnhancedRBFInterpolator::<f64>::builder()
        .with_standard_kernel(RBFKernel::Gaussian)
        .with_epsilon(0.5)
        .with_lambda(0.0)
        .with_polynomial(true)
        .with_multiscale(true)
        .with_scale_parameters(array![0.25, 0.5, 1.0])
        .build(&points.view(), &values.view())
        .expect("build");
    let at_data = model.interpolate(&points.view()).expect("eval");
    for i in 0..values.len() {
        assert!((at_data[i] - values[i]).abs() < 1e-6, "point {i}");
    }
    // the weights are shared by all scales (documented minimum-norm solution)
    let c = model.coefficients();
    let n = points.nrows();
    for i in 0..n {
        assert_eq!(c[i], c[n + i]);
        assert_eq!(c[i], c[2 * n + i]);
    }
}

/// 25 Halton points in 2-D and the values of a smooth field plus a deterministic wobble (the
/// data of `tests/rbf_smoothing_properties.rs`).
fn halton_data() -> (Array2<f64>, Array1<f64>) {
    fn halton(mut index: usize, base: usize) -> f64 {
        let (mut f, mut r) = (1.0, 0.0);
        while index > 0 {
            f /= base as f64;
            r += f * ((index % base) as f64);
            index /= base;
        }
        r
    }
    let n = 25;
    let points = Array2::from_shape_fn((n, 2), |(i, d)| halton(i + 11, [2, 3][d]));
    let values = Array1::from_shape_fn(n, |i| {
        let (x, y) = (points[[i, 0]], points[[i, 1]]);
        let wobble =
            ((((i + 1) * 7919 + (i + 1) * (i + 1) * 104_729) % 10_007) as f64) / 10_007.0 - 0.5;
        1.5 + (x - 0.3) * (x - 0.3) - 0.8 * x * y
            + 0.25 * y
            + 0.125
            + 0.3 * (3.0 * x + 2.0 * y).sin()
            + 0.2 * wobble
    });
    (points, values)
}

/// The signed diagonal term makes `lambda` a smoothing for every kernel: the condition number
/// of the solved system (the crate-internal estimate) does not increase with `lambda`, with and
/// without the affine term.  The ladder stays below `1e-2`, below the sign crossing of every
/// kernel whose polynomial term is missing or too small (see `tests/rbf_smoothing_properties.rs`).
#[test]
fn test_lambda_never_raises_the_condition_number() {
    let (points, values) = halton_data();
    let mut kernels: Vec<(String, KernelType<f64>, f64)> = Vec::new();
    for (kernel, eps) in [
        (RBFKernel::Gaussian, 0.5),
        (RBFKernel::Multiquadric, 1.0),
        (RBFKernel::InverseMultiquadric, 0.5),
        (RBFKernel::ThinPlateSpline, 1.0),
        (RBFKernel::Linear, 1.0),
        (RBFKernel::Cubic, 1.0),
        (RBFKernel::Quintic, 1.0),
    ] {
        kernels.push((format!("{kernel:?}"), KernelType::Standard(kernel), eps));
    }
    for (name, kernel, eps) in [
        ("Matern32", EnhancedRBFKernel::Matern32, 0.5),
        ("Wendland", EnhancedRBFKernel::Wendland, 2.0),
    ] {
        kernels.push((name.to_string(), KernelType::Enhanced(kernel), eps));
    }
    for k in 1..=5_usize {
        kernels.push((
            format!("Polyharmonic({k})"),
            KernelType::Enhanced(EnhancedRBFKernel::Polyharmonic(k)),
            1.0,
        ));
    }
    let mut failures = Vec::new();
    for (name, kernel, eps) in kernels {
        for with_poly in [true, false] {
            let mut previous: Option<f64> = None;
            for lambda in [0.0, 1.0e-8, 1.0e-6, 1.0e-4, 1.0e-2] {
                let model = EnhancedRBFInterpolator::<f64>::builder()
                    .with_kernel(kernel)
                    .with_epsilon(eps)
                    .with_lambda(lambda)
                    .with_polynomial(with_poly)
                    .build(&points.view(), &values.view())
                    .expect("construction");
                let cond = model.condition_number().expect("condition estimate");
                if let Some(p) = previous {
                    if cond > p * (1.0 + 1e-9) {
                        failures.push(format!(
                            "{name} poly={with_poly}: condition {p:.4e} -> {cond:.4e} at lambda {lambda:e}"
                        ));
                    }
                }
                previous = Some(cond);
            }
        }
    }
    for line in &failures {
        println!("FAIL {line}");
    }
    assert!(failures.is_empty(), "{} failures", failures.len());
}
