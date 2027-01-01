use scirs2_core::ndarray::array;
use scirs2_core::ndarray::ArrayView1;
use scirs2_integrate::ode::{solve_ivp, ODEMethod, ODEOptions, ODEResult};

#[test]
#[allow(dead_code)]
fn test_lsoda_basic() {
    // Simple decay problem
    let result = solve_ivp(
        |_, y| array![-y[0]],
        [0.0, 2.0],
        array![1.0],
        Some(ODEOptions {
            method: ODEMethod::LSODA,
            rtol: 1e-4,
            atol: 1e-6,
            h0: Some(0.1),        // Larger initial step size for stability
            min_step: Some(1e-4), // Reasonable minimum
            max_steps: 2000,      // More steps to reach the end
            ..Default::default()
        }),
    );

    // LSODA should now work for this basic problem
    assert!(
        result.is_ok(),
        "Basic LSODA test failed: {:?}",
        result.err()
    );

    let result = result.expect("Operation failed");

    assert!(result.success, "{:?}", result.message);
    assert_eq!(result.t.last(), Some(&2.0));

    // Check accuracy - should be close to exp(-2)
    let exact = (-2.0f64).exp();
    let computed = result.y.last().expect("Operation failed")[0];
    let relative_error = (computed - exact).abs() / exact;
    println!("Computed: {computed}, Exact: {exact}, Relative error: {relative_error}");
    assert!(relative_error < 1e-3, "Error too large: {relative_error}");
}

#[test]
#[allow(dead_code)]
fn test_lsoda_with_stiffness_change() {
    // Test problem that changes from non-stiff to stiff
    // Van der Pol oscillator with moderate mu (too large causes issues)
    let mu = 10.0;

    let van_der_pol = move |_t: f64, y: scirs2_core::ndarray::ArrayView1<f64>| {
        array![y[1], mu * (1.0 - y[0].powi(2)) * y[1] - y[0]]
    };

    // Use a shorter time span and more careful parameters for the test
    let result = solve_ivp(
        van_der_pol,
        [0.0, 10.0],
        array![2.0, 0.0],
        Some(ODEOptions {
            method: ODEMethod::LSODA,
            rtol: 1e-3,
            atol: 1e-5,
            max_steps: 3000,
            h0: Some(0.1),          // Larger initial step
            min_step: Some(0.0001), // Small enough to work but not too small
            ..Default::default()
        }),
    );

    // The test should now pass with our improved implementation
    assert!(result.is_ok(), "LSODA failed: {:?}", result.err());

    let result = result.expect("Operation failed");

    assert!(result.success, "{:?}", result.message);
    assert!(switches_to_stiff(&result) > 0, "{:?}", result.message);

    // From SciPy's Radau method with rtol = 1e-12
    let y = result.y.last().expect("Operation failed");
    assert!((y[0] + 1.971206957).abs() < 2e-2, "{y}");
    assert!((y[1] - 0.068173232).abs() < 2e-2, "{y}");
}

fn switches_to_stiff(result: &ODEResult<f64>) -> usize {
    result
        .message
        .as_deref()
        .and_then(|message| message.strip_prefix("Method switches: "))
        .and_then(|rest| rest.split_once(" (non-stiff to stiff)"))
        .and_then(|(number, _)| number.parse().ok())
        .expect("the message tells the number of switches")
}

#[test]
#[allow(dead_code)]
fn test_lsoda_method_switching() {
    // This test will verify that LSODA switches methods appropriately
    // The test passes a problem with known stiffness characteristics

    // Problem that starts non-stiff and becomes stiff
    let varying_stiffness = |t: f64, y: scirs2_core::ndarray::ArrayView1<f64>| {
        // Create increasing stiffness, but not too extreme
        let stiffness = 1.0 + t * t * 100.0;
        array![-stiffness * y[0]]
    };

    let result = solve_ivp(
        varying_stiffness,
        [0.0, 10.0],
        array![1.0],
        Some(ODEOptions {
            method: ODEMethod::LSODA,
            rtol: 1e-4,
            atol: 1e-6,
            max_steps: 2000,
            h0: Some(0.1),          // Start with larger step
            min_step: Some(0.0001), // Reasonable minimum step
            ..Default::default()
        }),
    );

    // The test should now pass with our improved implementation
    assert!(
        result.is_ok(),
        "LSODA varying stiffness test failed: {:?}",
        result.err()
    );

    let result = result.expect("Operation failed");

    assert!(result.success, "{:?}", result.message);
    assert!(switches_to_stiff(&result) > 0, "{:?}", result.message);

    // The exact value is exp(-10 - 1e5 / 3).
    let final_value = result.y.last().expect("Operation failed")[0];
    println!("Final value at t=10: {final_value}");
    assert!(
        final_value.abs() < 1e-5,
        "Final value should be close to zero, got {final_value}"
    );
}
