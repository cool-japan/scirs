//! The examples that `scirs2_core::api_reference` prints for this crate, as
//! running code.
//!
//! The catalog stores its examples as text, which the compiler never sees:
//! its three interpolation entries described functions and signatures that
//! did not exist.  Each test below is the body of one catalog example; when
//! an API here changes, change the catalog entry
//! (`scirs2-core/src/api_reference/catalog.rs`) together with its test.

use scirs2_core::api_reference::{by_crate, ApiEntry};
use scirs2_core::ndarray::array;

fn entry(function_name: &str) -> &'static ApiEntry {
    by_crate("scirs2-interpolate")
        .into_iter()
        .find(|e| e.function_name == function_name)
        .unwrap_or_else(|| panic!("the catalog has no entry for {function_name}"))
}

/// Every line of `code` (comments and blank lines aside) appears in the
/// catalog example, so the two cannot drift apart unnoticed.
fn assert_matches_catalog(function_name: &str, code: &str) {
    let example = entry(function_name).example;
    let normalize =
        |text: &str| -> String { text.split_whitespace().collect::<Vec<_>>().join(" ") };
    let example = normalize(example);
    for line in code.lines() {
        let line = line.trim();
        if line.is_empty() || line.starts_with("//") {
            continue;
        }
        assert!(
            example.contains(&normalize(line)),
            "catalog example of {function_name} lacks the line `{line}`"
        );
    }
}

#[test]
fn interp1d_scipy_example() {
    use scirs2_interpolate::interp1d_scipy;

    let x = array![0.0_f64, 1.0, 2.0, 3.0, 4.0];
    let y = array![0.0_f64, 1.0, 4.0, 9.0, 16.0]; // y = x^2
    let f = interp1d_scipy(&x.view(), &y.view(), "cubic", true, None).expect("valid data");
    // a cubic spline reproduces a parabola
    let values = f(&array![2.5_f64].view()).expect("inside the data range");
    assert!((values[0] - 6.25).abs() < 1e-12);

    assert_matches_catalog(
        "interp1d_scipy",
        r#"
        use scirs2_interpolate::interp1d_scipy;
        let x = array![0.0_f64, 1.0, 2.0, 3.0, 4.0];
        let f = interp1d_scipy(&x.view(), &y.view(), "cubic", true, None).expect("valid data");
        let values = f(&array![2.5_f64].view()).expect("inside the data range");
        assert!((values[0] - 6.25).abs() < 1e-12);
        "#,
    );
    assert!(entry("interp1d_scipy")
        .signature
        .contains("kind: &str, bounds_error: bool"));
}

#[test]
fn griddata_example() {
    use scirs2_interpolate::griddata::{griddata, GriddataMethod};

    let points = array![[0.0_f64, 0.0], [1.0, 0.0], [0.0, 1.0], [1.0, 1.0]];
    let values = array![0.0_f64, 1.0, 1.0, 2.0]; // z = x + y
    let xi = array![[0.5_f64, 0.5]];
    let z = griddata(
        &points.view(),
        &values.view(),
        &xi.view(),
        GriddataMethod::Linear,
        None,
        None,
    )
    .expect("valid data");
    assert!((z[0] - 1.0).abs() < 1e-12);

    assert_matches_catalog(
        "griddata",
        r#"
        use scirs2_interpolate::griddata::{griddata, GriddataMethod};
        let points = array![[0.0_f64, 0.0], [1.0, 0.0], [0.0, 1.0], [1.0, 1.0]];
        let values = array![0.0_f64, 1.0, 1.0, 2.0]; // z = x + y
        let xi = array![[0.5_f64, 0.5]];
        let z = griddata(&points.view(), &values.view(), &xi.view(), GriddataMethod::Linear, None, None)
        assert!((z[0] - 1.0).abs() < 1e-12);
        "#,
    );
    assert!(entry("griddata")
        .signature
        .contains("method: GriddataMethod, fill_value: Option<F>"));
}

#[test]
fn rbf_interpolator_example() {
    use scirs2_interpolate::{RBFInterpolator, RBFKernel};

    let points = array![
        [0.0_f64, 0.0],
        [1.0, 0.0],
        [0.0, 1.0],
        [1.0, 1.0],
        [0.5, 0.5]
    ];
    let values = array![0.0_f64, 1.0, 1.0, 2.0, 0.5];
    let rbf = RBFInterpolator::new(&points.view(), &values.view(), RBFKernel::Gaussian, 1.0)
        .expect("distinct points");
    // the interpolant passes through the data
    let at_data = rbf.interpolate(&points.view()).expect("same dimension");
    assert!((at_data[4] - 0.5).abs() < 1e-10);

    assert_matches_catalog(
        "RBFInterpolator",
        r#"
        use scirs2_interpolate::{RBFInterpolator, RBFKernel};
        let points = array![[0.0_f64, 0.0], [1.0, 0.0], [0.0, 1.0], [1.0, 1.0], [0.5, 0.5]];
        let values = array![0.0_f64, 1.0, 1.0, 2.0, 0.5];
        let rbf = RBFInterpolator::new(&points.view(), &values.view(), RBFKernel::Gaussian, 1.0)
        let at_data = rbf.interpolate(&points.view()).expect("same dimension");
        assert!((at_data[4] - 0.5).abs() < 1e-10);
        "#,
    );
}

/// Every interpolation entry of the catalog names something this test file
/// exercises.
#[test]
fn every_interpolation_entry_is_covered() {
    let mut names: Vec<&str> = by_crate("scirs2-interpolate")
        .into_iter()
        .map(|e| e.function_name)
        .collect();
    names.sort_unstable();
    assert_eq!(names, ["RBFInterpolator", "griddata", "interp1d_scipy"]);
}
