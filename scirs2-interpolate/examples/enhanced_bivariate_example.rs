//! Bivariate splines: `RectBivariateSpline` (grid data, interpolation and smoothing),
//! `SmoothBivariateSpline` (scattered data, automatic knots), `LSQBivariateSpline` (scattered
//! data, given knots), derivatives, partial-derivative splines, integrals and evaluation
//! outside the bounding box.
//!
//! Every fallible call propagates its error; the fit status of the scattered-data
//! splines is printed (SciPy reports the non-normal cases with a warning).

use scirs2_core::ndarray::{array, Array1, Array2};
use scirs2_interpolate::error::InterpolateResult;
use scirs2_interpolate::{
    BivariateInterpolator, LSQBivariateSpline, RectBivariateSpline, SmoothBivariateSplineBuilder,
};

/// f(x, y) = sin(pi x) cos(pi y)
fn test_function(x: f64, y: f64) -> f64 {
    let pi = std::f64::consts::PI;
    (pi * x).sin() * (pi * y).cos()
}

fn generate_grid_data(nx: usize, ny: usize) -> (Array1<f64>, Array1<f64>, Array2<f64>) {
    let x = Array1::linspace(0.0, 1.0, nx);
    let y = Array1::linspace(0.0, 1.0, ny);
    let z = Array2::from_shape_fn((nx, ny), |(i, j)| test_function(x[i], y[j]));
    (x, y, z)
}

/// The `index`-th element of the van der Corput sequence in base `base` (Halton points).
fn halton(mut index: usize, base: usize) -> f64 {
    let (mut f, mut r) = (1.0, 0.0);
    while index > 0 {
        f /= base as f64;
        r += f * (index % base) as f64;
        index /= base;
    }
    r
}

/// Deterministic scattered points on the unit square with values of `test_function` plus a
/// deterministic perturbation of amplitude `noise`.
fn generate_scattered_data(m: usize, noise: f64) -> (Array1<f64>, Array1<f64>, Array1<f64>) {
    let x = Array1::from_shape_fn(m, |i| halton(i + 1, 2));
    let y = Array1::from_shape_fn(m, |i| halton(i + 1, 3));
    let z = Array1::from_shape_fn(m, |i| {
        test_function(x[i], y[i]) + noise * (12.9898 * (i + 1) as f64).sin()
    });
    (x, y, z)
}

fn compute_mse(predicted: &Array2<f64>, actual: &Array2<f64>) -> f64 {
    let n = predicted.len() as f64;
    predicted
        .iter()
        .zip(actual.iter())
        .map(|(p, a)| (p - a) * (p - a))
        .sum::<f64>()
        / n
}

fn truth_on_grid(xs: &Array1<f64>, ys: &Array1<f64>) -> Array2<f64> {
    Array2::from_shape_fn((xs.len(), ys.len()), |(i, j)| test_function(xs[i], ys[j]))
}

fn main() -> InterpolateResult<()> {
    println!("Enhanced Bivariate Spline Interpolation Example");
    println!("=============================================\n");
    rect_bivariate_example()?;
    smooth_bivariate_example()?;
    lsq_bivariate_example()?;
    bivariate_calculus_example()?;
    Ok(())
}

fn rect_bivariate_example() -> InterpolateResult<()> {
    println!("1. RectBivariateSpline with Different Degrees (s = 0: interpolation)");
    println!("-------------------------------------------------------------------");
    let (x, y, z) = generate_grid_data(10, 10);
    println!("Grid data: {} x {} points", x.len(), y.len());

    let x_test = Array1::linspace(0.0, 1.0, 20);
    let y_test = Array1::linspace(0.0, 1.0, 20);
    let z_true = truth_on_grid(&x_test, &y_test);
    println!(
        "\nMean squared error on a 20 x 20 grid, and the value at (0.3, 0.2) (true {:.6}):",
        test_function(0.3, 0.2)
    );
    for k in [1usize, 2, 3, 5] {
        let spline = RectBivariateSpline::new(&x.view(), &y.view(), &z.view(), None, k, k, None)?;
        let values = spline.evaluate(&x_test.view(), &y_test.view(), true)?;
        let centre = spline.ev(&array![0.3].view(), &array![0.2].view(), 0, 0)?[0];
        let (tx, ty) = spline.get_knots();
        println!(
            "  kx = ky = {k}: MSE {:.3e}, s(0.3, 0.2) = {centre:.6}, {} x {} knots, residual {:?}",
            compute_mse(&values, &z_true),
            tx.len(),
            ty.len(),
            spline.get_residual()
        );
    }

    // Smoothing on the grid: knots are added until the residual reaches s
    println!("\nSmoothing on the grid (kx = ky = 3):");
    for s in [1e-2, 1e-4, 1e-6] {
        let spline =
            RectBivariateSpline::new(&x.view(), &y.view(), &z.view(), None, 3, 3, Some(s))?;
        let (tx, ty) = spline.get_knots();
        println!(
            "  s = {s:.0e}: residual {:.4e}, {} x {} knots",
            spline.get_residual().unwrap_or(f64::NAN),
            tx.len(),
            ty.len()
        );
    }
    println!();
    Ok(())
}

fn smooth_bivariate_example() -> InterpolateResult<()> {
    println!("2. SmoothBivariateSpline with Different Smoothing Parameters");
    println!("-------------------------------------------------------");
    let m = 200;
    let noise = 0.02;
    let (x, y, z) = generate_scattered_data(m, noise);
    println!("{m} scattered points (Halton) with a perturbation of amplitude {noise}");
    // the expected sum of squared perturbations is about m * noise^2 / 2
    println!("m * noise^2 / 2 = {:.3}", m as f64 * noise * noise / 2.0);

    let (xv, yv, zv) = (x.view(), y.view(), z.view());
    let x_test = Array1::linspace(0.0, 1.0, 20);
    let y_test = Array1::linspace(0.0, 1.0, 20);
    let z_true = truth_on_grid(&x_test, &y_test);
    let mut best: Option<(f64, f64)> = None;
    for s in [0.0, 0.01, 0.04, 0.2, 1.0] {
        let spline = SmoothBivariateSplineBuilder::new(&xv, &yv, &zv)
            .with_degrees(3, 3)
            .with_smoothing(s)
            .build()?;
        let values = spline.evaluate(&x_test.view(), &y_test.view(), true)?;
        let mse = compute_mse(&values, &z_true);
        let (tx, ty) = spline.get_knots();
        println!(
            "  s = {s:5}: residual {:.4e}, {} x {} knots, status {:?}{}, MSE against the true function {mse:.3e}",
            spline.get_residual().unwrap_or(f64::NAN),
            tx.len(),
            ty.len(),
            spline.status(),
            if spline.status().is_warning() { " (SciPy warns)" } else { "" },
        );
        if best.is_none_or(|(_, b)| mse < b) {
            best = Some((s, mse));
        }
    }
    if let Some((s, mse)) = best {
        println!("Smallest error against the true function: s = {s} (MSE {mse:.3e})");
    }
    println!();
    Ok(())
}

fn lsq_bivariate_example() -> InterpolateResult<()> {
    println!("3. LSQBivariateSpline with Given Interior Knots");
    println!("-----------------------------------------------");
    let (x, y, z) = generate_scattered_data(200, 0.02);
    let tx = array![0.25, 0.5, 0.75];
    let ty = array![0.33, 0.66];
    let spline = LSQBivariateSpline::new(
        &x.view(),
        &y.view(),
        &z.view(),
        &tx.view(),
        &ty.view(),
        None,
        Some([0.0, 1.0, 0.0, 1.0]),
        3,
        3,
        None,
    )?;
    let x_test = Array1::linspace(0.0, 1.0, 20);
    let y_test = Array1::linspace(0.0, 1.0, 20);
    let values = spline.evaluate(&x_test.view(), &y_test.view(), true)?;
    println!(
        "  residual {:.4e}, status {:?}, MSE against the true function {:.3e}",
        spline.get_residual().unwrap_or(f64::NAN),
        spline.status(),
        compute_mse(&values, &truth_on_grid(&x_test, &y_test))
    );
    println!();
    Ok(())
}

fn bivariate_calculus_example() -> InterpolateResult<()> {
    println!("4. Bivariate Spline Derivatives and Integration");
    println!("--------------------------------------------");
    let (x, y, z) = generate_grid_data(15, 15);
    let spline = RectBivariateSpline::new(&x.view(), &y.view(), &z.view(), None, 3, 3, None)?;

    let (px, py) = (0.3, 0.2);
    let test_x = array![px];
    let test_y = array![py];
    let val = spline.ev(&test_x.view(), &test_y.view(), 0, 0)?[0];
    let dx = spline.ev(&test_x.view(), &test_y.view(), 1, 0)?[0];
    let dy = spline.ev(&test_x.view(), &test_y.view(), 0, 1)?[0];
    let dxy = spline.ev(&test_x.view(), &test_y.view(), 1, 1)?[0];

    let pi = std::f64::consts::PI;
    println!("\nValues and derivatives at ({px}, {py}):");
    println!(
        "  f:                  {val:.6} (true: {:.6})",
        test_function(px, py)
    );
    println!(
        "  df/dx:              {dx:.6} (true: {:.6})",
        pi * (pi * px).cos() * (pi * py).cos()
    );
    println!(
        "  df/dy:              {dy:.6} (true: {:.6})",
        -pi * (pi * px).sin() * (pi * py).sin()
    );
    println!(
        "  d2f/dxdy:           {dxy:.6} (true: {:.6})",
        -pi * pi * (pi * px).cos() * (pi * py).sin()
    );

    // the partial-derivative spline gives the same value
    let d11 = spline.partial_derivative(1, 1)?;
    println!(
        "  partial_derivative(1, 1) at the same point: {:.6} (degrees {:?})",
        d11.ev(&test_x.view(), &test_y.view(), 0, 0)?[0],
        d11.degrees()
    );

    let integral_full = spline.integral(0.0, 1.0, 0.0, 1.0)?;
    let quadrants = [
        spline.integral(0.0, 0.5, 0.0, 0.5)?,
        spline.integral(0.5, 1.0, 0.0, 0.5)?,
        spline.integral(0.0, 0.5, 0.5, 1.0)?,
        spline.integral(0.5, 1.0, 0.5, 1.0)?,
    ];
    // the true integral over [0, 1/2] x [0, 1/2] is (1/pi) * (1/pi) = 1/pi^2
    println!("\nDefinite integrals:");
    println!("  over [0,1] x [0,1]:     {integral_full:.6e} (true: 0)");
    println!(
        "  over [0,0.5] x [0,0.5]: {:.6} (true: {:.6})",
        quadrants[0],
        1.0 / (pi * pi)
    );
    let sum: f64 = quadrants.iter().sum();
    println!(
        "  sum of the quadrants - full integral: {:.3e}",
        sum - integral_full
    );
    println!(
        "  over [-1, 2] x [0, 1] (clipped to the box): {:.6e}",
        spline.integral(-1.0, 2.0, 0.0, 1.0)?
    );

    // outside the bounding box the spline takes the value at the nearest boundary point
    let outside = spline.ev(&array![0.3, 0.3].view(), &array![1.7, 1.0].view(), 0, 0)?;
    println!(
        "\nOutside the box: s(0.3, 1.7) = {:.6} = s(0.3, 1.0) = {:.6}",
        outside[0], outside[1]
    );
    println!();
    Ok(())
}
