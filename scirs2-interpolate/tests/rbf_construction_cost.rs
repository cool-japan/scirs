//! Cost class of dense RBF construction above 128 unknowns: one O(n^3) factorization with a
//! small constant plus O(n^2) extras (the condition number comes from a lower-bound search on
//! the LU factors that solve the system, never from an SVD or a second factorization; up to
//! 128 unknowns it is exact, from `n` solves).
//!
//! The doc test of `gpu_accelerated` fits 1,000 points with a linear kernel: before an earlier
//! fix its construction took 220 s (three LU-equivalent passes over bounds-checked 2-D indexing,
//! an `n x n` slice-view per kernel evaluation).
//!
//! The cost claim is pinned deterministically, by counting operations: the library counts, per
//! thread, the O(n^3) passes (LU factorizations, explicit inverses) and the O(n^2) passes
//! (triangular solves) it performs (`numerical_stability_modules::dense::pass_counts`).  A
//! construction must perform exactly one cubic pass and a bounded number of quadratic passes
//! (the refinement and the estimator of the condition number use at most a few dozen).  The
//! wall-clock comparison with one reference factorization (`construction < 2.5 x LU`) is only
//! asserted when the environment variable `SCIRS2_TIMING_TESTS` is set; otherwise the timings
//! are printed.

use scirs2_core::ndarray::{Array1, Array2, Axis};
use scirs2_interpolate::numerical_stability_modules::dense::{pass_counts, LuFactorization};
use scirs2_interpolate::{RBFInterpolator, RBFKernel, RbfKernel, ScatteredRbf};
use std::time::Instant;

fn line(n: usize) -> (Array2<f64>, Array1<f64>) {
    let x = Array1::<f64>::linspace(0.0, 10.0, n);
    let y = x.mapv(|v| v.sin() + 0.1 * (5.0 * v).cos());
    (x.insert_axis(Axis(1)), y)
}

/// Upper bound of the O(n^2) passes of one construction above 128 unknowns: the first solve,
/// at most 3 refinement solves, and the lower-bound search for the inverse norm (four starting
/// vectors with at most 5 iterations of two solves each, one solve that picks the third start
/// and three power steps of two solves for the fourth: 47).  Up to 128 unknowns the norm is
/// computed from all `n` columns instead.
const MAX_QUADRATIC_PASSES: usize = 56;

#[test]
fn construction_is_one_cubic_pass() {
    let n = 300;
    let (points, values) = line(n);

    let before = pass_counts();
    let model = RBFInterpolator::new(&points.view(), &values.view(), RBFKernel::Linear, 1.0)
        .expect("construction");
    let after = pass_counts();
    let cubic = after.0 - before.0;
    let quadratic = after.1 - before.1;
    println!("RBFInterpolator, n = {n}: {cubic} cubic pass(es), {quadratic} quadratic pass(es)");
    assert_eq!(
        cubic, 1,
        "one LU factorization and nothing else of cubic cost"
    );
    assert!(
        quadratic <= MAX_QUADRATIC_PASSES,
        "{quadratic} O(n^2) passes"
    );
    assert!(model.condition_report().is_some());

    // ScatteredRbf (power-of-two scaled saddle-point system, condition returned with the fit)
    let before = pass_counts();
    let scattered = ScatteredRbf::new(&points, &values, RbfKernel::ThinPlateSpline, None)
        .expect("scattered construction");
    let after = pass_counts();
    let cubic = after.0 - before.0;
    let quadratic = after.1 - before.1;
    println!("ScatteredRbf, n = {n}: {cubic} cubic pass(es), {quadratic} quadratic pass(es)");
    assert_eq!(
        cubic, 1,
        "one LU factorization and nothing else of cubic cost"
    );
    assert!(
        quadratic <= MAX_QUADRATIC_PASSES,
        "{quadratic} O(n^2) passes"
    );
    assert!(scattered.condition_number().is_finite());
}

/// The wall-clock form of the cost claim; run (and asserted) only with `SCIRS2_TIMING_TESTS`
/// set, otherwise it prints a note and returns.
#[test]
fn construction_of_1000_points_costs_one_lu_in_time() {
    if std::env::var_os("SCIRS2_TIMING_TESTS").is_none() {
        println!("skipped: set SCIRS2_TIMING_TESTS to measure and assert the timing ratio");
        return;
    }
    let n = 1000;
    let (points, values) = line(n);

    let matrix = Array2::from_shape_fn((n, n), |(i, j)| (points[[i, 0]] - points[[j, 0]]).abs());
    let start = Instant::now();
    let lu = LuFactorization::factor(&matrix.view()).expect("reference factorization");
    let lu_seconds = start.elapsed().as_secs_f64();
    assert_eq!(lu.dim(), n);

    let start = Instant::now();
    let model = RBFInterpolator::new(&points.view(), &values.view(), RBFKernel::Linear, 1.0)
        .expect("construction");
    let build = start.elapsed().as_secs_f64();
    let report = model.condition_report().expect("condition report");
    println!(
        "LU of the 1000 x 1000 matrix: {lu_seconds:.2} s; construction: {build:.2} s \
         (ratio {:.2}), condition {:.3e}",
        build / lu_seconds,
        report.condition_number
    );

    let (qpoints, _) = line(10_000);
    let start = Instant::now();
    let out = model.interpolate(&qpoints.view()).expect("evaluation");
    let eval = start.elapsed().as_secs_f64();
    println!(
        "evaluation at 10000 points: {eval:.2} s ({} values)",
        out.len()
    );

    assert!(
        build < 2.5 * lu_seconds,
        "construction took {build:.1} s, more than 2.5 LU factorizations ({lu_seconds:.1} s each)"
    );
}
