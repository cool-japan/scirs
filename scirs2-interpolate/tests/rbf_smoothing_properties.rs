//! Table-free properties of the smoothing / nugget / lambda parameter of every radial-basis-
//! function interpolator of `scirs2-interpolate`.
//!
//! The diagonal term of the system `[[K + s lambda I, P], [P^T, 0]]` carries the sign `s = -1`
//! for the kernels whose NEGATIVE is conditionally positive definite (linear, multiquadric,
//! quintic, polyharmonic of order k with k mod 4 in {0, 1}) and `s = +1` otherwise; only then
//! is `lambda > 0` a smoothing.  Consequences that hold for any data, checked here for every
//! kernel of every type (data: closed-form field plus a deterministic wobble, no random
//! numbers, no reference tables):
//!
//! * at `lambda = 0` the data are reproduced (to rounding);
//! * the data residual `|| f(x_i) - y_i ||_2` is non-decreasing in `lambda` (each eigen-
//!   component of the residual is `lambda / (mu + lambda)` with `mu > 0` on the subspace
//!   orthogonal to the polynomials, which is monotone; the max-norm is not guaranteed to be and
//!   is only measured and printed);
//! * the condition number of the solved system (reported by the types that have an accessor)
//!   does not increase with `lambda`;
//! * for `lambda -> infinity` the fit tends to the least-squares polynomial of the polynomial
//!   degree of the type (or to zero without a polynomial term).
//!
//! Without a polynomial term (and for the enhanced interpolator when its affine term is below
//! the order of conditional positive definiteness of the kernel: quintic, polyharmonic 4 / 5)
//! the kernel matrix has eigenvalues of the "wrong" sign on the complement of the polynomials;
//! the signed ridge then crosses zero at `lambda` equal to their magnitude and the system is
//! singular there.  The monotone ranges below stay well below that crossing (`safe_max`, each
//! value computed with NumPy from the eigenvalues of the kernel matrix projected onto the
//! complement of the polynomials and divided by ten).

use scirs2_core::ndarray::{Array1, Array2};
use scirs2_interpolate::advanced::thinplate::ThinPlateSpline;
use scirs2_interpolate::polyharmonic::PolyharmonicSpline;
use scirs2_interpolate::{
    EnhancedRBFInterpolator, EnhancedRBFKernel, KernelType, RBFInterpolator, RBFKernel, RbfKernel,
    ScatteredRbf,
};

// ------------------------------------------------------------------------------------- data

fn halton(mut index: usize, base: usize) -> f64 {
    let mut f = 1.0;
    let mut r = 0.0;
    while index > 0 {
        f /= base as f64;
        r += f * ((index % base) as f64);
        index /= base;
    }
    r
}

fn wobble(i: usize) -> f64 {
    ((i * 7919 + i * i * 104_729) % 10_007) as f64 / 10_007.0 - 0.5
}

fn field(x: f64, y: f64) -> f64 {
    let z = 0.5;
    1.5 + (x - 0.3) * (x - 0.3) - 0.8 * x * y
        + 0.5 * y * z
        + 0.25 * z
        + 0.3 * (3.0 * x + 2.0 * y).sin()
}

/// A noisy data set: `n` Halton points in `dim` dimensions (offset `offset`) and the values of
/// the field plus `0.2 * wobble`.
struct Data {
    points: Array2<f64>,
    values: Array1<f64>,
    queries: Array2<f64>,
}

fn make_data(dim: usize, n: usize, offset: usize) -> Data {
    let primes = [2, 3];
    let build = |count: usize, shift: usize| {
        Array2::from_shape_fn((count, dim), |(i, d)| halton(i + 1 + shift, primes[d]))
    };
    let points = build(n, offset);
    let values = Array1::from_shape_fn(n, |i| {
        let x = points[[i, 0]];
        let y = if dim > 1 { points[[i, 1]] } else { 0.25 };
        field(x, y) + 0.2 * wobble(i + 1)
    });
    let queries = build(12, 1000 + offset);
    Data {
        points,
        values,
        queries,
    }
}

fn rows(a: &Array2<f64>) -> Vec<Vec<f64>> {
    a.rows().into_iter().map(|r| r.to_vec()).collect()
}

/// Exponent vectors of the monomials of total degree <= `degree` in `dim` variables.
fn monomial_exponents(dim: usize, degree: usize) -> Vec<Vec<usize>> {
    fn rec(dim: usize, left: usize, prefix: &mut Vec<usize>, out: &mut Vec<Vec<usize>>) {
        if prefix.len() == dim {
            out.push(prefix.clone());
            return;
        }
        for e in 0..=left {
            prefix.push(e);
            rec(dim, left - e, prefix, out);
            prefix.pop();
        }
    }
    let mut out = Vec::new();
    rec(dim, degree, &mut Vec::new(), &mut out);
    out
}

/// Least-squares polynomial of total degree `degree` through `(points, values)`, evaluated at
/// `queries`: modified Gram-Schmidt with re-orthogonalization on the monomials of the
/// coordinates mapped to `[-1, 1]` (so that the basis is well conditioned).
fn least_squares_polynomial(data: &Data, degree: usize) -> Vec<f64> {
    let dim = data.points.ncols();
    let exps = monomial_exponents(dim, degree);
    let basis = |p: &[f64]| -> Vec<f64> {
        exps.iter()
            .map(|e| {
                e.iter()
                    .zip(p.iter())
                    .map(|(&k, &x)| (2.0 * x - 1.0).powi(k as i32))
                    .product()
            })
            .collect()
    };
    let n = data.points.nrows();
    let m = exps.len();
    let a: Vec<Vec<f64>> = (0..m)
        .map(|j| {
            (0..n)
                .map(|i| basis(&data.points.row(i).to_vec())[j])
                .collect()
        })
        .collect(); // columns
    let mut q: Vec<Vec<f64>> = Vec::new();
    let mut r = vec![vec![0.0_f64; m]; m];
    for j in 0..m {
        let mut v = a[j].clone();
        for _pass in 0..2 {
            for (k, qk) in q.iter().enumerate() {
                let dot: f64 = qk.iter().zip(v.iter()).map(|(x, y)| x * y).sum();
                r[k][j] += dot;
                for (vi, qi) in v.iter_mut().zip(qk.iter()) {
                    *vi -= dot * qi;
                }
            }
        }
        let norm = v.iter().map(|x| x * x).sum::<f64>().sqrt();
        assert!(norm > 0.0, "rank-deficient polynomial basis");
        r[j][j] = norm;
        for vi in v.iter_mut() {
            *vi /= norm;
        }
        q.push(v);
    }
    let qty: Vec<f64> = q
        .iter()
        .map(|qk| qk.iter().zip(data.values.iter()).map(|(x, y)| x * y).sum())
        .collect();
    let mut d = vec![0.0_f64; m];
    for j in (0..m).rev() {
        let mut s = qty[j];
        for k in (j + 1)..m {
            s -= r[j][k] * d[k];
        }
        d[j] = s / r[j][j];
    }
    (0..data.queries.nrows())
        .map(|i| {
            let b = basis(&data.queries.row(i).to_vec());
            b.iter().zip(d.iter()).map(|(x, y)| x * y).sum()
        })
        .collect()
}

// ----------------------------------------------------------------------------------- specs

/// What a fit at one smoothing value delivers.
struct Fit {
    at_data: Vec<f64>,
    at_queries: Vec<f64>,
    /// condition number of the solved system, where the type reports one
    cond: Option<f64>,
}

type Fitter = Box<dyn Fn(f64) -> Result<Fit, String>>;

struct Spec {
    name: String,
    data: Data,
    fit: Fitter,
    /// total degree of the polynomial term (`None`: no polynomial term)
    poly_degree: Option<usize>,
    /// the largest smoothing the monotone checks use (below the sign-crossing of the signed
    /// ridge, see the module documentation); `f64::INFINITY` when the system is a
    /// conditionally positive definite one for every `lambda > 0`
    safe_max: f64,
    /// `max |phi(r_ij)|` of the kernel as written on the data of this spec (the scale of the
    /// entries of `K`, against which `lambda` is measured in the condition-number check)
    kernel_scale: f64,
}

/// `max_ij |phi(|x_i - x_j|)|`.
fn kernel_scale_of(points: &Array2<f64>, phi: impl Fn(f64) -> f64) -> f64 {
    let n = points.nrows();
    let mut best = 0.0_f64;
    for i in 0..n {
        for j in 0..n {
            let r = points
                .row(i)
                .iter()
                .zip(points.row(j).iter())
                .map(|(a, b)| (a - b) * (a - b))
                .sum::<f64>()
                .sqrt();
            best = best.max(phi(r).abs());
        }
    }
    best
}

fn phi_tps(r: f64) -> f64 {
    if r == 0.0 {
        0.0
    } else {
        r * r * r.ln()
    }
}

fn phi_polyharmonic(order: usize, r: f64) -> f64 {
    if r == 0.0 {
        0.0
    } else if order.is_multiple_of(2) {
        r.powi(order as i32) * r.ln()
    } else {
        r.powi(order as i32)
    }
}

fn phi_standard(kernel: RBFKernel, eps: f64, r: f64) -> f64 {
    match kernel {
        RBFKernel::Gaussian => (-r * r / (eps * eps)).exp(),
        RBFKernel::Multiquadric => (r * r + eps * eps).sqrt(),
        RBFKernel::InverseMultiquadric => 1.0 / (r * r + eps * eps).sqrt(),
        RBFKernel::ThinPlateSpline => phi_tps(r),
        RBFKernel::Linear => r,
        RBFKernel::Cubic => r.powi(3),
        RBFKernel::Quintic => r.powi(5),
    }
}

fn data_2d() -> Data {
    make_data(2, 25, 10)
}

fn data_1d() -> Data {
    make_data(1, 12, 5)
}

fn scattered_specs(out: &mut Vec<Spec>) {
    for (kernel, eps, poly) in [
        (RbfKernel::ThinPlateSpline, 1.0, Some(1)),
        (RbfKernel::Multiquadric, 0.5, Some(1)),
        (RbfKernel::Multiquadric, 1.0, Some(1)),
        (RbfKernel::InverseMultiquadric, 0.5, None),
        (RbfKernel::Gaussian, 0.5, None),
    ] {
        let data = data_2d();
        let (p, v, q) = (
            data.points.clone(),
            data.values.clone(),
            data.queries.clone(),
        );
        let fit: Fitter = Box::new(move |lambda| {
            let model = ScatteredRbf::new_with_nugget(&p, &v, kernel, Some(eps), lambda)
                .map_err(|e| e.to_string())?;
            Ok(Fit {
                at_data: model
                    .evaluate_points(&p)
                    .map_err(|e| e.to_string())?
                    .to_vec(),
                at_queries: model
                    .evaluate_points(&q)
                    .map_err(|e| e.to_string())?
                    .to_vec(),
                cond: Some(model.condition_number()),
            })
        });
        let kernel_scale = kernel_scale_of(&data.points, |r| match kernel {
            RbfKernel::ThinPlateSpline => phi_tps(r),
            RbfKernel::Multiquadric => (r * r + eps * eps).sqrt(),
            RbfKernel::InverseMultiquadric => 1.0 / (r * r + eps * eps).sqrt(),
            RbfKernel::Gaussian => (-r * r / (eps * eps)).exp(),
        });
        out.push(Spec {
            name: format!("ScatteredRbf {kernel:?} eps {eps}"),
            data,
            fit,
            poly_degree: poly,
            safe_max: f64::INFINITY,
            kernel_scale,
        });
    }
}

fn polyharmonic_specs(out: &mut Vec<Spec>) {
    for order in 1..=5_usize {
        let data = data_2d();
        let (p, v, q) = (
            rows(&data.points),
            data.values.to_vec(),
            rows(&data.queries),
        );
        let fit: Fitter = Box::new(move |lambda| {
            let model =
                PolyharmonicSpline::fit(&p, &v, order, lambda).map_err(|e| e.to_string())?;
            Ok(Fit {
                at_data: model.evaluate_batch(&p).map_err(|e| e.to_string())?,
                at_queries: model.evaluate_batch(&q).map_err(|e| e.to_string())?,
                cond: Some(model.condition_number()),
            })
        });
        let kernel_scale = kernel_scale_of(&data.points, |r| phi_polyharmonic(order, r));
        out.push(Spec {
            name: format!("PolyharmonicSpline order {order} (2-D)"),
            data,
            fit,
            poly_degree: Some(order - 1),
            safe_max: f64::INFINITY,
            kernel_scale,
        });
    }
    for order in [6_usize, 8] {
        let data = data_1d();
        let (p, v, q) = (
            rows(&data.points),
            data.values.to_vec(),
            rows(&data.queries),
        );
        let fit: Fitter = Box::new(move |lambda| {
            let model =
                PolyharmonicSpline::fit(&p, &v, order, lambda).map_err(|e| e.to_string())?;
            Ok(Fit {
                at_data: model.evaluate_batch(&p).map_err(|e| e.to_string())?,
                at_queries: model.evaluate_batch(&q).map_err(|e| e.to_string())?,
                cond: Some(model.condition_number()),
            })
        });
        let kernel_scale = kernel_scale_of(&data.points, |r| phi_polyharmonic(order, r));
        out.push(Spec {
            name: format!("PolyharmonicSpline order {order} (1-D)"),
            data,
            fit,
            poly_degree: Some(order - 1),
            safe_max: f64::INFINITY,
            kernel_scale,
        });
    }
}

fn thin_plate_spec(out: &mut Vec<Spec>) {
    let data = data_2d();
    let (p, v, q) = (
        data.points.clone(),
        data.values.clone(),
        data.queries.clone(),
    );
    let fit: Fitter = Box::new(move |lambda| {
        let model =
            ThinPlateSpline::new(&p.view(), &v.view(), lambda).map_err(|e| e.to_string())?;
        Ok(Fit {
            at_data: model
                .evaluate(&p.view())
                .map_err(|e| e.to_string())?
                .to_vec(),
            at_queries: model
                .evaluate(&q.view())
                .map_err(|e| e.to_string())?
                .to_vec(),
            cond: Some(model.condition_number()),
        })
    });
    let kernel_scale = kernel_scale_of(&data.points, phi_tps);
    out.push(Spec {
        name: "ThinPlateSpline (2-D)".to_string(),
        data,
        fit,
        poly_degree: Some(1),
        safe_max: f64::INFINITY,
        kernel_scale,
    });
}

const STANDARD_KERNELS: [(RBFKernel, f64); 7] = [
    (RBFKernel::Gaussian, 0.5),
    (RBFKernel::Multiquadric, 1.0),
    (RBFKernel::InverseMultiquadric, 0.5),
    (RBFKernel::ThinPlateSpline, 1.0),
    (RBFKernel::Linear, 1.0),
    (RBFKernel::Cubic, 1.0),
    (RBFKernel::Quintic, 1.0),
];

/// One tenth of the magnitude of the most negative eigenvalue of `s K` projected onto the
/// complement of the polynomials of degree `degree` (`None`: no polynomial term; NumPy, 25
/// Halton points of `data_2d`, shape parameters of this file); see the module documentation.
/// `f64::INFINITY` when `s K` is positive semi-definite there.
fn crossing_safe_max(kernel: &str, degree: Option<usize>) -> f64 {
    match (kernel, degree) {
        ("Gaussian" | "InverseMultiquadric" | "Matern32" | "Wendland", _) => f64::INFINITY,
        ("Multiquadric", None) => 2.87,
        ("Multiquadric", Some(_)) => f64::INFINITY,
        ("Linear" | "Polyharmonic(1)", None) => 1.31,
        ("Linear" | "Polyharmonic(1)", Some(_)) => f64::INFINITY,
        ("ThinPlateSpline" | "Polyharmonic(2)", None) => 0.320,
        ("ThinPlateSpline" | "Polyharmonic(2)", Some(_)) => f64::INFINITY,
        ("Cubic" | "Polyharmonic(3)", None) => 0.415,
        ("Cubic" | "Polyharmonic(3)", Some(_)) => f64::INFINITY,
        ("Quintic" | "Polyharmonic(5)", None) => 0.503,
        ("Quintic" | "Polyharmonic(5)", Some(1)) => 0.169,
        ("Polyharmonic(4)", None) => 0.0504,
        ("Polyharmonic(4)", Some(1)) => 0.0494,
        other => panic!("no crossing recorded for {other:?}"),
    }
}

fn rbf_interpolator_specs(out: &mut Vec<Spec>) {
    for (kernel, eps) in STANDARD_KERNELS {
        let data = data_2d();
        let (p, v, q) = (
            data.points.clone(),
            data.values.clone(),
            data.queries.clone(),
        );
        let fit: Fitter = Box::new(move |lambda| {
            let model =
                RBFInterpolator::new_with_regularization(&p.view(), &v.view(), kernel, eps, lambda)
                    .map_err(|e| e.to_string())?;
            Ok(Fit {
                at_data: model
                    .interpolate(&p.view())
                    .map_err(|e| e.to_string())?
                    .to_vec(),
                at_queries: model
                    .interpolate(&q.view())
                    .map_err(|e| e.to_string())?
                    .to_vec(),
                cond: model.condition_report().map(|r| r.condition_number),
            })
        });
        let kernel_scale = kernel_scale_of(&data.points, |r| phi_standard(kernel, eps, r));
        out.push(Spec {
            name: format!("RBFInterpolator {kernel:?} eps {eps}"),
            data,
            fit,
            poly_degree: None,
            safe_max: crossing_safe_max(&format!("{kernel:?}"), None),
            kernel_scale,
        });
    }
}

fn enhanced_specs(out: &mut Vec<Spec>) {
    let mut kernels: Vec<(String, KernelType<f64>, f64)> = Vec::new();
    for (kernel, eps) in STANDARD_KERNELS {
        kernels.push((format!("{kernel:?}"), KernelType::Standard(kernel), eps));
    }
    kernels.push((
        "Matern32".to_string(),
        KernelType::Enhanced(EnhancedRBFKernel::Matern32),
        0.5,
    ));
    kernels.push((
        "Wendland".to_string(),
        KernelType::Enhanced(EnhancedRBFKernel::Wendland),
        2.0,
    ));
    for k in 1..=5_usize {
        kernels.push((
            format!("Polyharmonic({k})"),
            KernelType::Enhanced(EnhancedRBFKernel::Polyharmonic(k)),
            1.0,
        ));
    }
    for (label, kernel, eps) in kernels {
        for with_poly in [true, false] {
            let data = data_2d();
            let (p, v, q) = (
                data.points.clone(),
                data.values.clone(),
                data.queries.clone(),
            );
            let fit: Fitter = Box::new(move |lambda| {
                let model = EnhancedRBFInterpolator::<f64>::builder()
                    .with_kernel(kernel)
                    .with_epsilon(eps)
                    .with_lambda(lambda)
                    .with_polynomial(with_poly)
                    .build(&p.view(), &v.view())
                    .map_err(|e| e.to_string())?;
                Ok(Fit {
                    at_data: model
                        .interpolate(&p.view())
                        .map_err(|e| e.to_string())?
                        .to_vec(),
                    at_queries: model
                        .interpolate(&q.view())
                        .map_err(|e| e.to_string())?
                        .to_vec(),
                    cond: None,
                })
            });
            let safe_max = crossing_safe_max(&label, if with_poly { Some(1) } else { None });
            out.push(Spec {
                name: format!(
                    "EnhancedRBFInterpolator {label} {}",
                    if with_poly { "affine" } else { "no polynomial" }
                ),
                data,
                fit,
                poly_degree: if with_poly { Some(1) } else { None },
                safe_max,
                kernel_scale: 1.0,
            });
        }
    }
}

fn all_specs() -> Vec<Spec> {
    let mut specs = Vec::new();
    scattered_specs(&mut specs);
    polyharmonic_specs(&mut specs);
    thin_plate_spec(&mut specs);
    rbf_interpolator_specs(&mut specs);
    enhanced_specs(&mut specs);
    specs
}

// ---------------------------------------------------------------------------------- checks

fn norms(fit: &Fit, values: &Array1<f64>) -> (f64, f64) {
    let mut two = 0.0_f64;
    let mut max = 0.0_f64;
    for (f, y) in fit.at_data.iter().zip(values.iter()) {
        let d = (f - y).abs();
        two += d * d;
        max = max.max(d);
    }
    (two.sqrt(), max)
}

fn data_scale(values: &Array1<f64>) -> f64 {
    values.iter().fold(1.0_f64, |m, v| m.max(v.abs()))
}

/// Decades of the monotone range, truncated at `safe_max`.
fn lambda_ladder(safe_max: f64) -> Vec<f64> {
    [1.0e-8, 1.0e-6, 1.0e-4, 1.0e-2, 1.0, 1.0e2, 1.0e4]
        .into_iter()
        .filter(|l| *l <= safe_max * (1.0 + 1e-12))
        .collect()
}

#[test]
fn data_reproduced_at_zero_and_residual_increases_with_smoothing() {
    let mut failures = Vec::new();
    for spec in all_specs() {
        let scale = data_scale(&spec.data.values);
        let base = match (spec.fit)(0.0) {
            Ok(f) => f,
            Err(e) => {
                failures.push(format!("{}: lambda = 0 failed: {e}", spec.name));
                continue;
            }
        };
        let (two0, max0) = norms(&base, &spec.data.values);
        println!(
            "[{}] lambda 0: residual 2-norm {two0:.2e}, max {max0:.2e}",
            spec.name
        );
        if max0 > 1e-8 * scale {
            failures.push(format!(
                "{}: lambda = 0 does not reproduce the data (max residual {max0:.2e})",
                spec.name
            ));
        }
        let mut prev = (two0, max0);
        let mut max_norm_monotone = true;
        for lambda in lambda_ladder(spec.safe_max) {
            let fit = match (spec.fit)(lambda) {
                Ok(f) => f,
                Err(e) => {
                    failures.push(format!("{}: lambda = {lambda:e} failed: {e}", spec.name));
                    break;
                }
            };
            let (two, max) = norms(&fit, &spec.data.values);
            if two < prev.0 * (1.0 - 1e-9) - 1e-9 * scale {
                failures.push(format!(
                    "{}: 2-norm of the residual decreased from {:.3e} to {two:.3e} at lambda {lambda:e}",
                    spec.name, prev.0
                ));
            }
            if max < prev.1 * (1.0 - 1e-9) - 1e-9 * scale {
                max_norm_monotone = false;
            }
            println!("    lambda {lambda:.0e}: residual 2-norm {two:.3e}, max {max:.3e}");
            prev = (two, max);
        }
        if !max_norm_monotone {
            println!("    note: the max-norm of the residual is not monotone for this case");
        }
    }
    for line in failures.iter().take(20) {
        println!("FAIL {line}");
    }
    assert!(failures.is_empty(), "{} failures", failures.len());
}

/// The condition number of the solved system, as reported by the types that have an accessor.
///
/// Two statements are checked, the first for every `lambda` of the ladder up to `1e4` (absolute),
/// the second on the part of the ladder where `lambda` is small against the entries of the
/// kernel matrix, `lambda <= 1e-2 max|K|`:
///
/// 1. smoothing never makes the system worse than the interpolation system:
///    `cond(lambda) <= cond(0)`;
/// 2. `cond` does not increase with `lambda` there.
///
/// It is NOT monotone for `lambda` far above `max|K|`: then the matrix is
/// `[[lambda I + K, w P], [w P^T, 0]]` whose condition number tends to a floor set by the
/// conditioning of the polynomial block (a Vandermonde-like monomial basis: about `4e4` for the
/// degree-7 block of order 8 on 12 points) and the power-of-two column scale `w` jumps with
/// `lambda`, so the number wanders by a small factor on that plateau (measured and printed).
#[test]
fn condition_number_does_not_increase_with_smoothing() {
    let mut failures = Vec::new();
    let mut checked = 0;
    for spec in all_specs() {
        let Ok(base) = (spec.fit)(0.0) else { continue };
        let Some(cond0) = base.cond else { continue };
        println!("[{}] lambda 0: condition {cond0:.4e}", spec.name);
        // (1) the whole ladder
        for lambda in lambda_ladder(spec.safe_max) {
            let Ok(fit) = (spec.fit)(lambda) else { break };
            let Some(cond) = fit.cond else { break };
            println!("    lambda {lambda:.0e}: condition {cond:.4e}");
            if cond > cond0 * (1.0 + 1e-9) {
                failures.push(format!(
                    "{}: condition {cond:.4e} at lambda {lambda:e} exceeds the interpolation system's {cond0:.4e}",
                    spec.name
                ));
            }
            checked += 1;
        }
        // (2) monotone while lambda is small against the kernel entries
        let mut prev = cond0;
        for relative in [1.0e-8, 1.0e-6, 1.0e-4, 1.0e-2] {
            let lambda = relative * spec.kernel_scale;
            if lambda > spec.safe_max {
                break;
            }
            let Ok(fit) = (spec.fit)(lambda) else { break };
            let Some(cond) = fit.cond else { break };
            println!("    lambda {relative:.0e} max|K| = {lambda:.3e}: condition {cond:.4e}");
            if cond > prev * (1.0 + 1e-9) {
                failures.push(format!(
                    "{}: condition number rose from {prev:.4e} to {cond:.4e} at lambda {lambda:e} ({relative:e} max|K|)",
                    spec.name
                ));
            }
            prev = cond;
            checked += 1;
        }
    }
    for line in failures.iter().take(20) {
        println!("FAIL {line}");
    }
    assert!(checked > 20, "too few condition numbers checked: {checked}");
    assert!(failures.is_empty(), "{} failures", failures.len());
}

#[test]
fn large_smoothing_tends_to_the_least_squares_polynomial_or_zero() {
    let mut failures = Vec::new();
    for spec in all_specs() {
        let scale = data_scale(&spec.data.values);
        let lambda = 1.0e12;
        let fit = match (spec.fit)(lambda) {
            Ok(f) => f,
            Err(e) => {
                failures.push(format!("{}: lambda = {lambda:e} failed: {e}", spec.name));
                continue;
            }
        };
        let want: Vec<f64> = match spec.poly_degree {
            Some(degree) => least_squares_polynomial(&spec.data, degree),
            None => vec![0.0; spec.data.queries.nrows()],
        };
        let worst = fit
            .at_queries
            .iter()
            .zip(want.iter())
            .map(|(f, w)| (f - w).abs())
            .fold(0.0_f64, f64::max);
        println!(
            "[{}] lambda {lambda:.0e}: distance to the {} {:.3e}",
            spec.name,
            match spec.poly_degree {
                Some(d) => format!("least-squares polynomial of degree {d}:"),
                None => "zero function:".to_string(),
            },
            worst
        );
        if worst.is_nan() || worst > 1e-7 * scale {
            failures.push(format!(
                "{}: distance {worst:.3e} to the limit at lambda {lambda:e}",
                spec.name
            ));
        }
    }
    for line in failures.iter().take(20) {
        println!("FAIL {line}");
    }
    assert!(failures.is_empty(), "{} failures", failures.len());
}
