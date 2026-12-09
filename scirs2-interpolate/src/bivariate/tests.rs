//! Property tests of the bivariate splines (the SciPy comparison is in
//! `tests/bivariate_reference.rs`).

use super::*;
use scirs2_core::ndarray::{array, Array1, Array2};

fn grid_data(x: &Array1<f64>, y: &Array1<f64>, f: impl Fn(f64, f64) -> f64) -> Array2<f64> {
    Array2::from_shape_fn((x.len(), y.len()), |(i, j)| f(x[i], y[j]))
}

/// A tensor-product polynomial of degree `kx` in x and `ky` in y lies in the spline space,
/// so the interpolating spline reproduces it, its derivatives and its integral exactly.
#[test]
fn interpolation_reproduces_polynomials_of_the_degree() {
    for &(kx, ky) in &[(1usize, 1usize), (3, 3), (2, 3), (5, 5), (1, 3), (4, 2)] {
        let x = Array1::from_vec(
            (0..kx + 4)
                .map(|i| -1.0 + 0.37 * i as f64 + 0.05 * (i * i) as f64)
                .collect(),
        );
        let y = Array1::from_vec((0..ky + 3).map(|j| 0.5 + 0.41 * j as f64).collect());
        let p = |a: f64, b: f64| -> f64 {
            let px: f64 = (0..=kx)
                .map(|e| (0.3 + 0.1 * e as f64) * a.powi(e as i32))
                .sum();
            let py: f64 = (0..=ky)
                .map(|e| (0.7 - 0.2 * e as f64) * b.powi(e as i32))
                .sum();
            px * py + a.powi(kx as i32) * b
        };
        let z = grid_data(&x, &y, p);
        let spl = RectBivariateSpline::new(&x.view(), &y.view(), &z.view(), None, kx, ky, None)
            .expect("fit");
        assert_eq!(spl.get_residual(), Some(0.0));
        let qx = array![-1.0, -0.77, 0.1, 0.93, x[x.len() - 1]];
        let qy = array![0.5, 0.61, 1.3, y[y.len() - 1]];
        let v = spl.evaluate(&qx.view(), &qy.view(), true).expect("eval");
        for (i, &a) in qx.iter().enumerate() {
            for (j, &b) in qy.iter().enumerate() {
                let want = p(a, b);
                assert!(
                    (v[[i, j]] - want).abs() < 1e-11 * (1.0 + want.abs()),
                    "k=({kx},{ky}) ({a},{b}) {} vs {want}",
                    v[[i, j]]
                );
            }
        }
        // d/dx at a point by an independent central difference of the exact polynomial
        let h = 1e-5;
        let d = spl
            .evaluate_derivative(&array![0.2].view(), &array![1.1].view(), 1, 0, false)
            .expect("deriv");
        let fd = (p(0.2 + h, 1.1) - p(0.2 - h, 1.1)) / (2.0 * h);
        assert!((d[[0, 0]] - fd).abs() < 1e-6 * (1.0 + fd.abs()));
        // the integral over the data box, by a 12-point Gauss-Legendre rule (exact here)
        let (xa, xb, ya, yb) = (x[0], x[x.len() - 1], y[0], y[y.len() - 1]);
        let integral = spl.integral(xa, xb, ya, yb).expect("integral");
        let want = gauss2(&p, xa, xb, ya, yb);
        assert!(
            (integral - want).abs() < 1e-11 * (1.0 + want.abs()),
            "k=({kx},{ky}) {integral} vs {want}"
        );
    }
}

fn gauss2(f: &impl Fn(f64, f64) -> f64, xa: f64, xb: f64, ya: f64, yb: f64) -> f64 {
    // 6-point Gauss-Legendre nodes / weights (numpy.polynomial.legendre.leggauss(6); exact for
    // degree 11 per direction)
    let nodes = [
        (-0.932469514203152, 0.17132449237917038),
        (-0.6612093864662645, 0.3607615730481387),
        (-0.2386191860831969, 0.46791393457269104),
        (0.2386191860831969, 0.46791393457269104),
        (0.6612093864662645, 0.3607615730481387),
        (0.932469514203152, 0.17132449237917038),
    ];
    let (cx, hx) = (0.5 * (xa + xb), 0.5 * (xb - xa));
    let (cy, hy) = (0.5 * (ya + yb), 0.5 * (yb - ya));
    let mut s = 0.0;
    for &(u, wu) in &nodes {
        for &(v, wv) in &nodes {
            s += wu * wv * f(cx + hx * u, cy + hy * v);
        }
    }
    s * hx * hy
}

/// Scaling the coordinates and the values by powers of two scales the spline exactly.
#[test]
fn scaling_by_powers_of_two_is_exact() {
    let x = array![0.0, 0.3, 0.7, 1.2, 1.6, 2.0, 2.9];
    let y = array![-1.0, -0.4, 0.1, 0.8, 1.5, 2.2];
    let f = |a: f64, b: f64| (1.3 * a).sin() * (0.7 * b).cos() + 0.1 * a * b;
    let z = grid_data(&x, &y, f);
    let (sx, sy, sz) = (4.0, 0.5, 8.0);
    let base =
        RectBivariateSpline::new(&x.view(), &y.view(), &z.view(), None, 3, 2, None).expect("fit");
    let xs = x.mapv(|v| v * sx);
    let ys = y.mapv(|v| v * sy);
    let zs = z.mapv(|v| v * sz);
    let scaled = RectBivariateSpline::new(&xs.view(), &ys.view(), &zs.view(), None, 3, 2, None)
        .expect("fit");
    let qx = array![0.0, 0.45, 1.7, 2.9];
    let qy = array![-1.0, 0.33, 2.2];
    let a = base.evaluate(&qx.view(), &qy.view(), true).expect("eval");
    let b = scaled
        .evaluate(
            &qx.mapv(|v| v * sx).view(),
            &qy.mapv(|v| v * sy).view(),
            true,
        )
        .expect("eval");
    for (u, v) in a.iter().zip(b.iter()) {
        assert!((u * sz - v).abs() <= 1e-14 * (1.0 + v.abs()), "{u} {v}");
    }
}

/// Outside the base rectangle the spline takes the value at the nearest boundary point;
/// the right / top edge uses the last polynomial piece; NaN propagates.
#[test]
fn evaluation_clamps_to_the_box_and_keeps_nan() {
    let x = array![0.0, 1.0, 2.0, 3.0, 4.0];
    let y = array![0.0, 0.5, 1.0, 1.5];
    let z = grid_data(&x, &y, |a, b| a * a - b + 0.3 * a * b);
    let spl =
        RectBivariateSpline::new(&x.view(), &y.view(), &z.view(), None, 3, 3, None).expect("fit");
    let out = spl
        .ev(
            &array![-2.0, 7.0, 4.0, 2.0, f64::NAN].view(),
            &array![-1.0, 5.0, 1.5, 9.0, 0.5].view(),
            0,
            0,
        )
        .expect("ev");
    let edge = spl
        .ev(
            &array![0.0, 4.0, 4.0, 2.0].view(),
            &array![0.0, 1.5, 1.5, 1.5].view(),
            0,
            0,
        )
        .expect("ev");
    assert_eq!(out[0], edge[0]);
    assert_eq!(out[1], edge[1]);
    assert_eq!(out[2], edge[2]);
    assert_eq!(out[3], edge[3]);
    assert!(out[4].is_nan());
    // the corner values are the data
    assert!((edge[1] - z[[4, 3]]).abs() < 1e-13);
    assert!((edge[0] - z[[0, 0]]).abs() < 1e-13);
}

/// The integral is additive over adjacent rectangles and odd under reversal; outside the box
/// the spline does not contribute.
#[test]
fn integral_is_additive_and_clipped() {
    let x = array![0.0, 0.4, 1.1, 1.5, 2.3, 3.0];
    let y = array![1.0, 1.7, 2.1, 2.8, 3.5];
    let z = grid_data(&x, &y, |a, b| (a - 1.0).abs() + (b * a).sin());
    let spl =
        RectBivariateSpline::new(&x.view(), &y.view(), &z.view(), None, 2, 3, None).expect("fit");
    let whole = spl.integral(0.0, 3.0, 1.0, 3.5).expect("int");
    let parts = spl.integral(0.0, 1.3, 1.0, 2.0).expect("int")
        + spl.integral(1.3, 3.0, 1.0, 2.0).expect("int")
        + spl.integral(0.0, 1.3, 2.0, 3.5).expect("int")
        + spl.integral(1.3, 3.0, 2.0, 3.5).expect("int");
    assert!((whole - parts).abs() < 1e-13 * whole.abs().max(1.0));
    let reversed = spl.integral(3.0, 0.0, 1.0, 3.5).expect("int");
    assert_eq!(reversed, -whole);
    let wider = spl.integral(-5.0, 9.0, -2.0, 7.0).expect("int");
    assert!((wider - whole).abs() < 1e-14 * whole.abs().max(1.0));
    assert_eq!(spl.integral(3.5, 4.0, 1.0, 3.5).expect("int"), 0.0);
}

/// Continuity across interior knots: the left and right limits of the value agree, and for a
/// cubic so do the first two derivatives.
#[test]
fn cubic_spline_is_c2_across_interior_knots() {
    let x = Array1::from_vec((0..9).map(|i| (i as f64 * 0.37).powf(1.3)).collect());
    let y = Array1::from_vec((0..7).map(|j| j as f64 * 0.5).collect());
    let z = grid_data(&x, &y, |a, b| (a * 2.0).sin() + (a - b).abs());
    let spl =
        RectBivariateSpline::new(&x.view(), &y.view(), &z.view(), None, 3, 3, None).expect("fit");
    let (tx, _) = spl.get_knots();
    let yq = array![1.23];
    for &t in tx.iter().skip(4).take(tx.len() - 8) {
        let e = 1e-9 * (1.0 + t.abs());
        for d in 0..=2 {
            let l = spl
                .evaluate_derivative(&array![t - e].view(), &yq.view(), d, 0, false)
                .expect("l")[[0, 0]];
            let r = spl
                .evaluate_derivative(&array![t + e].view(), &yq.view(), d, 0, false)
                .expect("r")[[0, 0]];
            let scale = 1.0 + l.abs().max(r.abs());
            assert!((l - r).abs() < 1e-5 * scale, "knot {t} d{d}: {l} vs {r}");
        }
    }
}

/// `partial_derivative` gives the same values as `evaluate_derivative`, including the
/// piecewise-constant top derivative.
#[test]
fn partial_derivative_matches_direct_derivative() {
    let x = array![0.0, 0.5, 1.2, 1.9, 2.4, 3.0, 3.3];
    let y = array![0.0, 0.8, 1.1, 1.9, 2.5];
    let z = grid_data(&x, &y, |a, b| (a * b).cos() + a);
    let spl =
        RectBivariateSpline::new(&x.view(), &y.view(), &z.view(), None, 3, 2, None).expect("fit");
    let qx = array![0.0, 0.5, 1.7, 3.3, 4.0];
    let qy = array![-0.5, 0.8, 2.0, 2.5];
    for &(dx, dy) in &[(1usize, 0usize), (0, 1), (2, 1), (3, 2), (3, 0)] {
        let pd = spl.partial_derivative(dx, dy).expect("pd");
        assert_eq!(pd.degrees(), (3 - dx, 2 - dy));
        let a = pd.evaluate(&qx.view(), &qy.view(), true).expect("a");
        let b = spl
            .evaluate_derivative(&qx.view(), &qy.view(), dx, dy, true)
            .expect("b");
        for (u, v) in a.iter().zip(b.iter()) {
            assert!((u - v).abs() <= 1e-12 * (1.0 + v.abs()));
        }
        assert!(pd.get_residual().is_none());
    }
    assert!(spl.partial_derivative(4, 0).is_err());
    // above the degree the derivative is zero
    let zero = spl
        .evaluate_derivative(&qx.view(), &qy.view(), 4, 0, true)
        .expect("zero");
    assert!(zero.iter().all(|&v| v == 0.0));
}

/// Grid evaluation accepts equal neighbours (SciPy checks `diff >= 0`) and rejects unsorted
/// input and NaN; pointwise evaluation broadcasts a single point.
#[test]
fn grid_and_pointwise_argument_rules() {
    let x = array![0.0, 1.0, 2.0, 3.0];
    let y = array![0.0, 1.0, 2.0, 3.0];
    let z = grid_data(&x, &y, |a, b| a + 2.0 * b);
    let spl =
        RectBivariateSpline::new(&x.view(), &y.view(), &z.view(), None, 1, 1, None).expect("fit");
    let v = spl
        .evaluate(&array![0.5, 0.5, 2.0].view(), &array![1.0].view(), true)
        .expect("dup");
    assert_eq!(v.shape(), &[3, 1]);
    assert!(spl
        .evaluate(&array![1.0, 0.5].view(), &array![1.0].view(), true)
        .is_err());
    assert!(spl
        .evaluate(&array![f64::NAN, 0.5].view(), &array![1.0].view(), true)
        .is_err());
    let b = spl
        .ev(&array![0.5, 1.5, 2.5].view(), &array![1.0].view(), 0, 0)
        .expect("broadcast");
    assert_eq!(b.len(), 3);
    assert!((b[2] - 4.5).abs() < 1e-14);
    assert!(spl
        .ev(
            &array![0.5, 1.5].view(),
            &array![1.0, 2.0, 3.0].view(),
            0,
            0
        )
        .is_err());
    let empty = spl
        .evaluate(&Array1::<f64>::zeros(0).view(), &y.view(), true)
        .expect("empty");
    assert_eq!(empty.shape(), &[0, 4]);
}

#[test]
fn rect_input_validation() {
    let x = array![0.0, 1.0, 2.0, 3.0, 4.0];
    let y = array![0.0, 1.0, 2.0, 3.0];
    let z = grid_data(&x, &y, |a, b| a * b);
    let new = |x: &Array1<f64>, y: &Array1<f64>, z: &Array2<f64>, bbox, kx, ky, s| {
        RectBivariateSpline::new(&x.view(), &y.view(), &z.view(), bbox, kx, ky, s)
    };
    assert!(new(&x, &y, &z, None, 3, 3, None).is_ok());
    assert!(new(&array![0.0, 2.0, 1.0, 3.0, 4.0], &y, &z, None, 3, 3, None).is_err());
    assert!(new(&array![0.0, 1.0, 1.0, 3.0, 4.0], &y, &z, None, 3, 3, None).is_err());
    assert!(new(&x, &y, &z.t().to_owned(), None, 3, 3, None).is_err());
    assert!(new(&x, &y, &z, None, 3, 4, None).is_err()); // my = 4 <= ky = 4
    assert!(new(&x, &y, &z, None, 0, 1, None).is_err());
    assert!(new(&x, &y, &z, None, 6, 1, None).is_err());
    assert!(new(&x, &y, &z, None, 3, 3, Some(-1.0)).is_err());
    assert!(new(&x, &y, &z, None, 3, 3, Some(f64::NAN)).is_err());
    assert!(new(&x, &y, &z, Some([0.5, 4.0, 0.0, 3.0]), 3, 3, None).is_err());
    assert!(new(&x, &y, &z, Some([-1.0, 5.0, -1.0, 3.5]), 3, 3, None).is_ok());
    let mut zn = z.clone();
    zn[[1, 1]] = f64::NAN;
    assert!(new(&x, &y, &zn, None, 3, 3, None).is_err());
}

#[test]
fn from_tck_validates() {
    let t = array![0.0, 0.0, 1.0, 1.0];
    assert!(BivariateSpline::from_tck(
        t.clone(),
        t.clone(),
        array![1.0, 2.0, 3.0, 4.0],
        1,
        1,
        None
    )
    .is_ok());
    assert!(
        BivariateSpline::from_tck(t.clone(), t.clone(), array![1.0, 2.0, 3.0], 1, 1, None).is_err()
    );
    assert!(BivariateSpline::from_tck(
        array![0.0, 1.0, 0.5, 1.0],
        t.clone(),
        array![1.0, 2.0, 3.0, 4.0],
        1,
        1,
        None
    )
    .is_err());
    assert!(
        BivariateSpline::from_tck(t.clone(), t, array![1.0, 2.0, 3.0, 4.0], 2, 1, None).is_err()
    );
}

fn halton(mut i: usize, b: usize) -> f64 {
    let (mut f, mut r) = (1.0, 0.0);
    while i > 0 {
        f /= b as f64;
        r += f * (i % b) as f64;
        i /= b;
    }
    r
}

fn scattered(m: usize) -> (Array1<f64>, Array1<f64>) {
    let x = Array1::from_vec((1..=m).map(|i| -1.0 + 3.0 * halton(i, 2)).collect());
    let y = Array1::from_vec((1..=m).map(|i| 0.5 * halton(i, 3)).collect());
    (x, y)
}

/// The least-squares fit reproduces data that lie in the spline space exactly, and its
/// residual is that of the reproduced data (0).
#[test]
fn lsq_reproduces_splines_in_its_space() {
    let (x, y) = scattered(80);
    let p = |a: f64, b: f64| 0.3 + a - 0.5 * a * a * b + 2.0 * b * b * b + 0.1 * a * a * a;
    let z = x
        .iter()
        .zip(y.iter())
        .map(|(&a, &b)| p(a, b))
        .collect::<Array1<f64>>();
    let tx = array![0.0, 1.0];
    let ty = array![0.25];
    let spl = LSQBivariateSpline::new(
        &x.view(),
        &y.view(),
        &z.view(),
        &tx.view(),
        &ty.view(),
        None,
        Some([-1.0, 2.0, 0.0, 0.5]),
        3,
        3,
        None,
    )
    .expect("lsq");
    assert_eq!(spl.status(), SurfaceFitStatus::Normal);
    let fp = spl.get_residual().expect("fp");
    assert!(fp < 1e-24, "fp = {fp}");
    let v = spl
        .ev(
            &array![-0.3, 1.9, 0.5].view(),
            &array![0.1, 0.45, 0.25].view(),
            0,
            0,
        )
        .expect("ev");
    for (i, &(a, b)) in [(-0.3, 0.1), (1.9, 0.45), (0.5, 0.25)].iter().enumerate() {
        assert!((v[i] - p(a, b)).abs() < 1e-12, "{} vs {}", v[i], p(a, b));
    }
}

/// The smoothing spline satisfies its defining criterion: |fp - s| <= 0.001 s when the status
/// is `Normal`, fp <= s for the polynomial case; and fp decreases as s decreases.
#[test]
fn smoothing_spline_meets_the_smoothing_condition() {
    let (x, y) = scattered(150);
    let z = x
        .iter()
        .zip(y.iter())
        .enumerate()
        .map(|(i, (&a, &b))| (1.5 * a).sin() * (4.0 * b).cos() + 0.01 * (i as f64 * 1.7).sin())
        .collect::<Array1<f64>>();
    let (xv, yv, zv) = (x.view(), y.view(), z.view());
    let mut last = f64::INFINITY;
    for &s in &[5.0, 0.5, 0.05, 0.02] {
        let spl = SmoothBivariateSplineBuilder::new(&xv, &yv, &zv)
            .with_smoothing(s)
            .build()
            .expect("smooth");
        let fp = spl.get_residual().expect("fp");
        match spl.status() {
            SurfaceFitStatus::Normal => assert!((fp - s).abs() <= 1e-3 * s, "s={s}: fp={fp}"),
            SurfaceFitStatus::LeastSquaresPolynomial => assert!(fp <= s),
            other => panic!("s={s}: unexpected status {other:?}"),
        }
        // the residual reported is the residual of the returned spline
        let v = spl.ev(&xv, &yv, 0, 0).expect("ev");
        let direct: f64 = v.iter().zip(z.iter()).map(|(a, b)| (a - b) * (a - b)).sum();
        assert!(
            (direct - fp).abs() <= 1e-9 * fp.max(1e-300),
            "s={s}: {direct} vs {fp}"
        );
        assert!(fp <= last * (1.0 + 1e-12));
        last = fp;
    }
}

#[test]
fn scattered_input_validation() {
    let (x, y) = scattered(30);
    let z = x.mapv(|v| v * 2.0);
    let (xv, yv, zv) = (x.view(), y.view(), z.view());
    assert!(SmoothBivariateSplineBuilder::new(&xv, &yv, &zv)
        .build()
        .is_ok());
    assert!(SmoothBivariateSplineBuilder::new(&xv, &yv, &zv)
        .with_smoothing(-1.0)
        .build()
        .is_err());
    assert!(SmoothBivariateSplineBuilder::new(&xv, &yv, &zv)
        .with_epsilon(1.0)
        .build()
        .is_err());
    assert!(SmoothBivariateSplineBuilder::new(&xv, &yv, &zv)
        .with_degrees(5, 5)
        .build()
        .is_err()); // 36 > 30
    assert!(SmoothBivariateSplineBuilder::new(&xv, &yv, &zv)
        .with_degrees(0, 3)
        .build()
        .is_err());
    assert!(SmoothBivariateSplineBuilder::new(&xv, &yv, &zv)
        .with_bbox([0.0, 2.0, 0.0, 0.5])
        .build()
        .is_err());
    let w = Array1::from_elem(30, 1.0).mapv(|v: f64| v - 1.0);
    let wv = w.view();
    assert!(SmoothBivariateSplineBuilder::new(&xv, &yv, &zv)
        .with_weights(&wv)
        .build()
        .is_err());
    let short = z.slice(scirs2_core::ndarray::s![..29]).to_owned();
    let sv = short.view();
    assert!(SmoothBivariateSplineBuilder::new(&xv, &yv, &sv)
        .build()
        .is_err());
    let mut zn = z.clone();
    zn[3] = f64::NAN;
    let znv = zn.view();
    assert!(SmoothBivariateSplineBuilder::new(&xv, &yv, &znv)
        .build()
        .is_err());
    // LSQ: knots outside the box or unsorted
    let b = Some([-1.0, 2.0, 0.0, 0.5]);
    let lsq = |tx: Array1<f64>, ty: Array1<f64>| {
        LSQBivariateSpline::new(&xv, &yv, &zv, &tx.view(), &ty.view(), None, b, 1, 1, None)
    };
    assert!(lsq(array![0.0, 1.0], array![0.25]).is_ok());
    assert!(lsq(array![1.0, 0.0], array![0.25]).is_err());
    assert!(lsq(array![0.0, 2.0], array![0.25]).is_err());
    assert!(lsq(array![0.0, 0.0], array![0.25]).is_err());
}

/// The raw `regrid` port on the inputs where SciPy's `fpregr` (odd kx, `onlyxknots` branch)
/// returns a non-monotone y-knot vector (values read from the reference table, produced by
/// SciPy).  The defect leaves `nrdaty` / `fpinty` describing the old knots, so the next knot
/// is chosen by comparing residual sums of order 1e-31 (rounding noise): for s = 0.01 the port
/// reproduces SciPy's knots, coefficients and residual exactly — the error that
/// `RectBivariateSpline::new` reports there is SciPy's defect, not a port error; for
/// s = 0.003 the noise-driven choice differs, the port inserts a repeated knot, the residual
/// becomes NaN and the port reports the breakdown (`BREAKDOWN`) where SciPy returns its
/// invalid spline.
#[test]
fn regrid_port_reproduces_scipy_defect() {
    let data: serde_json::Value = serde_json::from_str(include_str!(
        "../../tests/data/bivariate_smoothing_reference.json"
    ))
    .expect("reference JSON");
    let num = |v: &serde_json::Value| -> f64 {
        v.as_str()
            .and_then(|s| s.parse::<f64>().ok())
            .expect("number string")
    };
    let floats = |v: &serde_json::Value, key: &str| -> Vec<f64> {
        v[key].as_array().expect("array").iter().map(num).collect()
    };
    let cases = data["rect_scipy_defect"].as_array().expect("section");
    assert_eq!(cases.len(), 2);
    for case in cases {
        let name = case["name"].as_str().expect("name");
        let x = floats(case, "x");
        let y = floats(case, "y");
        let z = floats(case, "z");
        let kx = case["kx"].as_u64().expect("kx") as usize;
        let ky = case["ky"].as_u64().expect("ky") as usize;
        let s = num(&case["s"]);
        let b = [x[0], x[x.len() - 1], y[0], y[y.len() - 1]];
        let fit = regrid::regrid(&x, &y, &z, b, kx, ky, s, 20);
        let (tx, ty, c, fp) = (
            floats(case, "tx"),
            floats(case, "ty"),
            floats(case, "c"),
            num(&case["fp"]),
        );
        assert!(
            ty.windows(2).any(|w| w[1] < w[0]),
            "{name}: SciPy's ty is unsorted"
        );
        if s == 0.003 {
            assert_eq!(fit.ier, regrid::BREAKDOWN, "{name}");
            continue;
        }
        assert_eq!(fit.tx, tx, "{name}");
        assert_eq!(fit.ty, ty, "{name}");
        assert_eq!(fit.c.len(), c.len());
        let scale = z.iter().fold(0.0_f64, |m, v| m.max(v.abs()));
        for (g, w) in fit.c.iter().zip(c.iter()) {
            // the smoothing-path tolerance of tests/bivariate_reference.rs
            assert!(
                (g - w).abs() <= 1e-9 * scale.max(w.abs()),
                "{name}: {g} vs {w}"
            );
        }
        assert!(
            (fit.fp - fp).abs() <= 1e-9 * fp.max(s),
            "{name}: fp {} vs {fp}",
            fit.fp
        );
    }
}
