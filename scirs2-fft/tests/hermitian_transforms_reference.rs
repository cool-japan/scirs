//! `rfft*`, `irfft*`, `hfft*` and `ihfft*` against the sums that define them,
//! for cut and padded lengths, all norms and all axes

use scirs2_core::ndarray::{Array2, ArrayD, Axis, IxDyn};
use scirs2_core::numeric::Complex64;
use scirs2_fft::{
    hfft, hfft2, hfftn, ihfft, ihfft2, ihfftn, irfft, irfft2, irfftn, rfft, rfft2, rfftn,
};
use std::f64::consts::TAU;

const NORMS: [Option<&str>; 4] = [None, Some("backward"), Some("ortho"), Some("forward")];

fn data(dims: &[usize]) -> ArrayD<Complex64> {
    let mut i = 0.0_f64;
    ArrayD::from_shape_simple_fn(IxDyn(dims), || {
        i += 1.0;
        Complex64::new((1.7 * i).sin() + 0.3, (i * i * 0.37).cos())
    })
}

/// One axis by the definition; `half` completes a Hermitian spectrum first.
fn sum(x: &ArrayD<Complex64>, axis: usize, n: usize, sign: f64, half: bool) -> ArrayD<Complex64> {
    let mut dims = x.shape().to_vec();
    dims[axis] = n;
    let mut out = ArrayD::zeros(IxDyn(&dims));
    for (from, mut to) in x
        .lanes(Axis(axis))
        .into_iter()
        .zip(out.lanes_mut(Axis(axis)))
    {
        let at = |j: usize| from.get(j).copied().unwrap_or_default();
        for (k, t) in to.iter_mut().enumerate() {
            *t = (0..n)
                .map(|j| {
                    let v = if !half {
                        at(j)
                    } else if j == 0 || 2 * j == n {
                        Complex64::new(at(j).re, 0.0)
                    } else if 2 * j < n {
                        at(j)
                    } else {
                        at(n - j).conj()
                    };
                    v * Complex64::cis(sign * TAU * ((j * k) % n) as f64 / n as f64)
                })
                .sum();
        }
    }
    out
}

fn factor(norm: Option<&str>, total: usize, forward: bool) -> f64 {
    let n = total as f64;
    match (norm, forward) {
        (Some("ortho"), _) => 1.0 / n.sqrt(),
        (Some("forward"), true) | (None | Some("backward"), false) => 1.0 / n,
        _ => 1.0,
    }
}

fn check(found: &ArrayD<Complex64>, exact: &ArrayD<Complex64>, what: &str) {
    assert_eq!(found.shape(), exact.shape(), "{what}");
    for (f, e) in found.iter().zip(exact) {
        assert!((f - e).norm() < 1e-11, "{what}: {f} instead of {e}");
    }
}

fn complex(x: &ArrayD<f64>) -> ArrayD<Complex64> {
    x.mapv(|v| Complex64::new(v, 0.0))
}

#[test]
fn one_dimension_cut_and_padded() {
    for m in 1..9 {
        let x = data(&[m]);
        let slice = x.as_slice().expect("slice");
        let real: Vec<f64> = slice.iter().map(|v| v.re).collect();
        let xr = complex(&x.mapv(|v| v.re));
        for n in 1..18 {
            let what = format!("{m} values, n = {n}");
            let d =
                |v: Vec<f64>| complex(&ArrayD::from_shape_vec(IxDyn(&[v.len()]), v).expect("s"));
            let c = |v: Vec<Complex64>| ArrayD::from_shape_vec(IxDyn(&[v.len()]), v).expect("s");
            let exact = sum(&x, 0, n, 1.0, true).mapv(|v| v / n as f64);
            check(&d(irfft(slice, Some(n)).expect("irfft")), &exact, &what);
            let exact = sum(&xr, 0, n, -1.0, false);
            let exact = exact.slice_axis(Axis(0), (..n / 2 + 1).into()).to_owned();
            check(&c(rfft(&real, Some(n)).expect("rfft")), &exact, &what);
            for norm in NORMS {
                let exact = sum(&x, 0, n, -1.0, true) * Complex64::from(factor(norm, n, true));
                check(&d(hfft(slice, Some(n), norm).expect("hfft")), &exact, &what);
                let exact = sum(&xr, 0, n, 1.0, false) * Complex64::from(factor(norm, n, false));
                check(
                    &c(ihfft(&real, Some(n), norm).expect("ihfft")),
                    &exact,
                    &what,
                );
            }
        }
    }
}

#[test]
fn two_dimensions() {
    for (r, c) in [(3, 3), (4, 5), (5, 2)] {
        let x = data(&[r, c]);
        let flat = x.clone().into_dimensionality().expect("2");
        let real: Array2<f64> = flat.mapv(|v: Complex64| v.re);
        let xr = complex(&real.clone().into_dyn());
        for shape in [(r, c), (3, 5), (6, 4), (2, 7), (4, 1)] {
            for axes in [(0, 1), (1, 0)] {
                // The lengths belong to the axes, as in SciPy.
                let total = shape.0 * shape.1;
                let pass = |x: &_, sign, half| {
                    let y = sum(x, axes.0, shape.0, sign, false);
                    sum(&y, axes.1, shape.1, sign, half)
                };
                for norm in NORMS {
                    let what = format!("{r}x{c}, {shape:?} {axes:?} {norm:?}");
                    let (s, a) = (Some(shape), Some(axes));
                    let (fw, bw) = (factor(norm, total, true), factor(norm, total, false));
                    let exact = pass(&x, 1.0, true) * Complex64::from(bw);
                    let y = irfft2(&flat.view(), s, a, norm).expect("irfft2");
                    check(&complex(&y.into_dyn()), &exact, &what);
                    let exact = pass(&x, -1.0, true) * Complex64::from(fw);
                    let y = hfft2(&flat.view(), s, a, norm).expect("hfft2");
                    check(&complex(&y.into_dyn()), &exact, &what);
                    let exact = pass(&xr, 1.0, false) * Complex64::from(bw);
                    let y = ihfft2(&real.view(), s, a, norm).expect("ihfft2");
                    check(&y.into_dyn(), &exact, &what);
                    let exact = pass(&xr, -1.0, false) * Complex64::from(fw);
                    let exact = exact
                        .slice_axis(Axis(axes.1), (..shape.1 / 2 + 1).into())
                        .to_owned();
                    let y = rfft2(&real.view(), s, a, norm).expect("rfft2");
                    check(&y.into_dyn(), &exact, &what);
                }
            }
        }
    }
}

#[test]
fn some_axes_of_three() {
    let x = data(&[3, 4, 5]);
    let xr = complex(&x.mapv(|v| v.re));
    let real = x.mapv(|v| v.re);
    for (axes, shape) in [
        (vec![1], vec![6]),
        (vec![2, 0], vec![5, 3]),
        (vec![0, 1, 2], vec![2, 5, 8]),
        (vec![1, 2], vec![4, 7]),
    ] {
        let total = shape.iter().product();
        let pass = |x: &ArrayD<Complex64>, sign, half| {
            let mut y = x.clone();
            for (i, (&a, &n)) in axes.iter().zip(&shape).enumerate() {
                y = sum(&y, a, n, sign, half && i + 1 == axes.len());
            }
            y
        };
        let (last, n) = (axes[axes.len() - 1], shape[shape.len() - 1]);
        for norm in NORMS {
            let what = format!("{axes:?} {shape:?} {norm:?}");
            let (s, a) = (Some(shape.clone()), Some(axes.clone()));
            let (fw, bw) = (factor(norm, total, true), factor(norm, total, false));
            let exact = pass(&x, 1.0, true) * Complex64::from(bw);
            let y = irfftn(&x.view(), s.clone(), a.clone(), norm, None, None).expect("irfftn");
            check(&complex(&y), &exact, &what);
            let exact = pass(&x, -1.0, true) * Complex64::from(fw);
            let y = hfftn(&x.view(), s.clone(), a.clone(), norm, None, None).expect("hfftn");
            check(&complex(&y), &exact, &what);
            let exact = pass(&xr, 1.0, false) * Complex64::from(bw);
            let y = ihfftn(&real.view(), s.clone(), a.clone(), norm, None, None).expect("ihfftn");
            check(&y, &exact, &what);
            let exact = pass(&xr, -1.0, false) * Complex64::from(fw);
            let exact = exact
                .slice_axis(Axis(last), (..n / 2 + 1).into())
                .to_owned();
            let y = rfftn(&real.view(), s, a, norm, None, None).expect("rfftn");
            check(&y, &exact, &what);
            let back = irfftn(
                &y.view(),
                Some(shape.clone()),
                Some(axes.clone()),
                norm,
                None,
                None,
            )
            .expect("irfftn");
            let same = back.shape() == real.shape();
            assert!(!same || (&back - &real).iter().all(|v| v.abs() < 1e-12));
        }
    }
}

/// Values of SciPy 1.x
#[test]
fn values_of_scipy() {
    // scipy.fft.hfft([0, .5, 0, 0, 0], 8) is a cosine of amplitude 1.
    let y = hfft(&[0.0, 0.5, 0.0, 0.0, 0.0], Some(8), None).expect("hfft");
    for (k, v) in y.iter().enumerate() {
        assert!((v - (TAU * k as f64 / 8.0).cos()).abs() < 1e-15);
    }
    // scipy.fft.irfft([1, 2+1j, 3-1j, 4], 4) and (.., 9)
    let c = |re, im| Complex64::new(re, im);
    let x = [c(1.0, 0.0), c(2.0, 1.0), c(3.0, -1.0), c(4.0, 0.0)];
    let y = irfft(&x, Some(4)).expect("irfft");
    for (f, e) in y.iter().zip([2.0, -1.0, 0.0, 0.0]) {
        assert!((f - e).abs() < 1e-15, "{f} {e}");
    }
}

#[test]
fn impossible_requests_are_errors() {
    let x = data(&[2, 3]);
    assert!(irfft(&[1.0], None).is_err());
    assert!(irfft::<f64>(&[], Some(4)).is_err());
    assert!(hfft(&[1.0], Some(0), None).is_err());
    assert!(hfft(&[1.0], None, Some("other")).is_err());
    assert!(irfftn(&x.view(), None, Some(vec![2]), None, None, None).is_err());
    assert!(hfftn(&x.view(), None, Some(vec![1, 1]), None, None, None).is_err());
    assert!(irfftn(&x.view(), Some(vec![1; 3]), None, None, None, None).is_err());
}
