//! Bit-identity of the plain fast paths and the extended-exponent paths of the B-spline code:
//! basis values, local derivatives, definite integrals (every extrapolation mode), for degrees
//! 0..=5, `f32` and `f64`, on ordinary and awkward knot vectors.

use scirs2_core::ndarray::{Array1, ArrayView1};
use scirs2_core::numeric::{Float, FromPrimitive};
use std::fmt::{Debug, Display};
use std::ops::{AddAssign, DivAssign, MulAssign, RemAssign, SubAssign};

use super::core::{basis_values, basis_values_ext, find_interval, BSpline};
use super::extended::PlainGuard;
use super::range_safe::de_boor_window_plain;
use super::types::ExtrapolateMode;
use crate::error::InterpolateResult;

/// Knot vectors (as `f64`) for degree `k`: clamped uniform, clamped geometric, an interior
/// knot of multiplicity `k`, unclamped uniform, clustered gaps, and the clamped uniform vector
/// scaled by 1e-30, 1e30, 2^-1060 (subnormal gaps: the extended path) and 2^1000.
fn knot_vectors(k: usize) -> Vec<Vec<f64>> {
    let interior = 7usize;
    let clamp = |inner: Vec<f64>| -> Vec<f64> {
        let first = inner[0];
        let last = inner[inner.len() - 1];
        let mut t = vec![first; k];
        t.extend(inner);
        t.extend(std::iter::repeat_n(last, k));
        t
    };
    let uniform: Vec<f64> = (0..=interior).map(|i| i as f64).collect();
    let mut geometric = vec![0.0];
    for i in 0..interior {
        let last = geometric[geometric.len() - 1];
        geometric.push(last + 1.3f64.powi(i as i32));
    }
    let mut repeated = uniform.clone();
    if k > 1 {
        for _ in 1..k {
            repeated.push(3.0);
        }
        repeated.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    }
    let unclamped: Vec<f64> = (0..interior + 2 * k + 1)
        .map(|i| -1.0 + 0.5 * i as f64)
        .collect();
    let mut clustered = vec![0.0];
    for i in 0..interior {
        let last = clustered[clustered.len() - 1];
        clustered.push(last + 10f64.powi(-6 + (3 * i as i32) % 10));
    }
    let base = clamp(uniform.clone());
    let mut out = vec![
        base.clone(),
        clamp(geometric),
        clamp(repeated),
        unclamped,
        clamp(clustered),
    ];
    for scale in [1e-30, 1e30, (2f64).powi(-1060), (2f64).powi(1000)] {
        out.push(base.iter().map(|v| v * scale).collect());
    }
    out
}

/// Query points: every knot, its neighbours at a relative distance of 1e-12, the midpoints,
/// and points outside the base interval (near and far).
fn queries(t: &[f64]) -> Vec<f64> {
    let mut q = Vec::new();
    let span = t[t.len() - 1] - t[0];
    for w in t.windows(2) {
        q.push(w[0]);
        q.push(w[0] + 1e-12 * span);
        q.push(w[0] - 1e-12 * span);
        q.push(0.5 * (w[0] + w[1]));
    }
    q.push(t[t.len() - 1]);
    for f in [0.01, 0.5, 3.0, 40.0] {
        q.push(t[0] - f * span);
        q.push(t[t.len() - 1] + f * span);
    }
    q
}

fn cast<T: Float + FromPrimitive>(v: &[f64]) -> Option<Vec<T>> {
    v.iter().map(|&x| T::from_f64(x)).collect()
}

fn same<T: Float>(a: &InterpolateResult<T>, b: &InterpolateResult<T>) -> bool {
    match (a, b) {
        (Ok(x), Ok(y)) => x.integer_decode() == y.integer_decode() || (x.is_nan() && y.is_nan()),
        (Err(e), Err(f)) => std::mem::discriminant(e) == std::mem::discriminant(f),
        _ => false,
    }
}

/// (comparisons, mismatches) for one floating-point type
fn sweep<T>() -> (usize, Vec<String>)
where
    T: Float
        + FromPrimitive
        + Debug
        + Display
        + AddAssign
        + SubAssign
        + MulAssign
        + DivAssign
        + RemAssign,
{
    let mut count = 0usize;
    let mut bad = Vec::new();
    let modes = [
        ExtrapolateMode::Extrapolate,
        ExtrapolateMode::Nan,
        ExtrapolateMode::Periodic,
        ExtrapolateMode::Error,
    ];
    for k in 0..=5usize {
        for (set, t64) in knot_vectors(k).into_iter().enumerate() {
            let Some(t) = cast::<T>(&t64) else { continue };
            if t.iter().any(|v| !v.is_finite()) || t.windows(2).any(|w| w[1] < w[0]) {
                continue;
            }
            let n = t.len() - k - 1;
            let c64: Vec<f64> = (0..n)
                .map(|i| (0.7 * i as f64).sin() * 3.0 + if i % 2 == 0 { 0.5 } else { -1.25 })
                .collect();
            let Some(c) = cast::<T>(&c64) else { continue };
            let tv = Array1::from_vec(t.clone());
            let cv = Array1::from_vec(c);
            let q: Vec<T> = queries(&t64)
                .iter()
                .filter_map(|&v| T::from_f64(v))
                .filter(|v| v.is_finite())
                .collect();
            let view: ArrayView1<T> = tv.view();
            // basis values
            for &x in &q {
                let span = find_interval(&view, k, x);
                count += 1;
                let a = basis_values(&view, k, span, x);
                let b = basis_values_ext(&view, k, span, x);
                let equal = a.iter().zip(&b).all(|(p, r)| {
                    p.integer_decode() == r.integer_decode() || (p.is_nan() && r.is_nan())
                });
                if !equal {
                    bad.push(format!("basis k={k} set={set} x={x:?}: {a:?} vs {b:?}"));
                }
            }
            for mode in modes {
                let Ok(spline) = BSpline::new(&tv.view(), &cv.view(), k, mode) else {
                    continue;
                };
                if mode == ExtrapolateMode::Extrapolate && k > 0 {
                    // values: evaluate's plain de Boor, the guarded plain recurrence and the
                    // extended one agree bit for bit wherever the guard holds
                    for &x in &q {
                        let interval = spline.interval_of(x);
                        let nc = spline.c.len();
                        let idx = interval.saturating_sub(k).min(nc - k - 1);
                        let mut w: Vec<T> = (0..=k).map(|i| spline.c[idx + i]).collect();
                        let mut g = PlainGuard::new();
                        let plain =
                            de_boor_window_plain(&mut g, &spline.t.view(), k, idx, &mut w, x);
                        if !(g.ok && plain.is_finite()) {
                            continue;
                        }
                        count += 1;
                        let plain = PlainGuard::out(plain);
                        let ext = spline.de_boor_extended(interval, x).to_float();
                        let eval = spline.evaluate(x);
                        let ok = plain.integer_decode() == ext.integer_decode()
                            && matches!(eval, Ok(v) if PlainGuard::out(v).integer_decode() == plain.integer_decode());
                        if !ok {
                            bad.push(format!(
                                "value k={k} set={set} x={x:?}: plain {plain:?}, extended {ext:?}, evaluate {eval:?}"
                            ));
                        }
                    }
                }
                if mode == ExtrapolateMode::Extrapolate {
                    for &x in &q {
                        for nu in 1..=k + 1 {
                            count += 1;
                            let a = spline.derivative_local_with(x, nu, true);
                            let b = spline.derivative_local_with(x, nu, false);
                            if !same(&a, &b) {
                                bad.push(format!(
                                    "derivative k={k} set={set} nu={nu} x={x:?}: {a:?} vs {b:?}"
                                ));
                            }
                        }
                    }
                }
                // integration bounds: pairs of queries (every third), equal and reversed
                let picks: Vec<T> = q.iter().copied().step_by(3).collect();
                for &a in &picks {
                    for &b in picks.iter().chain(std::iter::once(&a)) {
                        count += 1;
                        let p = spline.integrate_with(a, b, true);
                        let r = spline.integrate_with(a, b, false);
                        if !same(&p, &r) {
                            bad.push(format!(
                                "integrate k={k} set={set} {mode:?} [{a:?}, {b:?}]: {p:?} vs {r:?}"
                            ));
                        }
                    }
                }
            }
        }
    }
    (count, bad)
}

#[test]
fn plain_and_extended_paths_give_the_same_bits() {
    let (n64, bad64) = sweep::<f64>();
    let (n32, bad32) = sweep::<f32>();
    println!("bit-identity of the plain fast paths: f64 {n64} comparisons, f32 {n32}");
    let bad: Vec<String> = bad64.into_iter().chain(bad32).collect();
    for b in bad.iter().take(20) {
        println!("  MISMATCH {b}");
    }
    assert!(n64 > 10_000 && n32 > 10_000, "sweep too small");
    assert!(bad.is_empty(), "{} mismatches", bad.len());
}

/// The guard at its lower edge: a quotient whose exact value is half a quantum below the
/// smallest normal number is rounded up to that number in plain arithmetic and kept below it
/// by the extended exponent, and the next division carries the difference into the result.
/// (A verification pass: the second derivative below was `2^-722` on the plain path and
/// `(1 − 2^-53) 2^-722` on the extended one; the guard accepted a result *equal* to the
/// smallest normal number.)
#[test]
fn a_result_rounded_up_to_the_smallest_normal_number_takes_the_extended_path() {
    let t = Array1::from(vec![
        -2.0_f64,
        -1.0,
        0.0,
        2.0_f64.powi(-300),
        2.0_f64.powi(600),
        2.0_f64.powi(601),
    ]);
    // (2 − 2^-52) 2^-424: the first-level quotient 2 c / (t4 − t2) is (1 − 2^-53) 2^-1022
    let last = (2.0 - f64::EPSILON) * 2.0_f64.powi(-424);
    let c = Array1::from(vec![0.0, 0.0, last]);
    let spline =
        BSpline::new(&t.view(), &c.view(), 2, ExtrapolateMode::Extrapolate).expect("spline");
    let exact = (1.0 - f64::EPSILON / 2.0) * 2.0_f64.powi(-722);
    for x in [2.0_f64.powi(-301), 0.0] {
        let plain_first = spline.derivative(x, 2).expect("derivative");
        let extended = spline
            .derivative_local_with(x, 2, false)
            .expect("extended path");
        assert_eq!(
            extended.to_bits(),
            exact.to_bits(),
            "extended path at {x:e}"
        );
        assert_eq!(
            plain_first.to_bits(),
            exact.to_bits(),
            "derivative at {x:e}: {plain_first:e}"
        );
    }

    // the same tie in an integral: the correctly rounded exact value is 0x0020000000000001
    let t = Array1::from(vec![0.0_f64, 0.0, 2.0_f64.powi(-600), 2.0_f64.powi(-600)]);
    let c = Array1::from(vec![
        (2.0 - f64::EPSILON) * 2.0_f64.powi(-422),
        (1.0 + 3.0 * f64::EPSILON) * 2.0_f64.powi(-421),
    ]);
    let spline =
        BSpline::new(&t.view(), &c.view(), 1, ExtrapolateMode::Extrapolate).expect("spline");
    let integral = spline.integrate(0.0, 2.0_f64.powi(-600)).expect("integral");
    assert_eq!(integral.to_bits(), 0x0020_0000_0000_0001, "{integral:e}");

    // single precision: the second derivative whose exact bits are 0x147fffff
    let t = Array1::from(vec![
        -2.0_f32,
        -1.0,
        0.0,
        2.0_f32.powi(-40),
        2.0_f32.powi(60),
        2.0_f32.powi(61),
    ]);
    let below = f32::from_bits(2.0_f32.powi(-67).to_bits() - 1);
    let c = Array1::from(vec![0.0_f32, 0.0, below]);
    let spline =
        BSpline::new(&t.view(), &c.view(), 2, ExtrapolateMode::Extrapolate).expect("spline");
    let second = spline.derivative(2.0_f32.powi(-41), 2).expect("derivative");
    assert_eq!(second.to_bits(), 0x147f_ffff, "{second:e}");
}
