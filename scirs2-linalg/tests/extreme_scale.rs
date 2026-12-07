//! `svd`, `eigh` and `lstsq` at extreme scales.
//!
//! Every decomposition must either fail with an error or return finite
//! factors that are accurate to a small multiple of machine precision
//! relative to the size of the input, wherever the input lies in the
//! floating-point range: entries from subnormal up to near overflow, graded
//! rows or columns spanning 300 decades, and non-finite input (which must be
//! an `Err`).
//!
//! The checks are computed in "normalised" coordinates: the input and the
//! returned singular values / eigenvalues are multiplied by the same exact
//! power of two that brings `max |a_ij|` into `[0.5, 1)`, so the test's own
//! arithmetic never overflows or works in the subnormal range.

use scirs2_core::ndarray::{s, Array1, Array2, ScalarOperand};
use scirs2_core::numeric::{Float, NumAssign};
use scirs2_linalg::{eigh, lstsq, svd};
use std::fmt::Debug;
use std::iter::Sum;

trait Real: Float + NumAssign + Sum + Send + Sync + ScalarOperand + Debug + 'static {}
impl<T: Float + NumAssign + Sum + Send + Sync + ScalarOperand + Debug + 'static> Real for T {}

/// Deterministic uniform(-0.5, 0.5) matrix (xorshift).
fn uniform(m: usize, n: usize, seed: u64) -> Array2<f64> {
    let mut state = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
    Array2::from_shape_fn((m, n), |_| {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        (state >> 11) as f64 / (1u64 << 53) as f64 - 0.5
    })
}

fn cast<F: Real>(a: &Array2<f64>) -> Array2<F> {
    a.mapv(|x| F::from(x).unwrap_or_else(F::nan))
}

fn c<F: Real>(x: f64) -> F {
    F::from(x).unwrap_or_else(F::nan)
}

/// `x * 2^k`, exact whenever the result is a normal number (two steps, so
/// `2^k` itself never has to be representable).
fn mul_pow2<F: Real>(x: F, k: i32) -> F {
    let two = F::one() + F::one();
    let h = k / 2;
    x * two.powi(h) * two.powi(k - h)
}

/// `k` with `max_abs(a) * 2^k` in `[0.5, 1)` (0 for an all-zero `a`).
fn normaliser<F: Real>(a: &Array2<F>) -> i32 {
    let amax = a.iter().fold(F::zero(), |acc, &x| acc.max(x.abs()));
    if amax == F::zero() {
        return 0;
    }
    let mut k = -(amax.log2().floor().to_i32().unwrap_or(0)) - 1;
    while mul_pow2(amax, k) >= F::one() {
        k -= 1;
    }
    while mul_pow2(amax, k) < c::<F>(0.5) {
        k += 1;
    }
    k
}

fn max_abs<F: Real>(a: &Array2<F>) -> F {
    a.iter().fold(F::zero(), |acc, &x| acc.max(x.abs()))
}

fn all_finite<'a, F: Real>(it: impl IntoIterator<Item = &'a F>) -> bool {
    it.into_iter().all(|x| x.is_finite())
}

/// max |QᵀQ - I| over the columns of `q`.
fn orthogonality<F: Real>(q: &Array2<F>) -> F {
    let g = q.t().dot(q);
    let mut worst = F::zero();
    for ((i, j), &x) in g.indexed_iter() {
        let target = if i == j { F::one() } else { F::zero() };
        worst = worst.max((x - target).abs());
    }
    worst
}

/// Checks of one SVD; returns the singular values in normalised units.
fn check_svd<F: Real>(label: &str, a: &Array2<F>, full: bool) -> Array1<F> {
    let (m, n) = a.dim();
    let k = m.min(n);
    let (u, sv, vt) = match svd(&a.view(), full, None) {
        Ok(r) => r,
        Err(e) => panic!("{label}: svd failed: {e}"),
    };
    assert!(
        all_finite(u.iter()) && all_finite(sv.iter()) && all_finite(vt.iter()),
        "{label}: non-finite factors"
    );
    assert_eq!(sv.len(), k, "{label}: number of singular values");
    assert_eq!(u.dim(), (m, if full { m } else { k }), "{label}: U shape");
    assert_eq!(vt.dim(), (if full { n } else { k }, n), "{label}: Vt shape");
    for w in sv.windows(2) {
        assert!(w[0] >= w[1], "{label}: singular values not descending");
    }
    assert!(
        sv.iter().all(|&x| x >= F::zero()),
        "{label}: negative singular value"
    );

    let eps = F::epsilon();
    let dim = c::<F>(m.max(n) as f64);
    let orth_tol = c::<F>(50.0) * eps * dim;
    let ou = orthogonality(&u);
    let ov = orthogonality(&vt.t().to_owned());
    assert!(ou <= orth_tol, "{label}: |UᵀU - I| = {ou:?}");
    assert!(ov <= orth_tol, "{label}: |VᵀV - I| = {ov:?}");

    // Reconstruction in normalised units. Subnormal singular values carry
    // an absolute rounding error of up to one subnormal unit each.
    let p = normaliser(a);
    let a_n = a.mapv(|x| mul_pow2(x, p));
    let s_n = sv.mapv(|x| mul_pow2(x, p));
    let mut us = u.slice(s![.., ..k]).to_owned();
    for j in 0..k {
        us.column_mut(j).mapv_inplace(|x| x * s_n[j]);
    }
    let rec = us.dot(&vt.slice(s![..k, ..]));
    let err = max_abs(&(&rec - &a_n));
    let subnormal_unit = mul_pow2(F::min_positive_value() * eps, p);
    let rec_tol = c::<F>(50.0) * dim * (eps * max_abs(&a_n) + subnormal_unit);
    assert!(
        err <= rec_tol,
        "{label}: |A - U S Vᵀ| = {err:?} (normalised), tolerance {rec_tol:?}"
    );
    s_n
}

/// Singular values of `base * scale` agree with `scale *` those of `base`
/// to `c eps sigma_max` (both in normalised units of the scaled matrix).
fn check_against_base<F: Real>(label: &str, base: &Array2<f64>, scale: f64) {
    let a: Array2<F> = cast(&base.mapv(|x| x * scale));
    let s_n = check_svd(label, &a, false);
    let p = normaliser(&a);
    // Reference: SVD of the unscaled base matrix, carried to the same units.
    let (_, s_ref, _) = svd(&cast::<F>(base).view(), false, None).expect("reference svd");
    let unit = c::<F>(scale);
    let s_ref_n: Vec<F> = s_ref
        .iter()
        .map(|&x| {
            // x * scale * 2^p without leaving the normal range.
            let q = normaliser(&Array2::from_elem((1, 1), unit));
            mul_pow2(x * mul_pow2(unit, q), p - q)
        })
        .collect();
    let smax = s_ref_n[0];
    for (j, (&got, &want)) in s_n.iter().zip(&s_ref_n).enumerate() {
        let tol = c::<F>(100.0) * F::epsilon() * c::<F>(base.nrows().max(base.ncols()) as f64);
        assert!(
            (got - want).abs() <= tol * smax,
            "{label}: sigma[{j}] = {got:?}, expected {want:?} (normalised)"
        );
    }
}

const F64_SCALES: [f64; 16] = [
    1e-300, 1e-250, 1e-200, 1e-170, 1e-156, 1e-150, 1e-100, 1e-20, 1.0, 1e20, 1e78, 1e100, 1e150,
    1e155, 1e200, 1e300,
];

#[test]
fn svd_f64_uniform_at_extreme_scales() {
    for (idx, &scale) in F64_SCALES.iter().enumerate() {
        for &(m, n) in &[(20, 20), (30, 20), (20, 30)] {
            let base = uniform(m, n, 100 + idx as u64);
            check_against_base::<f64>(&format!("f64 {m}x{n} x {scale:e}"), &base, scale);
        }
        let base = uniform(20, 12, 7);
        let a = base.mapv(|x| x * scale);
        check_svd(&format!("f64 20x12 x {scale:e}, full"), &a, true);
    }
}

#[test]
fn svd_f32_uniform_at_extreme_scales() {
    for (idx, &scale) in [
        1e-30, 1e-25, 1e-22, 1e-15, 1e-5, 1.0, 1e10, 1e15, 1e19, 1e20, 1e25, 1e30,
    ]
    .iter()
    .enumerate()
    {
        for &(m, n) in &[(20, 20), (25, 15), (15, 25)] {
            let base = uniform(m, n, 200 + idx as u64);
            check_against_base::<f32>(&format!("f32 {m}x{n} x {scale:e}"), &base, scale);
        }
    }
}

/// 60x60 with row (or column) `i` scaled by `10^(-300 i / 59)`.
fn graded(rows: bool) -> Array2<f64> {
    let n = 60;
    let mut a = uniform(n, n, 31);
    for i in 0..n {
        let g = 10f64.powf(-300.0 * i as f64 / (n - 1) as f64);
        if rows {
            a.row_mut(i).mapv_inplace(|x| x * g);
        } else {
            a.column_mut(i).mapv_inplace(|x| x * g);
        }
    }
    a
}

#[test]
fn svd_graded_rows_and_columns() {
    for rows in [true, false] {
        let a = graded(rows);
        let what = if rows { "rows" } else { "columns" };
        check_svd(&format!("60x60 graded {what}"), &a, false);
        check_svd(
            &format!("60x60 graded {what}, transposed"),
            &a.t().to_owned(),
            false,
        );
    }
}

#[test]
fn svd_widely_spread_diagonal() {
    let mut a = Array2::<f64>::zeros((3, 3));
    a[[0, 0]] = 1e200;
    a[[1, 1]] = 1.0;
    a[[2, 2]] = 1e-200;
    let s_n = check_svd("diag(1e200, 1, 1e-200)", &a, false);
    let (_, sv, _) = svd(&a.view(), false, None).expect("svd");
    // Relative accuracy for the singular values the normalised matrix can
    // represent; 1e-200 is 1e-400 relative to sigma_max, below the f64
    // range after normalisation, so only the absolute (backward-stable)
    // bound applies to it.
    assert!(((sv[0] - 1e200) / 1e200).abs() < 1e-15, "{sv:?}");
    assert!((sv[1] - 1.0).abs() < 1e-15, "{sv:?}");
    assert!(s_n[2] <= 1e-15 * s_n[0], "{sv:?}");

    // Mixed-scale 3x3 with a known spectrum: Q diag(1e150, 1e-10, 1e-150) Qᵀ
    // for an exactly orthogonal Q (a signed permutation).
    let mut q = Array2::<f64>::zeros((3, 3));
    q[[0, 2]] = 1.0;
    q[[1, 0]] = -1.0;
    q[[2, 1]] = 1.0;
    let d = Array2::from_diag(&Array1::from(vec![1e150, 1e-10, 1e-150]));
    let a = q.dot(&d).dot(&q.t());
    check_svd("Q diag(1e150, 1e-10, 1e-150) Qᵀ", &a, true);
    let (_, sv, _) = svd(&a.view(), false, None).expect("svd");
    assert!(((sv[0] - 1e150) / 1e150).abs() < 1e-15, "{sv:?}");
    assert!(((sv[1] - 1e-10) / 1e-10).abs() < 1e-15, "{sv:?}");
    assert!(((sv[2] - 1e-150) / 1e-150).abs() < 1e-15, "{sv:?}");
}

#[test]
fn svd_subnormal_entries() {
    for (scale, seed) in [(1e-310, 41u64), (5e-314, 42), (1e-320, 43)] {
        let a = uniform(20, 20, seed).mapv(|x| x * scale);
        assert!(a.iter().any(|&x| x != 0.0 && !x.is_normal()));
        check_svd(&format!("20x20 x {scale:e} (subnormal)"), &a, false);
    }
    let a = uniform(12, 9, 44).mapv(|x| (x * 1e-38) as f32);
    check_svd("f32 12x9 x 1e-38 (subnormal)", &a, true);
}

#[test]
fn svd_zero_matrix() {
    for &(m, n) in &[(4, 4), (6, 3), (3, 6)] {
        let a = Array2::<f64>::zeros((m, n));
        let s_n = check_svd(&format!("zeros {m}x{n}"), &a, true);
        assert!(s_n.iter().all(|&x| x == 0.0));
    }
}

#[test]
fn svd_non_finite_input_is_an_error() {
    for bad in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        for &(m, n) in &[(1, 1), (5, 5), (7, 4), (4, 7)] {
            let mut a = uniform(m, n, 3);
            a[[m / 2, n / 2]] = bad;
            assert!(
                svd(&a.view(), false, None).is_err(),
                "svd accepted {bad} in a {m}x{n} matrix"
            );
            assert!(
                scirs2_linalg::lapack::svd(&a.view(), true).is_err(),
                "lapack::svd accepted {bad} in a {m}x{n} matrix"
            );
        }
    }
}

/// Exactly symmetric 20x20 with known eigenvalues `lambda * scale`:
/// `Q diag(lambda) Qᵀ` built at scale 1, scaled entry-wise.
fn check_eigh<F: Real>(label: &str, base: &Array2<f64>, scale: f64) {
    let a: Array2<F> = cast(&base.mapv(|x| x * scale));
    let n = a.nrows();
    let (w, v) = match eigh(&a.view(), None) {
        Ok(r) => r,
        Err(e) => panic!("{label}: eigh failed: {e}"),
    };
    assert!(
        all_finite(w.iter()) && all_finite(v.iter()),
        "{label}: non-finite output"
    );
    for pair in w.windows(2) {
        // n >= 5: descending (the documented order for these sizes).
        assert!(pair[0] >= pair[1], "{label}: eigenvalues not descending");
    }
    let eps = F::epsilon();
    let dim = c::<F>(n as f64);
    let ov = orthogonality(&v);
    assert!(
        ov <= c::<F>(50.0) * eps * dim,
        "{label}: |VᵀV - I| = {ov:?}"
    );

    let p = normaliser(&a);
    let a_n = a.mapv(|x| mul_pow2(x, p));
    let w_n = w.mapv(|x| mul_pow2(x, p));
    let mut resid = a_n.dot(&v);
    for j in 0..n {
        for i in 0..n {
            resid[[i, j]] -= w_n[j] * v[[i, j]];
        }
    }
    let r = max_abs(&resid);
    let subnormal_unit = mul_pow2(F::min_positive_value() * eps, p);
    let tol = c::<F>(50.0) * dim * (eps + subnormal_unit);
    assert!(r <= tol, "{label}: |AV - VΛ| = {r:?} (normalised)");

    // Eigenvalues against the unscaled problem carried to the same units.
    let (w_ref, _) = eigh(&cast::<F>(base).view(), None).expect("reference eigh");
    let unit = c::<F>(scale);
    let q = normaliser(&Array2::from_elem((1, 1), unit));
    for (j, (&got, &x)) in w_n.iter().zip(w_ref.iter()).enumerate() {
        let want = mul_pow2(x * mul_pow2(unit, q), p - q);
        assert!(
            (got - want).abs() <= tol,
            "{label}: lambda[{j}] = {got:?}, expected {want:?} (normalised)"
        );
    }
}

fn symmetric(n: usize, seed: u64) -> Array2<f64> {
    let b = uniform(n, n, seed);
    let s = &b + &b.t();
    // Exactly symmetric by construction.
    s * 0.5
}

#[test]
fn eigh_f64_at_extreme_scales() {
    for (idx, &scale) in F64_SCALES.iter().enumerate() {
        check_eigh::<f64>(
            &format!("eigh f64 20x20 x {scale:e}"),
            &symmetric(20, 300 + idx as u64),
            scale,
        );
    }
    check_eigh::<f64>("eigh f64 8x8 x 1e160", &symmetric(8, 9), 1e160);
}

#[test]
fn eigh_f32_at_extreme_scales() {
    for (idx, &scale) in [1e-30, 1e-20, 1e-10, 1.0, 1e10, 1e20, 1e30]
        .iter()
        .enumerate()
    {
        check_eigh::<f32>(
            &format!("eigh f32 20x20 x {scale:e}"),
            &symmetric(20, 400 + idx as u64),
            scale,
        );
    }
}

#[test]
fn eigh_subnormal_and_non_finite() {
    let a = symmetric(10, 5).mapv(|x| x * 1e-310);
    let (w, v) = eigh(&a.view(), None).expect("eigh of a subnormal matrix");
    assert!(all_finite(w.iter()) && all_finite(v.iter()));
    assert!(orthogonality(&v) <= 50.0 * f64::EPSILON * 10.0);
    for bad in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        let mut a = symmetric(8, 6);
        a[[2, 5]] = bad;
        a[[5, 2]] = bad;
        assert!(eigh(&a.view(), None).is_err(), "eigh accepted {bad}");
    }
}

/// `lstsq` on `base * scale`: `x * scale` must match the solution of the
/// unscaled problem, the rank must be full, and the singular values must be
/// finite.
fn check_lstsq(label: &str, m: usize, n: usize, scale: f64, seed: u64) {
    let base = uniform(m, n, seed);
    let b = Array1::from_shape_fn(m, |i| ((i as f64) * 0.37).sin());
    let x_ref = lstsq(&base.view(), &b.view(), None).expect("reference lstsq");
    let a = base.mapv(|x| x * scale);
    let res = match lstsq(&a.view(), &b.view(), None) {
        Ok(r) => r,
        Err(e) => panic!("{label}: lstsq failed: {e}"),
    };
    assert_eq!(res.rank, m.min(n), "{label}: rank");
    assert!(all_finite(res.x.iter()) && all_finite(res.s.iter()));
    let x_ref_norm = x_ref.x.iter().fold(0.0_f64, |acc, &x| acc.max(x.abs()));
    for (j, (&got, &want)) in res.x.iter().zip(x_ref.x.iter()).enumerate() {
        let got_unscaled = got * scale;
        assert!(
            (got_unscaled - want).abs() <= 1e-10 * x_ref_norm,
            "{label}: x[{j}] * scale = {got_unscaled:e}, expected {want:e}"
        );
    }
    for (j, (&got, &want)) in res.s.iter().zip(x_ref.s.iter()).enumerate() {
        let want_scaled = want * scale;
        assert!(
            (got - want_scaled).abs() <= 1e-12 * x_ref.s[0] * scale,
            "{label}: s[{j}] = {got:e}, expected {want_scaled:e}"
        );
    }
}

#[test]
fn lstsq_at_extreme_scales() {
    for (idx, &scale) in [1e-170, 1e-120, 1e-20, 1e80, 1e120, 1e170]
        .iter()
        .enumerate()
    {
        check_lstsq(
            &format!("lstsq 30x10 x {scale:e}"),
            30,
            10,
            scale,
            50 + idx as u64,
        );
        check_lstsq(
            &format!("lstsq 10x30 x {scale:e}"),
            10,
            30,
            scale,
            60 + idx as u64,
        );
    }
}
