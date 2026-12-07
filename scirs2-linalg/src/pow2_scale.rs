//! Exact power-of-two scaling of matrices into a safe range.
//!
//! The dense kernels (`svd`, the symmetric eigensolver, `lstsq`) scale their
//! input by `2^k` so that `max |a_ij|` lies in `[0.5, 1)` before they start,
//! and undo the scaling on the singular values / eigenvalues / solution at
//! the end. Multiplying by a power of two is exact (unless the result is
//! subnormal), so this costs no accuracy, keeps every intermediate quantity
//! far from overflow and underflow, and is deterministic: results stay
//! bit-identical for every `workers` setting.

use scirs2_core::ndarray::{Array2, ArrayView2};
use scirs2_core::numeric::Float;

/// Largest power-of-two step applied in one multiplication. `2^60` and
/// `2^-60` are normal numbers in both `f32` and `f64`.
const STEP: i32 = 60;

/// `2^STEP`, built by exact doubling.
fn step_up<F: Float>() -> F {
    let mut p = F::one();
    for _ in 0..STEP {
        p = p + p;
    }
    p
}

/// `x * 2^k`. Each partial multiplication is by a representable power of
/// two, so the result is exact whenever it is a normal number (and is the
/// correctly or doubly rounded subnormal otherwise).
pub(crate) fn mul_pow2<F: Float>(x: F, k: i32) -> F {
    if k == 0 || x == F::zero() || !x.is_finite() {
        return x;
    }
    let up = step_up::<F>();
    let down = F::one() / up;
    let two = F::one() + F::one();
    let mut y = x;
    let mut k = k;
    while k > STEP {
        y = y * up;
        k -= STEP;
    }
    while k < -STEP {
        y = y * down;
        k += STEP;
    }
    // |k| <= STEP: 2^k is representable.
    y * two.powi(k)
}

/// The exponent `k` with `amax * 2^k` in `[0.5, 1)`, for a finite positive
/// `amax` (`None` for zero or non-finite `amax`).
pub(crate) fn unit_exponent<F: Float>(amax: F) -> Option<i32> {
    if amax <= F::zero() || !amax.is_finite() {
        return None;
    }
    // amax = mantissa * 2^exp exactly (also for subnormals).
    let (mantissa, exp, _) = amax.integer_decode();
    if mantissa == 0 {
        return None;
    }
    let bits = 64 - mantissa.leading_zeros() as i32;
    // amax is in [2^(exp + bits - 1), 2^(exp + bits)).
    let mut k = -(i32::from(exp) + bits);
    // Guard against any platform quirk of integer_decode.
    let half = F::one() / (F::one() + F::one());
    while mul_pow2(amax, k) >= F::one() {
        k -= 1;
    }
    while mul_pow2(amax, k) < half {
        k += 1;
    }
    Some(k)
}

/// `max |a_ij|`, or `None` if some entry is NaN or infinite.
pub(crate) fn finite_max_abs<F: Float>(a: &ArrayView2<F>) -> Option<F> {
    let mut amax = F::zero();
    for &x in a.iter() {
        if !x.is_finite() {
            return None;
        }
        amax = amax.max(x.abs());
    }
    Some(amax)
}

/// `a * 2^k` (a fresh row-major array).
pub(crate) fn scaled<F: Float>(a: &ArrayView2<F>, k: i32) -> Array2<F> {
    let mut out = Array2::<F>::zeros(a.raw_dim());
    out.zip_mut_with(a, |o, &x| *o = mul_pow2(x, k));
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn exponent_and_scaling_are_exact() {
        for &x in &[
            1.0f64,
            0.5,
            0.75,
            3.0,
            1e300,
            f64::MAX,
            1e-300,
            f64::MIN_POSITIVE,
            5e-324,
            1e-310,
        ] {
            let k = unit_exponent(x).expect("finite positive");
            let y = mul_pow2(x, k);
            assert!((0.5..1.0).contains(&y), "{x:e} -> {y:e} (k = {k})");
            assert_eq!(mul_pow2(y, -k), x, "{x:e} round trip");
        }
        for &x in &[1.0f32, 3e38, 1e-38, 1e-45, 7.0] {
            let k = unit_exponent(x).expect("finite positive");
            let y = mul_pow2(x, k);
            assert!((0.5..1.0).contains(&y), "{x:e} -> {y:e}");
            assert_eq!(mul_pow2(y, -k), x);
        }
        assert_eq!(unit_exponent(0.0f64), None);
        assert_eq!(unit_exponent(f64::NAN), None);
        assert_eq!(unit_exponent(f64::INFINITY), None);
    }
}
