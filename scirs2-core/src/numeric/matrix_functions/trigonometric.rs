//! Trigonometric and hyperbolic functions and their inverses.

use super::roots_and_logarithm::{log_triangular, real_result, sqrt_triangular};
use super::{
    add_identity, check, expm, expm_complex, is_diagonal, norm1, on_diagonal, solve,
    MatrixFunctionError, MatrixFunctionResult,
};
use ::ndarray::{Array2, ArrayView2};
use num_complex::Complex64;
use std::f64::consts::FRAC_PI_2;

type C = Complex64;
const ONE: C = C::new(1.0, 0.0);
const I: C = C::new(0.0, 1.0);

/// Up to this norm the Taylor series are used: they have no cancellation there and keep the
/// digits of small matrices, which the formulas with the exponential lose.
const SERIES_NORM: f64 = 1.0;

/// The even and the odd part of the exponential series, `sum A^2k s^k / (2k)!` and
/// `sum A^(2k+1) s^k / (2k+1)!`: cosine and sine for `s = -1`, their hyperbolic forms for 1.
fn series(a: &Array2<f64>, sign: f64) -> (Array2<f64>, Array2<f64>) {
    let square = a.dot(a) * sign;
    let mut even_term = Array2::<f64>::eye(a.nrows());
    let mut odd_term = a.clone();
    let (mut even, mut odd) = (even_term.clone(), odd_term.clone());
    // 1 / 21! < 2^-65
    for k in 1..=10 {
        let k2 = f64::from(2 * k);
        even_term = even_term.dot(&square) / (k2 * (k2 - 1.0));
        odd_term = odd_term.dot(&square) / (k2 * (k2 + 1.0));
        even += &even_term;
        odd += &odd_term;
    }
    (even, odd)
}

/// Cosine and sine
fn cos_sin(a: &ArrayView2<f64>) -> Result<(Array2<f64>, Array2<f64>), MatrixFunctionError> {
    check(a)?;
    let owned = a.to_owned();
    if is_diagonal(&owned) {
        return Ok((on_diagonal(&owned, f64::cos), on_diagonal(&owned, f64::sin)));
    }
    if norm1(&owned) <= SERIES_NORM {
        return Ok(series(&owned, -1.0));
    }
    // exp(iA) = cos(A) + i sin(A), and both are real
    let e = expm_complex(&a.mapv(|x| C::new(0.0, x)).view())?;
    Ok((e.mapv(|z| z.re), e.mapv(|z| z.im)))
}

/// Hyperbolic cosine and sine
fn cosh_sinh(a: &ArrayView2<f64>) -> Result<(Array2<f64>, Array2<f64>), MatrixFunctionError> {
    check(a)?;
    let owned = a.to_owned();
    if is_diagonal(&owned) {
        return Ok((
            on_diagonal(&owned, f64::cosh),
            on_diagonal(&owned, f64::sinh),
        ));
    }
    if norm1(&owned) <= SERIES_NORM {
        return Ok(series(&owned, 1.0));
    }
    let plus = expm(a)? * 0.5;
    let minus = expm(&(-&owned).view())? * 0.5;
    Ok((&plus + &minus, plus - minus))
}

/// Cosine of a real matrix.
///
/// # Errors
///
/// If the matrix is not square or not finite.
pub fn cosm(a: &ArrayView2<f64>) -> MatrixFunctionResult<f64> {
    Ok(cos_sin(a)?.0)
}

/// Sine of a real matrix.
///
/// # Errors
///
/// If the matrix is not square or not finite.
pub fn sinm(a: &ArrayView2<f64>) -> MatrixFunctionResult<f64> {
    Ok(cos_sin(a)?.1)
}

/// Tangent of a real matrix, `cos(A)^-1 sin(A)`.
///
/// # Errors
///
/// If the cosine is singular, or if the matrix is not square or not finite.
pub fn tanm(a: &ArrayView2<f64>) -> MatrixFunctionResult<f64> {
    let (cos, sin) = cos_sin(a)?;
    if is_diagonal(&a.to_owned()) {
        return Ok(on_diagonal(&a.to_owned(), f64::tan));
    }
    solve(cos, sin).ok_or(MatrixFunctionError::Undefined {
        function: "tangent",
        reason: "the cosine is singular",
    })
}

/// Hyperbolic cosine of a real matrix.
///
/// # Errors
///
/// If the matrix is not square or not finite.
pub fn coshm(a: &ArrayView2<f64>) -> MatrixFunctionResult<f64> {
    Ok(cosh_sinh(a)?.0)
}

/// Hyperbolic sine of a real matrix.
///
/// # Errors
///
/// If the matrix is not square or not finite.
pub fn sinhm(a: &ArrayView2<f64>) -> MatrixFunctionResult<f64> {
    Ok(cosh_sinh(a)?.1)
}

/// Hyperbolic tangent of a real matrix, `cosh(A)^-1 sinh(A)`.
///
/// # Errors
///
/// If the hyperbolic cosine is singular, or if the matrix is not square or not finite.
pub fn tanhm(a: &ArrayView2<f64>) -> MatrixFunctionResult<f64> {
    check(a)?;
    let owned = a.to_owned();
    if is_diagonal(&owned) {
        return Ok(on_diagonal(&owned, f64::tanh));
    }
    let singular = MatrixFunctionError::Undefined {
        function: "hyperbolic tangent",
        reason: "the hyperbolic cosine is singular",
    };
    // Beyond this norm cosh and sinh are nearly singular or leave the range of f64:
    // tanh(2X) = 2 (I + tanh(X)^2)^-1 tanh(X)
    let doublings = (norm1(&owned) / 8.0).log2().ceil().clamp(0.0, 1100.0) as i32;
    let half = doublings / 2;
    let scaled = owned * 0.5_f64.powi(half) * 0.5_f64.powi(doublings - half);
    let (cosh, sinh) = cosh_sinh(&scaled.view())?;
    let mut x = solve(cosh, sinh).ok_or_else(|| singular.clone())?;
    for _ in 0..doublings {
        x = solve(add_identity(x.dot(&x), 1.0), x * 2.0).ok_or_else(|| singular.clone())?;
    }
    Ok(x)
}

/// `sum c_k A^(2k+1)` for matrices with a norm up to 1/8
fn odd_series(a: &Array2<f64>, coefficient: impl Fn(i32) -> f64) -> Array2<f64> {
    let square = a.dot(a);
    let mut power = a.clone();
    let mut sum = a.clone();
    // (1/8)^2k < 2^-54 from k = 9 on
    for k in 1..=9 {
        power = power.dot(&square);
        sum.scaled_add(coefficient(k), &power);
    }
    sum
}

const INVERSE_SERIES_NORM: f64 = 0.125;

/// Principal arctangent of a real matrix.
///
/// # Errors
///
/// [`MatrixFunctionError::Undefined`] if `i` or `-i` is an eigenvalue,
/// [`MatrixFunctionError::NoRealResult`] if an eigenvalue lies on the imaginary axis beyond
/// them, and the errors for matrices that are not square or not finite.
pub fn atanm(a: &ArrayView2<f64>) -> MatrixFunctionResult<f64> {
    check(a)?;
    let owned = a.to_owned();
    if is_diagonal(&owned) {
        return Ok(on_diagonal(&owned, f64::atan));
    }
    if norm1(&owned) <= INVERSE_SERIES_NORM {
        let alternating = |k: i32| if k % 2 == 0 { 1.0 } else { -1.0 };
        return Ok(odd_series(&owned, |k| {
            alternating(k) / f64::from(2 * k + 1)
        }));
    }
    let excluded = |z: C, level: f64| z.re.abs() <= level && z.im.abs() > 1.0 + level;
    real_result(a, "arctangent", &excluded, &|t, level| {
        let log = |z: Array2<C>| {
            log_triangular(&add_identity(z, ONE), level).map_err(|_| {
                MatrixFunctionError::Undefined {
                    function: "arctangent",
                    reason: "i or -i is an eigenvalue",
                }
            })
        };
        let plus = log(t.mapv(|z| z * I))?;
        let minus = log(t.mapv(|z| -z * I))?;
        Ok((minus - plus).mapv(|z| z * I * 0.5))
    })
}

fn beyond_one(z: C, level: f64) -> bool {
    z.re.abs() > 1.0 + level && z.im.abs() <= level
}

/// `asin(T) = -i log(i T + (I - T^2)^(1/2))`
fn asin_triangular(t: &Array2<C>, level: f64) -> MatrixFunctionResult<C> {
    let root = sqrt_triangular(&add_identity(t.dot(t).mapv(|z| -z), ONE), level)?;
    let x = log_triangular(&(t.mapv(|z| z * I) + root), level)?;
    Ok(x.mapv(|z| -z * I))
}

/// Principal arcsine of a real matrix.
///
/// # Errors
///
/// [`MatrixFunctionError::NoRealResult`] if a real eigenvalue lies outside of `[-1, 1]`,
/// [`MatrixFunctionError::Undefined`] if 1 or -1 is a defective eigenvalue, and the errors for
/// matrices that are not square or not finite.
pub fn asinm(a: &ArrayView2<f64>) -> MatrixFunctionResult<f64> {
    check(a)?;
    let owned = a.to_owned();
    if norm1(&owned) <= INVERSE_SERIES_NORM {
        // (2k)! / (4^k k!^2 (2k + 1))
        let coefficient = |k: i32| {
            (1..=k).fold(1.0, |c, i| c * f64::from(2 * i - 1) / f64::from(2 * i))
                / f64::from(2 * k + 1)
        };
        return Ok(odd_series(&owned, coefficient));
    }
    real_result(a, "arcsine", &beyond_one, &|t, level| {
        if is_diagonal(t) {
            return Ok(on_diagonal(t, |z| C::from(z.re.clamp(-1.0, 1.0).asin())));
        }
        asin_triangular(t, level)
    })
}

/// Principal arccosine of a real matrix, `pi/2 I - asin(A)`.
///
/// # Errors
///
/// As [`asinm`].
pub fn acosm(a: &ArrayView2<f64>) -> MatrixFunctionResult<f64> {
    real_result(a, "arccosine", &beyond_one, &|t, level| {
        if is_diagonal(t) {
            return Ok(on_diagonal(t, |z| C::from(z.re.clamp(-1.0, 1.0).acos())));
        }
        let asin = asin_triangular(t, level)?;
        Ok(add_identity(asin.mapv(|z| -z), C::from(FRAC_PI_2)))
    })
}
