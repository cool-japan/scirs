//! The exponential: scaling and squaring with Padé approximants.

use super::{
    add_identity, block_derivative, check, is_diagonal, is_lower, is_upper, norm1, on_diagonal,
    solve, Element, MatrixFunctionError, MatrixFunctionResult,
};
use ::ndarray::{Array2, ArrayView2};
use num_complex::Complex64;

/// Degrees of the approximants and the largest scaled norm that each of them serves in double
/// precision (Higham 2005, table 2.3; 4.25 for degree 13 from Al-Mohy and Higham 2009).
const DEGREES: [(usize, f64); 5] = [
    (3, 1.495585217958292e-2),
    (5, 2.539398330063230e-1),
    (7, 9.504178996162932e-1),
    (9, 2.097847961257068),
    (13, 4.25),
];

/// Unit roundoff of `f64`
const UNIT: f64 = f64::EPSILON / 2.0;

/// Coefficients of the numerator of the `[m/m]` Padé approximant to the exponential, scaled
/// so that the last one is 1: `(2m - j)! / ((m - j)! j!)`. All of them are exact in `f64`.
fn pade_coefficients(m: usize) -> Vec<f64> {
    let mut b = vec![1.0_f64; m + 1];
    for j in (0..m).rev() {
        // b[j] / b[j + 1] = (2m - j) (j + 1) / (m - j)
        b[j] = b[j + 1] * ((2 * m - j) * (j + 1)) as f64 / (m - j) as f64;
    }
    b
}

/// 1-norm of the `k`-th power of the matrix of absolute values
fn norm_of_absolute_power<T: Element>(a: &Array2<T>, k: usize) -> f64 {
    let n = a.nrows();
    let mut v = vec![1.0_f64; n];
    for _ in 0..k {
        let mut w = vec![0.0_f64; n];
        for (row, vi) in a.rows().into_iter().zip(&v) {
            for (wj, x) in w.iter_mut().zip(row.iter()) {
                *wj += vi * x.modulus();
            }
        }
        v = w;
    }
    v.into_iter().fold(0.0, f64::max)
}

/// Number of additional halvings that the backward error bound asks for, if the powers of
/// `|A|` are much larger than those of `A` (the function `ell` of Al-Mohy and Higham 2009).
fn additional_halvings<T: Element>(a: &Array2<T>, m: usize) -> i32 {
    let norm = norm1(a);
    if norm == 0.0 {
        return 0;
    }
    // 1 / |c| = binomial(2m, m) * (2m + 1)! for the leading coefficient c of the error series
    let mut inverse = 1.0_f64;
    for i in 1..=m {
        inverse *= (m + i) as f64 / i as f64;
    }
    for i in 1..=2 * m + 1 {
        inverse *= i as f64;
    }
    let alpha = norm_of_absolute_power(a, 2 * m + 1) / norm / inverse;
    if alpha <= UNIT {
        return 0;
    }
    ((alpha / UNIT).log2() / (2 * m) as f64).ceil().max(0.0) as i32
}

/// `exp` from an even part `V` and an odd part `U`: `(V - U)^-1 (V + U) = I + 2 (V - U)^-1 U`.
/// The second form keeps the digits of small matrices.
fn quotient<T: Element>(u: Array2<T>, v: Array2<T>) -> Array2<T> {
    let n = u.nrows();
    let two = T::real(2.0);
    match solve(v - &u, u.mapv(|x| x * two)) {
        Some(x) => add_identity(x, T::one()),
        // The denominator is well conditioned for all norms allowed; only an overflow gets here.
        None => Array2::from_elem((n, n), T::real(f64::NAN)),
    }
}

/// Padé approximant of degree 3, 5, 7 or 9 from the even powers of `A`, `powers[k] = A^(2k+2)`
fn pade_low<T: Element>(a: &Array2<T>, powers: &[&Array2<T>], m: usize) -> Array2<T> {
    let b = pade_coefficients(m);
    let zero = Array2::from_elem(a.raw_dim(), T::zero());
    let mut odd = add_identity(zero.clone(), T::real(b[1]));
    let mut even = add_identity(zero, T::real(b[0]));
    for (k, p) in powers.iter().take(m / 2).enumerate() {
        odd.scaled_add(T::real(b[2 * k + 3]), p);
        even.scaled_add(T::real(b[2 * k + 2]), p);
    }
    quotient(a.dot(&odd), even)
}

/// Padé approximant of degree 13
fn pade13<T: Element>(a: &Array2<T>, a2: &Array2<T>, a4: &Array2<T>, a6: &Array2<T>) -> Array2<T> {
    let b = pade_coefficients(13);
    let combine = |c6: f64, c4: f64, c2: f64| {
        let mut x = a6.mapv(|y| y * T::real(c6));
        x.scaled_add(T::real(c4), a4);
        x.scaled_add(T::real(c2), a2);
        x
    };
    let odd = add_identity(
        a6.dot(&combine(b[13], b[11], b[9])) + combine(b[7], b[5], b[3]),
        T::real(b[1]),
    );
    let even = add_identity(
        a6.dot(&combine(b[12], b[10], b[8])) + combine(b[6], b[4], b[2]),
        T::real(b[0]),
    );
    quotient(a.dot(&odd), even)
}

/// `(e^a - e^b) / (a - b)`, accurate for close arguments
fn divided_difference<T: Element>(a: T, b: T) -> T {
    let half = (a - b) * T::real(0.5);
    let mean = (a + b) * T::real(0.5);
    if half.modulus() == 0.0 {
        mean.exponential()
    } else if half.modulus() < 1.0 {
        mean.exponential() * half.sinh() / half
    } else {
        (a.exponential() - b.exponential()) / (a - b)
    }
}

/// Replaces the diagonal and the first superdiagonal of `x`, the computed exponential of the
/// upper triangular matrix `t`, by their accurate values.
fn refresh_bidiagonal<T: Element>(x: &mut Array2<T>, t: &Array2<T>) {
    let n = t.nrows();
    for i in 0..n {
        x[[i, i]] = t[[i, i]].exponential();
        if i + 1 < n {
            x[[i, i + 1]] = t[[i, i + 1]] * divided_difference(t[[i, i]], t[[i + 1, i + 1]]);
        }
    }
}

fn expm_general<T: Element>(a: Array2<T>) -> Array2<T> {
    if is_diagonal(&a) {
        return on_diagonal(&a, T::exponential);
    }
    let triangular = is_upper(&a);
    if !triangular && is_lower(&a) {
        return expm_general(a.reversed_axes().as_standard_layout().to_owned())
            .reversed_axes()
            .as_standard_layout()
            .to_owned();
    }

    // Keeps the powers below from overflowing; the remaining norm is at most 2^40.
    let exponent = norm1(&a).log2();
    let first = if exponent > 40.0 {
        exponent.ceil() as i32 - 40
    } else {
        0
    };
    let scaled = |halvings: i32| -> Array2<T> {
        // in two steps, because 2^-halvings alone can underflow
        let half = halvings / 2;
        let (p, q) = (0.5_f64.powi(half), 0.5_f64.powi(halvings - half));
        a.mapv(|x| x * T::real(p) * T::real(q))
    };
    let b = scaled(first);

    let root = |x: &Array2<T>, k: i32| norm1(x).powf(1.0 / f64::from(k));
    let b2 = b.dot(&b);
    let b4 = b2.dot(&b2);
    let b6 = b4.dot(&b2);
    let b8 = b4.dot(&b4);
    let (d4, d6, d8) = (root(&b4, 4), root(&b6, 6), root(&b8, 8));
    if first == 0 {
        let bounds = [d4.max(d6), d4.max(d6), d6.max(d8), d6.max(d8)];
        for (&(m, limit), bound) in DEGREES.iter().zip(bounds) {
            if bound <= limit && additional_halvings(&b, m) == 0 {
                return pade_low(&b, &[&b2, &b4, &b6, &b8], m);
            }
        }
    }
    let d10 = root(&b4.dot(&b6), 10);
    let bound = d6.max(d8).min(d8.max(d10));
    let mut halvings = if bound > DEGREES[4].1 {
        (bound / DEGREES[4].1).log2().ceil() as i32
    } else {
        0
    };
    halvings += additional_halvings(&b.mapv(|x| x * T::real(0.5_f64.powi(halvings))), 13);

    let p = |k: i32| T::real(0.5_f64.powi(k * halvings));
    let mut x = pade13(
        &b.mapv(|y| y * p(1)),
        &b2.mapv(|y| y * p(2)),
        &b4.mapv(|y| y * p(4)),
        &b6.mapv(|y| y * p(6)),
    );
    let total = first + halvings;
    if triangular {
        refresh_bidiagonal(&mut x, &scaled(total));
    }
    for step in 1..=total {
        x = x.dot(&x);
        if triangular {
            refresh_bidiagonal(&mut x, &scaled(total - step));
        }
    }
    x
}

/// Exponential of a real matrix.
///
/// The relative error is of the order of the condition number of the exponential at `a` times
/// the unit roundoff. Elements that exceed the range of `f64` become infinite or NaN.
///
/// ```
/// use scirs2_core::ndarray::array;
/// use scirs2_core::numeric::matrix_functions::expm;
///
/// let e = expm(&array![[0.0, 1.0], [-1.0, 0.0]].view())?;
/// assert!((e[[0, 0]] - 1.0_f64.cos()).abs() < 1e-15);
/// assert!((e[[0, 1]] - 1.0_f64.sin()).abs() < 1e-15);
/// # Ok::<(), scirs2_core::numeric::matrix_functions::MatrixFunctionError>(())
/// ```
///
/// # Errors
///
/// If the matrix is not square or not finite.
pub fn expm(a: &ArrayView2<f64>) -> MatrixFunctionResult<f64> {
    check(a)?;
    Ok(expm_general(a.to_owned()))
}

/// Exponential of a complex matrix, see [`expm`].
///
/// # Errors
///
/// If the matrix is not square or not finite.
pub fn expm_complex(a: &ArrayView2<Complex64>) -> MatrixFunctionResult<Complex64> {
    check(a)?;
    Ok(expm_general(a.to_owned()))
}

/// Exponential of `a` and its Fréchet derivative in the direction `e`, from the exponential of
/// the block matrix `[[a, c e], [0, a]]`, where `c` keeps the second block small.
///
/// # Errors
///
/// If a matrix is not square or not finite, or if the two differ in size.
pub fn expm_frechet(
    a: &ArrayView2<f64>,
    e: &ArrayView2<f64>,
) -> Result<(Array2<f64>, Array2<f64>), MatrixFunctionError> {
    block_derivative(a, e, |block| Ok(expm_general(block)))
}
