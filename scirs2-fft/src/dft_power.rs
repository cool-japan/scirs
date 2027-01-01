//! Real powers of the unitary DFT matrix `F[j, k] = exp(-2πijk/n) / sqrt(n)`
//!
//! Two forms of the discrete fractional Fourier transform, behind all functions
//! with that name in this crate. Both are unitary for every order, and index 0
//! is the origin of time and frequency: the second half of a sequence belongs to
//! negative times, as in an FFT. The order 1 is `F`, the order 2 takes `x[k]` to
//! `x[-k mod n]`, and the order 4 is the identity.

use crate::error::{FFTError, FFTResult};
use crate::fft::{fft, ifft};
use scirs2_core::ndarray::Array2;
use scirs2_core::numeric::matrix_functions::symmetric_eigen;
use scirs2_core::numeric::Complex64;
use std::f64::consts::{PI, SQRT_2, TAU};

/// The index as a time: 0, 1, 2, ..., -2, -1
fn signed(j: usize, n: usize) -> f64 {
    if 2 * j <= n {
        j as f64
    } else {
        j as f64 - n as f64
    }
}

/// The order, if it is a number
pub(crate) fn checked(order: f64) -> FFTResult<f64> {
    if order.is_finite() {
        Ok(order)
    } else {
        Err(FFTError::ValueError(
            "The order of the transform must be finite".to_string(),
        ))
    }
}

/// `F` to the power `order`, from its eigenvectors
///
/// C. Candan, M. A. Kutay, H. M. Ozaktas, "The discrete fractional Fourier
/// transform", IEEE Trans. Signal Process. 48 (2000) 1329-1337: the eigenvectors
/// are those of the matrix with `2 cos(2πj/n)` on the diagonal and 1 beside it,
/// also in the corners, which commutes with `F`. The one with the `k`-th largest
/// eigenvalue corresponds to the Hermite function of order `k`, and its
/// eigenvalue of `F` is `(-i)^k`.
///
/// Powers add up exactly. The time grows with the third power of `n`.
pub(crate) fn exact(x: &[Complex64], order: f64) -> FFTResult<Vec<Complex64>> {
    let n = x.len();
    if n == 0 {
        return Ok(Vec::new());
    }
    let mut result = vec![Complex64::new(0.0, 0.0); n];
    // The matrix leaves even and odd vectors apart. On each of the two spaces
    // it is tridiagonal, and no eigenvalue is repeated.
    for odd in [false, true] {
        let first = usize::from(odd);
        let size = if odd { (n - 1) / 2 } else { n / 2 + 1 };
        if size == 0 {
            continue;
        }
        // Even: e_0, (e_j + e_-j) / sqrt(2), and e_n/2 if there is one
        let alone = |j: usize| j == 0 || 2 * j == n;
        let matrix = Array2::from_shape_fn((size, size), |(a, b)| {
            let (j, k) = (a + first, b + first);
            match j.abs_diff(k) {
                0 => {
                    let diagonal = 2.0 * (TAU * j as f64 / n as f64).cos();
                    // The neighbour of the last one is its mirror image.
                    match (2 * j + 1 == n, odd) {
                        (false, _) => diagonal,
                        // n = 1: both neighbours are the element itself.
                        (true, false) if n == 1 => diagonal + 2.0,
                        (true, false) => diagonal + 1.0,
                        (true, true) => diagonal - 1.0,
                    }
                }
                1 if alone(j) && alone(k) => 2.0,
                1 if alone(j) || alone(k) => SQRT_2,
                1 => 1.0,
                _ => 0.0,
            }
        });
        let (values, vectors) = symmetric_eigen(&matrix.view())
            .map_err(|e| FFTError::ComputationError(format!("eigenvectors of the DFT: {e}")))?;
        let mut sorted: Vec<usize> = (0..size).collect();
        sorted.sort_by(|&a, &b| values[b].total_cmp(&values[a]));

        // Component of a vector of the smaller space at index j
        let weight = |j: usize| if alone(j) { 1.0 } else { 0.5_f64.sqrt() };
        let part: Vec<Complex64> = (first..first + size)
            .map(|j| {
                let mirrored = x[(n - j) % n];
                let sum = match (alone(j), odd) {
                    (true, _) => x[j],
                    (false, false) => x[j] + mirrored,
                    (false, true) => x[j] - mirrored,
                };
                sum * weight(j)
            })
            .collect();
        let mut turned = vec![Complex64::new(0.0, 0.0); size];
        for (rank, &column) in sorted.iter().enumerate() {
            let vector = vectors.column(column);
            let coefficient: Complex64 = vector.iter().zip(&part).map(|(v, p)| p * v).sum();
            let degree = (2 * rank + first) as f64;
            let factor = coefficient * Complex64::cis(-PI / 2.0 * ((degree * order) % 4.0));
            for (t, v) in turned.iter_mut().zip(vector) {
                *t += factor * v;
            }
        }
        for (j, value) in (first..).zip(turned) {
            let value = value * weight(j);
            result[j] += value;
            if !alone(j) {
                result[n - j] += if odd { -value } else { value };
            }
        }
    }
    Ok(result)
}

/// A unitary approximation of the same transform in `O(n log n)`
///
/// After the closest whole power of `F`, a rotation of the time-frequency plane
/// by at most 45 degrees is left. It is the product of three shears, and every
/// shear a multiplication with a chirp in time or in frequency: H. M. Ozaktas,
/// O. Arikan, M. A. Kutay, G. Bozdagi, "Digital computation of the fractional
/// Fourier transform", IEEE Trans. Signal Process. 44 (1996) 2141-2150.
///
/// This agrees with the continuous transform for signals that are close to zero
/// at the ends in time and in frequency. For others the parts that leave one
/// end come back at the other, and powers add up at whole numbers only.
pub(crate) fn fast(x: &[Complex64], order: f64) -> FFTResult<Vec<Complex64>> {
    let n = x.len();
    if n == 0 {
        return Ok(Vec::new());
    }
    let whole = order.round();
    let angle = (order - whole) * PI / 2.0;
    let unit = (n as f64).sqrt();
    let forward = |x: &[Complex64]| -> FFTResult<Vec<Complex64>> {
        Ok(fft(x, None)?.into_iter().map(|v| v / unit).collect())
    };
    let backward = |x: &[Complex64]| -> FFTResult<Vec<Complex64>> {
        Ok(ifft(x, None)?.into_iter().map(|v| v * unit).collect())
    };

    let mut y = match whole.rem_euclid(4.0) as u8 {
        0 => x.to_vec(),
        1 => forward(x)?,
        2 => (0..n).map(|j| x[(n - j) % n]).collect(),
        _ => backward(x)?,
    };
    if angle == 0.0 {
        return Ok(y);
    }
    let chirp = |y: &mut [Complex64], rate: f64| {
        for (j, v) in y.iter_mut().enumerate() {
            *v *= Complex64::cis(-PI * rate * signed(j, n).powi(2) / n as f64);
        }
    };
    chirp(&mut y, (angle / 2.0).tan());
    let mut spectrum = forward(&y)?;
    chirp(&mut spectrum, angle.sin());
    y = backward(&spectrum)?;
    chirp(&mut y, (angle / 2.0).tan());
    // The three chirps turn the Hermite function of order k by k + 1/2 times
    // the angle.
    let phase = Complex64::cis(angle / 2.0);
    y.iter_mut().for_each(|v| *v *= phase);
    Ok(y)
}

/// [`fast`] for samples in the distance `interval / sqrt(n)` instead of
/// `1/sqrt(n)`
///
/// The substitution in the integral changes the angle, and leaves a chirp. The
/// distance of the results is `sqrt(sin²φ + interval⁴ cos²φ) / (interval
/// sqrt(n))`, with `φ = order π/2`.
pub(crate) fn fast_scaled(x: &[Complex64], order: f64, interval: f64) -> FFTResult<Vec<Complex64>> {
    let order = order.rem_euclid(4.0);
    if interval == 1.0 || order == 0.0 || order == 2.0 {
        return fast(x, order);
    }
    let n = x.len();
    let (sin, cos) = (order * PI / 2.0).sin_cos();
    let square = interval * interval;
    let angle = sin.atan2(square * cos).rem_euclid(TAU);
    let mut y = fast(x, angle * 2.0 / PI)?;
    let rate = sin * cos * (1.0 - square * square) / square;
    let phase = (order * PI / 2.0 - angle) / 2.0;
    for (j, v) in y.iter_mut().enumerate() {
        *v *= Complex64::cis(phase + PI * rate * signed(j, n).powi(2) / n as f64);
    }
    Ok(y)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn signal(n: usize) -> Vec<Complex64> {
        (0..n)
            .map(|i| Complex64::new((i as f64 * 1.3).sin() + 0.2, ((i * i) as f64).cos()))
            .collect()
    }

    fn distance(a: &[Complex64], b: &[Complex64]) -> f64 {
        assert_eq!(a.len(), b.len());
        a.iter()
            .zip(b)
            .map(|(a, b)| (a - b).norm_sqr())
            .sum::<f64>()
            .sqrt()
    }

    fn energy(a: &[Complex64]) -> f64 {
        a.iter().map(|v| v.norm_sqr()).sum()
    }

    /// Hermite function of order 0 to 3 at `t`, for the kernel `exp(-2πitf)`
    fn hermite(k: usize, t: f64) -> f64 {
        let s = TAU.sqrt() * t;
        let polynomial = match k {
            0 => 1.0,
            1 => SQRT_2 * s,
            2 => (2.0 * s * s - 1.0) / SQRT_2,
            _ => (2.0 * s * s * s - 3.0 * s) / 3.0_f64.sqrt(),
        };
        2.0_f64.powf(0.25) * polynomial * (-s * s / 2.0).exp()
    }

    #[test]
    fn whole_powers_and_energy() {
        for n in (1..20).chain([63, 64, 65]) {
            let x = signal(n);
            let unit = (n as f64).sqrt();
            let dft: Vec<_> = (0..n)
                .map(|k| {
                    (0..n)
                        .map(|j| x[j] * Complex64::cis(-TAU * ((j * k) % n) as f64 / n as f64))
                        .sum::<Complex64>()
                        / unit
                })
                .collect();
            let turned: Vec<_> = (0..n).map(|j| x[(n - j) % n]).collect();
            for f in [exact, fast] {
                assert!(distance(&f(&x, 1.0).expect("1"), &dft) < 1e-11, "{n}");
                assert!(distance(&f(&dft, -1.0).expect("-1"), &x) < 1e-11, "{n}");
                assert!(distance(&f(&x, 2.0).expect("2"), &turned) < 1e-11, "{n}");
                assert!(distance(&f(&dft, 3.0).expect("3"), &x) < 1e-11, "{n}");
                assert!(distance(&f(&x, 4.0).expect("4"), &x) < 1e-11, "{n}");
                assert!(distance(&f(&x, 8.0).expect("8"), &x) < 1e-11, "{n}");
                for i in -20..30 {
                    let y = f(&x, 0.17 * f64::from(i)).expect("power");
                    assert!((energy(&y) / energy(&x) - 1.0).abs() < 1e-12, "{n} {i}");
                    // No jump close to whole powers
                    let whole = f64::from(i);
                    let near = f(&x, whole + 1e-9).expect("power");
                    let y = f(&x, whole).expect("power");
                    assert!(distance(&near, &y) < 1e-6 * n as f64, "{n} {i}");
                }
            }
            let scaled = fast_scaled(&x, 0.7, 1.9).expect("scaled");
            assert!((energy(&scaled) / energy(&x) - 1.0).abs() < 1e-12);
        }
    }

    /// Order 0.5 of 1, 4, 9, ... from the eigenvectors of NumPy's `eigh` for the
    /// whole matrix
    #[test]
    fn values_of_numpy() {
        let expected: [&[(f64, f64)]; 2] = [
            &[
                (11.65853086540937, 11.79837387624884),
                (-0.75362997219185, -2.12046376941599),
                (-1.45598086159083, -7.07021123772182),
                (2.14022117702022, -12.01995870602766),
                (14.48012632418791, -16.96970617433349),
            ],
            &[
                (15.97647214659592, 17.84730083998289),
                (-0.34961430097133, -0.55489509027991),
                (-3.23239647209145, -9.07669425351967),
                (-1.67824595152252, -8.35977699933312),
                (4.76760352790855, -20.39040275250443),
                (23.65038569902866, -23.18231208824942),
            ],
        ];
        for values in expected {
            let x: Vec<_> = (1..=values.len())
                .map(|i| Complex64::new((i * i) as f64, 0.0))
                .collect();
            let values: Vec<_> = values.iter().map(|&(a, b)| Complex64::new(a, b)).collect();
            assert!(distance(&exact(&x, 0.5).expect("0.5"), &values) < 1e-12);
        }
    }

    #[test]
    fn exact_powers_add_up() {
        for n in [2, 5, 8, 31, 64] {
            let x = signal(n);
            for (a, b) in [(0.3, 0.4), (0.5, 0.5), (1.7, 2.9), (-0.6, 0.6)] {
                let y = exact(&exact(&x, a).expect("a"), b).expect("b");
                let z = exact(&x, a + b).expect("a + b");
                assert!(distance(&y, &z) < 1e-11, "{n} {a} {b}");
            }
        }
    }

    /// The transform multiplies the Hermite function of order `k` with
    /// `exp(-iπ k order / 2)`.
    #[test]
    fn hermite_functions() {
        for n in [63, 64, 100] {
            for k in 0..4 {
                let sample = |step: f64| -> Vec<Complex64> {
                    (0..n)
                        .map(|j| Complex64::from(hermite(k, signed(j, n) * step)))
                        .collect()
                };
                let step = (n as f64).sqrt().recip();
                let x = sample(step);
                for i in 0..23 {
                    let order = 0.19 * f64::from(i);
                    let factor = Complex64::cis(-PI / 2.0 * k as f64 * order);
                    let expected: Vec<_> = x.iter().map(|v| v * factor).collect();
                    let y = fast(&x, order).expect("fast");
                    assert!(distance(&y, &expected) < 1e-9, "fast {n} {k} {order}");
                    // The discrete eigenvectors are close to these functions.
                    let y = exact(&x, order).expect("exact");
                    let error = distance(&y, &expected) / energy(&x).sqrt();
                    assert!(error < 0.1, "exact {n} {k} {order}: {error}");

                    for interval in [0.8, 1.25] {
                        let (sin, cos) = (order * PI / 2.0).sin_cos();
                        let out = sin.hypot(interval * interval * cos) / interval;
                        let y = fast_scaled(&sample(interval * step), order, interval);
                        let y = y.expect("scaled");
                        let size = (out / interval).sqrt();
                        let expected: Vec<_> = sample(out * step)
                            .iter()
                            .map(|v| v * factor * size)
                            .collect();
                        let error = distance(&y, &expected);
                        assert!(error < 1e-5, "{interval} {n} {k} {order}: {error}");
                    }
                }
            }
        }
    }
}
