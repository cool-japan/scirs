//! Fast Hankel Transform (FHT) module
//!
//! The FFTLog algorithm for logarithmically spaced, periodic sequences:
//! J. D. Talman, "Numerical Fourier and Bessel transforms in logarithmic
//! variables", J. Comput. Phys. 29 (1978) 35-48; A. J. S. Hamilton,
//! "Uncorrelated modes of the non-linear power spectrum", Mon. Not. R. Astron.
//! Soc. 312 (2000) 257-284, appendix B. The conventions are those of SciPy.

use crate::error::{FFTError, FFTResult};
use crate::rfft::{irfft, rfft};
use scirs2_core::numeric::Complex64;
use std::f64::consts::{LN_2, PI, TAU};

/// Fast Hankel Transform using the FFTLog algorithm
///
/// Computes the discrete form of `A(k) = ∫ a(r) J_mu(k r) k dr`
/// for `a` at the points `r_j = r_c exp((j - j_c) dln)`, `j_c = (n-1)/2`, and
/// returns `A` at `k_j = k_c exp((j - j_c) dln)`, where `k_c r_c =
/// exp(offset)`. With `r_c = 1` these are `fht_sample_points(n, dln, 0.0)` and
/// `fht_sample_points(n, dln, offset)`.
///
/// # Arguments
///
/// * `a` - Real input array, logarithmically spaced
/// * `dln` - Uniform logarithmic spacing of the input array
/// * `mu` - Order of the Bessel function
/// * `offset` - Logarithm of the product of the central points (default 0.0);
///   see [`fhtoffset`]
/// * `bias` - Index of the power law bias (default 0.0): `a(r) r^-bias` is what
///   is continued periodically. This changes errors at the ends, not the
///   transform that is approximated.
///
/// # Returns
///
/// The transformed output array
///
/// # Errors
///
/// For an empty input, for parameters that are not finite, and if the
/// transform is singular: the mean of a periodic sequence has no Hankel
/// transform if `mu + 1 + bias` is 0, -2, -4, ...
pub fn fht(
    a: &[f64],
    dln: f64,
    mu: f64,
    offset: Option<f64>,
    bias: Option<f64>,
) -> FFTResult<Vec<f64>> {
    transform(
        a,
        dln,
        mu,
        offset.unwrap_or(0.0),
        bias.unwrap_or(0.0),
        false,
    )
}

/// Inverse Fast Hankel Transform
///
/// Gives back the input of [`fht`] with the same parameters. For an even
/// length this needs an `offset` from [`fhtoffset`]: otherwise `fht` drops a
/// part of the highest frequency, which then returns changed.
///
/// # Arguments
///
/// * `a` - Real input array, logarithmically spaced Hankel transform
/// * `dln` - Uniform logarithmic spacing
/// * `mu` - Order of the Bessel function
/// * `offset` - Logarithm of the product of the central points (default 0.0)
/// * `bias` - Index of the power law bias (default 0.0)
///
/// # Returns
///
/// The inverse transformed output array
///
/// # Errors
///
/// As [`fht`]; the inverse is singular if `mu + 1 - bias` is 0, -2, -4, ...
pub fn ifht(
    a: &[f64],
    dln: f64,
    mu: f64,
    offset: Option<f64>,
    bias: Option<f64>,
) -> FFTResult<Vec<f64>> {
    transform(a, dln, mu, offset.unwrap_or(0.0), bias.unwrap_or(0.0), true)
}

/// Optimal offset for the FFTLog method
///
/// Returns the offset closest to `initial` for which the coefficient of the
/// highest frequency is real (the "low-ringing" condition of Hamilton).
///
/// # Arguments
///
/// * `dln` - Uniform logarithmic spacing
/// * `mu` - Order of the Bessel function
/// * `initial` - Initial guess for the offset (default 0.0)
/// * `bias` - Index of the power law bias (default 0.0)
///
/// # Returns
///
/// The optimal logarithmic offset
pub fn fhtoffset(dln: f64, mu: f64, initial: Option<f64>, bias: Option<f64>) -> FFTResult<f64> {
    let (initial, bias) = (initial.unwrap_or(0.0), bias.unwrap_or(0.0));
    check(dln, &[mu, initial, bias])?;
    let y = PI / (2.0 * dln);
    let phase = ln_gamma(Complex64::new((mu + 1.0 + bias) / 2.0, y)).im
        + ln_gamma(Complex64::new((mu + 1.0 - bias) / 2.0, y)).im;
    let turns = (LN_2 - initial) / dln + phase / PI;
    Ok(initial + (turns - turns.round()) * dln)
}

fn check(dln: f64, others: &[f64]) -> FFTResult<()> {
    if dln == 0.0 || !dln.is_finite() || others.iter().any(|v| !v.is_finite()) {
        return Err(FFTError::ValueError(format!(
            "The parameters of a Hankel transform must be finite and dln not zero, got dln = \
             {dln} and {others:?}"
        )));
    }
    Ok(())
}

fn transform(
    a: &[f64],
    dln: f64,
    mu: f64,
    offset: f64,
    bias: f64,
    inverse: bool,
) -> FFTResult<Vec<f64>> {
    let n = a.len();
    if n == 0 {
        return Err(FFTError::ValueError(
            "Input array cannot be empty".to_string(),
        ));
    }
    check(dln, &[mu, offset, bias])?;
    let center = (n as f64 - 1.0) / 2.0;
    // The input side has the power law around r_c, the output side the one
    // around k_c, which includes the offset.
    let weight = |j: usize, shift: f64| {
        if bias == 0.0 {
            1.0
        } else {
            (bias * ((j as f64 - center) * dln + shift)).exp()
        }
    };

    // The product of r and k is constant for a j that runs backwards in one
    // of them: the result of the convolution comes out reversed.
    let mut x: Vec<f64> = if inverse {
        (0..n).rev().map(|j| a[j] * weight(j, offset)).collect()
    } else {
        (0..n).map(|j| a[j] / weight(j, 0.0)).collect()
    };
    let mut spectrum = rfft(&x, Some(n))?;
    for (m, value) in spectrum.iter_mut().enumerate() {
        let mut u = coefficient(m, n, dln, mu, offset, bias)?;
        if 2 * m == n {
            u.im = 0.0;
        }
        if inverse {
            if u.norm_sqr() == 0.0 {
                return Err(FFTError::ValueError(format!(
                    "The inverse Hankel transform is singular for mu = {mu}, bias = {bias}"
                )));
            }
            *value /= u;
        } else {
            *value *= u;
        }
    }
    x = irfft(&spectrum, Some(n))?;
    Ok(if inverse {
        (0..n).map(|j| x[j] * weight(j, 0.0)).collect()
    } else {
        (0..n).map(|j| x[n - 1 - j] / weight(j, offset)).collect()
    })
}

/// `exp(-2πim/(n dln) offset) U(bias + 2πim/(n dln))`, where `U(x) = 2^x
/// Γ((mu+1+x)/2) / Γ((mu+1-x)/2)` is the Mellin transform of `t^x J_mu(t)`.
fn coefficient(
    m: usize,
    n: usize,
    dln: f64,
    mu: f64,
    offset: f64,
    bias: f64,
) -> FFTResult<Complex64> {
    let y = PI * m as f64 / (n as f64 * dln);
    let upper = Complex64::new((mu + 1.0 + bias) / 2.0, y);
    let lower = Complex64::new((mu + 1.0 - bias) / 2.0, y);
    let pole = |z: Complex64| z.im == 0.0 && z.re <= 0.0 && z.re.fract() == 0.0;
    if pole(upper) {
        return Err(FFTError::ValueError(format!(
            "The Hankel transform is singular for mu = {mu}, bias = {bias}"
        )));
    }
    if pole(lower) {
        return Ok(Complex64::new(0.0, 0.0));
    }
    // Γ((mu+1-x)/2) has the conjugate of `lower` as its argument.
    let gammas = ln_gamma(upper) - ln_gamma(lower).conj();
    Ok((gammas + Complex64::new(bias * LN_2, 2.0 * y * (LN_2 - offset))).exp())
}

/// Logarithm of the gamma function for an argument that is no pole, up to
/// multiples of 2πi: Stirling's series (DLMF 5.11.1) after a shift to the
/// right (DLMF 5.5.1).
fn ln_gamma(z: Complex64) -> Complex64 {
    // B_2k / (2k (2k-1))
    const SERIES: [f64; 8] = [
        1.0 / 12.0,
        -1.0 / 360.0,
        1.0 / 1260.0,
        -1.0 / 1680.0,
        1.0 / 1188.0,
        -691.0 / 360360.0,
        1.0 / 156.0,
        -3617.0 / 122400.0,
    ];
    let mut z = z;
    let mut shift = Complex64::new(0.0, 0.0);
    while z.re < 0.0 || z.norm_sqr() < 144.0 {
        shift += z.ln();
        z += 1.0;
    }
    let inverse = z.inv();
    let square = inverse * inverse;
    let tail = SERIES
        .iter()
        .rev()
        .fold(Complex64::new(0.0, 0.0), |sum, &c| sum * square + c);
    (z - 0.5) * z.ln() - z + 0.5 * TAU.ln() + tail * inverse - shift
}

/// Sample points of the discrete Hankel transform
///
/// # Arguments
///
/// * `n` - Number of sample points
/// * `dln` - Logarithmic spacing
/// * `offset` - Logarithm of the central point
///
/// # Returns
///
/// `exp((j - (n-1)/2) dln + offset)` for `j` from 0 to `n-1`
pub fn fht_sample_points(n: usize, dln: f64, offset: f64) -> Vec<f64> {
    let center = (n as f64 - 1.0) / 2.0;
    (0..n)
        .map(|j| ((j as f64 - center) * dln + offset).exp())
        .collect()
}

/// The same as [`fht`], which takes most of its time in the FFT
pub fn fht_bandwidth_saturated_simd(
    a: &[f64],
    dln: f64,
    mu: f64,
    offset: Option<f64>,
    bias: Option<f64>,
) -> FFTResult<Vec<f64>> {
    fht(a, dln, mu, offset, bias)
}

/// The same as [`ifht`]
pub fn ifht_bandwidth_saturated_simd(
    a: &[f64],
    dln: f64,
    mu: f64,
    offset: Option<f64>,
    bias: Option<f64>,
) -> FFTResult<Vec<f64>> {
    ifht(a, dln, mu, offset, bias)
}

/// The same as [`fht_sample_points`]
pub fn fht_sample_points_bandwidth_saturated_simd(n: usize, dln: f64, offset: f64) -> Vec<f64> {
    fht_sample_points(n, dln, offset)
}

/// [`fht`] together with the points of its result
///
/// `k_opt` is the product of the central points `k_c r_c`, by default 1, and
/// `offset` the logarithm of a further factor. The points are those for input
/// at `fht_sample_points(n, dln, 0.0)`.
pub fn fft_log_bandwidth_saturated_simd(
    input: &[f64],
    dln: f64,
    mu: f64,
    offset: Option<f64>,
    bias: Option<f64>,
    k_opt: Option<f64>,
) -> FFTResult<(Vec<f64>, Vec<f64>)> {
    let product = k_opt.unwrap_or(1.0);
    if product <= 0.0 {
        return Err(FFTError::ValueError(format!(
            "k_opt must be positive, got {product}"
        )));
    }
    let offset = offset.unwrap_or(0.0) + product.ln();
    let output = fht(input, dln, mu, Some(offset), bias)?;
    Ok((output, fht_sample_points(input.len(), dln, offset)))
}

#[cfg(test)]
mod tests {
    use super::*;
    use approx::assert_relative_eq;

    fn signal(n: usize) -> Vec<f64> {
        (0..n)
            .map(|i| (1.3 * i as f64).sin() + 0.1 * i as f64)
            .collect()
    }

    /// Values of `scipy.fft.fht` and `scipy.fft.fhtoffset`
    #[test]
    fn values_of_scipy() {
        type Case = (usize, f64, f64, f64, f64, &'static [f64], f64);
        let cases: [Case; 4] = [
            (
                8,
                0.1,
                0.0,
                0.0,
                0.0,
                &[
                    0.024361009311001658,
                    0.12772902772525163,
                    1.1096779176887612,
                    1.9403060614909557,
                    0.5715167085809847,
                    -0.5140435970537072,
                    0.4376211740097551,
                    0.5434321363933001,
                ],
                0.047483887457456575,
            ),
            (
                9,
                0.25,
                1.5,
                0.3,
                0.2,
                &[
                    0.9241319055042018,
                    2.1029634787571987,
                    0.8111762036614675,
                    -0.35121329377280924,
                    0.20555853449242512,
                    1.6169173962801178,
                    0.6861553971789964,
                    -0.7448551120375179,
                    -0.4189321414114239,
                ],
                0.21233385201511318,
            ),
            (
                16,
                0.02,
                2.0,
                -0.4,
                -0.35,
                &[
                    0.7215325274759002,
                    0.33903379864497785,
                    0.5948469014564406,
                    0.7257259053752873,
                    0.6463885130140782,
                    0.5987338124943433,
                    0.5354691422792499,
                    0.49939855992076065,
                    0.2649889194105118,
                    0.38527633046801535,
                    0.5788196125966387,
                    0.36671003354555953,
                    0.3524258027621771,
                    0.3352580364622092,
                    0.6529123767179483,
                    0.9145978275898188,
                ],
                -0.4033238917629899,
            ),
            (
                7,
                1.1,
                0.5,
                0.7,
                0.5,
                &[
                    4.012495969401083,
                    -1.416101346754712,
                    -0.04511858786221249,
                    0.16218615541155565,
                    1.3232291300154593,
                    0.2236787614465444,
                    -0.18733927682943047,
                ],
                0.314159770058832,
            ),
        ];

        for (n, dln, mu, offset, bias, exact, best) in cases {
            let y = fht(&signal(n), dln, mu, Some(offset), Some(bias)).expect("fht");
            assert_eq!(y.len(), n);
            for (f, e) in y.iter().zip(exact) {
                assert!((f - e).abs() < 1e-12, "{f} instead of {e}");
            }
            let found = fhtoffset(dln, mu, Some(offset), Some(bias)).expect("offset");
            assert!((found - best).abs() < 1e-12, "{found} instead of {best}");
        }
    }

    #[test]
    fn inverse_gives_the_input_back() {
        for n in [2, 7, 64, 129, 1000] {
            for (mu, bias) in [(0.0, 0.0), (0.5, 0.3), (2.0, -0.5), (1.0, 1.0), (-0.5, 0.1)] {
                for dln in [0.01, 0.1, 0.9] {
                    let a = signal(n);
                    let best = fhtoffset(dln, mu, Some(0.2), Some(bias)).expect("offset");
                    // Without the optimal offset only odd lengths return.
                    for offset in [best, 0.2].into_iter().take(1 + n % 2) {
                        let y = fht(&a, dln, mu, Some(offset), Some(bias)).expect("fht");
                        let back = ifht(&y, dln, mu, Some(offset), Some(bias)).expect("ifht");
                        // Without bias the transform is orthogonal.
                        let norm = |v: &[f64]| v.iter().map(|x| x * x).sum::<f64>().sqrt();
                        if bias == 0.0 {
                            assert_relative_eq!(norm(&a), norm(&y), max_relative = 1e-12);
                            for (f, e) in back.iter().zip(&a) {
                                let error = (f - e).abs() / norm(&a);
                                assert!(error < 1e-11, "{n} {dln} {offset}: {error:e}");
                            }
                        }
                        let edge = (bias.abs() * dln * n as f64 / 2.0).exp();
                        if edge < 1e3 {
                            for (f, e) in back.iter().zip(&a) {
                                let bound = 1e-10 * edge * edge * norm(&a);
                                assert!((f - e).abs() < bound, "{n} {mu} {bias} {dln}: {f} {e}");
                            }
                        }
                    }
                }
            }
        }
    }

    /// r^(mu+1) exp(-r²/2) is its own transform with the kernel J_mu(kr) k.
    #[test]
    fn transform_of_a_gaussian() {
        for (n, mu, bias) in [(256, 0.0, 0.0), (255, 1.0, 0.0), (256, 2.5, -0.2)] {
            let dln = 0.07;
            let f = |r: f64| r.powf(mu + 1.0) * (-r * r / 2.0).exp();
            let offset = fhtoffset(dln, mu, None, Some(bias)).expect("offset");
            let a: Vec<f64> = fht_sample_points(n, dln, 0.0)
                .iter()
                .map(|&r| f(r))
                .collect();
            let y = fht(&a, dln, mu, Some(offset), Some(bias)).expect("fht");
            for (k, y) in fht_sample_points(n, dln, offset).iter().zip(y) {
                let exact = f(*k);
                // The sequence is taken as periodic, which cuts off at r_0.
                let bound = 1e-12 + a[0].abs();
                assert!((y - exact).abs() < bound, "{k}: {y} {exact}");
            }
        }
    }

    #[test]
    fn singular_transforms_are_errors() {
        let a = signal(8);
        assert!(fht(&a, 0.1, 0.0, None, Some(-1.0)).is_err());
        assert!(fht(&a, 0.1, 0.0, None, Some(1.0)).is_ok());
        assert!(ifht(&a, 0.1, 0.0, None, Some(1.0)).is_err());
        assert!(fht(&a, 0.0, 0.0, None, None).is_err());
        assert!(fht(&[], 0.1, 0.0, None, None).is_err());
    }

    #[test]
    fn test_sample_points() {
        let n = 8;
        let dln = 0.5;
        let offset = 1.0;

        let points = fht_sample_points(n, dln, offset);
        assert_eq!(points.len(), n);

        // Check that points are logarithmically spaced
        for i in 1..n {
            let ratio = points[i] / points[i - 1];
            assert_relative_eq!(ratio.ln(), dln, epsilon = 1e-10);
        }
    }
}
