//! Shapiro-Wilk W test: Royston's algorithm AS R94.
//!
//! This is the single kernel behind [`crate::shapiro`] and
//! [`crate::shapiro_wilk`]. It follows the `swilk` routine used by
//! `scipy.stats.shapiro` (Royston, P. (1995), "Remark AS R94: A Remark on
//! Algorithm AS 181: The W-test for Normality", *Applied Statistics* 44(4),
//! 547-551), for complete (uncensored) samples of size 3 to 5000:
//!
//! 1. the coefficients `a_i` are built from the normal order-statistic medians
//!    `m_i = Phi^{-1}((i - 3/8) / (n + 1/4))` with Royston's polynomial
//!    corrections in `1 / sqrt(n)` for the two extreme coefficients
//!    (`a_1 = 1/sqrt(2)` exactly for `n = 3`);
//! 2. W is the squared correlation between the ordered sample and the
//!    coefficients, with `1 - W` formed as a product of differences so that
//!    W never exceeds 1 and stays accurate close to 1;
//! 3. the p-value is exact for `n = 3`, and otherwise comes from Royston's
//!    normalising transformations of `ln(1 - W)`: `-ln(gamma - ln(1 - W))`
//!    for `4 <= n <= 11` and `ln(1 - W)` for `n >= 12`, with mean and log
//!    standard deviation given by polynomials in `n` and `ln n` respectively.

use crate::error::{StatsError, StatsResult};

/// Largest sample size the R94 approximations were fitted for.
pub(crate) const SWILK_MAX_N: usize = 5000;

// Royston's (1995) published polynomial coefficients (ascending powers).
const C1: [f64; 6] = [0.0, 0.221157, -0.147981, -2.07119, 4.434685, -2.706056];
const C2: [f64; 6] = [0.0, 0.042981, -0.293762, -1.752461, 5.682633, -3.582633];
const C3: [f64; 4] = [0.5440, -0.39978, 0.025054, -6.714e-4];
const C4: [f64; 4] = [1.3822, -0.77857, 0.062767, -0.0020322];
const C5: [f64; 4] = [-1.5861, -0.31082, -0.083751, 0.0038915];
const C6: [f64; 3] = [-0.4803, -0.082676, 0.0030302];
const G: [f64; 2] = [-2.273, 0.459];

/// p-value returned by `swilk` when `ln(1 - W)` is at or beyond the
/// `gamma` pole of the small-sample transformation (W far below anything
/// a normal sample produces).
const SMALL_SAMPLE_P_FLOOR: f64 = 1e-99;

/// Evaluate `c[0] + c[1] x + c[2] x^2 + ...` (Horner).
fn poly(c: &[f64], x: f64) -> f64 {
    c.iter().rev().fold(0.0, |acc, &ci| acc * x + ci)
}

/// Normal quantile, algorithm AS 111 (Beasley & Springer, 1977), the routine
/// used by SciPy 1.17's `swilk` for the order-statistic medians `m_i`.
///
/// This is deliberately NOT the exact quantile
/// (`scirs2_core::numeric::erf::norm_ppf`): AS 111 is part of the published
/// algorithm as implemented in SciPy 1.17, whose coefficient corrections (`C1`,
/// `C2`) sit on top of it. Its relative error is up to ~5e-8 (absolute
/// ~2e-7), but the exact quantile moves W by up to 1.2e-7 and
/// p by up to 4e-7 relative against SciPy 1.17's `shapiro` (measured for
/// n = 5000, Cauchy-tailed data), whereas with AS 111 the agreement is
/// ~1e-14 for W.
pub(super) fn ppnd_as111(p: f64) -> f64 {
    const SPLIT: f64 = 0.42;
    const A: [f64; 4] = [
        2.50662823884,
        -18.61500062529,
        41.39119773534,
        -25.44106049637,
    ];
    const B: [f64; 4] = [
        -8.47351093090,
        23.08336743743,
        -21.06224101826,
        3.13082909833,
    ];
    const C: [f64; 4] = [-2.78718931138, -2.29796479134, 4.85014127135, 2.32121276858];
    const D: [f64; 2] = [3.54388924762, 1.63706781897];

    let q = p - 0.5;
    if q.abs() <= SPLIT {
        let r = q * q;
        return q * (((A[3] * r + A[2]) * r + A[1]) * r + A[0])
            / ((((B[3] * r + B[2]) * r + B[1]) * r + B[0]) * r + 1.0);
    }
    let tail = if q > 0.0 { 1.0 - p } else { p };
    // `p` is always (i - 3/8) / (n + 1/4) here, strictly inside (0, 1).
    let r = (-tail.ln()).sqrt();
    let v = (((C[3] * r + C[2]) * r + C[1]) * r + C[0]) / ((D[1] * r + D[0]) * r + 1.0);
    if q < 0.0 {
        -v
    } else {
        v
    }
}

/// The first `n / 2` Shapiro-Wilk coefficients `a_1 .. a_{n/2}` in the sign
/// convention of AS R94 (`a_1 > 0` pairs with the smallest observation, i.e.
/// the full antisymmetric vector is `(a_1, .., a_{n/2}, [0], -a_{n/2}, .., -a_1)`
/// up to sign).
fn coefficients(n: usize, quantile: fn(f64) -> f64) -> Vec<f64> {
    let nn2 = n / 2;
    if n == 3 {
        return vec![std::f64::consts::FRAC_1_SQRT_2];
    }
    let an = n as f64;
    let an25 = an + 0.25;
    let m: Vec<f64> = (1..=nn2)
        .map(|i| quantile((i as f64 - 0.375) / an25))
        .collect();
    let summ2 = 2.0 * m.iter().map(|v| v * v).sum::<f64>();
    let ssumm2 = summ2.sqrt();
    let rsn = 1.0 / an.sqrt();
    let a1 = poly(&C1, rsn) - m[0] / ssumm2;

    let mut a = vec![0.0; nn2];
    let (first_plain, fac) = if n > 5 {
        let a2 = -m[1] / ssumm2 + poly(&C2, rsn);
        let fac = ((summ2 - 2.0 * m[0] * m[0] - 2.0 * m[1] * m[1])
            / (1.0 - 2.0 * a1 * a1 - 2.0 * a2 * a2))
            .sqrt();
        a[1] = a2;
        (2, fac)
    } else {
        let fac = ((summ2 - 2.0 * m[0] * m[0]) / (1.0 - 2.0 * a1 * a1)).sqrt();
        (1, fac)
    };
    a[0] = a1;
    for i in first_plain..nn2 {
        a[i] = -m[i] / fac;
    }
    a
}

/// Shapiro-Wilk W statistic and p-value of a sample (any order).
///
/// Errors: fewer than 3 or more than [`SWILK_MAX_N`] observations, a
/// non-finite value, or a sample of zero range (all values equal; SciPy
/// returns `(1, 1)` with a warning there, which is not a test result).
pub(super) fn swilk(x: &[f64], quantile: fn(f64) -> f64) -> StatsResult<(f64, f64)> {
    let n = x.len();
    if n < 3 {
        return Err(StatsError::InvalidArgument(format!(
            "Sample size must be at least 3 for the Shapiro-Wilk test, got {n}"
        )));
    }
    if n > SWILK_MAX_N {
        return Err(StatsError::InvalidArgument(format!(
            "Sample size must be at most {SWILK_MAX_N} for the Shapiro-Wilk test, got {n}"
        )));
    }
    if x.iter().any(|v| !v.is_finite()) {
        return Err(StatsError::InvalidArgument(
            "Shapiro-Wilk test input contains NaN or infinite values".to_string(),
        ));
    }

    let mut y = x.to_vec();
    y.sort_by(f64::total_cmp);
    // Centre on an interior order statistic (SciPy centres on a middle
    // element, gh-15777): it removes a large common offset before the
    // sums of squares are formed.
    let centre = y[n / 2];
    for v in y.iter_mut() {
        *v -= centre;
    }
    let range = y[n - 1] - y[0];
    if !(range > 0.0) || !range.is_finite() {
        return Err(StatsError::InvalidArgument(
            "Shapiro-Wilk test is undefined for a sample with zero range (all values equal)"
                .to_string(),
        ));
    }

    let a = coefficients(n, quantile);
    let an = n as f64;

    // Full antisymmetric coefficient vector in R94's sign convention:
    // element i (0-based) is +a_i for the lower half, -a_{n-1-i} for the
    // upper half and 0 at the centre of an odd sample.
    let coef = |i: usize| -> f64 {
        let j = n - 1 - i;
        match i.cmp(&j) {
            std::cmp::Ordering::Less => a[i],
            std::cmp::Ordering::Greater => -a[j],
            std::cmp::Ordering::Equal => 0.0,
        }
    };

    // W as the squared correlation between the scaled data and the
    // coefficients.
    let sa = (0..n).map(coef).sum::<f64>() / an;
    let sx = y.iter().map(|v| v / range).sum::<f64>() / an;
    let (mut ssa, mut ssx, mut sax) = (0.0, 0.0, 0.0);
    for (i, &yi) in y.iter().enumerate() {
        let asa = coef(i) - sa;
        let xsx = yi / range - sx;
        ssa += asa * asa;
        ssx += xsx * xsx;
        sax += asa * xsx;
    }
    // 1 - W = (sqrt(ssa ssx) - sax)(sqrt(ssa ssx) + sax) / (ssa ssx), formed
    // this way to avoid cancellation for W close to 1.
    let ssassx = (ssa * ssx).sqrt();
    let w1 = (ssassx - sax) * (ssassx + sax) / (ssa * ssx);
    // Cauchy-Schwarz bounds W by one. Roundoff can make w1 slightly
    // negative when the ordered values are proportional to the weights.
    let w1 = w1.max(0.0);
    let w = 1.0 - w1;

    // Exact p-value for n = 3: (6/pi) (asin(sqrt(W)) - pi/3), written as
    // 1 - (6/pi) acos(sqrt(W)).
    if n == 3 {
        let w = w.clamp(0.75, 1.0);
        let pw = 1.0 - 6.0 / std::f64::consts::PI * w.sqrt().acos();
        return Ok((w, pw.clamp(0.0, 1.0)));
    }

    let y_stat = w1.ln();
    let (m, s, z_arg) = if n <= 11 {
        let gamma = poly(&G, an);
        if y_stat >= gamma {
            return Ok((w, SMALL_SAMPLE_P_FLOOR));
        }
        let m = poly(&C3, an);
        let s = poly(&C4, an).exp();
        (m, s, -(gamma - y_stat).ln())
    } else {
        let ln_n = an.ln();
        (poly(&C5, ln_n), poly(&C6, ln_n).exp(), y_stat)
    };
    let pw = scirs2_core::numeric::erf::norm_sf((z_arg - m) / s);
    Ok((w, pw))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn as111_is_close_to_the_exact_quantile() {
        let mut worst = 0.0f64;
        for k in 1..2000 {
            let p = k as f64 / 4000.0;
            let exact = scirs2_core::numeric::erf::norm_ppf(p);
            if exact != 0.0 {
                worst = worst.max(((ppnd_as111(p) - exact) / exact).abs());
            }
        }
        assert!(worst < 1e-7, "AS 111 relative error {worst:e}");
    }

    #[test]
    fn scipy_1_18_normal_scores() {
        use scirs2_core::ndarray::array;
        let x = array![0.0_f64, 1.0, 2.0, 4.0, 8.0];
        let y = array![0.0_f64, 1.0, 2.0, 3.0, 4.0, 8.0, 10.0, 31.0];
        for (sample, expected_w, expected_p) in [
            (x, 0.912400656158813, 0.4821505301733924),
            (y, 0.716483224544839, 0.0034552128695779323),
        ] {
            let (w, p) = crate::shapiro_with_exact_quantiles(&sample.view())
                .expect("nonconstant finite sample");
            assert!((w - expected_w).abs() < 1e-12);
            assert!((p - expected_p).abs() < 1e-12);
        }
    }

    #[test]
    fn exact_scores_share_validation_and_three_point_formula() {
        use scirs2_core::ndarray::array;
        for x in [
            array![1.0_f64, 2.0],
            array![2.0, 2.0, 2.0],
            array![0.0, f64::NAN, 2.0],
        ] {
            assert!(crate::shapiro_with_exact_quantiles(&x.view()).is_err());
        }
        let x = array![0.0_f64, 1.0, 2.0];
        let (w, p) = crate::shapiro_with_exact_quantiles(&x.view()).expect("three points");
        assert!((0.75..=1.0).contains(&w));
        assert!((0.0..=1.0).contains(&p));
    }

    #[test]
    fn coefficient_vector_has_unit_norm() {
        for n in [3usize, 4, 5, 6, 7, 10, 11, 12, 50, 51, 1000, 5000] {
            let a = coefficients(n, ppnd_as111);
            let norm2 = 2.0 * a.iter().map(|v| v * v).sum::<f64>();
            assert!((norm2 - 1.0).abs() < 1e-12, "n={n}: |a|^2 = {norm2}");
        }
    }
}
