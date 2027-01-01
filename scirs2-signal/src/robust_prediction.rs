//! Estimation of ARMA models from time series with outliers

use crate::error::{SignalError, SignalResult};
use crate::prediction_error::{fit_arma, least_squares, rational, stabilised};

/// Result of [`fit_robust_arma`]
pub(crate) struct RobustFit {
    /// Coefficients `1, a1, ..., ap`
    pub ar: Vec<f64>,
    /// Coefficients `1, b1, ..., bq`
    pub ma: Vec<f64>,
    /// Scale of the prediction errors
    pub scale: f64,
    /// Errors of the predictions from the cleaned past
    pub residuals: Vec<f64>,
    /// Weights of the samples, between 0 and 1
    pub weights: Vec<f64>,
    /// Sums of the absolute changes of the coefficients
    pub changes: Vec<f64>,
    pub converged: bool,
}

/// Middle one of the values, the upper one of two
pub(crate) fn median(mut values: Vec<f64>) -> f64 {
    if values.is_empty() {
        return 0.0;
    }
    let middle = values.len() / 2;
    *values.select_nth_unstable_by(middle, f64::total_cmp).1
}

/// Median absolute deviation from the median, in units of the standard deviation of normal numbers
pub(crate) fn mad(x: &[f64]) -> f64 {
    let center = median(x.to_vec());
    1.482_602_218_505_602 * median(x.iter().map(|x| (x - center).abs()).collect())
}

/// Scale `S_n` of Rousseeuw and Croux (J. Am. Stat. Assoc. 88, 1273, 1993), without the factor for small samples
pub(crate) fn scale_sn(x: &[f64]) -> f64 {
    let n = x.len();
    if n < 2 {
        return 0.0;
    }
    let mut inner: Vec<f64> = x
        .iter()
        .map(|a| median(x.iter().map(|b| (a - b).abs()).collect()))
        .collect();
    let low = n.div_ceil(2) - 1;
    1.1926 * *inner.select_nth_unstable_by(low, f64::total_cmp).1
}

/// Scale `Q_n` of Rousseeuw and Croux, without the factor for small samples
pub(crate) fn scale_qn(x: &[f64]) -> f64 {
    let n = x.len();
    if n < 2 {
        return 0.0;
    }
    let mut distances: Vec<f64> = (1..n)
        .flat_map(|i| (0..i).map(move |j| (x[i] - x[j]).abs()))
        .collect();
    let half = n / 2 + 1;
    let index = half * (half - 1) / 2 - 1;
    2.219_144_465_985_076 * *distances.select_nth_unstable_by(index, f64::total_cmp).1
}

/// Solution `s` of `mean(rho(x / s)) = target` for a function `rho` that grows with the size of its argument
fn m_scale(x: &[f64], target: f64, rho: impl Fn(f64) -> f64) -> f64 {
    let largest = x.iter().fold(0.0, |m: f64, x| m.max(x.abs()));
    let mean = |s: f64| x.iter().map(|x| rho(x / s)).sum::<f64>() / x.len() as f64;
    let (mut low, mut high) = (largest * 1e-12, largest * 1e3);
    if largest == 0.0 || mean(low) < target {
        return 0.0;
    }
    for _ in 0..100 {
        let middle = (low * high).sqrt();
        if mean(middle) > target {
            low = middle;
        } else {
            high = middle;
        }
    }
    (low * high).sqrt()
}

/// Huber's "proposal 2" with the bound 1.345 (Robust Statistics, section 6.4)
pub(crate) fn scale_huber(x: &[f64]) -> f64 {
    const C: f64 = 1.345;
    // Expectation of `min(z^2, C^2)` for a normal `z`
    let tail = statrs::function::erf::erfc(C / std::f64::consts::SQRT_2);
    let density = (-0.5 * C * C).exp() / (2.0 * std::f64::consts::PI).sqrt();
    let target = 1.0 - tail - 2.0 * C * density + C * C * tail;
    m_scale(x, target, |r| (r * r).min(C * C))
}

/// M-scale with Tukey's bisquare function and the breakdown point 1/2 (Rousseeuw and Yohai, 1984)
pub(crate) fn scale_bisquare(x: &[f64]) -> f64 {
    const C: f64 = 1.547_645;
    m_scale(x, 0.5, |r| {
        let rest = 1.0 - (r / C).powi(2);
        1.0 - rest.max(0.0).powi(3)
    })
}

/// Errors above this multiple of the scale are the ones of outliers
const OUTLIER: f64 = 4.0;

/// ARMA model of a time series with isolated outliers, with the mean 0
///
/// This is an M-estimate: the coefficients solve `sum(w e de) = 0` for the errors `e` of the predictions, their
/// derivatives `de` and the weights `w` of the standardized errors (Martin and Yohai, Handbook of Statistics 5,
/// 119, 1985). A sample with an error above four times the scale is treated as missing: its prediction takes its
/// place for the next ones, so that an outlier spoils no other sample.
pub(crate) fn fit_robust_arma(
    x: &[f64],
    (p, q): (usize, usize),
    weight: &dyn Fn(f64) -> f64,
    scale_of: &dyn Fn(&[f64]) -> f64,
    max_iterations: usize,
    tolerance: f64,
) -> SignalResult<RobustFit> {
    let n = x.len();
    let first = p.max(q);
    let level = median(x.to_vec());
    let spread = mad(x);
    let largest = x.iter().fold(0.0, |m: f64, x| m.max(x.abs()));
    if n <= 2 * (first + 1) || spread <= 1e-13 * largest {
        return Err(SignalError::ValueError(
            "Most samples are equal or there are too few of them, a robust model can not be estimated"
                .to_string(),
        ));
    }
    let outside = |x: f64| (x - level).abs() > 4.0 * spread;
    let mut cleaned: Vec<f64> = x
        .iter()
        .map(|&x| if outside(x) { level } else { x })
        .collect();
    let start = fit_arma(&cleaned, p, q, 200, 1e-9)?;
    let (mut ar, mut ma) = (start.ar, start.ma);
    let mut scale = scale_of(&start.residuals[first..]);
    let mut changes: Vec<f64> = Vec::new();
    let mut converged = false;
    let mut residuals = vec![0.0; n];
    let mut weights = vec![1.0; n];
    let mut rejected = vec![false; n];
    loop {
        let mut errors = vec![0.0; n];
        // With a scale that is too small for the present model, one rejected sample leads to the next, because the
        // predictions follow each other instead of the signal. Then the samples themselves are used, with the scale of their errors.
        for replace in [true, false] {
            errors.fill(0.0);
            if !replace {
                let model = |t: usize| (0..=p).map(|i| ar[i] * x[t - i]).sum::<f64>();
                let mut plain = vec![0.0; n];
                for t in first..n {
                    plain[t] = model(t) - (1..=q).map(|i| ma[i] * plain[t - i]).sum::<f64>();
                }
                scale = scale_of(&plain[first..]).max(scale);
            }
            for t in first..n {
                let past: f64 = (1..=p).map(|i| -ar[i] * cleaned[t - i]).sum();
                let noise: f64 = (1..=q).map(|i| ma[i] * errors[t - i]).sum();
                let prediction = past + noise;
                residuals[t] = x[t] - prediction;
                let size = residuals[t] / scale;
                weights[t] = if size == 0.0 {
                    1.0
                } else {
                    weight(size).clamp(0.0, 1.0)
                };
                // A sample on the border would change its side for ever
                if changes.len() < 20 {
                    rejected[t] = size.abs() > OUTLIER;
                }
                (cleaned[t], errors[t]) = if rejected[t] && replace {
                    (prediction, 0.0)
                } else {
                    (x[t], residuals[t])
                };
            }
            let missing = rejected.iter().filter(|r| **r).count();
            if 2 * missing <= n {
                break;
            }
            if !replace {
                return Err(SignalError::ComputationError(
                    "More than half of the samples are outliers of the model".to_string(),
                ));
            }
        }
        if converged || changes.len() >= max_iterations {
            break;
        }
        let next_scale = scale_of(&residuals[first..]);
        if !(next_scale > 1e-13 * largest) {
            return Err(SignalError::ComputationError(
                "Most samples are predicted without error, the scale of the errors is 0"
                    .to_string(),
            ));
        }
        // Gauss-Newton step with the derivatives of the errors, which are filtered by 1 / B
        let inverse = |x: &[f64]| rational(&[1.0], &ma, x);
        let (outputs, inputs) = (inverse(&cleaned), inverse(&errors));
        let roots: Vec<f64> = (first..n)
            .map(|t| if rejected[t] { 0.0 } else { weights[t].sqrt() })
            .collect();
        let weighted = |x: &[f64], delay: usize, sign: f64| -> Vec<f64> {
            let pairs = (first..n).zip(&roots);
            pairs.map(|(t, w)| sign * w * x[t - delay]).collect()
        };
        let columns: Vec<Vec<f64>> = (1..=p)
            .map(|i| weighted(&outputs, i, -1.0))
            .chain((1..=q).map(|i| weighted(&inputs, i, 1.0)))
            .collect();
        let (step, _) = least_squares(&columns, &weighted(&errors, 0, 1.0));
        let moved = |old: &[f64], step: &[f64]| {
            let inner = old[1..].iter().zip(step).map(|(o, s)| o + s);
            stabilised(std::iter::once(1.0).chain(inner).collect())
        };
        let next = (moved(&ar, &step[..p]), moved(&ma, &step[p..]));
        let pairs = next.0.iter().zip(&ar).chain(next.1.iter().zip(&ma));
        let change = pairs.map(|(a, b)| (a - b).abs()).sum::<f64>();
        changes.push(change);
        converged = change < tolerance && (next_scale - scale).abs() < tolerance * next_scale;
        scale = next_scale;
        (ar, ma) = next;
    }
    Ok(RobustFit {
        ar,
        ma,
        scale,
        residuals,
        weights,
        changes,
        converged,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::prediction_error::tests::noise;

    /// Values of NumPy: `1.1926 lomed himed |xi - xj|` and the order statistic of `Q_n` by enumeration, the other
    /// ones with `scipy.optimize.brentq`
    #[test]
    fn scales() {
        let mut x = noise(101, 77);
        x[50] = 30.0;
        for (name, found, expected) in [
            ("mad", mad(&x), SCALES[0]),
            ("sn", scale_sn(&x), SCALES[1]),
            ("qn", scale_qn(&x), SCALES[2]),
            ("huber", scale_huber(&x), SCALES[3]),
            ("bisquare", scale_bisquare(&x), SCALES[4]),
        ] {
            assert!(
                (found / expected - 1.0).abs() < 1e-9,
                "{name} {found} {expected}"
            );
        }
        assert_eq!(scale_bisquare(&[0.0; 5]), 0.0);
    }

    const SCALES: [f64; 5] = [
        0.4210907890368205,
        0.3559044586530307,
        0.3192395707875675,
        0.3584420892340038,
        0.3790120262081337,
    ];

    #[test]
    fn outliers_do_not_change_the_model() {
        let e = noise(1500, 4321);
        let mut x = crate::prediction_error::rational(&[1.0, 0.5], &[1.0, -1.2, 0.5], &e);
        for t in (20..1500).step_by(40) {
            x[t] += if t % 80 == 20 { 15.0 } else { -12.0 };
        }
        let huber = |r: f64| (1.345 / r.abs()).min(1.0);
        let clean = crate::prediction_error::rational(&[1.0, 0.5], &[1.0, -1.2, 0.5], &e);
        let clean = fit_arma(&clean, 2, 1, 200, 1e-9).expect("fit");
        let fit = fit_robust_arma(&x, (2, 1), &huber, &mad, 100, 1e-6).expect("robust fit");
        assert!(fit.converged, "{:?}", fit.changes);
        let found = [fit.ar[1], fit.ar[2], fit.ma[1]];
        // The samples without outliers have about the same information
        let clean = [clean.ar[1], clean.ar[2], clean.ma[1]];
        let error = |found: &[f64]| {
            let pairs = found.iter().zip(clean);
            pairs.map(|(f, e)| (f - e).abs()).fold(0.0, f64::max)
        };
        assert!(error(&found) < 0.07, "{found:?} {clean:?}");
        let plain = fit_arma(&x, 2, 1, 200, 1e-9).expect("fit");
        let plain = [plain.ar[1], plain.ar[2], plain.ma[1]];
        assert!(error(&plain) > 0.3, "{plain:?}");
        for t in 2..1500 {
            let outlier = fit.residuals[t].abs() > 5.0 * fit.scale;
            assert_eq!(outlier, t % 40 == 20, "{t}");
        }
    }

    /// A transient into a sine: its model without errors, 1, -2 cos(0.1), 1, has roots on the unit circle, which
    /// `stabilised` moves to the radius 0.98
    #[test]
    fn signal_without_noise() {
        let mut x = vec![1.0, 0.5];
        for i in 2..256 {
            x.push(0.6 * x[i - 1] - 0.2 * x[i - 2] + 0.1 * (i as f64 * 0.1).sin());
        }
        let weight = |r: f64| (1.345 / r.abs()).min(1.0);
        let fit = fit_robust_arma(&x, (2, 0), &weight, &mad, 200, 1e-6).expect("fit");
        assert!(
            (fit.ar[1] + 1.96 * 0.1_f64.cos()).abs() < 1e-3,
            "{:?}",
            fit.ar
        );
        assert!((fit.ar[2] - 0.98 * 0.98).abs() < 1e-3, "{:?}", fit.ar);
    }
}
