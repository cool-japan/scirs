//! Upper tail of the studentized range distribution (Tukey 1953).
//!
//! For `k` group means and an independent variance estimate with `nu` degrees
//! of freedom (Copenhaver & Holland 1988, "Computation of the distribution of
//! the maximum studentized range statistic with application to multiple
//! significance testing of simple effects")
//!
//! ```text
//! P(Q > q) = int_0^inf f_nu(s) P(R_k > q s) ds
//! P(R_k > w) = k int phi(z) { Phi(z)^(k-1) - [Phi(z) - Phi(z-w)]^(k-1) } dz
//! ```
//!
//! with `f_nu` the density of `sqrt(chi^2_nu / nu)`. Both integrands are
//! positive, so small tail probabilities are computed without cancellation.
//! Both are analytic and decay at least exponentially, which makes the
//! trapezoidal rule converge geometrically (Trefethen & Weideman 2014).

use scirs2_core::numeric::erf::{norm_cdf, norm_pdf};
use statrs::function::gamma::ln_gamma;

/// Integrand values below `exp(-LOG_CUTOFF)` of the peak are ignored.
const LOG_CUTOFF: f64 = 42.0;

/// `P(R_k > w)`: upper tail of the range of `k` standard normal variables.
fn normal_range_sf(w: f64, k: f64) -> f64 {
    const STEP: f64 = 0.125;
    if w <= 0.0 {
        return 1.0;
    }
    // z is the maximum. For large w the mass sits near z = w/2, where the
    // integrand is a Gaussian of variance 1/2.
    let last = ((w / 2.0 + 10.0) / STEP).ceil() as i32;
    let sum: f64 = (-(10.0 / STEP) as i32..=last)
        .map(|i| {
            let z = f64::from(i) * STEP;
            let below = norm_cdf(z);
            if below == 0.0 {
                return 0.0;
            }
            // 1 - (1 - r)^(k-1), r = share of (-inf, z] outside the window
            let r = (norm_cdf(z - w) / below).min(1.0);
            let outside = -((k - 1.0) * (-r).ln_1p()).exp_m1();
            norm_pdf(z) * below.powf(k - 1.0) * outside
        })
        .sum();
    (k * STEP * sum).min(1.0)
}

/// `P(Q > q)` for `k >= 2` groups and `nu` degrees of freedom.
pub(crate) fn studentized_range_sf(q: f64, k: f64, nu: f64) -> f64 {
    if q.is_nan() || k.is_nan() || nu.is_nan() || k < 2.0 || nu <= 0.0 {
        return f64::NAN;
    }
    if q <= 0.0 {
        return 1.0;
    }
    if q.is_infinite() {
        return 0.0;
    }
    // In t = ln s the density of s becomes
    // 2 (nu/2)^(nu/2) / Gamma(nu/2) exp(nu (t - e^(2t)/2)).
    let half = nu / 2.0;
    let log_norm = std::f64::consts::LN_2 + half * half.ln() - ln_gamma(half);
    let log_integrand = |t: f64| {
        let range = normal_range_sf(q * t.exp(), k);
        log_norm + nu * (t - (2.0 * t).exp() / 2.0) + range.ln()
    };

    // The density peaks at t = 0 with standard deviation 1/sqrt(2 nu); a small
    // tail probability moves the peak to the left and narrows it.
    let width = (2.0 * nu).sqrt().recip().min(0.5);
    let mut peak = 0.0;
    let mut peak_value = log_integrand(peak);
    let mut stride = width;
    while stride > width / 16.0 {
        let left = log_integrand(peak - stride);
        if left > peak_value || !peak_value.is_finite() {
            peak -= stride;
            peak_value = left;
            if peak < -745.0 {
                return 0.0;
            }
        } else {
            let right = log_integrand(peak + stride);
            if right > peak_value {
                peak += stride;
                peak_value = right;
            } else {
                stride /= 2.0;
            }
        }
    }

    let half_line = |step: f64| -> f64 {
        let mut sum = 0.0;
        let mut t = peak + step;
        loop {
            let value = log_integrand(t) - peak_value;
            if !(value > -LOG_CUTOFF) {
                return sum;
            }
            sum += value.exp();
            t += step;
        }
    };
    let trapezoid = |step: f64| step * (1.0 + half_line(step) + half_line(-step));

    let mut step = width / 2.0;
    let mut estimate = trapezoid(step);
    for _ in 0..5 {
        step /= 2.0;
        let refined = trapezoid(step);
        let converged = (refined - estimate).abs() <= 1e-12 * refined;
        estimate = refined;
        if converged {
            break;
        }
    }
    (peak_value.exp() * estimate).clamp(0.0, 1.0)
}

#[cfg(test)]
mod tests {
    use super::studentized_range_sf;

    #[test]
    fn two_means_reduce_to_students_t() {
        for (q, nu, want) in [
            (3.0, 1.0, 0.2804377980075435),
            (5.0, 4.0, 0.024110110551390906),
            (30.0, 20.0, 3.4985596259119424e-15),
            (0.01, 3.0, 0.9948020790795611),
        ] {
            let got = studentized_range_sf(q, 2.0, nu);
            assert!((got - want).abs() < 1e-10, "{q} {nu}: {got} {want}");
        }
    }

    /// scipy.stats.studentized_range.sf
    #[test]
    fn more_means() {
        for (q, k, nu, want) in [
            (3.5, 3.0, 10.0, 0.07710331083841038),
            (4.2, 10.0, 1000.0, 0.08870608004106839),
            (1.0, 7.0, 3.0, 0.9819655172567712),
            (6.0, 20.0, 12.0, 0.06238797562048448),
        ] {
            let got = studentized_range_sf(q, k, nu);
            assert!((got - want).abs() < 1e-9, "{q} {k} {nu}: {got} {want}");
        }
        assert_eq!(studentized_range_sf(0.0, 3.0, 5.0), 1.0);
    }
}
