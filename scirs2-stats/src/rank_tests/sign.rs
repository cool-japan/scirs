//! Null distribution of the sign test: `Binomial(n, 1/2)`.

/// Stirling series remainder `ln n! - [(n + 1/2) ln n - n + ln(2 pi)/2]`
/// (DLMF 5.11.1).
fn stirling_error(n: f64) -> f64 {
    if n < 16.0 {
        // n! is exact in f64 here.
        let factorial: f64 = (1..=n as u32).map(f64::from).product();
        return factorial.ln() - ((n + 0.5) * n.ln() - n + 0.5 * (2.0 * std::f64::consts::PI).ln());
    }
    let m = 1.0 / (n * n);
    (1.0 / 12.0 - m * (1.0 / 360.0 - m * (1.0 / 1260.0 - m * (1.0 / 1680.0 - m / 1188.0)))) / n
}

/// `C(n, k) / 2^n`.
///
/// Uses the saddle-point form of Loader (2000), "Fast and Accurate
/// Computation of Binomial Probabilities": the exponent is the deviance
/// itself, not a difference of log-gammas of size `n ln n`, so the relative
/// error does not grow with `n`.
fn pmf(k: u64, n: u64) -> f64 {
    if k > n {
        return 0.0;
    }
    if k == 0 || k == n {
        return (-(n as f64)).exp2();
    }
    let (kf, nf) = (k as f64, n as f64);
    let rest = nf - kf;
    let d = (kf - rest) / nf;
    let deviance = kf * d.ln_1p() + rest * (-d).ln_1p();
    let correction = stirling_error(nf) - stirling_error(kf) - stirling_error(rest);
    (correction - deviance).exp() * (nf / (2.0 * std::f64::consts::PI * kf * rest)).sqrt()
}

/// `P(X <= k)` for `X ~ Binomial(n, 1/2)`, accurate in both tails.
pub(crate) fn binomial_half_cdf(k: u64, n: u64) -> f64 {
    if k >= n {
        return 1.0;
    }
    if k >= n - k {
        // The complement P(X >= k+1) = P(X <= n-k-1) is at most 1/2.
        return 1.0 - binomial_half_cdf(n - k - 1, n);
    }
    // Terms relative to the largest one, walking away from the centre.
    let mut term = 1.0;
    let mut sum = 1.0;
    for i in (1..=k).rev() {
        term *= i as f64 / (n - i + 1) as f64;
        sum += term;
        if term < sum * f64::EPSILON / 4.0 {
            break;
        }
    }
    (pmf(k, n) * sum).min(1.0)
}
