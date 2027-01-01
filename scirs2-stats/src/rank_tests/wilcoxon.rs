//! Wilcoxon signed-rank statistic with the normal approximation.

use super::{average_ranks, tie_term, Tail};
use crate::error::{StatsError, StatsResult};
use scirs2_core::numeric::erf::{norm_cdf, norm_sf};

/// Treatment of zero differences.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum ZeroMethod {
    /// Drop them (Wilcoxon 1945).
    Wilcox,
    /// Rank them, then drop their ranks (Pratt 1959).
    Pratt,
    /// Rank them and give half of their ranks to each sign.
    ZSplit,
}

/// Statistic and p-value from the paired differences.
///
/// The statistic is `min(W+, W-)` for the two-sided test and `W+` otherwise.
/// Under Pratt's method the zeros carry ranks `1..=n0` that belong to neither
/// sum, so their share leaves the mean and the variance (Cureton 1967).
pub(crate) fn asymptotic(
    differences: &[f64],
    zero_method: ZeroMethod,
    tail: Tail,
    continuity: bool,
) -> StatsResult<(f64, f64)> {
    let zeros = differences.iter().filter(|&&d| d == 0.0).count();
    if zeros == differences.len() {
        return Err(StatsError::InvalidArgument(
            "All differences are zero, cannot perform Wilcoxon test".to_string(),
        ));
    }
    let ranked: Vec<f64> = differences
        .iter()
        .copied()
        .filter(|&d| zero_method != ZeroMethod::Wilcox || d != 0.0)
        .collect();
    let magnitudes: Vec<f64> = ranked.iter().map(|d| d.abs()).collect();
    let (ranks, mut groups) = average_ranks(&magnitudes);

    let (mut plus, mut minus) = (0.0, 0.0);
    for (&d, &rank) in ranked.iter().zip(&ranks) {
        if d > 0.0 {
            plus += rank;
        } else if d < 0.0 {
            minus += rank;
        } else if zero_method == ZeroMethod::ZSplit {
            plus += rank / 2.0;
            minus += rank / 2.0;
        }
    }

    let n = ranked.len() as f64;
    let mut mean = n * (n + 1.0) / 4.0;
    let mut variance = n * (n + 1.0) * (2.0 * n + 1.0);
    if zero_method == ZeroMethod::Pratt && zeros > 0 {
        let n0 = zeros as f64;
        mean -= n0 * (n0 + 1.0) / 4.0;
        variance -= n0 * (n0 + 1.0) * (2.0 * n0 + 1.0);
        // The zeros are the group of smallest magnitudes.
        groups.remove(0);
    }
    variance = (variance - tie_term(&groups) / 2.0) / 24.0;
    let sd = variance.sqrt();

    let mut deviation = plus - mean;
    if continuity {
        deviation -= 0.5
            * match tail {
                Tail::Greater => 1.0,
                Tail::Less => -1.0,
                Tail::TwoSided if deviation == 0.0 => 0.0,
                Tail::TwoSided => deviation.signum(),
            };
    }
    let z = deviation / sd;
    Ok(match tail {
        Tail::TwoSided => (plus.min(minus), (2.0 * norm_sf(z.abs())).min(1.0)),
        Tail::Greater => (plus, norm_sf(z)),
        Tail::Less => (plus, norm_cdf(z)),
    })
}
