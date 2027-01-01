//! Null distribution of the Mann-Whitney U statistic.

use super::{average_ranks, tie_term, Tail};
use crate::error::{StatsError, StatsResult};
use scirs2_core::numeric::erf::norm_sf;

/// Largest number of table updates the exact distribution may cost (about a
/// second); balanced samples of roughly 170 + 170 stay below it.
const MAX_EXACT_WORK: u128 = 500_000_000;

struct Ranked {
    u1: f64,
    pairs: f64,
    groups: Vec<usize>,
}

fn rank(x: &[f64], y: &[f64]) -> Ranked {
    let combined: Vec<f64> = x.iter().chain(y).copied().collect();
    let (ranks, groups) = average_ranks(&combined);
    let n1 = x.len() as f64;
    Ranked {
        u1: ranks[..x.len()].iter().sum::<f64>() - n1 * (n1 + 1.0) / 2.0,
        pairs: n1 * y.len() as f64,
        groups,
    }
}

/// U of the first sample and its normal-approximation p-value with the tie
/// correction of the variance (Hollander & Wolfe, sec. 4.1).
pub(crate) fn asymptotic(x: &[f64], y: &[f64], tail: Tail, continuity: bool) -> (f64, f64) {
    let Ranked { u1, pairs, groups } = rank(x, y);
    let u2 = pairs - u1;
    let n = (x.len() + y.len()) as f64;
    let variance = pairs / 12.0 * ((n + 1.0) - tie_term(&groups) / (n * (n - 1.0)));
    if groups.len() < 2 || variance <= 0.0 {
        return (u1, 1.0);
    }
    let (u, sides) = match tail {
        Tail::Greater => (u1, 1.0),
        Tail::Less => (u2, 1.0),
        Tail::TwoSided => (u1.max(u2), 2.0),
    };
    let shift = if continuity { 0.5 } else { 0.0 };
    let z = (u - pairs / 2.0 - shift) / variance.sqrt();
    (u1, (sides * norm_sf(z)).min(1.0))
}

/// U of the first sample and its exact p-value.
///
/// # Errors
///
/// Tied values (the null distribution of U then depends on the ties) and
/// sample sizes whose table would exceed [`MAX_EXACT_WORK`].
pub(crate) fn exact(x: &[f64], y: &[f64], tail: Tail) -> StatsResult<(f64, f64)> {
    let Ranked { u1, groups, .. } = rank(x, y);
    if groups.iter().any(|&g| g > 1) {
        return Err(StatsError::InvalidArgument(
            "the exact Mann-Whitney distribution requires samples without ties; \
             use the normal approximation"
                .to_string(),
        ));
    }
    let too_large = || {
        StatsError::InvalidArgument(format!(
            "samples of size {} and {} are too large for the exact Mann-Whitney \
             distribution; use the normal approximation",
            x.len(),
            y.len()
        ))
    };
    let pairs = x.len().checked_mul(y.len()).ok_or_else(too_large)?;
    // Without ties U is an integer in 0..=pairs.
    let u1_count = u1.round() as usize;
    let u2_count = pairs - u1_count;
    let smaller = u1_count.min(u2_count);
    if pairs as u128 * (smaller as u128 + 1) > MAX_EXACT_WORK {
        return Err(too_large());
    }

    let distribution = lower_probabilities(x.len(), y.len(), smaller);
    let extreme: f64 = distribution.iter().sum();
    // P(U >= u) at the larger of the two U values, i.e. the bulk side.
    let bulk = 1.0 - (extreme - distribution[smaller]);
    let p = match tail {
        Tail::TwoSided => 2.0 * extreme,
        Tail::Less if u1_count <= u2_count => extreme,
        Tail::Greater if u2_count <= u1_count => extreme,
        _ => bulk,
    };
    Ok((u1, p.clamp(0.0, 1.0)))
}

/// `P(U = u)` for `u = 0..=u_max`.
///
/// Mann & Whitney (1947) count the arrangements by looking at the largest
/// observation: `f(m, n, u) = f(m-1, n, u-n) + f(m, n-1, u)`. Divided by
/// `C(m+n, m)` this becomes a weighted mean of probabilities,
///
/// ```text
/// P(m, n, u) = m/(m+n) P(m-1, n, u-n) + n/(m+n) P(m, n-1, u),
/// ```
///
/// which cannot overflow and, having no subtraction, keeps the relative
/// accuracy of the smallest probabilities.
fn lower_probabilities(m: usize, n: usize, u_max: usize) -> Vec<f64> {
    let (short, long) = (m.min(n), m.max(n));
    let width = u_max + 1;
    // Row i holds P(i, j, .) for the current j.
    let mut table = vec![0.0; (short + 1) * width];
    for row in table.chunks_exact_mut(width) {
        row[0] = 1.0;
    }
    for j in 1..=long {
        for i in 1..=short {
            let (above, row) = table.split_at_mut(i * width);
            let above = &above[(i - 1) * width..];
            let row = &mut row[..width];
            let total = (i + j) as f64;
            let (from_i, from_j) = (i as f64 / total, j as f64 / total);
            for (u, p) in row.iter_mut().enumerate() {
                *p *= from_j;
                if u >= j {
                    *p += from_i * above[u - j];
                }
            }
        }
    }
    table.split_off(short * width)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Enumerate every arrangement for small sizes.
    #[test]
    fn exact_distribution_matches_enumeration() {
        for m in 1..=5usize {
            for n in 1..=5usize {
                let mut counts = vec![0u32; m * n + 1];
                for mask in 0u32..(1 << (m + n)) {
                    if mask.count_ones() as usize != m {
                        continue;
                    }
                    let mut below = 0;
                    let mut u = 0;
                    for bit in 0..(m + n) {
                        if mask >> bit & 1 == 1 {
                            u += below;
                        } else {
                            below += 1;
                        }
                    }
                    counts[u] += 1;
                }
                let total: u32 = counts.iter().sum();
                let got = lower_probabilities(m, n, m * n);
                for (u, &c) in counts.iter().enumerate() {
                    let want = f64::from(c) / f64::from(total);
                    assert!((got[u] - want).abs() <= 1e-15, "m={m} n={n} u={u}");
                }
            }
        }
    }
}
