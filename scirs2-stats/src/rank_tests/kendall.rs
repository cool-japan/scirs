//! Null distribution of Kendall's `C - D`.

use super::{average_ranks, Tail};
use scirs2_core::numeric::erf::{norm_cdf, norm_sf};

/// Counts of pairs of observations by relative order.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(crate) struct PairCounts {
    pub concordant: i64,
    pub discordant: i64,
    /// Pairs tied in x only.
    pub tied_x: i64,
    /// Pairs tied in y only.
    pub tied_y: i64,
}

impl PairCounts {
    pub(crate) fn new(x: &[f64], y: &[f64]) -> Self {
        use std::cmp::Ordering::Equal;
        let mut counts = Self::default();
        for i in 0..x.len() {
            for j in (i + 1)..x.len() {
                // Comparing, not subtracting: products and differences of
                // the values may under- or overflow.
                let dx = x[i].partial_cmp(&x[j]).unwrap_or(Equal);
                let dy = y[i].partial_cmp(&y[j]).unwrap_or(Equal);
                match (dx, dy) {
                    (Equal, Equal) => {}
                    (Equal, _) => counts.tied_x += 1,
                    (_, Equal) => counts.tied_y += 1,
                    _ if dx == dy => counts.concordant += 1,
                    _ => counts.discordant += 1,
                }
            }
        }
        counts
    }

    pub(crate) fn score(&self) -> f64 {
        (self.concordant - self.discordant) as f64
    }

    /// Tau-b; `None` if either variable is constant.
    pub(crate) fn tau_b(&self) -> Option<f64> {
        let untied = self.concordant + self.discordant;
        let x = (untied + self.tied_y) as f64;
        let y = (untied + self.tied_x) as f64;
        (x > 0.0 && y > 0.0).then(|| (self.score() / x.sqrt() / y.sqrt()).clamp(-1.0, 1.0))
    }
}

/// p-value of Kendall's test: exact for untied samples that are small or
/// almost perfectly ordered, normal otherwise.
pub(crate) fn p_value(x: &[f64], y: &[f64], counts: &PairCounts, tail: Tail) -> f64 {
    let n = x.len();
    let (_, x_groups) = average_ranks(x);
    let (_, y_groups) = average_ranks(y);
    let untied = x_groups.len() == n && y_groups.len() == n;
    let rare = counts.concordant.min(counts.discordant);
    if untied && (n <= 33 || rare <= 1) {
        return exact(n, counts, tail);
    }

    // Var(C - D) under H0 with ties: Kendall & Gibbons, *Rank Correlation
    // Methods*, 5th ed., eq. 4.4 ff.
    let nf = n as f64;
    let sum = |groups: &[usize], f: &dyn Fn(f64) -> f64| -> f64 {
        groups.iter().map(|&t| f(t as f64)).sum()
    };
    let linear = |t: f64| t * (t - 1.0) * (2.0 * t + 5.0);
    let pairs = |t: f64| t * (t - 1.0);
    let triples = |t: f64| t * (t - 1.0) * (t - 2.0);
    let ordered_pairs = nf * (nf - 1.0);
    let mut variance = (linear(nf) - sum(&x_groups, &linear) - sum(&y_groups, &linear)) / 18.0
        + sum(&x_groups, &pairs) * sum(&y_groups, &pairs) / (2.0 * ordered_pairs);
    if n > 2 {
        variance += sum(&x_groups, &triples) * sum(&y_groups, &triples)
            / (9.0 * ordered_pairs * (nf - 2.0));
    }
    let z = counts.score() / variance.sqrt();
    match tail {
        Tail::TwoSided => (2.0 * norm_sf(z.abs())).min(1.0),
        Tail::Greater => norm_sf(z),
        Tail::Less => norm_cdf(z),
    }
}

fn exact(n: usize, counts: &PairCounts, tail: Tail) -> f64 {
    let (concordant, discordant) = (counts.concordant as usize, counts.discordant as usize);
    match tail {
        // Few discordant pairs speak for a positive association.
        Tail::Greater => inversion_cdf(n, discordant),
        Tail::Less => inversion_cdf(n, concordant),
        Tail::TwoSided => (2.0 * inversion_cdf(n, concordant.min(discordant))).min(1.0),
    }
}

/// `P(I <= c)` for the number `I` of inversions of a uniformly random
/// permutation of `n` items, which is the null distribution of the number of
/// discordant (or concordant) pairs.
pub(crate) fn inversion_cdf(n: usize, c: usize) -> f64 {
    let most = n * n.saturating_sub(1) / 2;
    if c >= most {
        return 1.0;
    }
    if 2 * c >= most {
        // I and most - I have the same distribution.
        return 1.0 - inversion_cdf(n, most - c - 1);
    }
    inversion_probabilities(n, c).iter().sum::<f64>().min(1.0)
}

/// `P(I = i)` for `i = 0..=c`. Inserting item `m` into a random permutation
/// adds 0..m-1 inversions with equal probability, so each step averages a
/// window of the previous one (Kendall 1938); no subtraction is involved.
pub(crate) fn inversion_probabilities(n: usize, c: usize) -> Vec<f64> {
    let mut current = vec![0.0; c + 1];
    current[0] = 1.0;
    let mut reach = 0usize;
    for m in 2..=n {
        reach = (reach + m - 1).min(c);
        for i in (0..=reach).rev() {
            let window: f64 = current[i.saturating_sub(m - 1)..=i].iter().sum();
            current[i] = window / m as f64;
        }
    }
    current
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn inversion_distribution_matches_mahonian_numbers() {
        // OEIS A008302, row n = 5: 1, 4, 9, 15, 20, 22, 20, ...; 5! = 120.
        let mut running = 0.0;
        for (c, count) in [1.0, 4.0, 9.0, 15.0, 20.0, 22.0, 20.0, 15.0, 9.0, 4.0, 1.0]
            .into_iter()
            .enumerate()
        {
            running += count;
            assert!((inversion_cdf(5, c) - running / 120.0).abs() < 1e-15, "{c}");
        }
        // 20 items: P(I = 0) = 1/20!
        let want = 1.0 / (1..=20).map(f64::from).product::<f64>();
        assert!((inversion_cdf(20, 0) / want - 1.0).abs() < 1e-14);
    }
}
