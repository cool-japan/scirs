//! Two-sample Kolmogorov-Smirnov statistic and its null distribution.

use super::Tail;
use std::f64::consts::PI;

/// Up to this many lattice points the exact distribution is used (a fraction
/// of a second); it covers every pair of samples of 10 000 observations.
const MAX_EXACT_POINTS: u128 = 100_000_000;

/// Statistic and p-value for the alternatives
///
/// * `Greater`: `F_x > F_y` somewhere, i.e. x tends to be *smaller*;
/// * `Less`: `F_x < F_y` somewhere, i.e. x tends to be larger.
pub(crate) fn two_sample(x: &[f64], y: &[f64], tail: Tail) -> (f64, f64) {
    let mut xs = x.to_vec();
    let mut ys = y.to_vec();
    xs.sort_by(f64::total_cmp);
    ys.sort_by(f64::total_cmp);
    let (n1, n2) = (xs.len(), ys.len());

    // F_x - F_y in units of 1/(n1 n2), exact in integers. Equal values are
    // consumed together: inside a tie neither ECDF has a defined value.
    let (mut above, mut below) = (0i128, 0i128);
    let (mut i, mut j) = (0, 0);
    while i < n1 && j < n2 {
        let value = xs[i].min(ys[j]);
        while i < n1 && xs[i] <= value {
            i += 1;
        }
        while j < n2 && ys[j] <= value {
            j += 1;
        }
        let gap = i as i128 * n2 as i128 - j as i128 * n1 as i128;
        above = above.max(gap);
        below = below.max(-gap);
    }

    let gap = match tail {
        Tail::Greater => above,
        Tail::Less => below,
        Tail::TwoSided => above.max(below),
    };
    let d = gap as f64 / (n1 as f64 * n2 as f64);
    if gap == 0 {
        return (0.0, 1.0);
    }
    let p = if n1 as u128 * n2 as u128 <= MAX_EXACT_POINTS {
        exact_sf(n1, n2, gap, tail)
    } else {
        asymptotic_sf(n1, n2, d, tail)
    };
    (d, p.clamp(0.0, 1.0))
}

/// `P(D >= gap / (n1 n2))` for continuous distributions.
///
/// Under H0 the merged sample is a uniformly random lattice path from (0, 0)
/// to (n1, n2) (Hodges 1957). Let `v(i, j)` be the probability that a path has
/// touched the rejection region, given that it passes (i, j): 1 inside the
/// region, otherwise the mean of its predecessors weighted by the chance
/// `i/(i+j)`, `j/(i+j)` that the last step came from them. Summing the
/// violating paths directly, instead of `1 - inside`, keeps tiny p-values.
fn exact_sf(n1: usize, n2: usize, gap: i128, tail: Tail) -> f64 {
    // The recursion runs along the longer sample, one column of the shorter.
    let (long, short, tail) = if n1 >= n2 {
        (n1, n2, tail)
    } else {
        let mirrored = match tail {
            Tail::Greater => Tail::Less,
            Tail::Less => Tail::Greater,
            Tail::TwoSided => Tail::TwoSided,
        };
        (n2, n1, mirrored)
    };
    let (step_long, step_short) = (short as i64, long as i64);
    // gap <= n1 n2 <= MAX_EXACT_POINTS
    let gap = gap as i64;
    let violates = |difference: i64| match tail {
        Tail::Greater => difference >= gap,
        Tail::Less => -difference >= gap,
        Tail::TwoSided => difference.abs() >= gap,
    };

    let mut column = vec![0.0f64; short + 1];
    for i in 0..=long {
        let mut difference = i as i64 * step_long;
        for j in 0..=short {
            column[j] = if violates(difference) {
                1.0
            } else if i + j == 0 {
                0.0
            } else {
                let from_long = if i > 0 { i as f64 * column[j] } else { 0.0 };
                let from_short = if j > 0 { j as f64 * column[j - 1] } else { 0.0 };
                (from_long + from_short) / (i + j) as f64
            };
            difference -= step_short;
        }
    }
    column[short]
}

/// Large-sample approximation of [`exact_sf`].
///
/// One-sided: Hodges (1957), eq. 5.3. Two-sided: the Kolmogorov limit at the
/// effective sample size `n1 n2/(n1+n2)`, with the argument shifted by the
/// O(1/n) corrections of Vrbik (2018), "Small-Sample Corrections to
/// Kolmogorov-Smirnov Test Statistic".
fn asymptotic_sf(n1: usize, n2: usize, d: f64, tail: Tail) -> f64 {
    let m = n1.max(n2) as f64;
    let n = n1.min(n2) as f64;
    let effective = m * n / (m + n);
    let z = effective.sqrt() * d;
    if tail == Tail::TwoSided {
        let shifted = z + 1.0 / (6.0 * effective.sqrt()) + (z - 1.0) / (4.0 * effective);
        return kolmogorov_sf(shifted);
    }
    (-2.0 * z * z - 2.0 * z / 3.0 * (m + 2.0 * n) / (m * n * (m + n)).sqrt()).exp()
}

/// Survival function of the limiting Kolmogorov distribution.
pub(crate) fn kolmogorov_sf(z: f64) -> f64 {
    if z <= 0.0 {
        return 1.0;
    }
    if z < 1.0 {
        // Jacobi's theta transformation (DLMF 20.7.32) of the series below:
        // here it converges in a few terms, the alternating one does not.
        let cdf: f64 = (0..6)
            .map(|k| {
                let odd = f64::from(2 * k + 1);
                (-(odd * PI / z).powi(2) / 8.0).exp()
            })
            .sum::<f64>()
            * (2.0 * PI).sqrt()
            / z;
        return 1.0 - cdf;
    }
    2.0 * (1..=6)
        .map(|k| {
            let sign = if k % 2 == 1 { 1.0 } else { -1.0 };
            sign * (-2.0 * (f64::from(k) * z).powi(2)).exp()
        })
        .sum::<f64>()
}

#[cfg(test)]
mod tests {
    use super::*;

    /// All arrangements of small samples, both directions.
    #[test]
    fn exact_p_values_match_enumeration() {
        for m in 1..=5usize {
            for n in 1..=5usize {
                let mut gaps = Vec::new();
                for mask in 0u32..(1 << (m + n)) {
                    if mask.count_ones() as usize != m {
                        continue;
                    }
                    let (mut i, mut j) = (0i128, 0i128);
                    let (mut above, mut below) = (0i128, 0i128);
                    for bit in 0..(m + n) {
                        if mask >> bit & 1 == 1 {
                            i += 1;
                        } else {
                            j += 1;
                        }
                        let gap = i * n as i128 - j * m as i128;
                        above = above.max(gap);
                        below = below.max(-gap);
                    }
                    gaps.push((above, below));
                }
                let total = gaps.len() as f64;
                for gap in 1..=(m * n) as i128 {
                    let share = |f: &dyn Fn(&(i128, i128)) -> bool| {
                        gaps.iter().filter(|g| f(g)).count() as f64 / total
                    };
                    let cases = [
                        (Tail::Greater, share(&|g| g.0 >= gap)),
                        (Tail::Less, share(&|g| g.1 >= gap)),
                        (Tail::TwoSided, share(&|g| g.0.max(g.1) >= gap)),
                    ];
                    for (tail, want) in cases {
                        let got = exact_sf(m, n, gap, tail);
                        assert!((got - want).abs() < 1e-14, "{m} {n} {gap} {tail:?}");
                    }
                }
            }
        }
    }

    #[test]
    fn kolmogorov_branches_join() {
        let left = kolmogorov_sf(1.0 - 1e-13);
        let right = kolmogorov_sf(1.0);
        assert!((left - right).abs() < 1e-12, "{left} {right}");
        // mpmath: 2 sum (-1)^(k-1) exp(-2 k^2)
        assert!((right - 0.269_999_671_677_354_56).abs() < 1e-15);
    }

    /// scipy.stats.kstwo.sf(d, 8571) and Hodges' formula
    #[test]
    fn large_sample_approximation() {
        // The relative error of the expansion grows slowly into the far tail.
        for (d, want, tolerance) in [
            (0.005, 0.9821919448745556, 2e-3),
            (0.01, 0.35577624429321764, 2e-3),
            (0.02, 0.002075777528008902, 2e-3),
            (0.05, 4.623614963013288e-19, 2e-2),
        ] {
            let got = asymptotic_sf(20_000, 15_000, d, Tail::TwoSided);
            crate::rank_tests::assert_rel(got, want, tolerance, "two-sided");
        }
        let got = asymptotic_sf(15_000, 20_000, 0.01, Tail::Less);
        crate::rank_tests::assert_rel(got, 0.17838528885534946, 1e-12, "one-sided");
        // It joins the exact distribution where that ends.
        for tail in [Tail::TwoSided, Tail::Greater] {
            let (m, n, gap) = (5000usize, 4001usize, 800_000i128);
            let exact = exact_sf(m, n, gap, tail);
            let approximate = asymptotic_sf(m, n, gap as f64 / (m * n) as f64, tail);
            crate::rank_tests::assert_rel(approximate, exact, 0.01, "join");
        }
    }
}
