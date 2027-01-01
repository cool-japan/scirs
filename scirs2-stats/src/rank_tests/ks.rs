//! Kolmogorov-Smirnov statistics of one and two samples and their null
//! distributions.

use super::Tail;
use crate::error::{StatsError, StatsResult};
use std::f64::consts::PI;

/// Up to this many lattice points the exact distribution is used (a fraction
/// of a second); it covers every pair of samples of 10 000 observations.
const MAX_EXACT_POINTS: u128 = 100_000_000;

/// Largest one-sample size for the exact one- and two-sided distributions.
const MAX_EXACT_ONE_SIDED: usize = 100_000;
const MAX_EXACT_TWO_SIDED: usize = 1000;

/// One-sample statistic and p-value from the values `F(x_i)` of the
/// hypothesised distribution function.
///
/// `Greater` looks at `F_n > F`, `Less` at `F_n < F`, as [`two_sample`].
pub(crate) fn one_sample(mut probabilities: Vec<f64>, tail: Tail) -> StatsResult<(f64, f64)> {
    if probabilities.iter().any(|u| !(0.0..=1.0).contains(u)) {
        return Err(StatsError::InvalidArgument(
            "the distribution function must map the sample to probabilities".to_string(),
        ));
    }
    probabilities.sort_by(f64::total_cmp);
    let n = probabilities.len();
    let (mut above, mut below) = (0.0f64, 0.0f64);
    for (i, u) in probabilities.iter().enumerate() {
        above = above.max((i + 1) as f64 / n as f64 - u);
        below = below.max(u - i as f64 / n as f64);
    }
    let (d, p) = match tail {
        Tail::Greater => (above, one_sided_sf(n, above)),
        Tail::Less => (below, one_sided_sf(n, below)),
        Tail::TwoSided => {
            let d = above.max(below);
            (d, two_sided_sf(n, d))
        }
    };
    Ok((d, p.clamp(0.0, 1.0)))
}

/// `P(D_n^+ >= d)`: the finite sum of Birnbaum & Tingey (1951). Its terms are
/// positive, so the far tail keeps its relative accuracy.
fn one_sided_sf(n: usize, d: f64) -> f64 {
    if d <= 0.0 {
        return 1.0;
    }
    if d >= 1.0 {
        return 0.0;
    }
    let size = n as f64;
    if n > MAX_EXACT_ONE_SIDED {
        // Smirnov's limit with its O(1/n) shift, see [`asymptotic_sf`]
        return (-(6.0 * size * d + 1.0).powi(2) / (18.0 * size)).exp();
    }
    // j = 0: d * d^-1 * (1 - d)^n
    let mut sum = (size * (-d).ln_1p()).exp();
    let mut ln_binomial = 0.0;
    for j in 1..n {
        let fraction = j as f64 / size;
        let rest = 1.0 - d - fraction;
        if rest <= 0.0 {
            break;
        }
        ln_binomial += ((n - j + 1) as f64 / j as f64).ln();
        sum += d
            * (ln_binomial + (j as f64 - 1.0) * (d + fraction).ln() + (n - j) as f64 * rest.ln())
                .exp();
    }
    sum
}

/// `P(D_n >= d)`.
fn two_sided_sf(n: usize, d: f64) -> f64 {
    let size = n as f64;
    if size * d <= 0.5 {
        return 1.0;
    }
    // P(D+ >= d or D- >= d). Both at once is impossible for d > 1/2 and has a
    // probability of the order of p^4 otherwise: below rounding here.
    let doubled = 2.0 * one_sided_sf(n, d);
    if d >= 0.5 || doubled <= 1e-5 {
        return doubled;
    }
    if n > MAX_EXACT_TWO_SIDED {
        return kolmogorov_sf(vrbik_shift(size.sqrt() * d, size));
    }
    1.0 - two_sided_cdf(n, d)
}

/// `P(D_n < d)` as `n!/n^n (H^n)_kk` with Durbin's matrix, in the form of
/// Marsaglia, Tsang & Wang (2003), J. Stat. Softw. 8(18): `nd = k - h` with
/// `0 <= h < 1` and H of order `2k - 1`.
fn two_sided_cdf(n: usize, d: f64) -> f64 {
    let scaled = n as f64 * d;
    let k = scaled.floor() as usize + 1;
    let h = k as f64 - scaled;
    let order = 2 * k - 1;

    let mut inverse_factorial = vec![1.0f64; order + 1];
    for i in 1..=order {
        inverse_factorial[i] = inverse_factorial[i - 1] / i as f64;
    }
    let mut matrix = vec![0.0f64; order * order];
    for row in 0..order {
        for column in 0..order.min(row + 2) {
            matrix[row * order + column] = inverse_factorial[row + 1 - column];
        }
    }
    let mut power = 1.0;
    for i in 0..order {
        power *= h;
        // The first column and, by symmetry, the last row
        matrix[i * order] -= power * inverse_factorial[i + 1];
        matrix[(order - 1) * order + (order - 1 - i)] -= power * inverse_factorial[i + 1];
    }
    if h > 0.5 {
        matrix[(order - 1) * order] +=
            (2.0 * h - 1.0).powi(order as i32) * inverse_factorial[order];
    }

    // n!/n^n spread over the n factors keeps row k of H^i of moderate size,
    // and a vector is enough: only one element of the power is needed.
    let mut row = vec![0.0f64; order];
    row[k - 1] = 1.0;
    let mut next = vec![0.0f64; order];
    for step in 1..=n {
        next.fill(0.0);
        for (i, &weight) in row.iter().enumerate() {
            let last = order.min(i + 2);
            for (target, element) in next[..last].iter_mut().zip(&matrix[i * order..]) {
                *target += weight * element;
            }
        }
        let factor = step as f64 / n as f64;
        for (target, value) in row.iter_mut().zip(&next) {
            *target = value * factor;
        }
    }
    row[k - 1]
}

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
/// effective sample size `n1 n2/(n1+n2)`, see [`vrbik_shift`].
fn asymptotic_sf(n1: usize, n2: usize, d: f64, tail: Tail) -> f64 {
    let m = n1.max(n2) as f64;
    let n = n1.min(n2) as f64;
    let effective = m * n / (m + n);
    let z = effective.sqrt() * d;
    if tail == Tail::TwoSided {
        return kolmogorov_sf(vrbik_shift(z, effective));
    }
    (-2.0 * z * z - 2.0 * z / 3.0 * (m + 2.0 * n) / (m * n * (m + n)).sqrt()).exp()
}

/// Argument of the limiting distribution for `z = sqrt(n) d`, with the O(1/n)
/// corrections of Vrbik (2018), "Small-Sample Corrections to Kolmogorov-Smirnov
/// Test Statistic".
fn vrbik_shift(z: f64, n: f64) -> f64 {
    z + 1.0 / (6.0 * n.sqrt()) + (z - 1.0) / (4.0 * n)
}

/// Survival function of the limiting Kolmogorov distribution.
fn kolmogorov_sf(z: f64) -> f64 {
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

    /// scipy.special.smirnov(n, d) and, up to n = 140, scipy.stats.kstwo.sf(d, n).
    /// Above that SciPy uses a series good to about 1e-6, so the two-sided value
    /// for n = 200 comes from a 60-digit boundary-crossing recursion.
    #[test]
    fn one_sample_distributions() {
        for (n, d, one, two) in [
            (1, 0.7, 0.30000000000000004, 0.6000000000000001),
            (3, 0.7, 0.027000000000000014, 0.05400000000000003),
            (3, 0.2, 0.712, 0.9982222222222222),
            (10, 0.1, 0.7642052309, 0.99963712),
            (10, 0.35, 0.06698659406601565, 0.1339605462624991),
            (10, 0.9, 9.999999999999978e-11, 1.9999999999999957e-10),
            (57, 0.05, 0.728058525832233, 0.9975086906262786),
            (57, 0.13, 0.13355142451366123, 0.26651764478280526),
            (200, 0.08, 0.07322575739297707, 0.146396316574286269),
            (1000, 0.3, 1.2953578528684224e-80, 2.590715705736845e-80),
        ] {
            crate::rank_tests::assert_rel(one_sided_sf(n, d), one, 1e-11, "one-sided");
            crate::rank_tests::assert_rel(two_sided_sf(n, d), two, 1e-11, "two-sided");
        }
        for (n, d, want) in [
            (1000, 0.03, 0.3226902143914636),
            (1000, 0.0496, 0.01409605923982174),
            (20_000, 0.008, 0.15371596723031855),
        ] {
            crate::rank_tests::assert_rel(two_sided_sf(n, d), want, 3e-6, "large n");
        }
        // The approximation takes over smoothly.
        let n = MAX_EXACT_ONE_SIDED;
        let d = 0.005;
        crate::rank_tests::assert_rel(one_sided_sf(n + 1, d), one_sided_sf(n, d), 2e-4, "join");
    }
}
