//! Shared kernels of the rank tests.
//!
//! The crate exposes most rank tests twice (tuple results in
//! [`crate::tests`], structured results in [`crate::nonparametric`]). Both
//! front ends call the functions below, so they cannot disagree. Everything
//! here works in `f64`, whatever the element type of the caller.

pub(crate) mod kendall;
pub(crate) mod ks;
pub(crate) mod mann_whitney;
pub(crate) mod sign;
pub(crate) mod wilcoxon;

use crate::error::{StatsError, StatsResult};
use scirs2_core::ndarray::ArrayView1;
use scirs2_core::numeric::{Float, NumCast};
use statrs::function::gamma::gamma_ur;

/// Direction of the alternative hypothesis.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Tail {
    TwoSided,
    Less,
    Greater,
}

impl Tail {
    pub(crate) fn parse(alternative: &str) -> StatsResult<Self> {
        match alternative {
            "two-sided" => Ok(Self::TwoSided),
            "less" => Ok(Self::Less),
            "greater" => Ok(Self::Greater),
            _ => Err(StatsError::InvalidArgument(format!(
                "alternative must be 'two-sided', 'less', or 'greater', got '{alternative}'"
            ))),
        }
    }
}

/// Sample as `f64`; NaN has no rank, so it is an error rather than a value
/// that lands wherever the sort leaves it.
pub(crate) fn to_ordered<F: Float + NumCast>(
    x: &ArrayView1<F>,
    name: &str,
) -> StatsResult<Vec<f64>> {
    x.iter()
        .map(|&v| match <f64 as NumCast>::from(v) {
            Some(v) if !v.is_nan() => Ok(v),
            _ => Err(StatsError::InvalidArgument(format!(
                "{name} contains NaN, which cannot be ranked"
            ))),
        })
        .collect()
}

/// Convert a kernel result back to the caller's type.
pub(crate) fn from_f64<F: Float + NumCast>(v: f64) -> F {
    F::from(v).unwrap_or_else(F::nan)
}

/// Average ranks (1-based) and the size of every group of equal values
/// (groups of one included).
pub(crate) fn average_ranks(data: &[f64]) -> (Vec<f64>, Vec<usize>) {
    let mut order: Vec<usize> = (0..data.len()).collect();
    order.sort_by(|&a, &b| {
        data[a]
            .partial_cmp(&data[b])
            .unwrap_or(std::cmp::Ordering::Equal)
    });

    let mut ranks = vec![0.0; data.len()];
    let mut groups = Vec::new();
    let mut start = 0;
    while start < order.len() {
        let value = data[order[start]];
        let len = order[start..]
            .iter()
            .take_while(|&&i| data[i] == value)
            .count()
            .max(1);
        let rank = start as f64 + (len as f64 + 1.0) / 2.0;
        for &i in &order[start..start + len] {
            ranks[i] = rank;
        }
        groups.push(len);
        start += len;
    }
    (ranks, groups)
}

/// `sum(t^3 - t)` over tie groups.
pub(crate) fn tie_term(groups: &[usize]) -> f64 {
    groups
        .iter()
        .map(|&t| {
            let t = t as f64;
            t * (t - 1.0) * (t + 1.0)
        })
        .sum()
}

/// `P(X^2 >= x)` for `df` degrees of freedom, evaluated as `Q(df/2, x/2)` so
/// that small p-values keep their relative accuracy.
pub(crate) fn chi2_sf(x: f64, df: f64) -> f64 {
    if x.is_nan() || df.is_nan() {
        f64::NAN
    } else if x <= 0.0 {
        1.0
    } else if df <= 0.0 || x.is_infinite() {
        0.0
    } else {
        gamma_ur(df / 2.0, x / 2.0).clamp(0.0, 1.0)
    }
}

/// [`chi2_sf`] in the caller's type
pub(crate) fn chi2_p_value<F: Float + NumCast>(statistic: F, dof: usize) -> F {
    let statistic = <f64 as NumCast>::from(statistic).unwrap_or(f64::NAN);
    from_f64(chi2_sf(statistic, dof as f64))
}

/// Friedman chi-square statistic with the within-row tie correction, and its
/// p-value. Rows are subjects, columns treatments.
///
/// With average ranks `r_ij` and column sums `R_j`, the tie-corrected
/// statistic is (Conover, *Practical Nonparametric Statistics*, 3rd ed.,
/// sec. 5.8)
///
/// ```text
/// (k - 1) sum_j (R_j - n (k+1)/2)^2 / (sum_ij r_ij^2 - n k (k+1)^2 / 4)
/// ```
///
/// which equals the textbook formula when no row has ties. If every row is
/// constant there is no evidence either way and the result is `(0, 1)`.
pub(crate) fn friedman(rows: &[Vec<f64>]) -> (f64, f64) {
    let columns = rows.first().map_or(0, Vec::len);
    let k = columns as f64;
    let centre = (k + 1.0) / 2.0;

    let mut column_sums = vec![0.0; columns];
    let mut spread = 0.0;
    for row in rows {
        let (ranks, _) = average_ranks(row);
        for (sum, rank) in column_sums.iter_mut().zip(ranks) {
            *sum += rank - centre;
            spread += (rank - centre) * (rank - centre);
        }
    }
    if spread == 0.0 {
        return (0.0, 1.0);
    }
    let between: f64 = column_sums.iter().map(|s| s * s).sum();
    let statistic = (k - 1.0) * between / spread;
    (statistic, chi2_sf(statistic, k - 1.0))
}

#[cfg(test)]
pub(crate) fn assert_rel(got: f64, want: f64, tol: f64, what: &str) {
    let err = if want == 0.0 {
        got.abs()
    } else {
        ((got - want) / want).abs()
    };
    assert!(err <= tol, "{what}: got {got:e}, want {want:e} ({err:e})");
}

#[cfg(test)]
mod tests;
