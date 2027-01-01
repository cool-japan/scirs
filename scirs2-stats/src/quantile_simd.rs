//! In-place quantile and percentile functions
//!
//! These variants reorder the caller's array instead of copying it. Selection
//! and sorting are comparison based and use the standard library's introselect
//! and introsort (worst case `O(n)` and `O(n log n)`); the names keep the
//! historical `_simd` suffix.

use crate::error::{StatsError, StatsResult};
use scirs2_core::ndarray::{ArrayBase, Data, DataMut, Ix1};
use scirs2_core::numeric::{Float, NumCast};
use scirs2_core::simd_ops::SimdUnifiedOps;
use std::cmp::Ordering;

/// Total order on floats: numbers ascending, NaN last.
fn ascending<F: Float>(a: &F, b: &F) -> Ordering {
    a.partial_cmp(b)
        .unwrap_or_else(|| a.is_nan().cmp(&b.is_nan()))
}

/// Find the k-th smallest element (`k = 0` is the minimum)
///
/// The slice is reordered so that position `k` holds the returned element,
/// nothing before it is larger and nothing after it is smaller. NaN counts as
/// larger than every number.
///
/// # Panics
///
/// If `k >= arr.len()`.
pub fn quickselect_simd<F>(arr: &mut [F], k: usize) -> F
where
    F: Float + NumCast + SimdUnifiedOps + std::fmt::Display,
{
    let (_, kth, _) = arr.select_nth_unstable_by(k, ascending);
    *kth
}

/// Quantile computation by in-place selection
///
/// # Arguments
///
/// * `x` - Input array (will be reordered)
/// * `q` - Quantile to compute (0.0 to 1.0)
/// * `method` - Interpolation method ("linear", "lower", "higher", "midpoint", "nearest")
///
/// # Returns
///
/// The q-th quantile of the input data, NaN if the data contain NaN
#[allow(dead_code)]
pub fn quantile_simd<F, D>(x: &mut ArrayBase<D, Ix1>, q: F, method: &str) -> StatsResult<F>
where
    F: Float + NumCast + SimdUnifiedOps + std::fmt::Display,
    D: DataMut<Elem = F>,
{
    let n = x.len();
    if n == 0 {
        return Err(StatsError::invalid_argument(
            "Cannot compute quantile of empty array",
        ));
    }

    check_probability(q)?;
    check_method(method)?;
    if x.iter().any(|v| v.is_nan()) {
        return Ok(F::nan());
    }

    let mut copy;
    let data = match x.as_slice_mut() {
        Some(slice) => slice,
        // Strided view: select in a contiguous copy instead.
        None => {
            copy = x.to_vec();
            copy.as_mut_slice()
        }
    };
    let position = Position::new(q, n)?;
    let lower = quickselect_simd(data, position.lower);
    let upper = if position.upper == position.lower {
        lower
    } else {
        // Everything after `lower` is at least as large, so the next order
        // statistic is the minimum of the rest.
        data[position.upper..]
            .iter()
            .fold(F::infinity(), |m, &v| m.min(v))
    };
    interpolate(lower, upper, position.fraction, method)
}

/// Computation of multiple quantiles, sorting the data once
///
/// # Arguments
///
/// * `x` - Input array (will be reordered)
/// * `quantiles` - Array of quantiles to compute (0.0 to 1.0)
/// * `method` - Interpolation method, as in [`quantile_simd`]
///
/// # Returns
///
/// Array containing the computed quantiles, NaN if the data contain NaN
#[allow(dead_code)]
pub fn quantiles_simd<F, D1, D2>(
    x: &mut ArrayBase<D1, Ix1>,
    quantiles: &ArrayBase<D2, Ix1>,
    method: &str,
) -> StatsResult<scirs2_core::ndarray::Array1<F>>
where
    F: Float + NumCast + SimdUnifiedOps + std::fmt::Display,
    D1: DataMut<Elem = F>,
    D2: Data<Elem = F>,
{
    let n = x.len();
    if n == 0 {
        return Err(StatsError::invalid_argument(
            "Cannot compute quantiles of empty array",
        ));
    }

    for &q in quantiles.iter() {
        check_probability(q)?;
    }
    check_method(method)?;
    if quantiles.len() == 1 {
        return Ok(scirs2_core::ndarray::Array1::from_elem(
            1,
            quantile_simd(x, quantiles[0], method)?,
        ));
    }
    if x.iter().any(|v| v.is_nan()) {
        return Ok(scirs2_core::ndarray::Array1::from_elem(
            quantiles.len(),
            F::nan(),
        ));
    }

    let mut copy;
    let data = match x.as_slice_mut() {
        Some(slice) => slice,
        None => {
            copy = x.to_vec();
            copy.as_mut_slice()
        }
    };
    simd_sort(data);
    quantiles
        .iter()
        .map(|&q| compute_quantile_from_sorted(data, q, method))
        .collect()
}

/// Sort ascending in place, NaN last
pub(crate) fn simd_sort<F>(data: &mut [F])
where
    F: Float + NumCast + SimdUnifiedOps + std::fmt::Display,
{
    data.sort_unstable_by(ascending);
}

fn check_probability<F: Float>(q: F) -> StatsResult<()> {
    if q >= F::zero() && q <= F::one() {
        Ok(())
    } else {
        Err(StatsError::invalid_argument(
            "Quantile must be between 0 and 1",
        ))
    }
}

fn check_method(method: &str) -> StatsResult<()> {
    if ["linear", "lower", "higher", "midpoint", "nearest"].contains(&method) {
        Ok(())
    } else {
        Err(unknown_method(method))
    }
}

fn unknown_method(method: &str) -> StatsError {
    StatsError::invalid_argument(format!("Unknown interpolation method: {method}"))
}

/// The two order statistics next to `q (n - 1)`.
struct Position<F> {
    lower: usize,
    upper: usize,
    fraction: F,
}

impl<F: Float + NumCast> Position<F> {
    fn new(q: F, n: usize) -> StatsResult<Self> {
        let position = q * F::from(n - 1).unwrap_or_else(F::max_value);
        let index = |v: F| {
            v.to_usize().map(|i| i.min(n - 1)).ok_or_else(|| {
                StatsError::computation("Quantile position cannot be represented as an index")
            })
        };
        Ok(Self {
            lower: index(position.floor())?,
            upper: index(position.ceil())?,
            fraction: position - position.floor(),
        })
    }
}

fn interpolate<F>(lower: F, upper: F, fraction: F, method: &str) -> StatsResult<F>
where
    F: Float + NumCast,
{
    let half = F::one() / (F::one() + F::one());
    // Also avoids `inf - inf` between equal infinite neighbours.
    if lower == upper {
        return Ok(lower);
    }
    match method {
        "linear" => Ok(lower + fraction * (upper - lower)),
        "lower" => Ok(lower),
        "higher" => Ok(upper),
        "midpoint" => Ok((lower + upper) * half),
        "nearest" if fraction < half => Ok(lower),
        "nearest" => Ok(upper),
        _ => Err(unknown_method(method)),
    }
}

/// Compute quantile from sorted array
fn compute_quantile_from_sorted<F>(sorteddata: &[F], q: F, method: &str) -> StatsResult<F>
where
    F: Float + NumCast + std::fmt::Display,
{
    let position = Position::new(q, sorteddata.len())?;
    interpolate(
        sorteddata[position.lower],
        sorteddata[position.upper],
        position.fraction,
        method,
    )
}

/// Median by in-place selection
///
/// # Arguments
///
/// * `x` - Input array (will be reordered)
#[allow(dead_code)]
pub fn median_simd<F, D>(x: &mut ArrayBase<D, Ix1>) -> StatsResult<F>
where
    F: Float + NumCast + SimdUnifiedOps + std::fmt::Display,
    D: DataMut<Elem = F>,
{
    quantile_simd(
        x,
        F::from(0.5).expect("Failed to convert constant to float"),
        "linear",
    )
}

/// Percentile by in-place selection
///
/// # Arguments
///
/// * `x` - Input array (will be reordered)
/// * `p` - Percentile to compute (0 to 100)
/// * `method` - Interpolation method, as in [`quantile_simd`]
#[allow(dead_code)]
pub fn percentile_simd<F, D>(x: &mut ArrayBase<D, Ix1>, p: F, method: &str) -> StatsResult<F>
where
    F: Float + NumCast + SimdUnifiedOps + std::fmt::Display,
    D: DataMut<Elem = F>,
{
    if !(p >= F::zero() && p <= F::from(100.0).expect("Failed to convert constant to float")) {
        return Err(StatsError::invalid_argument(
            "Percentile must be between 0 and 100",
        ));
    }

    quantile_simd(
        x,
        p / F::from(100.0).expect("Failed to convert constant to float"),
        method,
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use approx::assert_relative_eq;
    use scirs2_core::ndarray::array;

    #[test]
    fn test_quickselect_simd() {
        let mut data = vec![5.0, 3.0, 7.0, 1.0, 9.0, 2.0, 8.0, 4.0, 6.0];
        let result = quickselect_simd(&mut data, 4); // Median position
        assert_relative_eq!(result, 5.0, epsilon = 1e-10);
    }

    #[test]
    fn test_quantile_simd() {
        let mut data = array![1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0];

        // Test median
        let median = quantile_simd(&mut data.view_mut(), 0.5, "linear").expect("Operation failed");
        assert_relative_eq!(median, 5.0, epsilon = 1e-10);

        // Test quartiles
        let q1 = quantile_simd(&mut data.view_mut(), 0.25, "linear").expect("Operation failed");
        assert_relative_eq!(q1, 3.0, epsilon = 1e-10);

        let q3 = quantile_simd(&mut data.view_mut(), 0.75, "linear").expect("Operation failed");
        assert_relative_eq!(q3, 7.0, epsilon = 1e-10);
    }

    #[test]
    fn test_quantiles_simd() {
        let mut data = array![1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0];
        let quantiles = array![0.1, 0.25, 0.5, 0.75, 0.9];

        let results = quantiles_simd(&mut data.view_mut(), &quantiles.view(), "linear")
            .expect("Operation failed");

        assert_relative_eq!(results[0], 1.9, epsilon = 1e-10); // 10th percentile
        assert_relative_eq!(results[1], 3.25, epsilon = 1e-10); // 25th percentile
        assert_relative_eq!(results[2], 5.5, epsilon = 1e-10); // 50th percentile
        assert_relative_eq!(results[3], 7.75, epsilon = 1e-10); // 75th percentile
        assert_relative_eq!(results[4], 9.1, epsilon = 1e-10); // 90th percentile
    }

    #[test]
    fn test_simd_sort() {
        let mut data = vec![9.0, 3.0, 7.0, 1.0, 5.0, 8.0, 2.0, 6.0, 4.0];
        simd_sort(&mut data);

        let expected = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0];
        for (a, b) in data.iter().zip(expected.iter()) {
            assert_relative_eq!(a, b, epsilon = 1e-10);
        }
    }

    /// Every array over a small alphabet, every k.
    #[test]
    fn quickselect_is_right_for_all_small_arrays() {
        for (alphabet, longest) in [(2u32, 9u32), (3, 7), (4, 5)] {
            for len in 1..=longest {
                for code in 0..alphabet.pow(len) {
                    let data: Vec<f64> = (0..len)
                        .map(|i| (code / alphabet.pow(i) % alphabet) as f64)
                        .collect();
                    let mut sorted = data.clone();
                    sorted.sort_by(f64::total_cmp);
                    for (k, &want) in sorted.iter().enumerate() {
                        let mut work = data.clone();
                        assert_eq!(quickselect_simd(&mut work, k), want, "{data:?} k={k}");
                        assert!(work[..k].iter().all(|&v| v <= want));
                        assert!(work[k..].iter().all(|&v| v >= want));
                    }
                    let mut work = data.clone();
                    simd_sort(&mut work);
                    assert_eq!(work, sorted, "{data:?}");
                }
            }
        }
    }

    #[test]
    fn selection_and_sorting_match_a_plain_sort() {
        for len in [33usize, 64, 100, 257, 1000] {
            // distinct values .. mostly duplicates, and presorted input
            for modulus in [len as u64 * 7 + 1, 17, 2, 1] {
                let random: Vec<f64> = (0..len as u64)
                    .scan(12345u64, |state, _| {
                        *state = state.wrapping_mul(6364136223846793005).wrapping_add(1);
                        Some(((*state >> 33) % modulus) as f64)
                    })
                    .collect();
                let mut sorted = random.clone();
                sorted.sort_by(f64::total_cmp);
                let reversed: Vec<f64> = sorted.iter().rev().copied().collect();
                for data in [&random, &sorted, &reversed] {
                    let mut work = data.clone();
                    simd_sort(&mut work);
                    assert_eq!(work, sorted);
                    for k in (0..len).step_by(len / 30 + 1).chain([len - 1]) {
                        assert_eq!(quickselect_simd(&mut data.clone(), k), sorted[k]);
                    }
                }
            }
        }
    }

    #[test]
    fn quantiles_of_awkward_input() {
        // The strided view has no contiguous slice: 1, 2, 3, 4
        let mut base = array![1.0, 9.0, 2.0, 9.0, 3.0, 9.0, 4.0, 9.0];
        let mut strided = base.slice_mut(scirs2_core::ndarray::s![..;2]);
        assert_eq!(quantile_simd(&mut strided, 0.5, "linear").expect("q"), 2.5);
        let both = quantiles_simd(&mut strided, &array![0.0, 1.0], "linear").expect("q");
        assert_eq!(both, array![1.0, 4.0]);

        let mut x = array![1.0, 2.0, 3.0];
        assert!(quantile_simd(&mut x, f64::NAN, "linear").is_err());
        assert!(quantiles_simd(&mut x, &array![0.1, f64::NAN], "linear").is_err());
        assert!(percentile_simd(&mut x, f64::NAN, "linear").is_err());
        assert!(quantile_simd(&mut x, 0.5, "cubic").is_err());
        let mut with_nan = array![1.0, f64::NAN, 3.0];
        assert!(median_simd(&mut with_nan).expect("median").is_nan());
    }

    #[test]
    fn mad_with_an_outlier() {
        let mut x = array![1.0, 2.0, 3.0, 4.0, 100.0];
        let mad = crate::dispersion_simd::mad_simd(&mut x, 1.0, "propagate").expect("mad");
        assert_eq!(mad, 1.0);
    }
}
