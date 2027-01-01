//! Optimal transport between samples on a line

use scirs2_core::numeric::Float;

/// Mean of |x - y|^order where x and y are the quantiles of the two samples for the same
/// probability: the order-th power of their Wasserstein distance
///
/// The quantile function of a sample of n values is constant on n steps of the width 1/n. The
/// steps of both samples are counted in units of 1/(n m), without rounding. Returns zero for an
/// empty sample and NaN if a value is NaN.
pub(crate) fn transport_cost<F: Float>(x: &[F], y: &[F], order: i32) -> F {
    let sorted = |values: &[F]| {
        let mut values = values.to_vec();
        values.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
        values
    };
    if x.iter().chain(y).any(|v| v.is_nan()) {
        return F::nan();
    }
    let (x, y) = (sorted(x), sorted(y));
    let units = |count: usize| F::from(count).unwrap_or_else(F::infinity);

    let (mut i, mut j, mut position) = (0, 0, 0);
    let mut cost = F::zero();
    while i < x.len() && j < y.len() {
        let (end_x, end_y) = ((i + 1) * y.len(), (j + 1) * x.len());
        let end = end_x.min(end_y);
        // Equal values cost nothing, infinite ones included
        if x[i] != y[j] {
            cost = cost + (x[i] - y[j]).abs().powi(order) * units(end - position);
        }
        position = end;
        i += usize::from(end == end_x);
        j += usize::from(end == end_y);
    }
    cost / units((x.len() * y.len()).max(1))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// scipy.stats.wasserstein_distance, and for the second order the integral over the steps
    #[test]
    fn samples_of_different_sizes() {
        let x = [3.0, 1.0, 7.5, 2.0, 2.0];
        let y = [0.5, 4.0, -1.0];
        assert!((transport_cost(&x, &y, 1) - 2.2).abs() < 1e-12);
        assert!((transport_cost(&y, &x, 1) - 2.2).abs() < 1e-12);
        let steps = [
            (1.0, -1.0, 3.0),
            (2.0, -1.0, 2.0),
            (2.0, 0.5, 4.0),
            (3.0, 0.5, 1.0),
        ];
        let rest = [(3.0, 4.0, 2.0), (7.5, 4.0, 3.0)];
        let square: f64 = steps
            .iter()
            .chain(&rest)
            .map(|(a, b, width): &(f64, f64, f64)| (a - b).powi(2) * width / 15.0)
            .sum();
        assert!((transport_cost(&x, &y, 2) - square).abs() < 1e-12);
        assert!(
            (transport_cost(&[1.0f32, 2.0, 3.0], &[1.0, 2.0, 3.0, 4.0, 5.0], 1) - 1.0).abs() < 1e-6
        );
        assert!(transport_cost(&[1.0, f64::NAN], &[1.0], 1).is_nan());
    }
}
