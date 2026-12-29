//! Spline-based interpolation functions

use scirs2_core::ndarray::{Array, Array1, Axis, Dimension};
use scirs2_core::numeric::{Float, FromPrimitive, One, Zero};
use std::fmt::Debug;

use super::utils::apply_boundary_condition;
use super::BoundaryMode;
use crate::error::{NdimageError, NdimageResult};

/// The poles of the filter that gives the coefficients of a B-spline of the given degree
pub(crate) fn spline_poles<T: Float + FromPrimitive>(degree: usize) -> NdimageResult<Vec<T>> {
    let poles = match degree {
        0 | 1 => vec![],
        2 => vec![8.0_f64.sqrt() - 3.0],
        3 => vec![3.0_f64.sqrt() - 2.0],
        4 => {
            let (a, b) = (438_976.0_f64.sqrt(), 304.0_f64.sqrt());
            vec![(664.0 - a).sqrt() + b - 19.0, (664.0 + a).sqrt() - b - 19.0]
        }
        5 => {
            let (a, b) = (4436.25_f64.sqrt(), 26.25_f64.sqrt());
            vec![(67.5 - a).sqrt() + b - 6.5, (67.5 + a).sqrt() - b - 6.5]
        }
        _ => {
            return Err(NdimageError::InvalidInput(format!(
                "Interpolation order must be 0-5, got {degree}"
            )))
        }
    };
    let convert = |pole| {
        T::from_f64(pole).ok_or_else(|| {
            NdimageError::ComputationError("The poles of the spline are not representable".into())
        })
    };
    poles.into_iter().map(convert).collect()
}

/// Replaces the elements of a line by the coefficients of the spline through them.
///
/// `extension` says how the line, and with it the coefficients, continue on both sides. The filter
/// runs over so many elements more that their beginning does not matter.
pub(crate) fn filter_line<T: Float + FromPrimitive>(
    line: &mut [T],
    poles: &[T],
    extension: BoundaryMode,
) {
    let n = line.len();
    if n == 0 {
        return;
    }
    for &pole in poles {
        let reach = (T::epsilon().ln() / pole.abs().ln()).ceil();
        let reach = reach.to_usize().unwrap_or(64) + 1;
        let mut wide: Vec<T> = (0..n + 2 * reach)
            .map(|i| {
                let place = i as isize - reach as isize;
                line[apply_boundary_condition(place, n as isize, &extension)]
            })
            .collect();
        let mut previous = wide[0] / (T::one() - pole);
        for value in wide.iter_mut() {
            previous = *value + pole * previous;
            *value = previous;
        }
        let mut next = -pole * previous / (T::one() - pole);
        for value in wide.iter_mut().rev() {
            next = pole * (next - *value);
            *value = next;
        }
        let gain = (T::one() - pole) * (T::one() - T::one() / pole);
        for (element, &value) in line.iter_mut().zip(&wide[reach..]) {
            *element = value * gain;
        }
    }
}

/// Spline filter for use in interpolation
///
/// Gives the coefficients of the B-spline through the elements of the array, which is taken as
/// mirrored at its first and last elements.
///
/// # Arguments
///
/// * `input` - Input array
/// * `order` - Spline order (default: 3)
///
/// # Returns
///
/// * `Result<Array<T, D>>` - Filtered array
#[allow(dead_code)]
pub fn spline_filter<T, D>(input: &Array<T, D>, order: Option<usize>) -> NdimageResult<Array<T, D>>
where
    T: Float + FromPrimitive + Debug + std::ops::AddAssign + std::ops::DivAssign + 'static,
    D: Dimension + 'static,
{
    // Validate inputs
    if input.ndim() == 0 {
        return Err(NdimageError::InvalidInput(
            "Input array cannot be 0-dimensional".into(),
        ));
    }

    let spline_order = order.unwrap_or(3);

    if spline_order == 0 || spline_order > 5 {
        return Err(NdimageError::InvalidInput(format!(
            "Spline order must be between 1 and 5, got {}",
            spline_order
        )));
    }

    // For orders 0 and 1, no filtering is needed
    if spline_order <= 1 {
        return Ok(input.to_owned());
    }

    // Create output array
    let mut output = input.to_owned();

    // Apply spline filtering along each axis
    for axis in 0..input.ndim() {
        spline_filter_axis(&mut output, spline_order, axis)?;
    }

    Ok(output)
}

/// Spline filter 1D for use in separable interpolation
///
/// Gives the coefficients of the B-splines through the elements along one axis, see [`spline_filter`].
///
/// # Arguments
///
/// * `input` - Input 1D array
/// * `order` - Spline order (default: 3)
/// * `axis` - Axis along which to filter (default: 0)
///
/// # Returns
///
/// * `Result<Array<T, D>>` - Filtered array
#[allow(dead_code)]
pub fn spline_filter1d<T, D>(
    input: &Array<T, D>,
    order: Option<usize>,
    axis: Option<usize>,
) -> NdimageResult<Array<T, D>>
where
    T: Float + FromPrimitive + Debug + std::ops::AddAssign + std::ops::DivAssign + 'static,
    D: Dimension + 'static,
{
    // Validate inputs
    if input.ndim() == 0 {
        return Err(NdimageError::InvalidInput(
            "Input array cannot be 0-dimensional".into(),
        ));
    }

    let spline_order = order.unwrap_or(3);
    let axis_val = axis.unwrap_or(0);

    if spline_order == 0 || spline_order > 5 {
        return Err(NdimageError::InvalidInput(format!(
            "Spline order must be between 1 and 5, got {}",
            spline_order
        )));
    }

    if axis_val >= input.ndim() {
        return Err(NdimageError::InvalidInput(format!(
            "Axis {} is out of bounds for array of dimension {}",
            axis_val,
            input.ndim()
        )));
    }

    // For orders 0 and 1, no filtering is needed
    if spline_order <= 1 {
        return Ok(input.to_owned());
    }

    // Create output array
    let mut output = input.to_owned();

    // Apply spline filtering along the specified axis
    spline_filter_axis(&mut output, spline_order, axis_val)?;

    Ok(output)
}

/// Evaluate a B-spline at given positions
///
/// # Arguments
///
/// * `positions` - Positions at which to evaluate the spline
/// * `order` - Spline order (default: 3)
/// * `derivative` - Order of the derivative to evaluate (default: 0)
///
/// # Returns
///
/// * `Result<Array<T, scirs2_core::ndarray::Ix1>>` - B-spline values
#[allow(dead_code)]
pub fn bspline<T>(
    positions: &Array<T, scirs2_core::ndarray::Ix1>,
    order: Option<usize>,
    derivative: Option<usize>,
) -> NdimageResult<Array<T, scirs2_core::ndarray::Ix1>>
where
    T: Float + FromPrimitive + Debug,
{
    // Validate inputs
    let spline_order = order.unwrap_or(3);
    let deriv = derivative.unwrap_or(0);

    if spline_order == 0 || spline_order > 5 {
        return Err(NdimageError::InvalidInput(format!(
            "Spline order must be between 1 and 5, got {}",
            spline_order
        )));
    }

    if deriv > spline_order {
        return Err(NdimageError::InvalidInput(format!(
            "Derivative order must be less than or equal to spline order (got {} for order {})",
            deriv, spline_order
        )));
    }

    // Evaluate B-spline basis function at given positions
    let mut result = Array1::<T>::zeros(positions.len());

    for (i, &pos) in positions.iter().enumerate() {
        result[i] = evaluate_bspline_basis(pos, spline_order, deriv);
    }

    Ok(result)
}

/// Apply B-spline filtering along a specific axis
#[allow(dead_code)]
fn spline_filter_axis<T, D>(data: &mut Array<T, D>, order: usize, axis: usize) -> NdimageResult<()>
where
    T: Float + FromPrimitive + Clone,
    D: Dimension,
{
    let poles = spline_poles::<T>(order)?;
    if poles.is_empty() {
        return Ok(());
    }
    for mut lane in data.lanes_mut(Axis(axis)) {
        let mut line = lane.to_vec();
        filter_line(&mut line, &poles, BoundaryMode::Mirror);
        for (element, value) in lane.iter_mut().zip(line) {
            *element = value;
        }
    }

    Ok(())
}

/// Build the local, uniformly-spaced knot vector for the centered, symmetric
/// cardinal B-spline basis function of the given polynomial `order`
/// (degree `n = order`): `order + 2` knots
/// `-(n+1)/2, -(n+1)/2 + 1, ..., (n+1)/2`, giving a basis function supported
/// on `[-(n+1)/2, (n+1)/2]`.
#[allow(dead_code)]
fn bspline_knots<T: Float + FromPrimitive>(order: usize) -> Vec<T> {
    let half_span = T::from_f64((order + 1) as f64 / 2.0).expect("Operation failed");
    (0..=order + 1)
        .map(|i| T::from_usize(i).expect("Operation failed") - half_span)
        .collect()
}

/// Evaluate the Cox-de Boor recursion for the degree-`k` B-spline segment
/// `B_{i,k}` defined by the local knot vector `knots`, at position `x`.
#[allow(dead_code)]
fn cox_de_boor<T: Float + FromPrimitive>(i: usize, k: usize, x: T, knots: &[T]) -> T {
    if k == 0 {
        return if knots[i] <= x && x < knots[i + 1] {
            T::one()
        } else {
            T::zero()
        };
    }

    let mut result = T::zero();

    let denom_left = knots[i + k] - knots[i];
    if denom_left != T::zero() {
        result = result + (x - knots[i]) / denom_left * cox_de_boor(i, k - 1, x, knots);
    }

    let denom_right = knots[i + k + 1] - knots[i + 1];
    if denom_right != T::zero() {
        result =
            result + (knots[i + k + 1] - x) / denom_right * cox_de_boor(i + 1, k - 1, x, knots);
    }

    result
}

/// Evaluate the `d`-th derivative of the Cox-de Boor basis function
/// `B_{i,k}` at position `x`, using the standard B-spline derivative
/// recursion applied `d` times:
/// `B'_{i,k}(x) = k * (B_{i,k-1}(x)/(t[i+k]-t[i]) - B_{i+1,k-1}(x)/(t[i+k+1]-t[i+1]))`.
#[allow(dead_code)]
fn cox_de_boor_derivative<T: Float + FromPrimitive>(
    i: usize,
    k: usize,
    x: T,
    knots: &[T],
    d: usize,
) -> T {
    if d == 0 {
        return cox_de_boor(i, k, x, knots);
    }
    if k == 0 {
        // The derivative of a piecewise-constant segment is zero wherever
        // it is defined (ignoring the measure-zero jump discontinuities).
        return T::zero();
    }

    let k_t = T::from_usize(k).expect("Operation failed");
    let mut result = T::zero();

    let denom_left = knots[i + k] - knots[i];
    if denom_left != T::zero() {
        result = result + cox_de_boor_derivative(i, k - 1, x, knots, d - 1) / denom_left;
    }

    let denom_right = knots[i + k + 1] - knots[i + 1];
    if denom_right != T::zero() {
        result = result - cox_de_boor_derivative(i + 1, k - 1, x, knots, d - 1) / denom_right;
    }

    k_t * result
}

/// Evaluate B-spline basis function at a given position
///
/// Implements the general Cox-de Boor recursion, which covers every spline
/// order and every derivative order uniformly (unlike hand-coded piecewise
/// polynomials, which would need a distinct closed form per order/derivative
/// combination and were previously only worked out for orders 0-3 at
/// derivative 0).
#[allow(dead_code)]
fn evaluate_bspline_basis<T: Float + FromPrimitive>(x: T, order: usize, derivative: usize) -> T {
    if derivative > order {
        return T::zero();
    }

    let knots: Vec<T> = bspline_knots(order);
    cox_de_boor_derivative(0, order, x, &knots, derivative)
}

#[cfg(test)]
mod tests {
    use super::*;
    use scirs2_core::ndarray::{Array1, Array2};

    #[test]
    fn test_spline_filter() {
        let input: Array2<f64> = Array2::eye(3);
        let result = spline_filter(&input, None).expect("Operation failed");
        assert_eq!(result.shape(), input.shape());
    }

    #[test]
    fn test_spline_filter1d() {
        let input: Array2<f64> = Array2::eye(3);
        let result = spline_filter1d(&input, None, None).expect("Operation failed");
        assert_eq!(result.shape(), input.shape());
    }

    #[test]
    fn test_bspline() {
        let positions = Array1::linspace(0.0, 2.0, 5);
        let result = bspline(&positions, None, None).expect("Operation failed");
        assert_eq!(result.len(), positions.len());
    }

    #[test]
    fn test_bspline_orders_and_derivatives_vs_analytic() {
        // Reference values independently computed via exact rational
        // Cox-de Boor evaluation plus symbolic differentiation (see
        // scratchpad/bspline_ref.py). Covers every advertised order 1..=5
        // and every derivative 0..=order at two representative interior,
        // non-breakpoint positions -- the pre-fix implementation only
        // handled orders 0-3 at derivative 0 and silently fell back to 0.0
        // for everything else (order 4, order 5, or any nonzero
        // derivative), which would fail essentially every case below.
        let cases: &[(usize, usize, f64, f64)] = &[
            // order, derivative, x, expected
            (1, 0, 0.3, 0.7),
            (1, 0, 1.3, 0.0),
            (1, 1, 0.3, -1.0),
            (1, 1, 1.3, 0.0),
            (2, 0, 0.3, 0.66),
            (2, 0, 1.3, 0.02),
            (2, 1, 0.3, -0.6),
            (2, 1, 1.3, -0.2),
            (2, 2, 0.3, -2.0),
            (2, 2, 1.3, 1.0),
            (3, 0, 0.3, 0.5901666667),
            (3, 0, 1.3, 0.0571666667),
            (3, 1, 0.3, -0.465),
            (3, 1, 1.3, -0.245),
            (3, 2, 0.3, -1.1),
            (3, 2, 1.3, 0.7),
            (3, 3, 0.3, 3.0),
            (3, 3, 1.3, -1.0),
            (4, 0, 0.3, 0.5447333333),
            (4, 0, 1.3, 0.0860666667),
            (4, 1, 0.3, -0.348),
            (4, 1, 1.3, -0.2813333333),
            (4, 2, 0.3, -0.98),
            (4, 2, 1.3, 0.62),
            (4, 3, 0.3, 1.8),
            (4, 3, 1.3, -0.2),
            (4, 4, 0.3, 6.0),
            (4, 4, 1.3, -4.0),
            (5, 0, 0.3, 0.5068225),
            (5, 0, 1.3, 0.1099179167),
            (5, 1, 0.3, -0.276375),
            (5, 1, 1.3, -0.2879791667),
            (5, 2, 0.3, -0.775),
            (5, 2, 1.3, 0.4758333333),
            (5, 3, 0.3, 1.35),
            (5, 3, 1.3, 0.025),
            (5, 4, 0.3, 3.0),
            (5, 4, 1.3, -2.5),
            (5, 5, 0.3, -10.0),
            (5, 5, 1.3, 5.0),
        ];

        for &(order, deriv, x, expected) in cases {
            let positions = Array1::from_vec(vec![x]);
            let result = bspline(&positions, Some(order), Some(deriv)).unwrap_or_else(|e| {
                panic!("bspline(order={order}, deriv={deriv}, x={x}) failed: {e}")
            });
            assert!(
                (result[0] - expected).abs() < 1e-9,
                "order={order} deriv={deriv} x={x}: got {} expected {expected}",
                result[0]
            );
        }
    }

    #[test]
    fn test_bspline_is_symmetric_about_zero() {
        // A B-spline basis function of any order is an even function
        // (symmetric about 0) at derivative 0.
        for order in 1..=5usize {
            let positions = Array1::from_vec(vec![0.3, -0.3, 1.3, -1.3]);
            let result = bspline(&positions, Some(order), Some(0)).expect("Operation failed");
            assert!((result[0] - result[1]).abs() < 1e-9, "order {order}");
            assert!((result[2] - result[3]).abs() < 1e-9, "order {order}");
        }
    }

    #[test]
    fn test_bspline_rejects_invalid_order() {
        let positions = Array1::from_vec(vec![0.0]);
        assert!(bspline(&positions, Some(0), None).is_err());
        assert!(bspline(&positions, Some(6), None).is_err());
    }

    #[test]
    fn test_bspline_rejects_derivative_above_order() {
        let positions = Array1::from_vec(vec![0.0]);
        assert!(bspline(&positions, Some(2), Some(3)).is_err());
    }
}
