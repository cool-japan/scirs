//! Interpolation between the elements of an array of any dimension, for all orders and boundary modes

use scirs2_core::ndarray::{Array, Axis, Dimension, IxDyn};
use scirs2_core::numeric::{Float, FromPrimitive};
use std::fmt::Debug;

use super::spline::{filter_line, spline_poles};
use super::utils::{apply_boundary_condition, interpolate_linear, interpolate_nearest};
use super::{BoundaryMode, InterpolationOrder};
use crate::error::{NdimageError, NdimageResult};

/// Number of elements that continue the array on every side for `Nearest`, where the coefficients of
/// the spline are not the continuation of the coefficients inside. SciPy adds as many.
const MARGIN: usize = 12;

impl InterpolationOrder {
    /// The degree of the polynomials
    pub(crate) fn degree(self) -> usize {
        match self {
            InterpolationOrder::Nearest => 0,
            InterpolationOrder::Linear => 1,
            InterpolationOrder::Cubic => 3,
            InterpolationOrder::Spline => 5,
        }
    }
}

/// An array that is prepared for the interpolation at many points.
pub(crate) struct Interpolator<T> {
    /// The elements of the array, or the coefficients of the spline
    values: Array<T, IxDyn>,
    /// The shape of the array
    shape: Vec<usize>,
    /// Number of elements that `values` has on every side more than the array
    margin: usize,
    degree: usize,
    mode: BoundaryMode,
    cval: T,
}

impl<T> Interpolator<T>
where
    T: Float + FromPrimitive + Debug + std::ops::AddAssign + std::ops::DivAssign + 'static,
{
    /// Without `prefilter` the elements of the array are taken as the coefficients of the spline.
    pub(crate) fn new(
        input: Array<T, IxDyn>,
        degree: usize,
        mode: BoundaryMode,
        cval: T,
        prefilter: bool,
    ) -> NdimageResult<Self> {
        let poles = spline_poles::<T>(degree)?;
        let shape = input.shape().to_vec();
        let mut values = input;
        let mut margin = 0;
        if degree > 1 && prefilter && !values.is_empty() {
            // The spline inside of the array does not depend on the constant outside.
            let extension = match mode {
                BoundaryMode::Constant => BoundaryMode::Mirror,
                other => other,
            };
            if mode == BoundaryMode::Nearest {
                margin = MARGIN;
                let wide: Vec<usize> = shape.iter().map(|n| n + 2 * MARGIN).collect();
                values = Array::from_shape_fn(IxDyn(&wide), |index| {
                    let place: Vec<usize> = (index.slice().iter().zip(&shape))
                        .map(|(&i, &n)| i.saturating_sub(MARGIN).min(n - 1))
                        .collect();
                    values[place.as_slice()]
                });
            }
            for axis in 0..shape.len() {
                for mut lane in values.lanes_mut(Axis(axis)) {
                    let mut line = lane.to_vec();
                    filter_line(&mut line, &poles, extension);
                    for (element, value) in lane.iter_mut().zip(line) {
                        *element = value;
                    }
                }
            }
        }
        Ok(Self {
            values,
            shape,
            margin,
            degree,
            mode,
            cval,
        })
    }

    /// The value at a point, one coordinate for every axis.
    ///
    /// For `Constant` it is the constant outside of the centers of the first and last elements, as in
    /// SciPy.
    pub(crate) fn at(&self, coords: &[T]) -> T {
        if self.mode == BoundaryMode::Constant {
            let inside: Vec<T> = (coords.iter().zip(&self.shape))
                .map_while(|(&x, &n)| inside(x, n))
                .collect();
            if inside.len() < coords.len() {
                return self.cval;
            }
            self.value(&inside)
        } else {
            self.value(coords)
        }
    }

    /// As [`Interpolator::at`], but between the last element and the place of the next one, which the
    /// array does not have, `Constant` goes over to the constant linearly.
    pub(crate) fn at_with_margin(&self, coords: &[T]) -> T {
        if self.mode != BoundaryMode::Constant {
            return self.value(coords);
        }
        match margin(coords, &self.shape) {
            Some((place, weight)) => self.value(&place) * weight + self.cval * (T::one() - weight),
            None => self.cval,
        }
    }

    fn value(&self, coords: &[T]) -> T {
        match self.degree {
            0 => return interpolate_nearest(&self.values, coords, &self.mode, self.cval),
            1 => return interpolate_linear(&self.values, coords, &self.mode, self.cval),
            _ => {}
        }
        if coords.iter().any(|x| !x.is_finite()) || self.values.is_empty() {
            return self.cval;
        }
        let points = self.degree + 1;
        let axes = coords.len();
        let half = T::one() / (T::one() + T::one());
        let mut places = vec![0_usize; axes * points];
        let mut weights = vec![T::zero(); axes * points];
        for (axis, &x) in coords.iter().enumerate() {
            let x = if self.mode == BoundaryMode::Nearest {
                let last = T::from_usize(self.shape[axis] - 1).unwrap_or_else(T::zero);
                x.max(T::zero()).min(last)
            } else {
                x
            };
            let shifted = if self.degree % 2 == 1 { x } else { x + half };
            let floor = shifted.floor();
            let Some(first) = floor.to_isize() else {
                return self.cval;
            };
            let first = first - (self.degree / 2) as isize + self.margin as isize;
            let size = self.values.shape()[axis] as isize;
            let extension = match self.mode {
                BoundaryMode::Constant => BoundaryMode::Mirror,
                other => other,
            };
            let line = axis * points..(axis + 1) * points;
            for (i, place) in places[line.clone()].iter_mut().enumerate() {
                *place = apply_boundary_condition(first + i as isize, size, &extension);
            }
            spline_weights(shifted - floor, &mut weights[line]);
        }

        let mut result = T::zero();
        let mut index = vec![0; axes];
        for corner in 0..points.pow(axes as u32) {
            let mut rest = corner;
            let mut weight = T::one();
            for axis in 0..axes {
                let i = axis * points + rest % points;
                rest /= points;
                index[axis] = places[i];
                weight = weight * weights[i];
            }
            result += weight * self.values[index.as_slice()];
        }
        result
    }
}

/// The coordinate if it is not outside of the centers of the first and last of `n` elements. A
/// coordinate that was computed can miss them by a rounding error.
pub(crate) fn inside<T: Float + FromPrimitive>(x: T, n: usize) -> Option<T> {
    let last = T::from_usize(n.checked_sub(1)?)?;
    let slack = T::from_f64(10.0)? * T::epsilon() * (last + T::one());
    (x >= -slack && x <= last + slack).then(|| x.max(T::zero()).min(last))
}

/// The nearest place inside of the array and its weight, which goes down to zero from the last
/// element to the place of the next one. `None` outside of that.
pub(crate) fn margin<T: Float + FromPrimitive>(
    coords: &[T],
    shape: &[usize],
) -> Option<(Vec<T>, T)> {
    let mut weight = T::one();
    let mut place = Vec::with_capacity(coords.len());
    for (&x, &n) in coords.iter().zip(shape) {
        let last = T::from_usize(n.checked_sub(1)?)?;
        if x > last && x < last + T::one() {
            weight = weight * (last + T::one() - x);
            place.push(last);
        } else {
            place.push(inside(x, n)?);
        }
    }
    Some((place, weight))
}

/// The settings of an interpolation.
#[derive(Clone, Copy)]
pub(crate) struct Settings<T> {
    pub(crate) degree: usize,
    pub(crate) mode: BoundaryMode,
    pub(crate) cval: T,
    pub(crate) prefilter: bool,
}

impl<T: Float> Settings<T> {
    /// From the optional arguments of the public functions
    pub(crate) fn from_options(
        order: Option<InterpolationOrder>,
        mode: Option<BoundaryMode>,
        cval: Option<T>,
        prefilter: Option<bool>,
    ) -> Self {
        Self {
            degree: order.unwrap_or(InterpolationOrder::Linear).degree(),
            mode: mode.unwrap_or(BoundaryMode::Constant),
            cval: cval.unwrap_or_else(T::zero),
            prefilter: prefilter.unwrap_or(true),
        }
    }
}

/// An array of the given shape with the values of `input` at the places that `place` gives for the
/// index of every element.
pub(crate) fn resample<T, D, F>(
    input: &Array<T, D>,
    shape: &[usize],
    settings: Settings<T>,
    place: F,
) -> NdimageResult<Array<T, D>>
where
    T: Float + FromPrimitive + Debug + std::ops::AddAssign + std::ops::DivAssign + 'static,
    D: Dimension + 'static,
    F: Fn(&[usize]) -> Vec<T>,
{
    let input = input.clone().into_dyn();
    let axes = input.ndim();
    let Settings {
        degree,
        mode,
        cval,
        prefilter,
    } = settings;
    let interpolator = Interpolator::new(input, degree, mode, cval, prefilter)?;
    let mut output = Array::from_elem(IxDyn(shape), cval);
    for (index, value) in output.indexed_iter_mut() {
        let place = place(index.slice());
        if place.len() != axes {
            return Err(NdimageError::DimensionError(format!(
                "The place in the input has {} coordinates, the input has {axes} axes",
                place.len()
            )));
        }
        *value = interpolator.at(&place);
    }
    output.into_dimensionality::<D>().map_err(|_| {
        NdimageError::DimensionError("Failed to convert back to original dimensions".into())
    })
}

/// The values of the B-splines of degree `weights.len() - 1` that are not zero at a point with the
/// distance `t` from the knot below, by the recursion of de Boor.
pub(crate) fn spline_weights<T: Float + FromPrimitive>(t: T, weights: &mut [T]) {
    let number = |i: usize| T::from_usize(i).unwrap_or_else(T::zero);
    weights.fill(T::zero());
    weights[0] = T::one();
    for degree in 1..weights.len() {
        for j in (0..=degree).rev() {
            let left = if j > 0 {
                (t + number(degree - j)) * weights[j - 1]
            } else {
                T::zero()
            };
            let right = if j < degree {
                (number(j + 1) - t) * weights[j]
            } else {
                T::zero()
            };
            weights[j] = (left + right) / number(degree);
        }
    }
}
