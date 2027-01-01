//! Gradient estimation for Voronoi-based interpolation methods
//!
//! This module provides implementations for computing gradients of functions
//! interpolated using natural neighbor interpolation.
//!
//! Within the convex hull of the data this is the derivative of the interpolant. At the
//! data points, where the interpolant has a kink, and on the convex hull it is an estimate
//! from the values of the natural neighbors, which is exact for linear functions.

use scirs2_core::ndarray::{Array1, Array2, ArrayView1, ArrayView2};
use scirs2_core::numeric::{Float, FromPrimitive};
use std::fmt::Debug;

use super::natural::{InterpolationMethod, NaturalNeighborInterpolator};
use super::voronoi_cell::{from_f64, to_f64};
use crate::error::{InterpolateError, InterpolateResult};

/// Trait for interpolators that can calculate values at query points
pub trait Interpolator<F: Float + FromPrimitive + Debug + ordered_float::FloatCore> {
    /// Interpolate at a single query point
    fn interpolate(&self, query: &ArrayView1<F>) -> InterpolateResult<F>;
}

impl<
        F: Float
            + FromPrimitive
            + Debug
            + scirs2_core::ndarray::ScalarOperand
            + 'static
            + std::cmp::PartialOrd
            + ordered_float::FloatCore,
    > Interpolator<F> for NaturalNeighborInterpolator<F>
{
    fn interpolate(&self, query: &ArrayView1<F>) -> InterpolateResult<F> {
        // Simply forward to the NaturalNeighborInterpolator's interpolate method
        NaturalNeighborInterpolator::interpolate(self, query)
    }
}

/// Trait for interpolators that can compute gradients
pub trait GradientEstimation<F: Float + FromPrimitive + Debug + ordered_float::FloatCore> {
    /// Computes the gradient of the interpolated function at a query point
    ///
    /// For natural neighbor interpolation it is zero outside of the convex hull of the
    /// data, where the interpolant is the constant value of the nearest data point.
    ///
    /// # Errors
    ///
    /// Returns an error at a data point if all its neighbors lie in a plane with it.
    ///
    /// # Arguments
    /// * `query` - The point at which to compute the gradient
    ///
    /// # Returns
    /// A vector of partial derivatives with respect to each coordinate
    fn gradient(&self, query: &ArrayView1<F>) -> InterpolateResult<Array1<F>>;

    /// Computes the gradients of the interpolated function at multiple query points
    ///
    /// # Arguments
    /// * `queries` - The points at which to compute gradients
    ///
    /// # Returns
    /// A matrix where each row is the gradient at the corresponding query point
    fn gradient_multi(&self, queries: &ArrayView2<F>) -> InterpolateResult<Array2<F>>;
}

/// Extends NaturalNeighborInterpolator with gradient estimation
impl<
        F: Float
            + FromPrimitive
            + Debug
            + scirs2_core::ndarray::ScalarOperand
            + 'static
            + for<'a> std::iter::Sum<&'a F>
            + std::cmp::PartialOrd
            + ordered_float::FloatCore,
    > GradientEstimation<F> for NaturalNeighborInterpolator<F>
{
    fn gradient(&self, query: &ArrayView1<F>) -> InterpolateResult<Array1<F>> {
        let dim = query.len();

        if dim != self.points.ncols() {
            return Err(InterpolateError::DimensionMismatch(format!(
                "Query point dimension ({}) does not match data dimension ({})",
                dim,
                self.points.ncols()
            )));
        }

        let point: Vec<f64> = query
            .iter()
            .map(|&v| to_f64(v))
            .collect::<InterpolateResult<_>>()?;
        let is_sibson = self.method() == InterpolationMethod::Sibson;
        let Some(neighbors) = self.voronoi_diagram().neighbors_of(&point, is_sibson)? else {
            return Ok(Array1::zeros(dim));
        };

        let gradient = if neighbors.iter().any(|n| n.derivative.is_empty()) {
            // A data point, or a point on the convex hull
            let mut gradient = vec![0.0; dim];
            for neighbor in &neighbors {
                let weight = if is_sibson {
                    neighbor.sibson
                } else {
                    neighbor.laplace
                };
                let part = gradient_at_site(self, neighbor.index)?;
                gradient
                    .iter_mut()
                    .zip(part)
                    .for_each(|(g, p)| *g += weight * p);
            }
            gradient
        } else if is_sibson {
            // The derivative of the shares u_i / Σ u_j
            let value: f64 = neighbors
                .iter()
                .map(|n| n.sibson * self.value(n.index))
                .sum();
            (0..dim)
                .map(|axis| {
                    neighbors
                        .iter()
                        .map(|n| n.derivative[axis] * (self.value(n.index) - value))
                        .sum()
                })
                .collect()
        } else {
            laplace_gradient(self, &point)?
        };
        gradient.into_iter().map(from_f64).collect()
    }

    fn gradient_multi(&self, queries: &ArrayView2<F>) -> InterpolateResult<Array2<F>> {
        let n_queries = queries.nrows();
        let dim = queries.ncols();

        if dim != self.points.ncols() {
            return Err(InterpolateError::DimensionMismatch(format!(
                "Query points dimension ({}) does not match data dimension ({})",
                dim,
                self.points.ncols()
            )));
        }

        let mut gradients = Array2::zeros((n_queries, dim));

        for i in 0..n_queries {
            let query = queries.row(i);
            let gradient = self.gradient(&query)?;

            gradients.row_mut(i).assign(&gradient);
        }

        Ok(gradients)
    }
}

/// Estimate of the gradient at a data point: the plane through the value there that is
/// closest to the values of the natural neighbors
///
/// The weights are the ones of R. Sibson (1981), the coordinates of the data point among
/// the other ones divided by the square of the distance.
fn gradient_at_site<F>(
    interpolator: &NaturalNeighborInterpolator<F>,
    site: usize,
) -> InterpolateResult<Vec<f64>>
where
    F: Float
        + FromPrimitive
        + Debug
        + scirs2_core::ndarray::ScalarOperand
        + 'static
        + std::cmp::PartialOrd
        + ordered_float::FloatCore,
{
    let dim = interpolator.points.ncols();
    let center = interpolator.value(site);
    // Normal equations for the unit vectors to the neighbors, so that the matrix has no
    // dimension and a trace of 1
    let mut matrix = vec![vec![0.0; dim + 1]; dim];
    let neighbors = interpolator.voronoi_diagram().neighbors_of_site(site)?;
    let total: f64 = neighbors.iter().map(|n| n.2).sum();
    for (index, relative, weight) in &neighbors {
        let distance = relative.iter().map(|r| r * r).sum::<f64>().sqrt();
        let slope = (interpolator.value(*index) - center) / distance;
        for (row, r) in matrix.iter_mut().zip(relative) {
            let factor = weight / total * r / distance;
            for (entry, c) in row.iter_mut().zip(relative) {
                *entry += factor * c / distance;
            }
            row[dim] += factor * slope;
        }
    }
    for column in 0..dim {
        let pivot = (column..dim)
            .max_by(|&a, &b| matrix[a][column].abs().total_cmp(&matrix[b][column].abs()))
            .unwrap_or(column);
        matrix.swap(pivot, column);
        // Also for NaN
        if !(matrix[column][column].abs() > 1e-13) {
            return Err(InterpolateError::NumericalError(format!(
                "The neighbors of data point {site} do not determine a gradient"
            )));
        }
        let (above, below) = matrix.split_at_mut(column + 1);
        let pivot_row = &above[column];
        for row in below {
            let factor = row[column] / pivot_row[column];
            row.iter_mut()
                .zip(pivot_row)
                .for_each(|(r, p)| *r -= factor * p);
        }
    }
    let mut gradient = vec![0.0; dim];
    for row in (0..dim).rev() {
        let known: f64 = (row + 1..dim).map(|k| matrix[row][k] * gradient[k]).sum();
        gradient[row] = (matrix[row][dim] - known) / matrix[row][row];
    }
    Ok(gradient)
}

/// Derivative of the Laplace interpolant by differences of the second order
///
/// They are one-sided where a step leaves the convex hull.
fn laplace_gradient<F>(
    interpolator: &NaturalNeighborInterpolator<F>,
    point: &[f64],
) -> InterpolateResult<Vec<f64>>
where
    F: Float
        + FromPrimitive
        + Debug
        + scirs2_core::ndarray::ScalarOperand
        + 'static
        + std::cmp::PartialOrd
        + ordered_float::FloatCore,
{
    let diagram = interpolator.voronoi_diagram();
    let mut nearest = f64::INFINITY;
    for cell in &diagram.cells {
        let mut square = 0.0;
        for (&a, b) in cell.site.iter().zip(point) {
            square += (to_f64(a)? - b).powi(2);
        }
        nearest = nearest.min(square.sqrt());
    }
    let value_at = |axis: usize, step: f64| -> InterpolateResult<Option<f64>> {
        let mut moved = point.to_vec();
        moved[axis] += step;
        let weights = interpolator.weights(&moved)?;
        Ok(weights.map(|w| interpolator.combine(&w)))
    };
    let center = value_at(0, 0.0)?;
    (0..point.len())
        .map(|axis| {
            let mut step = 1e-5 * nearest;
            // Close to a corner of the hull only small steps stay inside.
            for _ in 0..4 {
                let sides = (value_at(axis, step)?, value_at(axis, -step)?);
                if let (Some(right), Some(left)) = sides {
                    return Ok((right - left) / (2.0 * step));
                }
                let sign = if sides.0.is_some() { 1.0 } else { -1.0 };
                let one_step = sides.0.or(sides.1);
                let two_steps = value_at(axis, 2.0 * sign * step)?;
                if let (Some(f0), Some(f1), Some(f2)) = (center, one_step, two_steps) {
                    return Ok(sign * (4.0 * f1 - 3.0 * f0 - f2) / (2.0 * step));
                }
                step /= 10.0;
            }
            Err(InterpolateError::NumericalError(
                "The point is too close to the convex hull for a gradient".to_string(),
            ))
        })
        .collect()
}

/// Information returned by interpolation with gradient
pub struct InterpolateWithGradientResult<
    F: Float + FromPrimitive + Debug + ordered_float::FloatCore,
> {
    /// The interpolated value
    pub value: F,

    /// The gradient vector
    pub gradient: Array1<F>,
}

/// Extension trait for interpolators to compute interpolated values with gradients
pub trait InterpolateWithGradient<F: Float + FromPrimitive + Debug + ordered_float::FloatCore> {
    /// Interpolates a value and computes its gradient at a query point
    ///
    /// # Arguments
    /// * `query` - The point at which to interpolate and compute the gradient
    ///
    /// # Returns
    /// A struct containing the interpolated value and gradient
    fn interpolate_with_gradient(
        &self,
        query: &ArrayView1<F>,
    ) -> InterpolateResult<InterpolateWithGradientResult<F>>;

    /// Interpolates values and computes gradients at multiple query points
    ///
    /// # Arguments
    /// * `queries` - The points at which to interpolate and compute gradients
    ///
    /// # Returns
    /// A vector of structs containing the interpolated values and gradients
    fn interpolate_with_gradient_multi(
        &self,
        queries: &ArrayView2<F>,
    ) -> InterpolateResult<Vec<InterpolateWithGradientResult<F>>>;
}

impl<
        F: Float
            + FromPrimitive
            + Debug
            + scirs2_core::ndarray::ScalarOperand
            + 'static
            + for<'a> std::iter::Sum<&'a F>
            + std::cmp::PartialOrd
            + ordered_float::FloatCore,
    > InterpolateWithGradient<F> for NaturalNeighborInterpolator<F>
{
    fn interpolate_with_gradient(
        &self,
        query: &ArrayView1<F>,
    ) -> InterpolateResult<InterpolateWithGradientResult<F>> {
        let value = self.interpolate(query)?;
        let gradient = self.gradient(query)?;

        Ok(InterpolateWithGradientResult { value, gradient })
    }

    fn interpolate_with_gradient_multi(
        &self,
        queries: &ArrayView2<F>,
    ) -> InterpolateResult<Vec<InterpolateWithGradientResult<F>>> {
        let n_queries = queries.nrows();
        let mut results = Vec::with_capacity(n_queries);

        let values = self.interpolate_multi(queries)?;
        let gradients = self.gradient_multi(queries)?;

        for i in 0..n_queries {
            results.push(InterpolateWithGradientResult {
                value: values[i],
                gradient: gradients.row(i).to_owned(),
            });
        }

        Ok(results)
    }
}
