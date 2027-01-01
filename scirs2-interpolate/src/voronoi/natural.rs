//! Natural Neighbor interpolation
//!
//! This module provides implementations of Natural Neighbor interpolation methods,
//! including Sibson and non-Sibsonian (Laplace) variants.
//!
//! Natural Neighbor interpolation is a spatial interpolation method that uses
//! the concept of natural neighbors in a Voronoi diagram to determine weights
//! for interpolation.
//!
//! Both variants take the values of the data at the data points and reproduce linear
//! functions within the convex hull of the data. Sibson's interpolant is C¹ except at the
//! data points. The one of Laplace is faster, but its derivatives also jump where the set
//! of natural neighbors changes. Outside of the convex hull there are no natural
//! neighbors: see [`NaturalNeighborInterpolator::interpolate`].

use scirs2_core::ndarray::{Array1, Array2, ArrayView1, ArrayView2};
use scirs2_core::numeric::{Float, FromPrimitive};
use std::fmt::Debug;

use super::voronoi_cell::{from_f64, to_f64, VoronoiDiagram};
use crate::error::{InterpolateError, InterpolateResult};
use crate::spatial::kdtree::KdTree;

/// Defines the method used for Natural Neighbor interpolation
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum InterpolationMethod {
    /// Sibson's original natural neighbor interpolation algorithm: the weight of a
    /// neighbor is the share of its Voronoi cell in the cell of the query point
    Sibson,

    /// Non-Sibsonian (Laplace) interpolation: the weight of a neighbor is the size of the
    /// common face of the Voronoi cells divided by the distance to the query point
    Laplace,
}

/// Natural Neighbor interpolator
///
/// Provides natural neighbor interpolation for scattered data points.
/// Supports both Sibson and non-Sibsonian (Laplace) interpolation methods.
#[derive(Debug, Clone)]
pub struct NaturalNeighborInterpolator<
    F: Float
        + FromPrimitive
        + Debug
        + scirs2_core::ndarray::ScalarOperand
        + 'static
        + std::cmp::PartialOrd
        + ordered_float::FloatCore,
> {
    /// The Voronoi diagram of the input points
    voronoi_diagram: VoronoiDiagram<F>,

    /// The input data points
    pub points: Array2<F>,

    /// The values at the data points
    pub values: Array1<F>,

    /// The method used for interpolation
    method: InterpolationMethod,

    /// KD-Tree for nearest neighbor search (used for extrapolation)
    pub kdtree: KdTree<F>,
}

impl<
        F: Float
            + FromPrimitive
            + Debug
            + scirs2_core::ndarray::ScalarOperand
            + 'static
            + std::cmp::PartialOrd
            + ordered_float::FloatCore,
    > NaturalNeighborInterpolator<F>
{
    /// Creates a new Natural Neighbor interpolator
    ///
    /// # Arguments
    /// * `points` - The input data points (rows = points, columns = dimensions)
    /// * `values` - The values at the data points
    /// * `method` - The interpolation method to use
    ///
    /// # Returns
    /// A new Natural Neighbor interpolator
    pub fn new(
        points: Array2<F>,
        values: Array1<F>,
        method: InterpolationMethod,
    ) -> InterpolateResult<Self> {
        let n_points = points.nrows();
        let dim = points.ncols();

        if n_points != values.len() {
            return Err(InterpolateError::DimensionMismatch(format!(
                "Number of points ({}) does not match number of values ({})",
                n_points,
                values.len()
            )));
        }

        if n_points < 3 {
            return Err(InterpolateError::InsufficientData(
                "At least 3 data points are required for Natural Neighbor interpolation"
                    .to_string(),
            ));
        }

        if dim != 2 && dim != 3 {
            return Err(InterpolateError::UnsupportedOperation(format!(
                "Natural Neighbor interpolation for {dim}-dimensional data not yet implemented"
            )));
        }

        // Create the Voronoi diagram
        let voronoi_diagram = VoronoiDiagram::new(points.view(), values.view(), None)?;

        // Create KD-Tree for nearest neighbor search (used for extrapolation)
        let kdtree = KdTree::new(points.view())?;

        Ok(NaturalNeighborInterpolator {
            voronoi_diagram,
            points,
            values,
            method,
            kdtree,
        })
    }

    /// Interpolates the value at a query point
    ///
    /// Outside of the convex hull of the data points this is the value of the nearest data
    /// point. [`Extrapolation`](super::extrapolation::Extrapolation) has other methods for
    /// these points.
    ///
    /// # Arguments
    /// * `query` - The query point
    ///
    /// # Returns
    /// The interpolated value at the query point
    pub fn interpolate(&self, query: &ArrayView1<F>) -> InterpolateResult<F> {
        let dim = query.len();

        if dim != self.points.ncols() {
            return Err(InterpolateError::DimensionMismatch(format!(
                "Query point dimension ({}) does not match data dimension ({})",
                dim,
                self.points.ncols()
            )));
        }

        match self.interpolate_inside(query)? {
            Some(value) => Ok(value),
            None => {
                let (idx, _) = self.kdtree.nearest_neighbor(&query.to_vec())?;
                Ok(self.values[idx])
            }
        }
    }

    /// The value at a query point, or `None` outside of the convex hull of the data
    pub(super) fn interpolate_inside(&self, query: &ArrayView1<F>) -> InterpolateResult<Option<F>> {
        let point: Vec<f64> = query
            .iter()
            .map(|&v| to_f64(v))
            .collect::<InterpolateResult<_>>()?;
        let Some(weights) = self.weights(&point)? else {
            return Ok(None);
        };
        if let [(index, _)] = weights[..] {
            return Ok(Some(self.values[index]));
        }
        from_f64(self.combine(&weights)).map(Some)
    }

    /// The weights of the data points for the method, or `None` outside of the convex hull
    pub(super) fn weights(&self, point: &[f64]) -> InterpolateResult<Option<Vec<(usize, f64)>>> {
        let with_sibson = self.method == InterpolationMethod::Sibson;
        let neighbors = self.voronoi_diagram.neighbors_of(point, with_sibson)?;
        Ok(neighbors.map(|neighbors| {
            neighbors
                .iter()
                .map(|n| (n.index, if with_sibson { n.sibson } else { n.laplace }))
                .collect()
        }))
    }

    /// Sum of the values times the weights; not finite values remain what they are
    pub(super) fn combine(&self, weights: &[(usize, f64)]) -> f64 {
        weights
            .iter()
            .map(|&(index, weight)| weight * self.value(index))
            .sum()
    }

    pub(super) fn value(&self, index: usize) -> f64 {
        scirs2_core::numeric::ToPrimitive::to_f64(&self.values[index]).unwrap_or(f64::NAN)
    }

    /// Interpolates values at multiple query points
    ///
    /// # Arguments
    /// * `queries` - The query points (rows = points, columns = dimensions)
    ///
    /// # Returns
    /// An array of interpolated values
    pub fn interpolate_multi(&self, queries: &ArrayView2<F>) -> InterpolateResult<Array1<F>> {
        let n_queries = queries.nrows();
        let dim = queries.ncols();

        if dim != self.points.ncols() {
            return Err(InterpolateError::DimensionMismatch(format!(
                "Query point dimension ({}) does not match data dimension ({})",
                dim,
                self.points.ncols()
            )));
        }

        let mut results = Array1::zeros(n_queries);

        for i in 0..n_queries {
            let query = queries.row(i);
            results[i] = self.interpolate(&query)?;
        }

        Ok(results)
    }

    /// Returns the underlying Voronoi diagram
    pub fn voronoi_diagram(&self) -> &VoronoiDiagram<F> {
        &self.voronoi_diagram
    }

    /// Sets the interpolation method
    pub fn set_method(&mut self, method: InterpolationMethod) {
        self.method = method;
    }

    /// Returns the interpolation method
    pub fn method(&self) -> InterpolationMethod {
        self.method
    }
}

/// Creates a new Natural Neighbor interpolator
///
/// # Arguments
/// * `points` - The input data points (rows = points, columns = dimensions)
/// * `values` - The values at the data points
/// * `method` - The interpolation method to use
///
/// # Returns
/// A new Natural Neighbor interpolator
#[allow(dead_code)]
pub fn make_natural_neighbor_interpolator<
    F: Float
        + FromPrimitive
        + Debug
        + scirs2_core::ndarray::ScalarOperand
        + 'static
        + std::cmp::PartialOrd
        + ordered_float::FloatCore,
>(
    points: Array2<F>,
    values: Array1<F>,
    method: InterpolationMethod,
) -> InterpolateResult<NaturalNeighborInterpolator<F>> {
    NaturalNeighborInterpolator::new(points, values, method)
}

/// Creates a new Sibson interpolator
///
/// # Arguments
/// * `points` - The input data points (rows = points, columns = dimensions)
/// * `values` - The values at the data points
///
/// # Returns
/// A new Natural Neighbor interpolator using Sibson's method
#[allow(dead_code)]
pub fn make_sibson_interpolator<
    F: Float
        + FromPrimitive
        + Debug
        + scirs2_core::ndarray::ScalarOperand
        + 'static
        + std::cmp::PartialOrd
        + ordered_float::FloatCore,
>(
    points: Array2<F>,
    values: Array1<F>,
) -> InterpolateResult<NaturalNeighborInterpolator<F>> {
    NaturalNeighborInterpolator::new(points, values, InterpolationMethod::Sibson)
}

/// Creates a new Laplace interpolator
///
/// # Arguments
/// * `points` - The input data points (rows = points, columns = dimensions)
/// * `values` - The values at the data points
///
/// # Returns
/// A new Natural Neighbor interpolator using the non-Sibsonian (Laplace) method
#[allow(dead_code)]
pub fn make_laplace_interpolator<
    F: Float
        + FromPrimitive
        + Debug
        + scirs2_core::ndarray::ScalarOperand
        + 'static
        + std::cmp::PartialOrd
        + ordered_float::FloatCore,
>(
    points: Array2<F>,
    values: Array1<F>,
) -> InterpolateResult<NaturalNeighborInterpolator<F>> {
    NaturalNeighborInterpolator::new(points, values, InterpolationMethod::Laplace)
}
