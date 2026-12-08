//! Local kriging: for every query the exact model of its nearest sample
//! points.

use super::common::{with_context, CovarianceModel, DenseModel, PointSet};
use super::kdtree::KdTree;
use crate::advanced::enhanced_kriging::{EnhancedKrigingFloat, TrendFunction};
use crate::error::{InterpolateError, InterpolateResult};

/// Neighbour search for local kriging with fewer neighbours than sample
/// points
#[derive(Debug, Clone)]
pub(super) struct LocalKriging<F> {
    /// Tree in the metric of the covariance (coordinates divided by the
    /// length scales)
    tree: KdTree<F>,
    /// Number of sample points every local model is built on
    neighbours: usize,
}

impl<F: EnhancedKrigingFloat> LocalKriging<F> {
    /// Prepares the neighbour search (`O(n log n)`).
    pub(super) fn new(cov: &CovarianceModel<F>, points: &PointSet<F>, neighbours: usize) -> Self {
        Self {
            tree: KdTree::new(points, cov.inverse_scales.clone()),
            neighbours,
        }
    }

    /// Indices of the sample points the local model of `query` is built on:
    /// the nearest ones in the scaled distance, nearest first, equal
    /// distances by index.
    pub(super) fn neighbourhood(&self, points: &PointSet<F>, query: &[F]) -> Vec<usize> {
        self.tree
            .nearest(points, query, self.neighbours)
            .into_iter()
            .map(|(_, index)| index)
            .collect()
    }

    /// Prediction and variance at `query` from the exact model of its
    /// neighbourhood (`O(k³)` for `k` neighbours).
    pub(super) fn predict(
        &self,
        cov: &CovarianceModel<F>,
        trend_fn: TrendFunction,
        points: &PointSet<F>,
        values: &[F],
        query: &[F],
    ) -> InterpolateResult<(F, F)> {
        let indices = self.neighbourhood(points, query);
        let local_points = points.select(&indices);
        let local_values: Vec<F> = indices.iter().map(|&i| values[i]).collect();
        let model = DenseModel::new(cov, trend_fn, &local_points, &local_values).map_err(|e| {
            with_context(
                e,
                format!(
                    "local kriging on the {} nearest sample points",
                    indices.len()
                ),
            )
        })?;
        Ok(model.predict(cov, query))
    }
}
