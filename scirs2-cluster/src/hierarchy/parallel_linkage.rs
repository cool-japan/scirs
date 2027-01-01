//! Parallel computation of the distances for hierarchical clustering
//!
//! Most of the time of a linkage goes into the distances between all pairs of observations,
//! which do not depend on each other. The merges that follow depend on the ones before them.

use scirs2_core::ndarray::{Array1, ArrayView2};
use scirs2_core::numeric::{Float, FromPrimitive};
use scirs2_core::parallel_ops::*;

use crate::hierarchy::{distance_between, Metric};

/// Condensed distance matrix of the rows of `data`, one task for each row
pub(crate) fn parallel_distances<F: Float + FromPrimitive + Send + Sync>(
    data: ArrayView2<F>,
    metric: Metric,
) -> Array1<F> {
    let n_samples = data.nrows();
    let rows: Vec<Vec<F>> = (0..n_samples)
        .into_par_iter()
        .map(|i| {
            (i + 1..n_samples)
                .map(|j| distance_between(data.row(i), data.row(j), metric))
                .collect()
        })
        .collect();
    Array1::from_vec(rows.concat())
}
