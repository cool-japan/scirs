//! Linkage methods for hierarchical clustering
//!
//! This module provides functions for computing linkage matrices for hierarchical clustering.

use scirs2_core::ndarray::{Array1, Array2};
use scirs2_core::numeric::{Float, FromPrimitive};
use std::fmt::Debug;

use crate::error::{ClusteringError, Result};
use crate::hierarchy::{lance_williams_ward_update, LinkageMethod};

/// Agglomerative clustering of observations given by their condensed distance matrix
///
/// After each merge the distances to the new cluster follow from those to its two parts by the
/// recurrence of Lance and Williams (A General Theory of Classificatory Sorting Strategies,
/// 1967). `Ward`, `Centroid` and `Median` presuppose Euclidean distances.
pub(crate) fn hierarchical_clustering<F: Float + FromPrimitive + Debug + PartialOrd>(
    distances: &Array1<F>,
    n_samples: usize,
    method: LinkageMethod,
) -> Result<Array2<F>> {
    if n_samples < 2 || distances.len() != n_samples * (n_samples - 1) / 2 {
        return Err(ClusteringError::InvalidInput(format!(
            "{} distances do not belong to {n_samples} observations",
            distances.len()
        )));
    }
    if distances.iter().any(|d| !d.is_finite()) {
        return Err(ClusteringError::InvalidInput(
            "Distances between observations must be finite".into(),
        ));
    }

    let to_float = |value: usize| {
        F::from_usize(value).ok_or_else(|| {
            ClusteringError::ComputationError(format!("{value} is out of range of the float type"))
        })
    };
    let index = |i: usize, j: usize| {
        let (i, j) = if i < j { (i, j) } else { (j, i) };
        n_samples * i - i * (i + 1) / 2 + j - i - 1
    };
    let mut distances = distances.to_vec();

    // Each slot holds a cluster as (number in the linkage matrix, size) until it is merged away
    let mut clusters: Vec<Option<(usize, usize)>> = (0..n_samples).map(|i| Some((i, 1))).collect();

    // The closest active slot behind each slot
    let closest_behind = |i: usize, clusters: &[Option<(usize, usize)>], distances: &[F]| {
        (i + 1..n_samples)
            .filter(|&j| clusters[j].is_some())
            .map(|j| (j, distances[index(i, j)]))
            .reduce(|best, next| if next.1 < best.1 { next } else { best })
    };
    let mut closest: Vec<Option<(usize, F)>> = (0..n_samples)
        .map(|i| closest_behind(i, &clusters, &distances))
        .collect();

    let mut linkage_matrix = Array2::zeros((n_samples - 1, 4));
    for step in 0..n_samples - 1 {
        let (i, j, distance) = (0..n_samples)
            .filter_map(|i| closest[i].map(|(j, distance)| (i, j, distance)))
            .reduce(|best, next| if next.2 < best.2 { next } else { best })
            .ok_or_else(|| {
                ClusteringError::ComputationError(
                    "Could not find minimum distance between clusters".into(),
                )
            })?;
        let (Some((number_i, size_i)), Some((number_j, size_j))) = (clusters[i], clusters[j])
        else {
            return Err(ClusteringError::ComputationError(
                "Merged clusters must be active".into(),
            ));
        };

        linkage_matrix[[step, 0]] = to_float(number_i.min(number_j))?;
        linkage_matrix[[step, 1]] = to_float(number_i.max(number_j))?;
        linkage_matrix[[step, 2]] = distance;
        linkage_matrix[[step, 3]] = to_float(size_i + size_j)?;

        // The new cluster takes the slot of the second one
        clusters[i] = None;
        clusters[j] = Some((n_samples + step, size_i + size_j));
        closest[i] = None;
        for k in 0..n_samples {
            if k == j {
                continue;
            }
            if let Some((_, size_k)) = clusters[k] {
                distances[index(j, k)] = merged_distance(
                    method,
                    (distances[index(i, k)], distances[index(j, k)], distance),
                    (size_i, size_j, size_k),
                    to_float,
                )?;
            }
        }

        closest[j] = closest_behind(j, &clusters, &distances);
        for k in 0..j {
            if clusters[k].is_none() {
                continue;
            }
            let to_new = distances[index(k, j)];
            match closest[k] {
                Some((slot, _)) if slot == i || slot == j => {
                    closest[k] = closest_behind(k, &clusters, &distances);
                }
                Some((_, best)) if best <= to_new => {}
                _ => closest[k] = Some((j, to_new)),
            }
        }
    }

    Ok(linkage_matrix)
}

/// Distance from the union of clusters i and j to cluster k
///
/// `distances` are those between i and k, j and k, and i and j.
fn merged_distance<F: Float + FromPrimitive>(
    method: LinkageMethod,
    (ik, jk, ij): (F, F, F),
    (size_i, size_j, size_k): (usize, usize, usize),
    to_float: impl Fn(usize) -> Result<F>,
) -> Result<F> {
    let half = F::one() / (F::one() + F::one());
    let share_i = to_float(size_i)? / to_float(size_i + size_j)?;
    let share_j = to_float(size_j)? / to_float(size_i + size_j)?;

    // Squared distance from k to the point that divides the line between the centres
    let to_point_between = |weight_i: F, weight_j: F| {
        let squared = weight_i * ik * ik + weight_j * jk * jk - weight_i * weight_j * ij * ij;
        squared.max(F::zero()).sqrt()
    };

    Ok(match method {
        LinkageMethod::Single => ik.min(jk),
        LinkageMethod::Complete => ik.max(jk),
        LinkageMethod::Average => share_i * ik + share_j * jk,
        LinkageMethod::Weighted => half * (ik + jk),
        LinkageMethod::Ward => lance_williams_ward_update(ik, jk, ij, size_i, size_j, size_k),
        LinkageMethod::Centroid => to_point_between(share_i, share_j),
        LinkageMethod::Median => to_point_between(half, half),
    })
}
