//! Distance matrices with the interface of a device computation
//!
//! No device runtime is part of this crate: everything here is computed on the CPU, in tiles.

use crate::error::{ClusteringError, Result};
use scirs2_core::ndarray::{Array2, ArrayView1, ArrayView2};
use scirs2_core::numeric::{Float, FromPrimitive};
use serde::{Deserialize, Serialize};
use std::ops::Range;

use super::core::{GpuBackend, GpuConfig, GpuContext, GpuDevice};

/// Distance metrics supported by GPU acceleration
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub enum DistanceMetric {
    /// Euclidean distance (L2 norm)
    Euclidean,
    /// Manhattan distance (L1 norm)
    Manhattan,
    /// Cosine distance
    Cosine,
    /// Minkowski distance with custom p
    Minkowski(f64),
    /// Squared Euclidean distance (faster, no sqrt)
    SquaredEuclidean,
    /// Chebyshev distance (L norm)
    Chebyshev,
    /// Hamming distance (for binary data)
    Hamming,
}

impl Default for DistanceMetric {
    fn default() -> Self {
        DistanceMetric::Euclidean
    }
}

impl std::fmt::Display for DistanceMetric {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            DistanceMetric::Euclidean => write!(f, "euclidean"),
            DistanceMetric::Manhattan => write!(f, "manhattan"),
            DistanceMetric::Cosine => write!(f, "cosine"),
            DistanceMetric::Minkowski(p) => write!(f, "minkowski(p={})", p),
            DistanceMetric::SquaredEuclidean => write!(f, "squared_euclidean"),
            DistanceMetric::Chebyshev => write!(f, "chebyshev"),
            DistanceMetric::Hamming => write!(f, "hamming"),
        }
    }
}

/// Distance matrices and nearest neighbors, computed on the CPU
#[derive(Debug)]
pub struct GpuDistanceMatrix<F: Float> {
    /// GPU context
    context: GpuContext,
    /// Distance metric
    metric: DistanceMetric,
    /// Copy of the data of `preload_data`
    gpu_data: Option<GpuArray<F>>,
    /// Tile size for blocked computations
    tile_size: usize,
}

/// A two-dimensional array with the interface of a device array.
///
/// The data stay in host memory, since no device runtime is part of this crate.
#[derive(Debug)]
pub struct GpuArray<F: Float> {
    /// Array shape (rows, cols)
    shape: [usize; 2],
    /// The data, once they are copied
    host_data: Option<Array2<F>>,
}

impl<F: Float + FromPrimitive + Send + Sync> GpuDistanceMatrix<F> {
    /// Create a new distance computation
    ///
    /// `tile_size` is the number of rows and columns of the blocks in which a matrix is computed.
    /// An error if `gpu_config` asks for a device and does not allow the CPU instead of it, and
    /// for a Minkowski exponent which is not positive.
    pub fn new(
        gpu_config: GpuConfig,
        metric: DistanceMetric,
        tile_size: Option<usize>,
    ) -> Result<Self> {
        if let DistanceMetric::Minkowski(p) = metric {
            if p.is_nan() || p <= 0.0 {
                return Err(ClusteringError::InvalidInput(format!(
                    "the exponent of the Minkowski distance must be positive, got {p}"
                )));
            }
        }
        if tile_size == Some(0) {
            return Err(ClusteringError::InvalidInput(
                "the tile size must be positive".to_string(),
            ));
        }
        if gpu_config.preferred_backend != GpuBackend::CpuFallback && !gpu_config.auto_fallback {
            return Err(ClusteringError::ComputationError(format!(
                "no {} device: scirs2-cluster contains no device runtime",
                gpu_config.preferred_backend
            )));
        }
        Ok(Self {
            context: GpuContext::new(GpuDevice::host(), gpu_config)?,
            metric,
            gpu_data: None,
            tile_size: tile_size.unwrap_or(256),
        })
    }

    /// Keep a copy of the data for a device
    ///
    /// The computations on the CPU do not need it. They always use the data of their arguments.
    pub fn preload_data(&mut self, data: ArrayView2<F>) -> Result<()> {
        let mut gpu_data = GpuArray::allocate([data.nrows(), data.ncols()])?;
        gpu_data.copy_from_host(data)?;
        self.gpu_data = Some(gpu_data);
        Ok(())
    }

    /// Compute full distance matrix
    pub fn compute_distance_matrix(&mut self, data: ArrayView2<F>) -> Result<Array2<F>> {
        self.compute_distance_matrix_cpu(data)
    }

    /// Compute distances from points to centroids
    pub fn compute_distances_to_centroids(
        &mut self,
        data: ArrayView2<F>,
        centroids: ArrayView2<F>,
    ) -> Result<Array2<F>> {
        let (n_samples, n_centroids) = (data.nrows(), centroids.nrows());
        let mut result = Array2::zeros((n_samples, n_centroids));
        for rows in self.tiles(0, n_samples) {
            for columns in self.tiles(0, n_centroids) {
                for i in rows.clone() {
                    for j in columns.clone() {
                        result[[i, j]] =
                            self.compute_single_distance(data.row(i), centroids.row(j))?;
                    }
                }
            }
        }
        Ok(result)
    }

    /// The blocks of `start..end`
    fn tiles(&self, start: usize, end: usize) -> impl Iterator<Item = Range<usize>> {
        let size = self.tile_size;
        (start..end)
            .step_by(size)
            .map(move |first| first..first.saturating_add(size).min(end))
    }

    /// Find k nearest neighbors
    pub fn find_k_nearest(
        &mut self,
        query: ArrayView1<F>,
        data: ArrayView2<F>,
        k: usize,
    ) -> Result<(Vec<usize>, Vec<F>)> {
        if k == 0 || k > data.nrows() {
            return Err(ClusteringError::InvalidInput(
                "Invalid k value for k-nearest neighbors".to_string(),
            ));
        }

        let distances = self.compute_point_distances(query, data)?;

        // Sort and get top k
        let mut indexed_distances: Vec<(usize, F)> =
            distances.iter().enumerate().map(|(i, &d)| (i, d)).collect();

        indexed_distances
            .sort_by(|a, b| a.1.partial_cmp(&b.1).unwrap_or(std::cmp::Ordering::Equal));

        let indices = indexed_distances.iter().take(k).map(|(i, _)| *i).collect();
        let distances = indexed_distances.iter().take(k).map(|(_, d)| *d).collect();

        Ok((indices, distances))
    }

    /// Compute distances from a single point to all data points
    fn compute_point_distances(
        &mut self,
        query: ArrayView1<F>,
        data: ArrayView2<F>,
    ) -> Result<Vec<F>> {
        let n_samples = data.nrows();
        let mut distances = vec![F::zero(); n_samples];

        for (i, data_point) in data.rows().into_iter().enumerate() {
            distances[i] = self.compute_single_distance(query, data_point)?;
        }

        Ok(distances)
    }

    /// Compute distance between two points
    fn compute_single_distance(&self, point1: ArrayView1<F>, point2: ArrayView1<F>) -> Result<F> {
        if point1.len() != point2.len() {
            return Err(ClusteringError::InvalidInput(
                "Points must have same dimensionality".to_string(),
            ));
        }

        let distance = match self.metric {
            DistanceMetric::Euclidean => {
                let sum_sq: F = point1
                    .iter()
                    .zip(point2.iter())
                    .map(|(&a, &b)| (a - b) * (a - b))
                    .fold(F::zero(), |acc, x| acc + x);
                sum_sq.sqrt()
            }
            DistanceMetric::SquaredEuclidean => point1
                .iter()
                .zip(point2.iter())
                .map(|(&a, &b)| (a - b) * (a - b))
                .fold(F::zero(), |acc, x| acc + x),
            DistanceMetric::Manhattan => point1
                .iter()
                .zip(point2.iter())
                .map(|(&a, &b)| (a - b).abs())
                .fold(F::zero(), |acc, x| acc + x),
            DistanceMetric::Cosine => {
                let dot_product = point1
                    .iter()
                    .zip(point2.iter())
                    .map(|(&a, &b)| a * b)
                    .fold(F::zero(), |acc, x| acc + x);

                let norm1 = point1
                    .iter()
                    .map(|&x| x * x)
                    .fold(F::zero(), |acc, x| acc + x)
                    .sqrt();

                let norm2 = point2
                    .iter()
                    .map(|&x| x * x)
                    .fold(F::zero(), |acc, x| acc + x)
                    .sqrt();

                if norm1 == F::zero() || norm2 == F::zero() {
                    F::one()
                } else {
                    F::one() - (dot_product / (norm1 * norm2))
                }
            }
            DistanceMetric::Chebyshev => point1
                .iter()
                .zip(point2.iter())
                .map(|(&a, &b)| (a - b).abs())
                .fold(F::zero(), |acc, x| if x > acc { x } else { acc }),
            DistanceMetric::Minkowski(p) if p.is_infinite() => point1
                .iter()
                .zip(point2.iter())
                .map(|(&a, &b)| (a - b).abs())
                .fold(F::zero(), |acc, x| if x > acc { x } else { acc }),
            DistanceMetric::Minkowski(p) => {
                let p_f = F::from(p).unwrap_or(F::one());
                let sum: F = point1
                    .iter()
                    .zip(point2.iter())
                    .map(|(&a, &b)| (a - b).abs().powf(p_f))
                    .fold(F::zero(), |acc, x| acc + x);
                sum.powf(F::one() / p_f)
            }
            DistanceMetric::Hamming => {
                // For continuous data, use threshold-based Hamming
                let threshold = F::from(0.5).unwrap_or(F::zero());
                let count = point1
                    .iter()
                    .zip(point2.iter())
                    .filter(|(&a, &b)| (a - b).abs() > threshold)
                    .count();
                F::from(count).unwrap_or(F::zero())
            }
        };

        Ok(distance)
    }

    /// Compute full distance matrix on the CPU
    pub fn compute_distance_matrix_cpu(&self, data: ArrayView2<F>) -> Result<Array2<F>> {
        let n_samples = data.nrows();
        let mut result = Array2::zeros((n_samples, n_samples));
        for rows in self.tiles(0, n_samples) {
            for columns in self.tiles(rows.start, n_samples) {
                for i in rows.clone() {
                    for j in columns.start.max(i)..columns.end {
                        let distance = self.compute_single_distance(data.row(i), data.row(j))?;
                        result[[i, j]] = distance;
                        result[[j, i]] = distance;
                    }
                }
            }
        }
        Ok(result)
    }
}

impl<F: Float> GpuArray<F> {
    /// An array of this shape without data
    pub fn allocate(shape: [usize; 2]) -> Result<Self> {
        Ok(Self {
            shape,
            host_data: None,
        })
    }

    /// Copy data into the array.
    pub fn copy_from_host(&mut self, data: ArrayView2<F>) -> Result<()> {
        if data.nrows() != self.shape[0] || data.ncols() != self.shape[1] {
            return Err(ClusteringError::InvalidInput(format!(
                "Host data shape {:?} does not match allocated GPU array shape {:?}",
                [data.nrows(), data.ncols()],
                self.shape
            )));
        }
        self.host_data = Some(data.to_owned());
        Ok(())
    }

    /// The data of [`Self::copy_from_host`], or an error if there are none
    pub fn copy_to_host(&self) -> Result<Array2<F>> {
        self.host_data.clone().ok_or_else(|| {
            ClusteringError::ComputationError(
                "copy_to_host called before any data was uploaded to the GPU array".to_string(),
            )
        })
    }

    /// Get array shape
    pub fn shape(&self) -> [usize; 2] {
        self.shape
    }

    /// Check if the array has data (in host memory, as all arrays here)
    pub fn is_on_device(&self) -> bool {
        self.host_data.is_some()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use scirs2_core::ndarray::Array2;

    #[test]
    fn test_distance_metrics() {
        let point1 = scirs2_core::ndarray::arr1(&[1.0, 2.0, 3.0]);
        let point2 = scirs2_core::ndarray::arr1(&[4.0, 5.0, 6.0]);

        let config = GpuConfig::default();
        let matrix = GpuDistanceMatrix::<f64>::new(config, DistanceMetric::Euclidean, None)
            .expect("Operation failed");

        let distance = matrix
            .compute_single_distance(point1.view(), point2.view())
            .expect("Operation failed");
        assert!((distance - 5.196152422706632).abs() < 1e-10);
    }

    #[test]
    fn test_gpu_array_allocation() {
        let mut array = GpuArray::<f32>::allocate([100, 50]).expect("Operation failed");
        assert_eq!(array.shape(), [100, 50]);
        // Freshly allocated array holds no data yet.
        assert!(!array.is_on_device());

        // After uploading, the array reports on-device and round-trips the real data.
        let data = Array2::<f32>::from_elem((100, 50), 1.5);
        array.copy_from_host(data.view()).expect("Operation failed");
        assert!(array.is_on_device());
        let back = array.copy_to_host().expect("Operation failed");
        assert_eq!(back, data);
    }

    #[test]
    fn test_distance_matrix_cpu_fallback() {
        let data = Array2::from_shape_vec((3, 2), vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0])
            .expect("Operation failed");

        let config = GpuConfig::default();
        let matrix = GpuDistanceMatrix::new(config, DistanceMetric::Euclidean, None)
            .expect("Operation failed");

        let result = matrix
            .compute_distance_matrix_cpu(data.view())
            .expect("Operation failed");
        assert_eq!(result.shape(), &[3, 3]);
        assert!((result[[0, 0]] - 0.0).abs() < 1e-10);
    }

    #[test]
    fn tiles_give_the_distances_of_scipy() {
        let data = Array2::from_shape_vec(
            (5, 3),
            vec![
                0.5, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 2.0, 0.0, 1.0, 1.0, 1.0, 3.0, 0.0, 4.0,
            ],
        )
        .expect("Operation failed");
        let (x, y) = (1, 4);
        // scipy.spatial.distance: euclidean, cityblock, cosine, minkowski, chebyshev
        for (metric, wanted) in [
            (DistanceMetric::Euclidean, 4.47213595499958),
            (DistanceMetric::SquaredEuclidean, 20.0),
            (DistanceMetric::Manhattan, 6.0),
            (DistanceMetric::Cosine, 0.4),
            (DistanceMetric::Minkowski(3.0), 4.160167646103808),
            (DistanceMetric::Minkowski(f64::INFINITY), 4.0),
            (DistanceMetric::Chebyshev, 4.0),
            (DistanceMetric::Hamming, 2.0),
        ] {
            let whole = GpuDistanceMatrix::<f64>::new(GpuConfig::default(), metric, None)
                .expect("created")
                .compute_distance_matrix(data.view())
                .expect("distances");
            assert!((whole[[x, y]] - wanted).abs() < 1e-14, "{metric}");
            for tile in [1, 2, 3, 7] {
                let mut tiled =
                    GpuDistanceMatrix::new(GpuConfig::cuda(), metric, Some(tile)).expect("created");
                assert!(!tiled.context.is_gpu_accelerated());
                let matrix = tiled
                    .compute_distance_matrix(data.view())
                    .expect("distances");
                assert_eq!(matrix, whole);
                let matrix = tiled
                    .compute_distances_to_centroids(data.view(), data.view())
                    .expect("distances");
                assert_eq!(matrix, whole);
            }
        }
    }

    #[test]
    fn preloaded_data_do_not_replace_the_argument() {
        let mut matrix = GpuDistanceMatrix::new(GpuConfig::cuda(), DistanceMetric::Euclidean, None)
            .expect("created");
        matrix
            .preload_data(Array2::<f64>::zeros((2, 1)).view())
            .expect("copied");
        let data = Array2::from_shape_vec((2, 1), vec![1.0, 4.0]).expect("shape");
        let distances = matrix
            .compute_distance_matrix(data.view())
            .expect("distances");
        assert_eq!(distances[[0, 1]], 3.0);
    }

    #[test]
    fn what_cannot_be_computed_is_an_error() {
        let new = |config, metric, tile| GpuDistanceMatrix::<f64>::new(config, metric, tile);
        let euclidean = DistanceMetric::Euclidean;
        assert!(new(GpuConfig::cuda().without_fallback(), euclidean, None).is_err());
        assert!(new(GpuConfig::default(), euclidean, Some(0)).is_err());
        for p in [0.0, -1.0, f64::NAN] {
            assert!(new(GpuConfig::default(), DistanceMetric::Minkowski(p), None).is_err());
        }
    }

    #[test]
    fn test_k_nearest_neighbors() {
        let query = scirs2_core::ndarray::arr1(&[1.0, 1.0]);
        let data = Array2::from_shape_vec((4, 2), vec![0.0, 0.0, 2.0, 2.0, 3.0, 3.0, 1.0, 1.0])
            .expect("Operation failed");

        let config = GpuConfig::default();
        let mut matrix = GpuDistanceMatrix::new(config, DistanceMetric::Euclidean, None)
            .expect("Operation failed");

        let (indices, distances) = matrix
            .find_k_nearest(query.view(), data.view(), 2)
            .expect("Operation failed");
        assert_eq!(indices.len(), 2);
        assert_eq!(distances.len(), 2);
        assert_eq!(indices[0], 3); // Exact match should be first
    }
}
