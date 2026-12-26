//! t-SNE (t-distributed Stochastic Neighbor Embedding)
//!
//! t-SNE turns the distances between the samples into probabilities `P`, and those between the
//! points of an embedding into probabilities `Q`, and moves the points until the Kullback-Leibler
//! divergence `KL(P || Q)` is small. It is made for looking at data with many features in two or
//! three dimensions.
//!
//! ## Features
//!
//! - **Barnes-Hut method** (default): affinities to the `3 * perplexity` nearest neighbours of a
//!   sample, and a space tree for the repulsive forces. The neighbours are found once by
//!   comparing all pairs; after that an iteration takes `O(N log N)` time and `O(N)` memory.
//! - **Exact method**: all pairs in every iteration, `O(N^2)` time and memory
//! - **Bandwidth of every sample** from the perplexity, by bisection
//! - **Early exaggeration**, momentum and adaptive gains
//! - **Distances**: euclidean, manhattan, cosine, chebyshev
//! - **Threads** through `scirs2_core::parallel_ops`
//!
//! ## References
//!
//! - L. van der Maaten, G. Hinton, "Visualizing Data using t-SNE", JMLR 9 (2008)
//! - L. van der Maaten, "Accelerating t-SNE using Tree-Based Algorithms", JMLR 15 (2014)

mod spatial_tree;

use scirs2_core::ndarray::{Array2, ArrayBase, ArrayView1, Axis, Data, Ix2};
use scirs2_core::numeric::{Float, NumCast};
use scirs2_core::parallel_ops::*;
use scirs2_core::random::{seeded_rng, Distribution, Normal};
use std::ops::Range;

use crate::error::{Result, TransformError};
use crate::reduction::PCA;

use spatial_tree::SpatialTree;

/// Iterations with exaggerated affinities
const EARLY_ITERATIONS: usize = 250;
/// Progress is looked at after every so many iterations
const CHECK_EVERY: usize = 50;
/// With fewer samples the threads would take longer to start than to do the work
const PARALLEL_FROM: usize = 256;
/// Standard deviation of the embedding at the start
const START_SIZE: f64 = 1e-4;
/// Largest number of steps in the search for the bandwidth of a sample
const BANDWIDTH_STEPS: usize = 200;
/// Accepted difference between the entropy of the affinities of a sample and `ln(perplexity)`
const ENTROPY_TOLERANCE: f64 = 1e-10;

/// t-SNE (t-distributed Stochastic Neighbor Embedding) for dimensionality reduction
///
/// t-SNE is a nonlinear dimensionality reduction technique well-suited for
/// embedding high-dimensional data for visualization in a low-dimensional space
/// (typically 2D or 3D). It models each high-dimensional object by a two- or
/// three-dimensional point in such a way that similar objects are modeled by
/// nearby points and dissimilar objects are modeled by distant points with
/// high probability.
///
/// # Example
///
/// ```rust
/// use scirs2_transform::TSNE;
/// use scirs2_core::ndarray::arr2;
///
/// let data = arr2(&[
///     [0.0, 0.0], [0.0, 1.0], [1.0, 0.0], [1.0, 1.0],
///     [5.0, 5.0], [6.0, 5.0], [5.0, 6.0], [6.0, 6.0],
/// ]);
///
/// let mut tsne = TSNE::new()
///     .with_n_components(2)
///     .with_perplexity(2.0)
///     .with_max_iter(500);
///
/// let embedding = tsne.fit_transform(&data).expect("should succeed");
/// assert_eq!(embedding.shape(), &[8, 2]);
/// ```
pub struct TSNE {
    /// Number of components in the embedded space
    n_components: usize,
    /// Perplexity parameter that balances attention between local and global structure
    perplexity: f64,
    /// Weight of early exaggeration phase
    early_exaggeration: f64,
    /// Learning rate for optimization, chosen from the number of samples if `None`
    learning_rate: Option<f64>,
    /// Number of iterations
    max_iter: usize,
    /// Maximum iterations without progress before early stopping
    n_iter_without_progress: usize,
    /// Minimum gradient norm for convergence
    min_grad_norm: f64,
    /// Method to compute pairwise distances
    metric: String,
    /// Method to perform dimensionality reduction ("exact" or "barnes_hut")
    method: String,
    /// Initialization method ("pca" or "random")
    init: String,
    /// Angle for Barnes-Hut approximation (trade-off between speed and accuracy)
    angle: f64,
    /// Whether to share the work among threads (1 = no)
    n_jobs: i32,
    /// Verbosity level
    verbose: bool,
    /// Seed of the random start
    random_state: Option<u64>,
    /// Degrees of freedom for the t-distribution (default 1.0 = standard Cauchy)
    degrees_of_freedom: Option<f64>,
    /// The embedding vectors
    embedding_: Option<Array2<f64>>,
    /// KL divergence after optimization
    kl_divergence_: Option<f64>,
    /// Total number of iterations run
    n_iter_: Option<usize>,
}

impl Default for TSNE {
    fn default() -> Self {
        Self::new()
    }
}

/// The affinities `p_ij` of every sample `i`: pairs `(j, p_ij)` in the order of `j`.
/// They are symmetric and their sum is 1.
type Affinities = Vec<Vec<(usize, f64)>>;

/// Student's t kernel with `dof` degrees of freedom, for two points at the squared distance `d2`:
/// `u = 1 / (1 + d2 / dof)` and `w = u^((dof + 1) / 2)`.
///
/// `w` is the affinity in the embedding before it is normalised, and the derivative of `ln w`
/// with respect to the first point is `-(dof + 1) / dof * u * (y_i - y_j)`.
#[inline]
fn kernel(d2: f64, dof: f64) -> (f64, f64) {
    let u = 1.0 / (1.0 + d2 / dof);
    let w = if dof == 1.0 {
        u
    } else {
        u.powf(0.5 * (dof + 1.0))
    };
    (u, w)
}

/// Probabilities proportional to `exp(-beta * d2)` over the squared distances `d2`, with the
/// `beta` for which their entropy is `ln(perplexity)`
fn conditional_probabilities(d2: &[f64], perplexity: f64) -> Vec<f64> {
    let target = perplexity.ln();
    // What the distances exceed the smallest one by gives the same probabilities, and then the
    // exponentials cannot all vanish. The mean as the unit makes `beta` a number around one.
    let nearest = d2.iter().copied().fold(f64::INFINITY, f64::min);
    let mean = d2.iter().map(|d| d - nearest).sum::<f64>() / d2.len() as f64;
    let unit = if mean > 0.0 { mean } else { 1.0 };
    let excess: Vec<f64> = d2.iter().map(|d| (d - nearest) / unit).collect();

    let (mut low, mut high) = (0.0, f64::INFINITY);
    let mut beta = 1.0;
    let mut p = vec![0.0; d2.len()];
    for _ in 0..BANDWIDTH_STEPS {
        for (p, e) in p.iter_mut().zip(&excess) {
            *p = (-beta * e).exp();
        }
        let sum: f64 = p.iter().sum();
        p.iter_mut().for_each(|p| *p /= sum);
        let mean_excess: f64 = p.iter().zip(&excess).map(|(p, e)| p * e).sum();
        let difference = sum.ln() + beta * mean_excess - target;
        if difference.abs() < ENTROPY_TOLERANCE {
            break;
        }
        if difference > 0.0 {
            low = beta;
        } else {
            high = beta;
        }
        beta = if high.is_finite() {
            0.5 * (low + high)
        } else {
            2.0 * beta
        };
    }
    p
}

/// How distances between samples are measured
#[derive(Debug, Clone, Copy, PartialEq)]
enum Metric {
    Euclidean,
    Manhattan,
    Cosine,
    Chebyshev,
}

impl Metric {
    fn from_name(name: &str) -> Result<Self> {
        match name {
            "euclidean" => Ok(Metric::Euclidean),
            "manhattan" => Ok(Metric::Manhattan),
            "cosine" => Ok(Metric::Cosine),
            "chebyshev" => Ok(Metric::Chebyshev),
            _ => Err(TransformError::InvalidInput(format!(
                "Metric '{name}' not supported. Use: 'euclidean', 'manhattan', 'cosine', 'chebyshev'"
            ))),
        }
    }

    /// Square of the distance; for the cosine distance the rows have to be of unit length
    fn squared_distance(self, a: ArrayView1<f64>, b: ArrayView1<f64>) -> f64 {
        let differences = a.iter().zip(b.iter()).map(|(a, b)| (a - b).abs());
        match self {
            Metric::Euclidean => differences.map(|d| d * d).sum(),
            Metric::Manhattan => differences.sum::<f64>().powi(2),
            Metric::Chebyshev => differences.fold(0.0, f64::max).powi(2),
            Metric::Cosine => (1.0 - a.dot(&b).clamp(-1.0, 1.0)).powi(2),
        }
    }
}

/// Where the repulsive forces come from
enum Repulsion<'a> {
    /// From every other point
    Exact(&'a Array2<f64>),
    /// From the cells of a space tree
    Tree1(SpatialTree<1>, f64),
    Tree2(SpatialTree<2>, f64),
    Tree3(SpatialTree<3>, f64),
}

impl Repulsion<'_> {
    /// The sums over all other points `j` of `w * u * (y_i - y_j)` and of `w`, where `u` and `w`
    /// are the factors of [`kernel`]
    fn on(&self, i: usize, dof: f64) -> (Vec<f64>, f64) {
        let y = match self {
            Repulsion::Exact(y) => y,
            Repulsion::Tree1(tree, angle) => return tree.repulsion(i, *angle, dof),
            Repulsion::Tree2(tree, angle) => return tree.repulsion(i, *angle, dof),
            Repulsion::Tree3(tree, angle) => return tree.repulsion(i, *angle, dof),
        };
        let point = y.row(i);
        let mut force = vec![0.0; y.ncols()];
        let mut sum_w = 0.0;
        for (j, other) in y.axis_iter(Axis(0)).enumerate() {
            if j != i {
                let (u, w) = kernel(squared_euclidean(point, other), dof);
                sum_w += w;
                for ((f, a), b) in force.iter_mut().zip(point).zip(other) {
                    *f += w * u * (a - b);
                }
            }
        }
        (force, sum_w)
    }
}

fn squared_euclidean(a: ArrayView1<f64>, b: ArrayView1<f64>) -> f64 {
    a.iter().zip(b.iter()).map(|(a, b)| (a - b) * (a - b)).sum()
}

/// What the descent remembers from one iteration to the next
struct Motion {
    update: Array2<f64>,
    gains: Array2<f64>,
}

impl TSNE {
    /// Creates a new t-SNE instance with default parameters
    pub fn new() -> Self {
        TSNE {
            n_components: 2,
            perplexity: 30.0,
            early_exaggeration: 12.0,
            learning_rate: None,
            max_iter: 1000,
            n_iter_without_progress: 300,
            min_grad_norm: 1e-7,
            metric: "euclidean".to_string(),
            method: "barnes_hut".to_string(),
            init: "pca".to_string(),
            angle: 0.5,
            n_jobs: -1,
            verbose: false,
            random_state: None,
            degrees_of_freedom: None,
            embedding_: None,
            kl_divergence_: None,
            n_iter_: None,
        }
    }

    /// Sets the number of components in the embedded space
    pub fn with_n_components(mut self, n_components: usize) -> Self {
        self.n_components = n_components;
        self
    }

    /// Sets the perplexity: about how many neighbours every sample has
    pub fn with_perplexity(mut self, perplexity: f64) -> Self {
        self.perplexity = perplexity;
        self
    }

    /// Sets the early exaggeration factor
    pub fn with_early_exaggeration(mut self, early_exaggeration: f64) -> Self {
        self.early_exaggeration = early_exaggeration;
        self
    }

    /// Sets the learning rate for gradient descent
    ///
    /// The default is `n_samples / early_exaggeration / 4`, but not less than 50 (the choice
    /// "auto" of scikit-learn). Embeddings in one dimension need less, for example 10.
    pub fn with_learning_rate(mut self, learning_rate: f64) -> Self {
        self.learning_rate = Some(learning_rate);
        self
    }

    /// Sets the number of iterations
    ///
    /// The first 250 of them, but not more than half, use the exaggerated affinities.
    pub fn with_max_iter(mut self, max_iter: usize) -> Self {
        self.max_iter = max_iter;
        self
    }

    /// Sets the number of iterations without progress before early stopping
    pub fn with_n_iter_without_progress(mut self, n_iter_without_progress: usize) -> Self {
        self.n_iter_without_progress = n_iter_without_progress;
        self
    }

    /// Sets the minimum gradient norm for convergence
    pub fn with_min_grad_norm(mut self, min_grad_norm: f64) -> Self {
        self.min_grad_norm = min_grad_norm;
        self
    }

    /// Sets the metric for pairwise distance computation
    ///
    /// Supported metrics:
    /// - "euclidean": Euclidean distance (L2 norm) - default
    /// - "manhattan": Manhattan distance (L1 norm)
    /// - "cosine": Cosine distance (1 - cosine similarity)
    /// - "chebyshev": Chebyshev distance (maximum coordinate difference)
    ///
    /// The affinities are computed from the squares of these distances.
    pub fn with_metric(mut self, metric: &str) -> Self {
        self.metric = metric.to_string();
        self
    }

    /// Sets the method for dimensionality reduction ("exact" or "barnes_hut")
    pub fn with_method(mut self, method: &str) -> Self {
        self.method = method.to_string();
        self
    }

    /// Sets the initialization method ("pca" or "random")
    pub fn with_init(mut self, init: &str) -> Self {
        self.init = init.to_string();
        self
    }

    /// Sets the angle for the Barnes-Hut approximation, from 0.0 (no approximation of the forces)
    /// to 1.0 (fast): distant points count as one if their extent is less than `angle` times
    /// their distance
    pub fn with_angle(mut self, angle: f64) -> Self {
        self.angle = angle;
        self
    }

    /// Sets whether the work is shared among threads
    /// * `n_jobs = 1`: the calling thread does everything
    /// * any other value: the threads of the current thread pool
    ///
    /// The result does not depend on it.
    pub fn with_n_jobs(mut self, n_jobs: i32) -> Self {
        self.n_jobs = n_jobs;
        self
    }

    /// Sets the verbosity level
    pub fn with_verbose(mut self, verbose: bool) -> Self {
        self.verbose = verbose;
        self
    }

    /// Sets the seed of the random start, for reproducibility
    pub fn with_random_state(mut self, random_state: u64) -> Self {
        self.random_state = Some(random_state);
        self
    }

    /// Sets the degrees of freedom for the Student-t distribution
    ///
    /// Default is n_components - 1 (or 1 if n_components <= 1).
    /// A smaller value gives heavier tails: dissimilar samples end up further apart.
    pub fn with_degrees_of_freedom(mut self, dof: f64) -> Self {
        self.degrees_of_freedom = Some(dof);
        self
    }

    /// Fit t-SNE to input data and transform it to the embedded space
    ///
    /// The unit of the data does not matter, only the ratios of the distances count.
    ///
    /// # Arguments
    /// * `x` - Input data, shape (n_samples, n_features)
    ///
    /// # Returns
    /// * `Result<Array2<f64>>` - Embedding of the training data, shape (n_samples, n_components)
    ///
    /// # Errors
    /// `InvalidInput` for an option that cannot be used and for data with fewer than two samples
    /// or with NaN or infinite values, `ComputationError` if the points fly apart because the
    /// learning rate is too large.
    pub fn fit_transform<S>(&mut self, x: &ArrayBase<S, Ix2>) -> Result<Array2<f64>>
    where
        S: Data,
        S::Elem: Float + NumCast,
    {
        // A value that has no `f64` is refused below
        let mut x = x.mapv(|v| NumCast::from(v).unwrap_or(f64::NAN));
        let n_samples = x.nrows();
        self.check_options(&x)?;
        let metric = Metric::from_name(&self.metric)?;

        // The distances are squared: with the largest value as the unit nothing overflows
        let largest = x.iter().fold(0.0, |m: f64, v| m.max(v.abs()));
        if largest > 0.0 {
            x.mapv_inplace(|v| v / largest);
        }
        let mut y = self.start(&x)?;
        if metric == Metric::Cosine {
            for mut row in x.axis_iter_mut(Axis(0)) {
                let norm = row.dot(&row).sqrt();
                if norm > 0.0 {
                    row.mapv_inplace(|v| v / norm);
                }
            }
        }

        let neighbors = if self.method == "exact" {
            n_samples - 1
        } else {
            // Further away the Gaussian of a sample has practically no weight
            (3.0 * self.perplexity + 1.0) as usize
        };
        let p = self.affinities(&x, metric, neighbors);

        let early = EARLY_ITERATIONS.min(self.max_iter / 2);
        let exaggeration = self.early_exaggeration;
        let done = self.descend(&mut y, &p, exaggeration, 0.5, 0..early)?;
        let n_iter = self.descend(&mut y, &p, 1.0, 0.8, done..self.max_iter)?;

        let sum_w = self.gradient(&y, &p, 1.0).1;
        let kl_divergence = self.divergence(&y, &p, 1.0, sum_w);
        if !kl_divergence.is_finite() || y.iter().any(|v| !v.is_finite()) {
            return Err(self.flown_apart(y.nrows()));
        }
        if self.verbose {
            println!(
                "[t-SNE] Finished after {n_iter} iterations with KL divergence {kl_divergence:.7}"
            );
        }

        self.embedding_ = Some(y.clone());
        self.kl_divergence_ = Some(kl_divergence);
        self.n_iter_ = Some(n_iter);
        Ok(y)
    }

    /// Refuse data and options with which no embedding can be computed
    fn check_options(&self, x: &Array2<f64>) -> Result<()> {
        let refuse = |message: String| Err(TransformError::InvalidInput(message));
        let (n_samples, n_features) = x.dim();
        if n_samples == 0 || n_features == 0 {
            return refuse("Empty input data".to_string());
        }
        if n_samples < 2 {
            return refuse("t-SNE needs at least 2 samples".to_string());
        }
        if x.iter().any(|v| !v.is_finite()) {
            return refuse("The input data contain NaN or infinite values".to_string());
        }
        if self.n_components == 0 {
            return refuse("n_components must be at least 1".to_string());
        }
        if self.perplexity >= n_samples as f64 {
            return refuse(format!(
                "perplexity ({}) must be less than n_samples ({})",
                self.perplexity, n_samples
            ));
        }
        for (name, value) in [
            ("perplexity", self.perplexity),
            ("early_exaggeration", self.early_exaggeration),
            ("learning_rate", self.rate(n_samples)),
            ("degrees_of_freedom", self.effective_dof()),
        ] {
            if !(value > 0.0 && value.is_finite()) {
                return refuse(format!("{name} ({value}) must be a positive number"));
            }
        }
        match self.method.as_str() {
            "exact" => {}
            "barnes_hut" => {
                if self.n_components > 3 {
                    return refuse(
                        "'n_components' should be <= 3 for barnes_hut algorithm".to_string(),
                    );
                }
                if !(0.0..=1.0).contains(&self.angle) {
                    return refuse(format!("angle ({}) must be from 0 to 1", self.angle));
                }
            }
            method => {
                return refuse(format!(
                    "Method '{method}' not recognized. Use 'barnes_hut' or 'exact'."
                ));
            }
        }
        Ok(())
    }

    fn rate(&self, n_samples: usize) -> f64 {
        self.learning_rate
            .unwrap_or_else(|| (n_samples as f64 / self.early_exaggeration / 4.0).max(50.0))
    }

    fn flown_apart(&self, n_samples: usize) -> TransformError {
        TransformError::ComputationError(format!(
            "t-SNE did not converge: the points flew apart. Use a learning rate below {}.",
            self.rate(n_samples)
        ))
    }

    /// The value of `f` for every sample, computed by several threads if there are many samples
    /// and `n_jobs` is not 1
    fn for_samples<T, F>(&self, n_samples: usize, f: F) -> Vec<T>
    where
        T: Send,
        F: Fn(usize) -> T + Sync + Send,
    {
        if self.n_jobs == 1 || n_samples < PARALLEL_FROM {
            (0..n_samples).map(f).collect()
        } else {
            (0..n_samples).into_par_iter().map(f).collect()
        }
    }

    /// The embedding at the start: the first principal components, or random numbers
    fn start(&self, x: &Array2<f64>) -> Result<Array2<f64>> {
        let (n_samples, n_features) = x.dim();
        let seed = self
            .random_state
            .unwrap_or_else(scirs2_core::random::random);
        let normal = Normal::new(0.0, START_SIZE).map_err(|e| {
            TransformError::ComputationError(format!("Failed to create normal distribution: {e}"))
        })?;
        let mut rng = seeded_rng(seed);
        let mut y =
            Array2::from_shape_fn((n_samples, self.n_components), |_| normal.sample(&mut rng));
        match self.init.as_str() {
            "random" => {}
            "pca" => {
                // The data have no more components than this; the other columns stay random
                let n_components = self.n_components.min(n_samples).min(n_features);
                let projected = PCA::new(n_components, true, false).fit_transform(x)?;
                let first = projected.column(0);
                let deviation = (first.dot(&first) / n_samples as f64).sqrt();
                let scale = if deviation > 0.0 {
                    START_SIZE / deviation
                } else {
                    0.0
                };
                for (mut column, component) in
                    y.axis_iter_mut(Axis(1)).zip(projected.axis_iter(Axis(1)))
                {
                    column.assign(&component.mapv(|v| v * scale));
                }
            }
            init => {
                return Err(TransformError::InvalidInput(format!(
                    "Initialization method '{init}' not recognized. Use 'pca' or 'random'."
                )));
            }
        }
        Ok(y)
    }

    /// The affinities between the samples, from the nearest neighbours of each
    fn affinities(&self, x: &Array2<f64>, metric: Metric, neighbors: usize) -> Affinities {
        let n_samples = x.nrows();
        let conditional = self.for_samples(n_samples, |i| {
            let mut others: Vec<(usize, f64)> = (0..n_samples)
                .filter(|&j| j != i)
                .map(|j| (j, metric.squared_distance(x.row(i), x.row(j))))
                .collect();
            if neighbors < others.len() {
                others.select_nth_unstable_by(neighbors, |a, b| {
                    a.1.total_cmp(&b.1).then(a.0.cmp(&b.0))
                });
                others.truncate(neighbors);
            }
            let d2: Vec<f64> = others.iter().map(|&(_, d2)| d2).collect();
            let p = conditional_probabilities(&d2, self.perplexity);
            others.iter().map(|&(j, _)| j).zip(p).collect::<Vec<_>>()
        });

        // p_ij = (p_j|i + p_i|j) / 2n
        let mut joint: Affinities = vec![Vec::new(); n_samples];
        for (i, row) in conditional.into_iter().enumerate() {
            for (j, p) in row {
                let half = p / (2 * n_samples) as f64;
                joint[i].push((j, half));
                joint[j].push((i, half));
            }
        }
        for row in &mut joint {
            row.sort_unstable_by_key(|&(j, _)| j);
            row.dedup_by(|second, first| {
                let same = second.0 == first.0;
                if same {
                    first.1 += second.1;
                }
                same
            });
            row.retain(|&(_, p)| p > 0.0);
        }
        joint
    }

    /// Get the effective degrees of freedom for the t-distribution
    fn effective_dof(&self) -> f64 {
        self.degrees_of_freedom
            .unwrap_or(self.n_components.saturating_sub(1).max(1) as f64)
    }

    /// The gradient of the divergence between `exaggeration * p` and the affinities of the
    /// embedding `y`, and the sum of `w` over all pairs, by which the latter are normalised:
    ///
    /// `2 (dof + 1) / dof * sum_j (p_ij - w_ij / sum_w) * u_ij * (y_i - y_j)`
    fn gradient(&self, y: &Array2<f64>, p: &Affinities, exaggeration: f64) -> (Array2<f64>, f64) {
        let dof = self.effective_dof();
        let repulsion = match (self.method.as_str(), y.ncols()) {
            ("barnes_hut", 1) => Repulsion::Tree1(SpatialTree::new(y), self.angle),
            ("barnes_hut", 2) => Repulsion::Tree2(SpatialTree::new(y), self.angle),
            ("barnes_hut", 3) => Repulsion::Tree3(SpatialTree::new(y), self.angle),
            _ => Repulsion::Exact(y),
        };
        let forces = self.for_samples(y.nrows(), |i| {
            let (repulsive, sum_w) = repulsion.on(i, dof);
            let mut attractive = vec![0.0; y.ncols()];
            for &(j, p_ij) in &p[i] {
                let (u, _) = kernel(squared_euclidean(y.row(i), y.row(j)), dof);
                for ((f, a), b) in attractive.iter_mut().zip(y.row(i)).zip(y.row(j)) {
                    *f += exaggeration * p_ij * u * (a - b);
                }
            }
            (attractive, repulsive, sum_w)
        });

        let sum_w = forces
            .iter()
            .map(|f| f.2)
            .sum::<f64>()
            .max(f64::MIN_POSITIVE);
        let factor = 2.0 * (dof + 1.0) / dof;
        let gradient = Array2::from_shape_fn(y.dim(), |(i, k)| {
            factor * (forces[i].0[k] - forces[i].1[k] / sum_w)
        });
        (gradient, sum_w)
    }

    /// The divergence between `exaggeration * p` and the affinities of the embedding `y`;
    /// `sum_w` comes from [`gradient`](Self::gradient)
    fn divergence(&self, y: &Array2<f64>, p: &Affinities, exaggeration: f64, sum_w: f64) -> f64 {
        let dof = self.effective_dof();
        self.for_samples(y.nrows(), |i| {
            p[i].iter()
                .map(|&(j, p_ij)| {
                    let p_ij = exaggeration * p_ij;
                    let (u, _) = kernel(squared_euclidean(y.row(i), y.row(j)), dof);
                    // ln(p / q) with q = u^((dof + 1) / 2) / sum_w
                    p_ij * (p_ij.ln() - 0.5 * (dof + 1.0) * u.ln() + sum_w.ln())
                })
                .sum::<f64>()
        })
        .iter()
        .sum()
    }

    /// Move the points in the iterations `range`, or until there is no more progress; returns
    /// how many iterations have been done since the start.
    ///
    /// The motion begins anew in each of the two phases, as in scikit-learn. With the speed and
    /// the gains of the exaggerated phase one-dimensional embeddings end in worse minima.
    fn descend(
        &self,
        y: &mut Array2<f64>,
        p: &Affinities,
        exaggeration: f64,
        momentum: f64,
        range: Range<usize>,
    ) -> Result<usize> {
        let mut motion = Motion {
            update: Array2::zeros(y.dim()),
            gains: Array2::ones(y.dim()),
        };
        let mut best = (f64::INFINITY, range.start);
        for i in range.clone() {
            let (gradient, sum_w) = self.gradient(y, p, exaggeration);
            let done = i + 1;
            if done % CHECK_EVERY == 0 {
                let error = self.divergence(y, p, exaggeration, sum_w);
                if !error.is_finite() {
                    return Err(self.flown_apart(y.nrows()));
                }
                if self.verbose {
                    println!("[t-SNE] Iteration {done}: error = {error:.7}");
                }
                if error < best.0 {
                    best = (error, i);
                }
                let norm = gradient.iter().map(|g| g * g).sum::<f64>().sqrt();
                if i - best.1 > self.n_iter_without_progress || norm < self.min_grad_norm {
                    return Ok(done);
                }
            }
            self.step(y, &mut motion, &gradient, momentum);
        }
        Ok(range.end)
    }

    /// One step of the gradient descent with momentum and adaptive gains
    fn step(
        &self,
        y: &mut Array2<f64>,
        motion: &mut Motion,
        gradient: &Array2<f64>,
        momentum: f64,
    ) {
        let rate = self.rate(y.nrows());
        for (((y, update), gain), &g) in y
            .iter_mut()
            .zip(motion.update.iter_mut())
            .zip(motion.gains.iter_mut())
            .zip(gradient.iter())
        {
            // A coordinate that keeps its direction becomes faster
            *gain = if *update * g > 0.0 {
                (*gain * 0.8).max(0.01)
            } else {
                *gain + 0.2
            };
            *update = momentum * *update - rate * *gain * g;
            *y += *update;
        }
    }

    /// Returns the embedding after fitting
    pub fn embedding(&self) -> Option<&Array2<f64>> {
        self.embedding_.as_ref()
    }

    /// Returns the KL divergence after optimization
    pub fn kl_divergence(&self) -> Option<f64> {
        self.kl_divergence_
    }

    /// Returns the number of iterations run
    pub fn n_iter(&self) -> Option<usize> {
        self.n_iter_
    }
}

/// Calculate trustworthiness score for a dimensionality reduction
///
/// Trustworthiness measures to what extent the local structure is retained when
/// projecting data from the original space to the embedding space: neighbours in the embedding
/// that are none in the original space are counted by how far they are down the list there.
///
/// `T = 1 - 2 / (n k (2n - 3k - 1)) * sum_i sum_j max(0, r(i, j) - k)`, where `j` runs over the
/// `k` nearest neighbours of `i` in the embedding and `r(i, j)` is the place of `j` among the
/// neighbours of `i` in the original space, counted from 1.
///
/// A trustworthiness of 1.0 means that no sample has a new neighbour in the embedding.
///
/// # Arguments
/// * `x` - Original data, shape (n_samples, n_features)
/// * `x_embedded` - Embedded data, shape (n_samples, n_components)
/// * `n_neighbors` - Number of neighbors to consider, less than half of `n_samples`
/// * `metric` - Metric to use (currently only 'euclidean' is supported)
///
/// # Returns
/// * `Result<f64>` - Trustworthiness score between 0.0 and 1.0
pub fn trustworthiness<S1, S2>(
    x: &ArrayBase<S1, Ix2>,
    x_embedded: &ArrayBase<S2, Ix2>,
    n_neighbors: usize,
    metric: &str,
) -> Result<f64>
where
    S1: Data,
    S2: Data,
    S1::Elem: Float + NumCast,
    S2::Elem: Float + NumCast,
{
    let x = x.mapv(|v| NumCast::from(v).unwrap_or(f64::NAN));
    let x_embedded = x_embedded.mapv(|v| NumCast::from(v).unwrap_or(f64::NAN));
    let n_samples = x.nrows();

    if x_embedded.nrows() != n_samples {
        return Err(TransformError::InvalidInput(format!(
            "The embedding has {} samples, the data have {n_samples}",
            x_embedded.nrows()
        )));
    }
    if n_neighbors == 0 || 2 * n_neighbors >= n_samples {
        return Err(TransformError::InvalidInput(format!(
            "n_neighbors ({n_neighbors}) should be at least 1 and less than n_samples / 2 ({})",
            n_samples as f64 / 2.0
        )));
    }
    if metric != "euclidean" {
        return Err(TransformError::InvalidInput(format!(
            "Metric '{metric}' not supported. Currently only 'euclidean' is implemented."
        )));
    }
    if x.iter().chain(x_embedded.iter()).any(|v| !v.is_finite()) {
        return Err(TransformError::InvalidInput(
            "The data contain NaN or infinite values".to_string(),
        ));
    }

    // The other samples from the nearest to the farthest
    let by_distance = |data: &Array2<f64>, i: usize| -> Vec<usize> {
        let mut others: Vec<(f64, usize)> = (0..n_samples)
            .filter(|&j| j != i)
            .map(|j| (squared_euclidean(data.row(i), data.row(j)), j))
            .collect();
        others.sort_unstable_by(|a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)));
        others.into_iter().map(|(_, j)| j).collect()
    };
    let mut excess = 0;
    let mut rank = vec![0; n_samples];
    for i in 0..n_samples {
        for (place, j) in by_distance(&x, i).into_iter().enumerate() {
            rank[j] = place + 1;
        }
        for j in by_distance(&x_embedded, i).into_iter().take(n_neighbors) {
            excess += rank[j].saturating_sub(n_neighbors);
        }
    }

    let n = n_samples as f64;
    let k = n_neighbors as f64;
    Ok(1.0 - 2.0 / (n * k * (2.0 * n - 3.0 * k - 1.0)) * excess as f64)
}

#[cfg(test)]
#[path = "../tsne_tests.rs"]
mod tests;
