//! Quantum-Inspired Clustering Algorithms
//!
//! This module provides state-of-the-art quantum-inspired clustering algorithms including
//! QAOA (Quantum Approximate Optimization Algorithm), VQE (Variational Quantum Eigensolver),
//! quantum annealing approaches, and quantum distance metrics for clustering problems.
//!
//! They run on classical computers. QAOA and VQE are simulated with all amplitudes of the
//! quantum state, which limits them to a handful of points; annealing has no such limit.

use scirs2_core::ndarray::{Array1, Array2, ArrayView2};
use scirs2_core::numeric::{Float, FromPrimitive};
use scirs2_core::random::{rngs::StdRng, RngExt, SeedableRng};
use std::f64::consts::{FRAC_PI_2, PI};
use std::fmt::Debug;

use serde::{Deserialize, Serialize};

use crate::error::{ClusteringError, Result};

/// Configuration for QAOA clustering algorithm
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct QAOAConfig {
    /// Number of QAOA layers (depth)
    pub p_layers: usize,
    /// Number of optimization iterations
    pub max_iterations: usize,
    /// Convergence tolerance
    pub tolerance: f64,
    /// Learning rate for parameter optimization
    pub learning_rate: f64,
    /// Number of measurement shots for expectation estimation
    pub n_shots: usize,
    /// Cost function type
    pub cost_function: QAOACostFunction,
    /// Regularization parameter (without effect)
    pub regularization: f64,
    /// Random seed for reproducibility
    pub random_seed: Option<u64>,
}

/// Cost function types for QAOA clustering
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum QAOACostFunction {
    /// K-means objective (minimize within-cluster distances)
    KMeans,
    /// Modularity optimization for graph clustering
    Modularity,
    /// Cut-based clustering
    MaxCut,
    /// Custom weighted combination
    Weighted,
}

impl Default for QAOAConfig {
    fn default() -> Self {
        Self {
            p_layers: 3,
            max_iterations: 100,
            tolerance: 1e-6,
            learning_rate: 0.1,
            n_shots: 1000,
            cost_function: QAOACostFunction::KMeans,
            regularization: 0.01,
            random_seed: None,
        }
    }
}

/// Configuration for VQE clustering algorithm
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct VQEConfig {
    /// Variational ansatz type
    pub ansatz: VQEAnsatz,
    /// Number of optimization iterations
    pub max_iterations: usize,
    /// Convergence tolerance
    pub tolerance: f64,
    /// Learning rate for parameter optimization
    pub learning_rate: f64,
    /// Number of measurement shots
    pub n_shots: usize,
    /// Depth of variational circuit
    pub circuit_depth: usize,
    /// Optimization method
    pub optimizer: VQEOptimizer,
    /// Random seed for reproducibility
    pub random_seed: Option<u64>,
}

/// Variational ansatz types for VQE
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum VQEAnsatz {
    /// Hardware-efficient ansatz
    HardwareEfficient,
    /// Problem-specific clustering ansatz
    ClusteringSpecific,
    /// Unitary coupled cluster ansatz
    UCC,
    /// Adaptive ansatz
    Adaptive,
}

/// VQE optimization methods
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum VQEOptimizer {
    /// Gradient descent
    GradientDescent,
    /// Adam optimizer
    Adam,
    /// COBYLA (Constrained Optimization BY Linear Approximation)
    COBYLA,
    /// SPSA (Simultaneous Perturbation Stochastic Approximation)
    SPSA,
}

impl Default for VQEConfig {
    fn default() -> Self {
        Self {
            ansatz: VQEAnsatz::HardwareEfficient,
            max_iterations: 200,
            tolerance: 1e-6,
            learning_rate: 0.01,
            n_shots: 1000,
            circuit_depth: 4,
            optimizer: VQEOptimizer::Adam,
            random_seed: None,
        }
    }
}

/// Most qubits whose state is simulated: 65536 amplitudes
const MAX_QUBITS: usize = 16;

/// Data of a fitted model with its clusters
struct Clusters {
    data: Array2<f64>,
    labels: Array1<usize>,
    /// Mean of each cluster, or none for an empty one
    centroids: Vec<Option<Array1<f64>>>,
}

impl Clusters {
    fn new(data: Array2<f64>, labels: Array1<usize>, n_clusters: usize) -> Self {
        let centroids = (0..n_clusters)
            .map(|k| {
                let members = labels.iter().filter(|&&label| label == k).count();
                (members > 0).then(|| {
                    let mut sum = Array1::zeros(data.ncols());
                    for (row, _) in data
                        .rows()
                        .into_iter()
                        .zip(&labels)
                        .filter(|(_, &l)| l == k)
                    {
                        sum += &row;
                    }
                    sum / members as f64
                })
            })
            .collect();
        Self {
            data,
            labels,
            centroids,
        }
    }

    /// Labels of the fitted data, and the nearest centroid for any other data
    fn predict(&self, data: Array2<f64>) -> Result<Array1<usize>> {
        if data == self.data {
            return Ok(self.labels.clone());
        }
        if data.ncols() != self.data.ncols() {
            return Err(ClusteringError::InvalidInput(format!(
                "Model was fitted with {} features, got {}",
                self.data.ncols(),
                data.ncols()
            )));
        }
        let nearest = data.rows().into_iter().map(|row| {
            let mut best = (0, f64::INFINITY);
            for (k, centroid) in self.centroids.iter().enumerate() {
                if let Some(centroid) = centroid {
                    let distance = squared_norm(row.iter().zip(centroid).map(|(x, c)| x - c));
                    if distance < best.1 {
                        best = (k, distance);
                    }
                }
            }
            best.0
        });
        Ok(nearest.collect())
    }
}

fn squared_norm(values: impl Iterator<Item = f64>) -> f64 {
    values.map(|v| v * v).sum()
}

/// Checks the input and turns it into f64
fn checked_data<F: Float>(data: ArrayView2<F>, n_clusters: usize) -> Result<Array2<f64>> {
    if data.is_empty() {
        return Err(ClusteringError::InvalidInput(
            "Data cannot be empty".to_string(),
        ));
    }
    if n_clusters == 0 || n_clusters > data.nrows() {
        return Err(ClusteringError::InvalidInput(format!(
            "Number of clusters must be from 1 to the number of points {}, got {n_clusters}",
            data.nrows()
        )));
    }
    to_f64(data)
}

fn to_f64<F: Float>(data: ArrayView2<F>) -> Result<Array2<f64>> {
    let data = data.mapv(|v| v.to_f64().unwrap_or(f64::NAN));
    if data.iter().any(|v| !v.is_finite()) {
        return Err(ClusteringError::InvalidInput(
            "Data must be finite".to_string(),
        ));
    }
    Ok(data)
}

fn rng_from(seed: Option<u64>) -> StdRng {
    StdRng::seed_from_u64(seed.unwrap_or_else(|| scirs2_core::random::rng().random::<u64>()))
}

/// Sum of the squared distances of all points from their common mean
fn total_scatter(data: &Array2<f64>) -> f64 {
    let n = data.nrows() as f64;
    data.columns()
        .into_iter()
        .map(|column| {
            let mean = column.sum() / n;
            squared_norm(column.iter().map(|v| v - mean))
        })
        .sum()
}

/// Cost of assigning points to clusters as the sum over pairs of points
struct PairCosts {
    /// Costs of two points in one cluster, and whether they are divided by the cluster's size
    terms: Vec<(Array2<f64>, bool)>,
}

impl PairCosts {
    fn new(data: &Array2<f64>, cost_function: QAOACostFunction) -> Self {
        let terms = match cost_function {
            QAOACostFunction::KMeans => vec![Self::scatter(data, 1.0)],
            QAOACostFunction::Modularity => vec![Self::modularity(data, 1.0)],
            QAOACostFunction::MaxCut => vec![Self::uncut(data)],
            QAOACostFunction::Weighted => {
                vec![Self::scatter(data, 0.7), Self::modularity(data, 0.3)]
            }
        };
        Self { terms }
    }

    fn distances(data: &Array2<f64>) -> Array2<f64> {
        Array2::from_shape_fn((data.nrows(), data.nrows()), |(i, j)| {
            squared_norm(data.row(i).iter().zip(data.row(j)).map(|(a, b)| a - b)).sqrt()
        })
    }

    /// Scatter within the clusters as a share of the total: a cluster's sum of squares is the
    /// sum of the squared distances of its pairs, divided by its size
    fn scatter(data: &Array2<f64>, weight: f64) -> (Array2<f64>, bool) {
        let total = total_scatter(data).max(f64::MIN_POSITIVE);
        (Self::distances(data).mapv(|d| weight * d * d / total), true)
    }

    /// Negative modularity (Newman, 2006) of the graph whose edges weigh exp(-(d/mean)^2)
    fn modularity(data: &Array2<f64>, weight: f64) -> (Array2<f64>, bool) {
        let n = data.nrows();
        let distances = Self::distances(data);
        let pairs = (n * (n - 1)).max(1) as f64;
        let mean = (distances.sum() / pairs).max(f64::MIN_POSITIVE);
        let edge = |i: usize, j: usize| {
            if i == j {
                0.0
            } else {
                (-(distances[[i, j]] / mean).powi(2)).exp()
            }
        };
        let degrees: Vec<f64> = (0..n).map(|i| (0..n).map(|j| edge(i, j)).sum()).collect();
        let total = degrees.iter().sum::<f64>().max(f64::MIN_POSITIVE);
        let costs = Array2::from_shape_fn((n, n), |(i, j)| {
            -2.0 * weight * (edge(i, j) - degrees[i] * degrees[j] / total) / total
        });
        (costs, false)
    }

    /// Share of the distances between points that the cut leaves within the clusters
    fn uncut(data: &Array2<f64>) -> (Array2<f64>, bool) {
        let distances = Self::distances(data);
        let total = (distances.sum() / 2.0).max(f64::MIN_POSITIVE);
        (distances / total, false)
    }

    fn cost(&self, labels: &[usize], n_clusters: usize) -> f64 {
        let mut sizes = vec![0usize; n_clusters];
        for &label in labels {
            sizes[label] += 1;
        }
        let mut cost = 0.0;
        for (pairs, divided) in &self.terms {
            for i in 0..labels.len() {
                for j in i + 1..labels.len() {
                    if labels[i] == labels[j] {
                        let size = if *divided { sizes[labels[i]] } else { 1 };
                        cost += pairs[[i, j]] / size as f64;
                    }
                }
            }
        }
        cost
    }
}

/// Qubits that write the numbers of the clusters in binary, point by point
#[derive(Clone, Copy)]
struct Encoding {
    n_points: usize,
    n_clusters: usize,
    qubits_per_point: usize,
}

impl Encoding {
    fn new(n_points: usize, n_clusters: usize) -> Result<Self> {
        let qubits_per_point = n_clusters.next_power_of_two().trailing_zeros() as usize;
        let n_qubits = n_points.saturating_mul(qubits_per_point);
        if n_qubits > MAX_QUBITS {
            return Err(ClusteringError::InvalidInput(format!(
                "{n_points} points in {n_clusters} clusters need {n_qubits} qubits, more than the \
                 {MAX_QUBITS} that can be simulated; quantum_annealing_clustering has no such limit"
            )));
        }
        Ok(Self {
            n_points,
            n_clusters,
            qubits_per_point,
        })
    }

    fn n_qubits(&self) -> usize {
        self.n_points * self.qubits_per_point
    }

    /// The labels that a basis state stands for, if all of them are numbers of clusters
    fn labels(&self, state: usize) -> Option<Vec<usize>> {
        let mask = (1 << self.qubits_per_point) - 1;
        (0..self.n_points)
            .map(|i| (state >> (i * self.qubits_per_point)) & mask)
            .map(|label| (label < self.n_clusters).then_some(label))
            .collect()
    }

    /// Cost of every basis state. States without a meaning cost more than any other.
    fn costs(&self, pairs: &PairCosts) -> Vec<f64> {
        let costs: Vec<Option<f64>> = (0..1usize << self.n_qubits())
            .map(|state| {
                self.labels(state)
                    .map(|labels| pairs.cost(&labels, self.n_clusters))
            })
            .collect();
        let highest = costs.iter().flatten().copied().fold(0.0, f64::max);
        costs
            .into_iter()
            .map(|cost| cost.unwrap_or(highest + 1.0))
            .collect()
    }
}

/// State vector of a register of qubits
struct QuantumState {
    amplitudes: Vec<(f64, f64)>,
}

impl QuantumState {
    /// The state |0...0>
    fn zero(n_qubits: usize) -> Self {
        let mut amplitudes = vec![(0.0, 0.0); 1 << n_qubits];
        amplitudes[0] = (1.0, 0.0);
        Self { amplitudes }
    }

    /// Equal superposition of all basis states
    fn uniform(n_qubits: usize) -> Self {
        let size = 1usize << n_qubits;
        Self {
            amplitudes: vec![(1.0 / (size as f64).sqrt(), 0.0); size],
        }
    }

    /// Multiplies the amplitude of each basis state by exp(-i angle(state))
    fn apply_phases(&mut self, angle: impl Fn(usize) -> f64) {
        for (state, (re, im)) in self.amplitudes.iter_mut().enumerate() {
            let (sin, cos) = angle(state).sin_cos();
            (*re, *im) = (*re * cos + *im * sin, *im * cos - *re * sin);
        }
    }

    fn for_each_pair(
        &mut self,
        qubit: usize,
        change: impl Fn((f64, f64), (f64, f64)) -> ((f64, f64), (f64, f64)),
    ) {
        let bit = 1 << qubit;
        for state in (0..self.amplitudes.len()).filter(|state| state & bit == 0) {
            let (zero, one) = change(self.amplitudes[state], self.amplitudes[state | bit]);
            self.amplitudes[state] = zero;
            self.amplitudes[state | bit] = one;
        }
    }

    /// exp(-i angle X / 2)
    fn rotate_x(&mut self, qubit: usize, angle: f64) {
        let (s, c) = (angle / 2.0).sin_cos();
        self.for_each_pair(qubit, |a, b| {
            (
                (c * a.0 + s * b.1, c * a.1 - s * b.0),
                (c * b.0 + s * a.1, c * b.1 - s * a.0),
            )
        });
    }

    /// exp(-i angle Y / 2)
    fn rotate_y(&mut self, qubit: usize, angle: f64) {
        let (s, c) = (angle / 2.0).sin_cos();
        self.for_each_pair(qubit, |a, b| {
            (
                (c * a.0 - s * b.0, c * a.1 - s * b.1),
                (c * b.0 + s * a.0, c * b.1 + s * a.1),
            )
        });
    }

    /// exp(-i angle Z / 2)
    fn rotate_z(&mut self, qubit: usize, angle: f64) {
        self.apply_phases(|state| {
            if (state >> qubit) & 1 == 0 {
                angle / 2.0
            } else {
                -angle / 2.0
            }
        });
    }

    fn cnot(&mut self, control: usize, target: usize) {
        let (control, target) = (1 << control, 1 << target);
        for state in 0..self.amplitudes.len() {
            if state & control != 0 && state & target == 0 {
                self.amplitudes.swap(state, state | target);
            }
        }
    }

    fn probabilities(&self) -> impl Iterator<Item = f64> + '_ {
        self.amplitudes.iter().map(|(re, im)| re * re + im * im)
    }

    /// Expected cost of a measurement
    fn expectation(&self, costs: &[f64]) -> f64 {
        self.probabilities().zip(costs).map(|(p, c)| p * c).sum()
    }

    /// The cheapest of the basis states that `shots` measurements give
    fn best_of_shots(&self, costs: &[f64], shots: usize, rng: &mut StdRng) -> usize {
        let cumulative: Vec<f64> = self
            .probabilities()
            .scan(0.0, |sum, p| {
                *sum += p;
                Some(*sum)
            })
            .collect();
        let mut best = None;
        for _ in 0..shots.max(1) {
            let value = rng.random::<f64>() * cumulative[cumulative.len() - 1];
            let state = cumulative
                .partition_point(|&sum| sum <= value)
                .min(cumulative.len() - 1);
            if best.is_none_or(|best: usize| costs[state] < costs[best]) {
                best = Some(state);
            }
        }
        best.unwrap_or(0)
    }
}

/// The labels of the cheapest measurement of a final state
fn measure_labels(
    state: &QuantumState,
    costs: &[f64],
    encoding: Encoding,
    shots: usize,
    rng: &mut StdRng,
) -> Result<Array1<usize>> {
    encoding
        .labels(state.best_of_shots(costs, shots, rng))
        .map(Array1::from_vec)
        .ok_or_else(|| {
            ClusteringError::ComputationError(
                "No measurement gave an assignment to clusters; use more shots".to_string(),
            )
        })
}

fn not_fitted() -> ClusteringError {
    ClusteringError::InvalidInput("Model must be fitted before prediction".to_string())
}

/// QAOA-based clustering algorithm
///
/// Simulates the Quantum Approximate Optimization Algorithm (Farhi, Goldstone, Gutmann, 2014).
/// The qubits write the number of each point's cluster in binary. Layers that turn the phase of
/// each assignment by its cost alternate with layers that rotate all qubits; their angles are
/// fitted by gradient descent, and the cheapest of `n_shots` measurements is the result.
///
/// The state of all qubits is simulated: points times ceil(log2(clusters)) may be up to 16.
pub struct QAOAClustering<F: Float> {
    config: QAOAConfig,
    n_clusters: usize,
    gamma_params: Array1<f64>,
    beta_params: Array1<f64>,
    final_energy: Option<f64>,
    clusters: Option<Clusters>,
    _phantom: std::marker::PhantomData<F>,
}

impl<F: Float + FromPrimitive + Debug> QAOAClustering<F> {
    /// Create a new QAOA clustering instance
    pub fn new(nclusters: usize, config: QAOAConfig) -> Self {
        Self {
            config,
            n_clusters: nclusters,
            gamma_params: Array1::zeros(0),
            beta_params: Array1::zeros(0),
            final_energy: None,
            clusters: None,
            _phantom: std::marker::PhantomData,
        }
    }

    /// Fit the QAOA clustering model to data
    pub fn fit(&mut self, data: ArrayView2<F>) -> Result<()> {
        let data = checked_data(data, self.n_clusters)?;
        let encoding = Encoding::new(data.nrows(), self.n_clusters)?;
        let costs = encoding.costs(&PairCosts::new(&data, self.config.cost_function));
        let mut rng = rng_from(self.config.random_seed);

        // The angles of the cost layers, then those of the mixing layers
        let layers = self.config.p_layers;
        let mut angles: Vec<f64> = (0..2 * layers)
            .map(|i| rng.random_range(0.0..if i < layers { PI } else { FRAC_PI_2 }))
            .collect();
        let energy =
            |angles: &[f64]| Self::state(angles, &costs, encoding.n_qubits()).expectation(&costs);

        let mut best = (energy(&angles), angles.clone());
        let mut previous = best.0;
        for iteration in 0..self.config.max_iterations {
            const STEP: f64 = 1e-4;
            let gradient: Vec<f64> = (0..angles.len())
                .map(|i| {
                    let mut moved = angles.clone();
                    moved[i] = angles[i] + STEP;
                    let above = energy(&moved);
                    moved[i] = angles[i] - STEP;
                    (above - energy(&moved)) / (2.0 * STEP)
                })
                .collect();
            for (angle, slope) in angles.iter_mut().zip(gradient) {
                *angle -= self.config.learning_rate * slope;
            }
            let current = energy(&angles);
            if current < best.0 {
                best = (current, angles.clone());
            }
            if iteration > 10 && (previous - current).abs() < self.config.tolerance {
                break;
            }
            previous = current;
        }

        let (energy, angles) = best;
        let state = Self::state(&angles, &costs, encoding.n_qubits());
        let labels = measure_labels(&state, &costs, encoding, self.config.n_shots, &mut rng)?;
        self.gamma_params = Array1::from_vec(angles[..layers].to_vec());
        self.beta_params = Array1::from_vec(angles[layers..].to_vec());
        self.final_energy = Some(energy);
        self.clusters = Some(Clusters::new(data, labels, self.n_clusters));
        Ok(())
    }

    fn state(angles: &[f64], costs: &[f64], n_qubits: usize) -> QuantumState {
        let (gammas, betas) = angles.split_at(angles.len() / 2);
        let mut state = QuantumState::uniform(n_qubits);
        for (gamma, beta) in gammas.iter().zip(betas) {
            state.apply_phases(|basis| gamma * costs[basis]);
            for qubit in 0..n_qubits {
                state.rotate_x(qubit, 2.0 * beta);
            }
        }
        state
    }

    /// Predict cluster assignments: those of the fitted data, and for other data the cluster
    /// with the nearest mean
    pub fn predict(&self, data: ArrayView2<F>) -> Result<Array1<usize>> {
        let clusters = self.clusters.as_ref().ok_or_else(not_fitted)?;
        clusters.predict(to_f64(data)?)
    }

    /// Get the final energy: the expected cost of a measurement
    ///
    /// Costs are normalized: the share of the total scatter that is within the clusters
    /// (`KMeans`), the negative modularity, the share of the distances that is not cut
    /// (`MaxCut`).
    pub fn final_energy(&self) -> Option<f64> {
        self.final_energy
    }

    /// Get QAOA parameters
    pub fn get_parameters(&self) -> (Array1<f64>, Array1<f64>) {
        (self.gamma_params.clone(), self.beta_params.clone())
    }
}

/// VQE-based clustering algorithm
///
/// Simulates the Variational Quantum Eigensolver: the parameters of a circuit are fitted so that
/// its state has the lowest expected scatter within the clusters, and the cheapest of `n_shots`
/// measurements is the result. Encoding and limits are those of [`QAOAClustering`].
pub struct VQEClustering<F: Float> {
    config: VQEConfig,
    n_clusters: usize,
    ground_state_energy: Option<f64>,
    optimal_parameters: Option<Array1<f64>>,
    clusters: Option<Clusters>,
    _phantom: std::marker::PhantomData<F>,
}

impl<F: Float + FromPrimitive + Debug> VQEClustering<F> {
    /// Create a new VQE clustering instance
    pub fn new(nclusters: usize, config: VQEConfig) -> Self {
        Self {
            config,
            n_clusters: nclusters,
            ground_state_energy: None,
            optimal_parameters: None,
            clusters: None,
            _phantom: std::marker::PhantomData,
        }
    }

    /// Fit the VQE clustering model
    pub fn fit(&mut self, data: ArrayView2<F>) -> Result<()> {
        let data = checked_data(data, self.n_clusters)?;
        let encoding = Encoding::new(data.nrows(), self.n_clusters)?;
        let costs = encoding.costs(&PairCosts::new(&data, QAOACostFunction::KMeans));
        let n_qubits = encoding.n_qubits();
        let mut rng = rng_from(self.config.random_seed);

        let parameters = (0..self.parameter_count(n_qubits))
            .map(|_| rng.random_range(-PI..PI))
            .collect();
        let energy = |p: &[f64]| self.state(p, n_qubits).expectation(&costs);
        let (energy, parameters) = self.optimize(parameters, energy, &mut rng);

        let state = self.state(&parameters, n_qubits);
        let labels = measure_labels(&state, &costs, encoding, self.config.n_shots, &mut rng)?;
        self.ground_state_energy = Some(energy);
        self.optimal_parameters = Some(Array1::from_vec(parameters));
        self.clusters = Some(Clusters::new(data, labels, self.n_clusters));
        Ok(())
    }

    fn parameter_count(&self, n_qubits: usize) -> usize {
        match self.config.ansatz {
            VQEAnsatz::HardwareEfficient => 3 * self.config.circuit_depth * n_qubits,
            VQEAnsatz::ClusteringSpecific => 2 * self.config.circuit_depth * n_qubits,
            // One angle for each qubit and one for each pair
            VQEAnsatz::UCC => n_qubits * (n_qubits + 1) / 2,
            VQEAnsatz::Adaptive => 2 * n_qubits,
        }
    }

    /// The state that the circuit makes of |0...0>
    ///
    /// Each parameter is the angle of one rotation, as the gradient requires.
    fn state(&self, parameters: &[f64], n_qubits: usize) -> QuantumState {
        let mut state = QuantumState::zero(n_qubits);
        match self.config.ansatz {
            VQEAnsatz::HardwareEfficient => {
                for (k, angles) in parameters.chunks_exact(3).enumerate() {
                    let qubit = k % n_qubits;
                    state.rotate_x(qubit, angles[0]);
                    state.rotate_y(qubit, angles[1]);
                    state.rotate_z(qubit, angles[2]);
                    if qubit + 1 == n_qubits {
                        for control in 0..n_qubits - 1 {
                            state.cnot(control, control + 1);
                        }
                    }
                }
            }
            VQEAnsatz::ClusteringSpecific => {
                for (k, angles) in parameters.chunks_exact(2).enumerate() {
                    let qubit = k % n_qubits;
                    state.rotate_x(qubit, angles[0]);
                    state.rotate_y(qubit, angles[1]);
                    if qubit + 1 == n_qubits {
                        for control in 0..n_qubits / 2 {
                            for target in n_qubits / 2..n_qubits {
                                state.cnot(control, target);
                            }
                        }
                    }
                }
            }
            VQEAnsatz::UCC => {
                let (single, double) = parameters.split_at(n_qubits);
                for (qubit, angle) in single.iter().enumerate() {
                    state.rotate_y(qubit, *angle);
                }
                let pairs = (0..n_qubits).flat_map(|i| (i + 1..n_qubits).map(move |j| (i, j)));
                for ((i, j), angle) in pairs.zip(double) {
                    // exp(-i angle Y X / 2), a real excitation of both qubits
                    state.cnot(j, i);
                    state.rotate_y(j, *angle);
                    state.cnot(j, i);
                }
            }
            VQEAnsatz::Adaptive => {
                for (qubit, angles) in parameters.chunks_exact(2).enumerate() {
                    state.rotate_x(qubit, angles[0]);
                    state.rotate_y(qubit, angles[1]);
                }
            }
        }
        state
    }

    /// Lowest energy found, with its parameters
    fn optimize(
        &self,
        mut parameters: Vec<f64>,
        energy: impl Fn(&[f64]) -> f64,
        rng: &mut StdRng,
    ) -> (f64, Vec<f64>) {
        let rate = self.config.learning_rate;
        let mut best = (energy(&parameters), parameters.clone());
        let mut previous = best.0;
        let mut first_moment = vec![0.0; parameters.len()];
        let mut second_moment = vec![0.0; parameters.len()];
        let mut radius = 0.5;

        for iteration in 0..self.config.max_iterations {
            match self.config.optimizer {
                VQEOptimizer::GradientDescent => {
                    let gradient = shifted_gradient(&parameters, &energy);
                    for (p, g) in parameters.iter_mut().zip(gradient) {
                        *p -= rate * g;
                    }
                }
                // Kingma and Ba, 2015, with their decay rates
                VQEOptimizer::Adam => {
                    let gradient = shifted_gradient(&parameters, &energy);
                    let power = iteration as i32 + 1;
                    for (i, g) in gradient.into_iter().enumerate() {
                        first_moment[i] = 0.9 * first_moment[i] + 0.1 * g;
                        second_moment[i] = 0.999 * second_moment[i] + 0.001 * g * g;
                        let mean = first_moment[i] / (1.0 - 0.9f64.powi(power));
                        let square = second_moment[i] / (1.0 - 0.999f64.powi(power));
                        parameters[i] -= rate * mean / (square.sqrt() + 1e-8);
                    }
                }
                // There are no constraints: a linear interpolation around the best point gives
                // the direction, and the radius shrinks where the step does not improve
                VQEOptimizer::COBYLA => {
                    let (base, centre) = &best;
                    let slopes: Vec<f64> = (0..centre.len())
                        .map(|i| {
                            let mut corner = centre.clone();
                            corner[i] += radius;
                            energy(&corner) - base
                        })
                        .collect();
                    let length = squared_norm(slopes.iter().copied()).sqrt();
                    parameters = centre.clone();
                    if length > 0.0 {
                        for (p, slope) in parameters.iter_mut().zip(slopes) {
                            *p -= radius * slope / length;
                        }
                    }
                }
                // Spall, 1998
                VQEOptimizer::SPSA => {
                    let step = iteration as f64 + 1.0;
                    let gain = 10.0 * rate / (step + 10.0).powf(0.602);
                    let width = 0.2 / step.powf(0.101);
                    let signs: Vec<f64> = parameters
                        .iter()
                        .map(|_| if rng.random::<bool>() { 1.0 } else { -1.0 })
                        .collect();
                    let moved = |factor: f64| -> Vec<f64> {
                        parameters
                            .iter()
                            .zip(&signs)
                            .map(|(p, sign)| p + factor * sign)
                            .collect()
                    };
                    let slope = (energy(&moved(width)) - energy(&moved(-width))) / (2.0 * width);
                    for (p, sign) in parameters.iter_mut().zip(&signs) {
                        *p -= gain * slope * sign;
                    }
                }
            }

            let current = energy(&parameters);
            let improved = current < best.0;
            if improved {
                best = (current, parameters.clone());
            }
            let converged = match self.config.optimizer {
                VQEOptimizer::COBYLA => {
                    if !improved {
                        radius /= 2.0;
                    }
                    radius < self.config.tolerance
                }
                // Two steps with equal energy say nothing about a random direction
                VQEOptimizer::SPSA => false,
                _ => iteration > 10 && (previous - current).abs() < self.config.tolerance,
            };
            if converged {
                break;
            }
            previous = current;
        }
        best
    }

    /// Predict cluster assignments: those of the fitted data, and for other data the cluster
    /// with the nearest mean
    pub fn predict(&self, data: ArrayView2<F>) -> Result<Array1<usize>> {
        let clusters = self.clusters.as_ref().ok_or_else(not_fitted)?;
        clusters.predict(to_f64(data)?)
    }

    /// Get ground state energy: the expected scatter within the clusters, as a share of the total
    pub fn ground_state_energy(&self) -> Option<f64> {
        self.ground_state_energy
    }

    /// Get optimal parameters
    pub fn optimal_parameters(&self) -> Option<&Array1<f64>> {
        self.optimal_parameters.as_ref()
    }
}

/// Gradient of the energy by the parameter shift rule, which is exact for angles of rotations
/// (Mitarai et al., Quantum circuit learning, 2018)
fn shifted_gradient(parameters: &[f64], energy: impl Fn(&[f64]) -> f64) -> Vec<f64> {
    (0..parameters.len())
        .map(|i| {
            let mut moved = parameters.to_vec();
            moved[i] = parameters[i] + FRAC_PI_2;
            let above = energy(&moved);
            moved[i] = parameters[i] - FRAC_PI_2;
            (above - energy(&moved)) / 2.0
        })
        .collect()
}

/// Convenience functions for quantum clustering

/// QAOA clustering with default configuration
#[allow(dead_code)]
pub fn qaoa_clustering<F: Float + FromPrimitive + Debug>(
    data: ArrayView2<F>,
    n_clusters: usize,
) -> Result<(Array1<usize>, f64)> {
    let config = QAOAConfig::default();
    let mut qaoa = QAOAClustering::new(n_clusters, config);
    qaoa.fit(data)?;

    let assignments = qaoa.predict(data)?;
    let energy = qaoa.final_energy().unwrap_or(0.0);

    Ok((assignments, energy))
}

/// VQE clustering with default configuration
#[allow(dead_code)]
pub fn vqe_clustering<F: Float + FromPrimitive + Debug>(
    data: ArrayView2<F>,
    n_clusters: usize,
) -> Result<(Array1<usize>, f64)> {
    let config = VQEConfig::default();
    let mut vqe = VQEClustering::new(n_clusters, config);
    vqe.fit(data)?;

    let assignments = vqe.predict(data)?;
    let energy = vqe.ground_state_energy().unwrap_or(0.0);

    Ok((assignments, energy))
}

/// Configuration for quantum annealing clustering
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct QuantumAnnealingConfig {
    /// Initial temperature for annealing
    pub initial_temperature: f64,
    /// Final temperature for annealing
    pub final_temperature: f64,
    /// Number of annealing steps
    pub annealing_steps: usize,
    /// Cooling schedule type
    pub cooling_schedule: CoolingSchedule,
    /// Number of Monte Carlo sweeps per temperature
    pub mc_sweeps: usize,
    /// Random seed for reproducibility
    pub random_seed: Option<u64>,
}

/// Cooling schedule types for quantum annealing
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub enum CoolingSchedule {
    /// Linear cooling schedule
    Linear,
    /// Exponential cooling schedule
    Exponential,
    /// Logarithmic cooling schedule
    Logarithmic,
    /// Custom power law cooling
    PowerLaw(f64),
}

impl Default for QuantumAnnealingConfig {
    fn default() -> Self {
        Self {
            initial_temperature: 10.0,
            final_temperature: 0.01,
            annealing_steps: 1000,
            cooling_schedule: CoolingSchedule::Exponential,
            mc_sweeps: 100,
            random_seed: None,
        }
    }
}

/// Quantum annealing clustering algorithm
///
/// Simulated annealing of the k-means objective. A step moves one point to another cluster, and
/// is accepted also where it costs more: by the temperature, and by an additional tunneling
/// probability. The final state is improved until no single move lowers the cost.
pub struct QuantumAnnealingClustering<F: Float> {
    config: QuantumAnnealingConfig,
    n_clusters: usize,
    best_energy: Option<f64>,
    temperature_schedule: Vec<f64>,
    clusters: Option<Clusters>,
    _phantom: std::marker::PhantomData<F>,
}

/// An assignment of points to clusters that is changed point by point
struct Assignment<'a> {
    data: &'a Array2<f64>,
    labels: Vec<usize>,
    sizes: Vec<usize>,
    sums: Array2<f64>,
}

impl<'a> Assignment<'a> {
    fn new(data: &'a Array2<f64>, labels: Vec<usize>, n_clusters: usize) -> Self {
        let mut sizes = vec![0; n_clusters];
        let mut sums = Array2::zeros((n_clusters, data.ncols()));
        for (row, &label) in data.rows().into_iter().zip(&labels) {
            sizes[label] += 1;
            let mut sum = sums.row_mut(label);
            sum += &row;
        }
        Self {
            data,
            labels,
            sizes,
            sums,
        }
    }

    /// Squared distance of a point from the mean of a cluster
    fn squared_distance(&self, point: usize, cluster: usize) -> f64 {
        let size = self.sizes[cluster] as f64;
        let sum = self.sums.row(cluster);
        squared_norm(
            self.data
                .row(point)
                .iter()
                .zip(sum)
                .map(|(x, s)| x - s / size),
        )
    }

    /// Sum of the squared distances of all points from the means of their clusters
    fn scatter(&self) -> f64 {
        (0..self.labels.len())
            .map(|point| self.squared_distance(point, self.labels[point]))
            .sum()
    }

    /// Change of the scatter if a point moves (Hartigan and Wong, 1979)
    fn change(&self, point: usize, to: usize) -> f64 {
        let from = self.labels[point];
        let (size_from, size_to) = (self.sizes[from] as f64, self.sizes[to] as f64);
        let gain = if self.sizes[from] > 1 {
            size_from / (size_from - 1.0) * self.squared_distance(point, from)
        } else {
            0.0
        };
        let loss = if self.sizes[to] > 0 {
            size_to / (size_to + 1.0) * self.squared_distance(point, to)
        } else {
            0.0
        };
        loss - gain
    }

    fn apply(&mut self, point: usize, to: usize) {
        let from = std::mem::replace(&mut self.labels[point], to);
        self.sizes[from] -= 1;
        self.sizes[to] += 1;
        let row = self.data.row(point);
        let mut sum = self.sums.row_mut(from);
        sum -= &row;
        let mut sum = self.sums.row_mut(to);
        sum += &row;
    }

    /// Moves points as long as that lowers the scatter by more than `tolerance`
    fn descend(&mut self, tolerance: f64) {
        loop {
            let mut moved = false;
            for point in 0..self.labels.len() {
                let best = (0..self.sizes.len())
                    .filter(|&to| to != self.labels[point])
                    .map(|to| (to, self.change(point, to)))
                    .min_by(|a, b| a.1.total_cmp(&b.1));
                if let Some((to, _)) = best.filter(|(_, change)| *change < -tolerance) {
                    self.apply(point, to);
                    moved = true;
                }
            }
            if !moved {
                break;
            }
        }
    }
}

impl<F: Float + FromPrimitive + Debug> QuantumAnnealingClustering<F> {
    /// Create a new quantum annealing clustering instance
    pub fn new(nclusters: usize, config: QuantumAnnealingConfig) -> Self {
        Self {
            config,
            n_clusters: nclusters,
            best_energy: None,
            temperature_schedule: Vec::new(),
            clusters: None,
            _phantom: std::marker::PhantomData,
        }
    }

    /// Fit the quantum annealing clustering model
    pub fn fit(&mut self, data: ArrayView2<F>) -> Result<()> {
        let data = checked_data(data, self.n_clusters)?;
        let (initial, last) = (
            self.config.initial_temperature,
            self.config.final_temperature,
        );
        if !(initial.is_finite() && last.is_finite() && initial > 0.0 && last > 0.0) {
            return Err(ClusteringError::InvalidInput(format!(
                "Temperatures must be positive, got {initial} and {last}"
            )));
        }
        self.create_temperature_schedule();

        let labels = self.anneal(&data);
        self.best_energy = Some(Assignment::new(&data, labels.clone(), self.n_clusters).scatter());
        self.clusters = Some(Clusters::new(
            data,
            Array1::from_vec(labels),
            self.n_clusters,
        ));
        Ok(())
    }

    /// Create temperature schedule for annealing
    fn create_temperature_schedule(&mut self) {
        let initial = self.config.initial_temperature;
        let last = self.config.final_temperature;
        let steps = self.config.annealing_steps;
        self.temperature_schedule = (0..steps)
            .map(|step| {
                let progress = step as f64 / (steps - 1).max(1) as f64;
                let temperature = match self.config.cooling_schedule {
                    CoolingSchedule::Linear => initial * (1.0 - progress) + last * progress,
                    CoolingSchedule::Exponential => initial * (last / initial).powf(progress),
                    CoolingSchedule::Logarithmic => initial / (1.0 + (1.0 + step as f64).ln()),
                    CoolingSchedule::PowerLaw(alpha) => initial * (1.0 - progress).powf(alpha),
                };
                temperature.max(last)
            })
            .collect();
    }

    fn anneal(&self, data: &Array2<f64>) -> Vec<usize> {
        let (n_points, n_clusters) = (data.nrows(), self.n_clusters);
        let mut rng = rng_from(self.config.random_seed);
        let labels = (0..n_points)
            .map(|_| rng.random_range(0..n_clusters))
            .collect();
        let mut current = Assignment::new(data, labels, n_clusters);

        // Temperatures count in units of the mean squared distance from the common mean
        let unit = total_scatter(data) / n_points as f64;
        if n_clusters == 1 || unit == 0.0 {
            return current.labels;
        }

        let mut best = (current.scatter(), current.labels.clone());
        for temperature in &self.temperature_schedule {
            for _ in 0..self.config.mc_sweeps {
                for point in 0..n_points {
                    let other = rng.random_range(0..n_clusters - 1);
                    let to = other + usize::from(other >= current.labels[point]);
                    let change = current.change(point, to) / unit;
                    if rng.random::<f64>() < self.quantum_tunnel_probability(change, *temperature) {
                        current.apply(point, to);
                    }
                }
                // Sums that are only ever updated would collect rounding errors
                current = Assignment::new(data, current.labels, n_clusters);
                let scatter = current.scatter();
                if scatter < best.0 {
                    best = (scatter, current.labels.clone());
                }
            }
        }

        let tolerance = 1e-12 * unit;
        current.descend(tolerance);
        let mut from_best = Assignment::new(data, best.1, n_clusters);
        from_best.descend(tolerance);
        if current.scatter() < from_best.scatter() {
            current.labels
        } else {
            from_best.labels
        }
    }

    /// Calculate quantum tunneling probability
    fn quantum_tunnel_probability(&self, deltae: f64, temperature: f64) -> f64 {
        if deltae <= 0.0 {
            1.0 // Always accept if energy decreases
        } else {
            // Enhanced probability including quantum tunneling effects
            let classical_prob = (-deltae / temperature).exp();
            let quantum_enhancement = 0.1 * (-deltae / (2.0 * temperature)).exp(); // Simplified quantum correction
            (classical_prob + quantum_enhancement).min(1.0)
        }
    }

    /// Predict cluster assignments: those of the fitted data, and for other data the cluster
    /// with the nearest mean
    pub fn predict(&self, data: ArrayView2<F>) -> Result<Array1<usize>> {
        let clusters = self.clusters.as_ref().ok_or_else(not_fitted)?;
        clusters.predict(to_f64(data)?)
    }

    /// Get the best energy found: the sum of the squared distances from the cluster means
    pub fn best_energy(&self) -> Option<f64> {
        self.best_energy
    }

    /// Get the temperature schedule used
    pub fn temperature_schedule(&self) -> &[f64] {
        &self.temperature_schedule
    }
}

/// Quantum annealing clustering with default configuration
#[allow(dead_code)]
pub fn quantum_annealing_clustering<F: Float + FromPrimitive + Debug>(
    data: ArrayView2<F>,
    n_clusters: usize,
) -> Result<(Array1<usize>, f64)> {
    let config = QuantumAnnealingConfig::default();
    let mut annealer = QuantumAnnealingClustering::new(n_clusters, config);
    annealer.fit(data)?;

    let assignments = annealer.predict(data)?;
    let energy = annealer.best_energy().unwrap_or(0.0);

    Ok((assignments, energy))
}

#[cfg(test)]
mod tests {
    use super::*;
    use scirs2_core::ndarray::Array2;

    #[test]
    fn test_qaoa_clustering_creation() {
        let config = QAOAConfig::default();
        let qaoa: QAOAClustering<f64> = QAOAClustering::new(3, config);
        assert_eq!(qaoa.n_clusters, 3);
        assert!(qaoa.clusters.is_none());
    }

    #[test]
    fn test_vqe_clustering_creation() {
        let config = VQEConfig::default();
        let vqe: VQEClustering<f64> = VQEClustering::new(2, config);
        assert_eq!(vqe.n_clusters, 2);
        assert!(vqe.clusters.is_none());
    }

    #[test]
    fn test_qaoa_config_defaults() {
        let config = QAOAConfig::default();
        assert_eq!(config.p_layers, 3);
        assert_eq!(config.max_iterations, 100);
        assert_eq!(config.cost_function, QAOACostFunction::KMeans);
    }

    #[test]
    fn test_vqe_config_defaults() {
        let config = VQEConfig::default();
        assert_eq!(config.ansatz, VQEAnsatz::HardwareEfficient);
        assert_eq!(config.max_iterations, 200);
        assert_eq!(config.optimizer, VQEOptimizer::Adam);
    }

    #[test]
    fn test_small_qaoa_clustering() {
        let data = Array2::from_shape_vec((4, 2), vec![1.0, 1.0, 1.1, 1.1, 5.0, 5.0, 5.1, 5.1])
            .expect("Operation failed");

        let result = qaoa_clustering(data.view(), 2);
        assert!(result.is_ok());

        let (assignments, energy) = result.expect("Operation failed");
        assert_eq!(assignments.len(), 4);
        assert!(energy.is_finite());
    }

    #[test]
    fn test_quantum_annealing_creation() {
        let config = QuantumAnnealingConfig::default();
        let annealer: QuantumAnnealingClustering<f64> = QuantumAnnealingClustering::new(2, config);
        assert_eq!(annealer.n_clusters, 2);
        assert!(annealer.clusters.is_none());
    }

    #[test]
    fn test_quantum_annealing_config_defaults() {
        let config = QuantumAnnealingConfig::default();
        assert_eq!(config.initial_temperature, 10.0);
        assert_eq!(config.final_temperature, 0.01);
        assert_eq!(config.annealing_steps, 1000);
        assert_eq!(config.cooling_schedule, CoolingSchedule::Exponential);
    }

    #[test]
    fn test_cooling_schedules() {
        let linear = CoolingSchedule::Linear;
        let exponential = CoolingSchedule::Exponential;
        let logarithmic = CoolingSchedule::Logarithmic;
        let power_law = CoolingSchedule::PowerLaw(2.0);

        assert_eq!(linear, CoolingSchedule::Linear);
        assert_eq!(exponential, CoolingSchedule::Exponential);
        assert_eq!(logarithmic, CoolingSchedule::Logarithmic);
        assert_eq!(power_law, CoolingSchedule::PowerLaw(2.0));
    }

    #[test]
    fn test_small_quantum_annealing_clustering() {
        let data = Array2::from_shape_vec((4, 2), vec![1.0, 1.0, 1.1, 1.1, 5.0, 5.0, 5.1, 5.1])
            .expect("Operation failed");

        let result = quantum_annealing_clustering(data.view(), 2);
        assert!(result.is_ok());

        let (assignments, energy) = result.expect("Operation failed");
        assert_eq!(assignments.len(), 4);
        assert!(energy.is_finite());
    }

    #[test]
    fn test_quantum_annealing_with_custom_config() {
        let data = Array2::from_shape_vec(
            (6, 2),
            vec![0.0, 0.0, 0.1, 0.1, 0.2, 0.2, 5.0, 5.0, 5.1, 5.1, 5.2, 5.2],
        )
        .expect("Operation failed");

        let config = QuantumAnnealingConfig {
            initial_temperature: 5.0,
            final_temperature: 0.1,
            annealing_steps: 100,
            cooling_schedule: CoolingSchedule::Linear,
            mc_sweeps: 10,
            random_seed: Some(42),
        };

        let mut annealer = QuantumAnnealingClustering::new(2, config);
        let result = annealer.fit(data.view());
        assert!(result.is_ok());

        let assignments = annealer.predict(data.view());
        assert!(assignments.is_ok());
        assert_eq!(assignments.expect("Operation failed").len(), 6);

        assert!(annealer.best_energy().is_some());
        assert_eq!(annealer.temperature_schedule().len(), 100);
    }

    /// Partition as the sorted groups of points, whatever the numbers of the clusters are
    fn groups(labels: &Array1<usize>) -> Vec<Vec<usize>> {
        let mut groups: Vec<Vec<usize>> = (0..=labels.iter().copied().max().unwrap_or(0))
            .map(|k| (0..labels.len()).filter(|&i| labels[i] == k).collect())
            .filter(|group: &Vec<usize>| !group.is_empty())
            .collect();
        groups.sort();
        groups
    }

    /// Groups of 9, 5 and 2 points around (0, 0), (8, 1) and (3, 9)
    fn three_groups() -> Array2<f64> {
        Array2::from_shape_fn((16, 2), |(i, k)| {
            let centre = match i {
                0..=8 => [0.0, 0.0],
                9..=13 => [8.0, 1.0],
                _ => [3.0, 9.0],
            };
            centre[k] + ((i * 7 + k * 5) % 11) as f64 / 10.0 - 0.5
        })
    }

    #[test]
    fn annealing_finds_separated_groups() {
        for cooling_schedule in [
            CoolingSchedule::Linear,
            CoolingSchedule::Exponential,
            CoolingSchedule::Logarithmic,
            CoolingSchedule::PowerLaw(2.0),
        ] {
            for seed in 0..5 {
                // Neither the unit nor the origin of the data may matter
                for (scale, shift) in [(1.0, 0.0), (1e-3, 50.0), (1e4, 0.0)] {
                    let data = three_groups() * scale + shift;
                    let config = QuantumAnnealingConfig {
                        annealing_steps: 50,
                        mc_sweeps: 4,
                        cooling_schedule,
                        random_seed: Some(seed),
                        ..Default::default()
                    };
                    let mut model = QuantumAnnealingClustering::new(3, config);
                    model.fit(data.view()).expect("fit");
                    let labels = model.predict(data.view()).expect("predict");
                    let expected: Vec<Vec<usize>> =
                        vec![(0..9).collect(), (9..14).collect(), vec![14, 15]];
                    assert_eq!(groups(&labels), expected, "{cooling_schedule:?} {seed}");

                    // A point that the model has not seen goes to the nearest group
                    let new = scirs2_core::ndarray::array![[7.0, 2.0]] * scale + shift;
                    assert_eq!(model.predict(new.view()).expect("predict")[0], labels[10]);
                }
            }
        }
    }

    #[test]
    fn annealing_energy_is_the_lowest_scatter() {
        // Points without groups, all assignments tried
        let data = Array2::from_shape_fn((9, 2), |(i, k)| ((i * i * 7 + k * i * 5) % 13) as f64);
        let mut lowest = f64::INFINITY;
        for code in 0..3usize.pow(9) {
            let labels = (0..9).map(|i| code / 3usize.pow(i) % 3).collect();
            lowest = lowest.min(Assignment::new(&data, labels, 3).scatter());
        }
        let config = QuantumAnnealingConfig {
            annealing_steps: 200,
            mc_sweeps: 10,
            random_seed: Some(1),
            ..Default::default()
        };
        let mut model = QuantumAnnealingClustering::new(3, config);
        model.fit(data.view()).expect("fit");
        let energy = model.best_energy().expect("energy");
        assert!((energy - lowest).abs() < 1e-9, "{energy}, lowest {lowest}");
    }

    #[test]
    fn annealing_default_function() {
        let (labels, _) = quantum_annealing_clustering(three_groups().view(), 3).expect("anneal");
        assert_eq!(groups(&labels).len(), 3);
        assert_eq!(groups(&labels)[1], (9..14).collect::<Vec<_>>());
        let (labels, energy) =
            quantum_annealing_clustering(three_groups().view(), 1).expect("one cluster");
        assert!(labels.iter().all(|&label| label == 0));
        assert!((energy - total_scatter(&three_groups())).abs() < 1e-9);
        assert!(quantum_annealing_clustering(three_groups().view(), 0).is_err());
        assert!(quantum_annealing_clustering(three_groups().view(), 17).is_err());
    }

    /// Three pairs of points far from each other
    fn three_pairs() -> Array2<f64> {
        scirs2_core::ndarray::array![
            [0.0, 0.0],
            [9.0, 0.5],
            [0.3, 0.1],
            [4.0, 8.0],
            [9.2, 0.0],
            [4.1, 8.3]
        ]
    }

    #[test]
    fn qaoa_finds_separated_groups() {
        for cost_function in [
            QAOACostFunction::KMeans,
            QAOACostFunction::Modularity,
            QAOACostFunction::MaxCut,
            QAOACostFunction::Weighted,
        ] {
            let config = QAOAConfig {
                cost_function,
                max_iterations: 20,
                n_shots: 20000,
                random_seed: Some(3),
                ..Default::default()
            };
            let mut model = QAOAClustering::new(3, config);
            model.fit(three_pairs().view()).expect("fit");
            let labels = model.predict(three_pairs().view()).expect("predict");
            let expected = vec![vec![0, 2], vec![1, 4], vec![3, 5]];
            assert_eq!(groups(&labels), expected, "{cost_function:?}");
        }
        // 20 points in 2 clusters need 20 qubits
        assert!(qaoa_clustering(Array2::<f64>::eye(20).view(), 2).is_err());
    }

    #[test]
    fn qaoa_lowers_the_expected_cost() {
        let data = three_pairs();
        let encoding = Encoding::new(6, 2).expect("encoding");
        let costs = encoding.costs(&PairCosts::new(&data, QAOACostFunction::KMeans));
        let uniform = costs.iter().sum::<f64>() / costs.len() as f64;
        let config = QAOAConfig {
            random_seed: Some(1),
            ..Default::default()
        };
        let mut model = QAOAClustering::new(2, config);
        model.fit(data.view()).expect("fit");
        assert!(model.final_energy().expect("energy") < uniform);
    }

    #[test]
    fn vqe_finds_separated_groups() {
        let data = Array2::from_shape_vec((4, 2), vec![1.0, 1.0, 5.0, 5.0, 1.1, 1.1, 5.1, 5.1])
            .expect("data");
        for ansatz in [
            VQEAnsatz::HardwareEfficient,
            VQEAnsatz::ClusteringSpecific,
            VQEAnsatz::UCC,
            VQEAnsatz::Adaptive,
        ] {
            for optimizer in [
                VQEOptimizer::GradientDescent,
                VQEOptimizer::Adam,
                VQEOptimizer::COBYLA,
                VQEOptimizer::SPSA,
            ] {
                let config = VQEConfig {
                    ansatz,
                    optimizer,
                    learning_rate: 0.1,
                    random_seed: Some(5),
                    ..Default::default()
                };
                let mut model = VQEClustering::new(2, config);
                model.fit(data.view()).expect("fit");
                let labels = model.predict(data.view()).expect("predict");
                assert_eq!(
                    groups(&labels),
                    vec![vec![0, 2], vec![1, 3]],
                    "{ansatz:?} {optimizer:?}"
                );
                // The worst of random states has a share of about 0.8
                let energy = model.ground_state_energy().expect("energy");
                assert!(energy < 0.4, "{ansatz:?} {optimizer:?}: {energy}");
            }
        }
    }

    #[test]
    fn gates_are_unitary_and_turn_as_defined() {
        let mut state = QuantumState::zero(2);
        state.rotate_x(0, PI / 3.0);
        state.cnot(0, 1);
        // Both qubits are 1 with the probability sin^2(pi/6)
        let p: Vec<f64> = state.probabilities().collect();
        for (found, expected) in p.iter().zip([0.75, 0.0, 0.0, 0.25]) {
            assert!((found - expected).abs() < 1e-12);
        }
        state.rotate_y(1, 0.7);
        state.rotate_z(0, 1.1);
        state.rotate_x(1, -0.4);
        assert!((state.probabilities().sum::<f64>() - 1.0).abs() < 1e-12);

        // The shifted gradient is the derivative
        let model: VQEClustering<f64> = VQEClustering::new(2, VQEConfig::default());
        let costs = [0.3, 0.9, 0.1, 0.5, 0.2, 0.7, 0.8, 0.4];
        let energy = |p: &[f64]| model.state(p, 3).expectation(&costs);
        let parameters: Vec<f64> = (0..36).map(|i| (i * i % 7) as f64 * 0.4).collect();
        for (i, slope) in shifted_gradient(&parameters, energy).iter().enumerate() {
            let mut moved = parameters.clone();
            moved[i] += 1e-5;
            let above = energy(&moved);
            moved[i] -= 2e-5;
            let difference = (above - energy(&moved)) / 2e-5;
            assert!((slope - difference).abs() < 1e-8);
        }
    }
}
