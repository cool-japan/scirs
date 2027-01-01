//! The computations behind [`AdvancedQuantumAnalyzer`](super::AdvancedQuantumAnalyzer)
//!
//! All of them run on the CPU in double precision, without quantum hardware. Where the name says
//! "quantum", the state vector of the circuit is computed.

use crate::error::{StatsError, StatsResult};
use scirs2_core::ndarray::{s, Array1, Array2, Array3, ArrayView1, ArrayView2, Axis};
use scirs2_core::random::{rng, Distribution, Normal, Rng, RngExt};

use super::types::AnnealingSchedule;

fn failed(what: &str, e: impl std::fmt::Display) -> StatsError {
    StatsError::ComputationError(format!("{what}: {e}"))
}

/// Mean, its standard error and the number of values
pub(super) fn mean_and_error(values: impl Iterator<Item = f64> + Clone) -> (f64, f64, usize) {
    let n = values.clone().count();
    let mean = values.clone().sum::<f64>() / n as f64;
    let square = values.map(|v| (v - mean).powi(2)).sum::<f64>();
    let error = (square / (n.max(2) - 1) as f64 / n as f64).sqrt();
    (mean, error, n)
}

/// Columns without their means
fn centered(data: &Array2<f64>) -> Array2<f64> {
    let n = data.nrows().max(1) as f64;
    data - &(data.sum_axis(Axis(0)) / n)
}

/// Sample covariance matrix of the columns
pub(super) fn covariance(data: &Array2<f64>) -> Array2<f64> {
    let x = centered(data);
    x.t().dot(&x) / (data.nrows().max(2) - 1) as f64
}

pub(super) struct Components {
    /// In decreasing order
    pub variances: Array1<f64>,
    /// One component in every column
    pub vectors: Array2<f64>,
    pub ratios: Array1<f64>,
    /// Mean square of the entries of the centered data without the components
    pub residual: f64,
}

/// Principal components by the eigenvalues of the covariance matrix
pub(super) fn principal_components(data: &Array2<f64>, count: usize) -> StatsResult<Components> {
    let (values, vectors) = scirs2_linalg::eigh(&covariance(data).view(), None)
        .map_err(|e| failed("eigenvalues of the covariance matrix", e))?;
    let d = values.len();
    let total: f64 = values.iter().map(|v| v.max(0.0)).sum();
    let variances = Array1::from_shape_fn(count, |i| values[d - 1 - i].max(0.0));
    let vectors = Array2::from_shape_fn((d, count), |(j, i)| vectors[[j, d - 1 - i]]);
    let ratios = variances.mapv(|v| if total > 0.0 { v / total } else { 0.0 });
    let x = centered(data);
    let rest = &x - &x.dot(&vectors).dot(&vectors.t());
    let residual = rest.iter().map(|r| r * r).sum::<f64>() / rest.len().max(1) as f64;
    Ok(Components {
        variances,
        vectors,
        ratios,
        residual,
    })
}

fn distance_squared(a: ArrayView1<f64>, b: ArrayView1<f64>) -> f64 {
    a.iter().zip(b).map(|(a, b)| (a - b) * (a - b)).sum()
}

pub(super) struct Clusters {
    pub labels: Array1<usize>,
    pub centers: Array2<f64>,
    /// Sum of the squared distances to the centers
    pub energy: f64,
}

/// The best of `starts` runs of Lloyd's algorithm from k-means++ centers (Arthur and
/// Vassilvitskii, 2007)
pub(super) fn k_means(data: &Array2<f64>, k: usize, starts: usize) -> StatsResult<Clusters> {
    let (n, d) = data.dim();
    if k == 0 || k > n {
        return Err(StatsError::InvalidArgument(format!(
            "{k} clusters of {n} samples"
        )));
    }
    let mut random = rng();
    let mut best: Option<Clusters> = None;
    for _ in 0..starts.max(1) {
        let mut centers = Array2::zeros((k, d));
        centers
            .row_mut(0)
            .assign(&data.row(random.random_range(0..n)));
        let mut nearest = vec![f64::INFINITY; n];
        for c in 1..k {
            for (i, near) in nearest.iter_mut().enumerate() {
                *near = near.min(distance_squared(data.row(i), centers.row(c - 1)));
            }
            let mut rest = nearest.iter().sum::<f64>() * random.random::<f64>();
            let chosen = nearest.iter().position(|near| {
                rest -= near;
                rest < 0.0
            });
            centers
                .row_mut(c)
                .assign(&data.row(chosen.unwrap_or(n - 1)));
        }
        let mut labels = Array1::from_elem(n, usize::MAX);
        loop {
            let mut changed = false;
            let mut energy = 0.0;
            for i in 0..n {
                let (mut label, mut smallest) = (0, f64::INFINITY);
                for c in 0..k {
                    let distance = distance_squared(data.row(i), centers.row(c));
                    if distance < smallest {
                        (label, smallest) = (c, distance);
                    }
                }
                energy += smallest;
                changed |= labels[i] != label;
                labels[i] = label;
            }
            if !changed {
                if best.as_ref().is_none_or(|b| energy < b.energy) {
                    best = Some(Clusters {
                        labels,
                        centers,
                        energy,
                    });
                }
                break;
            }
            for c in 0..k {
                let members: Vec<usize> = (0..n).filter(|&i| labels[i] == c).collect();
                // An empty cluster keeps its center.
                if !members.is_empty() {
                    let sum = data.select(Axis(0), &members).sum_axis(Axis(0));
                    centers.row_mut(c).assign(&(sum / members.len() as f64));
                }
            }
        }
    }
    best.ok_or_else(|| StatsError::ComputationError("no clustering".to_string()))
}

/// Mean silhouette (Rousseeuw, 1987), and the indices of Caliński and Harabasz (1974) and of
/// Davies and Bouldin (1979); NaN for fewer than two clusters
pub(super) fn cluster_quality(data: &Array2<f64>, clusters: &Clusters) -> (f64, f64, f64) {
    let n = data.nrows();
    let all = clusters.centers.nrows();
    let mut sizes = vec![0usize; all];
    for &label in &clusters.labels {
        sizes[label] += 1;
    }
    let used: Vec<usize> = (0..all).filter(|&c| sizes[c] > 0).collect();
    let k = used.len();
    if k < 2 {
        return (f64::NAN, f64::NAN, f64::NAN);
    }

    let mut silhouette = 0.0;
    for i in 0..n {
        let own = clusters.labels[i];
        if sizes[own] == 1 {
            continue;
        }
        let mut sums = vec![0.0; all];
        for j in 0..n {
            sums[clusters.labels[j]] += distance_squared(data.row(i), data.row(j)).sqrt();
        }
        let inside = sums[own] / (sizes[own] - 1) as f64;
        let outside = used
            .iter()
            .filter(|&&c| c != own)
            .map(|&c| sums[c] / sizes[c] as f64)
            .fold(f64::INFINITY, f64::min);
        let larger = inside.max(outside);
        if larger > 0.0 {
            silhouette += (outside - inside) / larger;
        }
    }

    let mean = data.sum_axis(Axis(0)) / n as f64;
    let between: f64 = used
        .iter()
        .map(|&c| sizes[c] as f64 * distance_squared(clusters.centers.row(c), mean.view()))
        .sum();
    let calinski = (between / (k - 1) as f64) / (clusters.energy / (n - k) as f64);

    let mut spreads = vec![0.0; all];
    for i in 0..n {
        let c = clusters.labels[i];
        spreads[c] += distance_squared(data.row(i), clusters.centers.row(c)).sqrt();
    }
    for &c in &used {
        spreads[c] /= sizes[c] as f64;
    }
    let davies = used
        .iter()
        .map(|&a| {
            used.iter()
                .filter(|&&b| b != a)
                .map(|&b| {
                    let (x, y) = (clusters.centers.row(a), clusters.centers.row(b));
                    (spreads[a] + spreads[b]) / distance_squared(x, y).sqrt()
                })
                .fold(0.0, f64::max)
        })
        .sum::<f64>()
        / k as f64;
    (silhouette / n as f64, calinski, davies)
}

/// State of a circuit of `layers` layers and a last one of rotations `RY` of all qubits, where
/// controlled `Z` gates between neighbours come after every layer but the last
fn circuit_state(qubits: usize, angles: &[f64]) -> Array1<f64> {
    let mut state = Array1::zeros(1 << qubits);
    state[0] = 1.0;
    for (layer, angles) in angles.chunks(qubits).enumerate() {
        if layer > 0 {
            for (index, amplitude) in state.iter_mut().enumerate() {
                if (index & (index >> 1)).count_ones() % 2 == 1 {
                    *amplitude = -*amplitude;
                }
            }
        }
        for (qubit, angle) in angles.iter().enumerate() {
            let (sin, cos) = (0.5 * angle).sin_cos();
            let bit = 1 << qubit;
            for index in (0..state.len()).filter(|index| index & bit == 0) {
                let (a, b) = (state[index], state[index | bit]);
                state[index] = cos * a - sin * b;
                state[index | bit] = sin * a + cos * b;
            }
        }
    }
    state
}

pub(super) struct Eigensolution {
    pub energy: f64,
    pub angles: Vec<f64>,
    pub history: Vec<f64>,
    pub gradient_norm: f64,
}

/// Variational eigensolver for the smallest eigenvalue of a symmetric matrix
///
/// The energy is a sinusoid of each single angle, so that three values give its minimum
/// (Nakanishi, Fujii and Todo, 2020); a sweep does this for all angles.
pub(super) fn variational_eigensolver(
    matrix: &Array2<f64>,
    layers: usize,
    sweeps: usize,
    tolerance: f64,
) -> Eigensolution {
    let d = matrix.nrows();
    let qubits = (d.max(2).next_power_of_two()).trailing_zeros() as usize;
    // States beyond the matrix get an energy above all of its eigenvalues.
    let above = 1.0
        + matrix
            .outer_iter()
            .map(|row| row.iter().map(|v| v.abs()).sum::<f64>())
            .fold(0.0, f64::max);
    let energy = |angles: &[f64]| {
        let state = circuit_state(qubits, angles);
        let (inside, outside) = state.view().split_at(Axis(0), d);
        inside.dot(&matrix.dot(&inside)) + above * outside.dot(&outside)
    };
    let quarter = std::f64::consts::FRAC_PI_2;
    let mut random = rng();
    let mut angles: Vec<f64> = (0..qubits * (layers + 1))
        .map(|_| random.random_range(-quarter..quarter))
        .collect();
    let mut current = energy(&angles);
    let mut history = Vec::new();
    for _ in 0..sweeps {
        let before = current;
        for i in 0..angles.len() {
            let old = angles[i];
            angles[i] = old + quarter;
            let plus = energy(&angles);
            angles[i] = old - quarter;
            let minus = energy(&angles);
            // E(old + t) = mean + a cos t + b sin t
            let (mean, b) = (0.5 * (plus + minus), 0.5 * (plus - minus));
            let a = current - mean;
            angles[i] = old + (-b).atan2(-a);
            current = mean - a.hypot(b);
        }
        // Without the rounding errors of the updates
        current = energy(&angles);
        history.push(current);
        if before - current <= tolerance {
            break;
        }
    }
    let gradient_norm = (0..angles.len())
        .map(|i| {
            let mut shifted = angles.clone();
            shifted[i] += quarter;
            let plus = energy(&shifted);
            shifted[i] -= 2.0 * quarter;
            (0.5 * (plus - energy(&shifted))).powi(2)
        })
        .sum::<f64>()
        .sqrt();
    Eigensolution {
        energy: current,
        angles,
        history,
        gradient_norm,
    }
}

pub(super) struct TensorTrain {
    /// `[left bond, right bond, 2]`
    pub tensors: Vec<Array3<f64>>,
    /// Squared cosine of the angle between the values and the approximation
    pub fidelity: f64,
}

/// Matrix product state of the values, padded with zeros to a power of two, by successive
/// singular value decompositions (Oseledets, 2011)
///
/// Singular values are left out as long as their root of the sum of squares is at most
/// `threshold` times that of the values, and beyond `max_bond`.
pub(super) fn tensor_train(
    values: &[f64],
    max_bond: usize,
    threshold: f64,
) -> StatsResult<TensorTrain> {
    let length = values.len().max(2).next_power_of_two();
    let sites = length.trailing_zeros() as usize;
    let mut padded = values.to_vec();
    padded.resize(length, 0.0);
    let norm = padded.iter().map(|v| v * v).sum::<f64>().sqrt();
    let allowed = (threshold * norm).powi(2) / sites as f64;
    let mut rest = Array2::from_shape_vec((1, length), padded.clone())
        .map_err(|e| failed("tensor train", e))?;
    let mut tensors = Vec::with_capacity(sites);
    for _ in 1..sites {
        let (left, columns) = rest.dim();
        let matrix = rest
            .into_shape_with_order((left * 2, columns / 2))
            .map_err(|e| failed("tensor train", e))?;
        let (u, sigma, vt) = scirs2_linalg::svd(&matrix.view(), false, None)
            .map_err(|e| failed("singular values", e))?;
        let mut bond = sigma.len();
        let mut left_out = 0.0;
        while bond > 1 && left_out + sigma[bond - 1].powi(2) <= allowed {
            left_out += sigma[bond - 1].powi(2);
            bond -= 1;
        }
        let bond = bond.min(max_bond.max(1));
        tensors.push(Array3::from_shape_fn((left, bond, 2), |(a, b, i)| {
            u[[2 * a + i, b]]
        }));
        rest = Array2::from_shape_fn((bond, columns / 2), |(b, j)| sigma[b] * vt[[b, j]]);
    }
    tensors.push(Array3::from_shape_fn((rest.nrows(), 1, 2), |(a, _, i)| {
        rest[[a, i]]
    }));

    let found = expand(&tensors);
    let inner: f64 = found.iter().zip(&padded).map(|(a, b)| a * b).sum();
    let size = found.iter().map(|v| v * v).sum::<f64>().sqrt();
    let fidelity = if norm > 0.0 && size > 0.0 {
        (inner / (norm * size)).powi(2).min(1.0)
    } else {
        1.0
    };
    Ok(TensorTrain { tensors, fidelity })
}

/// All values of a tensor train
pub(super) fn expand(tensors: &[Array3<f64>]) -> Vec<f64> {
    let mut product = Array2::ones((1, 1));
    for tensor in tensors {
        let halves: [Array2<f64>; 2] = [0, 1].map(|i| product.dot(&tensor.slice(s![.., .., i])));
        product = Array2::from_shape_fn((2 * product.nrows(), tensor.dim().1), |(r, c)| {
            halves[r % 2][[r / 2, c]]
        });
    }
    product.iter().copied().collect()
}

/// Temperature after the share `t` of an annealing
fn temperature(schedule: &AnnealingSchedule<f64>, (low, high): (f64, f64), t: f64) -> f64 {
    match schedule {
        AnnealingSchedule::Linear { .. } => high + (low - high) * t,
        AnnealingSchedule::Exponential { decay_rate } => {
            low + (high - low) * (-decay_rate * t).exp()
        }
        AnnealingSchedule::Polynomial { power } => low + (high - low) * (1.0 - t).powf(*power),
        AnnealingSchedule::Custom { schedule_points } => {
            let after = schedule_points.iter().position(|(time, _)| *time >= t);
            match (after, schedule_points.last()) {
                (Some(0), _) => schedule_points[0].1,
                (Some(k), _) => {
                    let ((t0, a), (t1, b)) = (schedule_points[k - 1], schedule_points[k]);
                    a + (b - a) * (t - t0) / (t1 - t0)
                }
                (None, Some((_, last))) => *last,
                (None, None) => low,
            }
        }
    }
}

/// Simulated annealing (Kirkpatrick, Gelatt and Vecchi, 1983) with normally distributed steps
///
/// The steps of a coordinate become longer after an accepted step and shorter after a refused
/// one, so that about half of them are accepted. Returns the best state that was seen.
pub(super) fn simulated_annealing(
    objective: impl Fn(&Array1<f64>) -> f64,
    start: Array1<f64>,
    sweeps: usize,
    schedule: &AnnealingSchedule<f64>,
    range: (f64, f64),
) -> StatsResult<Array1<f64>> {
    let normal = Normal::new(0.0, 1.0).map_err(|e| failed("normal distribution", e))?;
    let mut random = rng();
    let mut steps = vec![1.0f64; start.len()];
    let mut state = start;
    let mut energy = objective(&state);
    let (mut best, mut best_energy) = (state.clone(), energy);
    for sweep in 0..sweeps {
        let t = sweep as f64 / (sweeps.max(2) - 1) as f64;
        let temperature = temperature(schedule, range, t);
        for i in 0..state.len() {
            let old = state[i];
            state[i] += steps[i] * normal.sample(&mut random);
            let new_energy = objective(&state);
            let change = new_energy - energy;
            if change <= 0.0 || random.random::<f64>() < (-change / temperature).exp() {
                energy = new_energy;
                steps[i] *= 1.5;
                if energy < best_energy {
                    best_energy = energy;
                    best.assign(&state);
                }
            } else {
                state[i] = old;
                steps[i] /= 1.5;
            }
        }
    }
    Ok(best)
}

pub(super) struct Factors {
    /// Means of the latent variables `[sample, factor]`
    pub latent: Array2<f64>,
    /// Means and variances of the loadings `[factor, feature]`
    pub means: Array2<f64>,
    pub variances: Array2<f64>,
    /// The evidence lower bound after every iteration
    pub bounds: Vec<f64>,
    pub noise: f64,
    pub converged: bool,
}

/// Mean-field variational inference for `x = m + Wᵀ z + ε` with standard normal `z` and entries
/// of `W`, and `ε ~ N(0, σ²)` (the model of Bishop, 1999, with a fixed prior of the loadings)
///
/// `m` is the mean of the samples, and `σ²` maximizes the bound. Every update maximizes the
/// bound over some of the unknowns, so that it never falls.
pub(super) fn variational_factors(
    data: &Array2<f64>,
    factors: usize,
    iterations: usize,
    tolerance: f64,
) -> StatsResult<Factors> {
    let x = centered(data);
    let (n, d) = x.dim();
    let size = (n * d) as f64;
    let total: f64 = x.iter().map(|v| v * v).sum();
    if factors == 0 || total.is_nan() || total <= 0.0 {
        return Err(StatsError::InvalidArgument(
            "Variational inference needs a latent variable, and data that are not constant"
                .to_string(),
        ));
    }
    // Keeps the bound finite when the factors explain everything
    let smallest_noise = 1e-10 * total / size;
    let normal = Normal::new(0.0, 1.0).map_err(|e| failed("normal distribution", e))?;
    let mut random = rng();
    let scale = (total / size).sqrt();
    let mut means = Array2::from_shape_fn((factors, d), |_| scale * normal.sample(&mut random));
    let mut variances = Array2::<f64>::zeros((factors, d));
    let mut latent = Array2::zeros((n, factors));
    let mut noise = total / size;
    let mut bounds: Vec<f64> = Vec::new();
    let mut converged = false;
    while bounds.len() < iterations && !converged {
        let squares = |means: &Array2<f64>, variances: &Array2<f64>| {
            means.dot(&means.t()) + Array2::from_diag(&variances.sum_axis(Axis(1)))
        };
        // q(z): the inverse of I + E[W Wᵀ] / σ²
        let precision = squares(&means, &variances) / noise + Array2::<f64>::eye(factors);
        let (values, vectors) = scirs2_linalg::eigh(&precision.view(), None)
            .map_err(|e| failed("posterior of the latent variables", e))?;
        let covariance = (&vectors / &values).dot(&vectors.t());
        let log_det: f64 = -values.iter().map(|v| v.ln()).sum::<f64>();
        latent = x.dot(&means.t()).dot(&covariance) / noise;
        let moments = latent.t().dot(&latent) + &covariance * n as f64;

        // q(W), one factor after the other
        let projected = latent.t().dot(&x);
        for l in 0..factors {
            let variance = 1.0 / (1.0 + moments[[l, l]] / noise);
            let others = moments.row(l).dot(&means) - &means.row(l) * moments[[l, l]];
            let mean = (&projected.row(l) - &others) * (variance / noise);
            means.row_mut(l).assign(&mean);
            variances.row_mut(l).fill(variance);
        }

        let error = total - 2.0 * (&means * &projected).sum()
            + (&moments * &squares(&means, &variances)).sum();
        noise = (error / size).max(smallest_noise);
        let of_latent = moments.diag().sum() - (n * factors) as f64 - n as f64 * log_det;
        let of_loadings: f64 = means
            .iter()
            .zip(&variances)
            .map(|(m, v)| v + m * m - 1.0 - v.ln())
            .sum();
        let bound = -0.5
            * (size * (std::f64::consts::TAU * noise).ln()
                + error / noise
                + of_latent
                + of_loadings);
        converged = bounds
            .last()
            .is_some_and(|last| bound - last <= tolerance * (1.0 + bound.abs()));
        bounds.push(bound);
    }
    Ok(Factors {
        latent,
        means,
        variances,
        bounds,
        noise,
        converged,
    })
}

/// Mean over the features of `⟨Z⟩` after the rotation `RY(x θ + φ)` of one qubit for each
/// feature, which is `cos(x θ + φ)`; the parameters are all `θ`, then all `φ`
pub(super) fn rotation_model(sample: ArrayView1<f64>, params: &[f64]) -> f64 {
    let (slopes, phases) = params.split_at(sample.len());
    let sum: f64 = sample
        .iter()
        .zip(slopes)
        .zip(phases)
        .map(|((x, slope), phase)| (x * slope + phase).cos())
        .sum();
    sum / sample.len() as f64
}

/// Minimize the mean of `(rotation_model - label)²` by Adam (Kingma and Ba, 2015)
pub(super) fn train_rotation_model(
    data: ArrayView2<f64>,
    labels: ArrayView1<f64>,
    params: &mut [f64],
    steps: usize,
    rate: f64,
) {
    let (n, d) = data.dim();
    let (mut first, mut second) = (vec![0.0; 2 * d], vec![0.0; 2 * d]);
    for step in 1..=steps {
        let mut gradient = vec![0.0; 2 * d];
        for (sample, label) in data.outer_iter().zip(labels) {
            let error = rotation_model(sample, params) - label;
            for (j, x) in sample.iter().enumerate() {
                let slope = -(x * params[j] + params[d + j]).sin() / d as f64;
                let part = 2.0 * error * slope / n as f64;
                gradient[j] += part * x;
                gradient[d + j] += part;
            }
        }
        for i in 0..2 * d {
            first[i] = 0.9 * first[i] + 0.1 * gradient[i];
            second[i] = 0.999 * second[i] + 0.001 * gradient[i] * gradient[i];
            let mean = first[i] / (1.0 - 0.9f64.powi(step as i32));
            let square = second[i] / (1.0 - 0.999f64.powi(step as i32));
            params[i] -= rate * mean / (square.sqrt() + 1e-8);
        }
    }
}

/// Entropy of entanglement, in nats, of the state `Σ x_ij |i⟩|j⟩ / |x|` whose second part is the
/// qubit for the two columns
pub(super) fn entanglement_entropy(a: ArrayView1<f64>, b: ArrayView1<f64>) -> f64 {
    let (aa, bb, ab) = (a.dot(&a), b.dot(&b), a.dot(&b));
    let total = aa + bb;
    if total == 0.0 {
        return 0.0;
    }
    // Eigenvalues of the reduced density matrix
    let half = 0.5 * ((aa - bb).hypot(2.0 * ab) / total).min(1.0);
    [0.5 + half, 0.5 - half]
        .iter()
        .filter(|p| **p > 0.0)
        .map(|p| -p * p.ln())
        .sum()
}

#[cfg(test)]
mod tests {
    use super::super::*;
    use super::*;
    use crate::error::StatsError;
    use scirs2_core::ndarray::array;

    /// Three groups of four samples; the references for these data are from NumPy and SciPy
    fn groups() -> Array2<f64> {
        Array2::from_shape_fn((12, 4), |(i, j)| {
            let shift = (i % 3) as f64 * [4.0, 0.0, 3.0, 0.0][j];
            let trend = if j == 1 { 0.3 * i as f64 } else { 0.0 };
            ((3 * i + 5 * j) as f64).sin() + shift + trend
        })
    }

    fn close(found: f64, wanted: f64, tolerance: f64) {
        assert!((found - wanted).abs() <= tolerance, "{found} {wanted}");
    }

    fn analyzer() -> AdvancedQuantumAnalyzer<f64> {
        AdvancedQuantumAnalyzer::new(QuantumConfig::default())
    }

    #[test]
    fn analysis_of_known_data() {
        let data = groups();
        let mut config = QuantumConfig::default();
        config.qpca_config.num_components = 2;
        let mut analyzer = AdvancedQuantumAnalyzer::new(config);
        let found = analyzer.analyze_quantum(&data.view()).expect("analysis");
        assert!(found.qsvm_results.is_none() && found.qnn_results.is_none());

        let mean = found.qae_results.expect("mean");
        close(mean.amplitude, 0.31439797241623935, 1e-13);
        close(mean.accuracy, 0.07723442516869533, 1e-13);
        assert_eq!(mean.oracle_calls, 48);

        let pca = found.qpca_results.expect("components");
        close(pca.eigenvalues[0], 18.390971205540595, 1e-11);
        close(pca.eigenvalues[1], 2.578958563992528, 1e-11);
        close(pca.explained_variance_ratio[0], 0.842597923133849, 1e-13);
        close(pca.explained_variance_ratio[1], 0.118157171015183, 1e-13);
        close(pca.reconstruction_error, 0.1962994213636424, 1e-12);
        let image = covariance(&data).dot(&pca.eigenvectors) - &pca.eigenvectors * &pca.eigenvalues;
        assert!(image.iter().all(|e| e.abs() < 1e-11));

        let clusters = found.qclustering_results.expect("clusters");
        for i in 0..12 {
            assert_eq!(clusters.cluster_labels[i], clusters.cluster_labels[i % 3]);
        }
        close(clusters.final_energy, 39.76782654095252, 1e-11);
        let quality = clusters.quality_metrics;
        close(quality.silhouette_score, 0.47845540910339857, 1e-12);
        close(quality.calinski_harabasz_index, 22.66799716207368, 1e-11);
        close(quality.davies_bouldin_index, 0.6815581681365792, 1e-12);

        let smallest = found.vqe_results.expect("eigenvalue");
        close(smallest.min_eigenvalue, 0.152147611553272, 1e-3);
        assert!(smallest.min_eigenvalue >= 0.152147611553272 - 1e-12);
        assert_eq!(smallest.iterations, smallest.convergence_history.len());

        let train = found.tensor_results.expect("tensors");
        close(train.reconstruction_fidelity, 1.0, 1e-12);
        let values = expand(&train.compressed_tensors);
        assert!(values.iter().zip(&data).all(|(a, b)| (a - b).abs() < 1e-11));
        assert!(values[48..].iter().all(|v| v.abs() < 1e-11));
    }

    #[test]
    fn the_eigensolver_is_variational() {
        // Three features: the fourth state of two qubits does not belong to the matrix.
        let matrix = array![[2.0, -1.0, 0.5], [-1.0, 1.0, 0.3], [0.5, 0.3, -0.7]];
        let (values, _) = scirs2_linalg::eigh(&matrix.view(), None).expect("eigenvalues");
        let mut best = f64::INFINITY;
        for _ in 0..8 {
            let found = variational_eigensolver(&matrix, 3, 2000, 1e-15);
            assert!(found.energy >= values[0] - 1e-12);
            assert!(found.history.windows(2).all(|w| w[1] <= w[0] + 1e-12));
            assert!(found.gradient_norm < 1e-3, "{}", found.gradient_norm);
            best = best.min(found.energy);
        }
        close(best, values[0], 1e-8);
    }

    #[test]
    fn tensor_trains_compress_what_has_structure() {
        // The bond dimension of an exponential is 1, and that of a sine 2.
        for (bond, f) in [
            (1, (|i| (-0.1 * i).exp()) as fn(f64) -> f64),
            (2, |i| (0.3 * i).sin()),
        ] {
            let values: Vec<f64> = (0..64).map(|i| f(f64::from(i))).collect();
            let train = tensor_train(&values, 50, 1e-10).expect("train");
            assert_eq!(train.tensors.len(), 6);
            assert!(train.tensors[..5].iter().all(|t| t.dim().1 == bond));
            let found = expand(&train.tensors);
            assert!(found
                .iter()
                .zip(&values)
                .all(|(a, b)| (a - b).abs() < 1e-10));
        }
        let values: Vec<f64> = (0..64).map(|i| f64::from(i * i % 17)).collect();
        let train = tensor_train(&values, 2, 0.0).expect("train");
        assert!(train.fidelity < 0.999 && train.fidelity > 0.3);
    }

    #[test]
    fn annealing_finds_the_global_minimum() {
        // Rastrigin's function has a local minimum near every point of integers.
        let objective = |x: &ArrayView1<f64>| {
            x.iter()
                .map(|x| x * x + 10.0 * (1.0 - (std::f64::consts::TAU * x).cos()))
                .sum::<f64>()
        };
        let start = array![3.0, -4.0];
        for schedule in [
            AnnealingSchedule::Linear { duration: 1.0 },
            AnnealingSchedule::Exponential { decay_rate: 8.0 },
            AnnealingSchedule::Polynomial { power: 3.0 },
            AnnealingSchedule::Custom {
                schedule_points: vec![(0.0, 20.0), (0.5, 2.0), (1.0, 0.01)],
            },
        ] {
            let mut config = QuantumConfig::default();
            config.qclustering_config.annealing_config.num_runs = 20000;
            config
                .qclustering_config
                .annealing_config
                .annealing_schedule = schedule;
            let mut analyzer = AdvancedQuantumAnalyzer::new(config.clone());
            let found = analyzer
                .quantum_annealing(&objective, &start.view())
                .expect("state");
            assert!(objective(&found.view()) < 0.1, "{found}");

            config
                .qclustering_config
                .annealing_config
                .use_simulated_fallback = false;
            analyzer.update_config(config);
            assert!(analyzer
                .quantum_annealing(&objective, &start.view())
                .is_err());
        }
    }

    #[test]
    fn the_evidence_bound_is_one() {
        // log ∫ N(w; 0, 1) Π N(x_i; 0, w² + σ²) dw by scipy.integrate.quad, and its largest
        // value for any σ² below -5.97
        let data = array![[-1.5], [-0.2], [0.4], [1.3]];
        for _ in 0..5 {
            let found = variational_factors(&data, 1, 5000, 1e-13).expect("factors");
            assert!(found.converged);
            assert!(found.bounds.windows(2).all(|w| w[1] >= w[0] - 1e-9));
            let last = found.bounds[found.bounds.len() - 1];
            assert!(last < -5.97 && last > -6.5, "{last}");
        }
    }

    #[test]
    fn variational_inference_finds_the_latent_plane() {
        // Two latent variables, five features, and noise with the standard deviation 0.1
        let normal = Normal::new(0.0, 1.0).expect("normal");
        let mut random = rng();
        let z = Array2::from_shape_fn((300, 2), |_| normal.sample(&mut random));
        let w = array![[1.0, 0.5, -1.0, 0.0, 2.0], [0.0, 1.0, 1.0, -1.5, 0.3]];
        let noise = Array2::from_shape_fn((300, 5), |_| 0.1 * normal.sample(&mut random));
        let data = z.dot(&w) + noise + 7.0;
        let found = variational_factors(&data, 2, 5000, 1e-10).expect("factors");
        assert!(
            found.noise > 0.0085 && found.noise < 0.0115,
            "{}",
            found.noise
        );
        let rest = centered(&data) - found.latent.dot(&found.means);
        let error = rest.iter().map(|r| r * r).sum::<f64>() / rest.len() as f64;
        assert!(error < 0.0115, "{error}");

        let result = analyzer()
            .quantum_variational_inference(&data.view(), 2)
            .expect("inference");
        assert_eq!(result.latent_variables.dim(), (300, 2));
        assert!(result.converged && result.num_iterations < 1000);
        assert!(analyzer()
            .quantum_variational_inference(&Array2::ones((4, 2)).view(), 1)
            .is_err());
    }

    #[test]
    fn ensembles_learn_and_report_their_accuracy() {
        let data = Array2::from_shape_fn((60, 2), |(i, j)| {
            let x = ((7 * i + 3 * j) as f64).sin();
            x + if j == 0 && i % 2 == 0 { 2.5 } else { 0.0 }
        });
        let labels = Array1::from_shape_fn(60, |i| (i % 2) as f64);
        let found = analyzer()
            .quantum_ensemble_learning(&data.view(), &labels.view(), 4)
            .expect("ensemble");
        assert!(found.ensemble_accuracy > 0.9, "{}", found.ensemble_accuracy);
        let right = found.predictions.iter().zip(&labels);
        let right = right.filter(|(p, l)| (**p > 0.5) == (**l > 0.5)).count();
        close(found.ensemble_accuracy, right as f64 / 60.0, 1e-15);
        close(found.model_weights.sum(), 1.0, 1e-14);
        assert!((0.0..=1.0).contains(&found.quantum_diversity));

        // One model has nothing to differ from, and labels that no model can learn are reported.
        let same = Array2::ones((60, 2));
        let found = analyzer()
            .quantum_ensemble_learning(&same.view(), &labels.view(), 1)
            .expect("ensemble");
        close(found.ensemble_accuracy, 0.5, 1e-15);
        assert_eq!(
            (found.quantum_diversity, found.uncertainties[0]),
            (0.0, 0.0)
        );
        let wrong = labels.mapv(|l| 2.0 * l);
        assert!(analyzer()
            .quantum_ensemble_learning(&data.view(), &wrong.view(), 2)
            .is_err());
    }

    #[test]
    fn entropies_and_kernels() {
        let found = analyzer()
            .quantum_entanglement_correlation(&groups().view())
            .expect("entropies");
        close(found[[0, 1]], 0.24570677146984704, 1e-13);
        close(found[[3, 2]], 0.19884772775197013, 1e-13);
        assert_eq!(found[[2, 2]], 0.0);
        let orthogonal = array![[1.0, 1.0], [1.0, -1.0]];
        let found = analyzer()
            .quantum_entanglement_correlation(&orthogonal.view())
            .expect("entropies");
        close(found[[0, 1]], std::f64::consts::LN_2, 1e-15);

        let (x, y) = (array![1.0, 2.0, -1.0], array![0.5, 1.0, 2.0]);
        for (kind, wanted) in [
            (QuantumKernelType::FidelityKernel, 0.007936507936507936),
            (QuantumKernelType::SwapTestKernel, 0.503968253968254),
            (QuantumKernelType::ProjectedKernel, 3.535750085040998e-5),
            (QuantumKernelType::QuantumFeatureKernel, 1.1813604128656459),
        ] {
            let found = analyzer().quantum_kernel(&x.view(), &y.view(), kind);
            close(found.expect("kernel"), wanted, 1e-13);
        }
    }

    #[test]
    fn what_needs_hardware_is_an_error() {
        let data = groups();
        let refused = |e: StatsError| matches!(e, StatsError::NotImplementedError(_));
        assert!(analyzer()
            .quantum_teleportation_transfer(&data.view(), QuantumFeatureEncoding::AngleEncoding)
            .is_err_and(refused));
        assert!(analyzer()
            .quantum_error_correction(&data.row(0), &data.row(1))
            .is_err_and(refused));
        let mut config = QuantumConfig::default();
        config.qclustering_config.algorithm = QuantumClusteringAlgorithm::QuantumSpectral;
        assert!(AdvancedQuantumAnalyzer::new(config.clone())
            .analyze_quantum(&data.view())
            .is_err_and(refused));
        config.num_qubits = 1;
        assert!(AdvancedQuantumAnalyzer::new(config)
            .analyze_quantum(&data.view())
            .is_err());
    }
}
