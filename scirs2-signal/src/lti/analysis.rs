// System analysis functions for LTI systems
//
// This module provides comprehensive analysis capabilities for Linear Time-Invariant systems:
// - Frequency response analysis (Bode plots)
// - Controllability and observability analysis
// - Lyapunov Gramians computation
// - Kalman decomposition for minimal realizations
// - System equivalence checking
// - Matrix utilities for system analysis

use super::systems::LtiSystem;
use crate::error::{SignalError, SignalResult};
use crate::lti::systems::StateSpace;
use crate::lti::TransferFunction;
use crate::state_space_kernel::{kalman_parts, reachable};
use scirs2_core::ndarray::{concatenate, Array2, Axis};
use std::f64::consts::PI;

#[allow(unused_imports)]
/// Calculate the Bode plot data (magnitude and phase) for an LTI system
///
/// Computes the frequency response at specified frequencies and converts
/// to magnitude (in dB) and phase (in degrees) format for Bode plot visualization.
///
/// # Arguments
///
/// * `system` - The LTI system to analyze
/// * `w` - Optional frequency points at which to evaluate the response.
///   If None, generates logarithmically spaced frequencies from 0.01 to 100 rad/s
///
/// # Returns
///
/// A tuple containing (frequencies, magnitude in dB, phase in degrees)
///
/// # Examples
///
/// ```rust
/// use scirs2_signal::lti::{systems::TransferFunction, analysis::bode};
///
/// let tf = TransferFunction::new(vec![1.0], vec![1.0, 1.0], None).expect("Operation failed");
/// let freqs = vec![0.1, 1.0, 10.0];
/// let (w, mag, phase) = bode(&tf, Some(&freqs)).expect("Operation failed");
/// ```
#[allow(dead_code)]
pub fn bode<T: LtiSystem>(
    system: &T,
    w: Option<&[f64]>,
) -> SignalResult<(Vec<f64>, Vec<f64>, Vec<f64>)> {
    // Default frequencies if none provided
    let frequencies = match w {
        Some(freq) => freq.to_vec(),
        None => {
            // Generate logarithmically spaced frequencies between 0.01 and 100 rad/s
            let n = 100;
            let mut w_out = Vec::with_capacity(n);

            let w_min = 0.01;
            let w_max = 100.0;
            let log_step = f64::powf(w_max / w_min, 1.0 / (n - 1) as f64);

            let mut w_val = w_min;
            for _ in 0..n {
                w_out.push(w_val);
                w_val *= log_step;
            }

            w_out
        }
    };

    // Calculate frequency response
    let resp = system.frequency_response(&frequencies)?;

    // Convert to magnitude (dB) and phase (degrees)
    let mut mag = Vec::with_capacity(resp.len());
    let mut phase = Vec::with_capacity(resp.len());

    for &val in &resp {
        // Magnitude in dB: 20 * log10(|H(jw)|)
        let mag_db = 20.0 * val.norm().log10();
        mag.push(mag_db);

        // Phase in degrees: arg(H(jw)) * 180/pi
        let phase_deg = val.arg() * 180.0 / PI;
        phase.push(phase_deg);
    }

    Ok((frequencies, mag, phase))
}

/// Analysis result for system controllability
///
/// Contains comprehensive information about the controllability properties
/// of a state-space system, including the controllability matrix and subspace dimensions.
#[derive(Debug, Clone)]
pub struct ControllabilityAnalysis {
    /// Whether the system is completely controllable
    pub is_controllable: bool,
    /// Rank of the controllability matrix
    pub controllability_rank: usize,
    /// Total number of states in the system
    pub state_dimension: usize,
    /// The full controllability matrix [B AB A²B ... A^(n-1)B]
    pub controllability_matrix: Vec<Vec<f64>>,
    /// Dimension of the controllable subspace
    pub controllable_subspace_dim: usize,
}

/// Analysis result for system observability
///
/// Contains comprehensive information about the observability properties
/// of a state-space system, including the observability matrix and subspace dimensions.
#[derive(Debug, Clone)]
pub struct ObservabilityAnalysis {
    /// Whether the system is completely observable
    pub is_observable: bool,
    /// Rank of the observability matrix
    pub observability_rank: usize,
    /// Total number of states in the system
    pub state_dimension: usize,
    /// The full observability matrix [C; CA; CA²; ...; CA^(n-1)]
    pub observability_matrix: Vec<Vec<f64>>,
    /// Dimension of the observable subspace
    pub observable_subspace_dim: usize,
}

/// Combined controllability and observability analysis result
///
/// Provides a complete picture of the system's structural properties,
/// including whether it's minimal and the Kalman canonical structure.
#[derive(Debug, Clone)]
pub struct ControlObservabilityAnalysis {
    /// Controllability analysis results
    pub controllability: ControllabilityAnalysis,
    /// Observability analysis results
    pub observability: ObservabilityAnalysis,
    /// Whether the system is minimal (both controllable and observable)
    pub is_minimal: bool,
    /// Kalman canonical decomposition structure
    pub kalman_structure: KalmanStructure,
}

/// Kalman canonical structure showing subspace dimensions
///
/// Decomposes the state space into four subspaces according
/// to controllability and observability properties.
#[derive(Debug, Clone)]
pub struct KalmanStructure {
    /// Controllable and observable subspace dimension
    pub co_dimension: usize,
    /// Controllable but not observable subspace dimension
    pub c_no_dimension: usize,
    /// Not controllable but observable subspace dimension
    pub nc_o_dimension: usize,
    /// Neither controllable nor observable subspace dimension
    pub nc_no_dimension: usize,
}

/// Enhanced Kalman decomposition with transformation matrices
///
/// Provides complete Kalman decomposition including orthogonal basis vectors
/// for each subspace and the transformation matrix to canonical form.
#[derive(Debug, Clone)]
pub struct KalmanDecomposition {
    /// Controllable and observable subspace dimension
    pub co_dimension: usize,
    /// Controllable but not observable subspace dimension
    pub c_no_dimension: usize,
    /// Not controllable but observable subspace dimension
    pub nc_o_dimension: usize,
    /// Neither controllable nor observable subspace dimension
    pub nc_no_dimension: usize,
    /// Transformation matrix to Kalman canonical form
    pub transformation_matrix: Vec<Vec<f64>>,
    /// Basis vectors for controllable and observable subspace
    pub co_basis: Vec<Vec<f64>>,
    /// Basis vectors for controllable but not observable subspace
    pub c_no_basis: Vec<Vec<f64>>,
    /// Basis vectors for not controllable but observable subspace
    pub nc_o_basis: Vec<Vec<f64>>,
    /// Basis vectors for neither controllable nor observable subspace
    pub nc_no_basis: Vec<Vec<f64>>,
}

/// Analyze controllability of a state-space system
///
/// A system is controllable if the controllability matrix [B AB A²B ... A^(n-1)B]
/// has full row rank, where n is the number of states. This means all states
/// can be reached from any initial state using appropriate control inputs.
///
/// # Arguments
///
/// * `ss` - State-space system to analyze
///
/// # Returns
///
/// Controllability analysis result containing rank information and controllability matrix
///
/// # Examples
///
/// ```rust
/// use scirs2_signal::lti::{systems::StateSpace, analysis::analyze_controllability};
///
/// let ss = StateSpace::new(
///     vec![-1.0], vec![1.0], vec![1.0], vec![0.0], None
/// ).expect("Operation failed");
/// let analysis = analyze_controllability(&ss).expect("Operation failed");
/// assert!(analysis.is_controllable);
/// ```
#[allow(dead_code)]
pub fn analyze_controllability(ss: &StateSpace) -> SignalResult<ControllabilityAnalysis> {
    let n = ss.n_states; // Number of states
    if n == 0 {
        return Err(SignalError::ValueError("Empty state matrix".to_string()));
    }

    let m = ss.n_inputs; // Number of inputs
    if m == 0 {
        return Err(SignalError::ValueError("Empty input matrix".to_string()));
    }

    // Build controllability matrix: [B AB A²B ... A^(n-1)B]
    // Convert flattened matrices to 2D format for easier manipulation
    let a_matrix = flatten_to_2d(&ss.a, n, n)?;
    let b_matrix = flatten_to_2d(&ss.b, n, m)?;

    // Initialize controllability matrix with the right dimensions: n x (n*m)
    let mut controllability_matrix = vec![vec![0.0; n * m]; n];
    let mut current_ab = b_matrix.clone();

    // Add B columns to controllability matrix
    for row_idx in 0..n {
        for col_idx in 0..m {
            controllability_matrix[row_idx][col_idx] = current_ab[row_idx][col_idx];
        }
    }

    // Add AB, A²B, ..., A^(n-1)B columns
    for block in 1..n {
        current_ab = matrix_multiply(&a_matrix, &current_ab)?;

        for row_idx in 0..n {
            for col_idx in 0..m {
                let matrix_col_idx = block * m + col_idx;
                controllability_matrix[row_idx][matrix_col_idx] = current_ab[row_idx][col_idx];
            }
        }
    }

    // Calculate rank of controllability matrix
    // (not from the matrix itself, whose powers of A lose the small directions)
    let rank = reachable(
        &matrix_of(&ss.a, n, n)?,
        &matrix_of(&ss.b, n, m)?,
        RANK_TOLERANCE,
    )?
    .ncols();
    let is_controllable = rank == n;

    Ok(ControllabilityAnalysis {
        is_controllable,
        controllability_rank: rank,
        state_dimension: n,
        controllability_matrix: controllability_matrix.clone(),
        controllable_subspace_dim: rank,
    })
}

/// Analyze observability of a state-space system
///
/// A system is observable if the observability matrix [C; CA; CA²; ...; CA^(n-1)]
/// has full column rank, where n is the number of states. This means the internal
/// states can be determined from the output measurements.
///
/// # Arguments
///
/// * `ss` - State-space system to analyze
///
/// # Returns
///
/// Observability analysis result containing rank information and observability matrix
///
/// # Examples
///
/// ```rust
/// use scirs2_signal::lti::{systems::StateSpace, analysis::analyze_observability};
///
/// let ss = StateSpace::new(
///     vec![-1.0], vec![1.0], vec![1.0], vec![0.0], None
/// ).expect("Operation failed");
/// let analysis = analyze_observability(&ss).expect("Operation failed");
/// assert!(analysis.is_observable);
/// ```
#[allow(dead_code)]
pub fn analyze_observability(ss: &StateSpace) -> SignalResult<ObservabilityAnalysis> {
    let n = ss.n_states; // Number of states
    if n == 0 {
        return Err(SignalError::ValueError("Empty state matrix".to_string()));
    }

    let p = ss.n_outputs; // Number of outputs
    if p == 0 {
        return Err(SignalError::ValueError("Empty output matrix".to_string()));
    }

    // Build observability matrix: [C; CA; CA²; ...; CA^(n-1)]
    // Convert flattened matrices to 2D format for easier manipulation
    let a_matrix = flatten_to_2d(&ss.a, n, n)?;
    let c_matrix = flatten_to_2d(&ss.c, p, n)?;

    // Initialize observability matrix with the right dimensions: (n*p) x n
    let mut observability_matrix = vec![vec![0.0; n]; n * p];
    let mut current_ca = c_matrix.clone();

    // Add C rows to observability matrix
    for row_idx in 0..p {
        for col_idx in 0..n {
            observability_matrix[row_idx][col_idx] = current_ca[row_idx][col_idx];
        }
    }

    // Add CA, CA², ..., CA^(n-1) rows
    for block in 1..n {
        current_ca = matrix_multiply(&current_ca, &a_matrix)?;

        for (row_idx, row) in current_ca.iter().enumerate().take(p) {
            let matrix_row_idx = block * p + row_idx;
            observability_matrix[matrix_row_idx][..n].copy_from_slice(&row[..n]);
        }
    }

    // Calculate rank of observability matrix
    // (not from the matrix itself, whose powers of A lose the small directions)
    let rank = reachable(
        &matrix_of(&ss.a, n, n)?.t().to_owned(),
        &matrix_of(&ss.c, p, n)?.t().to_owned(),
        RANK_TOLERANCE,
    )?
    .ncols();
    let is_observable = rank == n;

    Ok(ObservabilityAnalysis {
        is_observable,
        observability_rank: rank,
        state_dimension: n,
        observability_matrix: observability_matrix.clone(),
        observable_subspace_dim: rank,
    })
}

/// Perform combined controllability and observability analysis
///
/// This function analyzes both controllability and observability properties
/// and determines if the system is minimal (both controllable and observable).
/// It also provides a simplified Kalman decomposition structure.
///
/// # Arguments
///
/// * `ss` - State-space system to analyze
///
/// # Returns
///
/// Combined analysis result including Kalman decomposition structure
///
/// # Examples
///
/// ```rust
/// use scirs2_signal::lti::{systems::StateSpace, analysis::analyze_control_observability};
///
/// let ss = StateSpace::new(
///     vec![-1.0], vec![1.0], vec![1.0], vec![0.0], None
/// ).expect("Operation failed");
/// let analysis = analyze_control_observability(&ss).expect("Operation failed");
/// assert!(analysis.is_minimal);
/// ```
#[allow(dead_code)]
pub fn analyze_control_observability(
    ss: &StateSpace,
) -> SignalResult<ControlObservabilityAnalysis> {
    let controllability = analyze_controllability(ss)?;
    let observability = analyze_observability(ss)?;

    let is_minimal = controllability.is_controllable && observability.is_observable;

    let parts = complete_kalman_decomposition(ss)?;
    let kalman_structure = KalmanStructure {
        co_dimension: parts.co_dimension,
        c_no_dimension: parts.c_no_dimension,
        nc_o_dimension: parts.nc_o_dimension,
        nc_no_dimension: parts.nc_no_dimension,
    };

    Ok(ControlObservabilityAnalysis {
        controllability,
        observability,
        is_minimal,
        kalman_structure,
    })
}

/// Type alias for Gramian matrix pair to reduce type complexity
pub type GramianPair = (Vec<Vec<f64>>, Vec<Vec<f64>>);

/// Compute controllability and observability Gramians by solving Lyapunov equations
///
/// Computes the controllability Gramian Wc and observability Gramian Wo by solving:
/// - Controllability: A*Wc + Wc*A' + B*B' = 0
/// - Observability: A'*Wo + Wo*A + C'*C = 0
///
/// These Gramians provide energy-based measures of controllability and observability.
///
/// # Arguments
/// * `ss` - State-space system
///
/// # Returns
/// * Tuple of (controllability_gramian, observability_gramian)
///
/// # Examples
///
/// ```rust
/// use scirs2_signal::lti::{systems::StateSpace, analysis::compute_lyapunov_gramians};
///
/// let ss = StateSpace::new(
///     vec![-1.0], vec![1.0], vec![1.0], vec![0.0], None
/// ).expect("Operation failed");
/// let (wc, wo) = compute_lyapunov_gramians(&ss).expect("Operation failed");
/// ```
#[allow(clippy::needless_range_loop)]
#[allow(dead_code)]
pub fn compute_lyapunov_gramians(ss: &StateSpace) -> SignalResult<GramianPair> {
    let n = ss.n_states;
    if n == 0 {
        return Err(SignalError::ValueError("Empty state matrix".to_string()));
    }

    let gramians = crate::state_space_ops::compute_gramians(ss)?;
    Ok((
        rows_of(&gramians.controllability_gramian),
        rows_of(&gramians.observability_gramian),
    ))
}

/// Perform complete Kalman decomposition
///
/// Decomposes the state space into four subspaces:
/// - Controllable and Observable (CO)
/// - Controllable but Not Observable (CNO)
/// - Not Controllable but Observable (NCO)  
/// - Not Controllable and Not Observable (NCNO)
///
/// This decomposition is fundamental for understanding the minimal realization
/// and the structure of the system.
///
/// # Arguments
/// * `ss` - State-space system
///
/// # Returns
/// * Enhanced Kalman structure with transformation matrices
///
/// # Examples
///
/// ```
/// use scirs2_signal::lti::{systems::StateSpace, analysis::complete_kalman_decomposition};
///
/// let ss = StateSpace::new(
///     vec![-1.0, 0.0, 1.0, -2.0], vec![1.0, 0.0],
///     vec![1.0, 0.0], vec![0.0], None
/// ).expect("Operation failed");
/// let decomp = complete_kalman_decomposition(&ss).expect("Operation failed");
/// assert!(decomp.co_dimension + decomp.c_no_dimension + decomp.nc_o_dimension + decomp.nc_no_dimension == 2);
/// ```
#[allow(dead_code)]
pub fn complete_kalman_decomposition(ss: &StateSpace) -> SignalResult<KalmanDecomposition> {
    let n = ss.n_states;
    if n == 0 {
        return Err(SignalError::ValueError("Empty state matrix".to_string()));
    }

    let parts = kalman_parts(
        &matrix_of(&ss.a, n, n)?,
        &matrix_of(&ss.b, n, ss.n_inputs)?,
        &matrix_of(&ss.c, ss.n_outputs, n)?,
        RANK_TOLERANCE,
    )?;
    let bases = [
        &parts.both,
        &parts.controllable_only,
        &parts.observable_only,
        &parts.neither,
    ];
    let views: Vec<_> = bases.iter().map(|m| m.view()).collect();
    let transformation =
        concatenate(Axis(1), &views).map_err(|e| SignalError::ComputationError(e.to_string()))?;
    // the basis vectors one after the other
    let vectors = |m: &Array2<f64>| rows_of(&m.t().to_owned());
    Ok(KalmanDecomposition {
        co_dimension: parts.both.ncols(),
        c_no_dimension: parts.controllable_only.ncols(),
        nc_o_dimension: parts.observable_only.ncols(),
        nc_no_dimension: parts.neither.ncols(),
        transformation_matrix: rows_of(&transformation),
        co_basis: vectors(&parts.both),
        c_no_basis: vectors(&parts.controllable_only),
        nc_o_basis: vectors(&parts.observable_only),
        nc_no_basis: vectors(&parts.neither),
    })
}

/// Check if two systems are equivalent (same input-output behavior)
///
/// Two systems are equivalent if they have the same transfer function,
/// even if their state-space representations are different. This is useful
/// for comparing minimal realizations and checking system transformations.
///
/// # Arguments
///
/// * `sys1` - First system
/// * `sys2` - Second system
/// * `tolerance` - Tolerance for numerical comparison, relative to the largest coefficient
///
/// # Returns
///
/// True if systems are equivalent within tolerance
///
/// # Examples
///
/// ```rust
/// use scirs2_signal::lti::{systems::TransferFunction, analysis::systems_equivalent};
///
/// let tf1 = TransferFunction::new(vec![1.0], vec![1.0, 1.0], None).expect("Operation failed");
/// let tf2 = TransferFunction::new(vec![2.0], vec![2.0, 2.0], None).expect("Operation failed");
/// assert!(systems_equivalent(&tf1, &tf2, 1e-6).expect("Operation failed"));
/// ```
#[allow(dead_code)]
pub fn systems_equivalent(
    sys1: &dyn LtiSystem,
    sys2: &dyn LtiSystem,
    tolerance: f64,
) -> SignalResult<bool> {
    // Compare transfer functions
    let tf1 = sys1.to_tf()?;
    let tf2 = sys2.to_tf()?;

    // Check if they have the same time domain
    if tf1.dt != tf2.dt {
        return Ok(false);
    }

    // n1 / d1 = n2 / d2 if n1 d2 = n2 d1, whatever factors the fractions have in common. The tolerance is relative
    // to the largest coefficient.
    let product = |a: &[f64], b: &[f64]| {
        let mut result = vec![0.0; (a.len() + b.len()).saturating_sub(1)];
        for (i, x) in a.iter().enumerate() {
            for (j, y) in b.iter().enumerate() {
                result[i + j] += x * y;
            }
        }
        result
    };
    let size = |a: &[f64]| a.iter().fold(0.0_f64, |m, x| m.max(x.abs()));
    let left = product(&tf1.num, &tf2.den);
    let right = product(&tf2.num, &tf1.den);
    let limit = tolerance * size(&left).max(size(&right));
    // Coefficients of equal powers stand at equal distances from the end
    let length = left.len().max(right.len());
    let at = |a: &[f64], k: usize| a.iter().rev().nth(k).copied().unwrap_or(0.0);
    Ok((0..length).all(|k| (at(&left, k) - at(&right, k)).abs() <= limit))
}

/// Calculate the condition number of a matrix
///
/// The condition number indicates how sensitive the matrix inverse is to
/// perturbations in the matrix. High condition numbers indicate near-singular matrices.
///
/// # Arguments
///
/// * `matrix` - Input matrix in row-major format
///
/// # Returns
///
/// Condition number (ratio of largest to smallest singular value)
#[allow(dead_code)]
pub fn matrix_condition_number(matrix: &[Vec<f64>]) -> SignalResult<f64> {
    if matrix.is_empty() || matrix[0].is_empty() {
        return Err(SignalError::ValueError("Empty _matrix".to_string()));
    }

    let columns = matrix[0].len();
    let flat: Vec<f64> = matrix.iter().flatten().copied().collect();
    let matrix = matrix_of(&flat, matrix.len(), columns)?;
    scirs2_linalg::cond(&matrix.view(), None, None)
        .map_err(|e| SignalError::ComputationError(e.to_string()))
}

// Helper functions for matrix operations and subspace computations

/// Directions of the state space that are smaller than this, relative to the system matrices, count
/// as zero
const RANK_TOLERANCE: f64 = 1e-10;

fn matrix_of(flat: &[f64], rows: usize, columns: usize) -> SignalResult<Array2<f64>> {
    Array2::from_shape_vec((rows, columns), flat.to_vec())
        .map_err(|e| SignalError::ValueError(e.to_string()))
}

fn rows_of(m: &Array2<f64>) -> Vec<Vec<f64>> {
    m.rows().into_iter().map(|row| row.to_vec()).collect()
}

/// Convert a flattened matrix to 2D format
#[allow(dead_code)]
fn flatten_to_2d(flat: &[f64], rows: usize, cols: usize) -> SignalResult<Vec<Vec<f64>>> {
    if flat.len() != rows * cols {
        return Err(SignalError::ValueError(
            "Matrix dimensions don't match flattened size".to_string(),
        ));
    }

    let mut matrix = vec![vec![0.0; cols]; rows];
    for i in 0..rows {
        for j in 0..cols {
            matrix[i][j] = flat[i * cols + j];
        }
    }

    Ok(matrix)
}

/// Multiply two matrices
#[allow(dead_code)]
fn matrix_multiply(a: &[Vec<f64>], b: &[Vec<f64>]) -> SignalResult<Vec<Vec<f64>>> {
    if a.is_empty() || b.is_empty() || a[0].len() != b.len() {
        return Err(SignalError::ValueError(
            "Incompatible matrix dimensions for multiplication".to_string(),
        ));
    }

    let rows = a.len();
    let cols = b[0].len();
    let inner = a[0].len();

    let mut result = vec![vec![0.0; cols]; rows];

    for i in 0..rows {
        for j in 0..cols {
            #[allow(clippy::needless_range_loop)]
            for k in 0..inner {
                result[i][j] += a[i][k] * b[k][j];
            }
        }
    }

    Ok(result)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::lti::design::tf;
    use crate::lti::{StateSpace, TransferFunction};
    use approx::assert_relative_eq;
    #[test]
    fn test_bode_plot() {
        let a = vec![1.0, 2.0, 3.0, 4.0, 5.0];
        let b = vec![0.5, 0.5];
        // Create a simple first-order system H(s) = 1 / (s + 1)
        let tf = TransferFunction::new(vec![1.0], vec![1.0, 1.0], None).expect("Operation failed");

        // Compute Bode plot at omega = 0.1, 1, 10
        let freqs = vec![0.1, 1.0, 10.0];
        let (w, mag, phase) = bode(&tf, Some(&freqs)).expect("Operation failed");

        // Check frequencies
        assert_eq!(w.len(), 3);
        assert_relative_eq!(w[0], 0.1, epsilon = 1e-6);
        assert_relative_eq!(w[1], 1.0, epsilon = 1e-6);
        assert_relative_eq!(w[2], 10.0, epsilon = 1e-6);

        // Check magnitudes (in dB)
        assert_eq!(mag.len(), 3);
        // At omega = 1, |H| = 0.707, which is -3 dB
        assert_relative_eq!(mag[1], -3.0, epsilon = 0.1);

        // Check phases (in degrees)
        assert_eq!(phase.len(), 3);
        // At omega = 1, phase is -45 degrees
        assert_relative_eq!(phase[1], -45.0, epsilon = 0.1);
    }

    #[test]
    fn test_controllability_analysis() {
        // Create a controllable system: dx/dt = -x + u, y = x
        let ss = StateSpace::new(
            vec![-1.0], // A = [-1]
            vec![1.0],  // B = [1]
            vec![1.0],  // C = [1]
            vec![0.0],  // D = [0]
            None,
        )
        .expect("Operation failed");

        let analysis = analyze_controllability(&ss).expect("Operation failed");
        assert!(analysis.is_controllable);
        assert_eq!(analysis.controllability_rank, 1);
        assert_eq!(analysis.state_dimension, 1);
    }

    #[test]
    fn test_observability_analysis() {
        // Create an observable system: dx/dt = -x + u, y = x
        let ss = StateSpace::new(
            vec![-1.0], // A = [-1]
            vec![1.0],  // B = [1]
            vec![1.0],  // C = [1]
            vec![0.0],  // D = [0]
            None,
        )
        .expect("Operation failed");

        let analysis = analyze_observability(&ss).expect("Operation failed");
        assert!(analysis.is_observable);
        assert_eq!(analysis.observability_rank, 1);
        assert_eq!(analysis.state_dimension, 1);
    }

    #[test]
    fn test_combined_analysis() {
        // Create a minimal system (both controllable and observable)
        let ss = StateSpace::new(
            vec![-1.0], // A = [-1]
            vec![1.0],  // B = [1]
            vec![1.0],  // C = [1]
            vec![0.0],  // D = [0]
            None,
        )
        .expect("Operation failed");

        let analysis = analyze_control_observability(&ss).expect("Operation failed");
        assert!(analysis.is_minimal);
        assert_eq!(analysis.kalman_structure.co_dimension, 1);
        assert_eq!(analysis.kalman_structure.c_no_dimension, 0);
        assert_eq!(analysis.kalman_structure.nc_o_dimension, 0);
        assert_eq!(analysis.kalman_structure.nc_no_dimension, 0);
    }

    #[test]
    fn test_systems_equivalence() {
        // Create two equivalent systems (same after normalization)
        let tf1 = TransferFunction::new(vec![1.0], vec![1.0, 1.0], None).expect("Operation failed");
        let tf2 = TransferFunction::new(vec![2.0], vec![2.0, 2.0], None).expect("Operation failed");

        assert!(systems_equivalent(&tf1, &tf2, 1e-6).expect("Operation failed"));

        // Create two different systems
        let tf3 = TransferFunction::new(vec![1.0], vec![1.0, 2.0], None).expect("Operation failed");
        assert!(!systems_equivalent(&tf1, &tf3, 1e-6).expect("Operation failed"));
    }

    #[test]
    fn test_matrix_multiply() {
        let a = vec![vec![1.0, 2.0], vec![3.0, 4.0]];
        let b = vec![vec![5.0, 6.0], vec![7.0, 8.0]];

        let result = matrix_multiply(&a, &b).expect("Operation failed");
        assert_eq!(result.len(), 2);
        assert_eq!(result[0].len(), 2);
        assert_relative_eq!(result[0][0], 19.0);
        assert_relative_eq!(result[0][1], 22.0);
        assert_relative_eq!(result[1][0], 43.0);
        assert_relative_eq!(result[1][1], 50.0);
    }

    #[test]
    fn common_factors_do_not_matter() {
        let tf = |num: &[f64], den: &[f64]| {
            TransferFunction::new(num.to_vec(), den.to_vec(), None).expect("system")
        };
        let plain = tf(&[1.0], &[1.0, 1.0]);
        // (s + 2) / ((s + 1) (s + 2)), and three times that in both
        for other in [
            tf(&[1.0, 2.0], &[1.0, 3.0, 2.0]),
            tf(&[3.0, 6.0], &[3.0, 9.0, 6.0]),
        ] {
            assert!(systems_equivalent(&plain, &other, 1e-9).expect("comparison"));
            assert!(systems_equivalent(&other, &plain, 1e-9).expect("comparison"));
        }
        for other in [
            tf(&[1.0, 2.001], &[1.0, 3.0, 2.0]),
            tf(&[2.0], &[1.0, 1.0]),
            tf(&[1.0], &[1.0, 1.0, 0.0]),
        ] {
            assert!(!systems_equivalent(&plain, &other, 1e-6).expect("comparison"));
        }
    }
}

#[allow(dead_code)]
fn tf(num: Vec<f64>, den: Vec<f64>) -> TransferFunction {
    TransferFunction::new(num, den, None).expect("Operation failed")
}
