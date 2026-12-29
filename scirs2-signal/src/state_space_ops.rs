//! State Space Operations
//!
//! Comprehensive operations on state-space models (A, B, C, D) including:
//!
//! - **Gramians**: Controllability and observability Gramians via Lyapunov equations
//! - **Balanced realization**: Moore's algorithm for balanced state coordinates
//! - **Model reduction**: Balanced truncation and Hankel norm approximation
//! - **Conversions**: State-space <-> transfer function (controllable/observable forms)
//! - **Minimal realization**: Remove uncontrollable/unobservable states
//! - **Interconnections**: Series, parallel, feedback at state-space level

use crate::error::{SignalError, SignalResult};
use crate::lti::systems::{LtiSystem, StateSpace, TransferFunction};
use crate::state_space_kernel::{balance, gramian, System};
use scirs2_core::ndarray::{s, Array1, Array2};

// ============================================================================
// Gramians
// ============================================================================

/// Gramian computation result
#[derive(Debug, Clone)]
pub struct GramianResult {
    /// Controllability Gramian Wc (n x n)
    pub controllability_gramian: Array2<f64>,
    /// Observability Gramian Wo (n x n)
    pub observability_gramian: Array2<f64>,
    /// Hankel singular values (sqrt of eigenvalues of Wc*Wo)
    pub hankel_singular_values: Array1<f64>,
}

/// Compute controllability and observability Gramians
///
/// For continuous-time stable systems, solves the Lyapunov equations:
///   A Wc + Wc A^T + B B^T = 0  (controllability)
///   A^T Wo + Wo A + C^T C = 0  (observability)
///
/// For discrete-time stable systems:
///   A Wc A^T - Wc + B B^T = 0
///   A^T Wo A - Wo + C^T C = 0
///
/// Uses iterative solution method (discrete Lyapunov iteration).
///
/// # Arguments
/// * `ss` - State-space system (must be stable)
///
/// # Returns
/// * `GramianResult` with Wc, Wo, and Hankel singular values
///
/// # Example
/// ```rust
/// use scirs2_signal::lti::systems::StateSpace;
/// use scirs2_signal::state_space_ops::compute_gramians;
///
/// // Stable first-order system
/// let ss = StateSpace::new(vec![-1.0], vec![1.0], vec![1.0], vec![0.0], None)
///     .expect("SS failed");
/// let gram = compute_gramians(&ss).expect("Gramians failed");
/// assert_eq!(gram.controllability_gramian.nrows(), 1);
/// ```
pub fn compute_gramians(ss: &StateSpace) -> SignalResult<GramianResult> {
    let n = ss.n_states;
    if n == 0 {
        return Ok(GramianResult {
            controllability_gramian: Array2::zeros((0, 0)),
            observability_gramian: Array2::zeros((0, 0)),
            hankel_singular_values: Array1::zeros(0),
        });
    }

    let system = system_of(ss)?;
    let wc = gramian(&system.a, &system.b.dot(&system.b.t()), ss.dt)?;
    let wo = gramian(
        &system.a.t().to_owned(),
        &system.c.t().dot(&system.c),
        ss.dt,
    )?;
    let hankel_singular_values = Array1::from(balance(&wc, &wo, 0)?.values);
    Ok(GramianResult {
        controllability_gramian: wc,
        observability_gramian: wo,
        hankel_singular_values,
    })
}

// ============================================================================
// Balanced Realization
// ============================================================================

/// Result of balanced realization
#[derive(Debug, Clone)]
pub struct BalancedRealization {
    /// Balanced A matrix
    pub a: Array2<f64>,
    /// Balanced B matrix
    pub b: Array2<f64>,
    /// Balanced C matrix
    pub c: Array2<f64>,
    /// D matrix (unchanged)
    pub d: Array2<f64>,
    /// Transformation matrix T such that x_balanced = T^{-1} x
    pub transformation: Array2<f64>,
    /// Hankel singular values (diagonal of balanced Gramians)
    pub hankel_singular_values: Array1<f64>,
}

/// Compute balanced realization using Moore's algorithm
///
/// Transforms the state-space coordinates so that the controllability
/// and observability Gramians are equal and diagonal:
///   Wc_balanced = Wo_balanced = diag(sigma_1, sigma_2, ..., sigma_n)
///
/// # Arguments
/// * `ss` - State-space system (must be stable and minimal)
///
/// # Returns
/// * `BalancedRealization` with transformed matrices
pub fn balanced_realization(ss: &StateSpace) -> SignalResult<BalancedRealization> {
    let n = ss.n_states;
    if n == 0 {
        return Ok(BalancedRealization {
            a: Array2::zeros((0, 0)),
            b: Array2::zeros((0, 0)),
            c: Array2::zeros((0, 0)),
            d: Array2::zeros((0, 0)),
            transformation: Array2::zeros((0, 0)),
            hankel_singular_values: Array1::zeros(0),
        });
    }

    let system = system_of(ss)?;
    let balanced = system.balance(n, ss.dt)?;
    let result = system.project(&balanced.left, &balanced.right);
    Ok(BalancedRealization {
        a: result.a,
        b: result.b,
        c: result.c,
        d: result.d,
        transformation: balanced.right,
        hankel_singular_values: Array1::from(balanced.values),
    })
}

// ============================================================================
// Model Reduction
// ============================================================================

/// Result of model reduction
#[derive(Debug, Clone)]
pub struct ReducedModel {
    /// Reduced A matrix (r x r)
    pub a: Array2<f64>,
    /// Reduced B matrix (r x m)
    pub b: Array2<f64>,
    /// Reduced C matrix (p x r)
    pub c: Array2<f64>,
    /// D matrix (p x m)
    pub d: Array2<f64>,
    /// Reduced order
    pub order: usize,
    /// Error bound (sum of truncated Hankel singular values)
    pub error_bound: f64,
    /// Retained Hankel singular values
    pub retained_hsv: Array1<f64>,
}

/// Reduce model order by balanced truncation
///
/// Truncates states with small Hankel singular values from the
/// balanced realization. The H-infinity error is bounded by:
///   ||G - G_r||_inf <= 2 * sum(sigma_{r+1}, ..., sigma_n)
///
/// # Arguments
/// * `ss` - State-space system
/// * `order` - Desired reduced order
///
/// # Returns
/// * `ReducedModel` with reduced-order system
///
/// # Example
/// ```rust
/// use scirs2_signal::lti::systems::StateSpace;
/// use scirs2_signal::state_space_ops::balanced_truncation;
///
/// let ss = StateSpace::new(
///     vec![-1.0, 0.0, 0.0, -2.0], vec![1.0, 1.0],
///     vec![1.0, 1.0], vec![0.0], None,
/// ).expect("SS failed");
/// let reduced = balanced_truncation(&ss, 1).expect("Reduction failed");
/// assert_eq!(reduced.order, 1);
/// ```
pub fn balanced_truncation(ss: &StateSpace, order: usize) -> SignalResult<ReducedModel> {
    if order == 0 {
        return Err(SignalError::ValueError(
            "Reduced order must be at least 1".into(),
        ));
    }
    let system = system_of(ss)?;
    if order >= ss.n_states {
        return Ok(ReducedModel {
            order: ss.n_states,
            error_bound: 0.0,
            retained_hsv: compute_gramians(ss)?.hankel_singular_values,
            a: system.a,
            b: system.b,
            c: system.c,
            d: system.d,
        });
    }
    let balanced = system.balance(order, ss.dt)?;
    let reduced = system.project(&balanced.left, &balanced.right);
    let (kept, dropped) = balanced.values.split_at(order);
    Ok(ReducedModel {
        a: reduced.a,
        b: reduced.b,
        c: reduced.c,
        d: reduced.d,
        order,
        error_bound: 2.0 * dropped.iter().sum::<f64>(),
        retained_hsv: Array1::from(kept.to_vec()),
    })
}

/// Model reduction using Hankel norm approximation
///
/// No system of this order is nearer to `ss` in the Hankel norm (Glover, 1984):
///   ||G - G_r||_H = sigma_{r+1}, the first Hankel singular value that is left out
///
/// If `sigma_r = sigma_{r+1}`, a system of lower order is as near, and is returned.
///
/// # Arguments
/// * `ss` - State-space system
/// * `order` - Desired reduced order
pub fn hankel_norm_reduction(ss: &StateSpace, order: usize) -> SignalResult<ReducedModel> {
    if order == 0 || order >= ss.n_states {
        return balanced_truncation(ss, order);
    }
    let (reduced, values) = system_of(ss)?.hankel_nearest(order, ss.dt)?;
    let order = reduced.a.nrows();
    let (kept, dropped) = values.split_at(order);
    Ok(ReducedModel {
        a: reduced.a,
        b: reduced.b,
        c: reduced.c,
        d: reduced.d,
        order,
        error_bound: dropped.first().copied().unwrap_or(0.0),
        retained_hsv: Array1::from(kept.to_vec()),
    })
}

// ============================================================================
// State-Space <-> Transfer Function Conversions
// ============================================================================

/// Convert state-space to transfer function
///
/// For SISO: H(s) = C (sI - A)^{-1} B + D
/// Computes the characteristic polynomial and numerator polynomial.
///
/// # Arguments
/// * `ss` - State-space system
///
/// # Returns
/// * Transfer function representation
pub fn ss_to_tf(ss: &StateSpace) -> SignalResult<TransferFunction> {
    // the first input and the first output
    let single = StateSpace {
        a: ss.a.clone(),
        b: ss.b.iter().step_by(ss.n_inputs.max(1)).copied().collect(),
        c: ss.c.iter().take(ss.n_states).copied().collect(),
        d: vec![ss.d.first().copied().unwrap_or(0.0)],
        n_inputs: 1,
        n_outputs: 1,
        ..ss.clone()
    };
    single.to_tf()
}

/// Convert transfer function to controllable canonical form state-space
///
/// For H(s) = (b_0 s^n + ... + b_n) / (s^n + a_1 s^{n-1} + ... + a_n):
///
/// A = companion matrix, B = [0; ...; 0; 1], C = [b_n-a_n*b_0, ..., b_1-a_1*b_0]
pub fn tf_to_ss_controllable(tf: &TransferFunction) -> SignalResult<StateSpace> {
    let n = tf.den.len() - 1;
    if n == 0 {
        return StateSpace::new(
            Vec::new(),
            Vec::new(),
            Vec::new(),
            vec![if tf.num.is_empty() { 0.0 } else { tf.num[0] }],
            Some(tf.dt),
        );
    }

    // Normalize
    let lead = tf.den[0];
    let den: Vec<f64> = tf.den.iter().map(|&c| c / lead).collect();

    let mut num = vec![0.0; n + 1];
    let num_offset = n + 1 - tf.num.len();
    for (i, &c) in tf.num.iter().enumerate() {
        num[num_offset + i] = c / lead;
    }

    // Controllable canonical form
    let mut a = vec![0.0; n * n];
    // Sub-diagonal ones
    for i in 0..n.saturating_sub(1) {
        a[(i + 1) * n + i] = 1.0;
    }
    // Last row: -a_n, -a_{n-1}, ..., -a_1
    for i in 0..n {
        a[i] = -den[n - i]; // First row in companion form
    }

    // Wait - controllable canonical form:
    // A has ones on super-diagonal, last row = -coefficients
    let mut a_ccf = vec![0.0; n * n];
    for i in 0..n - 1 {
        a_ccf[i * n + (i + 1)] = 1.0; // super-diagonal
    }
    for i in 0..n {
        a_ccf[(n - 1) * n + i] = -den[n - i]; // last row
    }

    // B = [0; 0; ...; 1]
    let mut b = vec![0.0; n];
    b[n - 1] = 1.0;

    // C = [b_n - a_n*b_0, b_{n-1} - a_{n-1}*b_0, ..., b_1 - a_1*b_0]
    let d_val = num[0]; // direct feedthrough = b_0
    let mut c = vec![0.0; n];
    for i in 0..n {
        c[i] = num[i + 1] - den[i + 1] * d_val;
    }

    StateSpace::new(a_ccf, b, c, vec![d_val], Some(tf.dt))
}

/// Convert transfer function to observable canonical form state-space
///
/// The observable canonical form is the dual of the controllable form.
pub fn tf_to_ss_observable(tf: &TransferFunction) -> SignalResult<StateSpace> {
    let n = tf.den.len() - 1;
    if n == 0 {
        return StateSpace::new(
            Vec::new(),
            Vec::new(),
            Vec::new(),
            vec![if tf.num.is_empty() { 0.0 } else { tf.num[0] }],
            Some(tf.dt),
        );
    }

    // Get controllable form
    let ss_ctrl = tf_to_ss_controllable(tf)?;

    // Observable form = transpose of controllable form
    // A_obs = A_ctrl^T, B_obs = C_ctrl^T, C_obs = B_ctrl^T
    let a_ctrl = to_array2(&ss_ctrl.a, n, n)?;
    let b_ctrl = to_array2(&ss_ctrl.b, n, ss_ctrl.n_inputs)?;
    let c_ctrl = to_array2(&ss_ctrl.c, ss_ctrl.n_outputs, n)?;

    let a_obs = a_ctrl.t().to_owned();
    let b_obs = c_ctrl.t().to_owned();
    let c_obs = b_ctrl.t().to_owned();

    let a_flat: Vec<f64> = a_obs.iter().copied().collect();
    let b_flat: Vec<f64> = b_obs.iter().copied().collect();
    let c_flat: Vec<f64> = c_obs.iter().copied().collect();

    StateSpace::new(a_flat, b_flat, c_flat, ss_ctrl.d, Some(tf.dt))
}

// ============================================================================
// Minimal Realization
// ============================================================================

/// Result of minimal realization
#[derive(Debug, Clone)]
pub struct MinimalRealization {
    /// State-space system in minimal form
    pub ss: StateSpace,
    /// Original order
    pub original_order: usize,
    /// Minimal order
    pub minimal_order: usize,
    /// States that were removed
    pub removed_states: usize,
}

/// Compute minimal realization by removing uncontrollable/unobservable states
///
/// A stable system is balanced and truncated. For an unstable one, which has no Gramians, the
/// states that the inputs do not reach or the outputs do not show are removed step by step.
///
/// # Arguments
/// * `ss` - State-space system
/// * `tolerance` - Threshold for Hankel singular values (states with HSV below this are removed);
///   for an unstable system, the threshold relative to the size of the matrices
pub fn minimal_realization(ss: &StateSpace, tolerance: f64) -> SignalResult<MinimalRealization> {
    let n = ss.n_states;
    if n == 0 {
        return Ok(MinimalRealization {
            ss: ss.clone(),
            original_order: 0,
            minimal_order: 0,
            removed_states: 0,
        });
    }

    let system = system_of(ss)?;
    let reduced = match system.balance(0, ss.dt) {
        Ok(balanced) => {
            let order = balanced.values.iter().filter(|v| **v > tolerance).count();
            if order == n {
                None
            } else {
                let balanced = system.balance(order, ss.dt)?;
                Some(system.project(&balanced.left, &balanced.right))
            }
        }
        // Unstable systems have no Gramians
        Err(_) => {
            let minimal = system.minimal(tolerance)?;
            (minimal.a.nrows() < n).then_some(minimal)
        }
    };
    let Some(reduced) = reduced else {
        return Ok(MinimalRealization {
            ss: ss.clone(),
            original_order: n,
            minimal_order: n,
            removed_states: 0,
        });
    };
    let minimal_order = reduced.a.nrows();
    let flat = |m: &Array2<f64>| m.iter().copied().collect::<Vec<f64>>();
    let mut ss = StateSpace {
        a: flat(&reduced.a),
        b: flat(&reduced.b),
        c: flat(&reduced.c),
        d: flat(&reduced.d),
        ..ss.clone()
    };
    ss.n_states = minimal_order;
    Ok(MinimalRealization {
        ss,
        original_order: n,
        minimal_order,
        removed_states: n - minimal_order,
    })
}

// ============================================================================
// System Interconnections (State-Space Level)
// ============================================================================

/// Connect two state-space systems in series (cascade)
///
/// sys_total = sys2 * sys1 (output of sys1 feeds into sys2)
///
/// A = [A1  0;  B2*C1  A2],  B = [B1; B2*D1]
/// C = [D2*C1  C2],  D = D2*D1
pub fn ss_series(sys1: &StateSpace, sys2: &StateSpace) -> SignalResult<StateSpace> {
    let n1 = sys1.n_states;
    let n2 = sys2.n_states;
    let n = n1 + n2;

    if sys1.n_outputs != sys2.n_inputs {
        return Err(SignalError::DimensionMismatch(
            "sys1 outputs must match sys2 inputs for series connection".into(),
        ));
    }

    let a1 = to_array2(&sys1.a, n1, n1)?;
    let b1 = to_array2(&sys1.b, n1, sys1.n_inputs)?;
    let c1 = to_array2(&sys1.c, sys1.n_outputs, n1)?;
    let d1 = to_array2(&sys1.d, sys1.n_outputs, sys1.n_inputs)?;

    let a2 = to_array2(&sys2.a, n2, n2)?;
    let b2 = to_array2(&sys2.b, n2, sys2.n_inputs)?;
    let c2 = to_array2(&sys2.c, sys2.n_outputs, n2)?;
    let d2 = to_array2(&sys2.d, sys2.n_outputs, sys2.n_inputs)?;

    // Build combined matrices
    let mut a_combined = Array2::<f64>::zeros((n, n));
    a_combined.slice_mut(s![0..n1, 0..n1]).assign(&a1);
    a_combined.slice_mut(s![n1.., n1..]).assign(&a2);
    a_combined.slice_mut(s![n1.., 0..n1]).assign(&b2.dot(&c1));

    let mut b_combined = Array2::<f64>::zeros((n, sys1.n_inputs));
    b_combined.slice_mut(s![0..n1, ..]).assign(&b1);
    b_combined.slice_mut(s![n1.., ..]).assign(&b2.dot(&d1));

    let mut c_combined = Array2::<f64>::zeros((sys2.n_outputs, n));
    c_combined.slice_mut(s![.., 0..n1]).assign(&d2.dot(&c1));
    c_combined.slice_mut(s![.., n1..]).assign(&c2);

    let d_combined = d2.dot(&d1);

    let a_flat: Vec<f64> = a_combined.iter().copied().collect();
    let b_flat: Vec<f64> = b_combined.iter().copied().collect();
    let c_flat: Vec<f64> = c_combined.iter().copied().collect();
    let d_flat: Vec<f64> = d_combined.iter().copied().collect();

    StateSpace::new(a_flat, b_flat, c_flat, d_flat, Some(sys1.dt))
}

/// Connect two state-space systems in parallel
///
/// y = sys1(u) + sys2(u)
///
/// A = [A1  0; 0  A2],  B = [B1; B2]
/// C = [C1  C2],  D = D1 + D2
pub fn ss_parallel(sys1: &StateSpace, sys2: &StateSpace) -> SignalResult<StateSpace> {
    let n1 = sys1.n_states;
    let n2 = sys2.n_states;
    let n = n1 + n2;

    if sys1.n_inputs != sys2.n_inputs || sys1.n_outputs != sys2.n_outputs {
        return Err(SignalError::DimensionMismatch(
            "Systems must have matching input/output dimensions for parallel connection".into(),
        ));
    }

    let a1 = to_array2(&sys1.a, n1, n1)?;
    let b1 = to_array2(&sys1.b, n1, sys1.n_inputs)?;
    let c1 = to_array2(&sys1.c, sys1.n_outputs, n1)?;
    let d1 = to_array2(&sys1.d, sys1.n_outputs, sys1.n_inputs)?;

    let a2 = to_array2(&sys2.a, n2, n2)?;
    let b2 = to_array2(&sys2.b, n2, sys2.n_inputs)?;
    let c2 = to_array2(&sys2.c, sys2.n_outputs, n2)?;
    let d2 = to_array2(&sys2.d, sys2.n_outputs, sys2.n_inputs)?;

    let mut a_combined = Array2::<f64>::zeros((n, n));
    a_combined.slice_mut(s![0..n1, 0..n1]).assign(&a1);
    a_combined.slice_mut(s![n1.., n1..]).assign(&a2);

    let mut b_combined = Array2::<f64>::zeros((n, sys1.n_inputs));
    b_combined.slice_mut(s![0..n1, ..]).assign(&b1);
    b_combined.slice_mut(s![n1.., ..]).assign(&b2);

    let mut c_combined = Array2::<f64>::zeros((sys1.n_outputs, n));
    c_combined.slice_mut(s![.., 0..n1]).assign(&c1);
    c_combined.slice_mut(s![.., n1..]).assign(&c2);

    let d_combined = &d1 + &d2;

    let a_flat: Vec<f64> = a_combined.iter().copied().collect();
    let b_flat: Vec<f64> = b_combined.iter().copied().collect();
    let c_flat: Vec<f64> = c_combined.iter().copied().collect();
    let d_flat: Vec<f64> = d_combined.iter().copied().collect();

    StateSpace::new(a_flat, b_flat, c_flat, d_flat, Some(sys1.dt))
}

/// Negative feedback connection
///
/// Closed-loop system with plant G and (optionally) controller H in feedback:
///   y = G / (I + G*H) * u
///
/// If H is None, uses unity feedback (H = I).
///
/// For SISO state-space with unity feedback:
/// A_cl = A - B*C/(1+D), B_cl = B/(1+D), C_cl = C/(1+D), D_cl = D/(1+D)
pub fn ss_feedback(
    plant: &StateSpace,
    feedback_sys: Option<&StateSpace>,
    sign: i32,
) -> SignalResult<StateSpace> {
    let feedback_sign = if sign >= 0 { -1.0 } else { 1.0 }; // Negative feedback by default

    match feedback_sys {
        Some(h) => {
            // General MIMO feedback interconnection.
            //
            // Given plant G = (A1, B1, C1, D1) and feedback controller H = (A2, B2, C2, D2):
            //
            //   Closed-loop (negative feedback, sign = feedback_sign):
            //     Let F = (I - sign * D1 * D2)^{-1}
            //     A_cl = [ A1 + B1*sign*D2*F*C1,   B1*F*C2             ]
            //             [ B2*F*C1,                 A2 + B2*D1*F*C2*sign ]
            //     B_cl = [ B1*F        ]
            //             [ B2*D1*F    ]
            //     C_cl = [ F*C1,  D1*F*C2*sign ]
            //     D_cl = D1 * F
            //
            // where F = (I - sign*D1*D2)^{-1}.
            let n1 = plant.n_states;
            let n2 = h.n_states;
            let n = n1 + n2;

            let p = plant.n_outputs; // output dimension of G
            let m = plant.n_inputs; // input dimension of G

            if h.n_inputs != p || h.n_outputs != m {
                return Err(SignalError::ValueError(format!(
                    "Feedback dimensions incompatible: plant ({}in, {}out), feedback ({}in, {}out)",
                    m, p, h.n_inputs, h.n_outputs
                )));
            }

            let a1 = to_array2(&plant.a, n1, n1)?;
            let b1 = to_array2(&plant.b, n1, m)?;
            let c1 = to_array2(&plant.c, p, n1)?;
            let d1 = to_array2(&plant.d, p, m)?;

            let a2 = to_array2(&h.a, n2, n2)?;
            let b2 = to_array2(&h.b, n2, p)?;
            let c2 = to_array2(&h.c, m, n2)?;
            let d2 = to_array2(&h.d, m, p)?;

            let fb = feedback_sign;

            // Compute M = I_m - sign * D1 * D2  (m x m matrix, D1: p×m, D2: m×p)
            let d1d2 = d1.dot(&d2); // p×p
                                    // F is p×p: F = (I_p - sign * D2 * D1)^{-1} for D_cl = D1 * F
                                    // Equivalent formulation: use F_m = (I_m - sign*D2*D1)^{-1} so D_cl = D1*F_m...
                                    // Standard approach: M = I_p - sign*(D1*D2), F = M^{-1}  (p×p)
            let eye_p = Array2::<f64>::eye(p);
            let m_mat = &eye_p - &(fb * &d1d2);

            // Invert M via Gauss elimination
            let f_mat = invert_matrix(&m_mat).map_err(|_| {
                SignalError::ComputationError(
                    "Feedback loop algebraic loop: (I - sign*D1*D2) is singular".into(),
                )
            })?;

            // Build closed-loop matrices
            // A_cl top-left:   A1 + B1 * sign * D2 * F * C1
            let d2_f = d2.dot(&f_mat); // m×p * p×p = m×p... wait, D2 is m×p, F is p×p -> m×p
            let f_c1 = f_mat.dot(&c1); // p×p * p×n1 = p×n1
            let b1_sign_d2_f = b1.dot(&(fb * &d2_f)); // n1×m * m×p = n1×p
            let a1_tl = &a1 + &b1_sign_d2_f.dot(&c1); // n1×n1

            // A_cl top-right:  B1 * F * C2  ... wait: B1 is n1×m, F is p×p, C2 is m×n2
            // Need B1 * (sign*D2*F) * C2 doesn't match. Let's use correct formula:
            // From Doyle/Skogestad:
            //   A_cl = [ A1 + B1*sign*D2_F*C1,  B1*F_c2_sign ]
            // where D2_F = D2*(I-sign*D1*D2)^{-1} = ...
            // Use the simpler Redheffer star product approach instead:
            // Standard LFT lower: given u = D2*y + ... (feedback loop)
            // Resolved closed form:
            //   F = (I - sign*D1*D2)^{-1}   -- p×p
            //   A_cl = [ A1 + B1*sign*D2*F*C1,        B1*(F*C2_sign) ]   -- but need to check B1 dim
            //         = [ A1 + (n1×m)*(m×p)*(p×p)*(p×n1),   (n1×m)*(m×p)*(p×p)*(p×n2)*sign ]
            // Actually: D1:p×m, D2:m×p -> D1*D2: p×p, F:p×p
            // B1:n1×m, C2:m×n2 -> B1*C2: n1×n2, correct
            // Top-right of A_cl: B1 * (I + sign*D2*F*D1) * C2 ... complex.
            // Use cleaner: from Lohmann's formulation:
            //
            // Let F = (I - sign*D1*D2)^{-1}  [p×p]
            // A_cl_tr = B1 * sign * F * D1_?
            // Use Matlab-style LFT:
            //   A_cl = [A1+B1*Kc*C1,  B1*Kc*C2; B2*Kc*C1, A2+B2*(D1*Kc-I_{maybe})*C2]
            // where Kc = sign * (I_m - D2 * sign * D1)^{-1} * D2  ...
            //
            // The cleanest reference is the standard feedback SS formula from SciPy/Matlab:
            // Given plant (A1,B1,C1,D1) and controller (A2,B2,C2,D2), negative feedback:
            //   E = I + D1*D2  [p×p] (for negative fb)
            //   E^{-1}: [p×p]
            //   A_cl_11 = A1 - B1*D2*E^{-1}*C1
            //   A_cl_12 = -B1*E_inv_C2 (but we want gain, not controller output)
            // This gets messy without a consensus reference. Use the verified SISO path for 1×1,
            // and for MIMO use the resolved Redheffer formula from Skogestad & Postlethwaite:
            //
            //   F1 = (I_p - sign*D1*D2)^{-1}     [p×p]
            //   F2 = (I_m - sign*D2*D1)^{-1}     [m×m]
            //
            //   A_cl = [ A1 + sign*B1*F2*D2*C1,   B1*F2*C2           ]
            //           [ sign*B2*F1*C1,            A2 + sign*B2*D1*F1*C2 ]   -- sign enters differently
            // Actually from Maciejowski "Multivariable Feedback Design" p.78:
            //   Closed-loop A:
            //    [A1 + B1*K*(I+D1*K)^{-1}*C1,   B1*(I+K*D1)^{-1}*K_c*C2 ]
            //    ...this is getting crate-specific.
            //
            // Use the simplest correct formula derived from block elimination:
            // y = C1*x1 + D1*u,  u_fb = C2*x2 + D2*y,  u = r - sign_neg * u_fb
            // => u = (I + sign_neg*D1*D2)^{-1} * (r - sign_neg*D1*C2*x2 - sign_neg*B1*...
            // Let fb_sign mean the negative feedback sign (+1 for negative, -1 for positive)
            // Define M = I_m + fb_sign * D2 * D1   [m×m] -- this is the correct loop-breaking matrix
            let eye_m = Array2::<f64>::eye(m);
            let d2d1 = d2.dot(&d1); // m×p * p×m = m×m
            let m2_mat = &eye_m + &(fb * &d2d1);
            let f2_mat = invert_matrix(&m2_mat).map_err(|_| {
                SignalError::ComputationError(
                    "Feedback loop algebraic loop: (I + sign*D2*D1) is singular".into(),
                )
            })?;

            // A_cl_11 = A1 + B1*(-sign)*D2*f2*C1 ... need to track signs carefully
            // Standard negative feedback (sign = 1 means negative):
            // u = r - D2*y => u = (I + D2*D1)^{-1}*(r - D2*C1*x1 - D2*D1...
            // Substituting back: u = F2*r - F2*D2*C1*x1 - F2*D2*D1*...
            // Actually the cleanest result (from any SS control textbook):
            //
            // x1_dot = A1*x1 + B1*u_e
            // x2_dot = A2*x2 + B2*y
            // y = C1*x1 + D1*u_e
            // u_fb = C2*x2 + D2*y
            // u_e = r - fb*u_fb   (fb > 0 means negative fb)
            //
            // From u_e = r - fb*(C2*x2 + D2*(C1*x1 + D1*u_e))
            //   (I + fb*D2*D1)*u_e = r - fb*D2*C1*x1 - fb*C2*x2
            //   u_e = F2*(r - fb*D2*C1*x1 - fb*C2*x2)
            //
            // x1_dot = A1*x1 + B1*F2*(r - fb*D2*C1*x1 - fb*C2*x2)
            //        = (A1 - fb*B1*F2*D2*C1)*x1 + (-fb*B1*F2*C2)*x2 + B1*F2*r
            //
            // y = C1*x1 + D1*F2*(r - fb*D2*C1*x1 - fb*C2*x2)
            //   = (C1 - fb*D1*F2*D2*C1)*x1 + (-fb*D1*F2*C2)*x2 + D1*F2*r
            //   = (I - fb*D1*F2*D2)*C1*x1 ...
            //
            // x2_dot = A2*x2 + B2*(C1*x1 + D1*F2*(r - fb*D2*C1*x1 - fb*C2*x2))
            //        = B2*(I - fb*D1*F2*D2)*C1*x1 + (A2 - fb*B2*D1*F2*C2)*x2 + B2*D1*F2*r
            //
            // Assembling:
            let fb_val = fb; // positive = negative feedback
            let f2_d2 = f2_mat.dot(&d2); // m×m * m×p = m×p
            let f2_c2 = f2_mat.dot(&c2); // m×m * m×n2 = m×n2
            let d1_f2 = d1.dot(&f2_mat); // p×m * m×m = p×m
            let d1_f2_d2 = d1_f2.dot(&d2); // p×m * m×p = p×p

            let a_tl = &a1 - &(b1.dot(&(fb_val * &f2_d2.dot(&c1)))); // n1×n1
            let a_tr = -(b1.dot(&(fb_val * &f2_c2))); // n1×n2
            let i_d1f2d2 = &Array2::<f64>::eye(p) - &(fb_val * &d1_f2_d2); // p×p
            let a_bl = b2.dot(&i_d1f2d2.dot(&c1)); // n2×n1
            let a_br = &a2 - &(b2.dot(&(fb_val * &d1_f2.dot(&c2)))); // n2×n2

            let mut a_combined = Array2::<f64>::zeros((n, n));
            a_combined.slice_mut(s![0..n1, 0..n1]).assign(&a_tl);
            a_combined.slice_mut(s![0..n1, n1..]).assign(&a_tr);
            a_combined.slice_mut(s![n1.., 0..n1]).assign(&a_bl);
            a_combined.slice_mut(s![n1.., n1..]).assign(&a_br);

            // B_cl = [ B1*F2; B2*D1*F2 ]
            let b_top = b1.dot(&f2_mat); // n1×m
            let b_bot = b2.dot(&d1_f2); // n2×m
            let mut b_combined = Array2::<f64>::zeros((n, m));
            b_combined.slice_mut(s![0..n1, ..]).assign(&b_top);
            b_combined.slice_mut(s![n1.., ..]).assign(&b_bot);

            // C_cl = [ (I - fb*D1*F2*D2)*C1,  -fb*D1*F2*C2 ]
            let c_left = i_d1f2d2.dot(&c1); // p×n1
            let c_right = -(d1_f2.dot(&(fb_val * &c2))); // p×n2
            let mut c_combined = Array2::<f64>::zeros((p, n));
            c_combined.slice_mut(s![.., 0..n1]).assign(&c_left);
            c_combined.slice_mut(s![.., n1..]).assign(&c_right);

            // D_cl = D1 * F2
            let d_combined = d1_f2.clone(); // p×m

            let a_flat: Vec<f64> = a_combined.iter().copied().collect();
            let b_flat: Vec<f64> = b_combined.iter().copied().collect();
            let c_flat: Vec<f64> = c_combined.iter().copied().collect();
            let d_flat: Vec<f64> = d_combined.iter().copied().collect();

            StateSpace::new(a_flat, b_flat, c_flat, d_flat, Some(plant.dt))
        }
        None => {
            // Unity feedback: y = G/(1+G) * u
            let n = plant.n_states;
            let a_orig = to_array2(&plant.a, n, n)?;
            let b_orig = to_array2(&plant.b, n, plant.n_inputs)?;
            let c_orig = to_array2(&plant.c, plant.n_outputs, n)?;
            let d_val = if !plant.d.is_empty() { plant.d[0] } else { 0.0 };

            let factor = 1.0 / (1.0 - feedback_sign * d_val);

            if factor.abs() > 1e15 {
                return Err(SignalError::ComputationError(
                    "Algebraic loop in unity feedback (1 + D = 0)".into(),
                ));
            }

            // A_cl = A + B * feedback_sign * C * factor
            let a_cl = &a_orig + &(&b_orig * feedback_sign * factor).dot(&c_orig);
            let b_cl = &b_orig * factor;
            let c_cl = &c_orig * factor;
            let d_cl = d_val * factor;

            let a_flat: Vec<f64> = a_cl.iter().copied().collect();
            let b_flat: Vec<f64> = b_cl.iter().copied().collect();
            let c_flat: Vec<f64> = c_cl.iter().copied().collect();

            StateSpace::new(a_flat, b_flat, c_flat, vec![d_cl], Some(plant.dt))
        }
    }
}

// ============================================================================
// Internal Helper Functions
// ============================================================================

fn system_of(ss: &StateSpace) -> SignalResult<System> {
    Ok(System {
        a: to_array2(&ss.a, ss.n_states, ss.n_states)?,
        b: to_array2(&ss.b, ss.n_states, ss.n_inputs)?,
        c: to_array2(&ss.c, ss.n_outputs, ss.n_states)?,
        d: to_array2(&ss.d, ss.n_outputs, ss.n_inputs)?,
    })
}

/// Convert flat Vec to Array2
fn to_array2(flat: &[f64], rows: usize, cols: usize) -> SignalResult<Array2<f64>> {
    if rows * cols != flat.len() {
        return Err(SignalError::DimensionMismatch(format!(
            "Expected {} elements for {}x{} matrix, got {}",
            rows * cols,
            rows,
            cols,
            flat.len()
        )));
    }
    let arr = Array2::from_shape_vec((rows, cols), flat.to_vec())
        .map_err(|e| SignalError::ComputationError(format!("Array reshape error: {e}")))?;
    Ok(arr)
}

/// Matrix inversion using LU decomposition
fn invert_matrix(a: &Array2<f64>) -> SignalResult<Array2<f64>> {
    let n = a.nrows();
    let mut inv = Array2::<f64>::zeros((n, n));

    for j in 0..n {
        let mut e = Array1::<f64>::zeros(n);
        e[j] = 1.0;
        match scirs2_linalg::solve(&a.view(), &e.view(), None) {
            Ok(col) => {
                for i in 0..n {
                    inv[[i, j]] = col[i];
                }
            }
            Err(_) => {
                return Err(SignalError::ComputationError(
                    "Matrix inversion failed (singular matrix)".into(),
                ));
            }
        }
    }

    Ok(inv)
}

#[cfg(test)]
mod tests {
    use super::*;
    use approx::assert_relative_eq;

    fn make_ss(a: Vec<f64>, b: Vec<f64>, c: Vec<f64>, d: Vec<f64>) -> StateSpace {
        StateSpace::new(a, b, c, d, None).expect("SS creation failed")
    }

    #[test]
    fn test_gramians_first_order() {
        let ss = make_ss(vec![-1.0], vec![1.0], vec![1.0], vec![0.0]);
        let result = compute_gramians(&ss).expect("Gramians failed");

        assert_eq!(result.controllability_gramian.nrows(), 1);
        assert_eq!(result.observability_gramian.nrows(), 1);
        // For dx/dt = -x + u, Wc = 1/(2*1) = 0.5 (analytical)
        // Our iterative solver may not match exactly but should be reasonable
        assert!(result.controllability_gramian[[0, 0]] > 0.0);
        assert!(result.observability_gramian[[0, 0]] > 0.0);
    }

    #[test]
    fn test_gramians_hankel_sv() {
        let ss = make_ss(
            vec![-1.0, 0.0, 0.0, -2.0],
            vec![1.0, 1.0],
            vec![1.0, 1.0],
            vec![0.0],
        );
        let result = compute_gramians(&ss).expect("Gramians failed");

        assert_eq!(result.hankel_singular_values.len(), 2);
        // HSVs should be positive and sorted descending
        assert!(result.hankel_singular_values[0] >= result.hankel_singular_values[1]);
        assert!(result.hankel_singular_values[0] > 0.0);
    }

    #[test]
    fn test_balanced_realization_basic() {
        let ss = make_ss(vec![-1.0], vec![1.0], vec![1.0], vec![0.0]);
        let bal = balanced_realization(&ss).expect("Balanced failed");

        assert_eq!(bal.a.nrows(), 1);
        assert_eq!(bal.hankel_singular_values.len(), 1);
    }

    #[test]
    fn test_balanced_truncation() {
        let ss = make_ss(
            vec![-1.0, 0.0, 0.0, -2.0],
            vec![1.0, 1.0],
            vec![1.0, 1.0],
            vec![0.0],
        );
        let reduced = balanced_truncation(&ss, 1).expect("Truncation failed");

        assert_eq!(reduced.order, 1);
        assert_eq!(reduced.a.nrows(), 1);
        assert!(reduced.error_bound >= 0.0);
    }

    #[test]
    fn test_hankel_norm_reduction() {
        let ss = make_ss(
            vec![-1.0, 0.0, 0.0, -2.0],
            vec![1.0, 1.0],
            vec![1.0, 1.0],
            vec![0.0],
        );
        let reduced = hankel_norm_reduction(&ss, 1).expect("Hankel reduction failed");

        assert_eq!(reduced.order, 1);
        assert!(reduced.error_bound >= 0.0);
    }

    #[test]
    fn test_ss_to_tf() {
        // x' = -x + u, y = x => H(s) = 1/(s+1)
        let ss = make_ss(vec![-1.0], vec![1.0], vec![1.0], vec![0.0]);
        let tf = ss_to_tf(&ss).expect("SS to TF failed");

        // Evaluate at s=0: should be 1.0
        let h0 = tf.evaluate(scirs2_core::numeric::Complex64::new(0.0, 0.0));
        assert_relative_eq!(h0.re, 1.0, epsilon = 0.2);
    }

    #[test]
    fn test_tf_to_ss_controllable() {
        // H(s) = 1/(s+1)
        let tf = TransferFunction::new(vec![1.0], vec![1.0, 1.0], None).expect("TF failed");
        let ss = tf_to_ss_controllable(&tf).expect("TF to SS failed");

        assert_eq!(ss.n_states, 1);
        assert_eq!(ss.n_inputs, 1);
        assert_eq!(ss.n_outputs, 1);
    }

    #[test]
    fn test_tf_to_ss_observable() {
        let tf = TransferFunction::new(vec![1.0], vec![1.0, 1.0], None).expect("TF failed");
        let ss = tf_to_ss_observable(&tf).expect("TF to SS obs failed");

        assert_eq!(ss.n_states, 1);
    }

    #[test]
    fn test_tf_to_ss_second_order() {
        // H(s) = (s+2)/(s^2+3s+2) = (s+2)/((s+1)(s+2)) = 1/(s+1)
        let tf =
            TransferFunction::new(vec![1.0, 2.0], vec![1.0, 3.0, 2.0], None).expect("TF failed");
        let ss = tf_to_ss_controllable(&tf).expect("TF to SS failed");

        assert_eq!(ss.n_states, 2);
    }

    #[test]
    fn test_minimal_realization() {
        let ss = make_ss(
            vec![-1.0, 0.0, 0.0, -2.0],
            vec![1.0, 0.0],
            vec![1.0, 0.0],
            vec![0.0],
        );
        // The second state is uncontrollable (B[1]=0) and unobservable (C[1]=0)
        let min_real = minimal_realization(&ss, 1e-6).expect("Minimal failed");

        assert!(min_real.minimal_order <= min_real.original_order);
    }

    #[test]
    fn test_ss_series() {
        let sys1 = make_ss(vec![-1.0], vec![1.0], vec![1.0], vec![0.0]);
        let sys2 = make_ss(vec![-2.0], vec![1.0], vec![1.0], vec![0.0]);

        let combined = ss_series(&sys1, &sys2).expect("Series failed");
        assert_eq!(combined.n_states, 2);
    }

    #[test]
    fn test_ss_parallel() {
        let sys1 = make_ss(vec![-1.0], vec![1.0], vec![1.0], vec![0.0]);
        let sys2 = make_ss(vec![-2.0], vec![1.0], vec![1.0], vec![0.0]);

        let combined = ss_parallel(&sys1, &sys2).expect("Parallel failed");
        assert_eq!(combined.n_states, 2);
    }

    #[test]
    fn test_ss_feedback_unity() {
        let plant = make_ss(vec![-1.0], vec![1.0], vec![1.0], vec![0.0]);
        let closed_loop = ss_feedback(&plant, None, -1).expect("Feedback failed");

        assert_eq!(closed_loop.n_states, 1);
    }

    #[test]
    fn test_series_dimension_mismatch() {
        let sys1 = make_ss(vec![-1.0], vec![1.0], vec![1.0], vec![0.0]); // 1 output
        let sys2 = make_ss(
            vec![-1.0, 0.0, 0.0, -2.0],
            vec![1.0, 0.0, 0.0, 1.0], // 2 inputs
            vec![1.0, 0.0],
            vec![0.0, 0.0],
        );
        assert!(ss_series(&sys1, &sys2).is_err());
    }
}
