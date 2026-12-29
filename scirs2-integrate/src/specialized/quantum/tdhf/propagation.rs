//! Real-time TDHF (RT-TDHF) propagation.
//!
//! # Equation of motion
//!
//! The real-time TDHF equation in the density-matrix formulation is:
//!
//!   iℏ dP/dt = [F(P,t), P]
//!
//! where F(P,t) = H_core + J(P) − ½K(P) + V_field(t) is the time-dependent
//! Fock matrix and V_field_{μν}(t) = +E(t)·⟨μ|r|ν⟩ is the electric dipole
//! coupling in the length gauge: the energy of the electrons with the charge −1 in the field.
//!
//! The equation is solved for the orthonormal functions of the Löwdin transformation, where
//! P(t) is a complex Hermitian matrix. The states hold its real part, transformed back, which
//! determines the charge density and the dipole moment.
//!
//! # Propagators
//!
//! - **Magnus2** (recommended): second-order Magnus exponential
//!   P(t+dt) = exp(−i F dt) P(t) exp(+i F dt)
//!   with F at the middle of the step, from a predictor. It conserves the number of electrons
//!   and the idempotency; the error of a run falls with the square of the step.
//!
//! - **Euler** (debugging only): first-order explicit Euler step
//!   P(t+dt) = P(t) − i dt [F, P], followed by a McWeeny purification
//!
//! # External field
//!
//! A monochromatic laser pulse is modelled as
//!   E(t) = field_strength · cos(field_frequency · t) · field_direction

use crate::error::{IntegrateError, IntegrateResult};
use crate::specialized::quantum::gaussian_integrals::{build_position_matrices, GaussianBasis};
use crate::specialized::quantum::tdhf::scf::{
    build_fock, electronic_energy, mat_mul, nuclear_repulsion_energy, symmetric_eigen, ScfResult,
};
use scirs2_core::ndarray::{s, Array2};

// ---------------------------------------------------------------------------
// Configuration
// ---------------------------------------------------------------------------

/// Time propagation algorithm for real-time TDHF.
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Propagator {
    /// Second-order Magnus exponential propagator (recommended).
    Magnus2,
    /// First-order Euler propagator (for testing/comparison).
    Euler,
}

/// Configuration for the real-time TDHF propagation.
#[derive(Debug, Clone)]
pub struct TdhfConfig {
    /// Time step in atomic units (default: 0.1 au ≈ 2.4 as).
    pub dt: f64,
    /// Number of propagation steps (default: 100).
    pub n_steps: usize,
    /// Propagation algorithm (default: Magnus2).
    pub propagator: Propagator,
    /// External electric field amplitude in au (default: 0.0, off).
    pub field_strength: f64,
    /// Laser frequency in au (default: 0.05 au ≈ 0.057 eV photon energy).
    pub field_frequency: f64,
    /// Polarisation direction of the field (default: z-axis \[0,0,1\]).
    pub field_direction: [f64; 3],
}

impl Default for TdhfConfig {
    fn default() -> Self {
        Self {
            dt: 0.1,
            n_steps: 100,
            propagator: Propagator::Magnus2,
            field_strength: 0.0,
            field_frequency: 0.05,
            field_direction: [0.0, 0.0, 1.0],
        }
    }
}

// ---------------------------------------------------------------------------
// State / result types
// ---------------------------------------------------------------------------

/// Instantaneous TDHF state at time `t`.
#[derive(Debug, Clone)]
pub struct TdhfState {
    /// One-particle density matrix P(t) [n_basis × n_basis].
    pub density_matrix: Array2<f64>,
    /// Current time in atomic units.
    pub time: f64,
    /// Instantaneous total energy.
    pub energy: f64,
}

/// Output of a real-time TDHF propagation run.
#[derive(Debug, Clone)]
pub struct TdhfResult {
    /// Saved states at each time step.
    pub states: Vec<TdhfState>,
    /// Density matrix at the final time step.
    pub final_density: Array2<f64>,
    /// z-component of the dipole moment μ_z(t) = −Tr(P r_z).
    pub dipole_moment_history: Vec<f64>,
}

// ---------------------------------------------------------------------------
// Complex matrices
// ---------------------------------------------------------------------------

/// The complex matrix A + iB as the real matrix [[A, −B], [B, A]]
///
/// Products, and functions of Hermitian matrices, which become symmetric ones, are those of the
/// complex matrices.
fn complex(re: &Array2<f64>, im: &Array2<f64>) -> Array2<f64> {
    let n = re.nrows();
    let mut m = Array2::zeros((2 * n, 2 * n));
    m.slice_mut(s![..n, ..n]).assign(re);
    m.slice_mut(s![n.., n..]).assign(re);
    m.slice_mut(s![n.., ..n]).assign(im);
    m.slice_mut(s![..n, n..]).assign(&im.mapv(|v| -v));
    m
}

/// i·M
fn times_i(m: &Array2<f64>) -> Array2<f64> {
    let n = m.nrows() / 2;
    let (re, im) = parts(m);
    debug_assert_eq!(re.nrows(), n);
    complex(&im.mapv(|v| -v), &re)
}

fn parts(m: &Array2<f64>) -> (Array2<f64>, Array2<f64>) {
    let n = m.nrows() / 2;
    (
        m.slice(s![..n, ..n]).to_owned(),
        m.slice(s![n.., ..n]).to_owned(),
    )
}

/// Tr(A·B)
fn trace_of_product(a: &Array2<f64>, b: &Array2<f64>) -> f64 {
    a.iter().zip(b.t().iter()).map(|(x, y)| x * y).sum()
}

// ---------------------------------------------------------------------------
// Matrix exponential
// ---------------------------------------------------------------------------

/// Compute the matrix exponential exp(A), see [`scirs2_core::numeric::matrix_functions`]: scaling
/// and squaring with Padé approximants of degree 3 to 13. (The name is older; it used the
/// approximant of degree 3.) A matrix that is not finite gives NaN.
pub fn matrix_exp_pade4(a: &Array2<f64>) -> Array2<f64> {
    scirs2_core::numeric::matrix_functions::expm(&a.view())
        .unwrap_or_else(|_| Array2::from_elem(a.raw_dim(), f64::NAN))
}

// ---------------------------------------------------------------------------
// RT-TDHF propagator
// ---------------------------------------------------------------------------

/// Real-time TDHF propagator.
pub struct RealTimeTDHF {
    config: TdhfConfig,
}

impl RealTimeTDHF {
    /// Create a new RT-TDHF propagator.
    pub fn new(config: TdhfConfig) -> Self {
        Self { config }
    }

    /// Run the RT-TDHF propagation starting from the SCF ground state.
    ///
    /// # Arguments
    /// * `scf_result`       – converged ground-state SCF result
    /// * `basis`            – GTO basis functions
    /// * `nuclear_charges`  – nuclear charges and positions
    /// * `n_electrons`      – total electron count
    pub fn propagate(
        &self,
        scf_result: &ScfResult,
        basis: &[GaussianBasis],
        nuclear_charges: &[(f64, [f64; 3])],
        n_electrons: usize,
    ) -> IntegrateResult<TdhfResult> {
        let n = basis.len();
        if scf_result.density_matrix.dim() != (n, n) {
            return Err(IntegrateError::DimensionMismatch(format!(
                "The SCF result has a density matrix {:?} for {n} basis functions",
                scf_result.density_matrix.dim()
            )));
        }
        let electrons = trace_of_product(&scf_result.density_matrix, &scf_result.overlap);
        if (electrons - n_electrons as f64).abs() > 1e-6 * electrons.abs().max(1.0) {
            return Err(IntegrateError::InvalidInput(format!(
                "The SCF result has {electrons} electrons, not {n_electrons}"
            )));
        }

        let position = build_position_matrices(basis);
        let direction = self.config.field_direction;
        let coupling =
            &position[0] * direction[0] + &position[1] * direction[1] + &position[2] * direction[2];
        let field = |t: f64| self.config.field_strength * (self.config.field_frequency * t).cos();

        // Löwdin transformation: P = X P' X and F' = X F X with X = S^{-1/2}
        let (lambda, vectors) = symmetric_eigen(&scf_result.overlap)?;
        if lambda.iter().any(|&l| l <= 0.0) {
            return Err(IntegrateError::ComputationError(
                "Overlap matrix is not positive definite".to_string(),
            ));
        }
        let power = |exponent: f64| {
            let scaled =
                Array2::from_shape_fn((n, n), |(i, j)| vectors[[i, j]] * lambda[j].powf(exponent));
            let real = mat_mul(&scaled, &vectors.t().to_owned());
            complex(&real, &Array2::zeros((n, n)))
        };
        let (x, root) = (power(-0.5), power(0.5));
        let sandwich = |x: &Array2<f64>, m: &Array2<f64>| mat_mul(&mat_mul(x, m), x);

        // The part of the Coulomb and exchange matrix that is linear in P; the exchange also
        // depends on the imaginary part, which is antisymmetric and gives no Coulomb term.
        let none = Array2::zeros((n, n));
        let fock = |p: &Array2<f64>, t: f64| {
            let (re, im) = parts(p);
            let h = &scf_result.h_core + &(&coupling * field(t));
            complex(
                &build_fock(&h, &re, &scf_result.eri, n),
                &build_fock(&none, &im, &scf_result.eri, n),
            )
        };
        let energy = |p: &Array2<f64>| {
            // The product of two Hermitian matrices has a real trace, which counts twice here.
            let f = fock(p, 0.0) - complex(&(&coupling * field(0.0)), &none);
            let h = complex(&scf_result.h_core, &none);
            0.25 * trace_of_product(p, &(h + f))
        };
        let e_nuc = nuclear_repulsion_energy(nuclear_charges);
        // exp(−i F dt) P exp(+i F dt), all for orthonormal functions
        let rotate = |p: &Array2<f64>, f: &Array2<f64>| -> IntegrateResult<Array2<f64>> {
            let (values, v) = symmetric_eigen(f)?;
            let function = |g: fn(f64) -> f64| {
                let scaled = Array2::from_shape_fn(v.raw_dim(), |(i, j)| {
                    v[[i, j]] * g(values[j] * self.config.dt)
                });
                mat_mul(&scaled, &v.t().to_owned())
            };
            let u = function(f64::cos) - times_i(&function(f64::sin));
            Ok(mat_mul(&mat_mul(&u, p), &u.t().to_owned()))
        };

        let mut p = complex(&scf_result.density_matrix, &none);
        let mut states = Vec::with_capacity(self.config.n_steps + 1);
        let mut dipole_history = Vec::with_capacity(self.config.n_steps + 1);
        for step in 0..=self.config.n_steps {
            let time = step as f64 * self.config.dt;
            let density_matrix = parts(&p).0;
            dipole_history.push(-trace_of_product(&density_matrix, &position[2]));
            states.push(TdhfState {
                density_matrix,
                time,
                energy: energy(&p) + e_nuc,
            });
            if step == self.config.n_steps {
                break;
            }

            let start = sandwich(&root, &p);
            let f = fock(&p, time);
            let next = match self.config.propagator {
                Propagator::Magnus2 => {
                    let predicted = rotate(&start, &sandwich(&x, &f))?;
                    let later = fock(&sandwich(&x, &predicted), time + self.config.dt);
                    rotate(&start, &sandwich(&x, &((f + later) * 0.5)))?
                }
                Propagator::Euler => {
                    let f = sandwich(&x, &f);
                    let commutator = mat_mul(&f, &start) - mat_mul(&start, &f);
                    purify(&(&start - &(times_i(&commutator) * self.config.dt)))
                }
            };
            p = sandwich(&x, &next);
        }

        let final_density = parts(&p).0;
        Ok(TdhfResult {
            states,
            final_density,
            dipole_moment_history: dipole_history,
        })
    }
}

/// McWeeny purification 3D² − 2D³ of D = P/2 for orthonormal functions
fn purify(p: &Array2<f64>) -> Array2<f64> {
    let square = mat_mul(p, p);
    let cube = mat_mul(&square, p);
    square * 1.5 - cube * 0.5
}

/// Build the Fock matrix including an external electric field along z.
///
/// F_total = F(P) + V_field
/// V_field_{μν} = +E(t) · ⟨μ|z|ν⟩, the energy of an electron with the charge −1. The overlap is
/// not needed any more, since the integrals are exact.
pub fn build_fock_with_field(
    p: &Array2<f64>,
    h_core: &Array2<f64>,
    eri: &[f64],
    n_basis: usize,
    field: f64,
    _overlap: &Array2<f64>,
    basis: &[GaussianBasis],
) -> Array2<f64> {
    let fock = build_fock(h_core, p, eri, n_basis);
    let [_, _, z] = build_position_matrices(basis);
    fock + z * field
}

// ---------------------------------------------------------------------------
// Unit tests
// ---------------------------------------------------------------------------
#[cfg(test)]
mod tests {
    use super::*;
    use crate::specialized::quantum::gaussian_integrals::normalized_s_gto;
    use crate::specialized::quantum::tdhf::scf::{HartreeFockSCF, ScfConfig};

    fn minimal_h2() -> (Vec<GaussianBasis>, Vec<(f64, [f64; 3])>) {
        let basis = vec![
            normalized_s_gto([0.0, 0.0, 0.0], 1.0),
            normalized_s_gto([0.0, 0.0, 1.4], 1.0),
        ];
        let charges = vec![
            (1.0_f64, [0.0_f64, 0.0, 0.0]),
            (1.0_f64, [0.0_f64, 0.0, 1.4]),
        ];
        (basis, charges)
    }

    fn run_scf(basis: &[GaussianBasis], charges: &[(f64, [f64; 3])]) -> ScfResult {
        HartreeFockSCF::new(ScfConfig::default())
            .run(basis, charges, 2)
            .unwrap()
    }

    // ── Config default ───────────────────────────────────────────────────────

    #[test]
    fn test_tdhf_config_default() {
        let cfg = TdhfConfig::default();
        assert_eq!(cfg.propagator, Propagator::Magnus2);
        assert!(cfg.field_strength.abs() < 1e-15);
        assert_eq!(cfg.field_direction, [0.0, 0.0, 1.0]);
    }

    // ── Zero-field energy conservation ──────────────────────────────────────

    #[test]
    fn test_tdhf_zero_field_conserves_energy() {
        let (basis, charges) = minimal_h2();
        let scf = run_scf(&basis, &charges);
        let cfg = TdhfConfig {
            dt: 0.05,
            n_steps: 20,
            propagator: Propagator::Magnus2,
            field_strength: 0.0,
            ..TdhfConfig::default()
        };
        let rt = RealTimeTDHF::new(cfg);
        let result = rt.propagate(&scf, &basis, &charges, 2).unwrap();

        let e0 = result.states[0].energy;
        for state in &result.states {
            let de = (state.energy - e0).abs();
            assert!(de < 1e-9, "Energy drift at t={}: ΔE={de}", state.time);
        }
    }

    // ── Density trace preservation ───────────────────────────────────────────

    #[test]
    fn test_tdhf_density_trace_preserved() {
        let (basis, charges) = minimal_h2();
        let scf = run_scf(&basis, &charges);
        let cfg = TdhfConfig {
            dt: 0.1,
            n_steps: 10,
            ..TdhfConfig::default()
        };
        let result = RealTimeTDHF::new(cfg)
            .propagate(&scf, &basis, &charges, 2)
            .unwrap();

        for state in &result.states {
            let electrons = trace_of_product(&state.density_matrix, &scf.overlap);
            assert!(
                (electrons - 2.0).abs() < 1e-10,
                "{electrons} electrons at t={}",
                state.time
            );
        }
    }

    // ── Propagation completes ────────────────────────────────────────────────

    #[test]
    fn test_tdhf_propagate_completes() {
        let (basis, charges) = minimal_h2();
        let scf = run_scf(&basis, &charges);
        let cfg = TdhfConfig {
            dt: 0.1,
            n_steps: 5,
            propagator: Propagator::Magnus2,
            ..TdhfConfig::default()
        };
        let result = RealTimeTDHF::new(cfg)
            .propagate(&scf, &basis, &charges, 2)
            .unwrap();
        // n_steps + 1 states (including initial)
        assert_eq!(
            result.states.len(),
            6,
            "Expected 6 states, got {}",
            result.states.len()
        );
        assert_eq!(result.dipole_moment_history.len(), 6);
    }

    // ── Euler propagator ─────────────────────────────────────────────────────

    #[test]
    fn test_tdhf_euler_propagate_completes() {
        let (basis, charges) = minimal_h2();
        let scf = run_scf(&basis, &charges);
        let cfg = TdhfConfig {
            dt: 0.01, // Euler needs smaller dt
            n_steps: 5,
            propagator: Propagator::Euler,
            ..TdhfConfig::default()
        };
        let result = RealTimeTDHF::new(cfg)
            .propagate(&scf, &basis, &charges, 2)
            .unwrap();
        assert_eq!(result.states.len(), 6);
    }

    // ── Matrix exponential Padé ──────────────────────────────────────────────

    #[test]
    fn test_matrix_exp_pade4_zero_matrix() {
        // exp(0) = I
        let zero = Array2::zeros((3, 3));
        let result = matrix_exp_pade4(&zero);
        let id = Array2::<f64>::eye(3);
        for i in 0..3 {
            for j in 0..3 {
                assert!(
                    (result[[i, j]] - id[[i, j]]).abs() < 1e-10,
                    "exp(0)[{i},{j}] = {}",
                    result[[i, j]]
                );
            }
        }
    }

    #[test]
    fn test_matrix_exp_pade4_diagonal() {
        // exp(diag(a,b)) = diag(exp(a), exp(b))
        // Padé [3/3] with scaling-and-squaring gives ~5 digits accuracy at |x|=1
        let mut a = Array2::zeros((2, 2));
        a[[0, 0]] = 1.0;
        a[[1, 1]] = -1.0;
        let result = matrix_exp_pade4(&a);
        assert!(
            (result[[0, 0]] - 1.0_f64.exp()).abs() < 1e-4,
            "exp(A)[0,0]={}, expected {}",
            result[[0, 0]],
            1.0_f64.exp()
        );
        assert!(
            (result[[1, 1]] - (-1.0_f64).exp()).abs() < 1e-4,
            "exp(A)[1,1]={}, expected {}",
            result[[1, 1]],
            (-1.0_f64).exp()
        );
    }
}
