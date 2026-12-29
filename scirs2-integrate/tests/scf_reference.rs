//! Hartree-Fock energies against PySCF (uncontracted, Cartesian Gaussians)

use scirs2_core::ndarray::{array, Array2};
use scirs2_integrate::specialized::quantum::gaussian_integrals::{
    build_overlap_matrix, gto_norm, GaussianBasis,
};
use scirs2_integrate::specialized::quantum::tdhf::{
    CasidaConfig, CasidaSolver, HartreeFockSCF, Propagator, RealTimeTDHF, ScfConfig, ScfResult,
    TdhfConfig,
};

type Center = [f64; 3];

fn shells(center: Center, exponents: &[f64], angular: [u8; 3]) -> Vec<GaussianBasis> {
    exponents
        .iter()
        .map(|&exponent| GaussianBasis {
            center,
            exponent,
            angular,
            coefficient: gto_norm(exponent, angular),
        })
        .collect()
}

const HYDROGEN: [f64; 3] = [3.425250914, 0.6239137298, 0.1688554040];

fn check(
    name: &str,
    basis: &[GaussianBasis],
    charges: &[(f64, Center)],
    electrons: usize,
    energy: f64,
    lowest: f64,
) {
    let config = ScfConfig {
        max_iter: 200,
        tol: 1e-9,
        ..ScfConfig::default()
    };
    let result = HartreeFockSCF::new(config)
        .run(basis, charges, electrons)
        .expect(name);
    assert!(result.converged, "{name}");
    assert!(
        (result.total_energy - energy).abs() < 1e-6,
        "{name}: {} instead of {energy}",
        result.total_energy
    );
    assert!(
        (result.orbital_energies[0] - lowest).abs() < 1e-6,
        "{name}: {} instead of {lowest}",
        result.orbital_energies[0]
    );
}

#[test]
fn energies_of_small_molecules() {
    let origin = [0.0; 3];
    let h = [0.0, 0.0, 1.4];
    let mut basis = shells(origin, &HYDROGEN, [0; 3]);
    basis.extend(shells(h, &HYDROGEN, [0; 3]));
    let charges = [(1.0, origin), (1.0, h)];
    check("H2", &basis, &charges, 2, -1.120016952201, -0.59055435);

    let h = [0.0, 0.0, 1.4632];
    let mut basis = shells(origin, &[6.362421394, 1.158922999, 0.3136497915], [0; 3]);
    basis.extend(shells(h, &HYDROGEN, [0; 3]));
    let charges = [(2.0, origin), (1.0, h)];
    check("HeH+", &basis, &charges, 2, -2.875079604124, -1.61758825);
}

fn lithium_hydride() -> (Vec<GaussianBasis>, [(f64, Center); 2]) {
    let origin = [0.0; 3];
    let h = [0.6, 0.9, 2.7];
    let mut basis = shells(origin, &[16.0, 2.9, 0.79, 0.65, 0.15, 0.05], [0; 3]);
    for exponent in [0.65, 0.15] {
        for angular in [[1, 0, 0], [0, 1, 0], [0, 0, 1]] {
            basis.extend(shells(origin, &[exponent], angular));
        }
    }
    basis.extend(shells(h, &HYDROGEN, [0; 3]));
    (basis, [(3.0, origin), (1.0, h)])
}

fn lithium_hydride_scf() -> (Vec<GaussianBasis>, [(f64, Center); 2], ScfResult) {
    let (basis, charges) = lithium_hydride();
    let config = ScfConfig {
        max_iter: 200,
        tol: 1e-10,
        ..ScfConfig::default()
    };
    let scf = HartreeFockSCF::new(config)
        .run(&basis, &charges, 4)
        .expect("SCF");
    (basis, charges, scf)
}

/// The integrals once were approximations, or zero, for everything but s functions.
#[test]
fn energies_with_p_and_d_functions() {
    let (basis, charges) = lithium_hydride();
    check("LiH", &basis, &charges, 4, -7.881164259925, -2.39860196);

    let charges = [(2.0, [0.0; 3]), (1.0, [0.3, -0.8, 1.1])];
    let mut basis = Vec::new();
    for (_, center) in charges {
        basis.extend(shells(center, &[3.0, 0.7, 0.2], [0; 3]));
        for angular in [[1, 0, 0], [0, 1, 0], [0, 0, 1]] {
            basis.extend(shells(center, &[0.8], angular));
        }
        for angular in [
            [2, 0, 0],
            [1, 1, 0],
            [1, 0, 1],
            [0, 2, 0],
            [0, 1, 1],
            [0, 0, 2],
        ] {
            basis.extend(shells(center, &[0.6], angular));
        }
    }
    let overlap = build_overlap_matrix(&basis);
    assert!(overlap.diag().iter().all(|v| (v - 1.0).abs() < 1e-14));
    check(
        "HeH+ with d",
        &basis,
        &charges,
        2,
        -2.820991519945,
        -1.62619076,
    );
}

/// Singlet excitations of LiH in the Tamm-Dancoff approximation
#[test]
fn excitation_energies() {
    let (basis, _, scf) = lithium_hydride_scf();
    let result = CasidaSolver::new(CasidaConfig { n_roots: 4 })
        .solve(&scf, &basis, &scf.eri, 4)
        .expect("excitations");
    let expected = [
        (0.17836778, 0.12403881),
        (0.27396062, 0.2543125),
        (0.27396062, 0.2543125),
        (0.39836299, 0.0314076),
    ];
    for (i, (energy, strength)) in expected.into_iter().enumerate() {
        let found = (
            result.excitation_energies[i],
            result.oscillator_strengths[i],
        );
        assert!(
            (found.0 - energy).abs() < 1e-6 && (found.1 - strength).abs() < 1e-6,
            "{found:?} instead of {energy}, {strength}"
        );
    }
}

/// LiH in a field for two atomic units of time, against PySCF's integrals and SciPy's DOP853
#[test]
fn real_time_propagation() {
    let (basis, charges, scf) = lithium_hydride_scf();
    let (dipole, energy) = (-4.550980128491, -7.879877906641);
    let run = |propagator, n_steps: usize| {
        let config = TdhfConfig {
            dt: 2.0 / n_steps as f64,
            n_steps,
            propagator,
            field_strength: 0.02,
            field_frequency: 0.3,
            field_direction: [0.6, 0.0, 0.8],
        };
        let result = RealTimeTDHF::new(config)
            .propagate(&scf, &basis, &charges, 4)
            .expect("propagation");
        assert!((result.dipole_moment_history[0] + 4.614445462211).abs() < 1e-6);
        (
            (result.dipole_moment_history[n_steps] - dipole).abs(),
            (result.states[n_steps].energy - energy).abs(),
        )
    };
    let fine = run(Propagator::Magnus2, 40);
    assert!(fine.0 < 1e-4 && fine.1 < 1e-5, "{fine:?}");
    let coarse = run(Propagator::Magnus2, 20);
    assert!(coarse.0 > 2.0 * fine.0, "{coarse:?}, {fine:?}");
    let euler = run(Propagator::Euler, 100);
    assert!(euler.0 < 2e-2, "{euler:?}");
}

/// Rotations once were wrong for negative elements, and stopped after a fixed number.
#[test]
fn eigenvalues_of_symmetric_matrices() {
    let (values, _) =
        HartreeFockSCF::diagonalize_symmetric(&array![[1.0, -2.0], [-2.0, 5.0]]).expect("values");
    let root = 8.0_f64.sqrt();
    assert!((values[0] - (3.0 - root)).abs() < 1e-14, "{values}");
    assert!((values[1] - (3.0 + root)).abs() < 1e-14, "{values}");

    // Second difference matrix: 2 - 2 cos(k pi / (n + 1)), in two units
    for scale in [1.0, 1e-20] {
        let n = 90;
        let m = Array2::from_shape_fn((n, n), |(i, j)| match i.abs_diff(j) {
            0 => 2.0 * scale,
            1 => -scale,
            _ => 0.0,
        });
        let (values, vectors) = HartreeFockSCF::diagonalize_symmetric(&m).expect("values");
        for (k, v) in values.iter().enumerate() {
            let angle = (k + 1) as f64 * std::f64::consts::PI / (n + 1) as f64;
            let expected = scale * (2.0 - 2.0 * angle.cos());
            assert!(
                (v - expected).abs() < 1e-13 * scale,
                "{v} instead of {expected}"
            );
        }
        let rebuilt = (&vectors * &values).dot(&vectors.t());
        assert!((rebuilt - &m).iter().all(|d| d.abs() < 1e-13 * scale));
    }
    assert!(
        HartreeFockSCF::diagonalize_symmetric(&array![[1.0, f64::NAN], [f64::NAN, 1.0]]).is_err()
    );
}
