//! exp(-iHt) psi for complex and real Hamiltonians
//!
//! Reference values: `scipy.linalg.expm` (SciPy 1.17.1), computed outside of this workspace.

use scirs2_core::ndarray::{array, Array2};
use scirs2_core::numeric::Complex;
use scirs2_linalg::matrix_dynamics::{
    quantum_evolution, quantum_evolution_complex, DynamicsConfig,
};

fn c(re: f64, im: f64) -> Complex<f64> {
    Complex::new(re, im)
}

#[test]
fn evolution_of_quantum_states() {
    let config = DynamicsConfig::quantum();
    let h = array![
        [c(1.0, 0.0), c(0.3, -0.2), c(0.0, 0.1)],
        [c(0.3, 0.2), c(-0.5, 0.0), c(0.7, 0.0)],
        [c(0.0, -0.1), c(0.7, 0.0), c(2.0, 0.0)]
    ];
    let psi = array![[c(1.0, 0.0)], [c(0.0, 2.0)], [c(-1.0, 1.0)]] / c(7.0_f64.sqrt(), 0.0);
    let state = quantum_evolution_complex(&h.view(), &psi.view(), 1.3, &config).expect("state");
    let expected = [
        c(0.23816621, -0.59681978),
        c(-0.22944237, 0.17382263),
        c(0.56120189, -0.43506015),
    ];
    for (f, e) in state.column(0).iter().zip(expected) {
        assert!((f - e).norm() < 1e-8, "{state}");
    }

    // A chain of 40 sites
    let chain = Array2::from_shape_fn((40, 40), |(i, j)| match i.abs_diff(j) {
        0 => c(2.0, 0.0),
        1 => c(-1.0, 0.0),
        _ => c(0.0, 0.0),
    });
    let mut start = Array2::from_elem((40, 1), c(0.0, 0.0));
    start[[20, 0]] = c(1.0, 0.0);
    let state =
        quantum_evolution_complex(&chain.view(), &start.view(), 3.0, &config).expect("state");
    for (site, e) in [
        (18, c(0.23319964, 0.06786254)),
        (20, c(0.1446451, 0.04209262)),
        (25, c(-0.10117274, 0.34766525)),
    ] {
        assert!(
            (state[[site, 0]] - e).norm() < 1e-7,
            "site {site}: {}",
            state[[site, 0]]
        );
    }
    let norm: f64 = state.iter().map(|z| z.norm_sqr()).sum();
    assert!((norm - 1.0).abs() < 1e-8, "norm {norm}");

    // Diagonal, Pauli-Z at t = pi with both states occupied, and a full real matrix
    let pi = std::f64::consts::PI;
    for (h, psi, t, expected) in [
        (
            array![[0.4, 0.0], [0.0, 1.7]],
            vec![0.6, 0.8],
            2.3,
            vec![0.36349209, -0.57521477],
        ),
        (
            array![[1.0, 0.0], [0.0, -1.0]],
            vec![0.6, 0.8],
            pi,
            vec![-0.6, -0.8],
        ),
        (
            array![[1.0, 0.5, 0.0], [0.5, -1.0, 0.25], [0.0, 0.25, 0.3]],
            vec![1.0, 0.0, 2.0],
            1.7,
            vec![-0.57326122, 0.34331183, 1.47603522],
        ),
    ] {
        let psi = Array2::from_shape_vec((psi.len(), 1), psi).expect("shape");
        let real = quantum_evolution(&h.view(), &psi.view(), t, &config).expect("real part");
        for (f, e) in real.iter().zip(&expected) {
            assert!((f - e).abs() < 1e-8, "{h}: {real}, expected {expected:?}");
        }
    }
}
