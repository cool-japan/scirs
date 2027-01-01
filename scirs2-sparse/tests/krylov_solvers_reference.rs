//! The linear solvers against `numpy.linalg.solve` and against `b - A x`.

use scirs2_core::ndarray::Array1;
use scirs2_sparse::csr::CsrMatrix;
use scirs2_sparse::csr_array::CsrArray;
use scirs2_sparse::iterative_solvers::{self, IterativeSolverConfig};
use scirs2_sparse::linalg::{
    bicg, bicgstab, cgs, gcrot, gmres, minres, qmr, AsLinearOperator, BiCGOptions, BiCGSTABOptions,
    CGSOptions, GCROTOptions, GMRESOptions, ILU0Preconditioner, IdentityOperator, IterationResult,
    JacobiPreconditioner, LinearOperator, MINRESOptions, QMROptions, SSORPreconditioner,
};

fn tridiagonal(n: usize, lower: f64, diagonal: f64, upper: f64) -> CsrMatrix<f64> {
    let (mut rows, mut cols, mut data) = (vec![], vec![], vec![]);
    for i in 0..n {
        for (j, v) in [(i.wrapping_sub(1), lower), (i, diagonal), (i + 1, upper)] {
            if j < n {
                rows.push(i);
                cols.push(j);
                data.push(v);
            }
        }
    }
    CsrMatrix::new(data, rows, cols, (n, n)).expect("valid matrix")
}

fn relative_residual(a: &CsrMatrix<f64>, x: &[f64], b: &[f64]) -> f64 {
    let ax = a.as_linear_operator().matvec(x).expect("matvec");
    let r: f64 = ax.iter().zip(b).map(|(p, q)| (p - q).powi(2)).sum();
    let s: f64 = b.iter().map(|q| q * q).sum();
    (r / s).sqrt()
}

fn right_hand_side(n: usize) -> Vec<f64> {
    (0..n).map(|i| ((i * i) % 17) as f64 - 4.0).collect()
}

/// Every solver of the crate for `-1, 2, -1`, whose inverse is known in closed
/// form: `x_i = i (n + 1 - i) / 2` for a right-hand side of ones.
#[test]
fn laplacian_of_every_order() {
    for n in [6, 40, 300] {
        let a = tridiagonal(n, -1.0, 2.0, -1.0);
        let op = a.as_linear_operator();
        let op = op.as_ref();
        let b = vec![1.0; n];
        let (rows, cols, data) = a.get_triplets();
        let sparse = CsrArray::from_triplets(&rows, &cols, &data, (n, n), false).expect("csr");
        let mut results: Vec<(&str, Vec<f64>, bool)> = Vec::new();
        let r = cgs(op, &b, CGSOptions::default()).expect("cgs");
        results.push(("cgs", r.x, r.converged));
        let r = bicg(op, &b, BiCGOptions::default()).expect("bicg");
        results.push(("bicg", r.x, r.converged));
        let r = bicgstab(op, &b, BiCGSTABOptions::default()).expect("bicgstab");
        results.push(("bicgstab", r.x, r.converged));
        let options = GMRESOptions {
            restart: 60,
            ..Default::default()
        };
        let r = gmres(op, &b, options).expect("gmres");
        results.push(("gmres", r.x, r.converged));
        let r = qmr(op, &b, QMROptions::default()).expect("qmr");
        results.push(("qmr", r.x, r.converged));
        let r = minres(op, &b, MINRESOptions::default()).expect("minres");
        results.push(("minres", r.x, r.converged));
        let options = GCROTOptions {
            tol: 1e-9,
            ..Default::default()
        };
        let r = gcrot(&sparse, &Array1::from(b.clone()).view(), None, options).expect("gcrot");
        results.push(("gcrot", r.x.to_vec(), r.converged));

        let config = IterativeSolverConfig::default();
        let bv = Array1::from(b.clone());
        let r = iterative_solvers::bicgstab(&a, &bv, &config, None).expect("bicgstab");
        results.push(("enhanced bicgstab", r.solution.to_vec(), r.converged));
        let r = iterative_solvers::gmres(&a, &bv, &config, 60, None).expect("gmres");
        results.push(("enhanced gmres", r.solution.to_vec(), r.converged));

        for (name, x, converged) in results {
            assert!(converged, "{name}, order {n}");
            assert!(relative_residual(&a, &x, &b) <= 1e-8, "{name}, order {n}");
            for (i, &xi) in x.iter().enumerate() {
                let exact = (i + 1) as f64 * (n - i) as f64 / 2.0;
                assert!(
                    (xi - exact).abs() <= 1e-4 * exact,
                    "{name}, order {n}, element {i}: {xi} for {exact}"
                );
            }
        }
    }
}

#[test]
fn nonsymmetric_matrix_with_reference_values() {
    // numpy.linalg.solve for the order 6 and the right-hand side -4, -3, 0, 5, 12, 4
    let exact = [
        -2.6186480097282723,
        -3.5220512428043986,
        -1.64108143915454,
        3.3453953961332186,
        9.642984060449784,
        8.392943677579398,
    ];
    let a = tridiagonal(6, -1.5, 2.2, -0.5);
    let op = a.as_linear_operator();
    let op = op.as_ref();
    let b = right_hand_side(6);
    let solutions = [
        cgs(op, &b, CGSOptions::default()).expect("cgs").x,
        bicg(op, &b, BiCGOptions::default()).expect("bicg").x,
        bicgstab(op, &b, BiCGSTABOptions::default())
            .expect("bicgstab")
            .x,
        gmres(op, &b, GMRESOptions::default()).expect("gmres").x,
        qmr(op, &b, QMROptions::default()).expect("qmr").x,
    ];
    for (k, x) in solutions.iter().enumerate() {
        for (xi, e) in x.iter().zip(&exact) {
            assert!((xi - e).abs() < 1e-7, "solver {k}: {xi} for {e}");
        }
    }
}

type Operator = Box<dyn LinearOperator<f64>>;

/// A preconditioner on either side must leave the solution as it is.
#[test]
fn preconditioners_on_both_sides() {
    let n = 50;
    let a = tridiagonal(n, -1.5, 3.0, -0.5);
    let op = a.as_linear_operator();
    let op = op.as_ref();
    let b = right_hand_side(n);
    let ilu = || -> Operator { Box::new(ILU0Preconditioner::new(&a).expect("ilu")) };
    let jacobi = || -> Operator { Box::new(JacobiPreconditioner::new(&a).expect("jacobi")) };
    let ssor = || -> Operator { Box::new(SSORPreconditioner::new(a.clone(), 1.2).expect("ssor")) };
    let sides: [(Option<Operator>, Option<Operator>); 5] = [
        (Some(ilu()), None),
        (None, Some(ilu())),
        (None, Some(jacobi())),
        (Some(ssor()), None),
        (None, None),
    ];
    for (k, (left, right)) in sides.into_iter().enumerate() {
        let check = |name: &str, r: IterationResult<f64>| {
            assert!(r.converged, "{name}, case {k}");
            assert!(relative_residual(&a, &r.x, &b) <= 1e-8, "{name}, case {k}");
            if k < 2 {
                // ILU(0) of a tridiagonal matrix is its LU factorisation.
                assert!(r.iterations <= 2, "{name}, case {k}: {}", r.iterations);
            }
        };
        // The options own the operators; hand the same pair to each solver.
        let options = BiCGOptions {
            left_preconditioner: left,
            right_preconditioner: right,
            ..Default::default()
        };
        let second = BiCGOptions {
            left_preconditioner: options.left_preconditioner.as_ref().map(|_| match k {
                3 => ssor(),
                _ => ilu(),
            }),
            right_preconditioner: options.right_preconditioner.as_ref().map(|_| match k {
                2 => jacobi(),
                _ => ilu(),
            }),
            ..Default::default()
        };
        let third = BiCGSTABOptions {
            left_preconditioner: options.left_preconditioner.as_ref().map(|_| match k {
                3 => ssor(),
                _ => ilu(),
            }),
            right_preconditioner: options.right_preconditioner.as_ref().map(|_| match k {
                2 => jacobi(),
                _ => ilu(),
            }),
            ..Default::default()
        };
        check("cgs", cgs(op, &b, options).expect("cgs"));
        check("bicg", bicg(op, &b, second).expect("bicg"));
        check("bicgstab", bicgstab(op, &b, third).expect("bicgstab"));
    }
}

/// `(M⁻ᵀ x, y) = (x, M⁻¹ y)`
#[test]
fn adjoint_preconditioners() {
    let n = 12;
    let a = tridiagonal(n, -1.5, 3.0, -0.5);
    let x = right_hand_side(n);
    let y: Vec<f64> = (0..n).map(|i| (i as f64 * 0.7).cos()).collect();
    let operators: [Operator; 2] = [
        Box::new(ILU0Preconditioner::new(&a).expect("ilu")),
        Box::new(SSORPreconditioner::new(a.clone(), 1.3).expect("ssor")),
    ];
    for m in operators {
        let p: f64 = m
            .rmatvec(&x)
            .expect("M⁻ᵀ x")
            .iter()
            .zip(&y)
            .map(|(a, b)| a * b)
            .sum();
        let q: f64 = m
            .matvec(&y)
            .expect("M⁻¹ y")
            .iter()
            .zip(&x)
            .map(|(a, b)| a * b)
            .sum();
        assert!((p - q).abs() < 1e-12 * p.abs().max(1.0));
    }
}

/// The size of the right-hand side must not decide whether a solver works.
#[test]
fn tiny_right_hand_side() {
    let a = tridiagonal(20, -1.0, 2.5, -0.8);
    let op = a.as_linear_operator();
    let op = op.as_ref();
    let b: Vec<f64> = right_hand_side(20).iter().map(|v| v * 1e-12).collect();
    let bicgstab_options = BiCGSTABOptions {
        atol: 0.0,
        ..Default::default()
    };
    let cgs_options = CGSOptions {
        atol: 0.0,
        ..Default::default()
    };
    let gmres_options = GMRESOptions {
        atol: 0.0,
        ..Default::default()
    };
    for r in [
        bicgstab(op, &b, bicgstab_options).expect("bicgstab"),
        cgs(op, &b, cgs_options).expect("cgs"),
        gmres(op, &b, gmres_options).expect("gmres"),
    ] {
        assert!(r.converged, "{}", r.message);
        assert!(relative_residual(&a, &r.x, &b) <= 1e-8);
    }
}

#[test]
fn gmres_ends_for_the_identity_and_reports_singular_systems() {
    let b = [1.0, 2.0, 3.0];
    let r = gmres(&IdentityOperator::new(3), &b, GMRESOptions::default()).expect("gmres");
    assert!(r.converged && r.iterations == 1);
    assert_eq!(r.x, b);

    let a = CsrMatrix::new(vec![1.0; 4], vec![0, 0, 1, 1], vec![0, 1, 0, 1], (2, 2))
        .expect("valid matrix");
    let op = a.as_linear_operator();
    let r = gmres(op.as_ref(), &[1.0, 2.0], GMRESOptions::default()).expect("gmres");
    assert!(!r.converged);
    // The least-squares residual of this system is [-1/2, 1/2].
    assert!((r.residual_norm - 0.5f64.sqrt()).abs() < 1e-12);
}
