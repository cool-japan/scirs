//! Results must not depend on the unit of the matrix: `inv` and others once called every matrix
//! with a small determinant singular.

use scirs2_core::ndarray::{array, s, Array1, Array2};
use scirs2_core::numeric::Complex;
use scirs2_linalg::indefinite::{bunch_kaufman, ldlt_solve};
use scirs2_linalg::matrix_calculus::matrix_derivatives::det_derivative;
use scirs2_linalg::matrix_functions::sylvester::solve_sylvester;
use scirs2_linalg::{
    cholesky, cond, det, eig, eigh, inv, lu, matrix_rank, qr, schur, solve, solve_multiple,
    solve_triangular, svd,
};

const UNITS: [f64; 7] = [1e-120, 1e-20, 1e-9, 1.0, 1e9, 1e20, 1e120];

fn matrix(n: usize) -> Array2<f64> {
    let a = array![
        [4.0, 1.0, 0.0, 2.0, -1.0],
        [1.0, 5.0, 2.0, 0.0, 1.0],
        [0.0, 2.0, 6.0, 1.0, 0.0],
        [2.0, 0.0, 1.0, 7.0, 3.0],
        [-1.0, 1.0, 0.0, 3.0, 8.0],
    ];
    a.slice(s![..n, ..n]).to_owned()
}

/// Exact inverses, from rational arithmetic
fn inverses() -> Vec<Array2<f64>> {
    vec![
        array![[0.25]],
        array![[5.0, -1.0], [-1.0, 4.0]] / 19.0,
        array![[26.0, -6.0, 2.0], [-6.0, 24.0, -8.0], [2.0, -8.0, 19.0]] / 98.0,
        array![
            [1129.0, -389.0, 216.0, -518.0, 384.0],
            [-389.0, 791.0, -307.0, 260.0, -245.0],
            [216.0, -307.0, 588.0, -207.0, 143.0],
            [-518.0, 260.0, -207.0, 722.0, -368.0],
            [384.0, -245.0, 143.0, -368.0, 555.0],
        ] / 2707.0,
    ]
}

fn assert_close(found: &Array2<f64>, expected: &Array2<f64>, what: &str) {
    let largest = expected.iter().fold(0.0_f64, |m, x| m.max(x.abs()));
    for (x, y) in found.iter().zip(expected) {
        assert!(
            (x - y).abs() <= 1e-14 * largest,
            "{what}: {found} {expected}"
        );
    }
}

#[test]
fn inverse_and_solutions() {
    for inverse in inverses() {
        let n = inverse.nrows();
        for unit in UNITS {
            let what = format!("size {n}, unit {unit}");
            let a = matrix(n) * unit;
            let found = inv(&a.view(), None).unwrap_or_else(|e| panic!("{what}: {e}"));
            assert_close(&(found * unit), &inverse, &what);

            let b = Array2::from_shape_fn((n, 2), |(i, j)| (i + 2 * j) as f64 - 1.5);
            let expected = inverse.dot(&b);
            let x = solve_multiple(&a.view(), &b.view(), None).expect("solve_multiple");
            assert_close(&(x * unit), &expected, &what);
            let x = solve(&a.view(), &b.column(1), None).expect("solve") * unit;
            assert_close(
                &x.insert_axis(scirs2_core::ndarray::Axis(1)),
                &expected.slice(s![.., 1..]).to_owned(),
                &what,
            );
        }
    }
}

/// Rows and columns with units of their own
#[test]
fn units_of_rows_and_columns() {
    for inverse in inverses() {
        let n = inverse.nrows();
        let unit = |i: usize| 10_f64.powi([12, -15, 3, 20, -9][i]);
        let a = Array2::from_shape_fn((n, n), |(i, j)| matrix(n)[[i, j]] * unit(i));
        let found = inv(&a.view(), None).expect("rows");
        let found = Array2::from_shape_fn((n, n), |(i, j)| found[[i, j]] * unit(j));
        assert_close(&found, &inverse, "rows");
        let a = Array2::from_shape_fn((n, n), |(i, j)| matrix(n)[[i, j]] * unit(j));
        let found = inv(&a.view(), None).expect("columns");
        let found = Array2::from_shape_fn((n, n), |(i, j)| found[[i, j]] * unit(i));
        assert_close(&found, &inverse, "columns");
    }
}

/// A matrix of rank one or two is singular in every unit, also if rounding hides it.
#[test]
fn singular_matrices() {
    for n in [2, 3, 5, 8] {
        for unit in UNITS {
            let u = |i: usize| 0.1 * (i as f64 + 1.0);
            let a = Array2::from_shape_fn((n, n), |(i, j)| {
                (u(i) * (0.3 + 0.7 * j as f64) + if n > 2 { 0.2 * j as f64 } else { 0.0 }) * unit
            });
            assert!(inv(&a.view(), None).is_err(), "inv {n} {unit}");
            let b = Array1::from_elem(n, 1.0);
            assert!(solve(&a.view(), &b.view(), None).is_err(), "{n} {unit}");
        }
    }
}

#[test]
fn factorisations() {
    for unit in UNITS {
        let a = matrix(5) * unit;
        let (p, l, u) = lu(&a.view(), None).expect("lu");
        assert_close(&l.dot(&u), &p.dot(&a), "lu");
        let (q, r) = qr(&a.view(), None).expect("qr");
        assert_close(&q.dot(&r), &a, "qr");
        assert_close(&q.t().dot(&q), &Array2::eye(5), "orthogonal");
        let l = cholesky(&a.view(), None).expect("cholesky");
        assert_close(&l.dot(&l.t()), &a, "cholesky");

        let right = array![1.0, 2.0, 3.0, 4.0, 5.0];
        let x = solve_triangular(&r.view(), &q.t().dot(&right).view(), false, false);
        let x = x.expect("triangular");
        assert_close(
            &(x * unit).insert_axis(scirs2_core::ndarray::Axis(1)),
            &(inverses()[3].dot(&right)).insert_axis(scirs2_core::ndarray::Axis(1)),
            "solve_triangular",
        );
        let factors = bunch_kaufman(&a).expect("bunch_kaufman");
        let x = ldlt_solve(&factors, &right).expect("ldlt_solve");
        assert_close(
            &(x * unit).insert_axis(scirs2_core::ndarray::Axis(1)),
            &(inverses()[3].dot(&right)).insert_axis(scirs2_core::ndarray::Axis(1)),
            "ldlt_solve",
        );
    }
}

#[test]
fn derivative_of_the_determinant() {
    // The matrix of the cofactors
    let cofactors = inverses()[2].clone() * 98.0;
    for unit in [1e-20, 1.0, 1e20] {
        let a = matrix(3) * unit;
        assert!((det(&a.view(), None).expect("det") / unit.powi(3) - 98.0).abs() < 1e-11);
        let found = det_derivative(&a.view()).expect("derivative") / (unit * unit);
        assert_close(&found, &cofactors, "cofactors");
    }
}

/// Matrices with complex eigenvalues, so that the Schur form has blocks
#[test]
fn sylvester_equation() {
    let a = array![[1.0, 2.0, 0.5], [-3.0, 1.0, 0.0], [0.2, 0.1, 4.0]];
    let b = array![[2.0, -1.0], [1.5, 3.0]];
    let x = array![[1.0_f64, 2.0], [-1.0, 0.5], [3.0, -2.0]];
    for unit in [1e-20, 1e-9, 1.0, 1e9, 1e20] {
        let (a, b) = (&a * unit, &b * unit);
        let c = a.dot(&x) + x.dot(&b);
        let found = solve_sylvester(&a.view(), &b.view(), &c.view())
            .unwrap_or_else(|e| panic!("{unit}: {e}"));
        for (found, expected) in found.iter().zip(&x) {
            assert!(
                (found - expected).abs() < 1e-12,
                "{unit}: {found} {expected}"
            );
        }
    }
}

/// Eigenvalues 1 +- 2i and 3, in every unit
#[test]
fn eigenvalues_and_singular_values() {
    let a = array![[1.0, 2.0, 1.0], [-2.0, 1.0, 5.0], [0.0, 0.0, 3.0_f64]];
    // NumPy: numpy.linalg.svd(a)[1]
    let singular = [6.232290404130, 2.236067977500, 1.076362540496];
    for unit in UNITS {
        let scaled = &a * unit;
        let (values, _) = eig(&scaled.view(), None).expect("eig");
        let mut found: Vec<(f64, f64)> =
            values.iter().map(|z| (z.re / unit, z.im / unit)).collect();
        found.sort_by(|x, y| x.1.total_cmp(&y.1));
        for (x, y) in found.iter().zip([(1.0, -2.0), (3.0, 0.0), (1.0, 2.0)]) {
            assert!(
                (x.0 - y.0).abs() + (x.1 - y.1).abs() < 1e-12,
                "{unit}: {found:?}"
            );
        }

        let (u, s, vt) = svd(&scaled.view(), false, None).expect("svd");
        for (x, y) in s.iter().zip(singular) {
            assert!((x / unit - y).abs() < 1e-11, "{unit}: {s}");
        }
        assert_close(&u.dot(&Array2::from_diag(&s)).dot(&vt), &scaled, "svd");
        let (values, vectors) = eigh(&(matrix(5) * unit).view(), None).expect("eigh");
        let product = vectors.dot(&Array2::from_diag(&values)).dot(&vectors.t());
        assert_close(&product, &(matrix(5) * unit), "eigh");

        let (q, t) = schur(&scaled.view()).expect("schur");
        assert_close(&q.dot(&t).dot(&q.t()), &scaled, "schur");
        assert!(
            (t[[2, 0]].abs() + t[[2, 1]].abs()) < 1e-12 * unit,
            "{unit}: {t}"
        );
        assert_eq!(matrix_rank(&scaled.view(), None, None).expect("rank"), 3);
        assert!((cond(&scaled.view(), None, None).expect("cond") - 5.790140561).abs() < 1e-5);
    }
}

/// Eigenvalues close to each other, and equal ones: the iteration without a shift stands still.
#[test]
fn close_eigenvalues() {
    for n in 1..8 {
        for gap in [0.0, 1e-9, 1e-3, 0.02] {
            // `h diag h` with a reflection `h`
            let h = Array2::from_shape_fn((n, n), |(i, j)| {
                f64::from(u8::from(i == j)) - 2.0 / n as f64
            });
            let expected = Array1::from_shape_fn(n, |i| 1.0 + gap * i as f64);
            let a = h.dot(&Array2::from_diag(&expected)).dot(&h);
            for (name, (values, vectors)) in [
                ("eigh", eigh(&a.view(), None).expect("eigh")),
                (
                    "advanced_precision_eig",
                    scirs2_linalg::advanced_precision_eig(&a.view(), 1e-12).expect("eigenvalues"),
                ),
                (
                    "lapack_accelerated::eigh",
                    scirs2_linalg::lapack_accelerated::eigh(&a.view()).expect("eigh"),
                ),
            ] {
                let mut sorted = values.to_vec();
                sorted.sort_by(f64::total_cmp);
                for (x, y) in sorted.iter().zip(&expected) {
                    assert!((x - y).abs() < 1e-13, "{name} {n} {gap}: {values}");
                }
                let residual = a.dot(&vectors) - &vectors * &values;
                assert!(residual.iter().all(|x| x.abs() < 1e-13), "{name} {n} {gap}");
                let gram = vectors.t().dot(&vectors) - Array2::<f64>::eye(n);
                assert!(gram.iter().all(|x| x.abs() < 1e-13), "{name} {n} {gap}");
            }
        }
    }
}

/// `scipy.linalg.eig(a, b)`: a pair of complex eigenvalues, and one infinite for a singular `b`
#[test]
fn pairs_of_matrices() {
    use scirs2_linalg::generalized_eigen::gen_eig_general;
    use scirs2_linalg::pencil::gen_eig;
    let a = array![[1.0, 2.0, 0.5], [-3.0, 1.0, 0.4], [0.2, 0.1, 4.0]];
    let b = array![[2.0, 0.3, 0.0], [0.1, 1.5, 0.2], [0.0, -0.4, 1.0]];
    let singular = array![[2.0, 0.3, 0.0], [0.1, 1.5, 0.2], [4.2, 3.6, 0.4]];
    for (b, expected) in [
        (
            &b,
            [
                (0.7163673766844798, -1.3488941824332186),
                (0.7163673766844798, 1.3488941824332186),
                (3.8171055022220948, 0.0),
            ],
        ),
        (
            &singular,
            [
                (0.7587469932210797, -1.5721121981817345),
                (0.7587469932210799, 1.5721121981817343),
                (f64::INFINITY, 0.0),
            ],
        ),
    ] {
        let check = |name: &str, values: Vec<(f64, f64)>| {
            let mut found = values;
            found.sort_by(|x, y| x.0.total_cmp(&y.0).then(x.1.total_cmp(&y.1)));
            for (x, y) in found.iter().zip(expected) {
                let close = |x: f64, y: f64| x == y || (x - y).abs() < 1e-12 * (1.0 + y.abs());
                assert!(close(x.0, y.0) && close(x.1, y.1), "{name}: {found:?}");
            }
        };
        let (values, vectors) =
            scirs2_linalg::eig_gen(&a.view(), &b.view(), None).expect("eig_gen");
        check("eig_gen", values.iter().map(|z| (z.re, z.im)).collect());
        for (value, x) in values.iter().zip(vectors.columns()) {
            if value.re.is_finite() {
                for i in 0..3 {
                    let left = (0..3).map(|j| x[j] * a[[i, j]]).sum::<Complex<f64>>();
                    let right = (0..3).map(|j| x[j] * b[[i, j]]).sum::<Complex<f64>>();
                    let error = (left - right * value).norm();
                    assert!(error < 1e-12, "{value} {error:e} {vectors}");
                }
            }
        }
        let found = gen_eig(&a.view(), &b.view()).expect("gen_eig").eigenvalues;
        check("gen_eig", found.iter().map(|z| (z.re, z.im)).collect());
        let found = gen_eig_general(&a.view(), &b.view()).expect("gen_eig_general");
        check(
            "gen_eig_general",
            (found.eigenvalues_re.iter().copied())
                .zip(found.eigenvalues_im.iter().copied())
                .collect(),
        );

        let (q, s, t, z) = scirs2_linalg::qz(&a.view(), &b.view()).expect("qz");
        assert_close(&q.dot(&s).dot(&z.t()), &a, "qz, a");
        assert_close(&q.dot(&t).dot(&z.t()), b, "qz, b");
        assert_close(&q.dot(&q.t()), &Array2::eye(3), "qz, q");
        assert_close(&z.dot(&z.t()), &Array2::eye(3), "qz, z");
        assert_eq!((t[[1, 0]], t[[2, 0]], t[[2, 1]]), (0.0, 0.0, 0.0));
        assert_eq!(s[[2, 0]], 0.0);
    }
    // `a - s b` is singular for every `s`.
    let zero_row = array![[1.0, 2.0], [0.0, 0.0]];
    assert!(scirs2_linalg::eig_gen(&zero_row.view(), &zero_row.view(), None).is_err());
}

/// The polar factor of a singular matrix
#[test]
fn polar_of_a_singular_matrix() {
    let a = array![[1.0, 2.0, 3.0], [4.0, 5.0, 6.0], [7.0, 8.0, 9.0]];
    let polar = scirs2_linalg::decomposition_enhanced::polar_decomp_svd(&a.view()).expect("polar");
    assert_close(&polar.u.dot(&polar.u.t()), &Array2::eye(3), "orthogonal");
    assert_close(&polar.u.dot(&polar.h), &a, "polar");
    let polar = scirs2_linalg::decomposition_enhanced::polar_decomp_halley(&a.view(), 100, 1e-14)
        .expect("polar");
    assert_close(&polar.u.dot(&polar.h), &a, "polar, Halley");
}

/// Eigenvectors of matrices with several pairs of complex eigenvalues, equal eigenvalues, and
/// eigenvalues of the same absolute value (at which the iteration without a shift stands still)
#[test]
fn eigenvectors_of_general_matrices() {
    let mut matrices = vec![
        array![[0.0, 1.0], [-2.0, 0.0]],
        array![[2.0, 0.0], [0.0, 2.0]],
        // A cyclic permutation: the third roots of one
        array![[0.0, 1.0, 0.0], [0.0, 0.0, 1.0], [1.0, 0.0, 0.0]],
        // Eigenvalues 1, 1 and 2
        array![[1.0, 0.0, 0.0], [1.0, 2.0, 0.0], [-3.0, 0.0, 1.0]],
    ];
    for n in [3, 6, 10, 25] {
        matrices.push(Array2::from_shape_fn((n, n), |(i, j)| {
            ((3 * i + 7 * j * j + i * j) as f64).sin()
        }));
    }
    for a in matrices {
        let n = a.nrows();
        let (values, vectors) = eig(&a.view(), None).expect("eig");
        let trace: Complex<f64> = values.iter().sum();
        assert!((trace - a.diag().sum()).norm() < 1e-12 * n as f64);
        for (value, x) in values.iter().zip(vectors.columns()) {
            let length: f64 = x.iter().map(|z| z.norm_sqr()).sum();
            assert!((length - 1.0).abs() < 1e-13);
            for i in 0..n {
                let left: Complex<f64> = (0..n).map(|j| x[j] * a[[i, j]]).sum();
                let error = (left - value * x[i]).norm();
                assert!(error < 1e-12 * n as f64, "{n}, {value}: {error:e}\n{a}");
            }
        }
    }
}

/// The solvers for bands and for a few eigenvalues against `eigh` of the full matrix and the
/// definition. `numpy.linalg.eigvalsh` of the matrix of 9 rows gives the values of the first check.
#[test]
fn solvers_for_symmetric_structures() {
    use scirs2_linalg::eigen_specialized as e;
    for (n, width) in [(9, 1), (9, 2), (30, 3), (30, 1)] {
        let a = Array2::from_shape_fn((n, n), |(i, j)| {
            let (i, j) = (i.min(j), i.max(j));
            if j - i <= width {
                ((3 * i * i + 5 * j) as f64).cos() * 4.0
            } else {
                0.0
            }
        });
        let right = |name: &str, values: &Array1<f64>, x: &Array2<f64>, all: bool| {
            let residual = a.dot(x) - x * values;
            let error = residual.iter().fold(0.0_f64, |m, r| m.max(r.abs()));
            assert!(error < 1e-12 * n as f64, "{name} {n} {width}: {error:e}");
            let gram = x.t().dot(x) - Array2::<f64>::eye(values.len());
            assert!(gram.iter().all(|r| r.abs() < 1e-12 * n as f64), "{name}");
            if all {
                assert!((values.sum() - a.diag().sum()).abs() < 1e-11, "{name}");
                assert!(
                    values.windows(2).into_iter().all(|w| w[0] <= w[1]),
                    "{name}"
                );
            }
        };
        let v = a.view();
        let (values, x) = e::banded_eigh(&v, width).expect("band");
        right("banded_eigh", &values, &x, true);
        if n == 9 && width == 2 {
            assert!((values[0] + 8.439268678910341).abs() < 1e-12, "{values}");
            assert!((values[8] - 9.33928548592113).abs() < 1e-12, "{values}");
        }
        let (found, x) = e::banded::banded_eigh(&v, width).expect("band");
        right("banded::banded_eigh", &found, &x, true);
        let (found, x) = e::symmetric::symmetric_eigh(&v).expect("symmetric");
        right("symmetric_eigh", &found, &x, true);
        if width == 1 {
            let below = Array1::from_shape_fn(n - 1, |i| a[[i + 1, i]]);
            let diagonal = a.diag();
            let (found, x) = e::tridiagonal_eigh(&diagonal, &below.view()).expect("tri");
            right("tridiagonal_eigh", &found, &x, true);
            let (found, x) =
                e::tridiagonal::tridiagonal_eigh(&diagonal, &below.view()).expect("tri");
            right("tridiagonal::tridiagonal_eigh", &found, &x, true);
        }
        let (found, x) = e::smallest_k_eigh(&v, 6, 1000, 1e-12).expect("six");
        right("smallest_k_eigh", &found, &x, false);
        let (inner, x) = e::sparse::smallest_k_eigh(&v, 6, 100_000, 1e-12).expect("six");
        right("sparse::smallest_k_eigh", &inner, &x, false);
        let (large, x) = e::largest_k_eigh(&v, 6, 1000, 1e-12).expect("six");
        right("largest_k_eigh", &large, &x, false);
        for i in 0..6 {
            assert!((found[i] - values[i]).abs() < 1e-11);
            assert!((inner[i] - values[i]).abs() < 1e-11);
            assert!((large[i] - values[n - 1 - i]).abs() < 1e-11);
        }
    }
    // A repeated eigenvalue is found as often as it is there.
    let twice = Array2::from_diag(&array![5.0, 5.0, 5.0, 1.0, 0.0, 2.0]);
    let (values, _) = e::largest_k_eigh(&twice.view(), 3, 100, 1e-12).expect("three");
    assert_eq!(values, array![5.0, 5.0, 5.0]);
}

/// Of `[[2, 1], [1, 2]]` the vectors are `(1, 1)` and `(1, -1)`: the derivatives in the direction `V`
/// are `(V11 + V22) / 2 +- V12`.
#[test]
fn derivatives_of_eigenvalues() {
    use scirs2_linalg::matrix_calculus::matrix_derivatives::eigenvalue_derivatives;
    let direction = array![[0.5_f64, 2.0], [2.0, -1.5]];
    let slopes = eigenvalue_derivatives(&array![[2.0, 1.0], [1.0, 2.0]].view(), &direction.view());
    let slopes = slopes.expect("symmetric");
    assert!(
        (slopes[0] - 1.5).abs() < 1e-14 && (slopes[1] + 2.5).abs() < 1e-14,
        "{slopes}"
    );
    // Of the identity they are the eigenvalues of the direction itself.
    let slopes = eigenvalue_derivatives(&Array2::eye(2).view(), &direction.view()).expect("I");
    assert!(
        (slopes[0] - (-0.5 + 5.0_f64.sqrt())).abs() < 1e-14,
        "{slopes}"
    );
}
