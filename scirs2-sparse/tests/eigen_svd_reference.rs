//! Eigenvalues and singular values against closed forms and values of LAPACK
//! (numpy.linalg, scipy.linalg).

use scirs2_core::ndarray::{Array1, Array2};
use scirs2_core::numeric::Complex;
use scirs2_sparse::csgraph::algebraic_connectivity;
use scirs2_sparse::csr_array::CsrArray;
use scirs2_sparse::linalg::*;
use scirs2_sparse::sym_csr::SymCsrMatrix;
use std::f64::consts::PI;

fn laplacian(n: usize) -> CsrArray<f64> {
    tridiagonal(n, -1.0, 2.0, -1.0)
}

fn tridiagonal(n: usize, below: f64, diagonal: f64, above: f64) -> CsrArray<f64> {
    let (mut rows, mut cols, mut data) = (vec![], vec![], vec![]);
    for i in 0..n {
        for (j, v) in [(i.wrapping_sub(1), below), (i, diagonal), (i + 1, above)] {
            if j < n {
                rows.push(i);
                cols.push(j);
                data.push(v);
            }
        }
    }
    CsrArray::from_triplets(&rows, &cols, &data, (n, n), false).expect("matrix")
}

fn symmetric_tridiagonal(n: usize, diagonal: f64, beside: f64) -> SymCsrMatrix<f64> {
    let (mut data, mut indices, mut indptr) = (vec![], vec![], vec![0]);
    for i in 0..n {
        if i > 0 {
            data.push(beside);
            indices.push(i - 1);
        }
        data.push(diagonal);
        indices.push(i);
        indptr.push(data.len());
    }
    SymCsrMatrix::new(data, indptr, indices, (n, n)).expect("matrix")
}

/// Eigenvalues of the second difference, ascending.
fn exact(n: usize) -> Vec<f64> {
    (1..=n)
        .map(|k| 2.0 - 2.0 * (PI * k as f64 / (n + 1) as f64).cos())
        .collect()
}

fn assert_close(found: &Array1<f64>, expected: &[f64], tolerance: f64) {
    assert_eq!(found.len(), expected.len());
    for (f, e) in found.iter().zip(expected) {
        assert!(
            (f - e).abs() <= tolerance,
            "{found} instead of {expected:?}"
        );
    }
}

fn tight() -> Option<LanczosOptions> {
    Some(LanczosOptions {
        tol: 1e-11,
        ..LanczosOptions::default()
    })
}

/// `||A x - λ x||` and the orthogonality, computed from the definition.
fn check_vectors(n: usize, values: &Array1<f64>, vectors: &Array2<f64>) {
    for (k, x) in vectors.columns().into_iter().enumerate() {
        for i in 0..n {
            let mut r = (2.0 - values[k]) * x[i];
            if i > 0 {
                r -= x[i - 1];
            }
            if i + 1 < n {
                r -= x[i + 1];
            }
            assert!(r.abs() < 1e-9);
        }
        for (l, y) in vectors.columns().into_iter().enumerate() {
            let expected = if k == l { 1.0 } else { 0.0 };
            assert!((x.dot(&y) - expected).abs() < 1e-11);
        }
    }
}

#[test]
fn eigsh_finds_every_end_of_the_spectrum() {
    for n in [6, 40, 300] {
        let matrix = symmetric_tridiagonal(n, 2.0, -1.0);
        let mut ascending = exact(n);
        for which in ["SA", "SM"] {
            let r = eigsh(&matrix, Some(4), Some(which), tight()).expect(which);
            assert!(r.converged, "{which} {n}");
            assert_close(&r.eigenvalues, &ascending[..4], 1e-12);
            check_vectors(n, &r.eigenvalues, &r.eigenvectors.expect("vectors"));
        }
        ascending.reverse();
        for which in ["LA", "LM"] {
            let r = eigsh(&matrix, Some(4), Some(which), tight()).expect(which);
            assert!(r.converged, "{which} {n}");
            assert_close(&r.eigenvalues, &ascending[..4], 1e-12);
            check_vectors(n, &r.eigenvalues, &r.eigenvectors.expect("vectors"));
        }
    }
}

#[test]
fn eigsh_with_the_default_tolerance() {
    let r = eigsh(&symmetric_tridiagonal(40, 2.0, -1.0), Some(3), None, None).expect("eigsh");
    let mut expected = exact(40);
    expected.reverse();
    assert!(r.converged);
    assert_close(&r.eigenvalues, &expected[..3], 1e-10);
}

#[test]
fn lm_mixes_both_ends() {
    // The eigenvalues are ±2cos(πk/(n+1)) + 0.01.
    let n = 50;
    let r = eigsh(
        &symmetric_tridiagonal(n, 0.01, 1.0),
        Some(4),
        Some("LM"),
        tight(),
    )
    .expect("LM");
    let c = |k: f64| 2.0 * (PI * k / (n + 1) as f64).cos();
    assert_close(
        &r.eigenvalues,
        &[c(1.0) + 0.01, c(2.0) + 0.01, 0.01 - c(1.0), c(3.0) + 0.01],
        1e-11,
    );
}

#[test]
fn multiple_eigenvalues_are_all_found() {
    // The second difference on a 12 x 12 grid: λ_i + λ_j, mostly double.
    let m = 12;
    let (mut data, mut indices, mut indptr) = (vec![], vec![], vec![0]);
    for i in 0..m * m {
        if i >= m {
            data.push(-1.0);
            indices.push(i - m);
        }
        if i % m > 0 {
            data.push(-1.0);
            indices.push(i - 1);
        }
        data.push(4.0);
        indices.push(i);
        indptr.push(data.len());
    }
    let grid = SymCsrMatrix::new(data, indptr, indices, (m * m, m * m)).expect("matrix");
    let one = exact(m);
    let mut expected: Vec<f64> = one
        .iter()
        .flat_map(|a| one.iter().map(move |b| a + b))
        .collect();
    expected.sort_by(f64::total_cmp);
    let r = eigsh(&grid, Some(6), Some("SA"), tight()).expect("SA");
    assert_close(&r.eigenvalues, &expected[..6], 1e-10);
    let r = eigsh(&grid, Some(6), Some("SM"), tight()).expect("SM");
    assert_close(&r.eigenvalues, &expected[..6], 1e-10);

    // The identity has a single eigenvalue.
    let n = 30;
    let identity =
        SymCsrMatrix::new(vec![1.0; n], (0..=n).collect(), (0..n).collect(), (n, n)).expect("I");
    let r = eigsh(&identity, Some(5), Some("LA"), tight()).expect("LA");
    assert!(r.converged);
    assert_close(&r.eigenvalues, &[1.0; 5], 1e-13);
}

#[test]
fn sm_of_a_singular_matrix() {
    // The Laplacian of a path has the eigenvalues 2 - 2cos(πk/n), k >= 0.
    let n = 50;
    let (mut rows, mut cols) = (vec![], vec![]);
    for i in 0..n - 1 {
        rows.extend([i, i + 1]);
        cols.extend([i + 1, i]);
    }
    let path =
        CsrArray::from_triplets(&rows, &cols, &vec![1.0; rows.len()], (n, n), false).expect("path");
    let connectivity: f64 = algebraic_connectivity(&path, false).expect("connectivity");
    assert!((connectivity - 0.003946543143456882).abs() < 1e-13);
}

#[test]
fn shift_invert_finds_what_is_close() {
    let matrix = symmetric_tridiagonal(100, 2.0, -1.0);
    let mut expected = exact(100);
    for sigma in [0.5, 1.3, 2.1, 5.0] {
        expected.sort_by(|a, b| (a - sigma).abs().total_cmp(&(b - sigma).abs()));
        let r = eigsh_shift_invert(&matrix, sigma, Some(3), None, tight()).expect("shift");
        assert!(r.converged);
        assert_close(&r.eigenvalues, &expected[..3], 1e-11);
    }
    // Transformations that keep the eigenvalues, with other orders.
    for mode in ["buckling", "cayley"] {
        let r = eigsh_shift_invert_enhanced(&matrix, 0.5, Some(3), None, Some(mode), None, tight())
            .expect(mode);
        for lambda in &r.eigenvalues {
            assert!(
                expected.iter().any(|e| (e - lambda).abs() < 1e-10),
                "{mode}: {lambda}"
            );
        }
    }
    // An eigenvalue as the shift.
    let two = SymCsrMatrix::new(vec![1.0, 2.0], vec![0, 1, 2], vec![0, 1], (2, 2)).expect("D");
    assert!(eigsh_shift_invert(&two, 2.0, Some(1), None, None).is_err());
}

#[test]
fn eigs_of_symmetric_and_unsymmetric_matrices() {
    let mut expected = exact(40);
    expected.reverse();
    let r = eigs(&laplacian(40), Some(3), Some("LM"), tight()).expect("symmetric");
    assert!(r.converged);
    assert_close(&r.eigenvalues, &expected[..3], 1e-12);

    // 2.2 + 2 sqrt(0.96) cos(πk/41)
    let matrix = tridiagonal(40, -1.2, 2.2, -0.8);
    let value = |k: usize| 2.2 + 3.84f64.sqrt() * (PI * k as f64 / 41.0).cos();
    let r = eigs(&matrix, Some(3), Some("LR"), tight()).expect("unsymmetric");
    assert!(r.converged);
    assert_close(&r.eigenvalues, &[value(1), value(2), value(3)], 1e-9);
    let r = eigs(&matrix, Some(2), Some("SM"), tight()).expect("unsymmetric");
    assert_close(&r.eigenvalues, &[value(40), value(39)], 1e-9);
    assert!(r.residuals.iter().all(|&x| x < 1e-9));
}

fn general(n: usize) -> CsrArray<f64> {
    let (mut rows, mut cols, mut data) = (vec![], vec![], vec![]);
    for i in 0..n {
        for (j, v) in [
            (i, (i % 7 + 1) as f64),
            ((i + 1) % n, -2.0),
            ((7 * i + 3) % n, 0.5),
        ] {
            rows.push(i);
            cols.push(j);
            data.push(v);
        }
    }
    CsrArray::from_triplets(&rows, &cols, &data, (n, n), true).expect("matrix")
}

#[test]
fn complex_eigenvalues() {
    let matrix = general(60);
    let pair = |re: f64, im: f64| [Complex::new(re, im), Complex::new(re, -im)];
    let real = |re: f64| vec![Complex::new(re, 0.0)];
    let large = [
        real(7.289231336008806),
        pair(7.185567210604319, 0.2632140907408572).to_vec(),
        real(7.085805257332664),
    ]
    .concat();
    let a = pair(0.8232620040285381, 0.07012384646314034);
    let b = pair(0.9849338333830727, 0.10918396940428816);
    let c = pair(0.9326927880335459, 0.4661693692540685);
    let d = pair(4.8490507676139565, 1.3108603210917913);
    let e = pair(3.3880210916355766, 1.174973020438588);
    for (which, expected) in [
        ("LM", large.clone()),
        ("LR", large),
        ("SM", [a, b].concat()),
        ("SR", [a, c].concat()),
        ("LI", [d, e].concat()),
    ] {
        let r = eigs_complex(&matrix, Some(4), Some(which), tight()).expect(which);
        assert!(r.converged, "{which}");
        for (f, e) in r.eigenvalues.iter().zip(&expected) {
            assert!((f - e).norm() < 1e-9, "{which}: {f} instead of {e}");
        }
        assert!(r.residuals.iter().all(|&x| x < 1e-8), "{which}");
    }
    // Real numbers cannot hold this; say so.
    let error = eigs(&matrix, Some(3), Some("LM"), None).expect_err("complex");
    assert!(error.to_string().contains("eigs_complex"));
}

#[test]
fn generalized_problem_of_finite_elements() {
    // Stiffness and mass matrix: 6 (1 - c) / (2 + c) with c = cos(πk/(n+1)).
    let n = 30;
    let a = symmetric_tridiagonal(n, 2.0, -1.0);
    let b = symmetric_tridiagonal(n, 2.0 / 3.0, 1.0 / 6.0);
    let value = |k: usize| {
        let c = (PI * k as f64 / (n + 1) as f64).cos();
        6.0 * (1.0 - c) / (2.0 + c)
    };
    let r = eigsh_generalized(&a, &b, Some(3), Some("LA"), tight()).expect("LA");
    assert!(r.converged);
    assert_close(&r.eigenvalues, &[value(30), value(29), value(28)], 1e-10);
    for which in ["SA", "SM"] {
        let r = eigsh_generalized(&a, &b, Some(3), Some(which), tight()).expect(which);
        assert_close(&r.eigenvalues, &[value(1), value(2), value(3)], 1e-10);
    }
    for mode in ["standard", "cayley", "buckling"] {
        let r =
            eigsh_generalized_enhanced(&a, &b, Some(3), Some("LM"), Some(mode), Some(5.0), tight())
                .expect(mode);
        assert_close(
            &r.eigenvalues,
            &[4.891303449099601, 5.541377597408503, 4.289551007977404],
            1e-10,
        );
        // Normalised in the norm of B, or of A for "buckling".
        let x = r.eigenvectors.expect("vectors");
        let (d, o) = if mode == "buckling" {
            (2.0, -1.0)
        } else {
            (2.0 / 3.0, 1.0 / 6.0)
        };
        let mut norm = 0.0;
        for i in 0..n {
            norm += d * x[[i, 0]] * x[[i, 0]];
            if i > 0 {
                norm += 2.0 * o * x[[i, 0]] * x[[i - 1, 0]];
            }
        }
        assert!((norm - 1.0).abs() < 1e-10, "{mode}: {norm}");
    }
    let indefinite = symmetric_tridiagonal(n, 1.0, 1.0);
    assert!(eigsh_generalized(&a, &indefinite, Some(3), Some("LA"), None).is_err());
}

#[test]
fn svds_of_every_order_and_method() {
    for n in [6, 40, 120] {
        let matrix = laplacian(n);
        let mut expected = exact(n);
        expected.reverse();
        for method in [
            SVDMethod::Lanczos,
            SVDMethod::Power,
            SVDMethod::CrossApproximation,
        ] {
            let options = SVDOptions {
                method,
                ..SVDOptions::default()
            };
            let r = svds(&matrix, Some(3), Some(options)).expect("svds");
            assert!(r.converged);
            assert_close(&r.s, &expected[..3], 1e-12);
        }
    }
}

#[test]
fn svds_of_a_rectangular_matrix() {
    let (m, n) = (30, 18);
    let entry = |i: usize, j: usize| {
        if (i + 2 * j).is_multiple_of(3) {
            ((i * 7 + j * 13 + i * j) % 11) as f64 - 5.0
        } else {
            0.0
        }
    };
    let (mut rows, mut cols, mut data) = (vec![], vec![], vec![]);
    for i in 0..m {
        for j in 0..n {
            if entry(i, j) != 0.0 {
                rows.push(i);
                cols.push(j);
                data.push(entry(i, j));
            }
        }
    }
    let tall = CsrArray::from_triplets(&rows, &cols, &data, (m, n), false).expect("matrix");
    let wide = CsrArray::from_triplets(&cols, &rows, &data, (n, m), false).expect("matrix");
    let expected = [
        15.59615693,
        14.98434589,
        13.84379265,
        13.29937858,
        11.9908481,
    ];
    for (matrix, transposed) in [(&tall, false), (&wide, true)] {
        let r = svds(matrix, Some(5), None).expect("svds");
        assert!(r.converged);
        assert_close(&r.s, &expected, 1e-8);
        let (u, vt) = (r.u.expect("u"), r.vt.expect("vt"));
        // A v = s u
        for k in 0..5 {
            for i in 0..u.nrows() {
                let av: f64 = (0..vt.ncols())
                    .map(|j| {
                        let a = if transposed { entry(j, i) } else { entry(i, j) };
                        a * vt[[k, j]]
                    })
                    .sum();
                assert!((av - r.s[k] * u[[i, k]]).abs() < 1e-11);
            }
        }
        // A sketch of the full rank is exact.
        let options = SVDOptions {
            k: 5,
            method: SVDMethod::Randomized,
            n_oversamples: 13,
            ..SVDOptions::default()
        };
        let r = svds(matrix, Some(5), Some(options)).expect("randomized");
        assert!(r.converged);
        assert_close(&r.s, &expected, 1e-8);
    }
    // All singular values, the last ones of a matrix that is not of full rank.
    let rank_one = CsrArray::from_triplets(
        &[0, 0, 1, 1, 2, 2],
        &[0, 2, 0, 2, 0, 2],
        &[1.0, 2.0, 2.0, 4.0, 3.0, 6.0],
        (3, 3),
        false,
    )
    .expect("matrix");
    let r = svds(&rank_one, Some(2), None).expect("rank one");
    assert_close(&r.s, &[70f64.sqrt(), 0.0], 1e-14);
}

#[test]
fn power_iteration_does_not_stop_at_another_eigenvalue() {
    // The start vector e1 of old is an eigenvector of this matrix.
    let d = SymCsrMatrix::new(
        vec![1.0_f64, 5.0, 2.0],
        vec![0, 1, 2, 3],
        vec![0, 1, 2],
        (3, 3),
    )
    .expect("diagonal");
    for normalize in [true, false] {
        let options = PowerIterationOptions {
            max_iter: 500,
            tol: 1e-10,
            normalize,
        };
        let r = power_iteration(&d, &options, None).expect("power");
        assert!(r.converged);
        assert!((r.eigenvalues[0] - 5.0).abs() < 1e-12);
    }
}
