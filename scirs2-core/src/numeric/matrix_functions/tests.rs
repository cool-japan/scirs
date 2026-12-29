//! Identities, closed forms and errors. The table of reference values is in the tests of
//! `scirs2-linalg` (`matrix_functions_reference`).

use super::*;
use ::ndarray::{array, Array1, Array2};

fn norm(a: &Array2<f64>) -> f64 {
    norm1(a)
}

/// Pseudorandom matrix with elements in `(-1/2, 1/2)`
fn random(n: usize, seed: u64) -> Array2<f64> {
    let mut state = seed;
    Array2::from_shape_fn((n, n), |_| {
        state = state
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        (state >> 33) as f64 / 2.0_f64.powi(31) - 0.5
    })
}

const REAL: [(&str, fn(&ArrayView2<f64>) -> MatrixFunctionResult<f64>); 13] = [
    ("expm", expm),
    ("logm", logm),
    ("sqrtm", sqrtm),
    ("signm", signm),
    ("cosm", cosm),
    ("sinm", sinm),
    ("tanm", tanm),
    ("coshm", coshm),
    ("sinhm", sinhm),
    ("tanhm", tanhm),
    ("acosm", acosm),
    ("asinm", asinm),
    ("atanm", atanm),
];

#[test]
fn schur_form() {
    for n in [1, 2, 3, 4, 7, 20, 60, 100] {
        let shift = Array2::from_shape_fn((n, n), |(i, j)| f64::from((i + 1) % n == j));
        for a in [
            random(n, 3),
            shift,
            Array2::ones((n, n)),
            random(n, 5) * 1e-200,
        ] {
            let a = to_complex(&a.view());
            let (q, t) = complex_schur(&a.view()).expect("schur");
            let adjoint = q.t().mapv(|x| x.conj());
            let size = norm1(&a);
            assert!(is_upper(&t));
            assert!(norm1(&(q.dot(&t).dot(&adjoint) - &a)) <= 1e-13 * size);
            let unit = Array2::from_diag_elem(n, Complex64::new(1.0, 0.0));
            assert!(norm1(&(q.dot(&adjoint) - unit)) < 1e-13);
        }
    }
}

#[test]
fn inverse_functions() {
    for n in [2, 3, 5, 10, 40] {
        let a = random(n, 11);
        let a = &a * (2.0 / norm(&a));
        let e = expm(&a.view()).expect("exp");
        assert!(norm(&(logm(&e.view()).expect("log") - &a)) < 1e-13 * n as f64);
        let r = sqrtm(&e.view()).expect("sqrt");
        assert!(norm(&(r.dot(&r) - &e)) < 1e-14 * n as f64 * norm(&e));
        let p = powm(&e.view(), 0.3).expect("power");
        assert!(norm(&(p - expm(&(&a * 0.3).view()).expect("exp"))) < 1e-14 * n as f64);
        let p = powm(&e.view(), -2.7).expect("power");
        let expected = expm(&(&a * -2.7).view()).expect("exp");
        assert!(norm(&(p - &expected)) < 1e-12 * n as f64 * norm(&expected));
        let small = &a * 0.3;
        for (inverse, function) in [
            (
                asinm as fn(&ArrayView2<f64>) -> _,
                sinm as fn(&ArrayView2<f64>) -> _,
            ),
            (atanm, tanm),
        ] {
            let there: Array2<f64> = function(&small.view()).expect("function");
            let back: Array2<f64> = inverse(&there.view()).expect("inverse");
            assert!(norm(&(back - &small)) < 1e-13 * n as f64);
        }
        let c = cosm(&acosm(&small.view()).expect("acos").view()).expect("cos");
        assert!(norm(&(c - &small)) < 1e-13 * n as f64);
    }
}

#[test]
fn addition_theorems() {
    let a = random(12, 17) * 5.0;
    let (c, s) = (cosm(&a.view()).expect("cos"), sinm(&a.view()).expect("sin"));
    let size = norm(&c).max(norm(&s)).powi(2);
    assert!(norm(&(c.dot(&c) + s.dot(&s) - Array2::<f64>::eye(12))) < 1e-13 * size);
    let (c, s) = (
        coshm(&a.view()).expect("cosh"),
        sinhm(&a.view()).expect("sinh"),
    );
    assert!(norm(&(&c + &s - expm(&a.view()).expect("exp"))) < 1e-13 * norm(&c));
    let t = tanhm(&a.view()).expect("tanh");
    assert!(norm(&(c.dot(&t) - s)) < 1e-12 * norm(&c) * norm(&t));
    let sign = signm(&a.view()).expect("sign");
    let size = norm(&sign);
    assert!(norm(&(sign.dot(&sign) - Array2::<f64>::eye(12))) < 1e-13 * size * size);
    assert!(norm(&(sign.dot(&a) - a.dot(&sign))) < 1e-13 * size * norm(&a));
}

/// The sign, the roots and the logarithm of `c A` follow from those of `A`.
#[test]
fn extreme_scales() {
    let a = array![[2.0, 1.0], [0.5, 3.0]];
    let general = array![[1.0, 2.0], [3.0, 4.0]];
    let (root, log) = (
        sqrtm(&a.view()).expect("sqrt"),
        logm(&a.view()).expect("log"),
    );
    let sign = signm(&general.view()).expect("sign");
    for exponent in [-1000, -500, -66, 66, 500, 1000] {
        let (c, half) = (2.0_f64.powi(exponent), 2.0_f64.powi(exponent / 2));
        let x = sqrtm(&(&a * c).view()).expect("sqrt");
        assert!(norm(&(x / half - &root)) < 1e-14);
        let x = powm(&(&a * c).view(), 0.5).expect("power");
        assert!(norm(&(x / half - &root)) < 1e-14);
        let x = logm(&(&a * c).view()).expect("log");
        let shift = Array2::<f64>::eye(2) * (f64::from(exponent) * std::f64::consts::LN_2);
        assert!(norm(&(x - shift - &log)) < 1e-12);
        let x = signm(&(&general * c).view()).expect("sign");
        assert!(norm(&(x - &sign)) < 1e-14);
    }
    let tiny = &general * 1e-300;
    assert_eq!(sinm(&tiny.view()).expect("sin"), tiny);
    assert_eq!(
        expm(&(&a * -1e300).view()).expect("exp"),
        Array2::<f64>::zeros((2, 2))
    );
    assert!(expm(&(&a * 1e300).view())
        .expect("exp")
        .iter()
        .all(|x| x.is_infinite()));
}

#[test]
fn empty_zero_and_bad_matrices() {
    let empty = Array2::<f64>::zeros((0, 0));
    let bad = [
        array![[1.0, f64::NAN], [0.0, 1.0]],
        array![[1.0, f64::INFINITY], [0.0, 1.0]],
    ];
    for (name, f) in REAL {
        assert_eq!(f(&empty.view()).expect(name).dim(), (0, 0));
        for a in &bad {
            assert_eq!(f(&a.view()), Err(MatrixFunctionError::NotFinite), "{name}");
        }
        let error = f(&Array2::zeros((2, 3)).view());
        assert_eq!(
            error,
            Err(MatrixFunctionError::NotSquare { rows: 2, cols: 3 }),
            "{name}"
        );
    }
    let zero = Array2::<f64>::zeros((3, 3));
    assert_eq!(expm(&zero.view()).expect("exp"), Array2::<f64>::eye(3));
    assert_eq!(cosm(&zero.view()).expect("cos"), Array2::<f64>::eye(3));
    assert_eq!(sqrtm(&zero.view()).expect("sqrt"), zero);
    assert_eq!(powm(&zero.view(), 0.5).expect("power"), zero);
    assert_eq!(
        powm(&zero.view(), 0.0).expect("power"),
        Array2::<f64>::eye(3)
    );
}

#[test]
fn functions_that_do_not_exist() {
    let undefined = |x: MatrixFunctionResult<f64>| {
        assert!(
            matches!(x, Err(MatrixFunctionError::Undefined { .. })),
            "{x:?}"
        );
    };
    let not_real = |x: MatrixFunctionResult<f64>| {
        assert!(
            matches!(x, Err(MatrixFunctionError::NoRealResult { .. })),
            "{x:?}"
        );
    };
    let ones = Array2::<f64>::ones((3, 3));
    let nilpotent = array![[0.0, 1.0], [0.0, 0.0]];
    let negative = array![[1.0, 2.0], [3.0, -4.0]];
    let turn = array![[0.0, -1.0], [1.0, 0.0]];
    undefined(logm(&ones.view()));
    undefined(powm(&ones.view(), -0.5));
    undefined(powm(&nilpotent.view(), -1.0));
    undefined(sqrtm(&nilpotent.view()));
    undefined(powm(&nilpotent.view(), 0.4));
    undefined(signm(&turn.view()));
    undefined(atanm(&turn.view()));
    not_real(logm(&negative.view()));
    not_real(sqrtm(&negative.view()));
    not_real(powm(&negative.view(), 0.5));
    not_real(asinm(&negative.view()));
    not_real(acosm(&negative.view()));
    // the complex functions give what the real ones refuse
    let a = to_complex(&negative.view());
    let r = sqrtm_complex(&a.view()).expect("sqrt");
    assert!(norm1(&(r.dot(&r) - &a)) < 1e-14);
    let l = logm_complex(&a.view()).expect("log");
    assert!(norm1(&(expm_complex(&l.view()).expect("exp") - &a)) < 1e-14);
    let p = powm_complex(&a.view(), 0.25).expect("power");
    assert!(norm1(&(p.dot(&p).dot(&p).dot(&p) - &a)) < 1e-13);
    let s = signm_complex(&a.view()).expect("sign");
    assert!(norm1(&(s.dot(&s) - Array2::from_diag_elem(2, Complex64::new(1.0, 0.0)))) < 1e-14);
}

/// Roots and positive powers exist for singular matrices whose eigenvalue 0 is not defective.
#[test]
fn singular_matrices() {
    for n in [2, 3, 7, 30] {
        let ones = Array2::<f64>::ones((n, n));
        let size = n as f64;
        for p in [0.3, 0.5, 1.5] {
            let x = powm(&ones.view(), p).expect("power");
            assert!(norm(&(x - &ones * size.powf(p - 1.0))) < 1e-13 * size * size.powf(p));
        }
        let x = sqrtm(&ones.view()).expect("sqrt");
        assert!(norm(&(x - &ones / size.sqrt())) < 1e-13 * size);
    }
    let a = array![[1.0, 2.0, 0.0], [0.5, 1.0, 0.0], [3.0, 4.0, 2.0]];
    let r = powm(&a.view(), 0.25).expect("power");
    assert!(norm(&(r.dot(&r).dot(&r).dot(&r) - &a)) < 1e-13);
}

#[test]
fn derivatives() {
    let a = array![[1.0, 2.0], [0.5, 3.0]];
    let e = array![[0.3, -1.0], [2.0, 0.7]] * 1e3;
    let h = 1e-8;
    type Function = fn(&ArrayView2<f64>) -> MatrixFunctionResult<f64>;
    for (f, (value, derivative)) in [
        (
            expm as Function,
            expm_frechet(&a.view(), &e.view()).expect("exp"),
        ),
        (
            logm as Function,
            logm_frechet(&a.view(), &e.view()).expect("log"),
        ),
    ] {
        let at = |t: f64| f(&(&a + &e * t).view()).expect("function");
        let error = norm(&(&value - at(0.0))) / norm(&value);
        assert!(error < 1e-14, "{error:.1e}");
        let slope = (at(h) - at(-h)) / (2.0 * h);
        assert!(norm(&(&derivative - slope)) < 1e-6 * norm(&derivative));
    }
}

#[test]
fn single_precision() {
    let a = array![[1.0_f32, 2.0], [3.0, 4.0]];
    let e = map_real(&a.view(), expm).expect("exp");
    let wide = expm(&a.mapv(f64::from).view()).expect("exp");
    assert_eq!(e, wide.mapv(|x| x as f32));
    let e = map_real(&(a * 50.0).view(), expm).expect("exp");
    assert!(e.iter().all(|x| x.is_infinite()));
}

/// Orthogonal factor, product and shape of the real Schur form for random matrices, a companion
/// matrix with a pair of complex roots, permutations (on which the unshifted iteration stands
/// still) and other units
#[test]
fn real_schur_form() {
    let mut matrices: Vec<Array2<f64>> = (1..12).map(|n| random(n, 40 + n as u64)).collect();
    matrices.push(Array2::from_shape_fn((5, 5), |(i, j)| {
        f64::from(u8::from((i + 1) % 5 == j))
    }));
    matrices.push(Array2::from_shape_fn((40, 40), |(i, j)| {
        ((i * 3 + j * j) as f64).sin() + if i == j { 2.0 } else { 0.0 }
    }));
    matrices.push(Array2::zeros((3, 3)));
    for a in matrices {
        for unit in [1e-300, 1e-9, 1.0, 1e9, 1e300] {
            let n = a.nrows();
            let scaled = &a * unit;
            let (z, t) = real_schur(&scaled.view()).expect("real_schur");
            let limit = 1e-13 * (1.0 + norm(&a)) * n as f64;
            assert!(norm(&((z.dot(&t).dot(&z.t()) - &scaled) / unit)) < limit);
            assert!(norm(&(z.t().dot(&z) - Array2::<f64>::eye(n))) < limit);
            for i in 1..n {
                assert!(t.row(i).iter().take(i - 1).all(|x| *x == 0.0));
                if t[[i, i - 1]] != 0.0 {
                    // A block is alone, and its eigenvalues are complex
                    assert!(i < 2 || t[[i - 1, i - 2]] == 0.0);
                    let half = (t[[i, i]] - t[[i - 1, i - 1]]) / (2.0 * unit);
                    let product = (t[[i, i - 1]] / unit) * (t[[i - 1, i]] / unit);
                    assert!(half * half + product < 0.0);
                }
            }
        }
    }
    // Three real eigenvalues (`numpy.linalg.eigvals`): no blocks
    let a = array![[5.0, 1.0, 0.3], [0.2, 4.0, 0.6], [0.1, 0.4, 3.0]];
    let (_, t) = real_schur(&a.view()).expect("real_schur");
    let mut found = t.diag().to_vec();
    found.sort_by(f64::total_cmp);
    for (x, y) in found.iter().zip([2.80281703, 3.97004975, 5.22713322]) {
        assert!((x - y).abs() < 1e-8, "{t}");
    }
    assert_eq!((t[[1, 0]], t[[2, 1]]), (0.0, 0.0));
    assert!(real_schur(&Array2::<f64>::zeros((2, 3)).view()).is_err());
    assert!(real_schur(&Array2::from_elem((2, 2), f64::NAN).view()).is_err());
}

/// Residuals and orthogonality for matrices of many sizes, with equal eigenvalues, graded ones,
/// of a chain (all elements of the diagonal equal) and in other units; NumPy for the values
#[test]
fn symmetric_eigenvalues() {
    let mut matrices: Vec<Array2<f64>> = [1, 2, 3, 4, 9, 40, 150]
        .map(|n| random(n, 80 + n as u64))
        .map(|a| &a + &a.t())
        .to_vec();
    matrices.push(Array2::eye(6));
    matrices.push(Array2::ones((7, 7)));
    matrices.push(Array2::from_shape_fn((60, 60), |(i, j)| {
        f64::from(u8::from(i.abs_diff(j) == 1))
    }));
    matrices.push(Array2::from_shape_fn((12, 12), |(i, j)| {
        10.0_f64.powi(-(i as i32) - j as i32) * if i == j { 2.0 } else { 1.0 }
    }));
    for a in matrices {
        for unit in [1e-300, 1.0, 1e300] {
            let n = a.nrows();
            let (values, vectors) = symmetric_eigen(&(&a * unit).view()).expect("eigenvalues");
            assert!(values.windows(2).into_iter().all(|w| w[0] <= w[1]));
            let limit = 1e-14 * norm(&a) * n as f64;
            let residual = a.dot(&vectors) - &vectors * &(values / unit);
            assert!(norm(&residual) < limit, "{n}: {:e}", norm(&residual));
            let gram = vectors.t().dot(&vectors);
            assert!(norm(&(gram - Array2::<f64>::eye(n))) < 1e-14 * (n * n) as f64);
        }
    }
    // Two close eigenvalues, on which the iteration without a shift stands still
    let a = array![[2.0, 1e-3, 0.5], [1e-3, 2.001, 0.0], [0.5, 0.0, -1.0]];
    let (values, _) = symmetric_eigen(&a.view()).expect("eigenvalues");
    for (x, y) in values
        .iter()
        .zip([-1.0811388384090435, 2.0009878519960145, 2.081150986413029])
    {
        assert!((x - y).abs() < 1e-14, "{values}");
    }
    assert!(symmetric_eigen(&Array2::<f64>::zeros((2, 3)).view()).is_err());
    assert!(symmetric_eigen(&Array2::from_elem((2, 2), f64::NAN).view()).is_err());
}

/// The references are those of `numpy.roots`, `scipy.linalg.eigvals` and `scipy.linalg.eigh(a, b)`.
#[test]
fn eigenvalues_and_roots() {
    let sorted = |mut z: Vec<Complex64>| {
        z.sort_by(|a, b| a.re.total_cmp(&b.re).then(a.im.total_cmp(&b.im)));
        z
    };
    let close = |found: Vec<Complex64>, expected: &[(f64, f64)], tolerance: f64| {
        let found = sorted(found);
        assert_eq!(found.len(), expected.len());
        for (z, (re, im)) in found.iter().zip(expected) {
            let error = (z - Complex64::new(*re, *im)).norm();
            assert!(error < tolerance, "{z} instead of {re} {im:+}i");
        }
    };
    let sixth = polynomial_roots(&[0.0, 1.0, -3.2, 5.1, -2.7, 0.4, 1.9, -0.6]);
    let expected = [
        (-0.606546162091239, 0.0),
        (0.31767219617198056, 0.0),
        (0.4032730810456193, -0.9091635173442854),
        (0.4032730810456193, 0.9091635173442854),
        (1.3411639019140102, -1.1615413999972506),
        (1.3411639019140102, 1.1615413999972506),
    ];
    close(sixth.expect("roots"), &expected, 1e-13);
    // (x - 1)^2 x^2, and a difference of 1e-9 between a root and zero
    let double = polynomial_roots(&[3.0, -6.0, 3.0, 0.0, 0.0]).expect("roots");
    close(
        double,
        &[(0.0, 0.0), (0.0, 0.0), (1.0, 0.0), (1.0, 0.0)],
        1e-15,
    );
    let small = polynomial_roots(&[1.0, -1.0, 1e-9]).expect("roots");
    close(
        small,
        &[(1.000000001000000e-9, 0.0), (0.999999999, 0.0)],
        1e-17 + 1e-15,
    );
    assert!(polynomial_roots(&[0.0, 5.0]).expect("no roots").is_empty());
    assert!(polynomial_roots(&[1.0, f64::NAN]).is_err());

    let c = |re, im| Complex64::new(re, im);
    let complex = polynomial_roots_complex(&[c(1.0, 1.0), c(2.0, -1.0), c(0.0, 3.0), c(0.5, 0.0)]);
    let expected = [
        (-0.85709893, 2.24474248),
        (-0.00553273, 0.15201479),
        (0.36263165, -0.89675727),
    ];
    close(complex.expect("roots"), &expected, 1e-8);

    // Rows and columns of very different sizes
    let a = array![[1.0, 1e8, 0.0], [2e-8, 3.0, -5e8], [1e-16, 4e-9, 2.0]];
    let expected = [
        (-0.08674534, 0.0),
        (3.04337267, -1.50528389),
        (3.04337267, 1.50528389),
    ];
    close(
        eigenvalues(&a.view()).expect("eigenvalues"),
        &expected,
        1e-8,
    );

    let a = array![[2.0, -1.0, 0.5], [-1.0, 3.0, 0.25], [0.5, 0.25, -1.0]];
    let b = array![[2.0, 0.3, 0.1], [0.3, 1.0, 0.2], [0.1, 0.2, 0.5]];
    let (values, x) = symmetric_definite_eigen(&a.view(), &b.view()).expect("b is definite");
    for (value, expected) in values.iter().zip([-2.37451754, 0.74989035, 3.92223266]) {
        assert!((value - expected).abs() < 1e-8);
    }
    assert!(norm(&(x.t().dot(&b).dot(&x) - Array2::<f64>::eye(3))) < 1e-14);
    assert!(symmetric_definite_eigen(&b.view(), &a.view()).is_err());

    // A Hermitian matrix with a double eigenvalue: 2 + u u^H
    let u = Array2::from_shape_vec((3, 1), vec![c(1.0, 0.0), c(0.0, 1.0), c(1.0, -1.0)]);
    let u = u.expect("three elements");
    let h = u.dot(&u.t().mapv(|z| z.conj())) + Array2::from_diag_elem(3, c(2.0, 0.0));
    let (values, x) = hermitian_eigen(&h.view()).expect("eigenvalues");
    for (value, expected) in values.iter().zip([2.0, 2.0, 6.0]) {
        assert!((value - expected).abs() < 1e-14);
    }
    let unit = x.t().mapv(|z| z.conj()).dot(&x);
    assert!(((0..3).flat_map(|i| (0..3).map(move |j| (i, j))))
        .all(|(i, j)| (unit[[i, j]] - f64::from(u8::from(i == j))).norm() < 1e-14));
}

/// Separate eigenvalues, and a matrix of equal blocks: each of its eigenvalues has ten vectors,
/// which have to be orthogonal.
#[test]
fn largest_eigenvalues_of_a_tridiagonal_matrix() {
    let n = 40;
    for blocks in [false, true] {
        let element = |i: usize| ((i * i) as f64).cos();
        let diagonal: Vec<f64> = (0..n)
            .map(|i| element(if blocks { i % 4 } else { i }))
            .collect();
        let off: Vec<f64> = (0..n - 1)
            .map(|i| match (blocks, i % 4) {
                (true, 3) => 0.0,
                (true, _) => 0.7,
                (false, _) => (i as f64).sin() / 3.0,
            })
            .collect();
        let dense = Array2::from_shape_fn((n, n), |(i, j)| match i.abs_diff(j) {
            0 => diagonal[i],
            1 => off[i.min(j)],
            _ => 0.0,
        });
        let (values, _) = symmetric_eigen(&dense.view()).expect("a finite matrix");
        let pairs = tridiagonal_largest_eigen(&diagonal, &off, 12).expect("a finite matrix");
        for (k, (value, vector)) in pairs.iter().enumerate() {
            assert!((value - values[n - 1 - k]).abs() < 1e-13, "{k}: {value}");
            let vector = Array1::from(vector.clone());
            let rest = dense.dot(&vector) - &vector * *value;
            assert!(rest.iter().all(|x| x.abs() < 1e-13), "{k}: {rest}");
            for (m, (_, other)) in pairs.iter().enumerate() {
                let product = vector.dot(&Array1::from(other.clone()));
                assert!(
                    (product - f64::from(u8::from(m == k))).abs() < 1e-12,
                    "{k} {m}"
                );
            }
        }
    }
    assert!(tridiagonal_largest_eigen(&[1.0], &[], 1).is_ok_and(|p| p[0].1 == [1.0]));
    assert!(tridiagonal_largest_eigen(&[1.0, 2.0], &[], 1).is_err());
}

/// `A v = v lambda` for a matrix with complex eigenvalues
#[test]
fn eigenvectors_of_a_general_matrix() {
    let a = Array2::from_shape_fn((7, 7), |(i, j)| ((3 * i * i + 5 * j + i * j) as f64).sin());
    let (values, vectors) = eigenvectors(&a.view()).expect("a finite matrix");
    let wide = a.mapv(|x| Complex64::new(x, 0.0));
    for (k, value) in values.iter().enumerate() {
        let v = vectors.column(k);
        let rest = wide.dot(&v) - v.mapv(|x| x * value);
        assert!(rest.iter().all(|x| x.norm() < 1e-12), "{value}: {rest}");
        assert!((v.iter().map(|x| x.norm_sqr()).sum::<f64>() - 1.0).abs() < 1e-13);
    }
    assert!(values.iter().any(|z| z.im.abs() > 0.1));
}
