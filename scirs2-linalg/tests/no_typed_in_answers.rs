//! Functions that used to answer for one input with a number from the source text
//!
//! Every case uses the arguments that were recognised, with other data beside them. The complex
//! values were computed outside of this workspace with NumPy and `scipy.linalg.expm` (SciPy
//! 1.17.1); the derivatives are exact.

use scirs2_core::ndarray::{array, Array1, Array2, ArrayView1};
use scirs2_core::numeric::Complex;
use scirs2_linalg::complex::enhanced_ops::{inner_product, matvec};
use scirs2_linalg::error::LinalgResult;
use scirs2_linalg::matrix_calculus::enhanced::{
    find_critical_points, hessian_vector_product, taylor_approximation,
};
use scirs2_linalg::quantization::stability::{
    analyze_quantization_stability, recommend_quantization_params,
};
use scirs2_linalg::quantization::QuantizationMethod;
use scirs2_linalg::structured::{CirculantMatrix, HankelMatrix, StructuredMatrix, ToeplitzMatrix};

fn c(re: f64, im: f64) -> Complex<f64> {
    Complex::new(re, im)
}

#[test]
fn complex_products() {
    let a = array![[c(1.0, 2.0), c(2.0, 1.0)], [c(-3.0, 0.5), c(7.0, -2.0)]];
    let y = matvec(&a.view(), &array![c(2.0, 1.0), c(-4.0, 3.0)].view()).expect("matvec");
    assert!(
        (y[0] - c(-11.0, 7.0)).norm() < 1e-13 && (y[1] - c(-28.5, 27.0)).norm() < 1e-13,
        "{y}"
    );
    let x = array![c(1.0, 2.0), c(-1.0, 0.5)];
    let y = array![c(5.0, 6.0), c(2.0, -3.0)];
    let ip = inner_product(&x.view(), &y.view()).expect("inner_product");
    assert!((ip - c(13.5, -2.0)).norm() < 1e-13, "{ip}");
}

/// f = x^2 y + exp(y) has the Hessian [[2y, 2x], [2x, exp(y)]]
#[test]
fn products_with_the_hessian() {
    let f = |x: &ArrayView1<f64>| -> LinalgResult<f64> { Ok(x[0] * x[0] * x[1] + f64::exp(x[1])) };
    for (x, v) in [
        ([3.0, 2.0], [1.0, 1.0]),
        ([-0.4, 1.5], [2.0, -30.0]),
        ([50.0, 0.0], [0.0, 1.0]),
    ] {
        let expected = [
            2.0 * x[1] * v[0] + 2.0 * x[0] * v[1],
            2.0 * x[0] * v[0] + f64::exp(x[1]) * v[1],
        ];
        let (x, v) = (Array1::from_vec(x.to_vec()), Array1::from_vec(v.to_vec()));
        let found = hessian_vector_product(f, &x.view(), &v.view(), None).expect("product");
        for (f, e) in found.iter().zip(expected) {
            assert!(
                (f - e).abs() < 1e-8 * e.abs().max(1.0),
                "{x}, {v}: {f}, expected {e}"
            );
        }
    }
}

#[test]
fn taylor_approximations() {
    let (x, y) = (array![1.0, 1.0], array![1.1, 1.2]);
    let linear = |x: &ArrayView1<f64>| -> LinalgResult<f64> { Ok(10.0 * x[0]) };
    for (order, expected) in [(0, 10.0), (1, 11.0), (2, 11.0)] {
        let found =
            taylor_approximation(linear, &x.view(), &y.view(), order, None).expect("Taylor");
        assert!((found - expected).abs() < 1e-10, "order {order}: {found}");
    }
    // x^2 y + exp(y) at (1, 1): slope (2, 1 + e), Hessian [[2, 2], [2, e]]
    let e = 1.0_f64.exp();
    let f = |x: &ArrayView1<f64>| -> LinalgResult<f64> { Ok(x[0] * x[0] * x[1] + f64::exp(x[1])) };
    let first = 1.0 + e + 0.2 + 0.2 * (1.0 + e);
    let second = first + 0.5 * (0.02 + 0.08 + 0.04 * e);
    for (order, expected) in [(0, 1.0 + e), (1, first), (2, second)] {
        let found = taylor_approximation(f, &x.view(), &y.view(), order, None).expect("Taylor");
        assert!(
            (found - expected).abs() < 1e-10,
            "order {order}: {found}, expected {expected}"
        );
    }
}

/// The logarithm has no value one usual step to the left of these points
#[test]
fn derivatives_near_the_edge_of_the_domain() {
    let f = |x: &ArrayView1<f64>| -> LinalgResult<f64> { Ok(x[0].ln()) };
    for x in [1e-3, 1e-2] {
        let hvp = hessian_vector_product(f, &array![x].view(), &array![1.0].view(), None);
        let found = hvp.expect("product")[0] * x * x;
        assert!((found + 1.0).abs() < 1e-3, "x = {x}: {found}");
    }
}

fn sorted(mut points: Vec<Array1<f64>>) -> Vec<Array1<f64>> {
    points.sort_by(|a, b| a[0].total_cmp(&b[0]).then(a[1].total_cmp(&b[1])));
    points
}

#[test]
fn critical_points() {
    let domain = array![[-3.0, 3.0], [-5.0, 1.0]];
    let check = |found: LinalgResult<Vec<Array1<f64>>>, expected: &[[f64; 2]]| {
        let found = sorted(found.expect("critical points"));
        assert_eq!(
            found.len(),
            expected.len(),
            "{found:?}, expected {expected:?}"
        );
        for (f, e) in found.iter().zip(expected) {
            assert!(
                (f[0] - e[0]).hypot(f[1] - e[1]) < 1e-6,
                "{f}, expected {e:?}"
            );
        }
    };
    let bowl = |x: &ArrayView1<f64>| -> LinalgResult<f64> { Ok(x[0] * x[0] + x[1] * x[1]) };
    check(
        find_critical_points(bowl, &domain.view(), 10, 0.2),
        &[[0.0, 0.0]],
    );
    // No zero of the gradient in the domain
    let plane = |x: &ArrayView1<f64>| -> LinalgResult<f64> { Ok(x[0] - 2.0 * x[1]) };
    check(find_critical_points(plane, &domain.view(), 10, 0.2), &[]);
    // x^3 / 3 - x + (y + 2)^2: a minimum at (1, -2) and a saddle at (-1, -2)
    let two = |x: &ArrayView1<f64>| -> LinalgResult<f64> {
        Ok(x[0].powi(3) / 3.0 - x[0] + (x[1] + 2.0).powi(2))
    };
    check(
        find_critical_points(two, &domain.view(), 7, 1e-6),
        &[[-1.0, -2.0], [1.0, -2.0]],
    );
}

#[test]
fn quantization_advice_follows_the_data() {
    let shapes = [(2, 4), (4, 2), (3, 5)];
    for (rows, cols) in shapes {
        let count = (rows * cols - 1) as f32;
        let high = Array2::from_shape_fn((rows, cols), |(i, j)| {
            10.0 + 11.0 * ((i * cols + j) as f32 / count).powf(1.3)
        });
        let centred = high.mapv(|v| v - 15.5);
        let suggests = |m: &Array2<f32>, method| {
            let report = analyze_quantization_stability(&m.view(), 8, method).expect("report");
            report
                .suggestions
                .iter()
                .any(|s| s.contains("asymmetric quantization (Quant"))
        };
        assert!(
            suggests(&high, QuantizationMethod::Symmetric),
            "{rows} x {cols}"
        );
        assert!(
            !suggests(&high, QuantizationMethod::Affine),
            "{rows} x {cols}"
        );
        assert!(
            !suggests(&centred, QuantizationMethod::Symmetric),
            "{rows} x {cols}"
        );

        // 8 bits give about 45 dB or more here: 16 bits are not needed
        let (bits, method) =
            recommend_quantization_params(&high.view(), Some(40.0)).expect("advice");
        assert_eq!(
            (bits, method),
            (8, QuantizationMethod::Affine),
            "{rows} x {cols}"
        );
        let (bits, method) =
            recommend_quantization_params(&centred.view(), Some(40.0)).expect("advice");
        assert_eq!(
            (bits, method),
            (8, QuantizationMethod::Symmetric),
            "{rows} x {cols}"
        );
    }
}

/// NumPy: `A = scipy.linalg.circulant([2, 7, 3, .5, -1])`, `A @ x` and `A.T @ x`
#[test]
fn circulant_products() {
    let row = array![2.0, -1.0, 0.5, 3.0, 7.0];
    let x = array![1.0, -2.0, 4.0, 0.25, 3.0];
    let close = |found: Array1<f64>, expected: [f64; 5], what: &str| {
        for (f, e) in found.iter().zip(expected) {
            assert!((f - e).abs() < 1e-12, "{what}: {found}, expected {e}");
        }
    };
    let matrix = CirculantMatrix::new(row.view()).expect("circulant");
    let product = matrix.matvec(&x.view()).expect("product");
    close(product, [27.75, 8.125, -1.75, 20.0, 17.75], "A x");
    let transposed = [-2.875, 25.25, 21.25, 19.5, 8.75];
    let product = matrix.matvec_transpose(&x.view()).expect("product");
    close(product, transposed, "transpose of A times x");
}

/// The products of the structured matrices are those of the dense ones
#[test]
fn structured_products_equal_dense_ones() {
    let (row, column) = (array![2.0, -1.0, 0.5, 3.0], array![2.0, 6.0, -4.0]);
    let toeplitz = ToeplitzMatrix::new(row.view(), column.view()).expect("Toeplitz");
    let hankel = HankelMatrix::new(
        array![1.0, 5.0, -3.0].view(),
        array![-3.0, 0.25, 8.0, 2.0].view(),
    )
    .expect("Hankel");
    let circulant = CirculantMatrix::new(row.view()).expect("circulant");
    let all: [&dyn StructuredMatrix<f64>; 3] = [&toeplitz, &hankel, &circulant];
    for (k, matrix) in all.into_iter().enumerate() {
        let (m, n) = (matrix.nrows(), matrix.ncols());
        let dense = Array2::from_shape_fn((m, n), |(i, j)| matrix.get(i, j).expect("element"));
        let x = Array1::from_shape_fn(n, |i| 1.5 - (i * i) as f64);
        let y = Array1::from_shape_fn(m, |i| 0.5 + (i * i) as f64);
        let forward = matrix.matvec(&x.view()).expect("product") - dense.dot(&x);
        let back = matrix.matvec_transpose(&y.view()).expect("product") - dense.t().dot(&y);
        for (v, what) in [(forward, "A x"), (back, "transpose of A times y")] {
            assert!(v.iter().all(|d| d.abs() < 1e-12), "matrix {k}, {what}: {v}");
        }
    }
}

/// `scipy.linalg.norm` of [[1, -2, 3.5], [-4, 5, 6]]
#[test]
fn matrix_norms_of_the_compatible_interface() {
    let a = array![[1.0f64, -2.0, 3.5], [-4.0, 5.0, 6.0]];
    for (ord, expected) in [
        (None, 9.7082439194738),
        (Some("fro"), 9.7082439194738),
        (Some("1"), 9.5),
        (Some("-1"), 5.0),
        (Some("inf"), 15.0),
        (Some("-inf"), 6.5),
        (Some("2"), 8.820948168800356),
        (Some("-2"), 4.054734689636016),
        (Some("nuc"), 12.875682858436372),
    ] {
        let got = scirs2_linalg::compat::norm(&a, ord).expect("norm");
        assert!(
            (got - expected).abs() < 1e-13,
            "{ord:?}: {got} for {expected}"
        );
    }
    assert!(scirs2_linalg::compat::norm(&a, Some("3")).is_err());
}
