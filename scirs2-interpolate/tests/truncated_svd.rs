//! Truncated singular value decompositions, compared with `numpy.linalg.svd`

use scirs2_core::ndarray::{Array2, Axis};
use scirs2_interpolate::tensor_train::truncated_svd;

#[test]
fn quickly_falling_singular_values() {
    let a = Array2::from_shape_fn((9, 6), |(i, j)| 1.0 / (i as f64 + 0.5 * j as f64 + 1.0));
    let expected = [
        1.9542561937171639,
        0.24427852065705033,
        0.015712152401256896,
        0.0006235534107058801,
        1.5204155665200784e-05,
        2.002783823920863e-07,
    ];
    let (u, s, vt) = truncated_svd(&a, 6, 1e-12).expect("a finite matrix");
    assert_eq!(s.len(), 6);
    for (found, expected) in s.iter().zip(expected) {
        assert!((found - expected).abs() < 1e-14, "{s:?}");
    }
    let product = (&u * &Array2::from_shape_fn((1, 6), |(_, k)| s[k])).dot(&vt);
    assert!((&product - &a).iter().all(|d| d.abs() < 1e-14));
    let gram = u.t().dot(&u) - Array2::<f64>::eye(6);
    assert!(gram.iter().all(|d| d.abs() < 1e-13), "{gram}");
    assert_eq!(
        truncated_svd(&a, 6, 1e-4).expect("a finite matrix").1.len(),
        4
    );
    assert_eq!(vt.len_of(Axis(1)), 6);
}

/// Two equal singular values
#[test]
fn equal_singular_values() {
    let a = Array2::from_diag(&scirs2_core::ndarray::array![2.0, 1.0, 2.0, 1.0]);
    let (u, s, vt) = truncated_svd(&a, 4, 1e-12).expect("a finite matrix");
    assert!(
        (s[0] - 2.0).abs() < 1e-14 && (s[1] - 2.0).abs() < 1e-14,
        "{s:?}"
    );
    let product = (&u * &Array2::from_shape_fn((1, 4), |(_, k)| s[k])).dot(&vt);
    assert!((&product - &a).iter().all(|d| d.abs() < 1e-14), "{product}");
}
