//! The frequencies of a path are `2 - 2 cos(k pi / n)`.

use scirs2_core::ndarray::Array2;
use scirs2_graph::signal_processing::GraphFourierTransform;

#[test]
fn frequencies_of_a_path() {
    let n = 60;
    let path = Array2::from_shape_fn((n, n), |(i, j)| f64::from(u8::from(i.abs_diff(j) == 1)));
    let transform = GraphFourierTransform::from_adjacency(&path).expect("a path");
    for (k, value) in transform.eigenvalues.iter().enumerate() {
        let expected = 2.0 - 2.0 * (k as f64 * std::f64::consts::PI / n as f64).cos();
        assert!((value - expected).abs() < 1e-13, "{k}: {value} {expected}");
    }
    let v = &transform.eigenvectors;
    let gram = v.t().dot(v) - Array2::<f64>::eye(n);
    assert!(gram.iter().all(|d| d.abs() < 1e-12));
    let laplacian = Array2::from_shape_fn((n, n), |(i, j)| match i.abs_diff(j) {
        0 => path.row(i).sum(),
        1 => -1.0,
        _ => 0.0,
    });
    let rest = laplacian.dot(v) - v * &transform.eigenvalues;
    assert!(rest.iter().all(|d| d.abs() < 1e-12));
}
