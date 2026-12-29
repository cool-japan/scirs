//! `affine_transform` once used the diagonal of the matrix alone, except for images: rotations of
//! volumes gave wrong results without an error.

use scirs2_core::ndarray::{array, Array1, Array3};
use scirs2_ndimage::interpolation::{affine_transform, BoundaryMode, InterpolationOrder};

fn value(i: f64, j: f64, k: f64) -> f64 {
    1.0 + 2.0 * i - 3.0 * j + 0.5 * k
}

#[test]
fn rotation_of_a_volume() {
    let volume = Array3::from_shape_fn((5, 5, 5), |(i, j, k)| ((i * i + 3 * j) * (k + 1)) as f64);
    // A quarter turn in the plane of the first two axes: (i, j) goes to (4 - j, i)
    let matrix = array![[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]];
    let offset = array![4.0, 0.0, 0.0];
    let order = Some(InterpolationOrder::Linear);
    let turned = affine_transform(
        &volume,
        &matrix,
        Some(&offset),
        None,
        order,
        None,
        None,
        None,
    )
    .expect("affine_transform");
    for ((i, j, k), x) in volume.indexed_iter() {
        assert!((turned[[4 - j, i, k]] - x).abs() < 1e-10);
    }
}

/// Linear interpolation is exact for a linear function, whatever the matrix.
#[test]
fn general_matrix() {
    let volume = Array3::from_shape_fn((9, 9, 9), |(i, j, k)| value(i as f64, j as f64, k as f64));
    let matrix = array![[2.0, 0.5, 0.0], [0.25, 1.5, -0.5], [0.0, 0.5, 1.75]];
    let inside: Array1<f64> = array![4.0, 3.5, 4.25];
    // The place `inside` of the input goes to the element (2, 2, 2) of the output
    let offset = array![2.0, 2.0, 2.0] - matrix.dot(&inside);
    let found = affine_transform(
        &volume,
        &matrix,
        Some(&offset),
        Some(&[5, 5, 5]),
        Some(InterpolationOrder::Linear),
        Some(BoundaryMode::Constant),
        None,
        None,
    )
    .expect("affine_transform");
    assert!((found[[2, 2, 2]] - value(4.0, 3.5, 4.25)).abs() < 1e-10);
}

#[test]
fn singular_matrix_is_an_error() {
    let volume = Array3::<f64>::ones((3, 3, 3));
    let matrix = array![[1.0, 2.0, 0.0], [2.0, 4.0, 0.0], [0.0, 0.0, 1.0]];
    assert!(affine_transform(&volume, &matrix, None, None, None, None, None, None).is_err());
}
