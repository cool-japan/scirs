//! References: `scipy.ndimage.map_coordinates(..., order=1)`; `Wrap` is SciPy's `grid-wrap`.

use scirs2_core::ndarray::{array, Array, Array1, Array3, Ix1, Ix3};
use scirs2_ndimage::interpolation::InterpolationOrder::Linear;
use scirs2_ndimage::interpolation::{affine_transform, map_coordinates, BoundaryMode};

const PLACES: [f64; 17] = [
    -11.0, -7.0, -6.0, -5.0, -4.0, -3.0, -2.0, -1.0, 0.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0, 12.0,
];

fn references() -> [(BoundaryMode, [f64; 17]); 4] {
    #[rustfmt::skip]
    let values = [
        (BoundaryMode::Nearest,
         [1., 1., 1., 1., 1., 1., 1., 1., 1., 16., 16., 16., 16., 16., 16., 16., 16.]),
        (BoundaryMode::Reflect,
         [1., 8., 16., 16., 8., 4., 2., 1., 1., 16., 16., 8., 4., 2., 1., 1., 4.]),
        (BoundaryMode::Mirror,
         [8., 2., 4., 8., 16., 8., 4., 2., 1., 16., 8., 4., 2., 1., 2., 4., 16.]),
        (BoundaryMode::Wrap,
         [16., 8., 16., 1., 2., 4., 8., 16., 1., 16., 1., 2., 4., 8., 16., 1., 4.]),
    ];
    values
}

/// The five elements of the test in the places of the input that `affine_transform` reads.
#[test]
fn places_outside_of_the_input() {
    let input: Array1<f64> = array![1.0, 2.0, 4.0, 8.0, 16.0];
    for (mode, expected) in references() {
        // Element i of the output is at i - 11 of the input
        let offset = array![11.0];
        let found: Array<f64, Ix1> = affine_transform(
            &input,
            &array![[1.0]],
            Some(&offset),
            Some(&[24]),
            Some(Linear),
            Some(mode),
            None,
            None,
        )
        .expect("affine_transform");
        for (x, expected) in PLACES.iter().zip(expected) {
            assert_eq!(found[(x + 11.0) as usize], expected, "{mode:?} at {x}");
        }
        let places = Array::from_shape_vec(vec![1, 17], PLACES.to_vec()).expect("shape");
        let found = map_coordinates(&input, &places, Some(1), Some(mode), None, None)
            .expect("map_coordinates");
        assert_eq!(found.into_raw_vec_and_offset().0, expected, "{mode:?}");
    }
}

/// The interpolation in volumes was that of the nearest element.
#[test]
fn between_the_elements_of_a_volume() {
    let volume: Array<f64, Ix3> =
        Array3::from_shape_fn((4, 5, 6), |(i, j, k)| ((i * i + 3 * j) * (k + 1)) as f64);
    for (place, expected) in [([1.25, 3.5, 0.75], 21.4375), ([2.5, 0.25, 4.5], 39.875)] {
        let shift = array![-place[0], -place[1], -place[2]];
        let one = array![[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
        let found = affine_transform(
            &volume,
            &one,
            Some(&shift),
            Some(&[1, 1, 1]),
            Some(Linear),
            None,
            None,
            None,
        )
        .expect("affine_transform");
        assert!((found[[0, 0, 0]] - expected).abs() < 1e-12, "{found}");
    }
}
