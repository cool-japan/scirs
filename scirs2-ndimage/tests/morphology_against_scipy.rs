//! Morphology against SciPy 1.17.1 and padding against the definition used by NumPy
//!
//! The expected values were computed outside of this workspace with `scipy.ndimage`
//! (`size=3`, `mode="mirror"` for the gradient; for the top-hat "reflect" and "mirror" agree)

use scirs2_core::ndarray::{array, Array2, Array3, ArrayD};
use scirs2_ndimage::filters::{pad_array, BorderMode};
use scirs2_ndimage::morphology::black_tophat;
use scirs2_ndimage::morphology::simple_morph::morphological_gradient_2d;

fn image() -> Array2<f64> {
    Array2::from_shape_fn((5, 6), |(i, j)| {
        ((7 * i * i + 3 * j * i + 5 * j) % 11) as f64 / 20.0
    })
}

fn close(found: &ArrayD<f64>, expected: &ArrayD<f64>, what: &str) {
    assert_eq!(found.shape(), expected.shape(), "{what}");
    for (f, e) in found.iter().zip(expected) {
        assert!(
            (f - e).abs() < 1e-12,
            "{what}: {found}, expected {expected}"
        );
    }
}

#[test]
fn gradient_in_every_column() {
    let expected = array![
        [0.35, 0.5, 0.45, 0.45, 0.3, 0.3],
        [0.35, 0.5, 0.45, 0.45, 0.3, 0.3],
        [0.4, 0.4, 0.45, 0.4, 0.4, 0.4],
        [0.4, 0.4, 0.45, 0.3, 0.45, 0.45],
        [0.4, 0.4, 0.45, 0.3, 0.45, 0.45]
    ];
    let found = morphological_gradient_2d(&image(), None, None, None, None).expect("gradient");
    close(&found.into_dyn(), &expected.into_dyn(), "gradient");
}

#[test]
fn black_tophat_keeps_small_differences() {
    let expected = array![
        [0.35, 0.1, 0.0, 0.25, 0.0, 0.3],
        [0.0, 0.15, 0.35, 0.0, 0.15, 0.3],
        [0.05, 0.05, 0.1, 0.15, 0.15, 0.15],
        [0.0, 0.4, 0.25, 0.15, 0.0, 0.4],
        [0.3, 0.0, 0.25, 0.0, 0.25, 0.0]
    ];
    let found = black_tophat(&image(), None, None, None, None, None).expect("top-hat");
    close(&found.into_dyn(), &expected.into_dyn(), "top-hat");
}

#[test]
fn black_tophat_in_three_dimensions() {
    let x = Array3::from_shape_fn((3, 4, 3), |(i, j, k)| {
        ((7 * i * i + 3 * j * i + 5 * j + 2 * k) % 11) as f64 / 20.0
    });
    let expected = [
        0.45, 0.35, 0.25, 0.2, 0.1, 0.0, 0.0, 0.35, 0.25, 0.3, 0.1, 0.0, 0.1, 0.0, 0.45, 0.25,
        0.15, 0.05, 0.4, 0.25, 0.15, 0.0, 0.4, 0.3, 0.15, 0.05, 0.0, 0.15, 0.05, 0.0, 0.15, 0.05,
        0.0, 0.15, 0.05, 0.0,
    ];
    let expected = ArrayD::from_shape_vec(vec![3, 4, 3], expected.to_vec()).expect("shape");
    let found = black_tophat(&x, None, None, None, None, None).expect("top-hat");
    close(&found.into_dyn(), &expected, "top-hat");
}

/// Also for an axis of length 1, where the point [1, 1, 1] does not exist
#[test]
fn padding_in_three_dimensions() {
    for shape in [(3, 1, 2), (2, 3, 4), (1, 1, 5)] {
        let x = Array3::from_shape_fn(shape, |(i, j, k)| (100 * i + 10 * j + k) as f64);
        let sides = [shape.0, shape.1, shape.2];
        for mode in [BorderMode::Reflect, BorderMode::Wrap] {
            let source = |i: usize, n: usize| match mode {
                // d c b a | a b c d | d c b a, with a padding of 1
                BorderMode::Reflect => i.saturating_sub(1).min(n - 1),
                _ => (i + n - 1) % n,
            };
            let padded =
                Array3::from_shape_fn((sides[0] + 2, sides[1] + 2, sides[2] + 2), |(i, j, k)| {
                    x[[
                        source(i, sides[0]),
                        source(j, sides[1]),
                        source(k, sides[2]),
                    ]]
                });
            let found = pad_array(&x, &[(1, 1); 3], &mode, None).expect("pad_array");
            let what = format!("{shape:?}, {mode:?}");
            close(&found.into_dyn(), &padded.into_dyn(), &what);
        }
    }
}
