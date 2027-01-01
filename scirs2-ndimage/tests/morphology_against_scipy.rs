//! Morphology against SciPy 1.17.1 and padding against the definition used by NumPy
//!
//! The expected values were computed outside of this workspace with `scipy.ndimage`
//! (`size=3`, `mode="mirror"` for the gradient; for the top-hat "reflect" and "mirror" agree)

use scirs2_core::ndarray::{array, Array, Array2, Array3, ArrayD, Dimension, Ix2, Ix3};
use scirs2_ndimage::filters::{pad_array, BorderMode};
use scirs2_ndimage::morphology::simple_morph::{
    grey_dilation_2d, grey_erosion_2d, morphological_gradient_2d,
};
use scirs2_ndimage::morphology::{
    area_opening_2d, binary_dilation, binary_erosion, binary_fill_holes, binary_hit_or_miss,
    black_tophat, disk_structure, generate_binary_structure, grey_dilation, grey_erosion,
    grey_erosion_2d_optimized, iterate_structure, label, remove_small_objects, Connectivity,
    MorphBorderMode,
};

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

// From here on SciPy 1.18.1; the arrays are defined by `sample` and `pattern`

fn sample(shape: &[usize]) -> ArrayD<f64> {
    let mut n = 0_u32;
    ArrayD::from_shape_simple_fn(shape, || {
        n += 1;
        f64::from((31 * n * n + 17 * n) % 101) / 10.0
    })
}

fn pattern<D: Dimension>(shape: D, digits: &str) -> Array<bool, D> {
    Array::from_shape_vec(shape, digits.chars().map(|c| c == '1').collect()).expect("shape")
}

fn digits<D: Dimension>(found: &Array<bool, D>) -> String {
    found.iter().map(|&v| if v { '1' } else { '0' }).collect()
}

const SPOTS: &str = "001010111000000011000000001101100010100001000110111001";
const LOPSIDED: &str = "101110";

#[test]
fn labels_count_the_objects() {
    let spots = pattern(Ix2(6, 9), SPOTS);
    let (labels, count) = label(&spots, None, None, None).expect("label");
    assert_eq!(count, 8);
    assert_eq!(
        labels.iter().copied().collect::<Vec<_>>(),
        [
            0, 0, 1, 0, 2, 0, 3, 3, 3, 0, 0, 0, 0, 0, 0, 0, 3, 3, 0, 0, 0, 0, 0, 0, 0, 0, 3, 4, 0,
            5, 5, 0, 0, 0, 6, 0, 4, 0, 0, 0, 0, 7, 0, 0, 0, 4, 4, 0, 7, 7, 7, 0, 0, 8
        ]
    );

    let corners = generate_binary_structure(2, Connectivity::Full).expect("structure");
    let corners = corners.into_dimensionality().expect("two axes");
    let (labels, count) = label(&spots, Some(&corners), None, None).expect("label");
    assert_eq!(count, 7);
    assert_eq!(
        labels.iter().copied().collect::<Vec<_>>(),
        [
            0, 0, 1, 0, 2, 0, 3, 3, 3, 0, 0, 0, 0, 0, 0, 0, 3, 3, 0, 0, 0, 0, 0, 0, 0, 0, 3, 4, 0,
            5, 5, 0, 0, 0, 3, 0, 4, 0, 0, 0, 0, 6, 0, 0, 0, 4, 4, 0, 6, 6, 6, 0, 0, 7
        ]
    );

    // Without corners of the cube, over edges
    let volume = pattern(Ix3(3, 4, 3), "001010011000000011000000001001000010");
    let (labels, count) = label(&volume, None, Some(Connectivity::FaceEdge), None).expect("label");
    assert_eq!(count, 2);
    assert_eq!(
        labels.iter().copied().collect::<Vec<_>>(),
        [
            0, 0, 1, 0, 1, 0, 0, 1, 1, 0, 0, 0, 0, 0, 0, 0, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0,
            1, 0, 0, 0, 0, 2, 0
        ]
    );
}

#[test]
fn a_structure_for_labels_has_to_be_symmetric() {
    let spots = pattern(Ix2(6, 9), SPOTS);
    assert!(label(&spots, Some(&pattern(Ix2(3, 3), "110010010")), None, None).is_err());
    assert!(label(&spots, Some(&Array2::from_elem((5, 5), true)), None, None).is_err());
}

#[test]
fn holes_are_filled_but_not_bays() {
    let ring = pattern(Ix2(6, 7), "000000001111100100010010101001000100011110");
    let filled = binary_fill_holes(&ring, None, None).expect("fill");
    assert_eq!(
        digits(&filled),
        "000000001111100111110011111001111100011110"
    );
    // Over the open corner, the background reaches the inside
    let corners = Array2::from_elem((3, 3), true);
    let filled = binary_fill_holes(&ring, Some(&corners), None).expect("fill");
    assert_eq!(digits(&filled), digits(&ring));
}

#[test]
fn iterated_structures_grow() {
    let cross = pattern(Ix2(3, 3), "010111010");
    let found = iterate_structure(&cross, 2).expect("iterate");
    assert_eq!(
        (found.dim(), digits(&found)),
        ((5, 5), "0010001110111110111000100".to_string())
    );
    let found = iterate_structure(&pattern(Ix2(2, 3), LOPSIDED), 3).expect("iterate");
    assert_eq!(
        (found.dim(), digits(&found)),
        ((4, 7), "1010101111111011111001111000".to_string())
    );
}

#[test]
fn balls_are_round_in_three_dimensions() {
    let ball = disk_structure(2.0, Some(3)).expect("ball");
    assert_eq!(ball.shape(), [5, 5, 5]);
    // Points of the integer lattice within a distance of 2
    assert_eq!(ball.iter().filter(|&&inside| inside).count(), 33);
}

#[test]
fn binary_operations_with_a_structure_of_even_size() {
    let spots = pattern(Ix2(6, 9), SPOTS);
    let lopsided = pattern(Ix2(2, 3), LOPSIDED);
    for (border_value, eroded, dilated) in [
        (
            false,
            "000000000000000000000000000000000000000000000000000000",
            "011111111000000111011110111111110110111111110111111011",
        ),
        (
            true,
            "000000011000000001000000000000000000000000000000000000",
            "111111111100000111111110111111110111111111111111111111",
        ),
    ] {
        let found = binary_erosion(
            &spots,
            Some(&lopsided),
            None,
            None,
            Some(border_value),
            None,
            None,
        );
        assert_eq!(digits(&found.expect("erosion")), eroded);
        let found = binary_dilation(
            &spots,
            Some(&lopsided),
            None,
            None,
            Some(border_value),
            None,
            None,
        );
        assert_eq!(digits(&found.expect("dilation")), dilated);
    }
    let found = binary_hit_or_miss(&spots, Some(&lopsided), None, None, None, None, None);
    assert_eq!(
        digits(&found.expect("hit or miss")),
        "000000000000000000000000000000000000000000000000000000"
    );
}

#[test]
fn grey_operations_in_every_mode() {
    let x = sample(&[4, 5]);
    let lopsided = pattern(Ix2(2, 3), LOPSIDED).into_dyn();
    let wide = [7, 7];
    let close = |found: &ArrayD<f64>, expected: &[f64]| {
        for (f, e) in found.iter().zip(expected) {
            assert!((f - e).abs() < 1e-12, "{found}, expected {expected:?}");
        }
    };
    for (mode, expected) in [
        (
            MorphBorderMode::Reflect,
            [
                5.7, 10.0, 5.9, 10.0, 5.2, 10.0, 10.0, 10.0, 5.9, 5.9, 10.0, 4.8, 5.7, 5.9, 5.9,
                5.7, 5.7, 5.7, 4.8, 1.4,
            ],
        ),
        (
            MorphBorderMode::Mirror,
            [
                5.7, 10.0, 5.9, 10.0, 5.9, 2.2, 10.0, 10.0, 5.9, 5.2, 10.0, 4.8, 5.7, 5.9, 5.9,
                5.7, 10.0, 5.2, 5.9, 5.2,
            ],
        ),
        (
            MorphBorderMode::Nearest,
            [
                5.7, 10.0, 5.9, 10.0, 5.2, 10.0, 10.0, 10.0, 5.9, 5.9, 10.0, 4.8, 5.7, 5.9, 5.9,
                5.7, 5.7, 5.7, 4.8, 1.4,
            ],
        ),
        (
            MorphBorderMode::Wrap,
            [
                5.7, 10.0, 5.9, 10.0, 5.2, 5.9, 10.0, 10.0, 5.9, 10.0, 10.0, 4.8, 5.7, 5.9, 10.0,
                5.7, 5.7, 5.9, 5.2, 5.9,
            ],
        ),
        (
            MorphBorderMode::Constant,
            [
                5.7, 10.0, 5.9, 10.0, 5.2, 4.5, 10.0, 10.0, 5.9, 5.2, 10.0, 4.8, 5.7, 5.9, 5.9,
                5.7, 5.7, 4.8, 4.5, 4.5,
            ],
        ),
    ] {
        let found = grey_dilation(&x, None, Some(&lopsided), Some(mode), Some(4.5), None);
        close(&found.expect("dilation"), &expected);
    }
    // The window is wider than the array
    for (mode, expected) in [
        (
            MorphBorderMode::Reflect,
            [
                0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
                0.0, 0.0, 0.0, 0.0,
            ],
        ),
        (
            MorphBorderMode::Mirror,
            [
                0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
                0.0, 0.0, 0.0, 0.0,
            ],
        ),
        (
            MorphBorderMode::Nearest,
            [
                0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
                0.0, 0.0, 0.0, 0.0,
            ],
        ),
        (
            MorphBorderMode::Wrap,
            [
                0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
                0.0, 0.0, 0.0, 0.0,
            ],
        ),
        (
            MorphBorderMode::Constant,
            [
                0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
                0.0, 0.0, 0.0, 0.0,
            ],
        ),
    ] {
        let found = grey_erosion(&x, Some(&wide), None, Some(mode), Some(4.5), None);
        close(&found.expect("erosion"), &expected);
    }
}

#[test]
fn a_border_value_surrounds_the_array() {
    let x: Array2<f64> = sample(&[4, 5]).into_dimensionality().expect("two axes");
    let value = Some(4.5);
    let found = grey_erosion_2d(&x, None, None, value, None).expect("erosion");
    close(
        &found.into_dyn(),
        &ArrayD::from_shape_vec(
            vec![4, 5],
            vec![
                0.6, 0.6, 2.2, 2.7, 3.8, 0.6, 0.6, 0.6, 0.6, 3.8, 0.6, 0.6, 0.0, 0.0, 0.0, 2.2,
                0.6, 0.0, 0.0, 0.0,
            ],
        )
        .expect("shape"),
        "erosion",
    );
    let found = grey_dilation_2d(&x, None, Some(2), value, None).expect("dilation");
    close(
        &found.into_dyn(),
        &ArrayD::from_shape_vec(
            vec![4, 5],
            vec![
                10.0, 10.0, 10.0, 10.0, 10.0, 10.0, 10.0, 10.0, 10.0, 10.0, 10.0, 10.0, 10.0, 10.0,
                10.0, 10.0, 10.0, 10.0, 10.0, 10.0,
            ],
        )
        .expect("shape"),
        "dilation",
    );
    let found = grey_erosion_2d_optimized(&x, None, None, None, None).expect("erosion");
    close(
        &found.into_dyn(),
        &ArrayD::from_shape_vec(
            vec![4, 5],
            vec![
                0.6, 0.6, 2.2, 2.7, 3.8, 0.6, 0.6, 0.6, 0.6, 3.8, 0.6, 0.6, 0.0, 0.0, 0.0, 2.2,
                0.6, 0.0, 0.0, 0.0,
            ],
        )
        .expect("shape"),
        "erosion without border value",
    );
}

/// The opening keeps at each level the connected parts with at least `area` pixels
#[test]
fn area_opening_by_its_definition() {
    let x: Array2<f64> = sample(&[9, 11])
        .mapv(|v| v.floor())
        .into_dimensionality()
        .expect("two axes");
    for (connectivity, neighbours) in [(4, Connectivity::Face), (8, Connectivity::Full)] {
        for area in [1, 2, 5, 20, 99] {
            let mut expected = Array2::<f64>::zeros(x.dim());
            for level in 0..=10 {
                let level = f64::from(level);
                let part = x.mapv(|v| v >= level);
                let kept = remove_small_objects(&part, area, Some(neighbours)).expect("parts");
                expected.zip_mut_with(&kept, |e, &k| {
                    if k {
                        *e = level
                    }
                });
            }
            assert_eq!(
                area_opening_2d(&x, area, connectivity).expect("opening"),
                expected
            );
        }
    }
}
