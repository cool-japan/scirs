//! Every method and every product against the product of the original numbers

use super::super::*;
use crate::matrixfree::MatrixFreeOp;
use scirs2_core::ndarray::{s, Array1, Array2, ArrayView1, ArrayView2};

const METHODS: [QuantizationMethod; 10] = [
    QuantizationMethod::Uniform,
    QuantizationMethod::Symmetric,
    QuantizationMethod::Affine,
    QuantizationMethod::PowerOfTwo,
    QuantizationMethod::Int4,
    QuantizationMethod::UInt4,
    QuantizationMethod::Float16,
    QuantizationMethod::BFloat16,
    QuantizationMethod::PerChannelSymmetric,
    QuantizationMethod::PerChannelAffine,
];

/// Values from -3 to 9 (`shift` 3) or from 2 to 14, in no order.
fn matrix(rows: usize, cols: usize, shift: f32) -> Array2<f32> {
    Array2::from_shape_fn((rows, cols), |(i, j)| {
        let t = ((i * 37 + j * 11) % 101) as f32 / 100.0;
        12.0 * t - shift
    })
}

/// Largest distance between a value and its code, for 8 bits where the method
/// has a choice.
fn step(a: &ArrayView2<f32>, method: QuantizationMethod) -> f32 {
    let low = a.iter().copied().fold(f32::INFINITY, f32::min);
    let high = a.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let largest = high.abs().max(low.abs());
    let scale = match method {
        QuantizationMethod::Symmetric | QuantizationMethod::PerChannelSymmetric => largest / 127.0,
        QuantizationMethod::Int4 => largest / 7.0,
        QuantizationMethod::UInt4 => (high - low) / 15.0,
        QuantizationMethod::PowerOfTwo => 2.0 * (high - low) / 255.0,
        QuantizationMethod::Float16 => largest / 1024.0,
        QuantizationMethod::BFloat16 => largest / 128.0,
        // The zero point is rounded, too.
        _ => 2.0 * (high - low) / 255.0,
    };
    0.5 * scale + 1e-5
}

fn assert_near<'a>(
    found: impl IntoIterator<Item = &'a f32>,
    exact: impl IntoIterator<Item = &'a f32>,
    bound: f32,
    what: &str,
) {
    for (f, e) in found.into_iter().zip(exact) {
        assert!((f - e).abs() <= bound, "{what}: {f} instead of {e}");
    }
}

fn sum(x: &ArrayView1<f32>) -> f32 {
    x.iter().map(|v| v.abs()).sum()
}

#[test]
fn all_methods_keep_the_values() {
    for shift in [3.0, -2.0, 20.0] {
        let a = matrix(9, 7, shift);
        for method in METHODS {
            let bound = step(&a.view(), method);
            let (q, p) = quantize_matrix(&a.view(), 8, method);
            let what = format!("{method:?}, shift {shift}");
            assert_near(&dequantize_matrix(&q, &p), &a, bound, &what);
            assert_near(&fake_quantize(&a.view(), 8, method), &a, bound, &what);
            let column = a.column(2);
            let (q, p) = quantize_vector(&column, 8, method);
            assert_near(&dequantize_vector(&q, &p), &column, bound, &what);
            // Views that are not contiguous
            let part = a.slice(s![..;2, 1..;3]);
            let (q, p) = quantize_matrix(&part, 8, method);
            assert_near(&dequantize_matrix(&q, &p), &part, bound, &what);
        }
    }
}

#[test]
fn fewer_bits_have_fewer_codes() {
    let a = matrix(20, 20, 3.0);
    for bits in 2..=8u8 {
        for method in [
            QuantizationMethod::Uniform,
            QuantizationMethod::Symmetric,
            QuantizationMethod::Affine,
            QuantizationMethod::PerChannelAffine,
        ] {
            let (q, p) = quantize_matrix(&a.view(), bits, method);
            let codes = get_quantizedmatrix_2d_i8(&q).expect("codes");
            let half = 1i32 << (bits - 1);
            assert!(codes.iter().all(|&c| (-half..half).contains(&i32::from(c))));
            let bound = 12.0 / (half - 1) as f32;
            assert_near(&dequantize_matrix(&q, &p), &a, bound, "bits");
        }
    }
}

#[test]
fn constant_and_zero_matrices() {
    for value in [0.0f32, 1e-9, -4.0, 1e6] {
        let a = Array2::from_elem((3, 5), value);
        for method in METHODS {
            if matches!(
                method,
                QuantizationMethod::Float16 | QuantizationMethod::BFloat16
            ) {
                continue;
            }
            let (q, p) = quantize_matrix(&a.view(), 8, method);
            let bound = match method {
                // The last code need not be reached by a power of two.
                QuantizationMethod::PowerOfTwo => 0.004,
                _ => 1e-6,
            } * value.abs();
            assert_near(
                &dequantize_matrix(&q, &p),
                &a,
                bound,
                &format!("{method:?}"),
            );
        }
    }
}

#[test]
fn products_of_all_pairs_of_methods() {
    let (a, b) = (matrix(5, 13, 3.0), matrix(13, 6, -2.0));
    let x = b.column(1);
    let (exact, exact_vector) = (a.dot(&b), a.dot(&x));
    let largest = |m: &Array2<f32>| m.iter().fold(0.0f32, |s, v| s.max(v.abs()));
    for first in METHODS {
        let ea = step(&a.view(), first);
        let (qa, pa) = quantize_matrix(&a.view(), 8, first);
        let y = simd_quantized_matvec(&qa, &pa, &x).expect("matvec");
        let bound = ea * sum(&x) + 1e-3;
        assert_near(&y, &exact_vector, bound, &format!("{first:?} x"));
        for second in METHODS {
            let eb = step(&b.view(), second);
            let bound = 13.0 * (ea * largest(&b) + eb * largest(&a) + ea * eb) + 1e-3;
            let what = format!("{first:?} {second:?}");
            let (qb, pb) = quantize_matrix(&b.view(), 8, second);
            let y = simd_quantized_matmul(&qa, &pa, &qb, &pb).expect("simd matmul");
            assert_near(&y, &exact, bound, &what);
            let y = quantized_matmul(&qa, &pa, &qb, &pb).expect("matmul");
            assert_near(&y, &exact, bound, &what);
            let y = fused_quantized_matmul_chain(&[&qa, &qb], &[&pa, &pb]).expect("chain");
            assert_near(&y, &exact, bound, &what);

            let (qx, px) = quantize_vector(&x, 8, second);
            let y = quantized_matvec(&qa, &pa, &qx, &px).expect("matvec");
            assert_near(&y, &exact_vector, bound, &what);
            let row = a.row(2);
            let (qr, pr) = quantize_vector(&row, 8, first);
            let exact_dot = [row.dot(&x)];
            let y = [quantized_dot(&qr, &pr, &qx, &px).expect("dot")];
            assert_near(&y, &exact_dot, bound, &what);
            let y = [simd_quantized_dot(&qr, &pr, &qx, &px).expect("dot")];
            assert_near(&y, &exact_dot, bound, &what);
        }
    }
}

#[test]
fn long_chains_do_not_overflow() {
    // 127^4 * 20^3 does not fit into 32 bits.
    let a = Array2::from_elem((20, 20), 0.05f32);
    let (q, p) = quantize_matrix(&a.view(), 8, QuantizationMethod::Symmetric);
    let (q, p) = (vec![&q; 5], vec![&p; 5]);
    let product = fused_quantized_matmul_chain(&q, &p).expect("chain");
    let x = Array1::ones(20);
    let y = fused_quantized_matvec_sequence(&q, &p, &x.view(), false).expect("sequence");
    for v in product.iter().map(|v| v * 20.0).chain(y) {
        assert!((v - 1.0).abs() < 0.01, "{v}");
    }
}

#[test]
fn operators_of_all_methods() {
    let a = matrix(8, 8, 3.0);
    let x = Array1::from_shape_fn(8, |i| (i as f32 * 0.9).sin());
    for method in METHODS {
        let bound = step(&a.view(), method) * sum(&x.view()) + 1e-3;
        let what = format!("{method:?}");

        let op = QuantizedMatrixFreeOp::frommatrix(&a.view(), 8, method).expect("matrix");
        assert_near(
            &op.apply(&x.view()).expect("apply"),
            &a.dot(&x),
            bound,
            &what,
        );

        let path = std::env::temp_dir().join(format!("quantized_accuracy_{method:?}.bin"));
        let path = path.to_str().expect("path");
        // The file has one affine code for all methods.
        let coarse = match method {
            QuantizationMethod::PowerOfTwo | QuantizationMethod::Float16 => 2.0,
            _ => 1.1,
        } * bound
            + 0.1;
        let stored = ChunkedQuantizedMatrix::new(&a.view(), 8, method, path).expect("file");
        let loaded = ChunkedQuantizedMatrix::<f32>::from_file(path).expect("file");
        let free = stored.tomatrix_free_op().expect("operator");
        for y in [
            stored.apply(&x.view()),
            loaded.apply(&x.view()),
            free.apply(&x.view()),
        ] {
            assert_near(&y.expect("apply"), &a.dot(&x), coarse, &what);
        }
        std::fs::remove_file(path).expect("remove");

        let (p, q) = (a.slice(s![..3, ..5]), a.slice(s![3.., 5..]));
        let op = QuantizedMatrixFreeOp::block_diagonal(vec![p, q], 8, method).expect("blocks");
        let mut dense = Array2::zeros((8, 8));
        dense.slice_mut(s![..3, ..5]).assign(&p);
        dense.slice_mut(s![3.., 5..]).assign(&q);
        let y = op.apply(&x.view()).expect("apply");
        assert_near(&y, &dense.dot(&x), bound, &what);

        let bands = vec![
            (0, a.row(0)),
            (2, a.slice(s![1, ..6])),
            (-3, a.slice(s![2, ..5])),
        ];
        let op = QuantizedMatrixFreeOp::banded(8, bands, 8, method).expect("bands");
        let mut dense = Array2::zeros((8, 8));
        let (mut places, mut values) = (Vec::new(), Vec::new());
        for (r, c, band) in [(0, 0, 0), (0, 2, 1), (3, 0, 2)] {
            for i in 0..8 - r - c {
                dense[[i + r, i + c]] = a[[band, i]];
                places.push((i + r, i + c));
                values.push(a[[band, i]]);
            }
        }
        let y = op.apply(&x.view()).expect("apply");
        assert_near(&y, &dense.dot(&x), bound, &what);
        assert!(!op.is_symmetric());

        let values = Array1::from_vec(values);
        let op =
            QuantizedMatrixFreeOp::sparse(8, 8, places, &values.view(), 8, method).expect("sparse");
        let y = op.apply(&x.view()).expect("apply");
        assert_near(&y, &dense.dot(&x), bound, &what);
    }
}

#[test]
fn symmetry_is_read_from_the_values() {
    let method = QuantizationMethod::Symmetric;
    let places = vec![(0, 0), (0, 1), (1, 0), (1, 1)];
    for (values, symmetric) in [
        ([2.0f32, 1.0, 1.0, 3.0], true),
        ([2.0, 1.0, -1.0, 3.0], false),
    ] {
        let values = Array1::from_vec(values.to_vec());
        let op = QuantizedMatrixFreeOp::sparse(2, 2, places.clone(), &values.view(), 8, method)
            .expect("sparse");
        assert_eq!(op.is_symmetric(), symmetric);
        let (above, below) = (values.slice(s![1..2]), values.slice(s![2..3]));
        let op = QuantizedMatrixFreeOp::banded(2, vec![(1, above), (-1, below)], 8, method)
            .expect("banded");
        assert_eq!(op.is_symmetric(), symmetric);
        let block = values.to_shape((2, 2)).expect("shape").to_owned();
        let op =
            QuantizedMatrixFreeOp::block_diagonal(vec![block.view()], 8, method).expect("blocks");
        assert_eq!(op.is_symmetric(), symmetric);
    }
}
