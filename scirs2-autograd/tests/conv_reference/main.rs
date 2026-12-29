//! `conv2d_transpose` and `conv2d` against PyTorch, for both element types
//!
//! With the feature `blas`, the matrix product under `conv2d_transpose` ignored its transposition
//! flags, so that the values and both gradients were wrong. The only test before used arrays of
//! ones.

mod data;

use data::{Case, CASES};
use scirs2_autograd as ag;
use scirs2_autograd::tensor_ops as T;
use scirs2_core::ndarray::{Array, ArrayD, IxDyn};

fn values(shape: &[usize], factor: f64) -> ArrayD<f64> {
    let count: usize = shape.iter().product();
    let list = (0..count)
        .map(|i| (factor * ((i + 1) * (i + 1)) as f64).sin())
        .collect();
    Array::from_shape_vec(IxDyn(shape), list).expect("shape")
}

/// The entries that are in the table, see there
fn picked(list: &[f64]) -> Vec<f64> {
    let total = list
        .iter()
        .zip(values(&[list.len()], 0.37))
        .map(|(a, b)| a * b)
        .sum();
    let mut some: Vec<f64> = list
        .iter()
        .step_by((list.len() / 24).max(1))
        .copied()
        .collect();
    some.push(total);
    some
}

fn compare(what: &str, case: &Case, found: &[f64], right: &[f64], eps: f64) -> bool {
    let kind = if case.transposed {
        "conv2d_transpose"
    } else {
        "conv2d"
    };
    let label = format!(
        "{kind}, {what}, x {:?}, w {:?}, pad {}, stride {}",
        case.x, case.w, case.pad, case.stride
    );
    assert_eq!(found.len(), right.len(), "{label}: number of entries");
    let scale = right.iter().fold(1.0_f64, |a, b| a.max(b.abs()));
    let error = found
        .iter()
        .zip(right)
        .map(|(a, b)| {
            if a.is_finite() {
                (a - b).abs() / scale
            } else {
                f64::INFINITY
            }
        })
        .fold(0.0, f64::max);
    let good = error <= eps;
    println!(
        "{} {label}: {error:.1e}",
        if good { "right" } else { "WRONG" }
    );
    good
}

macro_rules! against_pytorch {
    ($name:ident, $ty:ty, $transposed:expr, $eps:expr) => {
        #[test]
        fn $name() {
            let mut good = true;
            for case in CASES.iter().filter(|c| c.transposed == $transposed) {
                let results = ag::run(|ctx: &mut ag::Context<$ty>| {
                    let to = |a: ArrayD<f64>| a.mapv(|v| v as $ty);
                    let x = T::variable(to(values(case.x, 1.3)), ctx);
                    let w = T::variable(to(values(case.w, 0.9)), ctx);
                    let y = if case.transposed {
                        T::conv2d_transpose(x, w, case.pad, case.stride)
                    } else {
                        T::conv2d(x, w, case.pad, case.stride)
                    };
                    let gy = T::convert_to_tensor(to(values(case.output_shape, 0.7)), ctx);
                    let g = T::grad(&[T::sum_all(y * gy)], &[x, w]);
                    [y, g[0], g[1]].map(|t| t.eval(ctx).expect("evaluation"))
                });
                let shapes = [case.output_shape, case.x, case.w];
                let right = [case.output, case.grad_x, case.grad_w];
                for (i, what) in ["output", "gradient of x", "gradient of w"]
                    .iter()
                    .enumerate()
                {
                    assert_eq!(results[i].shape(), shapes[i], "{what}");
                    let list: Vec<f64> = results[i].iter().map(|&v| f64::from(v)).collect();
                    good &= compare(what, case, &picked(&list), right[i], $eps);
                }
            }
            assert!(good, "see the list above");
        }
    };
}

against_pytorch!(conv2d_transpose_double_precision, f64, true, 1e-13);
against_pytorch!(conv2d_transpose_single_precision, f32, true, 1e-5);
against_pytorch!(conv2d_double_precision, f64, false, 1e-13);
against_pytorch!(conv2d_single_precision, f32, false, 1e-5);
