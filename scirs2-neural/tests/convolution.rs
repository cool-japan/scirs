//! `Conv2D` against PyTorch: outputs and gradients for every kind of padding
//!
//! The larger half of an odd total padding is at the end with `PaddingMode::Same`.

use scirs2_core::ndarray::{Array, ArrayD, Axis, IxDyn};
use scirs2_neural::layers::conv::PaddingMode;
use scirs2_neural::layers::{Conv2D, Layer};

fn wave(shape: &[usize], phase: f64) -> ArrayD<f64> {
    let mut x = phase;
    Array::from_shape_simple_fn(IxDyn(shape), || {
        x += 1.0;
        (x * x * 0.37 + x).sin()
    })
}

struct Case {
    input: [usize; 4],
    channels: usize,
    kernel: (usize, usize),
    stride: (usize, usize),
    padding: PaddingMode,
    output: [usize; 4],
    /// `sum(output * g)`, and the gradients of it times fixed numbers: input, weights, bias
    expected: [f64; 4],
}

#[test]
fn outputs_and_gradients() {
    use PaddingMode::{Custom, Same, Valid};
    let case = |input, channels, kernel, stride, padding, output, expected| Case {
        input,
        channels,
        kernel,
        stride,
        padding,
        output,
        expected,
    };
    let cases = [
        case(
            [1, 2, 5, 6],
            3,
            (3, 3),
            (1, 1),
            Same,
            [1, 3, 5, 6],
            [
                -6.221718704308,
                20.51370812665,
                8.489707880419,
                -1.434071105711,
            ],
        ),
        case(
            [2, 8, 5, 6],
            3,
            (3, 3),
            (1, 1),
            Same,
            [2, 3, 5, 6],
            [
                28.13926825399,
                18.10915224497,
                -11.12761742978,
                -1.849295567778,
            ],
        ),
        case(
            [2, 2, 8, 7],
            3,
            (3, 3),
            (2, 2),
            Same,
            [2, 3, 4, 4],
            [
                7.534120248057,
                0.7473126369093,
                4.03630381804,
                -1.333438975761,
            ],
        ),
        case(
            [1, 2, 5, 6],
            3,
            (2, 4),
            (1, 3),
            Same,
            [1, 3, 5, 2],
            [
                4.245191636782,
                7.239161273811,
                7.843025077808,
                0.7755953311064,
            ],
        ),
        case(
            [1, 2, 5, 6],
            3,
            (3, 2),
            (2, 1),
            Custom(2),
            [1, 3, 4, 9],
            [
                4.122704515517,
                -2.60627920701,
                -7.029281522617,
                1.136349005993,
            ],
        ),
        case(
            [3, 2, 5, 6],
            4,
            (3, 2),
            (2, 1),
            Valid,
            [3, 4, 2, 5],
            [
                26.73341737688,
                27.27993916153,
                9.955964777179,
                -7.379385435035,
            ],
        ),
    ];
    for (n, c) in cases.iter().enumerate() {
        let mut layer = Conv2D::<f64>::new(c.input[1], c.channels, c.kernel, c.stride, None)
            .expect("layer")
            .with_padding(c.padding);
        let weights = wave(&[c.channels, c.input[1], c.kernel.0, c.kernel.1], 2.0);
        layer
            .set_params(&[weights, wave(&[c.channels], 5.0)])
            .expect("parameters");
        let x = wave(&c.input, 0.3);
        let y = layer.forward(&x).expect("output");
        assert_eq!(y.shape(), c.output, "case {n}");
        let g = wave(y.shape(), 7.0);
        let by_input = layer.backward(&x, &g).expect("gradient");
        let mix = |a: &ArrayD<f64>| (a * &wave(a.shape(), 1.0)).sum();
        let gradients = layer.gradients();
        let found = [
            (&y * &g).sum(),
            mix(&by_input),
            mix(&gradients[0]),
            mix(&gradients[1]),
        ];
        for (found, expected) in found.iter().zip(&c.expected) {
            assert!(
                (found - expected).abs() < 1e-10 * expected.abs().max(1.0),
                "case {n}: {found} instead of {expected}"
            );
        }
    }
}

/// The padding once was at the end only for a single image, and on both sides for more of them.
#[test]
fn an_image_gives_the_same_alone_and_in_a_batch() {
    let layer = Conv2D::<f64>::new(8, 3, (3, 3), (1, 1), None)
        .expect("layer")
        .with_padding(PaddingMode::Same);
    let x = wave(&[2, 8, 5, 5], 0.0);
    let both = layer.forward(&x).expect("output");
    let first = x.index_axis(Axis(0), 0).insert_axis(Axis(0)).to_owned();
    let alone = layer.forward(&first).expect("output");
    let difference = &alone.index_axis(Axis(0), 0) - &both.index_axis(Axis(0), 0);
    assert!(difference.iter().all(|d| d.abs() < 1e-12));
}
