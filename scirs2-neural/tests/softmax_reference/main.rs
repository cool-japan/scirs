//! Softmax against PyTorch, for every axis of arrays with one to four dimensions, and as the
//! activation of a `Dense` layer that is trained.

mod data;

use data::*;
use scirs2_core::ndarray::{array, s, Array2, ArrayD};
use scirs2_core::random::rngs::SmallRng;
use scirs2_core::random::SeedableRng;
use scirs2_neural::layers::{Dense, Layer};
use scirs2_neural::losses::{Loss, MeanSquaredError};
use scirs2_neural::{activations, activations_minimal};

/// The same formula as in the script that made the reference values
fn values(shape: &[usize], factor: f64) -> ArrayD<f64> {
    let count: usize = shape.iter().product();
    let values = (1..=count).map(|i| 3.0 * (factor * i as f64).sin());
    ArrayD::from_shape_vec(shape.to_vec(), values.collect()).expect("shape")
}

fn assert_close(what: &str, a: &ArrayD<f64>, b: &[f64]) {
    assert_eq!(a.len(), b.len(), "{what}");
    for (i, (x, y)) in a.iter().zip(b).enumerate() {
        assert!(
            (x - y).abs() <= 1e-14,
            "{what}, element {i}: {x} instead of {y}"
        );
    }
}

#[test]
fn every_axis() {
    use activations::Activation;
    for (shape, axis, expected, gradient) in CASES {
        let (x, g) = (values(shape, 1.3), values(shape, 0.7));
        let what = format!("shape {shape:?}, axis {axis}");
        let softmax = activations::Softmax::new(*axis);
        let y = Activation::forward(&softmax, &x).expect("softmax");
        assert_close(&what, &y, expected);
        // This trait takes the output of the forward pass
        let back = Activation::backward(&softmax, &g, &y).expect("gradient");
        assert_close(&what, &back, gradient);
        // The layer takes the input
        let back = Layer::backward(&softmax, &x, &g).expect("gradient");
        assert_close(&what, &back, gradient);
    }
}

#[test]
fn every_axis_of_the_minimal_version() {
    use activations_minimal::{Activation, Softmax};
    for (shape, axis, expected, gradient) in CASES {
        let (x, g) = (values(shape, 1.3), values(shape, 0.7));
        let from_the_end = *axis as isize - shape.len() as isize;
        for axis in [*axis as isize, from_the_end] {
            let what = format!("shape {shape:?}, axis {axis}");
            let y = Softmax::new(axis).forward(&x).expect("softmax");
            assert_close(&what, &y, expected);
            let back = Softmax::new(axis).backward(&g, &x).expect("gradient");
            assert_close(&what, &back, gradient);
        }
    }
}

#[test]
fn extreme_values() {
    use activations_minimal::{Activation, Softmax};
    let x = array![
        [1e4, 0.0, 1e4],
        [f64::NEG_INFINITY, 1.0, 1.0],
        [f64::NAN, 1.0, 2.0],
        [-1e4, -1e4, -1e4 - 1000.0]
    ]
    .into_dyn();
    let both = [
        Softmax::new(-1).forward(&x).expect("softmax"),
        activations::Activation::forward(&activations::Softmax::new(1), &x).expect("softmax"),
    ];
    for y in both {
        for (row, expected) in [
            (0, [0.5, 0.0, 0.5]),
            (1, [0.0, 0.5, 0.5]),
            (3, [0.5, 0.5, 0.0]),
        ] {
            assert_eq!(y.slice(s![row, ..]).to_vec(), expected, "row {row}");
        }
        assert!(y.slice(s![2, ..]).iter().all(|v| v.is_nan()));
    }
}

/// A view with gaps and in the other order in memory
#[test]
fn memory_layouts() {
    use activations_minimal::{Activation, Softmax};
    let mut thinned = array![1.0, 9.0, 2.0, 9.0, 3.0];
    let expected = Softmax::new(0)
        .forward(&array![3.0, 2.0, 1.0].into_dyn())
        .expect("softmax");
    thinned.slice_collapse(s![..;-2]);
    let y = Softmax::new(0)
        .forward(&thinned.into_dyn())
        .expect("softmax");
    assert_close(
        "every second element, backwards",
        &y,
        &expected.into_raw_vec_and_offset().0,
    );
    let columns = values(&[3, 2], 1.3).reversed_axes();
    let y = Softmax::new(-1).forward(&columns).expect("softmax");
    let rows = columns.as_standard_layout().into_owned();
    let same = Softmax::new(-1).forward(&rows).expect("softmax");
    assert_eq!(y, same);
}

#[test]
fn axes_that_do_not_exist() {
    let x = values(&[2, 3], 1.3);
    for axis in [2, -3] {
        let softmax = activations_minimal::Softmax::new(axis);
        assert!(activations_minimal::Activation::forward(&softmax, &x).is_err());
        assert!(activations_minimal::Activation::backward(&softmax, &x, &x).is_err());
    }
    let softmax = activations::Softmax::new(2);
    assert!(activations::Activation::forward(&softmax, &x).is_err());
    assert!(activations::Activation::backward(&softmax, &x, &x).is_err());
}

fn dense(weights: ArrayD<f64>, biases: ArrayD<f64>) -> Dense<f64> {
    let mut layer =
        Dense::new(2, 3, Some("softmax"), &mut SmallRng::seed_from_u64(1)).expect("layer");
    layer.set_params(&[weights, biases]).expect("parameters");
    layer
}

fn targets() -> ArrayD<f64> {
    let classes = [0, 1, 2, 1];
    Array2::from_shape_fn((4, 3), |(i, j)| f64::from(u8::from(classes[i] == j))).into_dyn()
}

#[test]
fn training_a_dense_layer() {
    let mut layer = dense(values(&[2, 3], 0.9), values(&[3], 0.4));
    let (x, t, mse) = (values(&[4, 2], 1.1), targets(), MeanSquaredError::new());
    for expected in LOSSES {
        let y = layer.forward(&x).expect("forward");
        let loss = mse.forward(&y, &t).expect("loss");
        assert!((loss - expected).abs() < 1e-14, "{loss}, not {expected}");
        let g = mse.backward(&y, &t).expect("gradient");
        layer.backward(&x, &g).expect("backward");
        layer.update(0.5).expect("update");
    }
    let params = layer.params();
    assert_close("weights", &params[0], WEIGHTS);
    assert_close("biases", &params[1], BIASES);
}

#[test]
fn sequential_fit_with_a_softmax_output() {
    use scirs2_neural::models::sequential::Sequential;
    use scirs2_neural::models::{Model, TrainingConfig};
    use scirs2_neural::optimizers::SGD;
    let mut model = Sequential::new();
    model.add_layer(dense(values(&[2, 3], 0.9), values(&[3], 0.4)));
    let (x, t) = (values(&[4, 2], 1.1), targets());
    let config = TrainingConfig {
        batch_size: 4,
        shuffle: false,
        validation_split: 0.0,
        epochs: 5,
        learning_rate: 0.5,
        ..Default::default()
    };
    model
        .fit(
            &x,
            &t,
            &config,
            &MeanSquaredError::new(),
            &mut SGD::new(0.5),
        )
        .expect("fit");
    let losses = &model.training_history().train_loss;
    assert_eq!(losses.len(), 5);
    for (loss, expected) in losses.iter().zip(LOSSES) {
        assert!((loss - expected).abs() < 1e-13, "{loss}, not {expected}");
    }
    assert!(losses.windows(2).all(|w| w[1] < w[0]));
    let y = model.forward(&x).expect("forward");
    for row in y.rows() {
        assert!((row.sum() - 1.0).abs() < 1e-14);
    }
}

/// Every weight and bias of the layer by central differences
#[test]
fn finite_differences() {
    let (x, t, mse) = (values(&[4, 2], 1.1), targets(), MeanSquaredError::new());
    let params = [values(&[2, 3], 0.9), values(&[3], 0.4)];
    let loss = |params: &[ArrayD<f64>; 2]| {
        let layer = dense(params[0].clone(), params[1].clone());
        mse.forward(&layer.forward(&x).expect("forward"), &t)
            .expect("loss")
    };
    let mut layer = dense(params[0].clone(), params[1].clone());
    let y = layer.forward(&x).expect("forward");
    let g = mse.backward(&y, &t).expect("gradient");
    layer.backward(&x, &g).expect("backward");
    layer.update(1.0).expect("update");
    for (k, updated) in layer.params().iter().enumerate() {
        for (i, (new, old)) in updated.iter().zip(&params[k]).enumerate() {
            let shifted = |h: f64| {
                let mut p = params.clone();
                *p[k].iter_mut().nth(i).expect("element") += h;
                loss(&p)
            };
            let slope = (shifted(1e-5) - shifted(-1e-5)) / 2e-5;
            assert!(
                (old - new - slope).abs() < 1e-9,
                "parameter {k}, element {i}"
            );
        }
    }
}
