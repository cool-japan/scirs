//! `models::Sequential::{fit, train_batch}` and `distillation::distill` against PyTorch, against
//! the loop with `layers::Sequential` and against finite differences.

mod data;

use data::*;
use scirs2_core::ndarray::{s, Array2, ArrayD};
use scirs2_core::random::rngs::SmallRng;
use scirs2_core::random::SeedableRng;
use scirs2_neural::distillation::{distill, DistillationConfig};
use scirs2_neural::layers::{Dense, Layer};
use scirs2_neural::losses::{Loss, MeanSquaredError};
use scirs2_neural::models::sequential::Sequential;
use scirs2_neural::models::{Model, TrainingConfig};
use scirs2_neural::optimizers::{Adam, Optimizer, SGD};

fn matrix(values: &[f64], cols: usize) -> ArrayD<f64> {
    Array2::from_shape_vec((values.len() / cols, cols), values.to_vec())
        .expect("shape")
        .into_dyn()
}

fn dense(weights: &[f64], biases: &[f64], activation: Option<&str>) -> Dense<f64> {
    let (inputs, outputs) = (weights.len() / biases.len(), biases.len());
    let mut layer =
        Dense::new(inputs, outputs, activation, &mut SmallRng::seed_from_u64(1)).expect("layer");
    let biases = ArrayD::from_shape_vec(vec![outputs], biases.to_vec()).expect("shape");
    layer
        .set_params(&[matrix(weights, outputs), biases])
        .expect("parameters");
    layer
}

fn model() -> Sequential<f64> {
    let mut m = Sequential::new();
    m.add_layer(dense(&W1, &B1, Some("tanh")))
        .add_layer(dense(&W2, &B2, None));
    m
}

fn weights<'a>(layers: impl IntoIterator<Item = &'a (dyn Layer<f64> + Send + Sync)>) -> Vec<f64> {
    layers
        .into_iter()
        .flat_map(|l| l.params())
        .flat_map(|p| p.into_iter())
        .collect()
}

fn model_weights(m: &Sequential<f64>) -> Vec<f64> {
    weights(m.layers().iter().map(|l| l.as_ref() as _))
}

fn assert_close(what: &str, a: &[f64], b: &[f64], tolerance: f64) {
    assert_eq!(a.len(), b.len(), "{what}");
    for (i, (x, y)) in a.iter().zip(b).enumerate() {
        assert!(
            (x - y).abs() <= tolerance,
            "{what}, element {i}: {x} instead of {y}"
        );
    }
}

fn config(epochs: usize) -> TrainingConfig {
    TrainingConfig {
        epochs,
        batch_size: 4,
        shuffle: false,
        validation_split: 0.0,
        verbose: 0,
        ..Default::default()
    }
}

/// Three epochs over 10 samples in batches of 4, 4 and 2
#[test]
fn fit_like_pytorch() {
    let mut sgd = SGD::new(0.1);
    let mut momentum = SGD::new_with_config(0.05, 0.9, 0.0);
    let mut adam = Adam::new(0.01, 0.9, 0.999, 1e-8);
    type Case<'a> = (&'a str, &'a mut dyn Optimizer<f64>, &'a [f64], &'a [f64]);
    let cases: [Case; 3] = [
        ("SGD", &mut sgd, &SGD_WEIGHTS, &SGD_LOSSES),
        (
            "momentum",
            &mut momentum,
            &MOMENTUM_WEIGHTS,
            &MOMENTUM_LOSSES,
        ),
        ("Adam", &mut adam, &ADAM_WEIGHTS, &ADAM_LOSSES),
    ];
    for (name, optimizer, expected, losses) in cases {
        let mut m = model();
        m.fit(
            &matrix(&X, 3),
            &matrix(&Y, 2),
            &config(3),
            &MeanSquaredError::new(),
            optimizer,
        )
        .expect("fit");
        assert_close(name, &model_weights(&m), expected, 1e-13);
        // the mean over the samples, not over the batches of different sizes
        assert_close(name, &m.training_history().train_loss, losses, 1e-14);
        assert!(
            m.training_history().val_loss.is_empty(),
            "there are no validation data"
        );
    }
}

/// The same batches give the same weights as the loop with `layers::Sequential`.
#[test]
fn train_batch_like_the_loop_with_layers() {
    let loss = MeanSquaredError::new();
    let (x, y) = (matrix(&X, 3), matrix(&Y, 2));
    let mut m = model();
    let mut other = scirs2_neural::layers::Sequential::<f64>::new();
    other.add(dense(&W1, &B1, Some("tanh")));
    other.add(dense(&W2, &B2, None));
    let mut optimizer = SGD::new(0.1);
    for step in 0..6 {
        let rows = s![(step % 3) * 3..(step % 3) * 3 + 3, ..];
        let (bx, by) = (
            x.slice(rows).to_owned().into_dyn(),
            y.slice(rows).to_owned().into_dyn(),
        );
        let a = m
            .train_batch(&bx, &by, &loss, &mut optimizer)
            .expect("train_batch");
        let out = other.forward(&bx).expect("forward");
        let b: f64 = loss.forward(&out, &by).expect("loss");
        other
            .backward(&bx, &loss.backward(&out, &by).expect("gradient"))
            .expect("backward");
        other.update(0.1).expect("update");
        assert_eq!(a, b, "loss of step {step}");
    }
    assert_close(
        "weights",
        &model_weights(&m),
        &weights([&other as _]),
        1e-15,
    );
}

/// A step of gradient descent with rate 1 changes the weights by the gradient.
#[test]
fn step_against_finite_differences() {
    let loss = MeanSquaredError::new();
    let (x, y) = (matrix(&X, 3), matrix(&Y, 2));
    let mut m = model();
    let before = model_weights(&m);
    m.train_batch(&x, &y, &loss, &mut SGD::new(1.0))
        .expect("train_batch");
    let after = model_weights(&m);
    let h = 1e-6;
    for i in 0..before.len() {
        let shifted = |d: f64| {
            let mut w = before.clone();
            w[i] += d;
            let mut n = Sequential::new();
            n.add_layer(dense(&w[..12], &w[12..16], Some("tanh")));
            n.add_layer(dense(&w[16..24], &w[24..], None));
            n.evaluate(&x, &y, &loss).expect("loss")
        };
        let slope = (shifted(h) - shifted(-h)) / (2.0 * h);
        let gradient = before[i] - after[i];
        assert!(
            (slope - gradient).abs() < 1e-8,
            "{i}: {gradient} instead of {slope}"
        );
    }
}

/// The last 30 % of the rows are for validation: they do not train, and the history has their loss.
#[test]
fn validation_data() {
    let loss = MeanSquaredError::new();
    let (x, y) = (matrix(&X, 3), matrix(&Y, 2));
    let (x7, y7) = (matrix(&X[..21], 3), matrix(&Y[..14], 2));
    let (x3, y3) = (matrix(&X[21..], 3), matrix(&Y[14..], 2));
    let mut m = model();
    let split = TrainingConfig {
        validation_split: 0.3,
        ..config(2)
    };
    m.fit(&x, &y, &split, &loss, &mut SGD::new(0.1))
        .expect("fit");
    let mut n = model();
    let mut losses = Vec::new();
    for _ in 0..2 {
        n.fit(&x7, &y7, &config(1), &loss, &mut SGD::new(0.1))
            .expect("fit");
        losses.push(n.evaluate(&x3, &y3, &loss).expect("evaluate"));
    }
    assert_eq!(model_weights(&m), model_weights(&n));
    assert_eq!(m.training_history().val_loss, losses);
}

/// Shuffling changes the order of the training rows, and nothing else.
#[test]
fn shuffled_batches() {
    let loss = MeanSquaredError::new();
    let (x, y) = (matrix(&X, 3), matrix(&Y, 2));
    let run = |shuffle: bool, batch_size: usize| {
        let mut m = model();
        let c = TrainingConfig {
            shuffle,
            batch_size,
            ..config(200)
        };
        m.fit(&x, &y, &c, &loss, &mut SGD::new(0.1)).expect("fit");
        (model_weights(&m), m.training_history().train_loss.clone())
    };
    assert_ne!(run(true, 4).0, run(false, 4).0);
    assert_eq!(run(true, 4), run(true, 4), "a run can be repeated");
    assert_close("one batch", &run(true, 10).0, &run(false, 10).0, 1e-10);
    let losses = run(true, 4).1;
    assert!(
        losses[199] < 0.1 * losses[0],
        "{} -> {}",
        losses[0],
        losses[199]
    );
}

#[test]
fn input_that_cannot_train() {
    let loss = MeanSquaredError::new();
    let (x, y) = (matrix(&X, 3), matrix(&Y, 2));
    let mut fit = |x: &ArrayD<f64>, y: &ArrayD<f64>, c: TrainingConfig| {
        model().fit(x, y, &c, &loss, &mut SGD::new(0.1))
    };
    assert!(fit(
        &x,
        &y,
        TrainingConfig {
            batch_size: 0,
            ..config(1)
        }
    )
    .is_err());
    assert!(fit(
        &x,
        &y,
        TrainingConfig {
            validation_split: 1.0,
            ..config(1)
        }
    )
    .is_err());
    assert!(fit(&x, &matrix(&Y[..18], 2), config(1)).is_err());
    assert!(fit(&matrix(&[], 3), &matrix(&[], 2), config(1)).is_err());
}

fn batches(values: &[f64], cols: usize) -> Vec<ArrayD<f64>> {
    let all = matrix(values, cols);
    [0..4, 4..8, 8..10]
        .map(|r| all.slice(s![r, ..]).to_owned().into_dyn())
        .to_vec()
}

#[test]
fn distill_like_pytorch() {
    let teacher = dense(&TEACHER_W, &TEACHER_B, None);
    let data = batches(&X, 3);
    let labels = batches(&ONE_HOT, 3);
    let cases = [
        (
            Some(&labels[..]),
            3.0,
            0.7,
            0.3,
            &DISTILLED_WEIGHTS,
            &DISTILLED_LOSSES,
        ),
        (None, 2.0, 1.0, 0.0, &SOFT_WEIGHTS, &SOFT_LOSSES),
    ];
    for (targets, temperature, alpha, beta, expected, losses) in cases {
        let mut student = dense(&STUDENT_W, &[0.0; 3], None);
        let c = DistillationConfig {
            temperature,
            alpha,
            beta,
            epochs: 5,
            learning_rate: 0.5,
        };
        let r = distill(&teacher, &mut student, &data, targets, &c).expect("distill");
        assert_close("weights", &weights([&student as _]), expected, 1e-13);
        assert_close("losses", &r.loss_history, losses, 1e-13);
        assert_eq!(r.final_loss, r.loss_history[4]);
        assert_eq!(
            weights([&teacher as _]),
            [&TEACHER_W[..], &TEACHER_B[..]].concat()
        );
    }
}

/// One step with the whole data as one batch: the change of the weights is the gradient of the
/// loss that `distill` reports.
#[test]
fn distillation_step_against_finite_differences() {
    let teacher = dense(&TEACHER_W, &TEACHER_B, None);
    let (data, labels) = ([matrix(&X, 3)], [matrix(&ONE_HOT, 3)]);
    let start: Vec<f64> = STUDENT_W.iter().copied().chain([0.0; 3]).collect();
    let run = |w: &[f64], learning_rate: f64| {
        let mut student = dense(&w[..9], &w[9..], None);
        let c = DistillationConfig {
            temperature: 2.5,
            alpha: 0.6,
            beta: 0.8,
            epochs: 1,
            learning_rate,
        };
        let r = distill(&teacher, &mut student, &data, Some(&labels), &c).expect("distill");
        (weights([&student as _]), r.final_loss)
    };
    let after = run(&start, 1.0).0;
    let h = 1e-5;
    for i in 0..start.len() {
        let shifted = |d: f64| {
            let mut w = start.clone();
            w[i] += d;
            run(&w, 0.0).1
        };
        let slope = (shifted(h) - shifted(-h)) / (2.0 * h);
        let gradient = start[i] - after[i];
        assert!(
            (slope - gradient).abs() < 1e-8,
            "{i}: {gradient} instead of {slope}"
        );
    }
}
