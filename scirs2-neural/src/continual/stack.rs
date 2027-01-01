//! Parameters, gradients and optimizer steps of a stack of layers

use crate::error::{NeuralError, Result};
use crate::layers::{Dense, Layer};
use scirs2_core::ndarray::prelude::*;
use scirs2_core::random::seq::SliceRandom;
use scirs2_core::random::{rngs::StdRng, SeedableRng};

pub(crate) type Layers = [Box<dyn Layer<f32> + Send + Sync>];
pub(crate) type Tensors = Vec<ArrayD<f32>>;

/// Mini-batches have at most this many samples
pub(crate) const BATCH_SIZE: usize = 32;
/// Smallest probability in a logarithm
const SMALLEST: f32 = 1e-30;

/// Outputs of a stack and what its backward pass needs
pub(crate) struct Trace {
    inputs: Tensors,
    pub(crate) output: ArrayD<f32>,
}

pub(crate) fn forward(layers: &Layers, input: ArrayD<f32>) -> Result<Trace> {
    let mut inputs = Vec::with_capacity(layers.len());
    let mut output = input;
    for layer in layers {
        let next = layer.forward(&output)?;
        inputs.push(std::mem::replace(&mut output, next));
    }
    Ok(Trace { inputs, output })
}

/// Gradients of all parameters, in the order of [`parameters`], and of the input
///
/// The trace must come from the last forward pass, because the layers keep values of their own.
pub(crate) fn backward(
    layers: &Layers,
    trace: &Trace,
    grad_output: ArrayD<f32>,
) -> Result<(Tensors, ArrayD<f32>)> {
    let mut grad = grad_output;
    let mut gradients = Vec::with_capacity(layers.len());
    for (layer, input) in layers.iter().zip(&trace.inputs).rev() {
        grad = layer.backward(input, &grad)?;
        gradients.push(layer.gradients());
    }
    Ok((gradients.into_iter().rev().flatten().collect(), grad))
}

/// Copies of dense layers, the only ones that can be copied
pub(crate) fn copy_layers(layers: &Layers) -> Result<Vec<Box<dyn Layer<f32> + Send + Sync>>> {
    layers
        .iter()
        .map(|layer| {
            let dense = layer.as_any().downcast_ref::<Dense<f32>>().ok_or_else(|| {
                NeuralError::InvalidArchitecture(format!(
                    "A layer of type {} cannot be copied",
                    layer.layer_type()
                ))
            })?;
            Ok(Box::new(dense.clone()) as Box<dyn Layer<f32> + Send + Sync>)
        })
        .collect()
}

pub(crate) fn parameters(layers: &Layers) -> Tensors {
    layers.iter().flat_map(|layer| layer.params()).collect()
}

pub(crate) fn set_parameters(layers: &mut Layers, params: &[ArrayD<f32>]) -> Result<()> {
    let counts: Vec<usize> = layers.iter().map(|layer| layer.params().len()).collect();
    if counts.iter().sum::<usize>() != params.len() {
        return Err(NeuralError::InvalidArgument(format!(
            "{} parameter tensors given for a model with {}",
            params.len(),
            counts.iter().sum::<usize>()
        )));
    }
    let mut rest = params;
    for (layer, count) in layers.iter_mut().zip(counts) {
        let (own, others) = rest.split_at(count);
        rest = others;
        if count > 0 {
            layer.set_params(own)?;
        }
    }
    Ok(())
}

/// Error for layers whose parameters cannot be trained through [`Layer::params`] and
/// [`Layer::gradients`]
pub(crate) fn check_trainable(layers: &Layers, sample: ArrayD<f32>) -> Result<()> {
    let refuse = |index: usize, reason: &str| {
        Err(NeuralError::TrainingError(format!(
            "Layer {index} ({}) {reason}",
            layers[index].layer_type()
        )))
    };
    if parameters(layers).is_empty() {
        return Err(NeuralError::TrainingError(
            "The model has no parameters to train".to_string(),
        ));
    }
    let trace = forward(layers, sample)?;
    let ones = ArrayD::from_shape_fn(trace.output.raw_dim(), |i| {
        1.0 / (1.0 + i[i.ndim() - 1] as f32)
    });
    backward(layers, &trace, ones.clone())?;
    let first: Vec<Tensors> = layers.iter().map(|layer| layer.gradients()).collect();
    backward(layers, &trace, ones)?;
    for (index, (layer, first)) in layers.iter().zip(&first).enumerate() {
        let params = layer.params();
        let gradients = layer.gradients();
        if params.is_empty() && layer.parameter_count() > 0 {
            return refuse(index, "does not give access to its parameters");
        }
        if params.len() != gradients.len()
            || params
                .iter()
                .zip(&gradients)
                .any(|(p, g)| p.shape() != g.shape())
        {
            return refuse(index, "does not give a gradient for every parameter");
        }
        if first.iter().zip(&gradients).any(|(a, b)| a != b) {
            return refuse(index, "adds up the gradients of several backward passes");
        }
    }
    Ok(())
}

fn two_dimensional(output: &ArrayD<f32>) -> Result<ArrayView2<'_, f32>> {
    output.view().into_dimensionality::<Ix2>().map_err(|_| {
        NeuralError::ShapeMismatch(format!(
            "The output must have the shape [samples, classes], not {:?}",
            output.shape()
        ))
    })
}

/// Probabilities `[samples, classes]`, or an error if the rows are no distributions
pub(crate) fn probabilities(output: &ArrayD<f32>) -> Result<ArrayView2<'_, f32>> {
    let rows = two_dimensional(output)?;
    for row in rows.outer_iter() {
        // also false for NaN
        let valid = row.iter().all(|&p| p >= 0.0) && (row.sum() - 1.0).abs() < 1e-3;
        if !valid {
            return Err(NeuralError::InvalidArgument(
                "The rows of the model's output are no probabilities: a classifier must end \
                 with softmax"
                    .to_string(),
            ));
        }
    }
    Ok(rows)
}

pub(crate) fn check_labels(samples: usize, labels: &ArrayView1<usize>) -> Result<()> {
    if samples == 0 || samples != labels.len() {
        return Err(NeuralError::ShapeMismatch(format!(
            "{samples} samples with {} labels",
            labels.len()
        )));
    }
    Ok(())
}

/// Mean of `-log p(label)` and its gradient with respect to the probabilities
pub(crate) fn cross_entropy(
    output: &ArrayD<f32>,
    labels: &ArrayView1<usize>,
) -> Result<(f32, ArrayD<f32>)> {
    let rows = probabilities(output)?;
    check_labels(rows.nrows(), labels)?;
    let n = rows.nrows() as f32;
    let mut loss = 0.0;
    let mut grad = Array2::zeros(rows.raw_dim());
    for (i, &label) in labels.iter().enumerate() {
        if label >= rows.ncols() {
            return Err(NeuralError::InvalidArgument(format!(
                "Label {label} for a model with {} classes",
                rows.ncols()
            )));
        }
        let p = rows[[i, label]].max(SMALLEST);
        loss -= p.ln();
        grad[[i, label]] = -1.0 / (p * n);
    }
    Ok((loss / n, grad.into_dyn()))
}

/// Share of the samples whose largest output is at the label
pub(crate) fn accuracy(output: &ArrayD<f32>, labels: &ArrayView1<usize>) -> Result<f32> {
    let rows = two_dimensional(output)?;
    check_labels(rows.nrows(), labels)?;
    let correct = rows
        .outer_iter()
        .zip(labels)
        .filter(|(row, &label)| {
            let mut best = 0;
            for (i, v) in row.iter().enumerate() {
                if *v > row[best] {
                    best = i;
                }
            }
            best == label
        })
        .count();
    Ok(correct as f32 / labels.len() as f32)
}

/// Softmax of `log(p) / temperature`, which is the softened distribution of Hinton,
/// Vinyals and Dean (2015), as softmax ignores the constant between `log(p)` and the logits
pub(crate) fn soften(p: &ArrayView2<f32>, temperature: f32) -> Array2<f32> {
    let mut soft = p.mapv(|p| p.max(SMALLEST).ln() / temperature);
    for mut row in soft.outer_iter_mut() {
        let max = row.fold(f32::NEG_INFINITY, |a, &b| a.max(b));
        row.mapv_inplace(|v| (v - max).exp());
        let sum = row.sum();
        row /= sum;
    }
    soft
}

/// Distillation loss between the softened distributions and its gradient with respect to
/// the student's probabilities
///
/// It is the mean cross entropy times `temperature^2`, which keeps the size of the gradients
/// independent of the temperature.
pub(crate) fn distillation(
    student: &ArrayD<f32>,
    teacher: &ArrayView2<f32>,
    temperature: f32,
) -> Result<(f32, ArrayD<f32>)> {
    let p = probabilities(student)?;
    if p.dim() != teacher.dim() {
        return Err(NeuralError::ShapeMismatch(format!(
            "Student output {:?}, teacher output {:?}",
            p.dim(),
            teacher.dim()
        )));
    }
    let n = p.nrows() as f32;
    let student_soft = soften(&p, temperature);
    let teacher_soft = soften(teacher, temperature);
    let loss: f32 = student_soft
        .iter()
        .zip(&teacher_soft)
        .map(|(s, t)| -t * s.max(SMALLEST).ln())
        .sum();
    let mut grad = (&student_soft - &teacher_soft) * (temperature / n);
    grad.zip_mut_with(&p, |g, &p| *g /= p.max(SMALLEST));
    Ok((loss * temperature * temperature / n, grad.into_dyn()))
}

/// Solution of `A x = b` for a symmetric positive definite `A` by conjugate gradients (Hestenes
/// and Stiefel, 1952), and `x·b = xᵀ A x`
///
/// Stops when `|b - A x|² < tolerance`, or after `iterations` products.
pub(crate) fn conjugate_gradient(
    product: impl Fn(&Tensors) -> Result<Tensors>,
    b: &Tensors,
    iterations: usize,
    tolerance: f64,
) -> Result<(Tensors, f64)> {
    let mut x: Tensors = b.iter().map(|b| ArrayD::zeros(b.raw_dim())).collect();
    let mut residual = b.clone();
    let mut direction = b.clone();
    let mut square = dot(b, b);
    for _ in 0..iterations {
        if square < tolerance || square == 0.0 {
            break;
        }
        let image = product(&direction)?;
        let curvature = dot(&direction, &image);
        if !curvature.is_finite() || curvature <= 0.0 {
            break;
        }
        let step = square / curvature;
        add_scaled(&mut x, step as f32, &direction);
        add_scaled(&mut residual, -step as f32, &image);
        let next = dot(&residual, &residual);
        let keep = (next / square) as f32;
        for (d, r) in direction.iter_mut().zip(&residual) {
            d.zip_mut_with(r, |d, r| *d = keep * *d + r);
        }
        square = next;
    }
    // The errors of conjugate gradients that stop early are orthogonal to A x.
    let energy = dot(&x, b);
    Ok((x, energy))
}

/// Adam (Kingma and Ba, 2015) with its usual constants, or plain gradient descent
pub(crate) struct Stepper {
    rate: f32,
    moments: Option<(Tensors, Tensors)>,
    step: i32,
}

impl Stepper {
    pub(crate) fn adam(rate: f32, params: &[ArrayD<f32>]) -> Self {
        let zeros: Tensors = params.iter().map(|p| ArrayD::zeros(p.raw_dim())).collect();
        Self {
            rate,
            moments: Some((zeros.clone(), zeros)),
            step: 0,
        }
    }

    pub(crate) fn descent(rate: f32) -> Self {
        Self {
            rate,
            moments: None,
            step: 0,
        }
    }

    pub(crate) fn step(&mut self, params: &mut [ArrayD<f32>], grads: &[ArrayD<f32>]) {
        let Some((first, second)) = &mut self.moments else {
            for (p, g) in params.iter_mut().zip(grads) {
                p.scaled_add(-self.rate, g);
            }
            return;
        };
        self.step += 1;
        let (c1, c2) = (1.0 - 0.9f32.powi(self.step), 1.0 - 0.999f32.powi(self.step));
        for (((p, g), m), v) in params.iter_mut().zip(grads).zip(first).zip(second) {
            m.zip_mut_with(g, |m, &g| *m = 0.9 * *m + 0.1 * g);
            v.zip_mut_with(g, |v, &g| *v = 0.999 * *v + 0.001 * g * g);
            let rate = self.rate;
            ndarray_zip(p, m, v, |p, m, v| {
                *p -= rate * (m / c1) / ((v / c2).sqrt() + 1e-8);
            });
        }
    }
}

fn ndarray_zip(
    p: &mut ArrayD<f32>,
    m: &ArrayD<f32>,
    v: &ArrayD<f32>,
    f: impl Fn(&mut f32, f32, f32),
) {
    for ((p, &m), &v) in p.iter_mut().zip(m).zip(v) {
        f(p, m, v);
    }
}

pub(crate) fn add_scaled(sum: &mut [ArrayD<f32>], factor: f32, other: &[ArrayD<f32>]) {
    for (s, o) in sum.iter_mut().zip(other) {
        s.scaled_add(factor, o);
    }
}

/// `(1 - share) a + share b`
pub(crate) fn mix(a: &[ArrayD<f32>], b: &[ArrayD<f32>], share: f32) -> Tensors {
    a.iter()
        .zip(b)
        .map(|(a, b)| a * (1.0 - share) + b * share)
        .collect()
}

pub(crate) fn dot(a: &[ArrayD<f32>], b: &[ArrayD<f32>]) -> f64 {
    a.iter()
        .zip(b)
        .flat_map(|(a, b)| a.iter().zip(b.iter()))
        .map(|(&a, &b)| f64::from(a) * f64::from(b))
        .sum()
}

/// Random mini-batches that together contain every sample once
pub(crate) fn batches(samples: usize, rng: &mut StdRng) -> Vec<Vec<usize>> {
    let mut order: Vec<usize> = (0..samples).collect();
    order.shuffle(rng);
    order.chunks(BATCH_SIZE).map(<[usize]>::to_vec).collect()
}

pub(crate) fn seeded(seed: u64) -> StdRng {
    StdRng::seed_from_u64(seed)
}

/// Parameters of the same shapes that are the same in every run of a test
#[cfg(test)]
pub(crate) fn fixed_like(params: &[ArrayD<f32>], scale: f32) -> Tensors {
    let mut k = 0.0f32;
    params
        .iter()
        .map(|p| {
            p.mapv(|_| {
                k += 1.0;
                scale * (k * k * 0.7 + k).sin()
            })
        })
        .collect()
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;

    pub(crate) fn classifier(sizes: &[usize], seed: u64) -> Vec<Box<dyn Layer<f32> + Send + Sync>> {
        let mut rng = seeded(seed);
        let last = sizes.len() - 2;
        sizes
            .windows(2)
            .enumerate()
            .map(|(i, w)| {
                let activation = if i == last { "softmax" } else { "tanh" };
                Box::new(Dense::new(w[0], w[1], Some(activation), &mut rng).expect("layer"))
                    as Box<dyn Layer<f32> + Send + Sync>
            })
            .collect()
    }

    pub(crate) fn check_gradient(
        layers: &mut Layers,
        loss: impl Fn(&Layers) -> f32,
        gradient: &[ArrayD<f32>],
    ) {
        let params = parameters(layers);
        for (k, tensor) in params.iter().enumerate() {
            for index in 0..tensor.len() {
                let mut shifted = |h: f32| {
                    let mut p = params.clone();
                    if let Some(v) = p[k].iter_mut().nth(index) {
                        *v += h;
                    }
                    set_parameters(layers, &p).expect("set");
                    f64::from(loss(layers))
                };
                let numeric = (shifted(1e-2) - shifted(-1e-2)) / 2e-2;
                let exact = f64::from(*gradient[k].iter().nth(index).expect("entry"));
                assert!(
                    (numeric - exact).abs() < 2e-3 * (1.0 + exact.abs()),
                    "{numeric} {exact}"
                );
            }
        }
        set_parameters(layers, &params).expect("set");
    }

    #[test]
    fn gradients_are_derivatives() {
        let mut layers = classifier(&[2, 4, 3], 1);
        let x = array![[0.3f32, -1.0], [1.2, 0.4], [-0.7, 0.9]].into_dyn();
        let labels = array![0usize, 2, 1];
        check_trainable(&layers, x.clone()).expect("trainable");

        let trace = forward(&layers, x.clone()).expect("forward");
        let (_, g) = cross_entropy(&trace.output, &labels.view()).expect("loss");
        let (grads, _) = backward(&layers, &trace, g).expect("backward");
        let loss = |l: &Layers| {
            let out = forward(l, x.clone()).expect("forward").output;
            cross_entropy(&out, &labels.view()).expect("loss").0
        };
        check_gradient(&mut layers, loss, &grads);

        let teacher = array![[0.7f32, 0.2, 0.1], [0.05, 0.05, 0.9], [0.3, 0.3, 0.4]];
        let trace = forward(&layers, x.clone()).expect("forward");
        let (_, g) = distillation(&trace.output, &teacher.view(), 3.0).expect("loss");
        let (grads, _) = backward(&layers, &trace, g).expect("backward");
        let loss = |l: &Layers| {
            let out = forward(l, x.clone()).expect("forward").output;
            distillation(&out, &teacher.view(), 3.0).expect("loss").0
        };
        check_gradient(&mut layers, loss, &grads);
    }

    #[test]
    fn outputs_without_softmax_are_refused() {
        let logits = array![[2.0f32, -1.0]].into_dyn();
        assert!(cross_entropy(&logits, &array![0usize].view()).is_err());
        let p = array![[0.25f32, 0.75]].into_dyn();
        let (loss, _) = cross_entropy(&p, &array![0usize].view()).expect("loss");
        assert!((loss - 1.386_294_4).abs() < 1e-6);
        assert!(cross_entropy(&p, &array![2usize].view()).is_err());
        assert!(cross_entropy(&p, &array![0usize, 1].view()).is_err());
    }
}
