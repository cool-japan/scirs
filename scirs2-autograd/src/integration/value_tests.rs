//! Results of the operations, layers and optimizers of this module. The expected numbers were
//! computed with NumPy from the definitions.

use super::linalg::{
    create_matmul_context, create_solve_context, create_svd_context, execute_linalg_operation,
    LinalgContext, LinalgOperation,
};
use super::neural::{
    create_simple_network, AutogradLayer, AutogradNetwork, LayerConfig, LayerType,
};
use super::optim::{AdamOptimizer, AutogradOptimizer, SGDOptimizer};
use crate::tensor_ops as T;
use crate::{Context, Tensor};
use scirs2_core::ndarray::{Array2, Ix2};

fn close(tensor: Tensor<f64>, ctx: &Context<f64>, shape: &[usize], expected: &[f64]) {
    let found = tensor.eval(ctx).expect("the tensor must have a value");
    assert_eq!(found.shape(), shape);
    for (a, b) in found.iter().zip(expected) {
        assert!((a - b).abs() < 1e-10, "{found:?} instead of {expected:?}");
    }
}

fn matrix(tensor: Tensor<f64>, ctx: &Context<f64>) -> Array2<f64> {
    let values = tensor.eval(ctx).expect("the tensor must have a value");
    values.into_dimensionality::<Ix2>().expect("a matrix")
}

fn same(a: &Array2<f64>, b: &Array2<f64>) {
    assert_eq!(a.dim(), b.dim());
    assert!(
        (a - b).iter().all(|x| x.abs() < 1e-10),
        "{a:?} instead of {b:?}"
    );
}

const A: [f64; 9] = [4.0, -2.0, 1.0, 3.0, 6.0, -4.0, 2.0, 1.0, 8.0];

fn single<'a>(
    operation: LinalgOperation,
    input: Tensor<'a, f64>,
) -> super::linalg::LinalgResult<'a, f64> {
    let context = LinalgContext::new(operation).add_input(input);
    execute_linalg_operation(&context).expect("the operation is possible")
}

#[test]
fn linalg_products_and_solutions() {
    crate::run(|g| {
        let a = Tensor::from_vec(A.to_vec(), vec![3, 3], g);
        let b = Tensor::from_vec(vec![1.0, 2.0, 0.0, -1.0, 3.0, 5.0], vec![3, 2], g);
        let product = execute_linalg_operation(&create_matmul_context(a, b)).expect("product");
        let expected = [7.0, 15.0, -9.0, -20.0, 26.0, 43.0];
        close(product.primary_output, g, &[3, 2], &expected);
        assert_eq!(product.operation_info.computational_cost.flops, 36);
        assert_eq!(product.operation_info.memory_usage, 15 * 8);

        let x = execute_linalg_operation(&create_solve_context(a, b)).expect("solution");
        let expected = [
            0.220532319391635,
            0.368821292775665,
            0.095057034220532,
            0.003802281368821,
            0.307984790874525,
            0.532319391634981,
        ];
        close(x.primary_output, g, &[3, 2], &expected);
        let right = Tensor::from_vec(vec![1.0, 2.0, 3.0], vec![3], g);
        let x = execute_linalg_operation(&create_solve_context(a, right)).expect("solution");
        let expected = [0.349809885931559, 0.32319391634981, 0.247148288973384];
        close(x.primary_output, g, &[3], &expected);

        let expected = [
            0.197718631178707,
            0.064638783269962,
            0.007604562737643,
            -0.121673003802281,
            0.114068441064639,
            0.072243346007605,
            -0.034220532319392,
            -0.03041825095057,
            0.114068441064639,
        ];
        let inverse = single(LinalgOperation::Inverse, a).primary_output;
        close(inverse, g, &[3, 3], &expected);

        // The result of another operation has no known shape and is accepted all the same.
        let squared = T::matmul(a, a);
        let trace = single(LinalgOperation::Trace, squared).primary_output;
        close(trace, g, &[1], &[100.0]);

        // d sum(A B) / dA has the row sums of B in every row.
        let loss = T::sum_all(product.primary_output);
        let gradient = T::grad(&[loss], &[a])[0];
        let expected = [3.0, -1.0, 8.0, 3.0, -1.0, 8.0, 3.0, -1.0, 8.0];
        close(gradient, g, &[3, 3], &expected);
    });
}

#[test]
fn linalg_decompositions() {
    crate::run(|g| {
        let a = Tensor::from_vec(A.to_vec(), vec![3, 3], g);
        let values = matrix(a, g);
        let lu = single(LinalgOperation::LU, a).auxiliary_outputs;
        close(
            lu["L"],
            g,
            &[3, 3],
            &[1.0, 0.0, 0.0, 0.75, 1.0, 0.0, 0.5, 4.0 / 15.0, 1.0],
        );
        let u = [4.0, -2.0, 1.0, 0.0, 7.5, -4.75, 0.0, 0.0, 8.766666666666666];
        close(lu["U"], g, &[3, 3], &u);
        same(
            &matrix(lu["P"], g).dot(&values),
            &matrix(lu["L"], g).dot(&matrix(lu["U"], g)),
        );

        let gram = Tensor::from_vec(
            vec![29.0, 12.0, 8.0, 12.0, 41.0, -18.0, 8.0, -18.0, 81.0],
            vec![3, 3],
            g,
        );
        let expected = [
            5.385164807134504,
            0.0,
            0.0,
            2.228344058124622,
            6.002872875433953,
            0.0,
            1.485562705416415,
            -3.550024341644194,
            8.13575015730016,
        ];
        let l = single(LinalgOperation::Cholesky, gram).primary_output;
        close(l, g, &[3, 3], &expected);

        for (numbers, expected) in [
            (
                vec![29.0, 12.0, 8.0, 12.0, 41.0, -18.0, 8.0, -18.0, 81.0],
                [88.08853954760237, 45.74704353610314, 17.164416916294485],
            ),
            (
                vec![2.0, 1.0, 0.0, 0.0, 5.0, 3.0, 1.0, 0.0, -1.0],
                [5.154523008695207, 1.662391044034163, -0.816914052729369],
            ),
        ] {
            let input = Tensor::from_vec(numbers, vec![3, 3], g);
            let result = single(LinalgOperation::Eigenvalue, input);
            close(result.primary_output, g, &[3], &expected);
            let vectors = matrix(result.auxiliary_outputs["eigenvectors"], g);
            let mut scaled = vectors.clone();
            for (mut column, value) in scaled.columns_mut().into_iter().zip(expected) {
                column *= value;
            }
            same(&matrix(input, g).dot(&vectors), &scaled);
        }

        for (rows, columns) in [(2, 3), (3, 2)] {
            let wide = Tensor::from_vec(vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0], vec![2, 3], g);
            let input = if rows == 2 {
                wide
            } else {
                Tensor::from_vec(vec![1.0, 4.0, 2.0, 5.0, 3.0, 6.0], vec![3, 2], g)
            };
            let values = matrix(input, g);
            let qr = single(LinalgOperation::QR, input).auxiliary_outputs;
            let (q, r) = (matrix(qr["Q"], g), matrix(qr["R"], g));
            assert_eq!((q.dim(), r.dim()), ((rows, 2), (2, columns)));
            same(&q.dot(&r), &values);
            same(&q.t().dot(&q), &Array2::eye(2));

            for full in [false, true] {
                let result = execute_linalg_operation(&create_svd_context(input, full))
                    .expect("decomposition");
                let sigma = [9.508032000695724, 0.772869635673484];
                close(result.primary_output, g, &[2], &sigma);
                let u = matrix(result.auxiliary_outputs["U"], g);
                let vt = matrix(result.auxiliary_outputs["VT"], g);
                let size = if full { (rows, columns) } else { (2, 2) };
                assert_eq!((u.dim(), vt.dim()), ((rows, size.0), (size.1, columns)));
                same(&u.t().dot(&u), &Array2::eye(size.0));
                same(&vt.dot(&vt.t()), &Array2::eye(size.1));
                let mut middle = Array2::zeros(size);
                middle[[0, 0]] = sigma[0];
                middle[[1, 1]] = sigma[1];
                same(&u.dot(&middle).dot(&vt), &values);
            }
        }
    });
}

#[test]
fn linalg_errors() {
    crate::run(|g| {
        let wide = Tensor::from_vec(vec![1.0_f64; 6], vec![2, 3], g);
        for operation in [
            LinalgOperation::LU,
            LinalgOperation::Cholesky,
            LinalgOperation::Eigenvalue,
            LinalgOperation::Inverse,
            LinalgOperation::Det,
            LinalgOperation::Trace,
            LinalgOperation::Custom("magic".to_string()),
        ] {
            let context = LinalgContext::new(operation).add_input(wide);
            assert!(context.execute().is_err(), "{:?}", context.operation);
        }
        assert!(create_matmul_context(wide, wide).execute().is_err());
        let singular = Tensor::from_vec(vec![1.0_f64, 2.0, 2.0, 4.0], vec![2, 2], g);
        let inverse = single(LinalgOperation::Inverse, singular).primary_output;
        assert!(inverse.eval(g).is_err());
        let rotation = Tensor::from_vec(vec![0.0_f64, -1.0, 1.0, 0.0], vec![2, 2], g);
        let values = single(LinalgOperation::Eigenvalue, rotation).primary_output;
        assert!(values.eval(g).is_err());
    });
}

fn layer<'a>(kind: LayerType, training: bool, extra: &[(&str, &str)]) -> AutogradLayer<'a, f64> {
    let config = LayerConfig {
        training,
        extra_params: extra
            .iter()
            .map(|(a, b)| (a.to_string(), b.to_string()))
            .collect(),
        ..Default::default()
    };
    AutogradLayer::new(kind, config)
}

/// `(i * step % modulus) / scale + shift`
fn pattern<'g>(
    graph: &'g Context<f64>,
    shape: &[usize],
    step: usize,
    modulus: usize,
    scale: f64,
    shift: f64,
) -> Tensor<'g, f64> {
    let values = (0..shape.iter().product())
        .map(|i| (i * step % modulus) as f64 / scale + shift)
        .collect();
    Tensor::from_vec(values, shape.to_vec(), graph)
}

#[test]
fn linear_and_activations() {
    crate::run(|g| {
        let x = Tensor::from_vec(vec![1.0, -2.0, 0.5, 0.0, 3.0, -1.0], vec![2, 3], g);
        let w = Tensor::from_vec(vec![0.5, 1.0, -1.0, 2.0, 0.0, 1.0], vec![2, 3], g);
        let b = Tensor::from_vec(vec![0.1, -0.2], vec![2], g);
        let mut linear = layer(LayerType::Linear, true, &[])
            .add_parameter("weight".to_string(), w)
            .add_parameter("bias".to_string(), b);
        let y = linear.forward(&x).expect("linear");
        close(y, g, &[2, 2], &[-1.9, 2.3, 4.1, -1.2]);
        // More axes in front of the last one
        let deep = T::convert_to_tensor(
            x.eval(g)
                .expect("values")
                .into_shape_with_order(vec![2, 1, 1, 3])
                .expect("shape"),
            g,
        );
        let y = linear.forward(&deep).expect("linear");
        close(y, g, &[2, 1, 1, 2], &[-1.9, 2.3, 4.1, -1.2]);

        let relu = layer(LayerType::ReLU, true, &[]).forward(&x).expect("relu");
        close(relu, g, &[2, 3], &[1.0, 0.0, 0.5, 0.0, 3.0, 0.0]);

        let z = Tensor::from_vec(vec![1.0, 2.0, 3.0, 4.0, 6.0, 8.0], vec![2, 3], g);
        let rows = layer(LayerType::Softmax, true, &[])
            .forward(&z)
            .expect("softmax");
        let expected = [
            0.09003057317,
            0.244728471055,
            0.665240955775,
            0.015876239976,
            0.117310427834,
            0.866813332191,
        ];
        close(rows, g, &[2, 3], &expected);
        let columns = layer(LayerType::Softmax, true, &[("axis", "0")])
            .forward(&z)
            .expect("softmax")
            .eval(g)
            .expect("values");
        assert!((columns[[0, 0]] - 0.047425873177567).abs() < 1e-12);
    });
}

#[test]
fn dropout_keeps_the_mean() {
    crate::run(|g| {
        let x = Tensor::from_vec(vec![1.0; 10_000], vec![100, 100], g);
        let mut dropout = layer(LayerType::Dropout, true, &[]);
        assert!(dropout.forward(&x).is_err());
        dropout.config.dropout_rate = Some(0.2);
        let y = dropout
            .forward(&x)
            .expect("dropout")
            .eval(g)
            .expect("values");
        assert!(y.iter().all(|&v| v == 0.0 || (v - 1.25).abs() < 1e-12));
        assert!((y.sum() / 10_000.0 - 1.0).abs() < 0.03);
        dropout.config.training = false;
        let y = dropout
            .forward(&x)
            .expect("dropout")
            .eval(g)
            .expect("values");
        assert!(y.iter().all(|&v| v == 1.0));
    });
}

#[test]
fn convolution() {
    crate::run(|g| {
        let x = pattern(g, &[1, 2, 4, 4], 1, 7, 1.0, -3.0);
        let w = pattern(g, &[3, 2, 2, 2], 5, 11, 10.0, -0.4);
        let mut conv = layer(
            LayerType::Conv2D,
            true,
            &[("stride", "2"), ("padding", "1")],
        )
        .add_parameter("weight".to_string(), w)
        .add_parameter("bias".to_string(), pattern(g, &[3], 1, 7, 1.0, 1.0));
        let y = conv.forward(&x).expect("conv");
        let expected = [
            1.2, -0.4, 1.8, 0.8, -1.4, 3.5, 1.5, -1.4, 1.8, 2.7, 2.5, 2.0, 4.3, 1.0, 1.2, -0.4,
            3.0, 1.4, 2.0, 3.2, 2.2, 3.4, 4.5, 2.2, 3.2, 1.9, 3.2,
        ];
        close(y, g, &[1, 3, 3, 3], &expected);
    });
}

#[test]
fn batch_normalization() {
    crate::run(|g| {
        let x = Tensor::from_vec(vec![1.0, 2.0, 3.0, 6.0, 5.0, 1.0], vec![3, 2], g);
        let mut norm = layer(LayerType::BatchNorm, false, &[]);
        assert!(norm.forward(&x).is_err());
        norm.config.training = true;
        let y = norm.forward(&x).expect("batch norm");
        let expected = [
            -1.224742575001,
            -0.462909553912,
            0.0,
            1.388728661736,
            1.224742575001,
            -0.925819107824,
        ];
        close(y, g, &[3, 2], &expected);
        let state = norm.state.clone().expect("running statistics").extra_state;
        close(state["running_mean"], g, &[2], &[0.3, 0.3]);
        close(state["running_var"], g, &[2], &[1.3, 1.6]);

        norm.config.training = false;
        let mut norm = norm
            .add_parameter(
                "weight".to_string(),
                Tensor::from_vec(vec![2.0, 3.0], vec![2], g),
            )
            .add_parameter(
                "bias".to_string(),
                Tensor::from_vec(vec![0.5, -1.0], vec![2], g),
            );
        let y = norm.forward(&x).expect("batch norm");
        let expected = [
            1.727876504437,
            3.031891417074,
            5.236095088543,
            12.518694751365,
            8.744313672648,
            0.660190583501,
        ];
        close(y, g, &[3, 2], &expected);
    });
}

fn lstm<'g>(g: &'g Context<f64>) -> AutogradLayer<'g, f64> {
    layer(LayerType::LSTM, true, &[])
        .add_parameter(
            "weight_ih".to_string(),
            pattern(g, &[8, 3], 7, 13, 10.0, -0.6),
        )
        .add_parameter(
            "weight_hh".to_string(),
            pattern(g, &[8, 2], 5, 9, 10.0, -0.4),
        )
        .add_parameter("bias".to_string(), pattern(g, &[8], 1, 8, 20.0, 0.0))
}

#[test]
fn lstm_sequence() {
    crate::run(|g| {
        let x = pattern(g, &[2, 3, 3], 4, 7, 3.0, -1.0);
        let mut whole = lstm(g);
        let y = whole.forward(&x).expect("lstm");
        let expected = [
            -0.019725680487,
            0.201869456516,
            0.067984497399,
            -0.060943624976,
            0.219240014769,
            -0.051993551183,
            -0.065674250769,
            0.184083983162,
            -0.034670671939,
            0.102403170837,
            0.119787609702,
            -0.041038612664,
        ];
        close(y, g, &[2, 3, 2], &expected);
        let cell = whole
            .state
            .clone()
            .and_then(|s| s.cell_state)
            .expect("cell");
        let last = [
            0.333722445395,
            -0.113298577866,
            0.173252802305,
            -0.088346491383,
        ];
        close(cell, g, &[2, 2], &last);

        // One step after the other goes on from the state.
        let mut steps = lstm(g);
        let values = x.eval(g).expect("values");
        for step in 0..3 {
            let part = values
                .index_axis(scirs2_core::ndarray::Axis(1), step)
                .to_owned();
            steps.forward(&T::convert_to_tensor(part, g)).expect("step");
        }
        let cell = steps.state.and_then(|s| s.cell_state).expect("cell");
        close(cell, g, &[2, 2], &last);
    });
}

#[test]
fn attention() {
    crate::run(|g| {
        let x = pattern(g, &[2, 3, 4], 5, 11, 5.0, -1.0);
        let mut plain = layer(LayerType::Attention, true, &[]);
        let y = plain.forward(&x).expect("attention");
        let expected = [
            -0.33894562039,
            -0.250173157503,
            0.749826842497,
            -0.450173157503,
            0.303449597447,
            -0.479881695088,
            0.520118304912,
            -0.679881695088,
            0.288668577453,
            -0.510103528202,
            0.489896471798,
            -0.710103528202,
            -0.316091438963,
            0.683908561037,
            -0.516091438963,
            0.483908561037,
            -0.4,
            0.6,
            -0.6,
            0.4,
            -0.483908561037,
            0.516091438963,
            -0.683908561037,
            0.316091438963,
        ];
        close(y, g, &[2, 3, 4], &expected);

        let mut heads = layer(LayerType::Attention, true, &[("num_heads", "2")])
            .add_parameter("query".to_string(), pattern(g, &[4, 4], 3, 7, 5.0, -0.5))
            .add_parameter("key".to_string(), pattern(g, &[4, 4], 4, 9, 6.0, -0.5))
            .add_parameter("value".to_string(), pattern(g, &[4, 4], 2, 5, 3.0, -0.5))
            .add_parameter("output".to_string(), pattern(g, &[2, 4], 3, 5, 2.0, -1.0));
        let y = heads.forward(&x).expect("attention");
        let expected = [
            -0.02372299067,
            -0.35694414351,
            0.722588051444,
            -0.61997177253,
            0.691105368663,
            -0.597571852414,
            -1.104522432392,
            1.107940020683,
            -1.116314637161,
            1.11656398372,
            -1.128356828199,
            1.125307683824,
        ];
        close(y, g, &[2, 3, 2], &expected);
        let weights = heads
            .state
            .and_then(|s| s.attention_weights)
            .expect("weights");
        let weights = weights.eval(g).expect("values");
        assert_eq!(weights.shape(), [2, 2, 3, 3]);
        let sums = weights.sum_axis(scirs2_core::ndarray::Axis(3));
        assert!(sums.iter().all(|s| (s - 1.0).abs() < 1e-12));
    });
}

/// The gradients of the weights against central differences
#[test]
fn gradients_of_the_layers() {
    let loss = |name: &str, shift: Option<(usize, f64)>| -> (f64, Vec<f64>) {
        crate::run(|g| {
            let x = pattern(g, &[2, 3, 3], 4, 7, 3.0, -1.0);
            let mut layer = match name {
                "weight_ih" | "weight_hh" => lstm(g),
                "weight" => layer(LayerType::Linear, true, &[])
                    .add_parameter(name.to_string(), pattern(g, &[2, 3], 5, 7, 4.0, -0.7)),
                _ => layer(LayerType::Attention, true, &[])
                    .add_parameter(name.to_string(), pattern(g, &[3, 3], 5, 7, 4.0, -0.7)),
            };
            let mut values = layer.parameters[name].eval(g).expect("values");
            if let Some((index, h)) = shift {
                if let Some(value) = values.iter_mut().nth(index) {
                    *value += h;
                }
            }
            let weight = super::neural::parameter(values, g);
            layer.parameters.insert(name.to_string(), weight);
            let y = layer.forward(&x).expect("forward");
            let loss = T::sum_all(T::square(y));
            let gradient = T::grad(&[loss], &[weight])[0].eval(g).expect("gradient");
            let value = loss.eval(g).expect("loss").sum();
            (value, gradient.iter().copied().collect())
        })
    };
    for name in ["weight", "weight_ih", "weight_hh", "query", "key", "value"] {
        let (_, gradient) = loss(name, None);
        for (index, found) in gradient.iter().enumerate() {
            let h = 1e-5;
            let (up, down) = (
                loss(name, Some((index, h))).0,
                loss(name, Some((index, -h))).0,
            );
            let expected = (up - down) / (2.0 * h);
            assert!(
                (found - expected).abs() < 1e-7 * (1.0 + expected.abs()),
                "{name}[{index}]: {found} instead of {expected}"
            );
        }
    }
}

#[test]
fn network_trains_and_can_be_restored() {
    crate::run(|g| {
        // y = 2 a - b + 1
        let inputs: Vec<f64> = (0..40).map(|i| (i * 7 % 11) as f64 / 5.0 - 1.0).collect();
        let targets = inputs.chunks(2).map(|p| 2.0 * p[0] - p[1] + 1.0).collect();
        let x = Tensor::from_vec(inputs, vec![20, 2], g);
        let y = Tensor::from_vec(targets, vec![20, 1], g);
        let mut network = create_simple_network::<f64>(vec![2], &[8], 1).expect("network");
        let mut adam = AdamOptimizer::new(0.03, 0.9, 0.999, 1e-8);
        let mut losses = Vec::new();
        for _ in 0..150 {
            let error = network.forward(&x).expect("forward") - y;
            let loss = T::reduce_mean(T::square(error), &[0, 1], false);
            losses.push(loss.eval(g).expect("loss").sum());
            let mut parameters = network.parameters_mut();
            let copies: Vec<Tensor<f64>> = parameters.iter().map(|p| **p).collect();
            let gradients = T::grad(&[loss], &copies);
            let gradients: Vec<&Tensor<f64>> = gradients.iter().collect();
            adam.step(&mut parameters, &gradients).expect("step");
        }
        let last = losses[losses.len() - 1];
        assert!(last < 0.05 * losses[0], "{} to {last}", losses[0]);
        assert_eq!(network.parameter_count(), 2 * 8 + 8 + 8 + 1);

        let mut copy = AutogradNetwork::from_scirs2_data(&network.to_scirs2_data()).expect("copy");
        let before = network
            .forward(&x)
            .expect("forward")
            .eval(g)
            .expect("values");
        let after = copy.forward(&x).expect("forward").eval(g).expect("values");
        assert_eq!(before, after);
        assert!(AutogradNetwork::from_scirs2_data(&super::core::SciRS2Data::<f64>::new()).is_err());
    });
}

#[test]
fn custom_layers_are_an_error() {
    crate::run(|g| {
        let x = Tensor::from_vec(vec![1.0, 2.0], vec![1, 2], g);
        let mut custom = layer(LayerType::Custom("mine".to_string()), true, &[]);
        assert!(custom.forward(&x).is_err());
        assert!(layer(LayerType::Linear, true, &[]).forward(&x).is_err());
    });
}

#[test]
fn optimizer_steps() {
    crate::run(|g| {
        let new = |values: [f64; 2]| Tensor::from_vec(values.to_vec(), vec![2], g);
        let mut p = new([1.0, -2.0]);
        let mut sgd = SGDOptimizer::new(0.1, 0.9).with_weight_decay(0.1);
        for gradient in [[0.5, 1.0], [-1.0, 0.25], [2.0, 0.0]] {
            sgd.step(&mut [&mut p], &[&new(gradient)]).expect("step");
        }
        close(p, g, &[2], &[0.799774, -2.203218]);
        assert_eq!(sgd.state().step_count, 3);

        let mut p = new([1.0, -2.0]);
        let mut adam = AdamOptimizer::new(0.1, 0.8, 0.7, 1e-8);
        for gradient in [[0.5, 1.0], [-1.0, 0.25], [0.01, 0.0]] {
            adam.step(&mut [&mut p], &[&new(gradient)]).expect("step");
        }
        close(p, g, &[2], &[0.971523826535, -2.256834311356]);

        let other = Tensor::from_vec(vec![1.0], vec![1], g);
        assert!(adam.step(&mut [&mut p], &[&other]).is_err());
        close(p, g, &[2], &[0.971523826535, -2.256834311356]);
    });
}

#[test]
fn slice_of_a_view() {
    let view = super::tensor_conversion::TensorView {
        data: (0..12).map(f64::from).collect(),
        shape: vec![3, 4],
        strides: vec![4, 1],
        metadata: crate::run(|g: &mut Context<f64>| {
            super::tensor_conversion::TensorConverter::new()
                .create_view(&Tensor::from_vec(vec![0.0; 12], vec![3, 4], g))
                .map(|view| view.metadata)
        })
        .expect("metadata"),
    };
    let part = view.slice(&[(1, 3), (1, 3)]).expect("slice");
    let values: Vec<f64> = [[0, 0], [0, 1], [1, 0], [1, 1]]
        .iter()
        .map(|i| part.get(i).expect("inside"))
        .collect();
    assert_eq!(values, [5.0, 6.0, 9.0, 10.0]);
    assert!(view.slice(&[(0, 4), (0, 1)]).is_err());
}
