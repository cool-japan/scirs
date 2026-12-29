//! Gradients of the graph layers on a graph, against central finite differences

use scirs2_core::ndarray::{array, Array2, ArrayD};
use scirs2_core::random::rngs::SmallRng;
use scirs2_core::random::SeedableRng;
use scirs2_neural::error::Result;
use scirs2_neural::layers::graph_conv::{
    GraphActivation, GraphAttentionLayer, GraphConvLayer, GraphSageLayer, SageAggregator,
};
use scirs2_neural::layers::Layer;

/// Directed graph with an isolated node
fn adjacency() -> Array2<f64> {
    array![
        [0.0, 1.0, 1.0, 0.0, 0.0],
        [1.0, 0.0, 0.0, 0.5, 0.0],
        [1.0, 0.0, 0.0, 1.0, 0.0],
        [0.0, 0.0, 1.0, 0.0, 0.0],
        [0.0, 0.0, 0.0, 0.0, 0.0]
    ]
}

fn wave(rows: usize, cols: usize, phase: f64) -> Array2<f64> {
    Array2::from_shape_fn((rows, cols), |(i, j)| {
        let x = (i * cols + j) as f64 + phase;
        (x * x * 0.37 + x).sin()
    })
}

/// Compares the gradients of `sum(output * weights)`.
fn check<L: Layer<f64>>(
    name: &str,
    layer: &mut L,
    forward: impl Fn(&L, &Array2<f64>) -> Result<Array2<f64>>,
    backward: impl Fn(&L, &Array2<f64>, &Array2<f64>) -> Result<Array2<f64>>,
) {
    let x = wave(5, 4, 0.5);
    let shape = forward(layer, &x).expect(name).dim();
    let g = wave(shape.0, shape.1, 7.0);
    let by_input = backward(layer, &x, &g).expect(name);
    let by_parameters = layer.gradients();
    let h = 1e-6;
    for (i, &found) in by_input.indexed_iter() {
        let loss = |d: f64| {
            let mut x = x.clone();
            x[i] += d;
            (forward(layer, &x).expect(name) * &g).sum()
        };
        let slope = (loss(h) - loss(-h)) / (2.0 * h);
        assert!(
            (slope - found).abs() < 1e-7,
            "{name}, input {i:?}: {found} instead of {slope}"
        );
    }
    let start: Vec<ArrayD<f64>> = layer.params();
    assert_eq!(start.len(), by_parameters.len(), "{name}");
    for (p, found) in by_parameters.iter().enumerate() {
        for k in 0..found.len() {
            let mut loss = |d: f64| {
                let mut shifted = start.clone();
                *shifted[p].iter_mut().nth(k).expect("element") += d;
                layer.set_params(&shifted).expect(name);
                (forward(layer, &x).expect(name) * &g).sum()
            };
            let slope = (loss(h) - loss(-h)) / (2.0 * h);
            let found = found.iter().nth(k).expect("element");
            assert!(
                (slope - found).abs() < 1e-7,
                "{name}, parameter {p}, element {k}: {found} instead of {slope}"
            );
        }
    }
}

#[test]
fn graph_convolution() {
    for activation in [
        GraphActivation::None,
        GraphActivation::ReLU,
        GraphActivation::Sigmoid,
        GraphActivation::Tanh,
        GraphActivation::ELU,
    ] {
        let mut layer =
            GraphConvLayer::new(4, 3, true, activation, &mut SmallRng::seed_from_u64(1))
                .expect("layer");
        check(
            &format!("{activation:?}"),
            &mut layer,
            |l, x| l.forward_graph(x, &adjacency()),
            |l, x, g| l.backward_graph(x, &adjacency(), g),
        );
    }
}

#[test]
fn graph_attention() {
    let mut layer =
        GraphAttentionLayer::new(4, 3, 2, 0.0, &mut SmallRng::seed_from_u64(1)).expect("layer");
    check(
        "GAT",
        &mut layer,
        |l, x| l.forward_graph(x, &adjacency(), true),
        |l, x, g| l.backward_graph(x, &adjacency(), g),
    );
}

#[test]
fn graph_sage() {
    let neighbours = vec![vec![1, 2], vec![0, 3], vec![0], vec![2, 2, 1], vec![]];
    for aggregator in [SageAggregator::Mean, SageAggregator::Max] {
        let mut layer =
            GraphSageLayer::new(4, 3, aggregator, true, &mut SmallRng::seed_from_u64(1))
                .expect("layer")
                .with_activation(GraphActivation::Tanh);
        check(
            &format!("{aggregator:?}"),
            &mut layer,
            |l, x| l.forward_graph(x, &neighbours),
            |l, x, g| l.backward_graph(x, &neighbours, g),
        );
    }
}

/// Dropout zeroes coefficients and keeps the mean; the backward pass uses the same ones.
#[test]
fn dropout_of_the_attention() {
    let layer =
        GraphAttentionLayer::new(4, 3, 2, 0.4, &mut SmallRng::seed_from_u64(1)).expect("layer");
    let x = wave(5, 4, 0.5);
    let plain = layer
        .forward_graph(&x, &adjacency(), false)
        .expect("output");
    let mut mean = Array2::<f64>::zeros(plain.raw_dim());
    let mut zeros = 0;
    for _ in 0..4000 {
        let y = layer.forward_graph(&x, &adjacency(), true).expect("output");
        // The isolated node has itself only: its output is zero or 1 / 0.6 times the plain one.
        zeros += u32::from(y[[4, 0]] == 0.0);
        mean += &(&y / 4000.0);
    }
    assert!((f64::from(zeros) / 4000.0 - 0.4).abs() < 0.04, "{zeros}");
    assert!(
        (&mean - &plain).iter().all(|d| d.abs() < 0.1),
        "{mean}\n{plain}"
    );

    let y = layer.forward_graph(&x, &adjacency(), true).expect("output");
    let g = Array2::ones(y.raw_dim());
    layer
        .backward_graph(&x, &adjacency(), &g)
        .expect("gradient");
    // The output is linear in the weights apart from the coefficients; for the isolated node
    // they are constant, so its share of the gradient tells whether it was dropped.
    let only_last = Array2::from_shape_fn(y.dim(), |(i, _)| if i == 4 { 1.0 } else { 0.0 });
    layer
        .backward_graph(&x, &adjacency(), &only_last)
        .expect("gradient");
    let by_weights = &layer.gradients()[0];
    assert_eq!(y[[4, 0]] == 0.0, by_weights.iter().all(|&v| v == 0.0));
}

/// The attention layers of transformers take a step of gradient descent.
#[test]
fn update_of_the_attention_layers() {
    use scirs2_neural::layers::{
        FlashAttention, FlashAttentionConfig, FlashAttentionV2, FlashAttentionV2Config,
        GroupedQueryAttention, GroupedQueryAttentionConfig, MultiQueryAttention,
        MultiQueryAttentionConfig,
    };
    let mut r = SmallRng::seed_from_u64(2);
    let x = wave(6, 8, 0.5)
        .into_shape_with_order((2, 3, 8))
        .expect("shape")
        .into_dyn();
    let multi = MultiQueryAttentionConfig::new(2, 4).with_causal(true);
    let grouped = GroupedQueryAttentionConfig::new(4, 2, 2).with_rope(true);
    let flash = FlashAttentionConfig::new(2, 4).with_causal(true);
    let flash_v2 = FlashAttentionV2Config::new(2, 4)
        .with_causal(true)
        .with_block_size_q(2)
        .with_block_size_kv(2);
    let layers: Vec<(&str, Box<dyn Layer<f64>>)> = vec![
        (
            "MultiQueryAttention",
            Box::new(MultiQueryAttention::new(8, multi, &mut r).expect("layer")),
        ),
        (
            "GroupedQueryAttention",
            Box::new(GroupedQueryAttention::new(8, grouped, &mut r).expect("layer")),
        ),
        (
            "FlashAttention",
            Box::new(FlashAttention::new(8, flash, &mut r).expect("layer")),
        ),
        (
            "FlashAttentionV2",
            Box::new(FlashAttentionV2::new(8, flash_v2, &mut r).expect("layer")),
        ),
    ];
    for (name, mut layer) in layers {
        let y = layer.forward(&x).expect(name);
        // loss = |y|^2 / 2
        let before = y.mapv(|v| v * v / 2.0).sum();
        let by_input = layer.backward(&x, &y).expect(name);
        for (k, found) in by_input.iter().enumerate() {
            let loss = |d: f64| {
                let mut x = x.clone();
                *x.iter_mut().nth(k).expect("element") += d;
                (layer.forward(&x).expect(name) * &y).sum()
            };
            let slope = (loss(1e-6) - loss(-1e-6)) / 2e-6;
            assert!(
                (slope - found).abs() < 1e-7,
                "{name}, input {k}: {found} instead of {slope}"
            );
        }
        layer.forward(&x).expect(name);
        layer.backward(&x, &y).expect(name);
        let square: f64 = layer.gradients().iter().map(|g| (g * g).sum()).sum();
        let rate = 1e-5;
        layer.update(rate).expect(name);
        let after = layer.forward(&x).expect(name).mapv(|v| v * v / 2.0).sum();
        // To the first order the loss falls by rate * |gradient|^2.
        let expected = rate * square;
        assert!(square > 0.0 || after != before, "{name}: nothing changed");
        assert!(
            ((before - after) / expected - 1.0).abs() < 1e-2,
            "{name}: {} instead of {expected}",
            before - after
        );
    }
}
