//! Every layer with parameters trains in `models::Sequential`: a step of gradient descent with
//! rate one moves the parameters by the gradient of the loss, which finite differences give.

use scirs2_core::ndarray::{Array, ArrayD, IxDyn};
use scirs2_core::random::rngs::SmallRng;
use scirs2_core::random::SeedableRng;
use scirs2_neural::error::Result;
use scirs2_neural::layers::{self, *};
use scirs2_neural::losses::MeanSquaredError;
use scirs2_neural::models::sequential::Sequential;
use scirs2_neural::models::Model;
use scirs2_neural::optimizers::{Adam, SGD};
use scirs2_neural::transformer::{FeedForward, TransformerEncoder, TransformerEncoderLayer};

type Boxed = Box<dyn Layer<f64> + Send + Sync>;

fn rng() -> SmallRng {
    SmallRng::seed_from_u64(3)
}

/// Values without order in -1..1
fn values(shape: &[usize], phase: f64) -> ArrayD<f64> {
    let mut i = phase;
    Array::from_shape_simple_fn(IxDyn(shape), || {
        i += 1.0;
        (i * i * 0.37 + i).sin()
    })
}

fn boxed(layer: Result<impl Layer<f64> + 'static>) -> Boxed {
    Box::new(layer.expect("layer"))
}

fn front(inputs: usize, outputs: usize) -> Boxed {
    boxed(Dense::new(inputs, outputs, None, &mut rng()))
}

fn indices(rows: usize, cols: usize) -> ArrayD<f64> {
    Array::from_shape_fn(IxDyn(&[rows, cols]), |i| ((3 * i[0] + 2 * i[1]) % 5) as f64)
}

/// Name, layers, input
fn cases() -> Vec<(&'static str, Vec<Boxed>, ArrayD<f64>)> {
    let mut r = rng();
    let table = values(&[4, 3], 0.0);
    let images = values(&[2, 1, 6, 6], 1.0);
    let sequences = values(&[2, 3, 4], 2.0);
    let attention = || AttentionConfig {
        num_heads: 2,
        head_dim: 2,
        dropout_prob: 0.0,
        ..Default::default()
    };
    let conv = |i, o| boxed(Conv2D::new(i, o, (3, 3), (1, 1), None));
    let mut list: Vec<(&'static str, Vec<Boxed>, ArrayD<f64>)> = Vec::new();
    for name in ["relu", "sigmoid", "tanh", "softmax", "gelu"] {
        let layer = boxed(Dense::new(3, 4, Some(name), &mut r));
        list.push((name, vec![layer, front(4, 2)], table.clone()));
    }
    let tables: Vec<(&'static str, Boxed)> = vec![
        ("LayerNorm", boxed(LayerNorm::new(4, 1e-5, &mut r))),
        ("BatchNorm", boxed(BatchNorm::new(4, 0.1, 1e-5, &mut r))),
        ("RMSNorm", boxed(RMSNorm::new(4, 1e-5))),
        ("WeightNorm", boxed(WeightNorm::new(4, 3, &mut r))),
    ];
    let mut graph = || -> Vec<(&'static str, Boxed)> {
        let elu = graph_conv::GraphActivation::ELU;
        let max = graph_conv::SageAggregator::Max;
        vec![
            (
                "GraphConvLayer",
                boxed(graph_conv::GraphConvLayer::new(4, 3, true, elu, &mut r)),
            ),
            (
                "GraphAttentionLayer",
                boxed(graph_conv::GraphAttentionLayer::new(4, 3, 2, 0.0, &mut r)),
            ),
            (
                "GraphSageLayer",
                boxed(
                    graph_conv::GraphSageLayer::new(4, 3, max, true, &mut r)
                        .map(|l| l.with_activation(elu)),
                ),
            ),
        ]
    };
    for (name, layer) in tables.into_iter().chain(graph()) {
        list.push((name, vec![front(3, 4), layer], table.clone()));
    }
    let pool = |k| boxed(MaxPool2D::new((k, k), (k, k), None));
    list.push((
        "Conv2D",
        vec![conv(1, 2), pool(2), conv_flat()],
        images.clone(),
    ));
    list.push((
        "Conv2D, average pool",
        vec![conv(1, 2), boxed(AvgPool2D::new((2, 2), (2, 2), None))],
        images.clone(),
    ));
    list.push((
        "Conv2D, LayerNorm2D",
        vec![
            conv(1, 2),
            boxed(LayerNorm2D::new::<SmallRng>(2, 1e-5, None)),
        ],
        images.clone(),
    ));
    list.push((
        "Conv2D, GroupNorm",
        vec![conv(1, 4), boxed(GroupNorm::new(2, 4, 1e-5, 1)), conv(4, 1)],
        images.clone(),
    ));
    list.push((
        "Conv2D, InstanceNorm, global pool",
        vec![
            conv(1, 2),
            boxed(InstanceNorm::new(2, 1e-5, true)),
            conv(2, 2),
            Box::new(GlobalAvgPool2D::new(None)),
        ],
        images.clone(),
    ));
    list.push((
        "PatchEmbedding",
        vec![boxed(PatchEmbedding::new(
            (6, 6),
            (3, 3),
            1,
            4,
            true,
            &mut r,
        ))],
        images,
    ));
    let config = EmbeddingConfig {
        num_embeddings: 5,
        embedding_dim: 4,
        ..Default::default()
    };
    list.push((
        "Embedding, PositionalEmbedding",
        vec![
            boxed(Embedding::new(config)),
            boxed(PositionalEmbedding::new(6, 4, true)),
        ],
        indices(2, 3),
    ));
    let position = |learned| boxed(PositionalEmbedding::new(3, 3, learned));
    let tensor = values(&[2, 2, 3, 3], 4.0);
    list.push((
        "PositionalEmbedding, 4 dimensions",
        vec![position(true)],
        tensor,
    ));
    let safe = |r: &mut SmallRng| ThreadSafeRNN::new(4, 3, ThreadSafeRecurrentActivation::Tanh, r);
    let gru = |r: &mut SmallRng| boxed(layers::recurrent::gru::GRU::new(4, 3, r));
    let both =
        layers::recurrent::bidirectional::Bidirectional::new(gru(&mut r), Some(gru(&mut r)), None);
    let sequence_layers: Vec<(&'static str, Boxed)> = vec![
        (
            "MultiQueryAttention",
            boxed(MultiQueryAttention::new(
                4,
                MultiQueryAttentionConfig::new(2, 2),
                &mut r,
            )),
        ),
        (
            "FlashAttention",
            boxed(FlashAttention::new(
                4,
                FlashAttentionConfig::new(2, 2),
                &mut r,
            )),
        ),
        (
            "FlashAttentionV2",
            boxed(FlashAttentionV2::new(
                4,
                FlashAttentionV2Config::new(2, 2).with_causal(true),
                &mut r,
            )),
        ),
        (
            "GroupedQueryAttention",
            boxed(GroupedQueryAttention::new(
                4,
                GroupedQueryAttentionConfig::new(2, 1, 2)
                    .with_causal(true)
                    .with_rope(true),
                &mut r,
            )),
        ),
        (
            "RNN",
            boxed(RNN::new(4, 3, RecurrentActivationRNN::Tanh, &mut r)),
        ),
        ("LSTM", boxed(LSTM::new(4, 3, &mut r))),
        ("GRU", gru(&mut r)),
        ("Bidirectional", boxed(both)),
        ("ThreadSafeRNN", boxed(safe(&mut r))),
        (
            "ThreadSafeBidirectional",
            boxed(ThreadSafeBidirectional::new(boxed(safe(&mut r)), None)),
        ),
        (
            "SelfAttention",
            boxed(SelfAttention::new(4, attention(), &mut r)),
        ),
        (
            "MultiHeadAttention",
            boxed(MultiHeadAttention::new(4, attention(), &mut r)),
        ),
        ("FeedForward", boxed(FeedForward::new(4, 6, 0.0, &mut r))),
        (
            "TransformerEncoderLayer",
            boxed(TransformerEncoderLayer::new(4, 2, 6, 0.0, 1e-5, &mut r)),
        ),
        (
            "TransformerEncoder",
            boxed(TransformerEncoder::new(4, 2, 2, 6, 0.0, 1e-5, &mut r)),
        ),
    ];
    for (name, layer) in sequence_layers {
        list.push((name, vec![layer], sequences.clone()));
    }
    let mut nested = layers::Sequential::new();
    nested.add(Dense::new(3, 4, Some("tanh"), &mut r).expect("layer"));
    nested.add(Dense::new(4, 4, None, &mut r).expect("layer"));
    list.push((
        "nested Sequential",
        vec![Box::new(nested), front(4, 2)],
        table,
    ));
    list
}

fn conv_flat() -> Boxed {
    boxed(Conv2D::new(2, 1, (2, 2), (1, 1), None))
}

/// Start values that differ, also for layers that begin with zeros or equal numbers
fn initialize(layers: &mut [Boxed]) {
    for (i, layer) in layers.iter_mut().enumerate() {
        let old = layer.params();
        let new: Vec<_> = old
            .iter()
            .enumerate()
            .map(|(j, p)| values(p.shape(), (7 * i + 3 * j) as f64) * 0.5 + 0.3)
            .collect();
        layer.set_params(&new).expect("parameters");
        assert_eq!(
            layer.params(),
            new,
            "{} takes no parameters",
            layer.layer_type()
        );
    }
}

fn params(model: &Sequential<f64>) -> Vec<Vec<ArrayD<f64>>> {
    model.layers().iter().map(|l| l.params()).collect()
}

#[test]
fn a_step_is_the_gradient() {
    let loss = MeanSquaredError::new();
    let mut wrong = Vec::new();
    for (name, mut layers, x) in cases() {
        initialize(&mut layers);
        let mut model = Sequential::from_layers(layers);
        let y = values(model.predict(&x).expect(name).shape(), 11.0);
        let start = params(&model);
        // The second step tells whether a layer keeps gradients of the first.
        for step in 0..2 {
            let before = params(&model);
            if let Err(e) = model.train_batch(&x, &y, &loss, &mut SGD::new(1.0)) {
                wrong.push(format!("{name}: {e}"));
                break;
            }
            let after = params(&model);
            let mut worst = (0.0_f64, String::new());
            for (i, group) in before.iter().enumerate() {
                for (j, p) in group.iter().enumerate() {
                    for k in 0..p.len() {
                        let mut shifted = |d: f64| {
                            let mut g = group.clone();
                            g[j].as_slice_mut().expect("slice")[k] += d;
                            model.layers_mut()[i].set_params(&g).expect("parameters");
                            for (m, other) in before.iter().enumerate() {
                                if m != i {
                                    model.layers_mut()[m].set_params(other).expect("parameters");
                                }
                            }
                            model.evaluate(&x, &y, &loss).expect("loss")
                        };
                        let h = 1e-5;
                        let slope = (shifted(h) - shifted(-h)) / (2.0 * h);
                        let of = |a: &ArrayD<f64>| a.iter().nth(k).copied().expect("element");
                        let gradient = of(p) - of(&after[i][j]);
                        let error = (slope - gradient).abs();
                        if error > worst.0 {
                            worst = (
                                error,
                                format!("layer {i}, array {j}: {gradient} instead of {slope}"),
                            );
                        }
                    }
                }
            }
            if worst.0 > 1e-7 {
                wrong.push(format!("{name}, step {step}: {}", worst.1));
                break;
            }
            // on from a small step, so that the numbers stay moderate
            for (i, (old, new)) in before.iter().zip(&after).enumerate() {
                let next: Vec<_> = old
                    .iter()
                    .zip(new)
                    .map(|(a, b)| a * 0.9 + b * 0.1)
                    .collect();
                model.layers_mut()[i].set_params(&next).expect("parameters");
            }
        }
        assert_ne!(params(&model), start, "{name}");
    }
    assert!(wrong.is_empty(), "\n{}", wrong.join("\n"));
}

#[test]
fn the_loss_falls_with_adam() {
    let loss = MeanSquaredError::new();
    for (name, mut layers, x) in cases() {
        initialize(&mut layers);
        let mut model = Sequential::from_layers(layers);
        let y = values(model.predict(&x).expect(name).shape(), 11.0) * 0.5;
        let mut adam = Adam::new(0.01, 0.9, 0.999, 1e-8);
        let mut losses = Vec::new();
        for _ in 0..200 {
            losses.push(model.train_batch(&x, &y, &loss, &mut adam).expect(name));
        }
        assert!(
            losses[199] < 0.8 * losses[0],
            "{name}: {} -> {}",
            losses[0],
            losses[199]
        );
    }
}

/// A layer with parameters that gives no gradients
#[derive(Debug)]
struct Frozen;

impl Layer<f64> for Frozen {
    fn forward(&self, input: &ArrayD<f64>) -> Result<ArrayD<f64>> {
        Ok(input * 2.0)
    }
    fn backward(&self, _: &ArrayD<f64>, gradient: &ArrayD<f64>) -> Result<ArrayD<f64>> {
        Ok(gradient * 2.0)
    }
    fn update(&mut self, _: f64) -> Result<()> {
        Ok(())
    }
    fn parameter_count(&self) -> usize {
        1
    }
    fn as_any(&self) -> &dyn std::any::Any {
        self
    }
    fn as_any_mut(&mut self) -> &mut dyn std::any::Any {
        self
    }
}

/// Layers that cannot be trained say so, and nothing changes.
#[test]
fn layers_without_access_to_parameters() {
    let mut model = Sequential::from_layers(vec![
        boxed(RMSNorm::new(4, 1e-5)),
        Box::new(Frozen) as Boxed,
    ]);
    let x = values(&[2, 3, 4], 0.0);
    let before = params(&model);
    let error = model
        .train_batch(&x, &x.clone(), &MeanSquaredError::new(), &mut SGD::new(0.1))
        .expect_err("this layer has no way to train");
    assert!(error.to_string().contains("Layer 1"), "{error}");
    assert_eq!(params(&model), before);
}

/// A layer that keeps its parameters for itself takes part with gradient descent.
#[test]
fn layers_that_update_themselves() {
    let layer = FlashAttention::new(4, FlashAttentionConfig::new(2, 2), &mut rng());
    let mut model = Sequential::from_layers(vec![boxed(layer)]);
    let x = values(&[2, 3, 4], 0.0);
    let y = values(&[2, 3, 4], 5.0);
    let mut losses = Vec::new();
    for _ in 0..200 {
        let mut optimizer = SGD::new(0.1);
        let loss = MeanSquaredError::new();
        losses.push(
            model
                .train_batch(&x, &y, &loss, &mut optimizer)
                .expect("step"),
        );
    }
    assert!(
        losses[199] < 0.9 * losses[0],
        "{} -> {}",
        losses[0],
        losses[199]
    );
}
