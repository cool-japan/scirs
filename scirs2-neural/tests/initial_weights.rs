//! Initial weights tell the units of a layer apart

use scirs2_core::ndarray::{Array2, ArrayD};
use scirs2_core::random::rngs::SmallRng;
use scirs2_core::random::SeedableRng;
use scirs2_neural::capsule::layers::{DigitCaps, PrimaryCaps};
use scirs2_neural::error::Result;
use scirs2_neural::layers::recurrent::gru::GRU;
use scirs2_neural::layers::*;
use scirs2_neural::lora::dora::{DoraConfig, DoraLinear};
use scirs2_neural::lora::{LoRAConfig, LoRALinear};
use scirs2_neural::transformer::{FeedForward, TransformerEncoderLayer};

/// Rank of a matrix by Gram-Schmidt with column pivoting
fn rank(matrix: &Array2<f64>) -> usize {
    let mut a = matrix.clone();
    let largest = a
        .columns()
        .into_iter()
        .map(|c| c.dot(&c))
        .fold(0.0, f64::max);
    for step in 0..a.ncols().min(a.nrows()) {
        let (j, norm) = a
            .columns()
            .into_iter()
            .map(|c| c.dot(&c))
            .enumerate()
            .fold((0, 0.0), |b, x| if x.1 > b.1 { x } else { b });
        if norm <= 1e-8 * largest {
            return step;
        }
        let q = a.column(j).to_owned() / norm.sqrt();
        for mut c in a.columns_mut() {
            let p = q.dot(&c);
            c.scaled_add(-p, &q);
        }
    }
    a.ncols().min(a.nrows())
}

/// First dimension against all others
fn matrix(p: &ArrayD<f64>) -> Array2<f64> {
    let rows = p.shape()[0];
    Array2::from_shape_vec((rows, p.len() / rows), p.iter().copied().collect()).expect("matrix")
}

fn boxed(layer: Result<impl Layer<f64> + 'static>) -> Box<dyn Layer<f64>> {
    Box::new(layer.expect("layer"))
}

#[test]
fn weight_matrices_have_full_rank() {
    let mut r = SmallRng::seed_from_u64(5);
    let attention = AttentionConfig {
        num_heads: 2,
        head_dim: 4,
        ..Default::default()
    };
    let embedding = EmbeddingConfig {
        num_embeddings: 20,
        embedding_dim: 8,
        ..Default::default()
    };
    let layers = vec![
        ("Conv2D", boxed(Conv2D::new(3, 8, (3, 3), (1, 1), None))),
        ("Embedding", boxed(Embedding::new(embedding))),
        (
            "PositionalEmbedding",
            boxed(PositionalEmbedding::new(20, 8, true)),
        ),
        ("Dense", boxed(Dense::new(8, 6, None, &mut r))),
        ("WeightNorm", boxed(WeightNorm::new(8, 6, &mut r))),
        ("GRU", boxed(GRU::new(8, 6, &mut r))),
        (
            "SelfAttention",
            boxed(SelfAttention::new(8, attention.clone(), &mut r)),
        ),
        (
            "MultiHeadAttention",
            boxed(MultiHeadAttention::new(8, attention, &mut r)),
        ),
        (
            "PatchEmbedding",
            boxed(PatchEmbedding::new((8, 8), (4, 4), 3, 8, true, &mut r)),
        ),
        ("FeedForward", boxed(FeedForward::new(8, 16, 0.0, &mut r))),
        (
            "TransformerEncoderLayer",
            boxed(TransformerEncoderLayer::new(8, 2, 16, 0.0, 1e-5, &mut r)),
        ),
    ];
    let mut matrices: Vec<(String, Array2<f64>)> = Vec::new();
    for (name, layer) in &layers {
        let all = layer.params();
        let of_layer: Vec<_> = all.iter().filter(|p| p.ndim() > 1).collect();
        assert!(!of_layer.is_empty(), "{name}");
        matrices.extend(of_layer.iter().map(|p| (name.to_string(), matrix(p))));
    }
    let dora = DoraLinear::new(Array2::eye(8), &DoraConfig::default()).expect("layer");
    matrices.push(("DoRA".to_string(), dora.lora_a));
    let lora = LoRALinear::new(Array2::eye(8), &LoRAConfig::default()).expect("layer");
    matrices.push(("LoRA".to_string(), lora.lora_a().clone()));
    let caps = PrimaryCaps::new(20, 4, 3).expect("layer");
    let weights = Array2::from_shape_fn((12, 20), |(i, j)| f64::from(caps.weights[i][j]));
    matrices.push(("PrimaryCaps".to_string(), weights));
    let digits = DigitCaps::new(2, 8, 3, 6).expect("layer");
    for w in digits.w.iter().flatten() {
        let w = Array2::from_shape_fn((8, 6), |(i, j)| f64::from(w[i * 6 + j]));
        matrices.push(("DigitCaps".to_string(), w));
    }
    let wrong: Vec<String> = matrices
        .iter()
        .filter(|(_, m)| rank(m) < m.nrows().min(m.ncols()))
        .map(|(name, m)| format!("{name}: rank {} of {:?}", rank(m), m.dim()))
        .collect();
    assert!(wrong.is_empty(), "{wrong:#?}");
}

/// Moments of the documented distributions
#[test]
fn spread_of_the_weights() {
    let conv = Conv2D::<f64>::new(16, 32, (3, 3), (1, 1), None).expect("layer");
    let embedding = Embedding::<f64>::new(EmbeddingConfig {
        num_embeddings: 100,
        embedding_dim: 40,
        ..Default::default()
    })
    .expect("layer");
    let position = PositionalEmbedding::<f64>::new(100, 40, true).expect("layer");
    for (name, p, deviation) in [
        ("Conv2D", conv.params(), (2.0 / (48.0 * 9.0_f64)).sqrt()),
        ("Embedding", embedding.params(), (1.0 / 12.0_f64).sqrt()),
        (
            "PositionalEmbedding",
            position.params(),
            (2.0 / 140.0_f64).sqrt(),
        ),
    ] {
        let mean = p[0].mean().expect("mean");
        let spread = p[0].std(1.0);
        assert!(mean.abs() < 0.08 * deviation, "{name}: mean {mean}");
        assert!((spread / deviation - 1.0).abs() < 0.05, "{name}: {spread}");
    }
}

/// The generator alone decides about the weights of `Conv2D::new_with_rng`.
#[test]
fn convolution_with_a_given_generator() {
    let weights = |seed| {
        let mut rng = SmallRng::seed_from_u64(seed);
        let layer = Conv2D::<f64>::new_with_rng(3, 8, (3, 3), (1, 1), None, &mut rng);
        layer.expect("layer").params()[0].clone()
    };
    assert_eq!(weights(3), weights(3));
    assert_ne!(weights(3), weights(4));
    assert_eq!(rank(&matrix(&weights(3))), 8);
}
