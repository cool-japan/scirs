//! `Dense`: clones, names of activation functions, shapes of parameters

use scirs2_core::ndarray::{array, Array, IxDyn};
use scirs2_core::random::rngs::SmallRng;
use scirs2_core::random::SeedableRng;
use scirs2_neural::layers::{Conv2D, Dense, Embedding, EmbeddingConfig, Layer, LayerNorm, RMSNorm};

fn dense(activation: Option<&str>) -> scirs2_neural::error::Result<Dense<f64>> {
    Dense::new(3, 2, activation, &mut SmallRng::seed_from_u64(1))
}

#[test]
fn a_clone_computes_the_same() {
    let x = array![[0.5, -1.0, 2.0], [-3.0, 0.1, 0.4]].into_dyn();
    let plain = dense(None).expect("layer").forward(&x).expect("output");
    for name in ["relu", "sigmoid", "Tanh", "softmax", "gelu"] {
        let layer = dense(Some(name)).expect("layer");
        let y = layer.forward(&x).expect("output");
        assert_ne!(y, plain, "{name}");
        let clone = layer.clone();
        assert_eq!(clone.forward(&x).expect("output"), y, "{name}");
        let ones = Array::ones(y.raw_dim());
        assert_eq!(
            clone.backward(&x, &ones).expect("gradient"),
            layer.backward(&x, &ones).expect("gradient"),
            "{name}"
        );
    }
}

#[test]
fn unknown_activations_are_errors() {
    for name in ["swish", "rellu", "elu"] {
        let error = dense(Some(name)).expect_err(name);
        assert!(error.to_string().contains(name), "{error}");
    }
    assert!(dense(Some("linear")).is_ok());
}

#[test]
fn parameters_of_another_shape_are_errors() {
    let mut r = SmallRng::seed_from_u64(1);
    let config = EmbeddingConfig {
        num_embeddings: 4,
        embedding_dim: 3,
        ..Default::default()
    };
    let layers: Vec<(&str, Box<dyn Layer<f64>>)> = vec![
        ("Dense", Box::new(dense(None).expect("layer"))),
        (
            "Conv2D",
            Box::new(Conv2D::new(1, 2, (3, 3), (1, 1), None).expect("layer")),
        ),
        (
            "Embedding",
            Box::new(Embedding::new(config).expect("layer")),
        ),
        (
            "LayerNorm",
            Box::new(LayerNorm::new(4, 1e-5, &mut r).expect("layer")),
        ),
        ("RMSNorm", Box::new(RMSNorm::new(4, 1e-5).expect("layer"))),
    ];
    for (name, mut layer) in layers {
        let before = layer.params();
        let mut wrong = before.clone();
        wrong[0] = Array::zeros(IxDyn(&[7, 7]));
        assert!(layer.set_params(&wrong).is_err(), "{name}");
        assert_eq!(layer.params(), before, "{name}");
        let right: Vec<_> = before.iter().map(|p| p + 1.0).collect();
        layer.set_params(&right).expect(name);
        assert_eq!(layer.params(), right, "{name}");
    }
}
