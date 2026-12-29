//! Backward passes of the models: right against finite differences, or an error

use scirs2_core::ndarray::{Array, ArrayD, IxDyn};
use scirs2_neural::layers::{Conv2D, Layer, Sequential};
use scirs2_neural::models::architectures::{
    convnext::{ConvNeXt, ConvNeXtDownsample},
    ResNet, ResNetBlock, ResNetConfig, ResNetLayer, ViTConfig, VisionTransformer,
};

fn wave(shape: &[usize], phase: f64) -> ArrayD<f64> {
    let mut x = phase;
    Array::from_shape_simple_fn(IxDyn(shape), || {
        x += 1.0;
        (x * x * 0.37 + x).sin()
    })
}

fn check(name: &str, layer: &dyn Layer<f64>, x: &ArrayD<f64>) {
    let g = wave(layer.forward(x).expect(name).shape(), 7.0);
    let found = layer.backward(x, &g).expect(name);
    let h = 1e-5;
    for (k, found) in found.iter().enumerate() {
        let loss = |d: f64| {
            let mut x = x.clone();
            *x.iter_mut().nth(k).expect("element") += d;
            (layer.forward(&x).expect(name) * &g).sum()
        };
        let slope = (loss(h) - loss(-h)) / (2.0 * h);
        assert!(
            (slope - found).abs() < 1e-7,
            "{name}, element {k}: {found} instead of {slope}"
        );
    }
}

#[test]
fn downsampling_of_convnext() {
    let layer = ConvNeXtDownsample::new(3, 4, 2).expect("layer");
    check("ConvNeXtDownsample", &layer, &wave(&[2, 3, 4, 4], 0.3));
}

/// These used to give the gradient of the output back as that of the input.
#[test]
fn models_without_a_backward_pass_say_so() {
    let image = wave(&[1, 3, 32, 32], 0.0);
    let resnet = ResNet::<f64>::new(ResNetConfig {
        block: ResNetBlock::Basic,
        layers: vec![ResNetLayer {
            blocks: 1,
            channels: 8, // differs from the 64 of the first convolution
            stride: 1,
        }],
        input_channels: 3,
        num_classes: 4,
        dropout_rate: 0.0,
    })
    .expect("model");
    let vit = VisionTransformer::<f64>::new(ViTConfig {
        image_size: (32, 32),
        patch_size: (16, 16),
        in_channels: 3,
        num_classes: 4,
        embed_dim: 8,
        num_layers: 1,
        num_heads: 2,
        mlp_dim: 16,
        dropout_rate: 0.0,
        attention_dropout_rate: 0.0,
    })
    .expect("model");
    let models: [(&str, &dyn Layer<f64>); 2] = [("ResNet", &resnet), ("VisionTransformer", &vit)];
    for (name, model) in models {
        let y = model.forward(&image).expect(name);
        assert_eq!(y.shape(), &[1, 4], "{name}");
        let error = model.backward(&image, &y).expect_err(name);
        assert!(error.to_string().contains("backward"), "{error}");
    }
}

/// The classifier of this model once failed on the name of its last layer.
#[test]
fn convnext_with_a_classifier() {
    assert!(ConvNeXt::<f64>::convnext_tiny(5, true).is_ok());
}

/// A clone has weights of its own; that of a `Sequential` has no layers and says so.
#[test]
fn clones_are_independent() {
    let layer = Conv2D::<f64>::new(1, 2, (2, 2), (1, 1), None).expect("layer");
    let x = wave(&[1, 1, 3, 3], 0.0);
    let before = layer.forward(&x).expect("output");
    let mut clone = layer.clone();
    let zeros: Vec<_> = clone.params().iter().map(|p| p * 0.0).collect();
    clone.set_params(&zeros).expect("parameters");
    assert_eq!(layer.forward(&x).expect("output"), before);

    let mut model = Sequential::<f64>::new();
    assert_eq!(model.clone().forward(&x).expect("identity"), x);
    model.add(layer);
    assert!(model.clone().forward(&x).is_err());
}
