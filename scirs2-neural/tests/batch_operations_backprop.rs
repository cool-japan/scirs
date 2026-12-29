//! Backward functions of `linalg::batch_operations` against central finite differences

use scirs2_core::ndarray::{Array, Array1, Array2, Array4, Dimension, ShapeBuilder};
use scirs2_neural::linalg::*;

fn wave<D: Dimension, S: ShapeBuilder<Dim = D>>(shape: S, phase: f64) -> Array<f64, D> {
    let mut x = phase;
    Array::from_shape_simple_fn(shape, || {
        x += 1.0;
        (x * x * 0.37 + x).sin()
    })
}

fn check<D: Dimension>(
    name: &str,
    x: &Array<f64, D>,
    gradient: &Array<f64, D>,
    loss: impl Fn(&Array<f64, D>) -> f64,
) {
    assert_eq!(x.shape(), gradient.shape(), "{name}");
    let h = 1e-6;
    for (k, found) in gradient.iter().enumerate() {
        let at = |d: f64| {
            let mut x = x.clone();
            *x.iter_mut().nth(k).expect("element") += d;
            loss(&x)
        };
        let slope = (at(h) - at(-h)) / (2.0 * h);
        assert!(
            (slope - found).abs() < 1e-7,
            "{name}, element {k}: {found} instead of {slope}"
        );
    }
}

#[test]
fn convolution() {
    for (stride, padding) in [(1, 0), (1, 1), (2, 1), (2, 2), (3, 0)] {
        let x: Array4<f64> = wave((2, 2, 5, 6), 0.3);
        let w: Array4<f64> = wave((3, 2, 3, 2), 2.0);
        let b: Array1<f64> = wave(3, 5.0);
        let forward = |x: &Array4<f64>, w: &Array4<f64>, b: &Array1<f64>| {
            conv2d(&x.view(), &w.view(), Some(b.view()), stride, padding).expect("output")
        };
        let g = wave(forward(&x, &w, &b).raw_dim(), 7.0);
        let (dx, dw, db) =
            conv2d_backward(&g.view(), &x.view(), &w.view(), stride, padding).expect("gradient");
        let name = format!("convolution, stride {stride}, padding {padding}");
        check(&name, &x, &dx, |x| (forward(x, &w, &b) * &g).sum());
        check(&name, &w, &dw, |w| (forward(&x, w, &b) * &g).sum());
        check(&name, &b, &db, |b| (forward(&x, &w, b) * &g).sum());
    }
}

#[test]
fn pooling() {
    let x: Array4<f64> = wave((2, 2, 6, 5), 0.3);
    for (kernel, stride, padding) in [(2, 2, 0), (3, 1, 1), (3, 2, 1)] {
        let forward =
            |x: &Array4<f64>| max_pool2d(&x.view(), kernel, stride, padding).expect("output");
        let (y, indices) = forward(&x);
        let g = wave(y.raw_dim(), 7.0);
        let dx = max_pool2d_backward(
            &g.view(),
            &x.view(),
            &indices.view(),
            kernel,
            stride,
            padding,
        )
        .expect("gradient");
        let name = format!("maximum, {kernel}, {stride}, {padding}");
        check(&name, &x, &dx, |x| (forward(x).0 * &g).sum());
    }
    for (height, width) in [(1, 1), (3, 5), (4, 3)] {
        let forward =
            |x: &Array4<f64>| adaptive_avg_pool2d(&x.view(), height, width).expect("output");
        let g = wave(forward(&x).raw_dim(), 7.0);
        let dx =
            adaptive_avg_pool2d_backward(&g.view(), &x.view(), height, width).expect("gradient");
        check("average", &x, &dx, |x| (forward(x) * &g).sum());
    }
}

#[test]
fn normalization() {
    let x: Array2<f64> = wave((5, 4), 0.3);
    let (gamma, beta): (Array1<f64>, Array1<f64>) = (wave(4, 2.0), wave(4, 5.0));
    let g = wave((5, 4), 7.0);
    let layer = |x: &Array2<f64>, gamma: &Array1<f64>, beta: &Array1<f64>| {
        layer_norm(&x.view(), &gamma.view(), &beta.view(), 1e-3).expect("output")
    };
    let (_, cache) = layer(&x, &gamma, &beta);
    let (dx, dgamma, dbeta) = layer_norm_backward(&g.view(), &cache).expect("gradient");
    check("layer", &x, &dx, |x| (layer(x, &gamma, &beta).0 * &g).sum());
    check("layer", &gamma, &dgamma, |v| {
        (layer(&x, v, &beta).0 * &g).sum()
    });
    check("layer", &beta, &dbeta, |v| {
        (layer(&x, &gamma, v).0 * &g).sum()
    });

    let batch = |x: &Array2<f64>, gamma: &Array1<f64>, beta: &Array1<f64>| {
        let (mut mean, mut var) = (Array1::zeros(4), Array1::ones(4));
        batch_norm_forward(
            &x.view(),
            &gamma.view(),
            &beta.view(),
            1e-3,
            0.1,
            &mut mean,
            &mut var,
            true,
        )
        .expect("output")
    };
    let cache = batch(&x, &gamma, &beta).1.expect("cache");
    let (dx, dgamma, dbeta) = batch_norm_backward(&g.view(), &cache).expect("gradient");
    check("batch", &x, &dx, |x| (batch(x, &gamma, &beta).0 * &g).sum());
    check("batch", &gamma, &dgamma, |v| {
        (batch(&x, v, &beta).0 * &g).sum()
    });
    check("batch", &beta, &dbeta, |v| {
        (batch(&x, &gamma, v).0 * &g).sum()
    });
}
