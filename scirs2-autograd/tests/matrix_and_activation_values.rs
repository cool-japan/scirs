//! Values against NumPy, SciPy and PyTorch.

use ag::tensor_ops as T;
use scirs2_autograd as ag;
use scirs2_core::ndarray::{array, Array, ArrayD, IxDyn};

fn assert_close(name: &str, found: &ArrayD<f64>, expected: &[f64]) {
    assert_eq!(found.len(), expected.len(), "{name}");
    for (x, y) in found.iter().zip(expected) {
        assert!(
            (x - y).abs() <= 1e-12 * (1.0 + y.abs()),
            "{name}: {found} {expected:?}"
        );
    }
}

/// `numpy.linalg.slogdet`. The first two have no pivot in the first place, the last two have small
/// elements.
#[test]
fn logarithm_of_the_determinant() {
    let cases = [
        (array![[0.0, 2.0], [3.0, 1.0]], -1.0, 1.791759469228055),
        (array![[1e-20, 1.0], [1.0, 1.0]], -1.0, 0.0),
        (array![[2e-10, 0.0], [0.0, 3e-10]], 1.0, -44.25994239065285),
        (
            array![[1e-17, 2e-17], [3e-17, 4e-17]],
            -1.0,
            -77.59474598123761,
        ),
    ];
    for (a, sign, logarithm) in cases {
        ag::run(|g| {
            let a = T::convert_to_tensor(a, g);
            let (s, l) = T::slogdet(&a);
            assert_close("sign", &s.eval(g).expect("sign"), &[sign]);
            assert_close("slogdet", &l.eval(g).expect("slogdet"), &[logarithm]);
            assert_close(
                "logdet",
                &T::logdet(&a).eval(g).expect("logdet"),
                &[logarithm],
            );
        });
    }
}

/// `scipy.linalg.lu`, whose `P` is the transposed one
#[test]
fn lu_exchanges_rows() {
    ag::run(|g| {
        let a = T::convert_to_tensor(array![[0.0, 1.0, 4.0], [2.0, 6.0, 1.0], [4.0, 2.0, 8.0]], g);
        let (p, l, u) = T::lu(&a);
        let value = |t: ag::Tensor<f64>| t.eval(g).expect("lu");
        assert_close("p", &value(p), &[0., 0., 1., 0., 1., 0., 1., 0., 0.]);
        assert_close("l", &value(l), &[1., 0., 0., 0.5, 1., 0., 0., 0.2, 1.]);
        assert_close("u", &value(u), &[4., 2., 8., 0., 5., -3., 0., 0., 4.6]);
    });
}

/// `numpy.linalg.lstsq` for a matrix of rank one, and `scipy.linalg.solve_sylvester` for matrices
/// for which the iteration `A X = C - X B` diverges
#[test]
fn equations() {
    ag::run(|g| {
        let a = T::convert_to_tensor(array![[1.0, 2.0], [2.0, 4.0], [3.0, 6.0]], g);
        let b = T::convert_to_tensor(array![1.0, 2.0, 4.0], g);
        let x = T::lstsq(a, b).eval(g).expect("lstsq");
        assert_eq!(x.shape(), [2]);
        assert_close("lstsq", &x, &[17.0 / 70.0, 34.0 / 70.0]);

        // The solution is known: C = A X + X B
        let n = 12;
        let a = Array::from_shape_fn((n, n), |(i, j)| {
            if i == j {
                1.0 + i as f64
            } else {
                0.3 * ((3 * i + 5 * j) as f64).sin()
            }
        });
        let b = Array::from_shape_fn((n, n), |(i, j)| {
            if i == j {
                40.0 - i as f64
            } else {
                0.4 * ((7 * i + 2 * j) as f64).cos()
            }
        });
        let x = Array::from_shape_fn((n, n), |(i, j)| ((i * j) as f64).cos());
        let c = a.dot(&x) + x.dot(&b);
        let [a, b, c] = [a, b, c].map(|m| T::convert_to_tensor(m, g));
        let found = T::solve_sylvester(&a, &b, &c).eval(g).expect("sylvester");
        let expected: Vec<f64> = x.iter().copied().collect();
        assert_close("sylvester", &found, &expected);
    });
}

/// `torch.nn.functional.gelu`, `mish` and `silu`
#[test]
fn activations() {
    let x = array![-3.0, -0.5, 0.0, 1.0, 2.5];
    #[rustfmt::skip]
    let references = [
        ("gelu", [-0.00404969409489031, -0.15426876936299344, 0.0, 0.841344746068543, 2.4844758366855597]),
        ("mish", [-0.1456474612756246, -0.22074377465173, 0.0, 0.8650983882673103, 2.471392304557881]),
        ("swish", [-0.14227761953270035, -0.1887703343990727, 0.0, 0.7310585786300049, 2.3103545499468914]),
    ];
    ag::run(|g| {
        let x = T::convert_to_tensor(x, g);
        for (name, expected) in references {
            let y = T::custom_activation(&x, name).eval(g).expect(name);
            assert_close(name, &y, &expected);
        }
    });
}

/// A registered function is found by its name, and the derivative that is not given is numerical.
#[test]
fn registered_activation() {
    let square = T::create_custom_activation::<f32>()
        .forward(|x| x * x)
        .build();
    T::register_activation("square of the test", square);
    assert!(T::is_activation_registered("square of the test"));
    ag::run(|g: &mut ag::Context<f32>| {
        let x = T::convert_to_tensor(array![3.0_f32, -0.5], g);
        let y = T::custom_activation(&x, "square of the test");
        let slope = T::grad(&[y], &[x])[0].eval(g).expect("slope");
        assert_eq!(y.eval(g).expect("value").as_slice(), Some(&[9.0, 0.25][..]));
        for (found, expected) in slope.iter().zip([6.0, -1.0]) {
            assert!((found - expected).abs() < 0.01, "{slope}");
        }
    });
    // It was registered for f32.
    ag::run(|g: &mut ag::Context<f64>| {
        let x = T::convert_to_tensor(array![3.0_f64], g);
        assert!(T::custom_activation(&x, "square of the test")
            .eval(g)
            .is_err());
    });
}

/// The second tensor was written over the first one, and the axes were ignored.
#[test]
fn efficient_operations() {
    ag::run(|g| {
        let a = T::convert_to_tensor(array![[1.0, 2.0], [3.0, 4.0]], g);
        let b = T::convert_to_tensor(array![[5.0], [6.0]], g);
        let whole = T::efficient_concat(&[&a, &b], 1).eval(g).expect("concat");
        assert_close("concat", &whole, &[1., 2., 5., 3., 4., 6.]);

        let cube = Array::from_shape_fn(IxDyn(&[2, 3, 4]), |i| {
            (100 * i[0] + 10 * i[1] + i[2]) as f64
        });
        let t = T::convert_to_tensor(cube.clone(), g);
        let turned = T::efficient_transpose(&t, Some(&[2, 0, 1]))
            .eval(g)
            .expect("turned");
        assert_eq!(turned, cube.permuted_axes(IxDyn(&[2, 0, 1])));
    });
}

/// `torch.nn.functional.max_pool2d(x, 3, stride=2, padding=1)`: the border was the smallest number.
#[test]
fn padded_pooling() {
    ag::run(|g| {
        let x = Array::from_shape_fn(IxDyn(&[1, 1, 4, 5]), |i| {
            ((7 * i[2] + 3 * i[3]) % 11) as f64 - 5.0
        });
        let y = T::max_pool2d(T::convert_to_tensor(x, g), 3, 1, 2);
        let y = y.eval(g).expect("max_pool2d");
        assert_eq!(y.shape(), [1, 1, 2, 3]);
        assert_close("max_pool2d", &y, &[5., 5., 4., 5., 5., 3.]);
    });
}

/// `numpy.tensordot(a, b, axes=([1, 0], [0, 1]))`: the evaluator kept only the first of the outputs
/// from which the axes of the transposition were taken.
#[test]
fn contraction_of_two_axes() {
    ag::run(|g: &mut ag::Context<f64>| {
        let a = Array::from_shape_fn(IxDyn(&[3, 4, 5]), |i| (i[0] + 2 * i[1] * i[2]) as f64);
        let b = Array::from_shape_fn(IxDyn(&[4, 3, 2]), |i| (i[0] * i[1] + 3 * i[2]) as f64);
        let expected = Array::from_shape_fn(IxDyn(&[5, 2]), |k| {
            let mut sum = 0.0;
            for i in 0..3 {
                for j in 0..4 {
                    sum += a[[i, j, k[0]]] * b[[j, i, k[1]]];
                }
            }
            sum
        });
        let (a, b) = (T::convert_to_tensor(a, g), T::convert_to_tensor(b, g));
        let found = T::tensordot(a, b, &[1, 0], &[0, 1])
            .eval(g)
            .expect("two axes");
        assert_eq!(found, expected);
    });
}

/// `numpy.matmul`: batches in another order than that of the memory
#[test]
fn product_of_transposed_batches() {
    ag::run(|g: &mut ag::Context<f64>| {
        let a = Array::from_shape_fn(IxDyn(&[3, 4, 2, 5]), |i| {
            (i[0] + 2 * i[1] * i[2] + i[3] * i[3]) as f64
        });
        let b = Array::from_shape_fn(IxDyn(&[2, 3, 5, 4]), |i| {
            (i[0] * i[1] + 3 * i[2] + i[3]) as f64
        });
        let expected = Array::from_shape_fn(IxDyn(&[2, 3, 4, 4]), |k| {
            (0..5)
                .map(|j| a[[k[1], k[2], k[0], j]] * b[[k[0], k[1], j, k[3]]])
                .sum::<f64>()
        });
        let (a, b) = (T::convert_to_tensor(a, g), T::convert_to_tensor(b, g));
        let a = T::transpose(a, &[2, 0, 1, 3]);
        let found = T::batch_matmul(a, b).eval(g).expect("batches");
        assert_eq!(found, expected);
    });
}

/// `numpy.linalg.svd`: with seven or fourteen directions the rows of the random matrix were equal,
/// and only one singular value was found.
#[test]
fn randomized_singular_values() {
    ag::run(|g: &mut ag::Context<f64>| {
        let a = Array::from_shape_fn(IxDyn(&[12, 10]), |i| {
            let (row, col) = (i[0] as f64, i[1] as f64);
            let ridge = if row == col { 3.0 * (row + 1.0) } else { 0.0 };
            (3.0 * row + 5.0 * col * col).sin() + ridge
        });
        let a = T::convert_to_tensor(a, g);
        let (_, s, _) = T::randomized_svd(&a, 3, 4, 40);
        let expected = [29.351210877077555, 25.966692336953603, 25.21237557487836];
        assert_close("randomized_svd", &s.eval(g).expect("three"), &expected);
    });
}
