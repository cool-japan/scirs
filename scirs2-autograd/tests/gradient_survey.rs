//! Every public tensor operation that the other gradient tests leave out: its gradient equals the
//! finite difference, or its evaluation is an error. A gradient that is silently zero, passed
//! through unchanged or otherwise wrong fails.

use ag::tensor_ops as T;
use scirs2_autograd as ag;
use scirs2_core::ndarray::{Array, ArrayD, IxDyn};

type Ctx<'g> = ag::Context<'g, f64>;
type Tsr<'g> = ag::Tensor<'g, f64>;

const NAMES: [&str; 3] = ["a", "b", "c"];

fn input(shape: &[usize], values: &[f64]) -> ArrayD<f64> {
    Array::from_shape_vec(IxDyn(shape), values.to_vec()).expect("shape")
}

fn general() -> ArrayD<f64> {
    input(&[3, 3], &[2.1, 0.4, -0.7, 0.9, 1.6, 0.3, -0.5, 0.8, 2.7])
}

/// The elimination has to exchange rows
fn exchanged() -> ArrayD<f64> {
    input(&[3, 3], &[0.2, 1.4, -0.7, 0.9, 1.6, 0.3, -2.5, 0.8, 2.7])
}

fn real_eigenvalues() -> ArrayD<f64> {
    input(&[3, 3], &[5.0, 1.0, 0.3, 0.2, 4.0, 0.6, 0.1, 0.4, 3.0])
}

fn positive_definite() -> ArrayD<f64> {
    input(&[3, 3], &[4.0, 1.1, 0.6, 1.1, 3.2, -0.4, 0.6, -0.4, 2.5])
}

fn tall() -> ArrayD<f64> {
    input(&[4, 2], &[1.2, -0.3, 0.7, 2.2, -1.4, 0.5, 0.2, 0.9])
}

fn wide() -> ArrayD<f64> {
    input(&[2, 4], &[1.2, -0.3, 0.7, 2.2, -1.4, 0.5, 0.2, 0.9])
}

/// `sum(weights * f(x))` with weights that are all different
fn loss<'g>(y: Tsr<'g>, shape: &[usize], g: &'g Ctx<'g>) -> Tsr<'g> {
    let weights = Array::from_shape_fn(IxDyn(shape), |index| {
        let mut value = 0.37;
        for i in 0..shape.len() {
            value = 1.7 * value + 0.61 * index[i] as f64 * (i as f64 + 1.0);
        }
        0.5 + (3.0 * value).sin()
    });
    T::sum_all(T::mul(y, T::convert_to_tensor(weights, g)))
}

/// `Ok(true)`: right, `Ok(false)`: a typed error, `Err`: the difference
fn check<B>(xs: &[ArrayD<f64>], build: B) -> Result<bool, String>
where
    B: for<'g> Fn(&[Tsr<'g>], &'g Ctx<'g>) -> Tsr<'g>,
{
    let value = |xs: &[ArrayD<f64>]| {
        ag::run(|g: &mut Ctx| {
            let g: &Ctx = g;
            let ts: Vec<Tsr> = xs.iter().map(|x| T::variable(x.clone(), g)).collect();
            let y = build(&ts, g);
            let shape = y.eval(g).expect("value").shape().to_vec();
            loss(y, &shape, g).eval(g).expect("loss").sum()
        })
    };
    // The inputs are fed: a gradient that is made of the values that the inputs have while the
    // graph is built finds none.
    let gradients: Vec<Option<ArrayD<f64>>> = ag::run(|g: &mut Ctx| {
        let g: &Ctx = g;
        let shape: Vec<usize> = ag::run(|g: &mut Ctx| {
            let g: &Ctx = g;
            let ts: Vec<Tsr> = xs.iter().map(|x| T::variable(x.clone(), g)).collect();
            build(&ts, g).eval(g).expect("value").shape().to_vec()
        });
        let ts: Vec<Tsr> = (xs.iter().zip(NAMES))
            .map(|(x, name)| {
                let shape: Vec<isize> = x.shape().iter().map(|&n| n as isize).collect();
                g.placeholder(name, &shape)
            })
            .collect();
        let gradients = T::grad(&[loss(build(&ts, g), &shape, g)], &ts);
        (gradients.iter())
            .map(|gx| {
                let mut evaluator = g.evaluator().push(gx);
                for (t, x) in ts.iter().zip(xs) {
                    evaluator = evaluator.feed(*t, x.view());
                }
                evaluator.run().pop().and_then(|value| value.ok())
            })
            .collect()
    });

    let mut available = true;
    for (k, gradient) in gradients.iter().enumerate() {
        let Some(gradient) = gradient else {
            available = false;
            continue;
        };
        let step = 1e-5;
        let mut numeric = ArrayD::<f64>::zeros(xs[k].raw_dim());
        for (i, slot) in numeric.iter_mut().enumerate() {
            let shifted = |h: f64| {
                let mut moved = xs.to_vec();
                *moved[k].iter_mut().nth(i).expect("element") += h;
                value(&moved)
            };
            *slot = (shifted(step) - shifted(-step)) / (2.0 * step);
        }
        let near = |(x, y): (&f64, &f64)| (x - y).abs() <= 1e-5 * (1.0 + y.abs());
        let right = gradient.shape() == numeric.shape() && gradient.iter().zip(&numeric).all(near);
        if !right {
            return Err(format!(
                "input {k}\n  found    {:?}\n  expected {:?}",
                gradient.iter().collect::<Vec<_>>(),
                numeric.iter().collect::<Vec<_>>()
            ));
        }
    }
    Ok(available)
}

/// Runs all the operations before it fails, so that one list shows them all.
macro_rules! survey {
    ($($name:literal, [$($x:expr),+], $build:expr;)+) => {{
        let mut wrong = Vec::new();
        $(
            match check(&[$($x),+], $build) {
                Ok(true) => println!("right  {}", $name),
                Ok(false) => println!("error  {}", $name),
                Err(message) => wrong.push(format!("{}: {message}", $name)),
            }
        )+
        assert!(wrong.is_empty(), "{} wrong\n{}", wrong.len(), wrong.join("\n"));
    }};
}

#[test]
fn matrices() {
    survey! {
        "polar u", [general()], |t, _| T::polar(&t[0]).0;
        "polar p", [general()], |t, _| T::polar(&t[0]).1;
        "polar u, tall", [tall()], |t, _| T::polar(&t[0]).0;
        "polar p, tall", [tall()], |t, _| T::polar(&t[0]).1;
        "polar u and p", [general()], |t, _| {
            let (u, p) = T::polar(&t[0]);
            T::add(u, T::square(p))
        };
        "schur q", [general()], |t, _| T::schur(&t[0]).0;
        "schur t", [general()], |t, _| T::schur(&t[0]).1;
        "frobenius_norm", [general()], |t, _| T::frobenius_norm(t[0]);
        "norm_frobenius", [general()], |t, _| T::norm_frobenius(&t[0]);
        "spectral_norm", [general()], |t, _| T::spectral_norm(&t[0]);
        "nuclear_norm", [general()], |t, _| T::nuclear_norm(&t[0]);
        "nuclear_norm, tall", [tall()], |t, _| T::nuclear_norm(&t[0]);
        "spectral_norm, tall", [tall()], |t, _| T::spectral_norm(&t[0]);
        "norm1", [general()], |t, _| T::norm1(&t[0]);
        "norm2", [general()], |t, _| T::norm2(&t[0]);
        "norminf", [general()], |t, _| T::norminf(&t[0]);
        "normfro", [general()], |t, _| T::normfro(&t[0]);
        "cond", [general()], |t, _| T::cond(&t[0], None);
        "cond_1", [general()], |t, _| T::cond_1(&t[0]);
        "cond_2", [general()], |t, _| T::cond_2(&t[0]);
        "cond_inf", [general()], |t, _| T::cond_inf(&t[0]);
        "cond_fro", [general()], |t, _| T::cond_fro(&t[0]);
        "logdet", [positive_definite()], |t, _| T::logdet(&t[0]);
        "slogdet", [general()], |t, _| T::slogdet(&t[0]).1;
        "determinant", [general()], |t, _| T::determinant(t[0]);
        "matrix_inverse", [general()], |t, _| T::matrix_inverse(t[0]);
        "trace", [general()], |t, _| T::trace(t[0]);
        "extract_diag", [general()], |t, _| T::extract_diag(t[0]);
        "diag", [input(&[3], &[0.4, -1.2, 2.0])], |t, _| T::diag(t[0]);
        "tril", [general()], |t, _| T::tril(&t[0], 0);
        "triu", [general()], |t, _| T::triu(&t[0], 1);
        "band_matrix", [general()], |t, _| T::band_matrix(&t[0], 1, 0);
        "symmetrize", [general()], |t, _| T::symmetrize(&t[0]);
        "cholesky", [general()], |t, _| {
            T::cholesky(&T::matmul(t[0], T::transpose(t[0], &[1, 0])))
        };
        "qr q", [general()], |t, _| T::qr(t[0]).0;
        "qr r", [general()], |t, _| T::qr(t[0]).1;
        "qr r, tall", [tall()], |t, _| T::qr(t[0]).1;
        "qr q, tall", [tall()], |t, _| T::qr(t[0]).0;
        "qr q, wide", [wide()], |t, _| T::qr(t[0]).0;
        "qr r, wide", [wide()], |t, _| T::qr(t[0]).1;
        "lu l", [general()], |t, _| T::lu(&t[0]).1;
        "lu u", [general()], |t, _| T::lu(&t[0]).2;
        "lu l, exchanged rows", [exchanged()], |t, _| T::lu(&t[0]).1;
        "lu u, exchanged rows", [exchanged()], |t, _| T::lu(&t[0]).2;
        "eigen vectors", [real_eigenvalues()], |t, _| T::square(T::eigen(t[0]).1);
        "eigen values, general", [real_eigenvalues()], |t, _| T::eigen(t[0]).0;
        "svd s", [general()], |t, _| T::svd(t[0]).1;
        "svd u s vt", [general()], |t, _| {
            let (u, s, vt) = T::svd(t[0]);
            T::matmul(T::matmul(u, T::diag(s)), vt)
        };
        "svd_jacobi u", [general()], |t, _| T::svd_jacobi(&t[0], false).0;
        "qr_pivot r", [general()], |t, _| T::qr_pivot(&t[0]).1;
        "randomized_svd s", [general()], |t, _| T::randomized_svd(&t[0], 2, 1, 2).1;
        "eigh values", [positive_definite()], |t, _| {
            T::eigh(&T::symmetrize(&t[0])).0
        };
        "eigh vectors", [positive_definite()], |t, _| {
            T::square(T::eigh(&T::symmetrize(&t[0])).1)
        };
        "eigvalsh", [positive_definite()], |t, _| T::eigvalsh(&T::symmetrize(&t[0]));
        "eigenvalues", [real_eigenvalues()], |t, _| T::eigenvalues(t[0]);
        "sqrtm", [positive_definite()], |t, _| T::sqrtm(&T::symmetrize(&t[0]));
        "logm", [positive_definite()], |t, _| T::logm(&t[0]);
        "powm", [positive_definite()], |t, _| T::powm(&t[0], 1.5);
        "powm, integer", [general()], |t, _| T::powm(&t[0], 3.0);
        "matrix_log", [positive_definite()], |t, _| T::matrix_log(&t[0]);
        "matrix_sqrt", [positive_definite()], |t, _| T::matrix_sqrt(&T::symmetrize(&t[0]));
        "matrix_power", [positive_definite()], |t, _| T::matrix_power(&t[0], 2.0);
        "pinv, tall", [tall()], |t, _| T::pinv(&t[0]);
        "solve", [general(), tall().slice_move(scirs2_core::ndarray::s![..3, ..]).into_dyn()],
            |t, _| T::solve(t[0], t[1]);
        "lstsq", [tall(), input(&[4, 1], &[0.3, 1.0, -0.6, 0.8])], |t, _| T::lstsq(t[0], t[1]);
        "solve_sylvester", [general(), positive_definite(), general()],
            |t, _| T::solve_sylvester(&t[0], &t[1], &t[2]);
        "solve_lyapunov", [positive_definite(), positive_definite()],
            |t, _| T::solve_lyapunov(&t[0], &t[1]);
        "cholesky_solve", [positive_definite(), input(&[3, 1], &[1.0, -0.4, 0.7])],
            |t, _| T::cholesky_solve(&T::symmetrize(&t[0]), &t[1]);
        "kron", [general(), tall()], |t, _| T::kron(&t[0], &t[1]);
        "tensordot", [general(), general()], |t, _| T::tensordot(t[0], t[1], &[1], &[0]);
        "batch_matmul_t", [general(), general()],
            |t, _| T::batch_matmul_t(t[0], t[1], true, false);
        "cache_friendly_matmul", [general(), general()],
            |t, _| T::cache_friendly_matmul(&t[0], &t[1], None);
        "matrix_rank", [general()], |t, _| T::matrix_rank(&t[0], None);
    }
}

#[test]
fn elements() {
    let x = || input(&[2, 3], &[0.3, -1.3, 2.4, -0.45, 0.8, -2.7]);
    let y = || input(&[2, 3], &[1.4, 0.6, -0.9, 2.2, -1.1, 0.5]);
    let row = || input(&[3], &[0.7, 1.9, -1.2]);
    let images = || {
        Array::from_shape_fn(IxDyn(&[2, 2, 5, 5]), |i| {
            (1.3 * i[0] as f64
                + 0.7 * i[1] as f64
                + 0.31 * i[2] as f64
                + 0.17 * (i[3] * i[3]) as f64)
                .sin()
        })
    };
    let kernels = || {
        Array::from_shape_fn(IxDyn(&[2, 2, 2, 2]), |i| {
            0.3 * (1.0 + i[0] as f64) - 0.45 * i[1] as f64 + 0.2 * i[2] as f64 * (1.0 + i[3] as f64)
        })
    };
    survey! {
        "hard_sigmoid", [x()], |t, _| T::hard_sigmoid(t[0]);
        "hard_tanh", [x()], |t, _| T::hard_tanh(t[0]);
        "relu6", [x()], |t, _| T::relu6(t[0]);
        "clip", [x()], |t, _| T::clip(t[0], -1.0, 1.0);
        "floor", [x()], |t, _| T::floor(t[0]);
        "ceil", [x()], |t, _| T::ceil(t[0]);
        "sign", [x()], |t, _| T::sign(t[0]);
        "trigamma", [input(&[2], &[0.8, 3.1])], |t, _| T::trigamma_f64(t[0]);
        "greater", [x(), y()], |t, _| T::greater(t[0], t[1]);
        "normalize", [x()], |t, _| T::normalize(t[0], &[0]);
        "batch_norm", [x(), input(&[1, 3], &[0.5, 1.5, 2.0]), input(&[1, 3], &[0.1, 0.0, -1.0])],
            |t, _| T::batch_norm(t[0], t[1], t[2]);
        "mean_squared_error", [x(), y()], |t, _| T::mean_squared_error(t[0], t[1]);
        "reduce_std", [x()], |t, _| T::reduce_std(t[0], &[1], false);
        "lp_norm", [x()], |t, _| T::lp_norm(t[0], 3.0, &[1], false);
        "logsumexp keep", [x()], |t, _| T::reduce_logsumexp(t[0], 1, true);
        "add_n", [x(), y()], |t, _| T::add_n(&[t[0], t[1], t[0]]);
        "argmax", [x()], |t, _| T::argmax(t[0], 1, false);
        "identity", [x()], |t, _| T::identity(t[0]);
        "flatten", [x()], |t, _| T::flatten(t[0]);
        "dropout off", [x()], |t, _| T::dropout(t[0], 0.4, false);
        "scalar_mul", [x()], |t, _| T::scalar_mul(t[0], 2.5);
        "checkpoint", [x()], |t, _| T::square(T::checkpoint(&T::exp(t[0])));
        "adaptive_checkpoint", [x()], |t, _| T::square(T::adaptive_checkpoint(&T::exp(t[0]), 8));
        "debug_identity", [x()], |t, _| T::debug_identity_with_gradient(&T::square(t[0]));
        "conv2d_transpose", [images(), kernels()], |t, _| T::conv2d_transpose(t[0], t[1], 0, 1);
        "conv2d_transpose, stride", [images(), kernels()],
            |t, _| T::conv2d_transpose(t[0], t[1], 1, 2);
        "conv2d, pad and stride", [images(), kernels()], |t, _| T::conv2d(t[0], t[1], 1, 2);
        "dilated_conv2d", [images(), kernels()], |t, _| T::dilated_conv2d(t[0], t[1], 1, 1, 2);
        "max_pool2d, overlap", [images()], |t, _| T::max_pool2d(t[0], 3, 1, 2);
        "max_pool2d, unused edge", [images()], |t, _| T::max_pool2d(t[0], 2, 0, 2);
        "broadcast_add", [x(), row()], |t, _| T::broadcast_add(&t[0], &t[1]);
        "simd_add", [x(), y()], |t, _| T::simd_add(&t[0], &t[1]);
        "simd_mul", [x(), y()], |t, _| T::simd_mul(&t[0], &t[1]);
        "simd_mul, broadcast", [x(), row()], |t, _| T::simd_mul(&t[0], &t[1]);
        "simd_relu", [x()], |t, _| T::simd_relu(&t[0]);
        "simd_sigmoid", [x()], |t, _| T::simd_sigmoid(&t[0]);
        "parallel_sum", [x()], |t, _| T::parallel_sum(&t[0], &[1], true);
        "inplace_add", [x(), y()], |t, _| T::inplace_add(&t[0], &t[1]);
        "inplace_sub", [x(), y()], |t, _| T::inplace_sub(&t[0], &t[1]);
        "inplace_mul", [x(), y()], |t, _| T::inplace_mul(&t[0], &t[1]);
        "inplace_div", [x(), y()], |t, _| T::inplace_div(&t[0], &t[1]);
        "inplace_sub, broadcast", [x(), row()], |t, _| T::inplace_sub(&t[0], &t[1]);
        "inplace_div, broadcast", [x(), row()], |t, _| T::inplace_div(&t[0], &t[1]);
        "inplace_neg", [x()], |t, _| T::inplace_neg(&t[0]);
        "inplace_abs", [x()], |t, _| T::inplace_abs(&t[0]);
        "inplace_scalar_mul", [x(), input(&[], &[1.7])],
            |t, _| T::inplace_scalar_mul(&t[0], &t[1]);
        "efficient_view", [x()], |t, _| T::efficient_view(&t[0], &[3, 2]);
        "efficient_reshape", [x()], |t, _| T::efficient_reshape_withshape(&t[0], &[6]);
        "efficient_slice", [x()], |t, _| T::efficient_slice(
            &t[0], &[T::SliceRange::full(), T::SliceRange::new(Some(0), Some(2), Some(1))]);
        "efficient_concat", [x(), y()], |t, _| T::efficient_concat(&[&t[0], &t[1]], 0);
        "efficient_transpose", [x()], |t, _| T::efficient_transpose(&t[0], None);
        "cached tanh", [x()], |t, _| T::cached_op(&t[0], "tanh");
        "cached sigmoid", [x()], |t, _| T::cached_op(&t[0], "sigmoid");
        "cached relu", [x()], |t, _| T::cached_op(&t[0], "relu");
        "cached identity", [x()], |t, _| T::cached_op(&t[0], "identity");
        "custom swish", [x()], |t, _| T::custom_activation(&t[0], "swish");
        "custom mish", [x()], |t, _| T::custom_activation(&t[0], "mish");
        "custom gelu", [x()], |t, _| T::custom_activation(&t[0], "gelu");
        "custom parametric_relu", [x()],
            |t, _| T::parameterized_activation(&t[0], "parametric_relu", &[0.2]);
    }
}

#[test]
fn indices() {
    let x = || input(&[3, 3], &[0.3, -1.3, 2.4, -0.45, 0.8, -2.7, 1.1, 0.6, -0.9]);
    fn numbers<'g>(values: &[f64], g: &'g Ctx<'g>) -> Tsr<'g> {
        T::convert_to_tensor(Array::from_vec(values.to_vec()), g)
    }
    survey! {
        "take", [x()], |t, g| T::take(&t[0], &numbers(&[2.0, 0.0, 2.0], g), 0);
        "take columns", [x()], |t, g| T::take(&t[0], &numbers(&[1.0, 1.0], g), 1);
        "take, last axis", [x()], |t, g| T::take(&t[0], &numbers(&[1.0, 1.0], g), -1);
        "select_rows", [x()], |t, g| T::select_rows(&t[0], &numbers(&[2.0, 0.0], g));
        "select_columns", [x()], |t, g| T::select_columns(&t[0], &numbers(&[1.0, 2.0], g));
        "get_at_coords", [x()],
            |t, g| T::get_at_coords(&t[0], &numbers(&[0.0, 2.0], g), &numbers(&[1.0, 2.0], g));
        "advanced_gather, axes exchanged", [x()],
            |t, g| T::advanced_gather(
                &t[0], &[&numbers(&[0.0, 2.0], g), &numbers(&[1.0, 2.0], g)], &[1, 0]);
        "boolean_mask", [x()], |t, g| {
            T::boolean_mask(&T::flatten(t[0]), &numbers(&[1., 0., 1., 1., 0., 0., 0., 1., 0.], g))
        };
        "scatter", [input(&[3], &[0.4, 1.2, -0.8])],
            |t, g| T::scatter(&numbers(&[3.0, 0.0, 1.0], g), &t[0], 5, 0);
        "scatter, twice", [input(&[3], &[0.4, 1.2, -0.8])],
            |t, g| T::scatter(&numbers(&[3.0, 0.0, 3.0], g), &t[0], 5, 0);
        "where_op", [x(), general()], |t, _| {
            T::where_op(&T::greater(t[1], T::scalar_mul(t[1], 0.5)), &t[0], &t[1])
        };
        "gather, last axis", [x()], |t, g| T::gather(t[0], numbers(&[2.0, 2.0, 0.0], g), -1);
        "gather, negative index", [x()],
            |t, g| T::gather_common(t[0], numbers(&[-1.0, 0.0], g), 0);
        "gather columns", [x()], |t, g| T::gather(t[0], numbers(&[2.0, 2.0, 0.0], g), 1);
    }
}

/// The gradient of a gradient
#[test]
fn second_order() {
    let x = || input(&[2, 3], &[0.3, -1.3, 2.4, -0.45, 0.8, -2.7]);
    let y = || input(&[2, 3], &[1.4, 0.6, -0.9, 2.2, -1.1, 0.5]);
    fn slope<'g>(y: Tsr<'g>, x: Tsr<'g>) -> Tsr<'g> {
        T::grad(&[T::sum_all(T::mul(T::square(y), y))], &[x])[0]
    }
    survey! {
        "access_elem", [x()], |t, _| slope(t[0].access_elem(-2), t[0]);
        "gather", [x()], |t, g| {
            let columns = T::convert_to_tensor(Array::from_vec(vec![2.0, 2.0, 0.0]), g);
            slope(T::gather(t[0], columns, 1), t[0])
        };
        "clip", [x()], |t, _| slope(T::clip(t[0], -1.0, 1.0), t[0]);
        "concat, first", [x(), y()], |t, _| {
            slope(T::concat(&[T::square(t[0]), T::mul(t[0], t[1])], 0), t[0])
        };
        "split", [x()], |t, _| slope(T::split(t[0], &[1, 2], 1)[1], t[0]);
        "slice", [x()], |t, _| slope(T::slice(t[0], [0, 1], [-1, 3]), t[0]);
        "efficient_slice", [x()], |t, _| slope(T::efficient_slice(
            &t[0], &[T::SliceRange::full(), T::SliceRange::new(Some(0), Some(2), Some(1))]), t[0]);
        "elu", [x()], |t, _| slope(T::elu(t[0], 1.0), t[0]);
        "trace", [general()], |t, _| slope(T::trace(t[0]), t[0]);
        "extract_diag", [general()], |t, _| slope(T::extract_diag(t[0]), t[0]);
        "solve", [general(), general()], |t, _| slope(T::solve(t[0], t[1]), t[0]);
        "logdet", [general()], |t, _| slope(T::logdet(&t[0]), t[0]);
        "conv2d", [Array::from_shape_fn(IxDyn(&[1, 1, 4, 4]), |i| 0.3 * (i[2] * i[3]) as f64 - 1.0),
                   Array::from_shape_fn(IxDyn(&[1, 1, 2, 2]), |i| 0.6 - 0.2 * (i[2] + 3 * i[3]) as f64)],
            |t, _| slope(T::conv2d(t[0], t[1], 0, 1), t[0]);
    }
}

/// The gradient for a tensor that was made as a constant was zero.
#[test]
fn constants_that_are_asked_for() {
    ag::run(|g: &mut Ctx| {
        let g: &Ctx = g;
        let x = T::convert_to_tensor(input(&[2], &[3.0, -0.5]), g);
        let y = T::scalar(2.0, g);
        let product = T::mul(T::square(x), y);
        let gradients = T::grad(&[product], &[x, y]);
        let value = |i: usize| {
            gradients[i]
                .eval(g)
                .expect("gradient")
                .into_raw_vec_and_offset()
                .0
        };
        assert_eq!(value(0), [12.0, -2.0]);
        assert_eq!(value(1), [9.25]);

        // Behind `stop_gradient` nothing changes.
        let stopped = T::stop_gradient(T::square(x));
        let gradients = T::grad(&[T::mul(stopped, x)], &[x, stopped]);
        let value = |i: usize| {
            gradients[i]
                .eval(g)
                .expect("gradient")
                .into_raw_vec_and_offset()
                .0
        };
        assert_eq!(value(0), [9.0, 0.25]);
        assert_eq!(value(1), [3.0, -0.5]);
    });
}

/// In training every element is kept or zero (it was multiplied by the kept fraction, and nothing was
/// dropped), and the gradient has the same mask.
#[test]
fn dropout_in_training() {
    use scirs2_core::random::seeded_rng;
    ag::run(|g: &mut Ctx| {
        let g: &Ctx = g;
        let ones = T::variable(ArrayD::from_elem(IxDyn(&[100, 100]), 1.0), g);
        let y = T::dropout_rng(ones, 0.3, true, seeded_rng(5));
        let gradient = T::grad(&[y], &[ones])[0].eval(g).expect("gradient");
        let y = y.eval(g).expect("dropout");
        assert!(y.iter().all(|x| *x == 0.0 || *x == 1.0));
        // Four standard deviations of the binomial distribution
        assert!((y.sum() - 7000.0).abs() < 184.0, "{}", y.sum());
        assert_eq!(y, gradient);
    });
}
