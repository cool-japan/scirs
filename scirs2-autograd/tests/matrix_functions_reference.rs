//! The matrix functions of the graph against reference values (mpmath, 120 digits).

// the reference values are written as the other programs printed them
#![allow(clippy::excessive_precision, clippy::approx_constant)]

use ag::tensor_ops as T;
use scirs2_autograd as ag;
use scirs2_core::ndarray::{array, Array2, Ix2};

type Function = for<'g> fn(&ag::Tensor<'g, f64>) -> ag::Tensor<'g, f64>;

fn evaluate(a: &Array2<f64>, f: Function) -> Result<Array2<f64>, String> {
    ag::run(|g: &mut ag::Context<f64>| {
        let x = T::convert_to_tensor(a.clone(), g);
        f(&x)
            .eval(g)
            .map_err(|e| e.to_string())?
            .into_dimensionality::<Ix2>()
            .map_err(|e| e.to_string())
    })
}

fn norm(a: &Array2<f64>) -> f64 {
    a.iter().map(|x| x.abs()).sum()
}

fn check(cases: &[(&str, &Array2<f64>, &Array2<f64>, Function)]) {
    let mut misses = Vec::new();
    for (name, a, expected, f) in cases {
        match evaluate(a, *f) {
            Ok(x) => {
                let error = norm(&(&x - *expected)) / norm(expected);
                println!("{name}: {error:.2e}");
                if error.is_nan() || error > 2e-14 {
                    misses.push(format!("{name}: relative error {error:.2e}"));
                }
            }
            Err(e) => misses.push(format!("{name}: {e}")),
        }
    }
    assert!(misses.is_empty(), "{}", misses.join("\n"));
}

fn general() -> Array2<f64> {
    array![[1.0, 2.0], [3.0, 4.0]]
}

fn complex_pair() -> Array2<f64> {
    array![[1.0, -2.0, 0.5], [2.0, 1.0, 0.25], [0.0, 0.5, 3.0]]
}

#[test]
fn exponentials() {
    let (a, b) = (general(), complex_pair());
    let ea = array![
        [51.968956198705, 74.73656456700321],
        [112.10484685050481, 164.07380304920983]
    ];
    let eb = array![
        [-0.9091958485864331, -2.16341922670002, 1.8859693320370563],
        [2.7612479046387093, -0.6102815096170884, 3.9321280557119755],
        [2.3913147117547577, 3.081626687914435, 21.281484089059685]
    ];
    // norm 27: the error that squaring allows grows with the norm
    check(&[
        ("matrix_exp general", &a, &ea, |x| T::matrix_exp(x)),
        ("expm2 general", &a, &ea, |x| T::expm2(x)),
        ("expm3 general", &a, &ea, |x| T::expm3(x)),
        ("matrix_exp complex", &b, &eb, |x| T::matrix_exp(x)),
        ("expm2 complex", &b, &eb, |x| T::expm2(x)),
        ("expm3 complex", &b, &eb, |x| T::expm3(x)),
    ]);
}

#[test]
fn logarithm_and_power() {
    let b = complex_pair();
    let lb = array![
        [0.8210227527574563, -1.1266076120200268, 0.22494309778884253],
        [
            1.1014036985906204,
            0.8084207960427531,
            -0.013548018252610197
        ],
        [
            -0.10081565371762517,
            0.17453527093002993,
            1.1032992648923723
        ]
    ];
    check(&[
        ("matrix_log", &b, &lb, |x| T::matrix_log(x)),
        // (b^2)^(1/2) = b, because the eigenvalues of b lie in the right half-plane
        ("matrix_power", &b.dot(&b), &b, |x| T::matrix_power(x, 0.5)),
    ]);
}

#[test]
fn logarithm_without_a_real_value() {
    // eigenvalues 5.37 and -0.37
    let x = evaluate(&general(), T::matrix_log);
    assert!(x.is_err(), "{x:?}");
}

/// Condition numbers against NumPy 2.4.6 and mpmath (60 digits)
#[test]
fn condition_numbers() {
    let condition = |a: &Array2<f64>, f: Function| {
        ag::run(|g: &mut ag::Context<f64>| {
            let x = T::convert_to_tensor(a.clone(), g);
            f(&x).eval(g).expect("condition number").sum()
        })
    };
    let general = array![[4.0, 1.0, -2.0], [0.5, -3.0, 1.0], [2.0, 0.25, 1.5]];
    let hilbert = Array2::from_shape_fn((8, 8), |(i, j)| 1.0 / (i + j + 1) as f64);
    let g = [
        2.5395421197327788,
        3.9449974090348484,
        4.875,
        4.5791666666666667,
    ];
    let h = [
        15257575698.870047,
        15493618033.216426,
        33872791001.155114,
        33872791001.155114,
    ];
    for (a, [two, fro, one, inf], tolerance) in [
        (&general, g, 1e-14),
        (&(&general * 1e-20), g, 1e-14),
        (&hilbert, h, 1e-5),
    ] {
        for (name, f, expected) in [
            ("2", (|x| T::cond_2(x)) as Function, two),
            ("fro", |x| T::cond_fro(x), fro),
            ("1", |x| T::cond_1(x), one),
            ("inf", |x| T::cond_inf(x), inf),
        ] {
            let c = condition(a, f);
            assert!(
                (c / expected - 1.0).abs() < tolerance,
                "norm {name}: {c} for {expected}"
            );
        }
    }
    let singular = array![[1.0, 2.0], [0.0, 0.0]];
    for f in [
        (|x| T::cond_2(x)) as Function,
        |x| T::cond_fro(x),
        |x| T::cond_1(x),
    ] {
        assert_eq!(condition(&singular, f), f64::INFINITY);
    }
}

/// Gradients of the logarithm and of a power of a matrix that is not symmetric
#[test]
fn gradients_against_finite_differences() {
    let a = complex_pair();
    let weights = array![[0.3, -1.0, 0.7], [2.0, 0.1, -0.4], [0.5, 0.9, 1.3]];
    for f in [(|x| T::matrix_log(x)) as Function, |x| {
        T::matrix_power(x, 0.4)
    }] {
        let value = |a: &Array2<f64>| (evaluate(a, f).expect("function") * &weights).sum();
        let gradient = ag::run(|g: &mut ag::Context<f64>| {
            let x = T::variable(a.clone(), g);
            let y = T::reduce_sum(
                f(&x) * T::convert_to_tensor(weights.clone(), g),
                &[0, 1],
                false,
            );
            let gx = T::grad(&[y], &[x])[0].eval(g).expect("gradient");
            gx.into_dimensionality::<Ix2>().expect("shape")
        });
        let h = 1e-6;
        for ((i, j), g) in gradient.indexed_iter() {
            let (mut up, mut down) = (a.clone(), a.clone());
            up[[i, j]] += h;
            down[[i, j]] -= h;
            let slope = (value(&up) - value(&down)) / (2.0 * h);
            assert!(
                (g - slope).abs() < 1e-8,
                "({i}, {j}): {g} instead of {slope}"
            );
        }
    }
}

/// `A = U P`: the values of `scipy.linalg.polar`, square and tall, near 1 and small
#[test]
fn polar_decompositions() {
    let square = array![[4.0, 1.0, 2.0], [0.0, 3.0, -1.0], [1.0, 2.0, 5.0]];
    let square_u = array![
        [0.9911764213723485, 0.07420794049366608, 0.10982933707891336],
        [
            -0.03144975851278117,
            0.9365946407166869,
            -0.34900056113173833
        ],
        [-0.12876418137429668, 0.3424670211107474, 0.9306643460703423]
    ];
    let square_p = array![
        [3.835941504115098, 0.6392987830854113, 1.3699816943859944],
        [0.6392987830854114, 3.568925904865223, 0.9241563458243818],
        [1.3699816943859944, 0.9241563458243819, 5.2219809656412775]
    ];
    let small = array![[2.0, 1.0], [0.5, 3.0]];
    let small_u = array![
        [0.9950371902099893, 0.09950371902099897],
        [-0.09950371902099904, 0.9950371902099892]
    ];
    let small_p = array![
        [1.940322520909479, 0.6965260331469927],
        [0.6965260331469927, 3.0846152896509667]
    ];
    let tall = array![
        [1.0, 2.0, 0.0],
        [3.0, -1.0, 1.0],
        [0.0, 2.0, 2.0],
        [1.0, 1.0, 1.0]
    ];
    let tall_u = array![
        [0.42834198056899125, 0.7704391691879482, -0.4166100313408629],
        [
            0.8492781785105327,
            -0.37565071866618505,
            0.29703601973839566
        ],
        [-0.1763671297111569, 0.44201270270266385, 0.8138846939805561],
        [0.2532673661281971, 0.2644518761439397, 0.27531325734209167]
    ];
    let tall_p = array![
        [3.2294438822287863, -0.09206111066666742, 0.7498112852164152],
        [-0.09206111066666757, 3.0650063385913495, 0.7728265628830822],
        [0.7498112852164152, 0.7728265628830823, 2.2001186650416007]
    ];
    let (tiny, tiny_p) = (&square * 1e-12, &square_p * 1e-12);
    let u: Function = |x| T::linear_algebra::polar(x).0;
    let p: Function = |x| T::linear_algebra::polar(x).1;
    check(&[
        ("square U", &square, &square_u, u),
        ("square P", &square, &square_p, p),
        ("2 x 2 U", &small, &small_u, u),
        ("2 x 2 P", &small, &small_p, p),
        ("tall U", &tall, &tall_u, u),
        ("tall P", &tall, &tall_p, p),
        ("tiny U", &tiny, &square_u, u),
        ("tiny P", &tiny, &tiny_p, p),
    ]);
}

/// Singular and wide matrices: `U P = A`, `P` symmetric, `U` with orthonormal columns or rows
#[test]
fn polar_decompositions_without_full_rank() {
    let cases = [
        array![[1.0, 2.0], [2.0, 4.0]],
        array![[0.0, 0.0], [0.0, 0.0]],
        array![[1.0, 2.0, 0.0], [3.0, -1.0, 1.0]],
        array![[1.0, 1.0, 2.0], [0.0, 1.0, 1.0], [1.0, 0.0, 1.0]],
    ];
    for a in &cases {
        let u = evaluate(a, |x| T::linear_algebra::polar(x).0).expect("U");
        let p = evaluate(a, |x| T::linear_algebra::polar(x).1).expect("P");
        assert!(norm(&(u.dot(&p) - a)) < 1e-14, "{a}: U P");
        assert!(norm(&(&p - &p.t())) < 1e-14, "{a}: P");
        let gram = if a.nrows() < a.ncols() {
            u.dot(&u.t())
        } else {
            u.t().dot(&u)
        };
        let eye = Array2::<f64>::eye(gram.nrows());
        assert!(norm(&(gram - eye)) < 1e-14, "{a}: U");
    }
}
