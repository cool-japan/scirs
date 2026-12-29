//! Lyapunov, Stein and Sylvester equations and what is computed from their solutions: every function
//! of the crate against the equation that it solves

use scirs2_core::ndarray::{array, Array2, ArrayView2};
use scirs2_linalg::matrix_dynamics::{self, DynamicsConfig};
use scirs2_linalg::matrix_functions::sylvester;
use scirs2_linalg::schur_enhanced::invariant_subspace;
use scirs2_linalg::{control, control_theory, matrix_equations, matrix_functions, LinalgResult};

type View<'a> = ArrayView2<'a, f64>;
type Solver = fn(&View, &View) -> LinalgResult<Array2<f64>>;

fn largest(m: &Array2<f64>) -> f64 {
    m.iter().fold(0.0, |s, v| s.max(v.abs()))
}

fn matrix(rows: usize, columns: usize, seed: usize) -> Array2<f64> {
    Array2::from_shape_fn((rows, columns), |(i, j)| {
        let x = ((1 + i * 31 + j * 17 + seed * 101) as f64 * 12.9898).sin() * 43758.5453;
        2.0 * (x - x.floor()) - 1.0
    })
}

/// Not symmetric, with complex eigenvalues of negative real part
fn stable(n: usize, seed: usize) -> Array2<f64> {
    let m = matrix(n, n, seed);
    &m - &m.t() + (&m + &m.t()) * 0.2 - Array2::<f64>::eye(n) * (0.4 * n as f64 + 0.1)
}

fn cost(n: usize, seed: usize) -> Array2<f64> {
    let c = matrix(n, n, seed);
    c.t().dot(&c)
}

fn report(
    name: &str,
    n: usize,
    residual: LinalgResult<(Array2<f64>, f64)>,
    faults: &mut Vec<String>,
) {
    match residual {
        Ok((r, size)) if largest(&r) <= 1e-12 * n as f64 * size => {}
        Ok((r, size)) => faults.push(format!(
            "{name}, n = {n}: residual {:.1e} of {size:.1e}",
            largest(&r)
        )),
        Err(e) => faults.push(format!(
            "{name}, n = {n}: {}",
            e.to_string().lines().next().unwrap_or("")
        )),
    }
}

/// `A X + X A' + Q = 0`
#[test]
fn continuous_lyapunov_equations() {
    let solvers: [(&str, Solver); 6] = [
        (
            "matrix_equations::solve_continuous_lyapunov (right side Q)",
            |a, q| matrix_equations::solve_continuous_lyapunov(a, &q.mapv(|v| -v).view()),
        ),
        (
            "matrix_functions::control::lyapunov",
            matrix_functions::control::lyapunov,
        ),
        ("sylvester::solve_continuous_lyapunov", |a, q| {
            sylvester::solve_continuous_lyapunov(a, q)
        }),
        ("control::lyapunov_continuous", |a, q| {
            control::lyapunov_continuous(a, q)
        }),
        ("control_theory::lyapunov_continuous", |a, q| {
            control_theory::lyapunov_continuous(a, q)
        }),
        ("matrix_dynamics::lyapunov_solve", |a, q| {
            matrix_dynamics::lyapunov_solve(a, q, &DynamicsConfig::default())
        }),
    ];
    let mut faults = Vec::new();
    for n in [1, 2, 3, 4, 5, 6, 9, 12] {
        let (a, q) = (stable(n, n), cost(n, n + 50));
        for (name, solve) in solvers {
            let residual = solve(&a.view(), &q.view()).map(|x| {
                (
                    a.dot(&x) + x.dot(&a.t()) + &q,
                    largest(&a) * largest(&x) + largest(&q),
                )
            });
            report(name, n, residual, &mut faults);
        }
    }
    assert!(faults.is_empty(), "\n{}", faults.join("\n"));
}

/// More than 64 states take another way in `matrix_dynamics::lyapunov_solve`
#[test]
fn large_lyapunov_equation() {
    let (a, q) = (stable(70, 1), cost(70, 2));
    let x = matrix_dynamics::lyapunov_solve(&a.view(), &q.view(), &DynamicsConfig::default())
        .expect("a stable matrix");
    let residual = a.dot(&x) + x.dot(&a.t()) + &q;
    assert!(
        largest(&residual) < 1e-10 * largest(&q),
        "{:e}",
        largest(&residual)
    );
}

/// `A X A' - X + Q = 0`
#[test]
fn discrete_lyapunov_equations() {
    let solvers: [(&str, Solver); 5] = [
        ("matrix_equations::solve_discrete_lyapunov", |a, q| {
            matrix_equations::solve_discrete_lyapunov(a, q)
        }),
        (
            "matrix_functions::control::discrete_lyapunov",
            matrix_functions::control::discrete_lyapunov,
        ),
        ("sylvester::solve_discrete_lyapunov", |a, q| {
            sylvester::solve_discrete_lyapunov(a, q)
        }),
        ("control::lyapunov_discrete", |a, q| {
            control::lyapunov_discrete(a, q)
        }),
        ("control_theory::lyapunov_discrete", |a, q| {
            control_theory::lyapunov_discrete(a, q)
        }),
    ];
    let mut faults = Vec::new();
    for n in [1, 2, 3, 4, 5, 6, 9, 12] {
        let (a, q) = (matrix(n, n, n) * (0.8 / (n as f64).sqrt()), cost(n, n + 50));
        for (name, solve) in solvers {
            let residual = solve(&a.view(), &q.view())
                .map(|x| (a.dot(&x).dot(&a.t()) - &x + &q, largest(&x) + largest(&q)));
            report(name, n, residual, &mut faults);
        }
    }
    assert!(faults.is_empty(), "\n{}", faults.join("\n"));
}

#[test]
fn sylvester_and_stein_equations() {
    let mut faults = Vec::new();
    for (m, n) in [(1, 1), (2, 3), (3, 2), (4, 4), (6, 5), (5, 8)] {
        let (a, b, c) = (stable(m, m), stable(n, n + 20), matrix(m, n, 3));
        let (va, vb, vc) = (a.view(), b.view(), c.view());
        for (name, x) in [
            (
                "matrix_equations::solve_sylvester",
                matrix_equations::solve_sylvester(&va, &vb, &vc),
            ),
            (
                "sylvester::solve_sylvester",
                sylvester::solve_sylvester(&va, &vb, &vc),
            ),
        ] {
            let residual = x.map(|x| (a.dot(&x) + x.dot(&b) - &c, largest(&c)));
            report(name, m.max(n), residual, &mut faults);
        }
        let (small_a, small_b) = (&a * 0.1, &b * 0.1);
        let x = matrix_equations::solve_stein(&small_a.view(), &small_b.view(), &vc);
        let residual = x.map(|x| (&x - &small_a.dot(&x).dot(&small_b) - &c, largest(&c)));
        report(
            "matrix_equations::solve_stein",
            m.max(n),
            residual,
            &mut faults,
        );
        let (d, e) = (matrix(m, m, 8), matrix(n, n, 9));
        let x = matrix_equations::solve_generalized_sylvester(&va, &e.view(), &d.view(), &vb, &vc);
        let residual = x.map(|x| {
            let size = largest(&x) * largest(&a) + largest(&c);
            (a.dot(&x).dot(&e) + d.dot(&x).dot(&b) - &c, 10.0 * size)
        });
        report(
            "matrix_equations::solve_generalized_sylvester",
            m.max(n),
            residual,
            &mut faults,
        );
    }
    assert!(faults.is_empty(), "\n{}", faults.join("\n"));
}

/// Without the second term, `A X B = E` is left (and not `A X + X B = E`)
#[test]
fn generalized_sylvester_equation_with_one_term() {
    let (a, b) = (
        array![[2.0, 1.0], [0.0, 3.0]],
        array![[4.0, 0.0], [1.0, 5.0]],
    );
    let (zero, e) = (Array2::<f64>::zeros((2, 2)), array![[1.0, 2.0], [3.0, 4.0]]);
    let (a, b, zero, e) = (a.view(), b.view(), zero.view(), e.view());
    let x = matrix_equations::solve_generalized_sylvester(&a, &b, &zero, &zero, &e).unwrap();
    assert!(largest(&(a.dot(&x).dot(&b) - e.view())) < 1e-14, "{x}");
}

/// The space of a pair of complex eigenvalues: `A U = U (U' A U)`
#[test]
fn invariant_subspaces() {
    let mut faults = Vec::new();
    for n in 2..=7 {
        for seed in 0..4 {
            let a = matrix(n, n, seed);
            let u = invariant_subspace(&a.view(), |re, _| re < 0.0, 3000, 1e-14);
            let u = u.unwrap_or_else(|e| panic!("n = {n}, seed {seed}: {e}"));
            let image = a.dot(&u);
            let error = largest(&(&image - &u.dot(&u.t().dot(&image))));
            let fine = error < 1e-11;
            if !fine {
                faults.push(format!(
                    "n = {n}, seed {seed}, {} columns: {error:.1e}",
                    u.ncols()
                ));
            }
        }
    }
    assert!(faults.is_empty(), "\n{}", faults.join("\n"));
}

/// Hankel singular values are the same in all coordinates, and the reduced model keeps the largest
/// ones: the values of a model of order `r` are the first `r` of the full model.
#[test]
fn hankel_singular_values_and_reduced_models() {
    // SciPy: sqrt(eigvals(solve_continuous_lyapunov(A, -B B') solve_continuous_lyapunov(A', -C' C)))
    let a = array![[-1.0, 2.0, 0.0], [-2.0, -1.0, 0.5], [0.0, -0.5, -3.0]];
    let (b, c) = (array![[1.0], [0.0], [2.0]], array![[1.0, 1.0, 0.0]]);
    let expected: [f64; 3] = [
        0.2412597876895408,
        0.23328507223861655,
        0.00022200586055148806,
    ];
    let values = control::hankel_singular_values(&a.view(), &b.view(), &c.view()).expect("stable");
    for (value, expected) in values.iter().zip(&expected) {
        assert!((value - expected).abs() < 1e-14, "control: {values}");
    }
    let transform = array![[2.0, 1.0, 0.0], [0.0, 1.0, -1.0], [1.0, 0.0, 1.0]];
    let inverse = array![[1.0, -1.0, -1.0], [-1.0, 2.0, 2.0], [-1.0, 1.0, 2.0]];
    for (a, b, c) in [
        (a.clone(), b.clone(), c.clone()),
        (
            transform.dot(&a).dot(&inverse),
            transform.dot(&b),
            c.dot(&inverse),
        ),
    ] {
        for order in 1..=3 {
            let reduced =
                control_theory::balanced_truncation(&a.view(), &b.view(), &c.view(), order)
                    .expect("stable");
            let values = &reduced.hankel_singular_values;
            for (value, expected) in values.iter().zip(&expected) {
                assert!((value - expected).abs() < 1e-13, "control_theory: {values}");
            }
            // The Gramians of the balanced system are diagonal and equal
            let (a, b, c) = (&reduced.a_r, &reduced.b_r, &reduced.c_r);
            let sigma = Array2::from_diag(&values.slice(scirs2_core::ndarray::s![..order]));
            let one = a.dot(&sigma) + sigma.dot(&a.t()) + b.dot(&b.t());
            let two = a.t().dot(&sigma) + sigma.dot(a) + c.t().dot(c);
            assert!(
                largest(&one) < 1e-12 && largest(&two) < 1e-12,
                "order {order}: {one} {two}"
            );
        }
    }
}

/// A state that the input does not reach: only two states can be kept
#[test]
fn balanced_truncation_of_a_system_that_is_not_minimal() {
    let a = array![[-1.0, 1.0, 0.0], [-1.0, -1.0, 0.0], [0.0, 0.0, -2.0]];
    let (b, c) = (array![[1.0], [0.5], [0.0]], array![[1.0, 0.0, 1.0]]);
    let reduce = |r| control_theory::balanced_truncation(&a.view(), &b.view(), &c.view(), r);
    let reduced = reduce(2).expect("two states");
    assert!(reduced.hankel_singular_values[2] < 1e-15);
    // C B and C A B stay the same
    let moments = |a: &Array2<f64>, b: &Array2<f64>, c: &Array2<f64>| {
        [
            c.dot(b)[[0, 0]],
            c.dot(a).dot(b)[[0, 0]],
            c.dot(a).dot(a).dot(b)[[0, 0]],
        ]
    };
    let (new, old) = (
        moments(&reduced.a_r, &reduced.b_r, &reduced.c_r),
        moments(&a, &b, &c),
    );
    for (x, y) in new.iter().zip(old) {
        assert!((x - y).abs() < 1e-14, "{new:?} {old:?}");
    }
    assert!(reduce(3).is_err());
}
