//! Algebraic Riccati equations: every solver of the crate against the definition of the stabilizing
//! solution, and against SciPy (`solve_continuous_are`, `solve_discrete_are`)

use scirs2_core::ndarray::{array, Array2, ArrayView2};
use scirs2_linalg::matrix_dynamics::DynamicsConfig;
use scirs2_linalg::matrix_equations::solve_continuous_riccati;
use scirs2_linalg::matrix_functions::sylvester::{solve_algebraic_riccati, RiccatiType};
use scirs2_linalg::{control, control_theory, matrix_dynamics, matrix_equations, matrix_functions};
use scirs2_linalg::{LinalgError, LinalgResult};

type Problem = [Array2<f64>; 4];
type View<'a> = ArrayView2<'a, f64>;
type Solver = fn(&View, &View, &View, &View) -> LinalgResult<Array2<f64>>;

const CONTINUOUS: [(&str, Solver); 6] = [
    (
        "matrix_equations::solve_continuous_riccati",
        |a, b, q, r| matrix_equations::solve_continuous_riccati(a, b, q, r),
    ),
    (
        "matrix_functions::control::care",
        matrix_functions::control::care,
    ),
    ("sylvester::solve_algebraic_riccati", |a, b, q, r| {
        solve_algebraic_riccati(a, b, q, r, RiccatiType::Continuous)
    }),
    ("control::care_solve", |a, b, q, r| {
        control::care_solve(a, b, q, r)
    }),
    ("control_theory::riccati_continuous", |a, b, q, r| {
        control_theory::riccati_continuous(a, b, q, r)
    }),
    ("matrix_dynamics::riccati_solve", |a, b, q, r| {
        matrix_dynamics::riccati_solve(a, b, q, r, &DynamicsConfig::default())
    }),
];

const DISCRETE: [(&str, Solver); 5] = [
    ("matrix_equations::solve_discrete_riccati", |a, b, q, r| {
        matrix_equations::solve_discrete_riccati(a, b, q, r)
    }),
    (
        "matrix_functions::control::dare",
        matrix_functions::control::dare,
    ),
    ("sylvester::solve_algebraic_riccati", |a, b, q, r| {
        solve_algebraic_riccati(a, b, q, r, RiccatiType::Discrete)
    }),
    ("control::dare_solve", |a, b, q, r| {
        control::dare_solve(a, b, q, r)
    }),
    ("control_theory::riccati_discrete", |a, b, q, r| {
        control_theory::riccati_discrete(a, b, q, r)
    }),
];

/// Calls every solver and reports all that fail
fn each(
    solvers: &[(&str, Solver)],
    [a, b, q, r]: &Problem,
    check: impl Fn(LinalgResult<Array2<f64>>) -> Result<(), String>,
) {
    let faults: Vec<String> = solvers
        .iter()
        .filter_map(|(name, solve)| {
            let x = solve(&a.view(), &b.view(), &q.view(), &r.view());
            check(x).err().map(|e| format!("{name}: {e}"))
        })
        .collect();
    assert!(
        faults.is_empty(),
        "n = {}\n{}",
        a.nrows(),
        faults.join("\n")
    );
}

fn largest(m: &Array2<f64>) -> f64 {
    m.iter().fold(0.0, |s, v| s.max(v.abs()))
}

fn near(
    expected: &Array2<f64>,
    tolerance: f64,
) -> impl Fn(LinalgResult<Array2<f64>>) -> Result<(), String> + '_ {
    move |x| {
        let x = x.map_err(|e| e.to_string().chars().take(90).collect::<String>())?;
        let error = largest(&(&x - expected)) / largest(expected);
        // not `error > tolerance`, which a NaN would pass
        if error <= tolerance {
            Ok(())
        } else {
            Err(format!("relative error {error:.1e}: {x:?}"))
        }
    }
}

fn three_states(scale: f64) -> Problem {
    [
        array![[1.0, 2.0, 0.0], [-3.0, 0.5, 1.0], [0.0, 1.0, -2.0]] * scale,
        array![[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]],
        Array2::from_diag(&array![1.0, 2.0, 3.0]),
        array![[2.0, 0.5], [0.5, 1.0]],
    ]
}

/// Solves `a x = b` by elimination (the test does not rely on the crate that it judges)
fn eliminate(a: &Array2<f64>, b: &Array2<f64>) -> Array2<f64> {
    let (n, mut a, mut b) = (a.nrows(), a.clone(), b.clone());
    for k in 0..n {
        let p = (k..n)
            .max_by(|&i, &j| a[[i, k]].abs().total_cmp(&a[[j, k]].abs()))
            .expect("rows are left");
        for j in 0..n {
            a.swap([k, j], [p, j]);
        }
        for j in 0..b.ncols() {
            b.swap([k, j], [p, j]);
        }
        for i in (0..n).filter(|&i| i != k) {
            let f = a[[i, k]] / a[[k, k]];
            for j in 0..n {
                a[[i, j]] -= f * a[[k, j]];
            }
            for j in 0..b.ncols() {
                b[[i, j]] -= f * b[[k, j]];
            }
        }
    }
    Array2::from_shape_fn(b.dim(), |(i, j)| b[[i, j]] / a[[i, i]])
}

/// Is the spectral radius below 1? (powers by repeated squaring)
fn powers_vanish(m: &Array2<f64>) -> bool {
    let mut m = m.clone();
    for _ in 0..40 {
        m = m.dot(&m);
        if largest(&m) < 1e-30 {
            return true;
        }
        let finite = largest(&m) < 1e100;
        if !finite {
            return false;
        }
    }
    false
}

fn matrix(rows: usize, columns: usize, seed: usize) -> Array2<f64> {
    // the fractional parts of a chaotic sequence, between -1 and 1
    Array2::from_shape_fn((rows, columns), |(i, j)| {
        let x = ((1 + i * 31 + j * 17 + seed * 101) as f64 * 12.9898).sin() * 43758.5453;
        2.0 * (x - x.floor()) - 1.0
    })
}

fn random_problem(n: usize, inputs: usize, seed: usize, outputs: usize) -> Problem {
    let (c, d) = (
        matrix(outputs, n, seed + 2),
        matrix(inputs, inputs, seed + 3),
    );
    [
        matrix(n, n, seed) * 1.5,
        matrix(n, inputs, seed + 1),
        c.t().dot(&c),
        d.t().dot(&d) + Array2::<f64>::eye(inputs),
    ]
}

/// Symmetric, positive semidefinite, and with a small residual
fn is_solution(x: &Array2<f64>, residual: &Array2<f64>, size: f64) -> Result<(), String> {
    let solved = largest(residual) <= 1e-11 * size;
    if !solved {
        return Err(format!("residual {:.1e} of {size:.1e}", largest(residual)));
    }
    if largest(&(x - &x.t())) > 1e-13 * largest(x) {
        return Err("not symmetric".to_string());
    }
    // Cholesky decomposition of X + tiny I
    let n = x.nrows();
    let mut l = x + &(Array2::<f64>::eye(n) * (1e-10 * largest(x)));
    for k in 0..n {
        let positive = l[[k, k]] > 0.0;
        if !positive {
            return Err(format!("not positive semidefinite: {x:?}"));
        }
        for i in k + 1..n {
            let f = l[[i, k]] / l[[k, k]];
            for j in k..n {
                l[[i, j]] -= f * l[[k, j]];
            }
        }
    }
    Ok(())
}

fn solves_continuous([a, b, q, r]: &Problem, x: &Array2<f64>) -> Result<(), String> {
    let n = a.nrows();
    let gain = eliminate(r, &b.t().dot(x));
    let (one, two) = (a.t().dot(x), x.dot(b).dot(&gain));
    let residual = &one + &one.t() - &two + q;
    // R is larger than I here, and rounding errors follow the absolute values of the terms
    let weighted = x.mapv(f64::abs).dot(&b.mapv(f64::abs));
    let size = largest(&one) + largest(&weighted.dot(&weighted.t())) + largest(q);
    is_solution(x, &residual, size)?;
    let (closed, eye) = (a - &b.dot(&gain), Array2::<f64>::eye(n));
    // the Cayley transform maps the left half plane to the unit disk
    match powers_vanish(&eliminate(&(&eye - &closed), &(&eye + &closed))) {
        true => Ok(()),
        false => Err("A - B K is not stable".to_string()),
    }
}

fn solves_discrete([a, b, q, r]: &Problem, x: &Array2<f64>) -> Result<(), String> {
    let gain = eliminate(&(r + &b.t().dot(x).dot(b)), &b.t().dot(x).dot(a));
    let (one, two) = (a.t().dot(x).dot(a), a.t().dot(x).dot(b).dot(&gain));
    let residual = &one - &two + q - x;
    is_solution(x, &residual, largest(&one) + largest(&two) + largest(q))?;
    match powers_vanish(&(a - &b.dot(&gain))) {
        true => Ok(()),
        false => Err("A - B K is not stable".to_string()),
    }
}

/// The definition of the solution, without a reference program: 1 to 6 states, 1 to 3 inputs
#[test]
fn stabilizing_solutions_of_random_problems() {
    let mut faults = Vec::new();
    for n in 1..=6 {
        for inputs in 1..=3.min(n) {
            for seed in 0..6 {
                // half of the problems have a cost matrix of low rank
                let problem =
                    random_problem(n, inputs, 10 * seed, if seed % 2 == 0 { n } else { 1 });
                let [a, b, q, r] = &problem;
                let mut check =
                    |solvers: &[(&'static str, Solver)],
                     judge: fn(&Problem, &Array2<f64>) -> Result<(), String>| {
                        for (name, solve) in solvers {
                            let result = solve(&a.view(), &b.view(), &q.view(), &r.view())
                                .map_err(|e| e.to_string().chars().take(90).collect())
                                .and_then(|x| judge(&problem, &x));
                            if let Err(e) = result {
                                faults.push(format!(
                                    "{name}, {n} states, {inputs} inputs, seed {seed}: {e}"
                                ));
                            }
                        }
                    };
                check(&CONTINUOUS, solves_continuous);
                check(&DISCRETE, solves_discrete);
            }
        }
    }
    assert!(
        faults.is_empty(),
        "{} faults\n{}",
        faults.len(),
        faults.join("\n")
    );
}

/// 40 states: the cost must not grow with the sixth power of the size
#[test]
fn many_states() {
    let mut problem = random_problem(40, 3, 7, 40);
    // some eigenvalues outside of the unit circle, but not so far that X exceeds 1e16
    problem[0] *= 0.2;
    let [a, b, q, r] = &problem;
    let (a, b, q, r) = (a.view(), b.view(), q.view(), r.view());
    let x = matrix_equations::solve_continuous_riccati(&a, &b, &q, &r).expect("continuous");
    solves_continuous(&problem, &x).unwrap_or_else(|e| panic!("{e}"));
    let x = matrix_equations::solve_discrete_riccati(&a, &b, &q, &r).expect("discrete");
    solves_discrete(&problem, &x).unwrap_or_else(|e| panic!("{e}"));
}

#[test]
fn double_integrator() {
    let problem = [
        array![[0.0, 1.0], [0.0, 0.0]],
        array![[0.0], [1.0]],
        Array2::eye(2),
        Array2::eye(1),
    ];
    let root = 3.0f64.sqrt();
    // A - B K has the eigenvalues (-sqrt(3) +- i) / 2
    each(
        &CONTINUOUS,
        &problem,
        near(&array![[root, 1.0], [1.0, root]], 1e-14),
    );
}

#[test]
fn three_states_and_two_inputs() {
    let expected = array![
        [3.105254442707941, 0.4811116830227027, -0.25926403575391277],
        [0.4811116830227027, 2.345363723812789, 0.19671127373885533],
        [
            -0.25926403575391277,
            0.19671127373885533,
            0.6633381705163991
        ]
    ];
    each(&CONTINUOUS, &three_states(1.0), near(&expected, 1e-13));
    // The same system with other units of time and cost
    let [a, b, q, r] = three_states(1.0);
    let problem = [a * 1e-6, b * 1e-6, q * 1e-9, r * 1e-9];
    each(&CONTINUOUS, &problem, near(&(expected * 1e-3), 1e-13));
}

#[test]
fn unstable_discrete_system() {
    let expected = array![
        [20.226779898958604, -8.502353586095904, -22.6281935207569],
        [-8.502353586095904, 14.883744619039149, 15.304126420473628],
        [-22.6281935207569, 15.304126420473628, 38.599958873937254]
    ];
    each(&DISCRETE, &three_states(1.0), near(&expected, 1e-13));
}

#[test]
fn stable_discrete_system() {
    let expected = array![
        [1.782371641799693, -0.05402285458799518, -0.6311595808662889],
        [
            -0.05402285458799518,
            2.3746259717364255,
            0.14592452821772806
        ],
        [-0.6311595808662889, 0.14592452821772806, 3.9358425704080457]
    ];
    each(&DISCRETE, &three_states(0.3), near(&expected, 1e-13));
}

/// No answer where no control stabilizes the system, even if a matrix satisfies the equation
#[test]
fn a_mode_that_cannot_be_controlled() {
    let refused = |x: LinalgResult<Array2<f64>>| match x {
        Err(LinalgError::ComputationError(_) | LinalgError::SingularMatrixError(_)) => Ok(()),
        other => Err(format!("{other:?}")),
    };
    let b = array![[0.0], [1.0]];
    for q in [Array2::eye(2), array![[0.0, 0.0], [0.0, 1.0]]] {
        let a = array![[1.0, 0.0], [0.0, -1.0]];
        each(
            &CONTINUOUS,
            &[a, b.clone(), q.clone(), Array2::eye(1)],
            refused,
        );
        let a = array![[2.0, 0.0], [0.0, 0.5]];
        each(&DISCRETE, &[a, b.clone(), q, Array2::eye(1)], refused);
    }
}

/// Without state costs X = 0 satisfies the equations, but only the other solution stabilizes
#[test]
fn unstable_system_without_state_cost() {
    let problem = [array![[2.0]], array![[1.0]], array![[0.0]], array![[1.0]]];
    each(&CONTINUOUS, &problem, near(&array![[4.0]], 1e-14));
    each(&DISCRETE, &problem, near(&array![[3.0]], 1e-14));
}

#[test]
fn single_precision() {
    let single = |m: &Array2<f64>| m.mapv(|v| v as f32);
    let [a, b, q, r] = three_states(1.0);
    let x = solve_continuous_riccati(
        &single(&a).view(),
        &single(&b).view(),
        &single(&q).view(),
        &single(&r).view(),
    )
    .expect("single precision");
    let reference =
        solve_continuous_riccati(&a.view(), &b.view(), &q.view(), &r.view()).expect("double");
    for (value, expected) in x.iter().zip(&reference) {
        assert!((f64::from(*value) - expected).abs() < 1e-5, "{x}");
    }
}
