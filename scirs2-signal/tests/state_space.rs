//! Gramians, balancing, reduction and decomposition of state-space systems against their definitions

use scirs2_core::ndarray::{s, Array2};
use scirs2_core::numeric::Complex64;
use scirs2_signal::lti::analysis::{
    analyze_control_observability, analyze_controllability, complete_kalman_decomposition,
    compute_lyapunov_gramians, matrix_condition_number,
};
use scirs2_signal::lti::{LtiSystem, StateSpace};
use scirs2_signal::state_space_ops::{
    balanced_realization, balanced_truncation, compute_gramians, hankel_norm_reduction,
    minimal_realization, ss_to_tf, ReducedModel,
};

type Matrix = Array2<f64>;

fn largest(m: &Matrix) -> f64 {
    m.iter().fold(0.0, |s, v| s.max(v.abs()))
}

fn matrix(rows: usize, columns: usize, seed: usize) -> Matrix {
    Array2::from_shape_fn((rows, columns), |(i, j)| {
        let x = ((1 + i * 31 + j * 17 + seed * 101) as f64 * 12.9898).sin() * 43758.5453;
        2.0 * (x - x.floor()) - 1.0
    })
}

struct System {
    a: Matrix,
    b: Matrix,
    c: Matrix,
    d: Matrix,
    discrete: bool,
}

impl System {
    /// Not symmetric, stable, with complex poles
    fn random(n: usize, inputs: usize, outputs: usize, discrete: bool, seed: usize) -> Self {
        let m = matrix(n, n, seed);
        let a = match discrete {
            true => &m * (0.8 / (n as f64).sqrt()),
            false => &m - &m.t() * 0.8 - Matrix::eye(n) * (0.1 * n as f64 + 0.1),
        };
        Self {
            a,
            b: matrix(n, inputs, seed + 1),
            c: matrix(outputs, n, seed + 2),
            d: matrix(outputs, inputs, seed + 3),
            discrete,
        }
    }

    fn public(&self) -> StateSpace {
        let flat = |m: &Matrix| m.iter().copied().collect::<Vec<f64>>();
        StateSpace {
            a: flat(&self.a),
            b: flat(&self.b),
            c: flat(&self.c),
            d: flat(&self.d),
            n_states: self.a.nrows(),
            n_inputs: self.b.ncols(),
            n_outputs: self.c.nrows(),
            dt: self.discrete,
        }
    }

    fn reduced(model: &ReducedModel, discrete: bool) -> Self {
        Self {
            a: model.a.clone(),
            b: model.b.clone(),
            c: model.c.clone(),
            d: model.d.clone(),
            discrete,
        }
    }

    /// The difference of two systems
    fn minus(&self, other: &Self) -> Self {
        let (n, m) = (self.a.nrows(), other.a.nrows());
        let mut a = Matrix::zeros((n + m, n + m));
        a.slice_mut(s![..n, ..n]).assign(&self.a);
        a.slice_mut(s![n.., n..]).assign(&other.a);
        let mut b = Matrix::zeros((n + m, self.b.ncols()));
        b.slice_mut(s![..n, ..]).assign(&self.b);
        b.slice_mut(s![n.., ..]).assign(&other.b);
        let mut c = Matrix::zeros((self.c.nrows(), n + m));
        c.slice_mut(s![.., ..n]).assign(&self.c);
        c.slice_mut(s![.., n..]).assign(&other.c.mapv(|v| -v));
        Self {
            a,
            b,
            c,
            d: &self.d - &other.d,
            discrete: self.discrete,
        }
    }

    /// `C (z - A)^-1 B + D` by elimination
    fn transfer(&self, frequency: f64) -> Array2<Complex64> {
        let z = match self.discrete {
            true => Complex64::from_polar(1.0, frequency),
            false => Complex64::new(0.0, frequency),
        };
        let complex = |m: &Matrix| m.mapv(|x| Complex64::new(x, 0.0));
        let n = self.a.nrows();
        let mut left = complex(&self.a).mapv(|x| -x);
        let mut right = complex(&self.b);
        for i in 0..n {
            left[[i, i]] += z;
        }
        for k in 0..n {
            let p = (k..n)
                .max_by(|&i, &j| left[[i, k]].norm().total_cmp(&left[[j, k]].norm()))
                .expect("rows are left");
            for j in 0..n {
                left.swap([k, j], [p, j]);
            }
            for j in 0..right.ncols() {
                right.swap([k, j], [p, j]);
            }
            for i in (0..n).filter(|&i| i != k) {
                let f = left[[i, k]] / left[[k, k]];
                for j in 0..n {
                    let v = left[[k, j]];
                    left[[i, j]] -= f * v;
                }
                for j in 0..right.ncols() {
                    let v = right[[k, j]];
                    right[[i, j]] -= f * v;
                }
            }
        }
        let x = Array2::from_shape_fn(right.dim(), |(i, j)| right[[i, j]] / left[[i, i]]);
        complex(&self.c).dot(&x) + complex(&self.d)
    }

    fn gramian_residuals(&self, wc: &Matrix, wo: &Matrix) -> f64 {
        let (q, r) = (self.b.dot(&self.b.t()), self.c.t().dot(&self.c));
        let (one, two) = match self.discrete {
            true => (
                self.a.dot(wc).dot(&self.a.t()) - wc + q,
                self.a.t().dot(wo).dot(&self.a) - wo + r,
            ),
            false => (
                self.a.dot(wc) + wc.dot(&self.a.t()) + q,
                self.a.t().dot(wo) + wo.dot(&self.a) + r,
            ),
        };
        largest(&one).max(largest(&two))
    }
}

fn frequencies(discrete: bool) -> Vec<f64> {
    match discrete {
        true => (0..=60)
            .map(|i| i as f64 * std::f64::consts::PI / 60.0)
            .collect(),
        false => (0..=60)
            .map(|i| 10.0_f64.powf(i as f64 / 10.0 - 3.0))
            .collect(),
    }
}

/// 25 states take another way than 3 in 0.6.7
#[test]
fn gramians_satisfy_the_lyapunov_equations() {
    for discrete in [false, true] {
        for n in [1, 3, 6, 25] {
            let system = System::random(n, 2, 1, discrete, n);
            let g = compute_gramians(&system.public()).expect("stable");
            let (wc, wo) = (&g.controllability_gramian, &g.observability_gramian);
            let residual = system.gramian_residuals(wc, wo);
            assert!(
                residual < 1e-12,
                "{n} states, discrete {discrete}: {residual:e}"
            );

            let (wc2, wo2) = compute_lyapunov_gramians(&system.public()).expect("stable");
            let to = |rows: Vec<Vec<f64>>| Array2::from_shape_fn((n, n), |(i, j)| rows[i][j]);
            let residual = system.gramian_residuals(&to(wc2), &to(wo2));
            assert!(
                residual < 1e-12,
                "{n} states, discrete {discrete}: {residual:e}"
            );
        }
    }
    // a slow pole: 1 / (1 - 0.9999^2)
    let slow = StateSpace::new(vec![0.9999], vec![1.0], vec![1.0], vec![0.0], Some(true)).unwrap();
    let g = compute_gramians(&slow).expect("stable");
    let expected = 1.0 / (1.0 - 0.9999_f64 * 0.9999);
    assert!((g.controllability_gramian[[0, 0]] / expected - 1.0).abs() < 1e-11);
    // no Gramian without stability
    let unstable = StateSpace::new(vec![0.5], vec![1.0], vec![1.0], vec![0.0], None).unwrap();
    assert!(compute_gramians(&unstable).is_err());
    assert!(compute_lyapunov_gramians(&unstable).is_err());
}

#[test]
fn balanced_systems_have_equal_diagonal_gramians() {
    for discrete in [false, true] {
        let system = System::random(5, 2, 2, discrete, 4);
        let r = balanced_realization(&system.public()).expect("minimal");
        let sigma = Array2::from_diag(&r.hankel_singular_values);
        let balanced = System {
            a: r.a,
            b: r.b,
            c: r.c,
            d: r.d,
            discrete,
        };
        assert!(balanced.gramian_residuals(&sigma, &sigma) < 1e-12);
        for w in frequencies(discrete) {
            let error = balanced.transfer(w) - system.transfer(w);
            assert!(error.iter().all(|z| z.norm() < 1e-12), "at {w}");
        }
    }
}

/// Bounds of the error for balanced truncation and for the nearest system in the Hankel norm
#[test]
fn reduced_systems_keep_their_error_bounds() {
    for (inputs, outputs) in [(1, 1), (2, 2), (1, 3), (3, 2)] {
        for discrete in [false, true] {
            let n = 6;
            let system = System::random(n, inputs, outputs, discrete, 7 * inputs + outputs);
            let values = compute_gramians(&system.public())
                .unwrap()
                .hankel_singular_values;
            for order in 1..n {
                let what = format!("{inputs}x{outputs}, discrete {discrete}, order {order}");
                let truncated = balanced_truncation(&system.public(), order).expect("stable");
                let tail: f64 = values.iter().skip(order).sum();
                assert!((truncated.error_bound - 2.0 * tail).abs() < 1e-12, "{what}");
                let error = system.minus(&System::reduced(&truncated, discrete));
                for w in frequencies(discrete) {
                    let size: f64 = error.transfer(w).iter().map(|z| z.norm_sqr()).sum();
                    // at most sqrt(rank) times the largest singular value
                    let rank = inputs.min(outputs) as f64;
                    assert!(size.sqrt() <= rank.sqrt() * 2.0 * tail + 1e-12, "{what}");
                }

                let nearest = hankel_norm_reduction(&system.public(), order).expect("stable");
                assert_eq!((nearest.order, nearest.a.nrows()), (order, order), "{what}");
                // Both come from Gramians, which hold the squares of the values: their rounding
                // errors are relative to the largest square
                let squares = nearest.error_bound.powi(2) - values[order].powi(2);
                assert!(
                    squares.abs() < 1e-14 * values[0].powi(2),
                    "{what}: {} {values}",
                    nearest.error_bound
                );
                // The norm of the difference is exactly the first value that is left out. No system
                // of this order can do better.
                let error = system.minus(&System::reduced(&nearest, discrete));
                let distance = compute_gramians(&error.public())
                    .unwrap()
                    .hankel_singular_values[0];
                let expected = values[order];
                // Squares of the values are computed: small ones have fewer digits
                assert!(
                    (distance - expected).abs() < 3e-8 * values[0],
                    "{what}: {distance} {values}"
                );
            }
        }
    }
}

/// A system in coordinates in which its four parts are known, seen through a random transformation
fn hidden_parts(sizes: [usize; 4], unstable: f64) -> System {
    let n: usize = sizes.iter().sum();
    let ends: Vec<usize> = (0..=4).map(|k| sizes[..k].iter().sum()).collect();
    let part = |i: usize| (0..4).find(|k| i < ends[k + 1]).expect("a part");
    // parts: both, controllable only, observable only, neither
    let (reached, seen) = ([true, true, false, false], [true, false, true, false]);
    let mut a = matrix(n, n, 5) - Matrix::eye(n) * unstable;
    for i in 0..n {
        for j in 0..n {
            let (to, from) = (part(i), part(j));
            // no way from reached to unreached states, and from unseen to seen ones
            if (reached[from] && !reached[to]) || (!seen[from] && seen[to]) {
                a[[i, j]] = 0.0;
            }
        }
    }
    let (mut b, mut c) = (matrix(n, 2, 6), matrix(2, n, 7));
    for i in 0..n {
        if !reached[part(i)] {
            b.row_mut(i).fill(0.0);
        }
        if !seen[part(i)] {
            c.column_mut(i).fill(0.0);
        }
    }
    // a product of rotations has its transpose as inverse; a shear makes it general
    let mut t = Matrix::eye(n);
    for i in 0..n {
        for j in 0..i {
            let (sin, cos) = ((1.0 + i as f64 + 2.0 * j as f64) * 0.7).sin_cos();
            for k in 0..n {
                let (x, y) = (t[[k, i]], t[[k, j]]);
                t[[k, i]] = cos * x - sin * y;
                t[[k, j]] = sin * x + cos * y;
            }
        }
    }
    System {
        a: t.dot(&a).dot(&t.t()),
        b: t.dot(&b),
        c: c.dot(&t.t()),
        d: matrix(2, 2, 8),
        discrete: false,
    }
}

#[test]
fn kalman_decomposition_finds_the_four_parts() {
    for sizes in [
        [2, 1, 1, 1],
        [1, 0, 2, 0],
        [3, 2, 0, 0],
        [2, 0, 0, 2],
        [0, 1, 1, 1],
        [4, 0, 0, 0],
    ] {
        let system = hidden_parts(sizes, 0.0);
        let public = system.public();
        let k = complete_kalman_decomposition(&public).expect("decomposition");
        let found = [
            k.co_dimension,
            k.c_no_dimension,
            k.nc_o_dimension,
            k.nc_no_dimension,
        ];
        assert_eq!(found, sizes);
        let structure = analyze_control_observability(&public).unwrap();
        assert_eq!(
            structure.kalman_structure.co_dimension, sizes[0],
            "{sizes:?}"
        );
        assert_eq!(
            structure.controllability.controllability_rank,
            sizes[0] + sizes[1]
        );
        assert_eq!(
            structure.observability.observability_rank,
            sizes[0] + sizes[2]
        );

        // In the new coordinates the zeros of the canonical form appear: T Z = A T
        let n: usize = sizes.iter().sum();
        let t = Array2::from_shape_fn((n, n), |(i, j)| k.transformation_matrix[i][j]);
        let solve = |m: &Matrix| scirs2_linalg::solve_multiple(&t.view(), &m.view(), None).unwrap();
        let (a, b, c) = (solve(&system.a.dot(&t)), solve(&system.b), system.c.dot(&t));
        let ends: Vec<usize> = (0..=4).map(|k| sizes[..k].iter().sum()).collect();
        for (i, j) in (0..n).flat_map(|i| (0..n).map(move |j| (i, j))) {
            let reached = |i: usize| i < ends[2];
            let seen = |i: usize| i < ends[1] || (ends[2]..ends[3]).contains(&i);
            if (reached(j) && !reached(i)) || (!seen(j) && seen(i)) {
                assert!(
                    a[[i, j]].abs() < 1e-11,
                    "{sizes:?}: A[{i}, {j}] = {:e}",
                    a[[i, j]]
                );
            }
            if !reached(i) {
                assert!(
                    largest(&b.slice(s![i..=i, ..]).to_owned()) < 1e-11,
                    "{sizes:?}"
                );
            }
            if !seen(j) {
                assert!(
                    largest(&c.slice(s![.., j..=j]).to_owned()) < 1e-11,
                    "{sizes:?}"
                );
            }
        }
    }
}

/// More inputs than one: the rank of a wide matrix
#[test]
fn controllability_with_two_inputs() {
    let system = System::random(3, 2, 2, false, 1);
    assert!(
        analyze_controllability(&system.public())
            .expect("rank")
            .is_controllable
    );
    // the unit of B does not matter
    let small = System {
        b: &system.b * 1e-12,
        ..system
    };
    assert!(
        analyze_controllability(&small.public())
            .expect("rank")
            .is_controllable
    );
}

#[test]
fn minimal_realizations_have_the_same_transfer_function() {
    // stable, and with poles in the right half plane
    for shift in [6.0, 0.0] {
        let system = hidden_parts([2, 1, 1, 1], shift);
        assert_eq!(system.public().is_stable().unwrap(), shift > 0.0);
        let r = minimal_realization(&system.public(), 1e-8).expect("minimal");
        assert_eq!(
            (r.minimal_order, r.removed_states, r.original_order),
            (2, 3, 5)
        );
        let shape = |v: &[f64], rows: usize| {
            Array2::from_shape_vec((rows, v.len() / rows), v.to_vec()).unwrap()
        };
        let minimal = System {
            a: shape(&r.ss.a, 2),
            b: shape(&r.ss.b, 2),
            c: shape(&r.ss.c, 2),
            d: shape(&r.ss.d, 2),
            discrete: false,
        };
        for w in frequencies(false) {
            let error = minimal.transfer(w) - system.transfer(w);
            assert!(
                error.iter().all(|z| z.norm() < 1e-9),
                "shift {shift}, at {w}"
            );
        }
    }
}

#[test]
fn transfer_functions_of_state_space_systems() {
    for n in [1, 4, 10] {
        let system = System::random(n, 1, 1, false, n + 2);
        for tf in [
            ss_to_tf(&system.public()).unwrap(),
            system.public().to_tf().unwrap(),
        ] {
            for w in [0.0, 0.3, 1.0, 5.0] {
                let z = Complex64::new(0.0, w);
                let at = |c: &[f64]| c.iter().fold(Complex64::new(0.0, 0.0), |s, c| s * z + c);
                let (value, expected) = (at(&tf.num) / at(&tf.den), system.transfer(w)[[0, 0]]);
                assert!(
                    (value - expected).norm() < 1e-10 * expected.norm().max(1.0),
                    "{n}, {w}"
                );
            }
        }
    }
    // two inputs: no single transfer function
    assert!(System::random(2, 2, 1, false, 1).public().to_tf().is_err());
}

#[test]
fn condition_numbers() {
    let value = matrix_condition_number(&[vec![3.0, 0.0], vec![0.0, 1e-3]]).unwrap();
    assert!((value - 3000.0).abs() < 1e-9, "{value}");
}
