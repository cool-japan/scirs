//! The method of lines, the implicit methods and ADI against exact solutions

use scirs2_core::ndarray::Array2;
use scirs2_integrate::ode::ODEMethod;
use scirs2_integrate::pde::implicit::{BackwardEuler1D, CrankNicolson1D, ImplicitOptions, ADI2D};
use scirs2_integrate::pde::method_of_lines::{
    MOLOptions, MOLParabolicSolver1D, MOLParabolicSolver2D, MOLParabolicSolver3D, MOLWaveEquation1D,
};
use scirs2_integrate::pde::{BoundaryCondition, BoundaryConditionType, BoundaryLocation, Domain};
use std::f64::consts::PI;

/// A function with `X'' = -k² X` on [0, 1] whose boundary conditions are homogeneous
#[derive(Clone, Copy, Debug)]
struct Shape {
    k: f64,
    phase: f64,
    /// Coefficients `[a, b]` of `a X + b X' = 0` at both ends, if not periodic
    ends: Option<[[f64; 2]; 2]>,
}

fn shapes() -> [Shape; 4] {
    let (sine, cosine) = 1f64.sin_cos();
    [
        // Dirichlet and Neumann
        Shape {
            k: PI / 2.0,
            phase: 0.0,
            ends: Some([[1.0, 0.0], [0.0, 1.0]]),
        },
        // Robin and Dirichlet: sin(1 - x)
        Shape {
            k: 1.0,
            phase: PI - 1.0,
            ends: Some([[cosine, sine], [1.0, 0.0]]),
        },
        // Neumann and Robin: cos x
        Shape {
            k: 1.0,
            phase: PI / 2.0,
            ends: Some([[0.0, 1.0], [sine, cosine]]),
        },
        Shape {
            k: 2.0 * PI,
            phase: 0.3,
            ends: None,
        },
    ]
}

impl Shape {
    fn at(&self, x: f64) -> [f64; 2] {
        let (sine, cosine) = (self.k * x + self.phase).sin_cos();
        [sine, self.k * cosine]
    }

    /// Conditions for `1 + X(x) ...`
    fn conditions(&self, dimension: usize) -> Vec<BoundaryCondition<f64>> {
        [BoundaryLocation::Lower, BoundaryLocation::Upper]
            .into_iter()
            .enumerate()
            .map(|(k, location)| {
                let (bc_type, value, coefficients) = match self.ends.map(|ends| ends[k]) {
                    None => (BoundaryConditionType::Periodic, 0.0, None),
                    Some([_, 0.0]) => (BoundaryConditionType::Dirichlet, 1.0, None),
                    Some([0.0, _]) => (BoundaryConditionType::Neumann, 0.0, None),
                    Some([a, b]) => (BoundaryConditionType::Robin, 0.0, Some([a, b, a])),
                };
                BoundaryCondition {
                    bc_type,
                    location,
                    dimension,
                    value,
                    coefficients,
                }
            })
            .collect()
    }
}

/// `U = 1 + X(x) Y(y) Z(z) exp(-t)`, which solves the equation with the diffusion `1 + k u²/4` and
/// the speed `k + 1 + u/2` along axis k, and the reaction `u (1 - u)` besides a source
#[derive(Clone)]
struct Problem {
    shapes: Vec<Shape>,
}

fn diffusion(axis: usize, u: f64) -> f64 {
    1.0 + axis as f64 * u * u / 4.0 + 0.1 * u * u
}

fn speed(axis: usize, u: f64) -> f64 {
    axis as f64 + 1.0 + u / 2.0
}

/// Number of grid points along axis k, a different one for each
fn points(n: usize, k: usize) -> usize {
    n + k * (n / 6) + 1
}

impl Problem {
    fn exact(&self, point: &[f64], t: f64) -> f64 {
        let product: f64 = self
            .shapes
            .iter()
            .zip(point)
            .map(|(s, x)| s.at(*x)[0])
            .product();
        1.0 + product * (-t).exp()
    }

    fn source(&self, point: &[f64], t: f64, u: f64) -> f64 {
        let exact = self.exact(point, t);
        let mut sum = -(exact - 1.0) - exact * (1.0 - exact) + u * (1.0 - u);
        for (axis, shape) in self.shapes.iter().enumerate() {
            let others: f64 = (0..self.shapes.len())
                .filter(|k| *k != axis)
                .map(|k| self.shapes[k].at(point[k])[0])
                .product();
            sum += speed(axis, exact) * shape.at(point[axis])[1] * others * (-t).exp()
                + diffusion(axis, exact) * shape.k.powi(2) * (exact - 1.0);
        }
        sum
    }

    fn conditions(&self) -> Vec<BoundaryCondition<f64>> {
        let shapes = self.shapes.iter().enumerate();
        shapes.flat_map(|(k, s)| s.conditions(k)).collect()
    }

    fn domain(&self, n: usize) -> Domain {
        let d = self.shapes.len();
        Domain::new(vec![0.0..1.0; d], (0..d).map(|k| points(n, k)).collect()).expect("a domain")
    }

    /// Mean error of values whose first index varies fastest
    fn error(&self, n: usize, t: f64, values: impl Iterator<Item = f64>) -> f64 {
        let (mut sum, mut count) = (0.0, 0);
        for (flat, value) in values.enumerate() {
            let mut rest = flat;
            let point: Vec<f64> = (0..self.shapes.len())
                .map(|k| {
                    let number = points(n, k);
                    let i = rest % number;
                    rest /= number;
                    i as f64 / (number - 1) as f64
                })
                .collect();
            sum += (value - self.exact(&point, t)).abs();
            count += 1;
        }
        let expected: usize = (0..self.shapes.len()).map(|k| points(n, k)).product();
        assert_eq!(count, expected);
        sum / count as f64
    }
}

fn lines_options() -> Option<MOLOptions> {
    Some(MOLOptions {
        ode_method: ODEMethod::Radau,
        atol: 1e-8,
        rtol: 1e-8,
        max_steps: None,
        verbose: false,
    })
}

fn implicit_options(dt: f64) -> Option<ImplicitOptions> {
    Some(ImplicitOptions {
        dt: Some(dt),
        ..Default::default()
    })
}

const END: f64 = 0.4;

fn check_order(name: &str, errors: &[f64], ratio: f64, bound: f64) {
    assert!(errors[1] < bound, "{name}: {errors:?}");
    assert!(errors[0] / errors[1] > ratio, "{name}: {errors:?}");
}

#[test]
fn one_dimension_has_the_order_of_the_method() {
    for shape in shapes() {
        let p = Problem {
            shapes: vec![shape],
        };
        let (a, b) = (p.clone(), p.clone());
        let initial = move |x| a.exact(&[x], 0.0);
        let source = move |x, t, u| b.source(&[x], t, u);
        let of_u = |u: &Array2<f64>| u.iter().copied().collect::<Vec<_>>();
        macro_rules! solve {
            ($solver:ident, $n:expr, $options:expr) => {
                $solver::new(
                    p.domain($n),
                    [0.0, END],
                    |_, _, u| diffusion(0, u),
                    initial.clone(),
                    p.conditions(),
                    $options,
                )
                .expect("a solver")
                .with_advection(|_, _, u| speed(0, u))
                .with_reaction(source.clone())
                .solve()
                .expect("a solution")
            };
        }
        let lines = [20, 40].map(|n| {
            let found = solve!(MOLParabolicSolver1D, n, lines_options());
            assert_eq!(found.t.last(), Some(&END));
            p.error(
                n,
                END,
                found.u[0]
                    .rows()
                    .into_iter()
                    .next_back()
                    .expect("rows")
                    .iter()
                    .copied(),
            )
        });
        check_order(&format!("lines {shape:?}"), &lines, 3.6, 2e-3);
        let crank_nicolson = [20, 40].map(|n| {
            let found = solve!(CrankNicolson1D, n, implicit_options(1.0 / n as f64));
            p.error(n, END, of_u(&found.u[found.u.len() - 1]).into_iter())
        });
        check_order(&format!("CN {shape:?}"), &crank_nicolson, 3.6, 2e-3);
        let euler = [20, 40].map(|n| {
            let dt = 4.0 / (n * n) as f64;
            let found = solve!(BackwardEuler1D, n, implicit_options(dt));
            p.error(n, END, of_u(&found.u[found.u.len() - 1]).into_iter())
        });
        check_order(&format!("Euler {shape:?}"), &euler, 3.6, 3e-3);
    }
}

#[test]
fn two_dimensions_have_the_order_two() {
    let all = shapes();
    for k in 0..4 {
        let p = Problem {
            shapes: vec![all[k], all[(k + 1) % 4]],
        };
        let (a, b) = (p.clone(), p.clone());
        let initial = move |x, y| a.exact(&[x, y], 0.0);
        let source = move |x, y, t, u| b.source(&[x, y], t, u);
        macro_rules! solve {
            ($solver:ident, $n:expr, $options:expr) => {
                $solver::new(
                    p.domain($n),
                    [0.0, END],
                    |_, _, _, u| diffusion(0, u),
                    |_, _, _, u| diffusion(1, u),
                    initial.clone(),
                    p.conditions(),
                    $options,
                )
                .expect("a solver")
                .with_advection(|_, _, _, u| speed(0, u), |_, _, _, u| speed(1, u))
                .with_reaction(source.clone())
                .solve()
                .expect("a solution")
            };
        }
        let adi = [12, 24].map(|n| {
            let found = solve!(ADI2D, n, implicit_options(0.5 / n as f64));
            let u = &found.u[found.u.len() - 1];
            let values = (0..points(n, 1)).flat_map(|j| (0..n + 1).map(move |i| u[[i, j, 0]]));
            p.error(n, END, values)
        });
        check_order(&format!("ADI {k}"), &adi, 3.4, 1e-2);
        let lines = [12, 24].map(|n| {
            let explicit = MOLOptions {
                ode_method: ODEMethod::RK45,
                ..lines_options().expect("options")
            };
            let found = solve!(MOLParabolicSolver2D, n, Some(explicit));
            let last = found.t.len() - 1;
            let values = found.u.index_axis(scirs2_core::ndarray::Axis(0), last);
            p.error(n, END, values.iter().copied())
        });
        check_order(&format!("lines {k}"), &lines, 3.4, 1e-2);
    }
}

#[test]
fn three_dimensions_have_the_order_two() {
    let all = shapes();
    for k in 0..4 {
        let p = Problem {
            shapes: vec![all[k], all[(k + 1) % 4], all[(k + 2) % 4]],
        };
        let errors = [6, 12].map(|n| {
            let (a, b) = (p.clone(), p.clone());
            let options = MOLOptions {
                ode_method: ODEMethod::RK45,
                atol: 1e-5,
                rtol: 1e-5,
                max_steps: None,
                verbose: false,
            };
            let found = MOLParabolicSolver3D::new(
                p.domain(n),
                [0.0, 0.1],
                |_, _, _, _, u| diffusion(0, u),
                |_, _, _, _, u| diffusion(1, u),
                |_, _, _, _, u| diffusion(2, u),
                move |x, y, z| a.exact(&[x, y, z], 0.0),
                p.conditions(),
                Some(options),
            )
            .expect("a solver")
            .with_advection(
                |_, _, _, _, u| speed(0, u),
                |_, _, _, _, u| speed(1, u),
                |_, _, _, _, u| speed(2, u),
            )
            .with_reaction(move |x, y, z, t, u| b.source(&[x, y, z], t, u))
            .solve()
            .expect("a solution");
            let last = found.t.len() - 1;
            let values = found.u.index_axis(scirs2_core::ndarray::Axis(0), last);
            p.error(n, 0.1, values.iter().copied())
        });
        check_order(&format!("lines {k}"), &errors, 3.2, 2e-2);
    }
}

/// `1 + X(x) cos(k t)` solves `∂²u/∂t² = ∂²u/∂x²`.
#[test]
fn standing_waves() {
    for shape in shapes() {
        let p = Problem {
            shapes: vec![shape],
        };
        let errors = [20, 40].map(|n| {
            let found = MOLWaveEquation1D::new(
                p.domain(n),
                [0.0, 1.3],
                |_, _, _| 1.0,
                move |x| 1.0 + shape.at(x)[0],
                |_| 0.0,
                p.conditions(),
                lines_options(),
            )
            .expect("a solver")
            .solve()
            .expect("a solution");
            let last = found.t.len() - 1;
            (0..=n)
                .map(|i| {
                    let value = shape.at(i as f64 / n as f64)[0];
                    let (sine, cosine) = (shape.k * 1.3).sin_cos();
                    (found.u[[last, i]] - 1.0 - value * cosine).abs()
                        + (found.u_t[[last, i]] + shape.k * value * sine).abs()
                })
                .sum::<f64>()
                / (n + 1) as f64
        });
        check_order(&format!("{shape:?}"), &errors, 3.5, 3e-2);
    }
}

/// A Gaussian pulse moves toward larger x with the speed 1 and widens.
#[test]
fn a_pulse_moves_with_the_advection() {
    let d = 0.005;
    let pulse = move |x: f64, t: f64| {
        let width = 0.02 + 4.0 * d * t;
        (0.02 / width).sqrt() * (-(x - 1.0 - t).powi(2) / width).exp()
    };
    let conditions: Vec<_> = [BoundaryLocation::Lower, BoundaryLocation::Upper]
        .into_iter()
        .map(|location| BoundaryCondition {
            bc_type: BoundaryConditionType::Dirichlet,
            location,
            dimension: 0,
            value: 0.0,
            coefficients: None,
        })
        .collect();
    let domain = Domain::new(vec![0.0..4.0], vec![401]).expect("a domain");
    macro_rules! solve {
        ($solver:ident, $options:expr) => {
            $solver::new(
                domain.clone(),
                [0.0, 1.5],
                move |_, _, _| d,
                move |x| pulse(x, 0.0),
                conditions.clone(),
                $options,
            )
            .expect("a solver")
            .with_advection(|_, _, _| 1.0)
            .solve()
            .expect("a solution")
        };
    }
    let explicit = MOLOptions {
        ode_method: ODEMethod::RK45,
        ..lines_options().expect("options")
    };
    let lines = solve!(MOLParabolicSolver1D, Some(explicit));
    let crank_nicolson = solve!(CrankNicolson1D, implicit_options(0.005));
    let euler = solve!(BackwardEuler1D, implicit_options(0.0005));
    for (name, last, bound) in [
        (
            "lines",
            lines.u[0]
                .rows()
                .into_iter()
                .next_back()
                .expect("rows")
                .to_vec(),
            2e-3,
        ),
        ("CN", crank_nicolson.u[300].iter().copied().collect(), 2e-3),
        ("Euler", euler.u[3000].iter().copied().collect(), 1.5e-2),
    ] {
        let errors = last
            .iter()
            .enumerate()
            .map(|(i, u)| (u - pulse(0.01 * i as f64, 1.5)).abs());
        let error = errors.sum::<f64>() / last.len() as f64;
        assert!(error < bound, "{name}: {error:e}");
    }
}

/// exp(-2π² t) sin πx sin πy at the centre
#[test]
fn adi_diffuses_as_fast_as_asked_for() {
    let conditions = [0, 1]
        .into_iter()
        .flat_map(|dimension| {
            [BoundaryLocation::Lower, BoundaryLocation::Upper].map(|location| BoundaryCondition {
                bc_type: BoundaryConditionType::Dirichlet,
                location,
                dimension,
                value: 0.0,
                coefficients: None,
            })
        })
        .collect();
    let found = ADI2D::new(
        Domain::new(vec![0.0..1.0; 2], vec![41; 2]).expect("a domain"),
        [0.0, 0.5],
        |_, _, _, _| 1.0,
        |_, _, _, _| 1.0,
        |x, y| (PI * x).sin() * (PI * y).sin(),
        conditions,
        implicit_options(0.005),
    )
    .expect("a solver")
    .solve()
    .expect("a solution");
    let centre = found.u[found.u.len() - 1][[20, 20, 0]];
    let exact = (-PI * PI).exp();
    assert!((centre / exact - 1.0).abs() < 0.01, "{centre:e} {exact:e}");
}

#[test]
fn saved_times_belong_to_the_saved_values_and_end_at_the_end() {
    let shape = shapes()[0];
    let p = Problem {
        shapes: vec![shape],
    };
    let options = ImplicitOptions {
        dt: Some(0.1),
        save_every: Some(3),
        ..Default::default()
    };
    let a = p.clone();
    let found = CrankNicolson1D::new(
        p.domain(10),
        [0.0, 0.75],
        |_, _, _| 1.0,
        move |x| a.exact(&[x], 0.0),
        p.conditions(),
        Some(options),
    )
    .expect("a solver")
    .solve()
    .expect("a solution");
    let expected = [0.0, 3.0, 6.0, 8.0].map(|k| k * 0.75 / 8.0);
    assert_eq!(found.num_steps, 8);
    assert_eq!(found.t.to_vec(), expected);
    assert_eq!(found.u.len(), 4);
}
