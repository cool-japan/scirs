//! Boundary value problems against exact solutions

use scirs2_core::ndarray::{array, Array1, ArrayView1};
use scirs2_integrate::bvp::{solve_bvp, solve_bvp_auto, BVPOptions, BVPResult};
use scirs2_integrate::bvp_extended::{
    solve_bvp_extended, solve_multipoint_bvp, BoundaryConditionType, ExtendedBoundaryConditions,
    MultipointBVP,
};
use std::f64::consts::PI;

fn strict(fixed_mesh: bool) -> Option<BVPOptions<f64>> {
    Some(BVPOptions {
        tol: 1e-9,
        fixed_mesh,
        ..Default::default()
    })
}

fn check(name: &str, found: &BVPResult<f64>, exact: impl Fn(f64) -> Vec<f64>, bound: f64) {
    assert!(found.success, "{name}: {:?}", found.message);
    for (x, y) in found.x.iter().zip(&found.y) {
        let exact = exact(*x);
        assert_eq!(exact.len(), y.len());
        let error: f64 = exact.iter().zip(y).map(|(a, b)| (a - b).abs()).sum();
        assert!(error < bound, "{name}: {error:e} at {x}");
    }
}

/// u'' = -20 with u' + u/2 = 10 and u/2 - u' = 10: u = 10 x (1 - x)
#[test]
fn heat_conduction_with_convection_at_both_ends() {
    let conditions =
        ExtendedBoundaryConditions::robin(vec![(0.5, 1.0, 10.0)], vec![(0.5, -1.0, 10.0)]);
    let fun = |_: f64, y: ArrayView1<f64>| array![y[1], -20.0];
    let found = solve_bvp_extended(fun, [0.0, 1.0], conditions, 21, strict(true)).expect("solved");
    assert_eq!(found.x.len(), 21);
    check(
        "heat",
        &found,
        |x| vec![10.0 * x * (1.0 - x), 10.0 - 20.0 * x],
        1e-10,
    );
}

/// u'' = 4 u with u = exp(2x) for Robin conditions in all directions
#[test]
fn robin_conditions_on_a_grid() {
    let exact = |x: f64| vec![(2.0 * x).exp(), 2.0 * (2.0 * x).exp()];
    for left in 0..8 {
        for right in 0..8 {
            let condition = |angle: i32, x: f64| {
                let (b, a) = (f64::from(angle) * PI / 8.0 + 0.1).sin_cos();
                let y = exact(x);
                (a, b, a * y[0] + b * y[1])
            };
            let conditions = ExtendedBoundaryConditions::robin(
                vec![condition(left, -0.5)],
                vec![condition(right, 1.0)],
            );
            let fun = |_: f64, y: ArrayView1<f64>| array![y[1], 4.0 * y[0]];
            let found = solve_bvp_extended(fun, [-0.5, 1.0], conditions, 11, strict(false))
                .expect("solved");
            check(&format!("{left}, {right}"), &found, exact, 1e-6);
        }
    }
}

/// Bratu's problem u'' + exp(u) = 0, lower branch
#[test]
fn nonlinear_equation() {
    let theta = (0..200).fold(1.5, |t: f64, _| 2f64.sqrt() * (t / 4.0).cosh());
    let exact = |x: f64| {
        let z = (x - 0.5) * theta / 2.0;
        vec![
            -2.0 * (z.cosh() / (theta / 4.0).cosh()).ln(),
            -theta * z.tanh(),
        ]
    };
    let conditions = ExtendedBoundaryConditions::dirichlet(vec![0.0], vec![0.0]);
    let fun = |_: f64, y: ArrayView1<f64>| array![y[1], -y[0].exp()];
    let found = solve_bvp_extended(fun, [0.0, 1.0], conditions, 5, strict(false)).expect("solved");
    check("Bratu", &found, exact, 1e-8);
}

/// 1e-4 u'' = u from 1 to 0: the mesh has to follow the boundary layer.
#[test]
fn boundary_layer() {
    let exact = |x: f64| {
        let decay = (-100.0 * x).exp();
        vec![decay, -100.0 * decay]
    };
    let fun = |_: f64, y: ArrayView1<f64>| array![y[1], 1e4 * y[0]];
    let bc = |a: ArrayView1<f64>, b: ArrayView1<f64>| array![a[0] - 1.0, b[0]];
    let mesh: Vec<f64> = (0..11).map(|i| f64::from(i) / 10.0).collect();
    let options = BVPOptions {
        tol: 1e-6,
        ..Default::default()
    };
    let guess = vec![Array1::zeros(2); 11];
    let found = solve_bvp(fun, bc, Some(mesh), guess, Some(options)).expect("solved");
    check("layer", &found, exact, 1e-4);
    assert!(found.residual_norm <= 1e-6);
}

/// u'''' = q, clamped on the left and simply supported on the right
#[test]
fn beam_with_two_conditions_on_each_side() {
    use BoundaryConditionType::{Dirichlet, Neumann};
    let (q, l) = (0.1, 2.0);
    let conditions = ExtendedBoundaryConditions::mixed(
        vec![Dirichlet { value: 0.0 }, Dirichlet { value: 0.0 }],
        vec![Dirichlet { value: 0.0 }, Neumann { value: 0.0 }],
    );
    let fun = |_: f64, y: ArrayView1<f64>| array![y[1], y[2], y[3], q];
    let found = solve_bvp_extended(fun, [0.0, l], conditions, 31, strict(true)).expect("solved");
    let exact = |x: f64| {
        vec![
            q / 48.0 * (3.0 * l * l * x * x - 5.0 * l * x.powi(3) + 2.0 * x.powi(4)),
            q / 48.0 * (6.0 * l * l * x - 15.0 * l * x * x + 8.0 * x.powi(3)),
            q / 48.0 * (6.0 * l * l - 30.0 * l * x + 24.0 * x * x),
            q / 48.0 * (48.0 * x - 30.0 * l),
        ]
    };
    check("beam", &found, exact, 1e-10);
}

#[test]
fn periodic_solution() {
    use BoundaryConditionType::Periodic;
    let fun = |x: f64, y: ArrayView1<f64>| array![y[1], -y[0] + (2.0 * PI * x).sin()];
    let factor = 1.0 / (1.0 - 4.0 * PI * PI);
    let exact = |x: f64| {
        let (sine, cosine) = (2.0 * PI * x).sin_cos();
        vec![factor * sine, 2.0 * PI * factor * cosine]
    };
    for conditions in [
        ExtendedBoundaryConditions::periodic(2),
        ExtendedBoundaryConditions::mixed(vec![Periodic], vec![Periodic]),
    ] {
        let found =
            solve_bvp_extended(fun, [0.0, 1.0], conditions, 21, strict(false)).expect("solved");
        check("periodic", &found, exact, 1e-8);
    }
}

/// u''' = -u' with the values of sin x at three points
#[test]
fn condition_at_an_interior_point() {
    use BoundaryConditionType::Dirichlet;
    let fun = |_: f64, y: ArrayView1<f64>| array![y[1], y[2], -y[1]];
    let at = |x: f64| vec![Dirichlet { value: x.sin() }];
    for inner in [0.1, 0.3, 0.77] {
        let conditions = ExtendedBoundaryConditions::mixed(at(0.0), at(1.0));
        let mut points = MultipointBVP::new();
        points.add_interior_point(inner, at(inner));
        let found = solve_multipoint_bvp(fun, [0.0, 1.0], conditions, points, 20, strict(false))
            .expect("solved");
        assert!(found.x.contains(&inner));
        check(
            "interior",
            &found,
            |x| vec![x.sin(), x.cos(), -x.sin()],
            1e-7,
        );
    }
}

#[test]
fn automatic_conditions() {
    let fun = |_: f64, y: ArrayView1<f64>| array![y[1], y[0]];
    let exact = |x: f64| vec![x.cosh(), x.sinh()];
    let values = [array![1.0, 0.0], Array1::from_vec(exact(2.0))];
    for kind in ["dirichlet", "neumann", "mixed"] {
        let found =
            solve_bvp_auto(fun, [0.0, 2.0], kind, &values, 8, strict(false)).expect("solved");
        check(kind, &found, exact, 1e-7);
    }
    assert!(solve_bvp_auto(fun, [0.0, 2.0], "other", &values, 8, None).is_err());
}

#[test]
fn problems_without_a_unique_solution_are_errors() {
    let fun = |_: f64, y: ArrayView1<f64>| array![y[1], 0.0];
    let neumann = ExtendedBoundaryConditions::neumann(vec![1.0], vec![1.0]);
    assert!(solve_bvp_extended(fun, [0.0, 1.0], neumann, 11, None).is_err());
    let too_many = ExtendedBoundaryConditions::dirichlet(vec![1.0, 0.0], vec![1.0, 0.0]);
    assert!(solve_bvp_extended(fun, [0.0, 1.0], too_many, 11, None).is_err());
}
