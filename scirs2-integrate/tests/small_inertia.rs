//! The inertia of a small body in kg m^2 is no singular matrix.

use scirs2_core::ndarray::{array, Array2};
use scirs2_integrate::geometric::{LieGroupMethod, SO3Integrator, SO3};

#[test]
fn motion_does_not_depend_on_the_unit_of_mass() {
    let inertia = array![[2.0, 0.1, 0.0], [0.1, 3.0, 0.2], [0.0, 0.2, 4.0]];
    let run = |unit: f64| {
        SO3Integrator::new(1e-3, LieGroupMethod::LieEuler)
            .integrate_rigid_body(
                &SO3 {
                    matrix: Array2::eye(3),
                },
                &array![1.0, -0.5, 0.3],
                &(&inertia * unit),
                &(array![0.1, 0.2, -0.3] * unit),
                200,
            )
            .unwrap_or_else(|e| panic!("{unit}: {e}"))
            .last()
            .map(|(_, omega)| omega.clone())
            .expect("a state")
    };
    let expected = run(1.0);
    for unit in [1e-12, 1e-6, 1e9] {
        for (x, y) in run(unit).iter().zip(&expected) {
            assert!((x - y).abs() < 1e-13, "{unit}: {x} {y}");
        }
    }
}
