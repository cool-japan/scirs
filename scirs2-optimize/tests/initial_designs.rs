//! Initial designs of the Bayesian optimizers fill the space

use scirs2_core::ndarray::Array2;
use scirs2_optimize::bayesian::sampling::{generate_samples, SamplingConfig, SamplingStrategy};
use scirs2_optimize::global::{
    BayesianOptimizationOptions, BayesianOptimizer, InitialPointGenerator, Parameter, Space,
};

fn columns_are_stratified(points: &Array2<f64>) -> bool {
    let n = points.nrows();
    points.columns().into_iter().all(|column| {
        let mut hit = vec![false; n];
        for &x in column {
            hit[((x * n as f64) as usize).min(n - 1)] = true;
        }
        hit.iter().all(|&h| h)
    })
}

#[test]
fn sobol_samples_are_a_net() {
    for scramble in [false, true] {
        let config = SamplingConfig {
            scramble,
            seed: Some(7),
            ..Default::default()
        };
        let points = generate_samples(
            256,
            &[(0.0, 1.0); 30],
            SamplingStrategy::Sobol,
            Some(config),
        )
        .expect("points");
        assert!(columns_are_stratified(&points), "{scramble}");
        // The first two coordinates: each box of the volume 1/256 holds one point.
        for k in 0..=8 {
            let mut hit = vec![false; 256];
            for p in points.rows() {
                let (a, b) = (1_usize << k, 1_usize << (8 - k));
                hit[(p[0] * a as f64) as usize * b + (p[1] * b as f64) as usize] = true;
            }
            assert!(hit.iter().all(|&h| h), "{scramble} {k}");
        }
    }
}

#[test]
fn initial_points_of_the_optimizer() {
    for generator in [
        InitialPointGenerator::LatinHypercube,
        InitialPointGenerator::Sobol,
    ] {
        let mut space = Space::new();
        for name in ["a", "b", "c"] {
            space = space.add(name, Parameter::Real(0.0, 1.0));
        }
        let options = BayesianOptimizationOptions {
            n_initial_points: 16,
            initial_point_generator: generator,
            seed: Some(3),
            ..Default::default()
        };
        let mut optimizer = BayesianOptimizer::new(space, Some(options));
        let mut points = Array2::zeros((16, 3));
        for mut row in points.rows_mut() {
            let x = optimizer.ask();
            row.assign(&x);
            optimizer.tell(x.clone(), x.sum());
        }
        assert!(columns_are_stratified(&points), "{generator}: {points}");
        // Sobol' points used to differ between the coordinates by 1/2 only.
        let same = points
            .rows()
            .into_iter()
            .filter(|p| ((p[0] - p[1]).abs() - 0.5).abs() < 1e-9 || p[0] == p[1])
            .count();
        assert!(same < 3, "{generator}: {points}");
    }
}
