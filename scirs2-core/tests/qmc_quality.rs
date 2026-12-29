//! Quality of the low-discrepancy sequences, against values of independent
//! programs (SciPy 1.16, mpmath) or against the definition
#![cfg(feature = "random")]

use scirs2_core::random::qmc::integration::{parallel_qmc_integrate, qmc_integrate};
use scirs2_core::random::qmc::{
    FaureGenerator, LowDiscrepancySequence, QmcSequenceType, SobolGenerator,
};
use scirs2_core::random::scientific::QuasiMonteCarloSampler;

/// Whether each box of the grid with `parts[j]` parts in the coordinate `j`
/// holds the same number of points
fn fair(points: &[Vec<f64>], parts: &[usize]) -> bool {
    let cells: usize = parts.iter().product();
    let mut count = vec![0; cells];
    for p in points {
        let cell = p.iter().zip(parts).fold(0, |cell, (x, &k)| {
            // The digits of 1/b^m are rounded: move away from the border.
            cell * k + ((x + 1e-12) * k as f64) as usize
        });
        count[cell] += 1;
    }
    count.iter().all(|&c| c * cells == points.len())
}

#[test]
fn first_two_sobol_coordinates_are_a_net_of_quality_zero() {
    let mut sobol = SobolGenerator::dimension(2).expect("valid dimension");
    let points: Vec<_> = (0..256).map(|_| sobol.next_point()).collect();
    for k in 0..=8 {
        assert!(fair(&points, &[1 << k, 1 << (8 - k)]), "k = {k}");
    }
}

#[test]
fn sobol_mean_of_a_product_in_eight_dimensions() {
    // The mean of prod (1 + (x_j - 1/2) / 2) is 1.
    let mut sobol = SobolGenerator::dimension(8).expect("valid dimension");
    let n = 4096;
    let sum: f64 = (0..n)
        .map(|_| {
            let p = sobol.next_point();
            p.iter().map(|x| 1.0 + 0.5 * (x - 0.5)).product::<f64>()
        })
        .sum();
    let error = (sum / f64::from(n) - 1.0).abs();
    assert!(error < 1.5e-3, "{error:e}");
}

#[test]
fn skip_equals_repeated_calls() {
    let mut a = SobolGenerator::dimension(3).expect("valid dimension");
    let mut b = SobolGenerator::dimension(3).expect("valid dimension");
    a.skip(77);
    for _ in 0..77 {
        b.next_point();
    }
    assert_eq!(a.next_point(), b.next_point());
}

#[test]
fn faure_points_are_a_net_of_quality_zero() {
    let mut faure = FaureGenerator::dimension(3).expect("valid dimension");
    let points: Vec<_> = (0..81).map(|_| faure.next_point()).collect();
    for a in 0..=4 {
        for b in 0..=4 - a {
            let parts = [3_usize.pow(a), 3_usize.pow(b), 3_usize.pow(4 - a - b)];
            assert!(fair(&points, &parts), "{parts:?}");
        }
    }
}

#[test]
fn discrepancy_of_the_first_points() {
    // scipy.stats.qmc.discrepancy(p, method="L2-star") for the first 256 points of
    // the first two and three coordinates, which are the same in all tables
    for (d, expected) in [(2, 3.307_5e-3), (3, 3.995_0e-3)] {
        let sobol = SobolGenerator::dimension(d).expect("valid dimension");
        let value = sobol.estimate_discrepancy(256);
        assert!((value - expected).abs() < 1e-6, "{d}: {value:e}");
    }
}

#[test]
fn parallel_integration_uses_all_points() {
    let bounds = [(0.0, 2.0), (0.0, 1.0)];
    let constant = parallel_qmc_integrate(|_| 1.0, &bounds, 100, QmcSequenceType::Sobol, 7)
        .expect("integration");
    assert!((constant.value - 2.0).abs() < 1e-14, "{}", constant.value);
    let f = |x: &[f64]| x[0] * x[0] + x[1];
    let one = qmc_integrate(f, &bounds, 1000, QmcSequenceType::Halton).expect("integration");
    let many =
        parallel_qmc_integrate(f, &bounds, 1000, QmcSequenceType::Halton, 6).expect("integration");
    assert!((one.value - many.value).abs() < 1e-12);
}

#[test]
fn halton_sampler_has_prime_bases() {
    // With the bases 2, 3, 4, ... the first and third coordinate move together:
    // their correlation is 0.4 and more.
    let mut sampler = QuasiMonteCarloSampler::halton(5);
    let points = sampler.generate_points(1000).expect("points");
    for i in 0..5 {
        for j in 0..i {
            let covariance = points
                .iter()
                .map(|p| (p[i] - 0.5) * (p[j] - 0.5))
                .sum::<f64>()
                / 1000.0;
            assert!((covariance * 12.0).abs() < 0.03, "{i} {j} {covariance}");
        }
    }
}
