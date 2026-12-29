//! Low-discrepancy sequences judged by their definition (elementary boxes) and
//! by integrals with a known value

use scirs2_core::ndarray::{Array1, Array2};
use scirs2_stats::qmc::{
    enhanced_sobol, halton, latin_hypercube, sobol, star_discrepancy, AdvancedQMCGenerator,
    EnhancedQMCConfig, EnhancedQMCGenerator, EnhancedSequenceType, HybridCombinationStrategy,
    IntraStratumMethod, QMCSequenceType, SobolSequence, StratifiedSampler,
    StratifiedSamplingConfig,
};

/// Whether each box of the grid with `parts[j]` parts in the coordinate `j`
/// holds the same number of points
fn fair(points: &Array2<f64>, parts: &[usize]) -> bool {
    let cells: usize = parts.iter().product();
    let mut count = vec![0; cells];
    for p in points.rows() {
        // Radical inverses in other bases than 2 are rounded.
        let cell = p.iter().zip(parts).fold(0, |cell, (x, &k)| {
            cell * k + (((x + 1e-12) * k as f64) as usize).min(k - 1)
        });
        count[cell] += 1;
    }
    count.iter().all(|&c| c * cells == points.nrows())
}

fn is_net_in_the_plane(points: &Array2<f64>, m: u32) -> bool {
    (0..=m).all(|k| fair(points, &[1 << k, 1 << (m - k)]))
}

/// The mean of prod (1 + (x_j - 1/2)) over the unit cube is 1
fn product_mean(points: &Array2<f64>) -> f64 {
    let sum: f64 = points
        .rows()
        .into_iter()
        .map(|p| p.iter().map(|x| 0.5 + x).product::<f64>())
        .sum();
    sum / points.nrows() as f64
}

fn columns_are_stratified(points: &Array2<f64>) -> bool {
    let n = points.nrows();
    (0..points.ncols()).all(|d| {
        let mut hit = vec![false; n];
        for &x in points.column(d) {
            hit[((x * n as f64) as usize).min(n - 1)] = true;
        }
        hit.iter().all(|&h| h)
    })
}

#[test]
fn sobol_is_a_net_with_and_without_scrambling() {
    for scramble in [false, true] {
        for m in [4, 8, 10] {
            let points = sobol(1 << m, 2, scramble, Some(3)).expect("points");
            assert!(is_net_in_the_plane(&points, m), "{scramble} {m}");
        }
        // All 32 dimensions, large samples, and more than 16 dimensions
        let points = sobol(1024, 32, scramble, Some(5)).expect("points");
        assert!(columns_are_stratified(&points), "{scramble}");
        let error = (product_mean(&sobol(8192, 8, scramble, Some(5)).expect("points")) - 1.0).abs();
        assert!(error < 2e-3, "{scramble} {error:e}");
    }
}

#[test]
fn sobol_blocks_equal_single_points() {
    for n in [10, 64, 200] {
        let mut block = SobolSequence::new(5, true, Some(1)).expect("sequence");
        let mut single = SobolSequence::new(5, true, Some(1)).expect("sequence");
        let points = block.generate(n).expect("points");
        for row in points.rows() {
            assert_eq!(row, single.next_point().expect("point"));
        }
    }
}

#[test]
fn scrambled_points_are_uniform_over_the_seeds() {
    // The first point of a scrambled sequence is uniform: mean 1/2 and variance
    // 1/12. The standard errors for 4,000 seeds are 0.0046 and 0.0012.
    let seeds = 4000;
    let check = |name: &str, first: &dyn Fn(u64) -> f64| {
        let values: Vec<f64> = (0..seeds).map(first).collect();
        let mean = values.iter().sum::<f64>() / seeds as f64;
        let variance = values.iter().map(|v| (v - mean).powi(2)).sum::<f64>() / seeds as f64;
        assert!((mean - 0.5).abs() < 0.023, "{name}: mean {mean}");
        assert!(
            (variance - 1.0 / 12.0).abs() < 0.006,
            "{name}: variance {variance}"
        );
    };
    check("sobol", &|s| {
        sobol(1, 2, true, Some(s)).expect("points")[[0, 1]]
    });
    check("halton 2", &|s| {
        halton(1, 2, true, Some(s)).expect("points")[[0, 0]]
    });
    check("halton 3", &|s| {
        halton(1, 2, true, Some(s)).expect("points")[[0, 1]]
    });
}

#[test]
fn scrambled_halton_points_are_distinct_and_stratified() {
    let points = halton(36, 2, true, Some(9)).expect("points");
    for parts in [[4, 9], [1, 9], [4, 1], [2, 3]] {
        assert!(fair(&points, &parts), "{parts:?}");
    }
    let mut first: Vec<f64> = points.column(0).to_vec();
    first.sort_by(f64::total_cmp);
    first.dedup();
    assert_eq!(first.len(), 36);
    // More than single precision
    let points = halton(1000, 2, false, None).expect("points");
    let third = f64::from_bits(points[[1, 1]].to_bits());
    assert!((third - 1.0 / 3.0).abs() < 1e-16, "{third}");
}

#[test]
fn latin_hypercube_draws_all_orders() {
    // With two points the second one has the smaller coordinate in half of the
    // samples; in two dimensions the points are on either diagonal.
    let mut rising = 0;
    for seed in 0..400 {
        let p = latin_hypercube(2, 2, Some(seed)).expect("points");
        if (p[[0, 0]] < p[[1, 0]]) == (p[[0, 1]] < p[[1, 1]]) {
            rising += 1;
        }
    }
    assert!((140..=260).contains(&rising), "{rising} of 400");
}

#[test]
fn advanced_sequences_are_what_their_names_say() {
    let generate = |kind, d, scramble, n| {
        AdvancedQMCGenerator::new(kind, d, scramble, Some(11))
            .and_then(|mut g| g.generate(n))
            .expect("points")
    };
    for scramble in [false, true] {
        for kind in [QMCSequenceType::Sobol, QMCSequenceType::Niederreiter] {
            let points = generate(kind, 2, scramble, 256);
            assert!(is_net_in_the_plane(&points, 8), "{kind:?} {scramble}");
            let points = generate(kind, 21, scramble, 512);
            assert!(columns_are_stratified(&points), "{kind:?} {scramble}");
        }
        let points = generate(QMCSequenceType::Faure, 3, scramble, 81);
        for a in 0..=4 {
            for b in 0..=4 - a {
                let parts = [3_usize.pow(a), 3_usize.pow(b), 3_usize.pow(4 - a - b)];
                assert!(fair(&points, &parts), "Faure {scramble} {parts:?}");
            }
        }
        for kind in [QMCSequenceType::Halton, QMCSequenceType::GeneralizedHalton] {
            let points = generate(kind, 3, scramble, 900);
            assert!(fair(&points, &[4, 9, 25]), "{kind:?} {scramble}");
        }
        for n in [7, 60, 1500] {
            let points = generate(QMCSequenceType::OptimalLHS, 4, scramble, n);
            assert!(columns_are_stratified(&points), "Latin hypercube of {n}");
        }
    }
    // Neighbouring large bases: the plain Halton sequence rises along the
    // diagonal, the generalized one does not.
    let correlation = |points: &Array2<f64>| {
        let (a, b) = (points.column(18), points.column(19));
        let n = points.nrows() as f64;
        a.iter()
            .zip(b)
            .map(|(x, y)| (x - 0.5) * (y - 0.5))
            .sum::<f64>()
            * 12.0
            / n
    };
    let plain = correlation(&generate(QMCSequenceType::Halton, 20, false, 200));
    let general = correlation(&generate(
        QMCSequenceType::GeneralizedHalton,
        20,
        false,
        200,
    ));
    assert!(
        plain.abs() > 0.3 && general.abs() < 0.1,
        "{plain} {general}"
    );
}

#[test]
fn enhanced_sequences_are_nets() {
    let sobol_type =
        |owen_scrambling, digital_shift, nested_scrambling| EnhancedSequenceType::SobolAdvanced {
            owen_scrambling,
            digital_shift,
            nested_scrambling,
        };
    let config = |parallel| EnhancedQMCConfig {
        parallel,
        chunksize: 100,
        seed: Some(4),
        ..Default::default()
    };
    for kind in [
        sobol_type(false, false, false),
        sobol_type(true, false, false),
        sobol_type(false, true, false),
        sobol_type(true, true, false),
        sobol_type(false, false, true),
        sobol_type(true, true, true),
    ] {
        let mut generator =
            EnhancedQMCGenerator::<f64>::new(kind.clone(), 2, config(false)).expect("generator");
        let points = generator.generate(256).expect("points");
        assert!(is_net_in_the_plane(&points, 8), "{kind:?}");
    }
    let points: Array2<f64> = enhanced_sobol(1024, 20, true, Some(8)).expect("points");
    assert!(columns_are_stratified(&points));

    // The second block continues the sequence, with threads and without.
    let mut threads =
        EnhancedQMCGenerator::<f64>::new(sobol_type(true, true, false), 3, config(true))
            .expect("generator");
    let mut one = EnhancedQMCGenerator::<f64>::new(sobol_type(true, true, false), 3, config(false))
        .expect("generator");
    for _ in 0..2 {
        assert_eq!(
            threads.generate(250).expect("points"),
            one.generate(250).expect("points")
        );
    }

    // Each combination of two uniform sequences is uniform: E x^2 = 1/3
    for combination in [
        HybridCombinationStrategy::Interleave,
        HybridCombinationStrategy::Weighted(0.3),
        HybridCombinationStrategy::DimensionAlternation,
        HybridCombinationStrategy::Adaptive,
    ] {
        let kind = EnhancedSequenceType::Hybrid {
            primary: Box::new(sobol_type(false, false, false)),
            secondary: Box::new(EnhancedSequenceType::FaureImproved {
                permutation_optimization: false,
                radical_inverse_improvements: false,
            }),
            combination: combination.clone(),
        };
        let points = EnhancedQMCGenerator::<f64>::new(kind, 3, config(false))
            .and_then(|mut g| g.generate(4096))
            .expect("points");
        for d in 0..3 {
            let square = points.column(d).iter().map(|x| x * x).sum::<f64>() / 4096.0;
            assert!(
                (square - 1.0 / 3.0).abs() < 2e-3,
                "{combination:?} {d} {square}"
            );
        }
    }
}

#[test]
fn stratified_samples_are_unbiased() {
    // Fewer points than strata: the mean of x over many seeds is 1/2.
    let sample = |method, n, seed| {
        let config = StratifiedSamplingConfig {
            strata_per_dimension: 4,
            intra_stratum_method: method,
            ..Default::default()
        };
        StratifiedSampler::new(2, config)
            .and_then(|mut s| s.generate(n, Some(seed)))
            .expect("points")
    };
    let few: f64 = (0..500)
        .map(|seed| sample(IntraStratumMethod::Random, 6, seed).column(1).sum() / 6.0)
        .sum::<f64>()
        / 500.0;
    assert!((few - 0.5).abs() < 0.03, "{few}");
    // Points within a stratum cover all of it.
    for method in [
        IntraStratumMethod::Random,
        IntraStratumMethod::QMC(QMCSequenceType::Sobol),
        IntraStratumMethod::Antithetic,
    ] {
        let points = sample(method, 16 * 64, 1);
        assert!(fair(&points, &[4, 4]), "{method:?}");
        let inside = points
            .column(0)
            .iter()
            .map(|x| (4.0 * x).fract())
            .collect::<Vec<_>>();
        let square = inside.iter().map(|x| (x - 0.5).powi(2)).sum::<f64>() / inside.len() as f64;
        assert!((square * 12.0 - 1.0).abs() < 0.1, "{method:?} {square}");
    }
    let points = sample(IntraStratumMethod::QMC(QMCSequenceType::Sobol), 16 * 64, 1);
    assert!(fair(&points, &[32, 32]));
}

#[test]
fn star_discrepancy_of_a_line() {
    // 1/(2n) for the midpoints, and the same value in each call
    let points: Array1<Array1<f64>> = (0..50)
        .map(|i| Array1::from_elem(1, (f64::from(i) + 0.5) / 50.0))
        .collect();
    let value = star_discrepancy(&points.view()).expect("value");
    assert!((value - 0.01).abs() < 1e-14, "{value}");
}

#[test]
fn integral_of_the_quantum_module() {
    use scirs2_stats::{AdvancedQuantumAnalyzer, QuantumConfig};
    let mut analyzer = AdvancedQuantumAnalyzer::<f64>::new(QuantumConfig::default());
    // Integral of x y^2 over [0, 1] x [0, 3] is 4.5; its variance on the box is
    // E x^2 E y^4 - (E x E y^2)^2 = 5.4 - 2.25.
    let result = analyzer
        .quantum_monte_carlo_integration(|p| p[0] * p[1] * p[1], &[(0.0, 1.0), (0.0, 3.0)], 4096)
        .expect("integral");
    assert!((result.integral_estimate - 4.5).abs() < 0.03, "{result:?}");
    assert!((result.variance - 3.15).abs() < 0.2, "{result:?}");
}
