use super::*;
use approx::assert_abs_diff_eq;
use scirs2_core::ndarray::arr2;

#[test]
fn test_tsne_simple() {
    // Create a simple dataset
    let x = arr2(&[
        [0.0, 0.0],
        [0.0, 1.0],
        [1.0, 0.0],
        [1.0, 1.0],
        [5.0, 5.0],
        [6.0, 5.0],
        [5.0, 6.0],
        [6.0, 6.0],
    ]);

    // Initialize and fit t-SNE with exact method
    let mut tsne_exact = TSNE::new()
        .with_n_components(2)
        .with_perplexity(2.0)
        .with_method("exact")
        .with_random_state(42)
        .with_max_iter(250)
        .with_verbose(false);

    let embedding_exact = tsne_exact.fit_transform(&x).expect("Operation failed");

    // Check that the shape is correct
    assert_eq!(embedding_exact.shape(), &[8, 2]);

    // Check that groups are separated in the embedding space
    // Compute the average distance within each group
    let dist_group1 =
        average_pairwise_distance(&embedding_exact.slice(scirs2_core::ndarray::s![0..4, ..]));
    let dist_group2 =
        average_pairwise_distance(&embedding_exact.slice(scirs2_core::ndarray::s![4..8, ..]));

    // Compute the average distance between groups
    let dist_between = average_intergroup_distance(
        &embedding_exact.slice(scirs2_core::ndarray::s![0..4, ..]),
        &embedding_exact.slice(scirs2_core::ndarray::s![4..8, ..]),
    );

    // The between-group distance should be larger than the within-group distances
    assert!(dist_between > dist_group1);
    assert!(dist_between > dist_group2);
}

#[test]
fn test_tsne_barnes_hut() {
    // Create a simple dataset
    let x = arr2(&[
        [0.0, 0.0],
        [0.0, 1.0],
        [1.0, 0.0],
        [1.0, 1.0],
        [5.0, 5.0],
        [6.0, 5.0],
        [5.0, 6.0],
        [6.0, 6.0],
    ]);

    // Initialize and fit t-SNE with Barnes-Hut method
    let mut tsne_bh = TSNE::new()
        .with_n_components(2)
        .with_perplexity(2.0)
        .with_method("barnes_hut")
        .with_angle(0.5)
        .with_random_state(42)
        .with_max_iter(250)
        .with_verbose(false);

    let embedding_bh = tsne_bh.fit_transform(&x).expect("Operation failed");

    // Check that the shape is correct
    assert_eq!(embedding_bh.shape(), &[8, 2]);

    // Test basic functionality - Barnes-Hut is approximate so just check for basic properties
    assert!(embedding_bh.iter().all(|&x| x.is_finite()));

    // Check that the embedding has some spread (not all points collapsed to the same location)
    let min_val = embedding_bh.iter().cloned().fold(f64::INFINITY, f64::min);
    let max_val = embedding_bh
        .iter()
        .cloned()
        .fold(f64::NEG_INFINITY, f64::max);
    assert!(
        max_val - min_val > 1e-6,
        "Embedding should have some spread"
    );

    let kl_divergence = tsne_bh.kl_divergence().expect("Operation failed");
    assert!((0.0..1.0).contains(&kl_divergence), "{kl_divergence}");
}

#[test]
fn test_tsne_multicore() {
    // Create a simple dataset
    let x = arr2(&[
        [0.0, 0.0],
        [0.0, 1.0],
        [1.0, 0.0],
        [1.0, 1.0],
        [5.0, 5.0],
        [6.0, 5.0],
        [5.0, 6.0],
        [6.0, 6.0],
    ]);

    // Initialize and fit t-SNE with multicore enabled
    let mut tsne_multicore = TSNE::new()
            .with_n_components(2)
            .with_perplexity(2.0)
            .with_method("exact")
            .with_n_jobs(-1) // Use all cores
            .with_random_state(42)
            .with_max_iter(100) // Shorter for testing
            .with_verbose(false);

    let embedding_multicore = tsne_multicore.fit_transform(&x).expect("Operation failed");

    // Check that the shape is correct
    assert_eq!(embedding_multicore.shape(), &[8, 2]);

    // Test basic functionality - multicore should produce valid results
    assert!(embedding_multicore.iter().all(|&x| x.is_finite()));

    // Check that the embedding has some spread (more lenient for short iterations)
    let min_val = embedding_multicore
        .iter()
        .cloned()
        .fold(f64::INFINITY, f64::min);
    let max_val = embedding_multicore
        .iter()
        .cloned()
        .fold(f64::NEG_INFINITY, f64::max);
    assert!(
        max_val - min_val > 1e-12,
        "Embedding should have some spread, got range: {}",
        max_val - min_val
    );

    // Test single-core vs multicore consistency
    let mut tsne_singlecore = TSNE::new()
            .with_n_components(2)
            .with_perplexity(2.0)
            .with_method("exact")
            .with_n_jobs(1) // Single core
            .with_random_state(42)
            .with_max_iter(100)
            .with_verbose(false);

    let embedding_singlecore = tsne_singlecore.fit_transform(&x).expect("Operation failed");

    // The number of threads does not change the result
    assert_eq!(embedding_multicore, embedding_singlecore);
}

#[test]
fn test_tsne_3d_barnes_hut() {
    // Create a simple 3D dataset
    let x = arr2(&[
        [0.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
        [1.0, 0.0, 0.0],
        [1.0, 1.0, 0.0],
        [5.0, 5.0, 5.0],
        [6.0, 5.0, 5.0],
        [5.0, 6.0, 5.0],
        [6.0, 6.0, 5.0],
    ]);

    // Initialize and fit t-SNE with Barnes-Hut method for 3D
    let mut tsne_3d = TSNE::new()
        .with_n_components(3)
        .with_perplexity(2.0)
        .with_method("barnes_hut")
        .with_angle(0.5)
        .with_random_state(42)
        .with_max_iter(250)
        .with_verbose(false);

    let embedding_3d = tsne_3d.fit_transform(&x).expect("Operation failed");

    // Check that the shape is correct
    assert_eq!(embedding_3d.shape(), &[8, 3]);

    // Test basic functionality - should not panic
    assert!(embedding_3d.iter().all(|&x| x.is_finite()));
}

// Helper function to compute average pairwise distance within a group
fn average_pairwise_distance(points: &ArrayBase<scirs2_core::ndarray::ViewRepr<&f64>, Ix2>) -> f64 {
    let n = points.shape()[0];
    let mut total_dist = 0.0;
    let mut count = 0;

    for i in 0..n {
        for j in i + 1..n {
            let mut dist_squared = 0.0;
            for k in 0..points.shape()[1] {
                let diff = points[[i, k]] - points[[j, k]];
                dist_squared += diff * diff;
            }
            total_dist += dist_squared.sqrt();
            count += 1;
        }
    }

    if count > 0 {
        total_dist / count as f64
    } else {
        0.0
    }
}

// Helper function to compute average distance between two groups
fn average_intergroup_distance(
    group1: &ArrayBase<scirs2_core::ndarray::ViewRepr<&f64>, Ix2>,
    group2: &ArrayBase<scirs2_core::ndarray::ViewRepr<&f64>, Ix2>,
) -> f64 {
    let n1 = group1.shape()[0];
    let n2 = group2.shape()[0];
    let mut total_dist = 0.0;
    let mut count = 0;

    for i in 0..n1 {
        for j in 0..n2 {
            let mut dist_squared = 0.0;
            for k in 0..group1.shape()[1] {
                let diff = group1[[i, k]] - group2[[j, k]];
                dist_squared += diff * diff;
            }
            total_dist += dist_squared.sqrt();
            count += 1;
        }
    }

    if count > 0 {
        total_dist / count as f64
    } else {
        0.0
    }
}

#[test]
fn test_trustworthiness() {
    // Create a simple dataset where we know the structure
    let x = arr2(&[
        [0.0, 0.0],
        [0.0, 1.0],
        [1.0, 0.0],
        [1.0, 1.0],
        [5.0, 5.0],
        [5.0, 6.0],
        [6.0, 5.0],
        [6.0, 6.0],
    ]);

    // A perfect embedding would preserve all neighborhoods
    let perfect_embedding = x.clone();
    let t_perfect =
        trustworthiness(&x, &perfect_embedding, 3, "euclidean").expect("Operation failed");
    assert_abs_diff_eq!(t_perfect, 1.0, epsilon = 1e-10);

    // A random embedding would have low trustworthiness
    let random_embedding = arr2(&[
        [0.9, 0.1],
        [0.8, 0.2],
        [0.7, 0.3],
        [0.6, 0.4],
        [0.5, 0.5],
        [0.4, 0.6],
        [0.3, 0.7],
        [0.2, 0.8],
    ]);

    let t_random =
        trustworthiness(&x, &random_embedding, 3, "euclidean").expect("Operation failed");
    assert!(t_random < 1.0);
}

/// `n` samples whose coordinates have no equal distances
fn waves(n: usize) -> Array2<f64> {
    Array2::from_shape_fn((n, 3), |(i, k)| {
        let i = i as f64;
        match k {
            0 => i.sin(),
            1 => (1.7 * i).cos(),
            _ => (2.3 * i + 1.0).sin(),
        }
    })
}

/// Three clouds of 15 samples in ten dimensions; sample `i` belongs to cloud `i / 15`
fn clouds() -> Array2<f64> {
    Array2::from_shape_fn((45, 10), |(i, k)| {
        let center = if k == i / 15 { 12.0 } else { 0.0 };
        let v = ((i * 10 + k + 1) as f64 * 12.9898).sin() * 43758.5453;
        center + 4.0 * (v - v.floor()) - 2.0
    })
}

fn random_embedding(n: usize, n_components: usize, size: f64) -> Array2<f64> {
    let normal = Normal::new(0.0, size).expect("a normal distribution");
    let mut rng = seeded_rng(11);
    Array2::from_shape_fn((n, n_components), |_| normal.sample(&mut rng))
}

fn dense(p: &Affinities) -> Array2<f64> {
    let mut all = Array2::zeros((p.len(), p.len()));
    for (i, row) in p.iter().enumerate() {
        for &(j, p) in row {
            all[[i, j]] = p;
        }
    }
    all
}

fn largest_difference(a: &Array2<f64>, b: &Array2<f64>) -> f64 {
    assert_eq!(a.dim(), b.dim());
    a.iter()
        .zip(b)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0, f64::max)
}

#[test]
fn conditional_probabilities_have_the_perplexity() {
    let d2: Vec<f64> = (1..40).map(|i| (i as f64 * 0.37).sin() + 1.5).collect();
    for perplexity in [1.5, 5.0, 30.0] {
        for unit in [1e-12, 1.0, 1e12] {
            let scaled: Vec<f64> = d2.iter().map(|d| d * unit).collect();
            let p = conditional_probabilities(&scaled, perplexity);
            let entropy: f64 = p.iter().filter(|p| **p > 0.0).map(|p| -p * p.ln()).sum();
            assert_abs_diff_eq!(p.iter().sum::<f64>(), 1.0, epsilon = 1e-12);
            assert_abs_diff_eq!(entropy.exp(), perplexity, epsilon = 1e-8);
        }
    }
    // More equal neighbours than the perplexity asks for share the probability
    let p = conditional_probabilities(&[0.0, 0.0, 0.0, 4.0], 2.0);
    for (p, expected) in p.iter().zip([1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0, 0.0]) {
        assert_abs_diff_eq!(*p, expected, epsilon = 1e-12);
    }
    // All neighbours are equally far
    assert_eq!(conditional_probabilities(&[2.5; 4], 2.0), vec![0.25; 4]);
}

#[test]
fn affinities_agree_with_an_independent_calculation() {
    // SciPy: the root of the entropy by `brentq`, then p_ij = (p_j|i + p_i|j) / 2n
    let x = waves(7);
    let tsne = TSNE::new().with_perplexity(3.0);
    for (metric, expected) in [
        (
            Metric::Euclidean,
            [
                0.0,
                0.01057151238204873,
                0.00159768923542459,
                0.09088046058060394,
                0.02877960697472911,
                0.00421998497830135,
                0.00919608525177295,
            ],
        ),
        (
            Metric::Manhattan,
            [
                0.0,
                0.0051025050914643,
                0.00072533716556108,
                0.08511922958557627,
                0.03514342350083793,
                0.00152680621610651,
                0.02495549672126224,
            ],
        ),
        (
            Metric::Chebyshev,
            [
                0.0,
                0.02504848993865352,
                0.00235622597382931,
                0.09032526888713376,
                0.01842921648513188,
                0.00627388714794685,
                0.00246866309829741,
            ],
        ),
    ] {
        let p = dense(&tsne.affinities(&x, metric, 6));
        assert_abs_diff_eq!(p.sum(), 1.0, epsilon = 1e-12);
        assert_eq!(p, p.t());
        for (p, expected) in p.row(0).iter().zip(expected) {
            assert_abs_diff_eq!(*p, expected, epsilon = 1e-9);
        }
    }

    // Seven nearest neighbours of 14 samples
    let tsne = TSNE::new().with_perplexity(2.0);
    let p = dense(&tsne.affinities(&waves(14), Metric::Euclidean, 7));
    let expected = [
        0.0,
        0.0,
        0.0,
        2.6001321117023749e-07,
        2.2725205074273499e-04,
        0.0,
        7.1714935913371122e-03,
        0.0,
        0.0,
        4.6820137368336320e-05,
        1.1086034579005546e-02,
        1.1305929266467512e-04,
        3.5350804637986358e-02,
        4.0765712574758856e-05,
    ];
    for (p, expected) in p.row(5).iter().zip(expected) {
        assert_abs_diff_eq!(*p, expected, epsilon = 1e-9);
    }
}

#[test]
fn gradient_is_the_derivative_of_the_divergence() {
    let x = waves(14);
    for method in ["exact", "barnes_hut"] {
        for n_components in [1, 2, 3] {
            for dof in [1.0, 2.0, 3.5] {
                let tsne = TSNE::new()
                    .with_n_components(n_components)
                    .with_perplexity(3.0)
                    .with_method(method)
                    .with_angle(0.0)
                    .with_degrees_of_freedom(dof);
                let p = tsne.affinities(&x, Metric::Euclidean, 13);
                let divergence = |y: &Array2<f64>| {
                    let sum_w = tsne.gradient(y, &p, 1.0).1;
                    tsne.divergence(y, &p, 1.0, sum_w)
                };
                let y = random_embedding(14, n_components, 1.0);
                let gradient = tsne.gradient(&y, &p, 1.0).0;
                let step = 1e-5;
                let numerical = Array2::from_shape_fn(y.dim(), |at| {
                    let (mut plus, mut minus) = (y.clone(), y.clone());
                    plus[at] += step;
                    minus[at] -= step;
                    (divergence(&plus) - divergence(&minus)) / (2.0 * step)
                });
                let difference = largest_difference(&gradient, &numerical);
                assert!(
                    difference < 1e-8,
                    "{method} {n_components} {dof}: {difference}"
                );
                assert!(gradient.iter().any(|g| g.abs() > 1e-3));
            }
        }
    }
}

#[test]
fn exaggeration_acts_on_the_attraction_only() {
    let p = TSNE::new()
        .with_perplexity(3.0)
        .affinities(&waves(14), Metric::Euclidean, 13);
    let y = random_embedding(14, 2, 1.0);
    let tsne = TSNE::new().with_method("exact");
    let (gradient, sum_w) = tsne.gradient(&y, &p, 12.0);

    // 4 sum_j (12 p_ij - q_ij) (y_i - y_j) / (1 + |y_i - y_j|^2)
    let w = |i: usize, j: usize| 1.0 / (1.0 + squared_euclidean(y.row(i), y.row(j)));
    let all: f64 = (0..14)
        .flat_map(|i| (0..14).filter(move |&j| j != i).map(move |j| (i, j)))
        .map(|(i, j)| w(i, j))
        .sum();
    assert_abs_diff_eq!(sum_w, all, epsilon = 1e-10);
    let p = dense(&p);
    let expected = Array2::from_shape_fn(y.dim(), |(i, k)| {
        (0..14)
            .filter(|&j| j != i)
            .map(|j| 4.0 * (12.0 * p[[i, j]] - w(i, j) / all) * w(i, j) * (y[[i, k]] - y[[j, k]]))
            .sum()
    });
    assert!(largest_difference(&gradient, &expected) < 1e-12);
}

#[test]
fn space_tree_agrees_with_the_sum_over_all_points() {
    for n_components in [1, 2, 3] {
        for dof in [1.0, 2.5] {
            let y = random_embedding(400, n_components, 10.0);
            let p = vec![Vec::new(); 400];
            let tsne = |method: &str, angle: f64| {
                TSNE::new()
                    .with_n_components(n_components)
                    .with_degrees_of_freedom(dof)
                    .with_method(method)
                    .with_angle(angle)
                    .gradient(&y, &p, 1.0)
            };
            let norm = |a: &Array2<f64>| a.iter().map(|v| v * v).sum::<f64>().sqrt();
            let (exact, sum_w) = tsne("exact", 0.0);

            // Several threads (there are enough samples) give the same numbers
            for method in ["exact", "barnes_hut"] {
                let parallel = tsne(method, 0.5);
                let serial = TSNE::new()
                    .with_n_components(n_components)
                    .with_degrees_of_freedom(dof)
                    .with_method(method)
                    .with_n_jobs(1)
                    .gradient(&y, &p, 1.0);
                assert_eq!(parallel, serial);
            }

            let (forces, tree_sum) = tsne("barnes_hut", 0.0);
            assert!(norm(&(&forces - &exact)) < 1e-12 * norm(&exact));
            assert!((tree_sum / sum_w - 1.0).abs() < 1e-12);

            // An independent program finds errors of up to 0.045 for the forces and 0.018 for the
            // sum with the angle 0.5, and of up to 0.0015 and 0.0005 with the angle 0.1
            for (angle, of_forces, of_sum) in [(0.5, 0.06, 0.025), (0.1, 0.002, 0.001)] {
                let (forces, tree_sum) = tsne("barnes_hut", angle);
                let error = norm(&(&forces - &exact)) / norm(&exact);
                let sum_error = (tree_sum / sum_w - 1.0).abs();
                let name = format!("{n_components} {dof} {angle}: {error} {sum_error}");
                assert!(error < of_forces && sum_error < of_sum, "{name}");
                // It is an approximation: the cells have been used
                assert!(error > 1e-9, "{name}");
            }
        }
    }
}

#[test]
fn equal_and_nearly_equal_points() {
    // The points of a tree that cannot be separated by halving the cells
    for n_components in [1, 2, 3] {
        let mut y = Array2::from_elem((60, n_components), 1.0);
        for i in 40..60 {
            y[[i, 0]] = 1.0 + f64::EPSILON;
        }
        for method in ["exact", "barnes_hut"] {
            let tsne = TSNE::new()
                .with_n_components(n_components)
                .with_degrees_of_freedom(1.0)
                .with_method(method);
            let (gradient, sum_w) = tsne.gradient(&y, &vec![Vec::new(); 60], 1.0);
            assert!(gradient.iter().all(|g| g.abs() < 1e-12));
            assert_abs_diff_eq!(sum_w, 60.0 * 59.0, epsilon = 1e-6);
        }
    }

    // All samples are the same, or there are only two different ones
    let same = Array2::from_elem((40, 3), 2.0);
    let two = Array2::from_shape_fn((40, 3), |(i, _)| (i % 2) as f64);
    for x in [same, two] {
        for n_components in [2, 3] {
            let mut tsne = TSNE::new()
                .with_n_components(n_components)
                .with_perplexity(5.0)
                .with_max_iter(300);
            let y = tsne.fit_transform(&x).expect("an embedding");
            assert!(y.iter().all(|v| v.is_finite()));
        }
    }
}

#[test]
fn clouds_stay_apart_and_neighbours_together() {
    let x = clouds();
    for (method, n_components, init) in [
        ("exact", 2, "pca"),
        ("barnes_hut", 2, "random"),
        ("exact", 3, "random"),
        ("barnes_hut", 3, "pca"),
    ] {
        let mut tsne = TSNE::new()
            .with_n_components(n_components)
            .with_perplexity(5.0)
            .with_max_iter(500)
            .with_method(method)
            .with_init(init)
            .with_random_state(3);
        let y = tsne.fit_transform(&x).expect("an embedding");
        let strays = (0..45)
            .filter(|&i| {
                let distance = |j: usize| squared_euclidean(y.row(i), y.row(j));
                let nearest = (0..45)
                    .filter(|&j| j != i)
                    .min_by(|&a, &b| distance(a).total_cmp(&distance(b)))
                    .expect("a neighbour");
                nearest / 15 != i / 15
            })
            .count();
        let t = trustworthiness(&x, &y, 5, "euclidean").expect("a score");
        let divergence = tsne.kl_divergence().expect("a divergence");
        // scikit-learn in two dimensions, with several seeds: up to 1 stray, 0.957 to 0.974,
        // 0.18 to 0.60. An embedding that has nothing to do with the data: 0.5
        let name = format!("{method} {n_components} {init}: {strays} {t} {divergence}");
        assert!(strays <= 2, "{name}");
        assert!(t > 0.94, "{name}");
        assert!((0.0..0.7).contains(&divergence), "{name}");
    }
}

#[test]
fn learning_rate_without_a_choice() {
    let x = clouds();
    let tsne = || TSNE::new().with_perplexity(10.0).with_max_iter(20);
    let embed = |mut tsne: TSNE| tsne.fit_transform(&x).expect("an embedding");
    // 45 / 12 / 4 is less than 50; 45 / 0.125 / 4 is 90
    assert_eq!(embed(tsne()), embed(tsne().with_learning_rate(50.0)));
    let little = || tsne().with_early_exaggeration(0.125);
    assert_eq!(embed(little()), embed(little().with_learning_rate(90.0)));
}

#[test]
fn unit_of_the_data_does_not_matter() {
    let x = clouds();
    let embed = |unit: f64| {
        TSNE::new()
            .with_perplexity(10.0)
            .with_max_iter(20)
            .fit_transform(&x.mapv(|v| v * unit))
            .expect("an embedding")
    };
    let y = embed(1.0);
    // Powers of two do not change the digits; 2^600 squared is beyond the range of `f64`
    for exponent in [-600, -40, 40, 600] {
        assert_eq!(embed(2.0f64.powi(exponent)), y, "2^{exponent}");
    }
}

#[test]
fn number_of_iterations_and_seed() {
    let x = waves(30);
    let tsne = || {
        TSNE::new()
            .with_perplexity(5.0)
            .with_init("random")
            .with_min_grad_norm(0.0)
            .with_n_iter_without_progress(10_000)
    };
    for max_iter in [0, 1, 30, 260, 700] {
        let mut tsne = tsne().with_random_state(1).with_max_iter(max_iter);
        tsne.fit_transform(&x).expect("an embedding");
        assert_eq!(tsne.n_iter(), Some(max_iter));
        assert!(tsne.kl_divergence().expect("a divergence").is_finite());
    }
    let embed = |seed: u64| {
        tsne()
            .with_random_state(seed)
            .with_max_iter(30)
            .fit_transform(&x)
            .expect("an embedding")
    };
    assert_eq!(embed(1), embed(1));
    assert!(largest_difference(&embed(1), &embed(2)) > 1e-6);

    // No progress: the descent ends before the last iteration
    let mut stopped = tsne()
        .with_random_state(1)
        .with_n_iter_without_progress(0)
        .with_max_iter(5000);
    stopped.fit_transform(&x).expect("an embedding");
    assert!(stopped.n_iter() < Some(5000), "{:?}", stopped.n_iter());
}

#[test]
fn fewer_features_than_components() {
    let x = Array2::from_shape_fn((40, 1), |(i, _)| (i as f64 * 0.7).sin() * 3.0);
    for (method, n_components) in [("exact", 5), ("barnes_hut", 2), ("barnes_hut", 1)] {
        let mut tsne = TSNE::new()
            .with_method(method)
            .with_n_components(n_components)
            .with_perplexity(5.0)
            .with_learning_rate(10.0)
            .with_max_iter(500)
            .with_random_state(1);
        let y = tsne.fit_transform(&x).expect("an embedding");
        assert_eq!(y.dim(), (40, n_components));
        // scikit-learn: more than 0.99 in one and in two dimensions
        let t = trustworthiness(&x, &y, 5, "euclidean").expect("a score");
        assert!(t > 0.98, "{method} {n_components}: {t}");
    }
}

#[test]
fn unusable_data_and_options_are_refused() {
    let x = waves(20);
    let good = || TSNE::new().with_perplexity(5.0).with_max_iter(10);
    assert!(good().fit_transform(&x).is_ok());
    for (name, mut tsne) in [
        ("perplexity 0", good().with_perplexity(0.0)),
        ("perplexity NaN", good().with_perplexity(f64::NAN)),
        ("perplexity 20", good().with_perplexity(20.0)),
        ("no components", good().with_n_components(0)),
        ("four components", good().with_n_components(4)),
        ("learning rate", good().with_learning_rate(-1.0)),
        ("exaggeration", good().with_early_exaggeration(f64::NAN)),
        ("angle", good().with_angle(1.5)),
        ("degrees of freedom", good().with_degrees_of_freedom(0.0)),
        ("method", good().with_method("barnes-hut")),
        ("metric", good().with_metric("hamming")),
        ("init", good().with_init("spectral")),
    ] {
        let result = tsne.fit_transform(&x);
        assert!(
            matches!(result, Err(TransformError::InvalidInput(_))),
            "{name}: {result:?}"
        );
        assert!(tsne.embedding().is_none());
    }
    for bad in [f64::NAN, f64::INFINITY] {
        let mut x = x.clone();
        x[[3, 1]] = bad;
        let result = good().fit_transform(&x);
        assert!(matches!(result, Err(TransformError::InvalidInput(_))));
    }
    let one = x.slice(scirs2_core::ndarray::s![..1, ..]);
    assert!(good().with_perplexity(0.5).fit_transform(&one).is_err());

    let result = good()
        .with_learning_rate(1e300)
        .with_max_iter(60)
        .fit_transform(&x);
    assert!(
        matches!(result, Err(TransformError::ComputationError(_))),
        "{result:?}"
    );
}

#[test]
fn trustworthiness_agrees_with_scikit_learn() {
    let x = waves(14);
    let y = Array2::from_shape_fn((14, 2), |(i, k)| {
        let i = i as f64;
        if k == 0 {
            i.sin()
        } else {
            (3.1 * i).cos()
        }
    });
    for (n_neighbors, expected) in [
        (1, 0.6964285714285714),
        (3, 0.626984126984127),
        (5, 0.5523809523809524),
        (6, 0.462962962962963),
    ] {
        let t = trustworthiness(&x, &y, n_neighbors, "euclidean").expect("a score");
        assert_abs_diff_eq!(t, expected, epsilon = 1e-12);
        let same = trustworthiness(&x, &x, n_neighbors, "euclidean").expect("a score");
        assert_eq!(same, 1.0);
    }
    for n_neighbors in [0, 7] {
        assert!(trustworthiness(&x, &y, n_neighbors, "euclidean").is_err());
    }
    let short = y.slice(scirs2_core::ndarray::s![..13, ..]);
    assert!(trustworthiness(&x, &short, 3, "euclidean").is_err());
}
