//! `EnhancedPCA` compared with scikit-learn's `PCA(3, svd_solver="full")` and NumPy

use scirs2_core::ndarray::Array2;
use scirs2_transform::performance::{AdvancedPCA, EnhancedPCA};

fn data(rows: usize, cols: usize) -> Array2<f64> {
    Array2::from_shape_fn((rows, cols), |(i, j)| {
        (1.3 * i as f64 + 0.7 * (j * j) as f64).sin() * (j + 1) as f64
            + 0.1 * ((7 * i + 3 * j) % 11) as f64
    })
}

fn check(pca: &EnhancedPCA, variance: [f64; 3], ratio: [f64; 3]) {
    let found = pca.explained_variance_ratio().expect("fitted");
    for (found, expected) in found.iter().zip(ratio) {
        assert!((found - expected).abs() < 1e-10, "{found} {expected}");
    }
    let found = pca.explained_variance().expect("fitted");
    for (found, expected) in found.iter().zip(variance) {
        assert!(
            (found - expected).abs() < 1e-9 * expected,
            "{found} {expected}"
        );
    }
}

const TALL: [f64; 3] = [0.6168781751814577, 0.3725580417348311, 0.005999632339598769];
const TALL_VARIANCE: [f64; 3] = [18.021501965519683, 10.883924495171922, 0.17527348243219976];

#[test]
fn tall_data() {
    let x = data(12, 5);
    let first = [
        0.13250081433657154,
        0.059619382009402734,
        -0.48483709726387997,
        0.5032947497090371,
        0.7003687939371765,
    ];
    // The second one has no room for the data and works in batches or with a random projection.
    for (memory, randomized) in [(100, false), (100, true), (0, false)] {
        let pca = EnhancedPCA::new(3, true, memory).expect("valid");
        let mut pca = pca.with_randomized_svd(randomized);
        let scores = pca.fit_transform(&x.view()).expect("a fit");
        check(&pca, TALL_VARIANCE, TALL);
        let components = pca.components().expect("fitted");
        assert_eq!(components.dim(), (5, 3));
        let sign = components[[4, 0]].signum();
        for (i, expected) in first.into_iter().enumerate() {
            assert!(
                (sign * components[[i, 0]] - expected).abs() < 1e-9,
                "{components}"
            );
        }
        assert_eq!(scores.dim(), (12, 3));
        for (k, expected) in TALL_VARIANCE.into_iter().enumerate() {
            let column = scores.column(k);
            assert!((column.dot(&column) / 11.0 - expected).abs() < 1e-9);
        }
    }
}

#[test]
fn wide_data() {
    let mut pca = EnhancedPCA::new(3, true, 100).expect("valid");
    pca.fit(&data(5, 12).view()).expect("a fit");
    let ratio = [
        0.7265809010387874,
        0.27136488796301755,
        0.0014717551234632543,
    ];
    check(
        &pca,
        [295.2956876706323, 110.28762397434058, 0.5981480391853259],
        ratio,
    );
}

#[test]
fn without_centering() {
    let mut pca = EnhancedPCA::new(3, false, 100).expect("valid");
    pca.fit(&data(12, 5).view()).expect("a fit");
    let ratio = [0.5881130143567654, 0.3710484863498091, 0.03198252700013952];
    check(
        &pca,
        [18.41342500469956, 11.61727985901168, 1.0013515225843992],
        ratio,
    );
}

#[test]
fn a_repeated_transform_is_the_same() {
    let x = data(12, 5);
    let mut pca = AdvancedPCA::new(3, 12, 5);
    let scores = pca.fit_transform(&x.view()).expect("a fit");
    for _ in 0..3 {
        let again = pca.fast_transform(&x.view()).expect("fitted");
        assert!((&again - &scores).iter().all(|d| d.abs() < 1e-12));
    }
}
