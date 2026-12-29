//! Spectral co-clustering of a matrix of noisy blocks, whose rows and columns are mixed.
//! `SpectralCoclustering(k, random_state=0)` of scikit-learn finds every row and column.

use scirs2_cluster::biclustering::SpectralBiclustering;
use scirs2_cluster::coclustering::SpectralCoclustering;
use scirs2_cluster::subspace::{ssc, SscConfig};
use scirs2_cluster::subspace_enhanced::{LowRankSubspaceClustering, SparseSubspaceClustering};
use scirs2_core::ndarray::Array2;

/// Every found label belongs to one planted label and the other way round.
fn same_partition(found: &[usize], planted: &[usize], k: usize) -> bool {
    let pairs: std::collections::BTreeSet<_> = found.iter().zip(planted).collect();
    let labels: std::collections::BTreeSet<_> = found.iter().collect();
    pairs.len() == k && labels.len() == k
}

#[test]
fn blocks_are_found() {
    // With more noise scikit-learn does not find the six blocks after the logarithm either.
    for (k, amplitude) in [(3, 0.6), (4, 0.6), (6, 0.3)] {
        let row = |i: usize| (i * 7) % 60 % k;
        let col = |j: usize| (j * 11) % 48 % k;
        let x = Array2::from_shape_fn((60, 48), |(i, j)| {
            let noise = 0.5 + 0.5 * ((13 * i * i + 29 * j * j + 7 * i * j) as f64).sin();
            amplitude * noise + if row(i) == col(j) { 1.0 } else { 0.0 }
        });
        let fit = SpectralCoclustering::default()
            .fit(x.view(), (k, k))
            .expect("a matrix");
        let planted: Vec<usize> = (0..60).map(row).collect();
        assert!(
            same_partition(&fit.row_labels.to_vec(), &planted, k),
            "{k}: {}",
            fit.row_labels
        );
        let planted: Vec<usize> = (0..48).map(col).collect();
        assert!(
            same_partition(&fit.col_labels.to_vec(), &planted, k),
            "{k}: {}",
            fit.col_labels
        );
        // The rows and the columns of a block have the same label.
        let joint = |rows: &[usize], cols: &[usize]| {
            (0..60).all(|i| (0..48).all(|j| (rows[i] == cols[j]) == (row(i) == col(j))))
        };
        assert!(
            joint(&fit.row_labels.to_vec(), &fit.col_labels.to_vec()),
            "{k}"
        );
        let fit = SpectralBiclustering::default()
            .fit(x.view(), k)
            .expect("a matrix");
        assert!(
            joint(&fit.row_labels, &fit.col_labels),
            "{k}: {:?}",
            fit.row_labels
        );
    }
}

/// Lines through the origin of a space of six dimensions, sixteen points each.
#[test]
fn lines_are_found() {
    let k = 4;
    let line = |i: usize| (i * 7) % 64 % k;
    let x = Array2::from_shape_fn((64, 6), |(i, j)| {
        let direction = ((3 * line(i) + 1) as f64 * (j as f64 + 0.4)).cos();
        let place = if i % 3 == 0 { -1.0 } else { 1.0 } * (0.5 + (i as f64 * 0.37).fract());
        place * direction + 0.01 * ((5 * i + 11 * j * j) as f64).sin()
    });
    let planted: Vec<usize> = (0..64).map(line).collect();
    let config = SscConfig {
        n_clusters: k,
        max_iterations: 5000,
        ..Default::default()
    };
    let fit = ssc(x.view(), &config).expect("ssc");
    let (c, found) = (&fit.coefficients, &fit.labels);
    // `Lasso(alpha=0.1 / 6, fit_intercept=False)` of scikit-learn for every sample
    let residual = &x - &c.t().dot(&x);
    let size = c.mapv(f64::abs).sum();
    let objective = 0.1 * size + 0.5 * residual.mapv(|r| r * r).sum();
    assert!((c[[8, 0]] + 0.3258408).abs() < 1e-6, "{}", c[[8, 0]]);
    assert!((size - 43.350546).abs() < 1e-4, "{size}");
    assert!((objective - 4.3999495).abs() < 1e-5, "{objective}");
    let found: Vec<usize> = found.iter().map(|&label| label as usize).collect();
    assert!(same_partition(&found, &planted, k), "ssc: {found:?}");
    let found = SparseSubspaceClustering::default()
        .fit(x.view(), None, None, k)
        .expect("ssc");
    assert!(
        same_partition(&found.to_vec(), &planted, k),
        "ssc 2: {found}"
    );
    let found = LowRankSubspaceClustering::default()
        .fit(x.view(), None, None, k)
        .expect("lrsc");
    assert!(
        same_partition(&found.to_vec(), &planted, k),
        "lrsc: {found}"
    );
}
