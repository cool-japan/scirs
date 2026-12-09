//! Tests for the pieces of the fast_kriging_reexports module.
//!
//! The predictions of the four methods are pinned to mpmath / NumPy
//! references in `tests/fast_kriging_reference.rs`; the tests here check the
//! building blocks against brute force or dense computations, the error
//! paths, and that the methods run at a size where the exact solve would
//! not.

use super::common::{dot, thin_qr, CovarianceModel, DenseModel, LowerFactor, PointSet, Trend};
use super::fixed_rank::farthest_points;
use super::hodlr::{compress_block, compress_dense, Compression, HodlrModel, DENSE_BLOCK_LIMIT};
use super::kdtree::KdTree;
use super::taper::{nested_dissection, tapered_matrix, wendland, SparseCholesky};
use super::*;
use scirs2_core::ndarray::{Array1, Array2};

// --- deterministic data -----------------------------------------------------

fn halton(mut index: usize, base: usize) -> f64 {
    let (mut f, mut r) = (1.0, 0.0);
    while index > 0 {
        f /= base as f64;
        r += f * (index % base) as f64;
        index /= base;
    }
    r
}

/// `n` points of the Halton sequence in the unit cube
fn halton_points(n: usize, dim: usize, offset: usize) -> Array2<f64> {
    let primes = [2, 3, 5, 7, 11];
    Array2::from_shape_fn((n, dim), |(i, k)| halton(i + 1 + offset, primes[k]))
}

/// A smooth function of up to three coordinates
fn field(x: &[f64]) -> f64 {
    let y = x.get(1).copied().unwrap_or(0.25);
    let z = x.get(2).copied().unwrap_or(0.5);
    0.7 + 1.3 * x[0] - 0.9 * y + 0.4 * z + (3.0 * x[0] + 1.0).sin() * (2.0 * y - 0.5).cos()
}

fn field_values(points: &Array2<f64>) -> Array1<f64> {
    Array1::from_iter(
        points
            .rows()
            .into_iter()
            .map(|row| field(&row.iter().copied().collect::<Vec<_>>())),
    )
}

/// Build a simple 2-D test dataset: z = x² + y².
fn make_grid_data(nx: usize) -> (Array2<f64>, Array1<f64>) {
    let n = nx * nx;
    let mut pts = Array2::zeros((n, 2));
    let mut vals = Array1::zeros(n);
    let mut idx = 0;
    for i in 0..nx {
        for j in 0..nx {
            let x = i as f64 / (nx - 1) as f64;
            let y = j as f64 / (nx - 1) as f64;
            pts[[idx, 0]] = x;
            pts[[idx, 1]] = y;
            vals[idx] = x * x + y * y;
            idx += 1;
        }
    }
    (pts, vals)
}

fn model(
    cov_fn: CovarianceFunction,
    sigma_sq: f64,
    nugget: f64,
    scales: &[f64],
) -> CovarianceModel<f64> {
    CovarianceModel {
        cov_fn,
        sigma_sq,
        nugget,
        alpha: 1.3,
        inverse_scales: scales.iter().map(|l| 1.0 / l).collect(),
    }
}

/// `K = C(X, X) + nugget I` for the points in the given order
fn dense_covariance(
    cov: &CovarianceModel<f64>,
    points: &PointSet<f64>,
    order: &[usize],
) -> Array2<f64> {
    let n = order.len();
    Array2::from_shape_fn((n, n), |(i, j)| {
        if i == j {
            cov.sigma_sq + cov.nugget
        } else {
            cov.between(points.point(order[i]), points.point(order[j]))
        }
    })
}

fn frobenius(a: &Array2<f64>) -> f64 {
    a.iter().map(|v| v * v).sum::<f64>().sqrt()
}

const ALL_COVARIANCES: [CovarianceFunction; 5] = [
    CovarianceFunction::SquaredExponential,
    CovarianceFunction::Exponential,
    CovarianceFunction::Matern32,
    CovarianceFunction::Matern52,
    CovarianceFunction::RationalQuadratic,
];

// --- dense kernels ----------------------------------------------------------

#[test]
fn test_cholesky_solve_identity() {
    let factor = LowerFactor::cholesky(&Array2::<f64>::eye(3)).expect("positive definite");
    let mut x = vec![1.0, 2.0, 3.0];
    factor.forward(&mut x);
    assert_eq!(x, vec![1.0, 2.0, 3.0]);
}

#[test]
fn test_cholesky_solve_2x2() {
    // [4 2; 2 3] = L Lᵀ with L = [2 0; 1 √2]; L v = [8; 7] gives v = [4; 3/√2]
    let a = Array2::from_shape_vec((2, 2), vec![4.0_f64, 2.0, 2.0, 3.0]).expect("shape");
    let factor = LowerFactor::cholesky(&a).expect("positive definite");
    assert_eq!(factor.row(0), &[2.0]);
    assert!((factor.row(1)[0] - 1.0).abs() < 1e-15);
    assert!((factor.row(1)[1] - 2.0_f64.sqrt()).abs() < 1e-15);
    let mut v = vec![8.0, 7.0];
    factor.forward(&mut v);
    assert!((v[0] - 4.0).abs() < 1e-15);
    assert!((v[1] - 3.0 / 2.0_f64.sqrt()).abs() < 1e-15);
    // |L⁻¹ b|² = bᵀ A⁻¹ b = [8 7] [1.25; 1.5] = 20.5
    assert!((dot(&v, &v) - 20.5).abs() < 1e-13);

    // an indefinite matrix has no factor
    let indefinite = Array2::from_shape_vec((2, 2), vec![1.0_f64, 2.0, 2.0, 1.0]).expect("shape");
    assert!(LowerFactor::cholesky(&indefinite).is_none());
}

/// `A = Q R` with orthonormal `Q` for tall, square, wide and rank-deficient
/// matrices.
#[test]
fn thin_qr_reproduces_the_matrix() {
    let entry = |i: usize, j: usize| ((3 * i + 7 * j + 1) as f64 * 0.37).sin();
    for (m, n, deficient) in [
        (9, 4, false),
        (5, 5, false),
        (3, 6, false),
        (8, 4, true),
        (6, 1, false),
    ] {
        let mut columns: Vec<Vec<f64>> = (0..n)
            .map(|j| (0..m).map(|i| entry(i, j)).collect())
            .collect();
        if deficient {
            // third column = first + second, fourth = 0
            columns[2] = (0..m).map(|i| columns[0][i] + columns[1][i]).collect();
            columns[3] = vec![0.0; m];
        }
        let (q, r) = thin_qr(columns.clone(), m);
        let k = m.min(n);
        assert_eq!(q.len(), k);
        assert_eq!(r.len(), k * n);
        for a in 0..k {
            for b in 0..k {
                let want = if a == b { 1.0 } else { 0.0 };
                assert!(
                    (dot(&q[a], &q[b]) - want).abs() < 1e-14,
                    "{m} x {n}: Q is not orthonormal"
                );
            }
            for j in 0..a.min(n) {
                assert_eq!(r[a * n + j], 0.0, "{m} x {n}: R is not triangular");
            }
        }
        for j in 0..n {
            for i in 0..m {
                let value: f64 = (0..k).map(|a| q[a][i] * r[a * n + j]).sum();
                assert!(
                    (value - columns[j][i]).abs() < 1e-14,
                    "{m} x {n}: (Q R)[{i}, {j}] = {value}, want {}",
                    columns[j][i]
                );
            }
        }
    }
}

// --- neighbour search -------------------------------------------------------

/// Nearest neighbours and radius queries of the k-d tree against brute
/// force, with coordinate weights and with ties (a grid).
#[test]
fn kdtree_matches_brute_force() {
    let (grid, _) = make_grid_data(7);
    let cases = [
        (halton_points(300, 2, 0), vec![1.0, 1.0]),
        (halton_points(300, 3, 5), vec![2.0, 0.5, 1.5]),
        (halton_points(120, 1, 3), vec![3.0]),
        (grid, vec![1.0, 1.0]),
    ];
    for (array, weights) in cases {
        let points = PointSet::from_array(&array);
        let tree = KdTree::new(&points, weights.clone());
        let dim = points.dim;
        let mut queries: Vec<Vec<f64>> = (0..20)
            .map(|q| {
                (0..dim)
                    .map(|k| 1.4 * halton(q + 77, [3, 5, 7][k]) - 0.2)
                    .collect()
            })
            .collect();
        // sample points (ties on the grid) and a far point
        queries.push(points.point(0).to_vec());
        queries.push(points.point(points.len() / 2).to_vec());
        queries.push(vec![5.0; dim]);
        for query in &queries {
            let mut brute: Vec<(f64, usize)> = (0..points.len())
                .map(|i| {
                    let d: f64 = (0..dim)
                        .map(|k| ((query[k] - points.point(i)[k]) * weights[k]).powi(2))
                        .sum();
                    (d, i)
                })
                .collect();
            brute.sort_by(|a, b| a.partial_cmp(b).expect("finite distances"));
            for count in [1, 2, 9, 40, points.len(), points.len() + 5] {
                let found = tree.nearest(&points, query, count);
                assert_eq!(found.len(), count.min(points.len()));
                for (got, want) in found.iter().zip(brute.iter()) {
                    assert_eq!(got.1, want.1, "neighbour of {query:?}");
                    assert_eq!(got.0, tree.distance_sq(query, points.point(got.1)));
                }
            }
            for radius_sq in [0.0, 0.01, 0.2, 4.0] {
                let found: Vec<usize> = tree
                    .within(&points, query, radius_sq)
                    .into_iter()
                    .map(|(_, i)| i)
                    .collect();
                let want: Vec<usize> = (0..points.len())
                    .filter(|&i| tree.distance_sq(query, points.point(i)) < radius_sq)
                    .collect();
                assert_eq!(found, want, "radius query at {query:?}");
            }
        }
    }
}

// --- inducing points --------------------------------------------------------

/// Farthest-point sampling: the documented start, the documented rule, the
/// metric of the covariance, ties by index.
#[test]
fn farthest_point_selection_follows_its_rule() {
    // on a line: mean 3.2, nearest point is 3; then 10, 0, 1 (ties: 1 before 2)
    let line = Array2::from_shape_vec((5, 1), vec![0.0, 1.0, 2.0, 3.0, 10.0]).expect("shape");
    let points = PointSet::from_array(&line);
    let cov = model(CovarianceFunction::Matern32, 1.0, 0.0, &[1.0]);
    assert_eq!(farthest_points(&cov, &points, 1).expect("selection"), [3]);
    // after {3, 10, 0} the points 1 and 2 are both at distance 1: the
    // smaller index wins
    assert_eq!(
        farthest_points(&cov, &points, 5).expect("selection"),
        [3, 4, 0, 1, 2]
    );

    // the metric is the one of the covariance: with a long length scale
    // along x the point far away in x is no longer the farthest
    let plane = Array2::from_shape_vec((4, 2), vec![0.0, 0.0, 0.1, 0.0, 4.0, 0.0, 0.0, 1.0])
        .expect("shape");
    let points = PointSet::from_array(&plane);
    let isotropic = model(CovarianceFunction::Matern32, 1.0, 0.0, &[1.0, 1.0]);
    // mean (1.025, 0.25): nearest is (0.1, 0), then (4, 0)
    assert_eq!(
        farthest_points(&isotropic, &points, 2).expect("selection"),
        [1, 2]
    );
    let stretched = model(CovarianceFunction::Matern32, 1.0, 0.0, &[100.0, 1.0]);
    // in the stretched metric x hardly counts: nearest to the mean is
    // (0, 0) / (0.1, 0) / (4, 0) by their y distance 0.25 — (0.1, 0) by the
    // tiny x part —, and the farthest from it is (0, 1)
    assert_eq!(
        farthest_points(&stretched, &points, 2).expect("selection"),
        [1, 3]
    );

    // every selected point is the farthest from the earlier ones
    let array = halton_points(200, 2, 0);
    let points = PointSet::from_array(&array);
    let cov = model(CovarianceFunction::Matern32, 1.0, 0.0, &[0.3, 0.7]);
    let chosen = farthest_points(&cov, &points, 25).expect("selection");
    for step in 1..chosen.len() {
        let distance_to_chosen = |i: usize| {
            chosen[..step]
                .iter()
                .map(|&s| cov.distance_sq(points.point(i), points.point(s)))
                .fold(f64::INFINITY, f64::min)
        };
        let best = (0..200).map(distance_to_chosen).fold(0.0, f64::max);
        assert_eq!(distance_to_chosen(chosen[step]), best, "step {step}");
    }

    // more inducing points than distinct sample points: an error
    let repeated = Array2::from_shape_vec((4, 1), vec![0.0, 1.0, 1.0, 0.0]).expect("shape");
    let points = PointSet::from_array(&repeated);
    let cov = model(CovarianceFunction::Matern32, 1.0, 0.1, &[1.0]);
    assert!(farthest_points(&cov, &points, 2).is_ok());
    assert!(farthest_points(&cov, &points, 3).is_err());
}

// --- taper ------------------------------------------------------------------

#[test]
fn test_wendland_c2_properties() {
    for dim in 1..=7 {
        // 1 at the origin, 0 at and beyond the range
        assert_eq!(wendland(0.0_f64, dim), 1.0);
        assert_eq!(wendland(1.0_f64, dim), 0.0);
        assert_eq!(wendland(1.5_f64, dim), 0.0);
        assert_eq!(wendland(f64::NAN, dim), 0.0);
        // decreasing on [0, 1]
        let vals: Vec<f64> = (0..=20).map(|i| wendland(i as f64 * 0.05, dim)).collect();
        for w in vals.windows(2) {
            assert!(
                w[0] > w[1] || w[1] == 0.0,
                "not decreasing in dimension {dim}"
            );
        }
        // (1 − t)^(l + 1) ((l + 1) t + 1) with l = max(3, ⌊dim / 2⌋ + 2)
        let l = (dim / 2 + 2).max(3) as i32;
        for t in [0.1_f64, 0.35, 0.8, 0.999] {
            let want = (1.0 - t).powi(l + 1) * ((l + 1) as f64 * t + 1.0);
            assert!((wendland(t, dim) - want).abs() < 1e-15);
        }
    }
    // the classical function up to three dimensions
    for dim in 1..=3 {
        let t = 0.4_f64;
        assert!((wendland(t, dim) - 0.6_f64.powi(4) * 2.6).abs() < 1e-15);
    }
    // C²: the first derivative vanishes at the origin
    let h = 1e-4_f64;
    assert!((1.0 - wendland(h, 2)) < 20.0 * h * h);
}

/// The tapered covariance matrix couples exactly the pairs closer than the
/// range, with the values of the tapered covariance.
#[test]
fn tapered_matrix_has_the_pattern_of_the_range() {
    for (dim, range) in [(1, 0.07), (2, 0.2), (2, 0.9), (3, 0.35), (4, 0.6)] {
        let array = halton_points(150, dim, 0);
        let points = PointSet::from_array(&array);
        let scales: Vec<f64> = (0..dim).map(|k| 0.3 + 0.2 * k as f64).collect();
        let cov = model(CovarianceFunction::Matern52, 1.7, 0.01, &scales);
        let tree = KdTree::new(&points, vec![1.0; dim]);
        let matrix = tapered_matrix(&cov, &points, &tree, range);
        let mut pairs = 0;
        for i in 0..150 {
            let row = matrix.row_ptr[i]..matrix.row_ptr[i + 1];
            let mut want_columns = Vec::new();
            for j in 0..150 {
                let distance = (0..dim)
                    .map(|k| (points.point(i)[k] - points.point(j)[k]).powi(2))
                    .sum::<f64>()
                    .sqrt();
                if distance < range {
                    want_columns.push(j);
                    let slot = row.start + want_columns.len() - 1;
                    let want = if i == j {
                        1.7 + 0.01
                    } else {
                        cov.between(points.point(i), points.point(j))
                            * wendland(distance / range, dim)
                    };
                    assert!(slot < row.end, "row {i} is too short");
                    assert_eq!(matrix.values[slot], want, "entry ({i}, {j})");
                    if i < j {
                        pairs += 1;
                    }
                }
            }
            assert_eq!(
                &matrix.col_idx[row],
                &want_columns[..],
                "pattern of row {i}"
            );
        }
        assert_eq!((matrix.col_idx.len() - 150) / 2, pairs);
        assert!(
            pairs > 0 && pairs < 150 * 149 / 2 + 1,
            "{dim} dimensions, range {range}: {pairs} pairs"
        );
    }
}

/// The nested dissection is a permutation, and the sparse Cholesky factor
/// of the permuted tapered matrix solves like the dense one.
#[test]
fn sparse_cholesky_matches_the_dense_factor() {
    for (dim, n, range) in [(1, 150, 0.05), (2, 250, 0.15), (2, 100, 2.0), (3, 200, 0.3)] {
        let array = halton_points(n, dim, 11);
        let points = PointSet::from_array(&array);
        let nugget = 0.05;
        let cov = model(CovarianceFunction::Matern32, 1.0, nugget, &vec![0.4; dim]);
        let tree = KdTree::new(&points, vec![1.0; dim]);
        let matrix = tapered_matrix(&cov, &points, &tree, range);

        let order = nested_dissection(&points, range);
        let mut seen = vec![false; n];
        for &index in &order {
            assert!(!seen[index], "point {index} is ordered twice");
            seen[index] = true;
        }
        assert_eq!(order.len(), n);
        let mut position = vec![0; n];
        for (k, &index) in order.iter().enumerate() {
            position[index] = k;
        }

        let mut dense = Array2::<f64>::zeros((n, n));
        let (mut upper_ptr, mut upper_rows, mut upper_values) = (vec![0], Vec::new(), Vec::new());
        for (k, &index) in order.iter().enumerate() {
            for slot in matrix.row_ptr[index]..matrix.row_ptr[index + 1] {
                let row = position[matrix.col_idx[slot]];
                dense[[row, k]] = matrix.values[slot];
                if row <= k {
                    upper_rows.push(row);
                    upper_values.push(matrix.values[slot]);
                }
            }
            upper_ptr.push(upper_rows.len());
        }
        let sparse = SparseCholesky::factor(n, &upper_ptr, &upper_rows, &upper_values)
            .expect("positive definite");
        let reference = LowerFactor::cholesky(&dense).expect("positive definite");

        // eigenvalues of the tapered matrix lie in [nugget, n (σ² + nugget)]
        let tolerance = 4.0 * (n as f64 * (1.0 + nugget) / nugget) * f64::EPSILON;
        let mut marks = vec![usize::MAX; n];
        let mut reach = Vec::new();
        for trial in 0..6 {
            // dense right-hand sides, and sparse ones with a few nonzeros
            let nonzeros: Vec<usize> = if trial < 3 {
                (0..n).collect()
            } else {
                (0..5).map(|t| (37 * t + 11 * trial) % n).collect()
            };
            let mut b = vec![0.0; n];
            for &i in &nonzeros {
                b[i] = ((i + trial) as f64 * 0.7).sin() + 0.2;
            }
            let mut want = b.clone();
            reference.forward(&mut want);
            let mut got = b.clone();
            sparse.forward(&mut got);
            let mut got_sparse = b.clone();
            sparse.forward_sparse(&nonzeros, &mut got_sparse, &mut marks, trial, &mut reach);
            let scale = want.iter().fold(0.0_f64, |m, v| m.max(v.abs()));
            for i in 0..n {
                assert!(
                    (got[i] - want[i]).abs() <= tolerance * scale,
                    "{dim} dimensions: dense solve, row {i}: {} vs {}",
                    got[i],
                    want[i]
                );
                assert_eq!(got_sparse[i], got[i], "sparse solve, row {i}");
                if got[i] != 0.0 {
                    assert!(
                        reach.binary_search(&i).is_ok(),
                        "row {i} is not in the reach"
                    );
                }
            }
            assert!(reach.windows(2).all(|w| w[0] < w[1]));
        }
        // the dissection keeps the factor sparse when the range is short
        if range < 0.5 {
            assert!(
                sparse.nonzeros() < n * (n + 1) / 4,
                "{dim} dimensions: {} entries in the factor",
                sparse.nonzeros()
            );
        } else {
            assert_eq!(sparse.nonzeros(), n * (n + 1) / 2);
        }
    }

    // a matrix that is not positive definite is refused at its pivot
    // [1 2; 2 1]
    let failure = SparseCholesky::factor(2, &[0, 1, 3], &[0, 0, 1], &[1.0_f64, 2.0, 1.0]);
    assert_eq!(failure.err(), Some(1));
}

// --- HODLR ------------------------------------------------------------------

/// The matrix a compression stands for, in the tree order
fn compressed_matrix(
    cov: &CovarianceModel<f64>,
    points: &PointSet<f64>,
    compression: &Compression<f64>,
) -> Array2<f64> {
    let n = compression.order.len();
    let mut out = Array2::zeros((n, n));
    for (node, block) in compression.nodes.iter().zip(compression.blocks.iter()) {
        if node.left == 0 {
            for i in node.start..node.end {
                for j in node.start..node.end {
                    out[[i, j]] = if i == j {
                        cov.sigma_sq + cov.nugget
                    } else {
                        cov.between(
                            points.point(compression.order[i]),
                            points.point(compression.order[j]),
                        )
                    };
                }
            }
        } else {
            for (i, row) in (node.start..node.mid).enumerate() {
                for (j, col) in (node.mid..node.end).enumerate() {
                    let value: f64 = block
                        .u
                        .iter()
                        .zip(block.v.iter())
                        .map(|(u, v)| u[i] * v[j])
                        .sum();
                    out[[row, col]] = value;
                    out[[col, row]] = value;
                }
            }
        }
    }
    out
}

/// The bisection: balanced, along the coordinate of largest scaled extent,
/// leaves of at most the leaf size.
#[test]
fn hodlr_tree_bisects_the_points() {
    let array = halton_points(203, 2, 0);
    let points = PointSet::from_array(&array);
    // the y extent counts five times: the first cut is along y
    let cov = model(CovarianceFunction::Matern32, 1.0, 0.1, &[1.0, 0.2]);
    let compression = Compression::new(&cov, &points, 16, 1e-8, DENSE_BLOCK_LIMIT);
    let mut sorted = compression.order.clone();
    sorted.sort_unstable();
    assert_eq!(sorted, (0..203).collect::<Vec<_>>());
    let root = &compression.nodes[0];
    assert_eq!((root.start, root.mid, root.end), (0, 101, 203));
    let largest_below = compression.order[..101]
        .iter()
        .map(|&i| points.point(i)[1])
        .fold(f64::NEG_INFINITY, f64::max);
    let smallest_above = compression.order[101..]
        .iter()
        .map(|&i| points.point(i)[1])
        .fold(f64::INFINITY, f64::min);
    assert!(largest_below <= smallest_above);
    let mut leaves = 0;
    for node in &compression.nodes {
        if node.left == 0 {
            leaves += node.end - node.start;
            assert!(node.end - node.start <= 16);
        } else {
            assert_eq!(node.mid - node.start, (node.end - node.start) / 2);
            let (left, right) = (
                &compression.nodes[node.left],
                &compression.nodes[node.right],
            );
            assert_eq!((left.start, left.end), (node.start, node.mid));
            assert_eq!((right.start, right.end), (node.mid, node.end));
        }
    }
    assert_eq!(leaves, 203);

    // a leaf size of at least n: no bisection, the original order
    let single = Compression::new(&cov, &points, 203, 1e-8, DENSE_BLOCK_LIMIT);
    assert_eq!(single.nodes.len(), 1);
    assert_eq!(single.order, (0..203).collect::<Vec<_>>());
    assert_eq!(single.max_rank(), 0);
}

/// Complete pivoting on an explicit block: the residual meets the bound,
/// and an exactly low-rank block is recovered with its rank.
#[test]
fn dense_block_compression_meets_its_bound() {
    let (rows, cols) = (40, 55);
    let block: Vec<f64> = (0..rows * cols)
        .map(|index| {
            let (i, j) = ((index / cols) as f64, (index % cols) as f64);
            (-((i / 40.0 - j / 55.0).powi(2)) * 9.0).exp() + 0.3 * (i * 0.2).sin() * (j * 0.1).cos()
        })
        .collect();
    let norm = block.iter().map(|v| v * v).sum::<f64>().sqrt();
    let mut previous_rank = 0;
    for tolerance in [1e-2, 1e-5, 1e-9, 1e-13] {
        let low_rank = compress_dense(block.clone(), rows, cols, tolerance, 0.0);
        let rank = low_rank.u.len();
        let mut error = 0.0;
        for i in 0..rows {
            for j in 0..cols {
                let value: f64 = (0..rank).map(|t| low_rank.u[t][i] * low_rank.v[t][j]).sum();
                error += (block[i * cols + j] - value).powi(2);
            }
        }
        assert!(
            error.sqrt() <= tolerance * norm,
            "tolerance {tolerance}: error {}",
            error.sqrt() / norm
        );
        assert!(rank >= previous_rank && rank < 40, "rank {rank}");
        previous_rank = rank;
    }
    // a rank-2 block
    let exact: Vec<f64> = (0..rows * cols)
        .map(|index| {
            let (i, j) = ((index / cols) as f64, (index % cols) as f64);
            (i + 1.0) * (j - 3.0) + (i * 0.3).cos() * (j * 0.2).sin()
        })
        .collect();
    assert_eq!(compress_dense(exact, rows, cols, 1e-10, 0.0).u.len(), 2);
    // a block below the floor is dropped
    let tiny = vec![1e-9; rows * cols];
    assert_eq!(compress_dense(tiny, rows, cols, 1e-3, 1.0).u.len(), 0);
}

/// `|K − K̃|_F <= tol |K|_F` for the compressed matrix, for every covariance
/// function, with blocks compressed explicitly.
#[test]
fn hodlr_compression_meets_the_tolerance_with_explicit_blocks() {
    for cov_fn in ALL_COVARIANCES {
        for (dim, n, scale) in [(1, 120, 0.05), (2, 160, 0.3), (2, 160, 0.04), (3, 150, 0.5)] {
            let array = halton_points(n, dim, 3);
            let points = PointSet::from_array(&array);
            let cov = model(cov_fn, 1.3, 0.02, &vec![scale; dim]);
            let mut previous_rank = 0;
            for tolerance in [1e-4, 1e-10] {
                let compression = Compression::new(&cov, &points, 20, tolerance, DENSE_BLOCK_LIMIT);
                let exact = dense_covariance(&cov, &points, &compression.order);
                let approximate = compressed_matrix(&cov, &points, &compression);
                let error = frobenius(&(&exact - &approximate)) / frobenius(&exact);
                assert!(
                    error <= tolerance,
                    "{cov_fn:?}, {dim} dimensions, scale {scale}, tolerance {tolerance}: \
                     relative error {error:.3e}"
                );
                let rank = compression.max_rank();
                assert!(
                    rank >= previous_rank,
                    "the rank decreased with the tolerance"
                );
                previous_rank = rank;
            }
            assert!(previous_rank > 0 && previous_rank <= n / 2);
        }
    }
}

/// The same bound when the blocks are compressed by cross approximation
/// without being formed (forced here by a block limit of zero).  There the
/// bound is enforced on a sample of rows and columns, not guaranteed; these
/// cases — smooth and rough covariances, long and short ranges — meet it.
#[test]
fn hodlr_compression_meets_the_tolerance_with_cross_approximation() {
    for cov_fn in ALL_COVARIANCES {
        for (dim, n, scale) in [(2, 220, 0.3), (2, 260, 0.03), (3, 200, 0.4)] {
            let array = halton_points(n, dim, 3);
            let points = PointSet::from_array(&array);
            let cov = model(cov_fn, 1.3, 0.02, &vec![scale; dim]);
            for tolerance in [1e-4, 1e-10] {
                let compression = Compression::new(&cov, &points, 20, tolerance, 0);
                let exact = dense_covariance(&cov, &points, &compression.order);
                let approximate = compressed_matrix(&cov, &points, &compression);
                let error = frobenius(&(&exact - &approximate)) / frobenius(&exact);
                assert!(
                    error <= tolerance,
                    "{cov_fn:?}, {dim} dimensions, scale {scale}, tolerance {tolerance}: \
                     relative error {error:.3e}"
                );
            }
        }
    }
}

/// A block too large to be formed (1100 x 1100, above the limit of the
/// module), compressed by cross approximation with a sample of `rank + 8`
/// rows and columns per verification round: the bound holds for the whole
/// block, which is formed here to check it.
#[test]
fn hodlr_large_block_meets_its_bound_by_cross_approximation() {
    let n = 2200;
    let array = halton_points(n, 2, 0);
    let points = PointSet::from_array(&array);
    let mut order: Vec<usize> = (0..n).collect();
    order.sort_by(|&a, &b| {
        points.point(a)[0]
            .partial_cmp(&points.point(b)[0])
            .expect("finite coordinates")
    });
    let (rows, cols) = order.split_at(n / 2);
    assert!(rows.len() * cols.len() > DENSE_BLOCK_LIMIT);
    for (cov_fn, scale, tolerance) in [
        (CovarianceFunction::Matern52, 0.6, 1e-6),
        (CovarianceFunction::Matern32, 0.3, 1e-4),
    ] {
        let cov = model(cov_fn, 1.0, 0.01, &[scale, scale]);
        let floor = 1.0;
        let block = compress_block(
            &cov,
            &points,
            (rows, cols),
            0,
            (tolerance, floor),
            DENSE_BLOCK_LIMIT,
        );
        let rank = block.u.len();
        // no row was left out: the block went through the cross approximation
        assert!(block.u[0].iter().all(|u| *u != 0.0));
        assert!(rank > 8 && rank < rows.len() / 4, "{cov_fn:?}: rank {rank}");
        let (mut error, mut norm) = (0.0_f64, 0.0_f64);
        let mut approximation = vec![0.0; cols.len()];
        for (i, &r) in rows.iter().enumerate() {
            approximation.iter_mut().for_each(|a| *a = 0.0);
            for (u, v) in block.u.iter().zip(block.v.iter()) {
                for j in 0..cols.len() {
                    approximation[j] += u[i] * v[j];
                }
            }
            for (j, &c) in cols.iter().enumerate() {
                let exact = cov.between(points.point(r), points.point(c));
                error += (exact - approximation[j]).powi(2);
                norm += exact * exact;
            }
        }
        let bound = tolerance * norm.sqrt().max(floor);
        assert!(
            error.sqrt() <= bound,
            "{cov_fn:?}: error {:.3e}, bound {bound:.3e}",
            error.sqrt()
        );
        println!(
            "{cov_fn:?}: rank {rank}, error {:.2} of the bound",
            error.sqrt() / bound
        );
    }
}

/// Rows and columns far from the cut are left out of a block only when
/// their entries are negligible: with a short range most of a block is
/// dropped, and the bound still holds (previous tests); the rank of a block
/// between two far-apart clusters is zero.
#[test]
fn hodlr_blocks_between_distant_clusters_vanish() {
    // two clusters 50 length scales apart
    let mut array = halton_points(120, 2, 0);
    for i in 60..120 {
        array[[i, 0]] += 50.0;
    }
    let points = PointSet::from_array(&array);
    for cov_fn in [
        CovarianceFunction::SquaredExponential,
        CovarianceFunction::Matern32,
        CovarianceFunction::Exponential,
    ] {
        let cov = model(cov_fn, 1.0, 0.01, &[1.0, 1.0]);
        let compression = Compression::new(&cov, &points, 60, 1e-10, DENSE_BLOCK_LIMIT);
        assert_eq!(compression.nodes.len(), 3);
        assert_eq!(compression.max_rank(), 0, "{cov_fn:?}");
    }
    // a slowly decaying correlation still couples them
    let cov = model(
        CovarianceFunction::RationalQuadratic,
        1.0,
        0.01,
        &[1.0, 1.0],
    );
    let compression = Compression::new(&cov, &points, 60, 1e-10, DENSE_BLOCK_LIMIT);
    assert!(compression.max_rank() > 0);
}

/// The symmetric factorization is that of the compressed matrix: `|Ω b|² =
/// bᵀ K̃⁻¹ b` and `(Ω b)ᵀ (Ω c) = bᵀ K̃⁻¹ c`, against a dense Cholesky
/// factorization of the same matrix.
#[test]
fn hodlr_factorization_matches_the_dense_solve() {
    let nugget = 0.1;
    for (cov_fn, dim, n, leaf, dense_limit) in [
        (CovarianceFunction::Matern32, 2, 180, 16, DENSE_BLOCK_LIMIT),
        (
            CovarianceFunction::SquaredExponential,
            2,
            150,
            9,
            DENSE_BLOCK_LIMIT,
        ),
        (CovarianceFunction::Exponential, 3, 170, 30, 0),
        (CovarianceFunction::RationalQuadratic, 1, 120, 4, 0),
        (CovarianceFunction::Matern52, 2, 90, 1, DENSE_BLOCK_LIMIT),
    ] {
        let array = halton_points(n, dim, 7);
        let points = PointSet::from_array(&array);
        let values: Vec<f64> = (0..n).map(|i| field(points.point(i))).collect();
        let cov = model(cov_fn, 1.0, nugget, &vec![0.35; dim]);
        let compression = Compression::new(&cov, &points, leaf, 1e-6, dense_limit);
        let matrix = compressed_matrix(&cov, &points, &compression);
        let reference = LowerFactor::cholesky(&matrix).expect("positive definite");
        let trend = Trend::new(TrendFunction::Constant, &array).expect("trend");
        let hodlr = HodlrModel::from_compression(&cov, trend, &points, &values, compression)
            .expect("factorization");

        // the eigenvalues of K̃ lie in [nugget / 2, n (σ² + nugget)]: the
        // compression moved them by at most 1e-6 |K|_F < nugget / 2
        let cond = n as f64 * (1.0 + nugget) / (nugget / 2.0);
        let tolerance = 4.0 * cond * f64::EPSILON;
        let vectors: Vec<Vec<f64>> = (0..4)
            .map(|t| {
                (0..n)
                    .map(|i| ((i * (t + 2)) as f64 * 0.37).sin() + 0.1 * t as f64)
                    .collect()
            })
            .collect();
        let whiten_both = |b: &Vec<f64>| {
            let mut want = b.clone();
            reference.forward(&mut want);
            let mut got = b.clone();
            hodlr.whiten_in_tree_order(&mut got);
            (got, want)
        };
        for b in &vectors {
            let (got_b, want_b) = whiten_both(b);
            for c in &vectors {
                let (got_c, want_c) = whiten_both(c);
                let want = dot(&want_b, &want_c);
                let scale = (dot(&want_b, &want_b) * dot(&want_c, &want_c)).sqrt();
                assert!(
                    (dot(&got_b, &got_c) - want).abs() <= tolerance * scale,
                    "{cov_fn:?}: {} vs {want}",
                    dot(&got_b, &got_c)
                );
            }
        }
    }
}

// --- the methods through the public interface --------------------------------

#[test]
fn test_select_approximation_method() {
    assert_eq!(select_approximation_method(100), FastKrigingMethod::Local);
    assert!(matches!(
        select_approximation_method(2_000),
        FastKrigingMethod::FixedRank(_)
    ));
    assert!(matches!(
        select_approximation_method(20_000),
        FastKrigingMethod::Tapering(_)
    ));
    assert!(matches!(
        select_approximation_method(100_000),
        FastKrigingMethod::HODLR(_)
    ));
}

#[test]
fn test_make_local_kriging_build_and_predict() {
    let (pts, vals) = make_grid_data(5); // 25 training points
    let kriging = make_local_kriging(
        &pts.view(),
        &vals.view(),
        CovarianceFunction::Matern52,
        0.5,
        8,
    )
    .expect("build");

    assert_eq!(kriging.n_points(), 25);
    assert_eq!(kriging.n_dims(), 2);
    assert_eq!(kriging.inducing_indices(), None);
    assert_eq!(kriging.hodlr_max_rank(), None);
    assert_eq!(kriging.taper_fill(), None);
    // every query has its own trend estimate
    assert!(kriging.trend_coefficients().is_none());

    let q = Array2::from_shape_vec((2, 2), vec![0.25, 0.25, 0.75, 0.75]).expect("shape");
    let pred = kriging.predict(&q.view()).expect("predict");

    assert_eq!(pred.value.len(), 2);
    assert_eq!(pred.variance.len(), 2);
    assert_eq!(pred.method, FastKrigingMethod::Local);
    assert!(pred.computation_time_ms.is_none());
    // the queries are sample points: the data (x² + y²) up to the nugget
    assert!((pred.value[0] - 0.125).abs() < 1e-5);
    assert!((pred.value[1] - 1.125).abs() < 1e-5);
    for &v in pred.variance.iter() {
        assert!((0.0..1e-5).contains(&v), "variance {v} at a sample point");
    }
}

#[test]
fn test_local_kriging_interpolates_training_points() {
    let pts = Array2::from_shape_vec(
        (5, 2),
        vec![0.0, 0.0, 1.0, 0.0, 0.0, 1.0, 1.0, 1.0, 0.5, 0.5],
    )
    .expect("shape");
    let vals = Array1::from_vec(vec![0.0, 1.0, 1.0, 2.0, 0.5]);

    // without a nugget every local model interpolates its neighbours
    let kriging = FastKrigingBuilder::<f64>::new()
        .points(pts.clone())
        .values(vals.clone())
        .covariance_function(CovarianceFunction::SquaredExponential)
        .length_scale(1.0)
        .nugget(0.0)
        .max_neighbors(4)
        .build()
        .expect("build");
    let pred = kriging.predict(&pts.view()).expect("predict");
    for i in 0..5 {
        assert!(
            (pred.value[i] - vals[i]).abs() < 1e-12,
            "sample {i}: {}",
            pred.value[i]
        );
        assert!(
            pred.variance[i] < 1e-12,
            "sample {i}: variance {}",
            pred.variance[i]
        );
    }
}

#[test]
fn test_make_fixed_rank_kriging() {
    let (pts, vals) = make_grid_data(6); // 36 training points
    let kriging = make_fixed_rank_kriging(
        &pts.view(),
        &vals.view(),
        5,
        CovarianceFunction::Exponential,
        0.5,
    )
    .expect("build");
    // the centre-most point first, then the four corners
    let inducing = kriging
        .inducing_indices()
        .expect("inducing points")
        .to_vec();
    assert_eq!(inducing.len(), 5);
    let mut corners = inducing[1..].to_vec();
    corners.sort_unstable();
    assert_eq!(corners, [0, 5, 30, 35]);
    assert_eq!(kriging.trend_coefficients().map(|b| b.len()), Some(1));

    let q = Array2::from_shape_vec((3, 2), vec![0.1, 0.1, 0.5, 0.5, 0.9, 0.9]).expect("shape");
    let pred = kriging.predict(&q.view()).expect("predict");

    assert_eq!(pred.value.len(), 3);
    for &v in pred.value.iter() {
        assert!(v.is_finite());
    }
    for &var in pred.variance.iter() {
        assert!((0.0..=1.5).contains(&var));
    }
}

/// Without a nugget the FITC model observes the inducing points exactly:
/// it interpolates there, with zero variance.
#[test]
fn fixed_rank_without_nugget_interpolates_the_inducing_points() {
    let array = halton_points(60, 2, 0);
    let values = field_values(&array);
    let inducing = vec![3, 8, 14, 21, 27, 33, 40, 46, 52, 58];
    let kriging = FastKrigingBuilder::<f64>::new()
        .points(array.clone())
        .values(values.clone())
        .covariance_function(CovarianceFunction::Matern32)
        .length_scale(0.4)
        .nugget(0.0)
        .approximation_method(FastKrigingMethod::FixedRank(10))
        .inducing_points(inducing.clone())
        .build()
        .expect("build");
    assert_eq!(kriging.inducing_indices(), Some(&inducing[..]));
    let at_inducing = array.select(scirs2_core::ndarray::Axis(0), &inducing);
    let pred = kriging.predict(&at_inducing.view()).expect("predict");
    for (k, &i) in inducing.iter().enumerate() {
        assert!(
            (pred.value[k] - values[i]).abs() < 1e-11,
            "inducing point {i}: {} vs {}",
            pred.value[k],
            values[i]
        );
        assert!(pred.variance[k] < 1e-11);
    }
}

#[test]
fn test_make_tapered_kriging() {
    let (pts, vals) = make_grid_data(5);
    let kriging = make_tapered_kriging(
        &pts.view(),
        &vals.view(),
        0.5_f64,
        CovarianceFunction::SquaredExponential,
        0.3_f64,
    )
    .expect("build");
    // spacing 0.25: every point is coupled to the points at distance 0.25
    // and 0.25 √2 (0.5 itself is the end of the support): 40 + 32 pairs
    let (pairs, factor_entries) = kriging.taper_fill().expect("tapered model");
    assert_eq!(pairs, 72);
    assert!((25 + 72..=25 * 26 / 2).contains(&factor_entries));

    let q = Array2::from_shape_vec((2, 2), vec![0.3, 0.3, 0.7, 0.7]).expect("shape");
    let pred = kriging.predict(&q.view()).expect("predict");

    assert_eq!(pred.value.len(), 2);
    for &v in pred.value.iter() {
        assert!(v.is_finite());
    }
    for &var in pred.variance.iter() {
        assert!((0.0..=1.5).contains(&var));
    }
}

/// A query without a sample point in the taper range is predicted by the
/// trend alone, with the prior variance plus the uncertainty of the trend.
#[test]
fn tapered_kriging_far_from_the_data_is_the_trend() {
    let array = halton_points(80, 2, 0);
    let values = field_values(&array);
    let kriging = FastKrigingBuilder::<f64>::new()
        .points(array)
        .values(values)
        .covariance_function(CovarianceFunction::Matern52)
        .length_scale(0.3)
        .sigma_sq(2.0)
        .nugget(1e-3)
        .trend_function(TrendFunction::Linear)
        .approximation_method(FastKrigingMethod::Tapering(0.3))
        .build()
        .expect("build");
    let beta = kriging.trend_coefficients().expect("trend").clone();
    let q = Array2::from_shape_vec((2, 2), vec![3.0, -2.0, -1.0, 4.0]).expect("shape");
    let pred = kriging.predict(&q.view()).expect("predict");
    for i in 0..2 {
        let plane = beta[0] + beta[1] * q[[i, 0]] + beta[2] * q[[i, 1]];
        assert!((pred.value[i] - plane).abs() < 1e-12 * plane.abs().max(1.0));
        assert!(pred.variance[i] > 2.0);
    }
}

#[test]
fn test_make_hodlr_kriging() {
    let (pts, vals) = make_grid_data(6); // 36 training points
    let kriging = make_hodlr_kriging(
        &pts.view(),
        &vals.view(),
        8,
        CovarianceFunction::Matern32,
        0.5,
    )
    .expect("build");
    let rank = kriging.hodlr_max_rank().expect("hodlr model");
    assert!(rank > 0 && rank <= 18);

    let q = Array2::from_shape_vec((2, 2), vec![0.4, 0.4, 0.6, 0.6]).expect("shape");
    let pred = kriging.predict(&q.view()).expect("predict");

    for &v in pred.value.iter() {
        assert!(v.is_finite());
    }
    for &var in pred.variance.iter() {
        assert!((0.0..=1.5).contains(&var));
    }
}

/// With as many neighbours, inducing points or points per leaf as sample
/// points the three methods perform the same dense computation.
#[test]
fn full_size_methods_coincide() {
    let array = halton_points(40, 2, 0);
    let values = field_values(&array);
    let queries = halton_points(12, 2, 900);
    let predict = |method: FastKrigingMethod| {
        FastKrigingBuilder::<f64>::new()
            .points(array.clone())
            .values(values.clone())
            .covariance_function(CovarianceFunction::Matern32)
            .length_scales(Array1::from_vec(vec![0.3, 0.6]))
            .nugget(1e-3)
            .trend_function(TrendFunction::Linear)
            .approximation_method(method)
            .max_neighbors(40)
            .build()
            .expect("build")
            .predict(&queries.view())
            .expect("predict")
    };
    let local = predict(FastKrigingMethod::Local);
    for method in [
        FastKrigingMethod::FixedRank(40),
        FastKrigingMethod::HODLR(40),
    ] {
        let other = predict(method);
        assert_eq!(other.value, local.value, "{method:?}");
        assert_eq!(other.variance, local.variance, "{method:?}");
    }
}

/// Every method estimates the trend without bias: constant data give the
/// constant everywhere — near the data and far from them, where the first
/// version of the module returned values decaying to zero — and data on a
/// plane are reproduced with a linear trend.
#[test]
fn trends_are_reproduced_by_every_method() {
    let array = halton_points(90, 2, 0);
    let queries = Array2::from_shape_vec(
        (5, 2),
        vec![0.5, 0.5, 0.11, 0.93, 1.4, -0.3, 25.0, 40.0, -1e4, 1e4],
    )
    .expect("shape");
    let methods = [
        FastKrigingMethod::Local,
        FastKrigingMethod::FixedRank(12),
        FastKrigingMethod::Tapering(0.35),
        FastKrigingMethod::HODLR(10),
    ];
    for method in methods {
        for nugget in [0.0, 0.01] {
            let build = |values: Array1<f64>, trend: TrendFunction| {
                FastKrigingBuilder::<f64>::new()
                    .points(array.clone())
                    .values(values)
                    .covariance_function(CovarianceFunction::Matern32)
                    .length_scale(0.3)
                    .nugget(nugget)
                    .trend_function(trend)
                    .approximation_method(method)
                    .max_neighbors(15)
                    .build()
                    .unwrap_or_else(|e| panic!("{method:?}, nugget {nugget}: {e}"))
            };
            let constant = build(Array1::from_elem(90, 7.25), TrendFunction::Constant);
            let pred = constant.predict(&queries.view()).expect("predict");
            for i in 0..5 {
                assert!(
                    (pred.value[i] - 7.25).abs() < 1e-11,
                    "{method:?}, nugget {nugget}, query {i}: {}",
                    pred.value[i]
                );
                assert!(pred.variance[i] >= 0.0);
            }
            // far from the data the variance is the prior variance plus the
            // uncertainty of the mean
            assert!(pred.variance[4] > 1.0, "{method:?}: {}", pred.variance[4]);

            let plane = |x: f64, y: f64| 2.0 - 3.0 * x + 0.5 * y;
            let on_plane =
                Array1::from_iter(array.rows().into_iter().map(|row| plane(row[0], row[1])));
            let linear = build(on_plane, TrendFunction::Linear);
            let pred = linear.predict(&queries.view()).expect("predict");
            for i in 0..5 {
                let want = plane(queries[[i, 0]], queries[[i, 1]]);
                assert!(
                    (pred.value[i] - want).abs() < 1e-10 * want.abs().max(1.0),
                    "{method:?}, nugget {nugget}, query {i}: {} vs {want}",
                    pred.value[i]
                );
            }
            if let Some(beta) = linear.trend_coefficients() {
                for (got, want) in beta.iter().zip([2.0, -3.0, 0.5]) {
                    assert!((got - want).abs() < 1e-10, "{method:?}: coefficient {got}");
                }
            }
        }
    }
}

#[test]
fn test_builder_api() {
    let (pts, vals) = make_grid_data(4);
    let kriging = FastKrigingBuilder::<f64>::new()
        .points(pts)
        .values(vals)
        .covariance_function(CovarianceFunction::Matern52)
        .approximation_method(FastKrigingMethod::Local)
        .max_neighbors(6)
        .sigma_sq(2.0)
        .nugget(1e-5)
        .build()
        .expect("build");

    assert_eq!(kriging.n_dims(), 2);
    assert_eq!(kriging.approximation_method(), FastKrigingMethod::Local);
}

/// `radius_multiplier` is kept for compatibility and changes nothing.
#[test]
fn radius_multiplier_has_no_effect() {
    let (pts, vals) = make_grid_data(5);
    let q = Array2::from_shape_vec((2, 2), vec![0.31, 0.47, 0.82, 0.13]).expect("shape");
    let predict = |multiplier: Option<f64>| {
        let mut builder = FastKrigingBuilder::<f64>::new()
            .points(pts.clone())
            .values(vals.clone())
            .max_neighbors(7);
        if let Some(multiplier) = multiplier {
            builder = builder.radius_multiplier(multiplier);
        }
        builder
            .build()
            .expect("build")
            .predict(&q.view())
            .expect("predict")
    };
    let plain = predict(None);
    for multiplier in [0.0, 2.5, f64::NAN] {
        let other = predict(Some(multiplier));
        assert_eq!(other.value, plain.value);
        assert_eq!(other.variance, plain.variance);
    }
}

/// The length scales are per coordinate: scaling a coordinate and its
/// length scale together changes nothing, and the scales matter.
#[test]
fn length_scales_are_per_dimension() {
    let array = halton_points(50, 2, 0);
    let values = field_values(&array);
    let queries = halton_points(6, 2, 700);
    let stretch = 40.0;
    let stretched = |a: &Array2<f64>| {
        let mut out = a.clone();
        out.column_mut(1).mapv_inplace(|v| v * stretch);
        out
    };
    for method in [
        FastKrigingMethod::Local,
        FastKrigingMethod::FixedRank(9),
        FastKrigingMethod::HODLR(8),
    ] {
        let predict = |points: Array2<f64>, scales: Vec<f64>, queries: &Array2<f64>| {
            FastKrigingBuilder::<f64>::new()
                .points(points)
                .values(values.clone())
                .covariance_function(CovarianceFunction::Matern52)
                .length_scales(Array1::from_vec(scales))
                .nugget(1e-3)
                .approximation_method(method)
                .max_neighbors(12)
                .build()
                .expect("build")
                .predict(&queries.view())
                .expect("predict")
        };
        let base = predict(array.clone(), vec![0.3, 0.5], &queries);
        let scaled = predict(
            stretched(&array),
            vec![0.3, 0.5 * stretch],
            &stretched(&queries),
        );
        let isotropic = predict(array.clone(), vec![0.3, 0.3], &queries);
        let single = predict(array.clone(), vec![0.3], &queries);
        let mut differs = false;
        for i in 0..6 {
            assert!(
                (scaled.value[i] - base.value[i]).abs() < 1e-9,
                "{method:?}: {} vs {}",
                scaled.value[i],
                base.value[i]
            );
            assert!((scaled.variance[i] - base.variance[i]).abs() < 1e-9);
            differs |= (isotropic.value[i] - base.value[i]).abs() > 1e-6;
            // one value stands for every coordinate
            assert_eq!(single.value[i], isotropic.value[i]);
        }
        assert!(differs, "{method:?}: the second length scale has no effect");
    }
}

#[test]
fn test_builder_missing_points_error() {
    let result = FastKrigingBuilder::<f64>::new()
        .values(Array1::zeros(5))
        .build();
    assert!(result.is_err());
}

#[test]
fn test_builder_missing_values_error() {
    let result = FastKrigingBuilder::<f64>::new()
        .points(Array2::zeros((5, 2)))
        .build();
    assert!(result.is_err());
}

#[test]
fn test_builder_dimension_mismatch_error() {
    let result = FastKrigingBuilder::<f64>::new()
        .points(Array2::zeros((5, 2)))
        .values(Array1::zeros(3))
        .build();
    assert!(result.is_err());
}

#[test]
fn test_predict_dimension_mismatch_error() {
    let (pts, vals) = make_grid_data(4);
    let kriging = FastKrigingBuilder::<f64>::new()
        .points(pts)
        .values(vals)
        .build()
        .expect("build");

    // Query with wrong dimensionality
    let q = Array2::<f64>::zeros((2, 3));
    assert!(kriging.predict(&q.view()).is_err());
}

#[test]
fn test_empty_query_points() {
    let (pts, vals) = make_grid_data(4);
    let kriging = make_local_kriging(
        &pts.view(),
        &vals.view(),
        CovarianceFunction::Matern52,
        0.5,
        4,
    )
    .expect("build");

    let q = Array2::<f64>::zeros((0, 2));
    let pred = kriging.predict(&q.view()).expect("predict");
    assert_eq!(pred.value.len(), 0);
    assert_eq!(pred.variance.len(), 0);
}

const ALL_METHODS: [FastKrigingMethod; 4] = [
    FastKrigingMethod::Local,
    FastKrigingMethod::FixedRank(5),
    FastKrigingMethod::Tapering(0.6),
    FastKrigingMethod::HODLR(4),
];

#[test]
fn test_all_methods_produce_finite_output() {
    let (pts, vals) = make_grid_data(5);
    let q = Array2::from_shape_vec((3, 2), vec![0.1, 0.9, 0.5, 0.5, 0.9, 0.1]).expect("shape");

    for method in ALL_METHODS {
        let kriging = FastKrigingBuilder::<f64>::new()
            .points(pts.clone())
            .values(vals.clone())
            .covariance_function(CovarianceFunction::Matern52)
            .approximation_method(method)
            .max_neighbors(8)
            .build()
            .expect("build");

        let pred = kriging.predict(&q.view()).expect("predict");
        assert_eq!(pred.method, method);
        assert!(pred.computation_time_ms.is_none());
        for (i, &v) in pred.value.iter().enumerate() {
            assert!(v.is_finite(), "method={method:?} query {i}: value={v}");
        }
        for (i, &var) in pred.variance.iter().enumerate() {
            assert!(var >= 0.0, "method={method:?} query {i}: variance={var}");
        }
    }
}

/// Coincident points without a nugget make every model singular: an error
/// that names the points, not a made-up answer; a nugget makes the same
/// data a valid (noisy) model.  Nearly coincident points are caught by the
/// factorization.
#[test]
fn coincident_points_need_a_nugget() {
    let mut array = halton_points(30, 2, 0);
    let values = field_values(&array);
    let build = |points: &Array2<f64>, method: FastKrigingMethod, nugget: f64| {
        FastKrigingBuilder::<f64>::new()
            .points(points.clone())
            .values(values.clone())
            .covariance_function(CovarianceFunction::Matern32)
            .length_scale(0.4)
            .nugget(nugget)
            .approximation_method(method)
            .max_neighbors(6)
            .build()
    };
    let near = array.row(17).to_owned();
    let query = Array2::from_shape_vec((1, 2), near.to_vec()).expect("shape");

    // exactly coincident: point 4 is a copy of point 17
    array.row_mut(4).assign(&near);
    for method in ALL_METHODS {
        let error = build(&array, method, 0.0).expect_err("singular model");
        let message = error.to_string();
        assert!(
            message.contains("4") && message.contains("17") && message.contains("nugget"),
            "{method:?}: {message}"
        );
        let noisy =
            build(&array, method, 0.05).unwrap_or_else(|e| panic!("{method:?} with a nugget: {e}"));
        let pred = noisy.predict(&query.view()).expect("predict");
        assert!(pred.value[0].is_finite() && pred.variance[0] >= 0.0);
    }

    // nearly coincident (1e-14 apart): the factorizations refuse
    array[[4, 0]] += 1e-14;
    for method in [
        FastKrigingMethod::Local,
        FastKrigingMethod::FixedRank(30),
        FastKrigingMethod::Tapering(0.6),
        FastKrigingMethod::HODLR(4),
        FastKrigingMethod::HODLR(30),
    ] {
        let message = match build(&array, method, 0.0) {
            Err(error) => error.to_string(),
            // local kriging factors a neighbourhood at prediction time
            Ok(model) => {
                assert_eq!(method, FastKrigingMethod::Local);
                model
                    .predict(&query.view())
                    .expect_err("singular neighbourhood")
                    .to_string()
            }
        };
        assert!(
            message.contains("positive definite") && message.contains("nugget"),
            "{method:?}: {message}"
        );
    }
    // … unless the two points are the inducing point and a point it
    // determines: FITC names the point
    let message = FastKrigingBuilder::<f64>::new()
        .points(array.clone())
        .values(values.clone())
        .covariance_function(CovarianceFunction::Matern32)
        .length_scale(0.4)
        .nugget(0.0)
        .approximation_method(FastKrigingMethod::FixedRank(3))
        .inducing_points(vec![17, 2, 25])
        .build()
        .expect_err("singular fixed-rank model")
        .to_string();
    assert!(
        message.contains("sample point 4") && message.contains("nugget"),
        "{message}"
    );
    // two nearly coincident inducing points: the nugget does not help
    let message = FastKrigingBuilder::<f64>::new()
        .points(array.clone())
        .values(values.clone())
        .covariance_function(CovarianceFunction::Matern32)
        .length_scale(0.4)
        .nugget(0.05)
        .approximation_method(FastKrigingMethod::FixedRank(3))
        .inducing_points(vec![17, 4, 25])
        .build()
        .expect_err("singular inducing covariance")
        .to_string();
    assert!(message.contains("inducing points"), "{message}");
}

/// A compression tolerance that is too coarse for the nugget destroys the
/// positive definiteness of the compressed matrix: an error that says so.
#[test]
fn hodlr_reports_a_tolerance_that_is_too_coarse() {
    let array = halton_points(200, 2, 0);
    let values = field_values(&array);
    let build = |tolerance: f64| {
        FastKrigingBuilder::<f64>::new()
            .points(array.clone())
            .values(values.clone())
            .covariance_function(CovarianceFunction::SquaredExponential)
            .length_scale(0.5)
            .nugget(1e-9)
            .approximation_method(FastKrigingMethod::HODLR(10))
            .hodlr_tolerance(tolerance)
            .build()
    };
    let message = build(0.3).expect_err("indefinite").to_string();
    assert!(
        message.contains("tolerance") && message.contains("nugget"),
        "{message}"
    );
    assert!(build(1e-13).is_ok());
}

#[test]
fn non_finite_input_is_rejected() {
    let (pts, vals) = make_grid_data(4);
    let builder = || {
        FastKrigingBuilder::<f64>::new()
            .points(pts.clone())
            .values(vals.clone())
    };
    assert!(builder().build().is_ok());
    for bad in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        let mut points = pts.clone();
        points[[3, 1]] = bad;
        assert!(builder().points(points).build().is_err());
        let mut values = vals.clone();
        values[7] = bad;
        assert!(builder().values(values).build().is_err());
        assert!(builder().sigma_sq(bad).build().is_err());
        assert!(builder().nugget(bad).build().is_err());
        assert!(builder().length_scale(bad).build().is_err());
        assert!(builder()
            .length_scales(Array1::from_vec(vec![1.0, bad]))
            .build()
            .is_err());
        assert!(builder().alpha(bad).build().is_err());
        assert!(builder()
            .approximation_method(FastKrigingMethod::Tapering(bad))
            .build()
            .is_err());
        assert!(builder()
            .approximation_method(FastKrigingMethod::HODLR(4))
            .hodlr_tolerance(bad)
            .build()
            .is_err());
        for method in ALL_METHODS {
            let kriging = builder()
                .approximation_method(method)
                .build()
                .expect("build");
            let q = Array2::from_shape_vec((2, 2), vec![0.5, 0.5, 0.2, bad]).expect("shape");
            assert!(kriging.predict(&q.view()).is_err(), "{method:?}");
        }
    }
}

#[test]
fn bad_parameters_are_rejected() {
    let (pts, vals) = make_grid_data(4);
    let builder = || {
        FastKrigingBuilder::<f64>::new()
            .points(pts.clone())
            .values(vals.clone())
    };
    assert!(builder().sigma_sq(0.0).build().is_err());
    assert!(builder().sigma_sq(-1.0).build().is_err());
    assert!(builder().nugget(-1e-9).build().is_err());
    assert!(builder().nugget(0.0).build().is_ok());
    assert!(builder().length_scale(0.0).build().is_err());
    assert!(builder().length_scale(-0.5).build().is_err());
    assert!(builder()
        .length_scales(Array1::from_vec(vec![1.0, 1.0, 1.0]))
        .build()
        .is_err());
    assert!(builder()
        .length_scales(Array1::from_vec(vec![1.0, 0.0]))
        .build()
        .is_err());
    assert!(builder().alpha(0.0).build().is_err());
    assert!(builder().max_neighbors(0).build().is_err());
    assert!(builder()
        .points(Array2::zeros((0, 2)))
        .values(Array1::zeros(0))
        .build()
        .is_err());

    let with = |method: FastKrigingMethod| builder().approximation_method(method);
    assert!(with(FastKrigingMethod::FixedRank(0)).build().is_err());
    assert!(with(FastKrigingMethod::Tapering(0.0)).build().is_err());
    assert!(with(FastKrigingMethod::Tapering(-1.0)).build().is_err());
    assert!(with(FastKrigingMethod::HODLR(0)).build().is_err());
    for tolerance in [0.0, -1e-3, 1.0, 2.0] {
        assert!(with(FastKrigingMethod::HODLR(4))
            .hodlr_tolerance(tolerance)
            .build()
            .is_err());
    }
    // inducing points: the count of the method, indices of sample points,
    // no repetition, and only for the fixed-rank method
    let fixed = || with(FastKrigingMethod::FixedRank(3));
    assert!(fixed().inducing_points(vec![0, 5, 9]).build().is_ok());
    assert!(fixed().inducing_points(vec![0, 5]).build().is_err());
    assert!(fixed().inducing_points(vec![0, 5, 16]).build().is_err());
    assert!(fixed().inducing_points(vec![0, 5, 5]).build().is_err());
    assert!(with(FastKrigingMethod::Local)
        .inducing_points(vec![0, 5, 9])
        .build()
        .is_err());
    // more inducing points than distinct sample points
    let repeated = Array2::from_shape_fn((16, 2), |(i, k)| ((i % 4) * (k + 1)) as f64);
    assert!(FastKrigingBuilder::<f64>::new()
        .points(repeated)
        .values(vals.clone())
        .approximation_method(FastKrigingMethod::FixedRank(6))
        .build()
        .is_err());

    // a trend needs enough points / neighbours, and points that identify it
    assert!(builder()
        .trend_function(TrendFunction::Quadratic)
        .max_neighbors(5)
        .build()
        .is_err());
    assert!(builder()
        .trend_function(TrendFunction::Custom(6))
        .build()
        .is_err());
    let on_a_line = Array2::from_shape_fn((16, 2), |(i, _)| i as f64 / 15.0);
    for method in ALL_METHODS {
        let result = FastKrigingBuilder::<f64>::new()
            .points(on_a_line.clone())
            .values(vals.clone())
            .trend_function(TrendFunction::Linear)
            .nugget(0.01)
            .approximation_method(method)
            .max_neighbors(16)
            .build();
        let message = result.expect_err("unidentified trend").to_string();
        assert!(message.contains("trend"), "{method:?}: {message}");
    }
}

#[test]
fn test_f32_support() {
    let pts = Array2::<f32>::from_shape_fn((9, 2), |(i, j)| {
        (if j == 0 { i % 3 } else { i / 3 }) as f32 * 0.5
    });
    let vals = Array1::<f32>::from_iter((0..9).map(|i| i as f32 * 0.1));

    let kriging = make_local_kriging(
        &pts.view(),
        &vals.view(),
        CovarianceFunction::Exponential,
        0.5_f32,
        4,
    )
    .expect("build f32");

    let q = Array2::<f32>::from_shape_vec((1, 2), vec![0.5, 0.5]).expect("shape");
    let pred = kriging.predict(&q.view()).expect("predict f32");
    // the query is the sample point 4
    assert!((pred.value[0] - 0.4).abs() < 1e-4);
}

/// Every method in single precision, against double precision.
#[test]
fn single_precision_follows_double_precision() {
    let array = halton_points(120, 2, 0);
    let values = field_values(&array);
    let queries = halton_points(8, 2, 400);
    let array32 = array.mapv(|v| v as f32);
    let values32 = values.mapv(|v| v as f32);
    let queries32 = queries.mapv(|v| v as f32);
    for method in [
        FastKrigingMethod::Local,
        FastKrigingMethod::FixedRank(15),
        FastKrigingMethod::Tapering(0.4),
        FastKrigingMethod::HODLR(12),
    ] {
        let double = FastKrigingBuilder::<f64>::new()
            .points(array.clone())
            .values(values.clone())
            .covariance_function(CovarianceFunction::Exponential)
            .length_scale(0.5)
            .nugget(0.01)
            .trend_function(TrendFunction::Linear)
            .approximation_method(method)
            .max_neighbors(20)
            .build()
            .expect("build")
            .predict(&queries.view())
            .expect("predict");
        let single = FastKrigingBuilder::<f32>::new()
            .points(array32.clone())
            .values(values32.clone())
            .covariance_function(CovarianceFunction::Exponential)
            .length_scale(0.5)
            .nugget(0.01)
            .trend_function(TrendFunction::Linear)
            .approximation_method(method)
            .max_neighbors(20)
            .build()
            .unwrap_or_else(|e| panic!("{method:?} in single precision: {e}"))
            .predict(&queries32.view())
            .expect("predict");
        // cond(K) <= n (σ² + nugget) / nugget = 1.2e4; single precision
        // carries 6e-8, the default HODLR tolerance is 100 ε = 1.2e-5
        for i in 0..8 {
            assert!(
                (f64::from(single.value[i]) - double.value[i]).abs() < 0.05,
                "{method:?}, query {i}: {} vs {}",
                single.value[i],
                double.value[i]
            );
            assert!((f64::from(single.variance[i]) - double.variance[i]).abs() < 0.05);
        }
    }
}

// --- size ---------------------------------------------------------------------

/// 3,000 sample points of a smooth function and 25 queries inside the data:
/// far beyond what the dense solve does in the time of a (debug) test.  The
/// predictions must be the function to a few percent of its range (about
/// 3.5) — a sanity bound, not an accuracy claim.
fn large_problem(
    method: FastKrigingMethod,
    covariance: CovarianceFunction,
    length_scale: f64,
) -> FastKriging<f64> {
    let array = halton_points(3000, 2, 0);
    let values = field_values(&array);
    let started = std::time::Instant::now();
    let kriging = FastKrigingBuilder::<f64>::new()
        .points(array)
        .values(values)
        .covariance_function(covariance)
        .length_scale(length_scale)
        .nugget(1e-2)
        .approximation_method(method)
        .max_neighbors(30)
        .hodlr_tolerance(1e-7)
        .build()
        .unwrap_or_else(|e| panic!("{method:?}: {e}"));
    let fitted = started.elapsed();
    let queries = halton_points(25, 2, 5000);
    let pred = kriging.predict(&queries.view()).expect("predict");
    let mut worst = 0.0_f64;
    for (i, row) in queries.rows().into_iter().enumerate() {
        let truth = field(&[row[0], row[1]]);
        worst = worst.max((pred.value[i] - truth).abs());
        assert!(pred.variance[i] >= 0.0 && pred.variance[i] < 1.0);
    }
    println!(
        "{method:?} on 3000 points: fit {fitted:.2?}, 25 predictions {:.2?}, worst error \
         {worst:.2e}",
        started.elapsed() - fitted
    );
    assert!(worst < 0.1, "{method:?}: worst error {worst}");
    kriging
}

#[test]
fn local_kriging_handles_3000_points() {
    large_problem(FastKrigingMethod::Local, CovarianceFunction::Matern32, 0.2);
}

#[test]
fn fixed_rank_kriging_handles_3000_points() {
    let kriging = large_problem(
        FastKrigingMethod::FixedRank(64),
        CovarianceFunction::Matern52,
        0.2,
    );
    assert_eq!(kriging.inducing_indices().map(<[usize]>::len), Some(64));
}

#[test]
fn tapered_kriging_handles_3000_points() {
    let kriging = large_problem(
        FastKrigingMethod::Tapering(0.08),
        CovarianceFunction::Matern32,
        0.2,
    );
    let (pairs, factor_entries) = kriging.taper_fill().expect("tapered model");
    // about n π range² ≈ 60 neighbours per point, and a factor far from dense
    assert!(pairs > 3000 * 20 && pairs < 3000 * 40, "{pairs} pairs");
    assert!(
        factor_entries < 3000 * 3001 / 2 / 8,
        "{factor_entries} entries in the factor"
    );
    println!("tapering: {pairs} coupled pairs, {factor_entries} entries in the factor");
}

/// A smooth covariance of long range, where the off-diagonal ranks are
/// small: the regime the hierarchical factorization is made for.  (For a
/// rough covariance of short range on points that fill the plane the ranks
/// at this size are 150 and more, and an unoptimized build needs several
/// times longer.)  The largest block, 1500 x 1500, is compressed by cross
/// approximation; the blocks below it explicitly.
#[test]
fn hodlr_kriging_handles_3000_points() {
    let kriging = large_problem(
        FastKrigingMethod::HODLR(48),
        CovarianceFunction::SquaredExponential,
        0.6,
    );
    let rank = kriging.hodlr_max_rank().expect("hodlr model");
    assert!(rank > 0 && rank < 1500 / 8, "rank {rank}");
    println!("hodlr: largest rank {rank}");
}
