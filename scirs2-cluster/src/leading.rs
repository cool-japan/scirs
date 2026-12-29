//! Leading eigenvectors and singular vectors for the spectral methods

use crate::error::{ClusteringError, Result};
use scirs2_core::ndarray::{s, Array1, Array2, ArrayView1, ArrayView2, Axis};
use scirs2_core::random::{seeded_rng, Distribution, StandardNormal};
use scirs2_linalg::{eigh, inv, svd};

/// Eigenvectors of a symmetric matrix that belong to the `k` largest eigenvalues, as columns, the
/// largest first. Large negative eigenvalues do not count.
pub(crate) fn leading_eigenvectors(a: ArrayView2<f64>, k: usize) -> Result<Array2<f64>> {
    let (values, vectors) = eigh(&a, None)?;
    let mut order: Vec<usize> = (0..values.len()).collect();
    order.sort_by(|&i, &j| values[j].total_cmp(&values[i]));
    order.truncate(k);
    Ok(vectors.select(Axis(1), &order))
}

/// The `k` largest singular values with their vectors: `(U, s, Vt)` of the shapes `(m, k)`, `(k,)`
/// and `(k, n)`; fewer if the matrix is smaller.
///
/// Of a large matrix and a small `k` a random subspace is iterated until the vectors are exact to
/// about ten digits; everything else is the full decomposition.
pub(crate) fn leading_svd(
    x: ArrayView2<f64>,
    k: usize,
    seed: u64,
) -> Result<(Array2<f64>, Array1<f64>, Array2<f64>)> {
    let smaller = x.nrows().min(x.ncols());
    let k = k.min(smaller);
    if k == 0 {
        return Err(ClusteringError::ComputationError("Zero components".into()));
    }
    let width = k + 10;
    if smaller > 200 && 4 * width < smaller {
        if let Some(found) = iterate_subspace(x, k, width, seed)? {
            return Ok(found);
        }
    }
    let (u, values, vt) = svd(&x, false, None)?;
    Ok(truncate(u, values, vt, k))
}

fn truncate(
    u: Array2<f64>,
    values: Array1<f64>,
    vt: Array2<f64>,
    k: usize,
) -> (Array2<f64>, Array1<f64>, Array2<f64>) {
    (
        u.slice_move(s![.., ..k]),
        values.slice_move(s![..k]),
        vt.slice_move(s![..k, ..]),
    )
}

/// `None` if the subspace has not converged
#[allow(clippy::type_complexity)]
fn iterate_subspace(
    x: ArrayView2<f64>,
    k: usize,
    width: usize,
    seed: u64,
) -> Result<Option<(Array2<f64>, Array1<f64>, Array2<f64>)>> {
    let mut rng = scirs2_core::random::seeded_rng(seed);
    let mut q =
        Array2::from_shape_simple_fn((x.ncols(), width), || StandardNormal.sample(&mut rng));
    for _ in 0..50 {
        orthonormalize(&mut q);
        let mut left = x.dot(&q);
        orthonormalize(&mut left);
        let (small_u, values, vt) = svd(&left.t().dot(&x).view(), false, None)?;
        let (small_u, values, vt) = truncate(small_u, values, vt, k);
        let u = left.dot(&small_u);
        let residual = x.dot(&vt.t()) - &u * &values;
        let largest = residual.iter().fold(0.0_f64, |m, r| m.max(r.abs()));
        if largest <= 1e-10 * values[0] {
            return Ok(Some((u, values, vt)));
        }
        q = x.t().dot(&left);
    }
    Ok(None)
}

/// Orthonormal columns by Gram and Schmidt, twice for each column. A column that depends on the
/// ones before becomes zero.
fn orthonormalize(a: &mut Array2<f64>) {
    for j in 0..a.ncols() {
        let before = a.column(j).dot(&a.column(j)).sqrt();
        for _ in 0..2 {
            for i in 0..j {
                let (known, mut column) = a.multi_slice_mut((s![.., i], s![.., j]));
                let share = known.dot(&column);
                column.scaled_add(-share, &known);
            }
        }
        let norm = a.column(j).dot(&a.column(j)).sqrt();
        let scale = if norm > 1e-13 * before {
            1.0 / norm
        } else {
            0.0
        };
        a.column_mut(j).mapv_inplace(|x| x * scale);
    }
}

/// Expresses every sample by the others: the `C` that minimizes
/// `weight / 2 ||X - X C||^2 + ridge / 2 ||C||^2 + g(C)` with a diagonal of zeros, by ADMM. `gram` is
/// the matrix of the inner products of the samples, `shrink` the proximal step of `g / rho`.
///
/// Returns `C`, whose diagonal is zero, and its copy `Z` after the last proximal step.
pub(crate) fn self_expression(
    gram: ArrayView2<f64>,
    weight: f64,
    ridge: f64,
    rho: f64,
    (max_iter, tol): (usize, f64),
    shrink: impl Fn(Array2<f64>) -> Result<Array2<f64>>,
) -> Result<(Array2<f64>, Array2<f64>)> {
    let n = gram.nrows();
    let target = &gram * weight;
    let system = &target + &(Array2::<f64>::eye(n) * (ridge + rho));
    let inverse = inv(&system.view(), None)?;
    let mut c = Array2::<f64>::zeros((n, n));
    let mut z = Array2::<f64>::zeros((n, n));
    let mut u = Array2::<f64>::zeros((n, n));
    for _ in 0..max_iter {
        c = inverse.dot(&(&target + &((&z - &u) * rho)));
        for (j, mut column) in c.axis_iter_mut(Axis(1)).enumerate() {
            // The minimum of the quadratic part among the columns with a zero at `j`
            let share = column[j] / inverse[[j, j]];
            column.scaled_add(-share, &inverse.column(j));
            column[j] = 0.0;
        }
        let next = shrink(&c + &u)?;
        let gap = &c - &next;
        let step = (&next - &z).mapv(|x| x * x).sum().sqrt();
        u += &gap;
        z = next;
        if gap.mapv(|x| x * x).sum().sqrt() < tol && rho * step < tol {
            break;
        }
    }
    Ok((c, z))
}

/// K-means of the rows: the best of ten starts with well separated centres (k-means++). A single
/// start often joins two clusters and divides a third.
///
/// The clusters are numbered in the order of their first rows.
pub(crate) fn kmeans_labels(
    features: ArrayView2<f64>,
    k: usize,
    max_iter: usize,
    seed: u64,
) -> Vec<usize> {
    let n = features.nrows();
    let k = k.min(n);
    if k == 0 {
        return vec![0; n];
    }
    let mut rng = seeded_rng(seed);
    let distance = |i: usize, centre: ArrayView1<f64>| -> f64 {
        let row = features.row(i);
        row.iter().zip(centre).map(|(a, b)| (a - b).powi(2)).sum()
    };
    let mut best = (f64::INFINITY, vec![0; n]);
    for _ in 0..10 {
        let mut centres = Array2::<f64>::zeros((k, features.ncols()));
        let mut nearest = vec![f64::INFINITY; n];
        for j in 0..k {
            let total: f64 = nearest.iter().sum();
            let first = ((rng.random::<f64>() * n as f64) as usize).min(n - 1);
            let mut chosen = first;
            if j > 0 && total > 0.0 {
                let mut rest = rng.random::<f64>() * total;
                for (i, d) in nearest.iter().enumerate().filter(|(_, d)| **d > 0.0) {
                    chosen = i;
                    rest -= d;
                    if rest <= 0.0 {
                        break;
                    }
                }
            }
            centres.row_mut(j).assign(&features.row(chosen));
            for (i, d) in nearest.iter_mut().enumerate() {
                *d = d.min(distance(i, centres.row(j)));
            }
        }
        let mut labels = vec![usize::MAX; n];
        let mut inertia = 0.0;
        for _ in 0..max_iter.max(1) {
            let mut changed = false;
            inertia = 0.0;
            for (i, label) in labels.iter_mut().enumerate() {
                let (mut closest, mut smallest) = (0, f64::INFINITY);
                for (j, centre) in centres.outer_iter().enumerate() {
                    let d = distance(i, centre);
                    if d < smallest {
                        (closest, smallest) = (j, d);
                    }
                }
                changed |= *label != closest;
                *label = closest;
                inertia += smallest;
            }
            if !changed {
                break;
            }
            for (j, mut centre) in centres.outer_iter_mut().enumerate() {
                let members: Vec<usize> = (0..n).filter(|&i| labels[i] == j).collect();
                if let Some(mean) = features.select(Axis(0), &members).mean_axis(Axis(0)) {
                    centre.assign(&mean);
                }
            }
        }
        if inertia < best.0 {
            best = (inertia, labels);
        }
    }
    let mut names = Vec::new();
    for label in &mut best.1 {
        let known = names.iter().position(|name| name == label);
        *label = known.unwrap_or_else(|| {
            names.push(*label);
            names.len() - 1
        });
    }
    best.1
}

/// Gives every cluster of columns the number of the cluster of rows with which it forms the block of
/// the largest mean, one to one, the clearest block first.
pub(crate) fn match_columns(x: ArrayView2<f64>, rows: &[usize], cols: &mut [usize], k: usize) {
    let mut sums = Array2::<f64>::zeros((k, k));
    let mut counts = Array2::<f64>::zeros((k, k));
    for ((i, j), value) in x.indexed_iter() {
        sums[[rows[i], cols[j]]] += value;
        counts[[rows[i], cols[j]]] += 1.0;
    }
    let mean = |r: usize, c: usize| match counts[[r, c]] {
        0.0 => f64::NEG_INFINITY,
        count => sums[[r, c]] / count,
    };
    let mut pairs: Vec<(usize, usize)> = (0..k * k).map(|p| (p / k, p % k)).collect();
    pairs.sort_by(|a, b| mean(b.0, b.1).total_cmp(&mean(a.0, a.1)));
    let mut names = vec![usize::MAX; k];
    for (r, c) in pairs {
        if names[c] == usize::MAX && !names.contains(&r) {
            names[c] = r;
        }
    }
    for col in cols {
        *col = names[*col];
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use scirs2_core::ndarray::array;

    /// `numpy.linalg.svd`
    #[test]
    fn singular_values() {
        let small = Array2::from_shape_fn((30, 20), |(i, j)| {
            ((i * j) as f64 + 0.7 * i as f64).sin() + 0.01 * j as f64
        });
        let large = Array2::from_shape_fn((400, 300), |(i, j)| {
            let block = if i / 100 == j / 75 { 2.0 } else { 0.0 };
            ((i * j) as f64 + 0.7 * i as f64).sin() + block
        });
        for (x, expected) in [
            (
                small,
                [5.758631250560955, 5.627541097774398, 5.388748301051833],
            ),
            (
                large,
                [174.55740504520517, 174.45598975678317, 173.3436002023095],
            ),
        ] {
            let (u, values, vt) = leading_svd(x.view(), 3, 7).expect("svd");
            for (found, expected) in values.iter().zip(expected) {
                assert!((found - expected).abs() < 1e-9 * expected, "{values}");
            }
            let residual = x.dot(&vt.t()) - &u * &values;
            assert!(residual.iter().all(|r| r.abs() < 1e-8 * values[0]));
        }
    }

    #[test]
    fn negative_eigenvalues_do_not_lead() {
        // The eigenvalues are -3 and 1.
        let vectors =
            leading_eigenvectors(array![[-1.0, 2.0], [2.0, -1.0]].view(), 1).expect("eigh");
        assert!(
            (vectors[[0, 0]] - vectors[[1, 0]]).abs() < 1e-12,
            "{vectors}"
        );
    }
}
