//! Trace of the square root of a product of two covariance matrices
//!
//! For positive semi-definite `A = K Kᵀ` and `B = L Lᵀ` the eigenvalues of `A B` are the squares
//! of the singular values of `Kᵀ L`, therefore `Tr √(A B)` is the sum of these singular values.
//! Taking them from `Kᵀ L`, and not from the eigenvalues of a product of the matrices, keeps full
//! accuracy for singular covariances, which are the rule when there are fewer samples than
//! features.

use crate::error::{MetricsError, Result};

/// Square matrix, stored by rows
pub(crate) struct Covariance<'a> {
    pub(crate) name: &'a str,
    pub(crate) values: Vec<f64>,
}

/// `Tr √(A B)` of two symmetric positive semi-definite `n x n` matrices
pub(crate) fn trace_sqrt_product(n: usize, a: Covariance, b: Covariance) -> Result<f64> {
    let k = factor(n, a)?;
    let l = factor(n, b)?;
    // One row for each column of the smaller factor
    let (short, long) = if k.len() <= l.len() { (k, l) } else { (l, k) };
    let mut product: Vec<Vec<f64>> = short
        .iter()
        .map(|x| long.iter().map(|y| dot(x, y)).collect())
        .collect();
    let largest = product
        .iter()
        .flatten()
        .fold(0.0, |m: f64, v| m.max(v.abs()));
    if largest == 0.0 {
        return Ok(0.0);
    }
    for v in product.iter_mut().flatten() {
        *v /= largest;
    }
    let (diagonal, upper) = bidiagonalize(product);
    Ok(largest * sum_of_singular_values(&diagonal, &upper))
}

fn dot(x: &[f64], y: &[f64]) -> f64 {
    // Eight independent sums, so that the compiler can use vector instructions
    let mut sums = [0.0; 8];
    let (x8, y8) = (x.chunks_exact(8), y.chunks_exact(8));
    let rest: f64 = x8
        .remainder()
        .iter()
        .zip(y8.remainder())
        .map(|(a, b)| a * b)
        .sum();
    for (a, b) in x8.zip(y8) {
        for i in 0..8 {
            sums[i] += a[i] * b[i];
        }
    }
    sums.iter().sum::<f64>() + rest
}

/// Columns `l` with `Σ l lᵀ = A` (Cholesky factorization with complete pivoting), as many as the
/// numerical rank
fn factor(n: usize, matrix: Covariance) -> Result<Vec<Vec<f64>>> {
    let Covariance { name, values: a } = matrix;
    let invalid = |what: &str| MetricsError::InvalidInput(format!("{name} {what}"));
    if a.iter().any(|v| !v.is_finite()) {
        return Err(invalid("contains NaN or infinite values"));
    }
    let largest = a.iter().fold(0.0, |m: f64, v| m.max(v.abs()));
    for i in 0..n {
        for j in 0..i {
            if (a[i * n + j] - a[j * n + i]).abs() > 1e-6 * largest {
                return Err(invalid("is not symmetric"));
            }
        }
    }
    let mut rest: Vec<f64> = (0..n).map(|i| a[i * n + i]).collect();
    let tolerance = n as f64 * f64::EPSILON * largest;
    let mut columns: Vec<Vec<f64>> = Vec::new();
    while columns.len() < n {
        let (pivot, value) =
            rest.iter().enumerate().fold(
                (0, f64::NEG_INFINITY),
                |m, (i, &v)| if v > m.1 { (i, v) } else { m },
            );
        // What is left is noise when it is not larger than the rounding errors, which show as
        // negative numbers on the diagonal.
        let negative = rest.iter().fold(0.0, |m: f64, &v| m.max(-v));
        if value <= tolerance.max(negative) {
            break;
        }
        let root = value.sqrt();
        let mut column: Vec<f64> = (0..n)
            .map(|i| 0.5 * (a[i * n + pivot] + a[pivot * n + i]))
            .collect();
        for earlier in &columns {
            let factor = earlier[pivot];
            for (c, e) in column.iter_mut().zip(earlier) {
                *c -= factor * e;
            }
        }
        for (i, c) in column.iter_mut().enumerate() {
            *c /= root;
            rest[i] -= *c * *c;
        }
        rest[pivot] = 0.0;
        columns.push(column);
    }
    if rest.iter().any(|&v| v < -1e-5 * largest) {
        return Err(invalid("is not positive semi-definite"));
    }
    // A positive semi-definite matrix with a diagonal of zeros is zero.
    if columns.is_empty() && largest > tolerance {
        return Err(invalid("is not positive semi-definite"));
    }
    Ok(columns)
}

/// Diagonal and upper diagonal of the bidiagonal matrix `Uᵀ M V` for orthogonal `U`, `V`
///
/// `M` has at least as many columns as rows. The transposed matrix is reduced in the order
/// right, left, right, ..., which works on whole rows.
fn bidiagonalize(mut m: Vec<Vec<f64>>) -> (Vec<f64>, Vec<f64>) {
    let rows = m.len();
    let columns = m[0].len();
    let (mut diagonal, mut upper) = (Vec::with_capacity(rows), Vec::with_capacity(rows));
    for i in 0..rows {
        // Reflection of the columns i.. that clears row i to the right of the diagonal
        let (head, tail) = m.split_at_mut(i + 1);
        let row = &mut head[i][i..columns];
        let (value, scale) = reflection(row);
        diagonal.push(value);
        if scale != 0.0 {
            for other in tail.iter_mut() {
                let other = &mut other[i..columns];
                let factor = scale * dot(row, other);
                for (o, r) in other.iter_mut().zip(row.iter()) {
                    *o -= factor * r;
                }
            }
        }
        if tail.is_empty() {
            break;
        }
        // Reflection of the rows i + 1.. that clears column i below the first of them
        let mut column: Vec<f64> = tail.iter().map(|r| r[i]).collect();
        let (value, scale) = reflection(&mut column);
        upper.push(value);
        if scale != 0.0 {
            let mut products = vec![0.0; columns - i - 1];
            for (c, r) in column.iter().zip(tail.iter()) {
                for (p, v) in products.iter_mut().zip(&r[i + 1..]) {
                    *p += c * v;
                }
            }
            for (c, r) in column.iter().zip(tail.iter_mut()) {
                let factor = scale * c;
                for (p, v) in products.iter().zip(&mut r[i + 1..]) {
                    *v -= factor * p;
                }
            }
        }
    }
    (diagonal, upper)
}

/// Turns `x` into the vector `v` of the reflection `1 - s v vᵀ` that maps `x` to `(value, 0, ...)`;
/// gives `(value, s)`.
fn reflection(x: &mut [f64]) -> (f64, f64) {
    let size = x.iter().fold(0.0, |m: f64, v| m.max(v.abs()));
    if size == 0.0 {
        return (0.0, 0.0);
    }
    for v in x.iter_mut() {
        *v /= size;
    }
    let norm = dot(x, x).sqrt();
    let value = if x[0] > 0.0 { -norm } else { norm };
    x[0] -= value;
    (value * size, 2.0 / dot(x, x))
}

/// Sum of the singular values of a bidiagonal matrix
///
/// They are the positive eigenvalues of the symmetric tridiagonal matrix with zeros on the
/// diagonal and `d₁, e₁, d₂, e₂, ...` beside it. Each is found by bisection with Sturm counts, so
/// there is no iteration that could fail to converge.
fn sum_of_singular_values(diagonal: &[f64], upper: &[f64]) -> f64 {
    let mut squares = Vec::with_capacity(2 * diagonal.len());
    for (i, d) in diagonal.iter().enumerate() {
        squares.push(d * d);
        if let Some(e) = upper.get(i) {
            squares.push(e * e);
        }
    }
    // Number of eigenvalues below x, for x > 0
    let below = |x: f64| -> usize {
        let mut q = -x;
        let mut count = 1;
        for &s in &squares {
            if q == 0.0 {
                q = f64::MIN_POSITIVE;
            }
            q = -x - s / q;
            count += usize::from(q < 0.0);
        }
        count
    };
    let n = diagonal.len();
    let bound = 2.0 * squares.iter().fold(0.0, |m: f64, &s| m.max(s)).sqrt();
    let smallest = bound * f64::EPSILON * 1e-3;
    // The singular value number k from below is in (low[k], high[k]].
    let mut low = vec![0.0; n];
    let mut high = vec![bound; n];
    let mut sum = 0.0;
    for k in (0..n).rev() {
        let (mut a, mut b): (f64, f64) = (low[k], high[k]);
        while b - a > 2.0 * f64::EPSILON * b && b > smallest {
            let middle = 0.5 * (a + b);
            // n eigenvalues are not positive.
            let found = below(middle).saturating_sub(n);
            if found > k {
                b = middle;
            } else {
                a = middle;
            }
            for (j, l) in low.iter_mut().enumerate().take(k) {
                if j >= found {
                    *l = l.max(middle);
                }
            }
            for h in high.iter_mut().take(found.min(k)) {
                *h = h.min(middle);
            }
        }
        sum += 0.5 * (a + b);
    }
    sum
}
