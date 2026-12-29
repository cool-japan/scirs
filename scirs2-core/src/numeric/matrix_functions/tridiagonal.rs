//! The largest eigenvalues of a symmetric tridiagonal matrix

use super::MatrixFunctionError;

/// Number of eigenvalues above `x`, from the signs of the pivots of `t - x`
fn count_above(diagonal: &[f64], off_diagonal: &[f64], x: f64, tiny: f64) -> usize {
    let mut pivot = 1.0;
    let mut count = 0;
    for (i, d) in diagonal.iter().enumerate() {
        let square = if i == 0 {
            0.0
        } else {
            off_diagonal[i - 1].powi(2)
        };
        pivot = d - x - square / pivot;
        if pivot.abs() < tiny {
            pivot = -tiny;
        }
        count += usize::from(pivot > 0.0);
    }
    count
}

/// Solves `(t - x) y = b` in place, by elimination with row exchanges
fn solve_shifted(diagonal: &[f64], off_diagonal: &[f64], x: f64, tiny: f64, b: &mut [f64]) {
    let n = diagonal.len();
    // Rows of the upper triangular factor: the diagonal and the two elements right of it
    let mut upper = vec![[0.0; 3]; n];
    let off = |i: usize| off_diagonal.get(i).copied().unwrap_or(0.0);
    let mut row = [diagonal[0] - x, off(0), 0.0];
    for i in 0..n {
        if i + 1 < n {
            let mut next = [off(i), diagonal[i + 1] - x, off(i + 1)];
            if next[0].abs() > row[0].abs() {
                std::mem::swap(&mut row, &mut next);
                b.swap(i, i + 1);
            }
            if row[0].abs() < tiny {
                row[0] = tiny;
            }
            let factor = next[0] / row[0];
            b[i + 1] -= factor * b[i];
            upper[i] = row;
            row = [next[1] - factor * row[1], next[2] - factor * row[2], 0.0];
        } else {
            if row[0].abs() < tiny {
                row[0] = tiny;
            }
            upper[i] = row;
        }
    }
    for i in (0..n).rev() {
        let after = |k: usize| b.get(i + k).copied().unwrap_or(0.0);
        b[i] = (b[i] - upper[i][1] * after(1) - upper[i][2] * after(2)) / upper[i][0];
    }
}

/// The `k` largest eigenvalues of a symmetric tridiagonal matrix, the largest first, and an
/// eigenvector of length one for each
///
/// The eigenvalues are found by bisection and the vectors by inverse iteration, in `O(k^2 n)`
/// operations; the element of a vector with the largest absolute value is positive.
///
/// # Errors
///
/// `off_diagonal` is not shorter by one than `diagonal`, `k` is larger than the matrix, or a value
/// is not finite.
///
/// # Example
///
/// ```
/// use scirs2_core::numeric::matrix_functions::tridiagonal_largest_eigen;
///
/// // The eigenvalues of this matrix are 2 - 2 cos(j pi / 4).
/// let pairs = tridiagonal_largest_eigen(&[2.0; 3], &[-1.0; 2], 2).expect("a finite matrix");
/// assert!((pairs[0].0 - 2.0 - 2.0_f64.sqrt()).abs() < 1e-14 && (pairs[1].0 - 2.0).abs() < 1e-14);
/// assert!((pairs[0].1[1] - 0.5_f64.sqrt()).abs() < 1e-14);
/// ```
pub fn tridiagonal_largest_eigen(
    diagonal: &[f64],
    off_diagonal: &[f64],
    k: usize,
) -> Result<Vec<(f64, Vec<f64>)>, MatrixFunctionError> {
    let n = diagonal.len();
    if off_diagonal.len() + 1 != n.max(1) || k > n {
        let (rows, cols) = (n, off_diagonal.len() + 1);
        return Err(MatrixFunctionError::NotSquare { rows, cols });
    }
    if !diagonal.iter().chain(off_diagonal).all(|x| x.is_finite()) {
        return Err(MatrixFunctionError::NotFinite);
    }
    if k == 0 {
        return Ok(Vec::new());
    }
    let off = |i: usize| off_diagonal.get(i).map_or(0.0, |x| x.abs());
    let radius = |i: usize| off(i) + if i == 0 { 0.0 } else { off(i - 1) };
    let bound = |sign: f64| {
        (0..n)
            .map(|i| sign * diagonal[i] + radius(i))
            .fold(f64::NEG_INFINITY, f64::max)
    };
    let (lowest, highest) = (-bound(-1.0), bound(1.0));
    let size = lowest.abs().max(highest.abs()).max(f64::MIN_POSITIVE);
    let tiny = (f64::EPSILON * f64::EPSILON * size).max(f64::MIN_POSITIVE);
    let margin = 4.0 * f64::EPSILON * size;

    let mut pairs: Vec<(f64, Vec<f64>)> = Vec::with_capacity(k);
    for index in 0..k {
        let mut low = lowest - margin;
        let mut high = pairs.last().map_or(highest, |pair| pair.0) + margin;
        loop {
            let middle = low + 0.5 * (high - low);
            if middle <= low || middle >= high || high - low <= f64::EPSILON * middle.abs() {
                break;
            }
            if count_above(diagonal, off_diagonal, middle, tiny) > index {
                low = middle;
            } else {
                high = middle;
            }
        }
        let value = low + 0.5 * (high - low);
        // A start without a symmetry, so that it has a part along every eigenvector
        let mut state = 0x9E37_79B9_7F4A_7C15_u64.wrapping_mul(index as u64 + 1);
        let mut vector: Vec<f64> = (0..n)
            .map(|_| {
                state ^= state << 13;
                state ^= state >> 7;
                state ^= state << 17;
                (state >> 11) as f64 / (1_u64 << 53) as f64 - 0.5
            })
            .collect();
        for _ in 0..4 {
            solve_shifted(diagonal, off_diagonal, value, tiny, &mut vector);
            for _ in 0..2 {
                let largest = vector.iter().fold(0.0_f64, |m, x| m.max(x.abs()));
                vector.iter_mut().for_each(|x| *x /= largest);
                for (_, other) in &pairs {
                    let part: f64 = vector.iter().zip(other).map(|(x, y)| x * y).sum();
                    vector
                        .iter_mut()
                        .zip(other)
                        .for_each(|(x, y)| *x -= part * y);
                }
            }
            let norm = vector.iter().map(|x| x * x).sum::<f64>().sqrt();
            vector.iter_mut().for_each(|x| *x /= norm);
        }
        let peak = vector
            .iter()
            .fold(0.0_f64, |m, x| if x.abs() > m.abs() { *x } else { m });
        vector.iter_mut().for_each(|x| *x *= peak.signum());
        if vector.iter().any(|x| !x.is_finite()) {
            return Err(MatrixFunctionError::NoConvergence);
        }
        pairs.push((value, vector));
    }
    Ok(pairs)
}
