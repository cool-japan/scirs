//! Determinants and linear equations of small matrices
//!
//! A comparison of a determinant with a fixed number says nothing about singularity, because the
//! determinant of a matrix of size `n` grows with the `n`-th power of the unit: `1e-8 * I` is as
//! regular as `I`. The functions here compare it with the terms of its sum, so that the answer
//! does not depend on the units of rows and columns.

use num_traits::Float;

/// Is `sum` nothing but rounding errors of terms whose absolute values add up to `size`?
fn vanishes<F: Float>(sum: F, size: F) -> bool {
    let factor = F::from(16.0).unwrap_or_else(F::one);
    let limit = factor * F::epsilon() * size;
    sum.abs() <= limit || sum.is_nan() || limit.is_nan()
}

/// Determinant of a 2x2 matrix, or `None` if it cannot be told from zero
///
/// ```
/// use scirs2_core::numeric::small_matrix::det2;
///
/// assert_eq!(det2([[1e-9, 0.0], [0.0, 1e-9_f64]]), Some(1e-9 * 1e-9));
/// assert_eq!(det2([[0.1, 0.3], [0.2, 0.6_f64]]), None);
/// ```
pub fn det2<F: Float>(m: [[F; 2]; 2]) -> Option<F> {
    let (p, q) = (m[0][0] * m[1][1], m[0][1] * m[1][0]);
    let det = p - q;
    (!vanishes(det, p.abs() + q.abs())).then_some(det)
}

/// Determinant of a 3x3 matrix, or `None` if it cannot be told from zero
///
/// ```
/// use scirs2_core::numeric::small_matrix::det3;
///
/// let singular = [[0.1, 0.2, 0.3], [0.4, 0.5, 0.6], [0.7, 0.8, 0.9_f64]];
/// assert_eq!(det3(singular), None);
/// assert_eq!(det3(singular.map(|row| row.map(|x| 1e10 * x))), None);
/// ```
pub fn det3<F: Float>(m: [[F; 3]; 3]) -> Option<F> {
    let mut det = F::zero();
    let mut size = F::zero();
    for (i, j, k) in [(0, 1, 2), (1, 2, 0), (2, 0, 1)] {
        let (p, q) = (m[1][j] * m[2][k], m[1][k] * m[2][j]);
        det = det + m[0][i] * (p - q);
        size = size + m[0][i].abs() * (p.abs() + q.abs());
    }
    (!vanishes(det, size)).then_some(det)
}

/// Solves `a x = b` for a matrix `a` of size `n` and any number of right-hand sides, the columns of
/// `b`, by elimination with partial pivoting. Both are given and returned row by row.
///
/// The answer is `None` if a pivot cannot be told from zero, or if the lengths do not fit.
///
/// ```
/// use scirs2_core::numeric::small_matrix::solve;
///
/// let a = [0.0, 2e-20, 1e-20, 0.0_f64];
/// let x = solve(2, &a, &[4e-20, 3e-20]).expect("a regular matrix");
/// assert!((x[0] - 3.0).abs() < 1e-15 && (x[1] - 2.0).abs() < 1e-15);
/// assert_eq!(solve(2, &[0.1, 0.3, 0.2, 0.6], &[1.0, 1.0]), None);
/// ```
pub fn solve<F: Float>(n: usize, a: &[F], b: &[F]) -> Option<Vec<F>> {
    if n == 0 || a.len() != n * n || b.len() % n != 0 {
        return None;
    }
    let columns = b.len() / n;
    let mut a = a.to_vec();
    let mut x = b.to_vec();
    // Sum of the absolute values of all terms that make up an element
    let mut size: Vec<F> = a.iter().map(|v| v.abs()).collect();
    for i in 0..n {
        let mut pivot = i;
        for k in i + 1..n {
            if a[k * n + i].abs() > a[pivot * n + i].abs() {
                pivot = k;
            }
        }
        if vanishes(a[pivot * n + i], size[pivot * n + i]) {
            return None;
        }
        for j in 0..n {
            a.swap(i * n + j, pivot * n + j);
            size.swap(i * n + j, pivot * n + j);
        }
        for j in 0..columns {
            x.swap(i * columns + j, pivot * columns + j);
        }
        for k in i + 1..n {
            let factor = a[k * n + i] / a[i * n + i];
            for j in i + 1..n {
                let term = factor * a[i * n + j];
                a[k * n + j] = a[k * n + j] - term;
                size[k * n + j] = size[k * n + j] + term.abs();
            }
            for j in 0..columns {
                x[k * columns + j] = x[k * columns + j] - factor * x[i * columns + j];
            }
        }
    }
    for i in (0..n).rev() {
        for j in 0..columns {
            let mut sum = x[i * columns + j];
            for k in i + 1..n {
                sum = sum - a[i * n + k] * x[k * columns + j];
            }
            x[i * columns + j] = sum / a[i * n + i];
        }
    }
    Some(x)
}

/// Inverse of a matrix of size `n`, row by row, or `None` as for [`solve`]
///
/// ```
/// use scirs2_core::numeric::small_matrix::inverse;
///
/// assert_eq!(inverse(2, &[2e-20, 0.0, 0.0, 4e20]), Some(vec![5e19, 0.0, 0.0, 2.5e-21]));
/// ```
pub fn inverse<F: Float>(n: usize, a: &[F]) -> Option<Vec<F>> {
    let mut identity = vec![F::zero(); n * n];
    for i in 0..n {
        identity[i * n + i] = F::one();
    }
    solve(n, a, &identity)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn units_do_not_matter() {
        // mpmath: det [[2, -1, 0.5], [1, 3, -2], [0, 4, 1]] = 25
        let m = [[2.0, -1.0, 0.5], [1.0, 3.0, -2.0], [0.0, 4.0, 1.0_f64]];
        for unit in [1e-90, 1e-8, 1.0, 1e90] {
            let det = det3(m.map(|row| row.map(|x| unit * x))).expect("regular");
            assert!((det / unit.powi(3) - 25.0).abs() < 1e-12);
        }
        // A unit for each column
        let det = det3(m.map(|r| [r[0] * 1e-12, r[1] * 1e12, r[2]])).expect("regular");
        assert!((det - 25.0).abs() < 1e-12);
    }

    #[test]
    fn inverse_of_the_hilbert_matrix() {
        // The elements of the inverse are integers
        let hilbert: Vec<f64> = (0..9).map(|k| 1.0 / (k / 3 + k % 3 + 1) as f64).collect();
        let expected = [9.0, -36.0, 30.0, -36.0, 192.0, -180.0, 30.0, -180.0, 180.0];
        for unit in [1e-150, 1.0, 1e150] {
            let scaled: Vec<f64> = hilbert.iter().map(|x| x * unit).collect();
            let found = inverse(3, &scaled).expect("regular");
            for (x, y) in found.iter().zip(expected) {
                assert!((x * unit - y).abs() < 1e-11, "{found:?}");
            }
        }
        let singular: Vec<f64> = (0..16).map(|k| 0.1 * f64::from(k)).collect();
        assert_eq!(inverse(4, &singular), None);
        assert_eq!(solve(2, &[1.0; 3], &[1.0; 2]), None);
    }

    #[test]
    fn products_of_vectors_are_singular() {
        let (u, v) = ([0.1, 0.7, -0.3], [1.1, 0.9, 1.3_f64]);
        for unit in [1e-20, 1.0, 1e20] {
            assert_eq!(det3(u.map(|x| v.map(|y| x * y * unit))), None);
            assert_eq!(
                det2([u[0], u[1]].map(|x| [x * v[0] * unit, x * v[1] * unit])),
                None
            );
        }
        assert_eq!(det2([[f64::NAN, 0.0], [0.0, 1.0]]), None);
        assert_eq!(det2([[0.0_f32; 2]; 2]), None);
    }
}
