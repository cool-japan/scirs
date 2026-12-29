//! Eigenvalues and eigenvectors of real symmetric matrices: Householder reduction to tridiagonal
//! form and the implicit QR iteration with Wilkinson's shift, as in Golub and Van Loan, *Matrix
//! Computations*.

use super::MatrixFunctionError;
use crate::ndarray::{Array1, Array2, ArrayView2};
use crate::numeric::{Float, NumAssign};

/// All eigenvalues of a real symmetric matrix, the smallest first, and the orthonormal eigenvectors
/// as the columns of a matrix
///
/// Of a matrix that is not symmetric the symmetric part `(a + a^T) / 2` is used. The element of an
/// eigenvector with the largest absolute value is positive.
///
/// # Errors
///
/// The matrix is not square, has values that are not finite, or the iteration does not converge.
///
/// # Example
///
/// ```
/// use scirs2_core::ndarray::array;
/// use scirs2_core::numeric::matrix_functions::symmetric_eigen;
///
/// let a = array![[2.0_f64, 1.0], [1.0, 2.0]];
/// let (values, vectors) = symmetric_eigen(&a.view()).expect("a finite square matrix");
/// assert!((values[0] - 1.0).abs() < 1e-14 && (values[1] - 3.0).abs() < 1e-14);
/// assert!((vectors[[0, 1]] - 0.5_f64.sqrt()).abs() < 1e-14);
/// ```
pub fn symmetric_eigen<F>(a: &ArrayView2<F>) -> Result<(Array1<F>, Array2<F>), MatrixFunctionError>
where
    F: Float + NumAssign,
{
    let (n, cols) = a.dim();
    if n != cols {
        return Err(MatrixFunctionError::NotSquare { rows: n, cols });
    }
    if a.iter().any(|x| !x.is_finite()) {
        return Err(MatrixFunctionError::NotFinite);
    }
    let largest = a.iter().fold(F::zero(), |m, x| m.max(x.abs()));
    if largest == F::zero() {
        return Ok((Array1::zeros(n), Array2::eye(n)));
    }

    // The squares of the elements must neither overflow nor vanish.
    let two = F::one() + F::one();
    let mut work: Vec<F> = Vec::with_capacity(n * n);
    for i in 0..n {
        work.extend((0..n).map(|j| (a[[i, j]] / largest + a[[j, i]] / largest) / two));
    }
    // The rows of `rows` become the eigenvectors.
    let (mut d, mut e, mut rows) = tridiagonal_form(&mut work, n);
    iterate(&mut d, &mut e, &mut rows, n)?;

    let mut order: Vec<usize> = (0..n).collect();
    order.sort_by(|&i, &j| d[i].partial_cmp(&d[j]).unwrap_or(std::cmp::Ordering::Equal));
    let values = Array1::from_iter(order.iter().map(|&i| d[i] * largest));
    let mut vectors = Array2::zeros((n, n));
    for (column, &i) in order.iter().enumerate() {
        let row = &rows[i * n..(i + 1) * n];
        let peak = row
            .iter()
            .fold(F::zero(), |m, &x| if x.abs() > m.abs() { x } else { m });
        let sign = if peak < F::zero() {
            -F::one()
        } else {
            F::one()
        };
        for (k, &x) in row.iter().enumerate() {
            vectors[[k, column]] = sign * x;
        }
    }
    Ok((values, vectors))
}

fn dot<F: Float>(a: &[F], b: &[F]) -> F {
    a.iter().zip(b).fold(F::zero(), |s, (&x, &y)| s + x * y)
}

/// Diagonal, elements beside it, and the transposed orthogonal factor `q^T` of `a = q t q^T`
fn tridiagonal_form<F: Float + NumAssign>(a: &mut [F], n: usize) -> (Vec<F>, Vec<F>, Vec<F>) {
    let two = F::one() + F::one();
    let mut e = vec![F::zero(); n.saturating_sub(1)];
    // Vectors `v` of the reflections `1 - v v^T`, for the rows from `k + 1`
    let mut reflections: Vec<Vec<F>> = Vec::with_capacity(n);
    for k in 0..n.saturating_sub(1) {
        let mut v: Vec<F> = a[k * n + k + 1..(k + 1) * n].to_vec();
        let scale = v.iter().fold(F::zero(), |m, x| m.max(x.abs()));
        if v.len() == 1 || v[1..].iter().all(|x| *x == F::zero()) {
            e[k] = v[0];
            reflections.push(Vec::new());
            continue;
        }
        v.iter_mut().for_each(|x| *x /= scale);
        let norm = dot(&v, &v).sqrt();
        let target = if v[0] > F::zero() { -norm } else { norm };
        e[k] = target * scale;
        v[0] -= target;
        let length = (dot(&v, &v) / two).sqrt();
        v.iter_mut().for_each(|x| *x /= length);

        // a := (1 - v v^T) a (1 - v v^T) = a - v w^T - w v^T
        let start = k + 1;
        let mut w: Vec<F> = (start..n)
            .map(|i| dot(&a[i * n + start..(i + 1) * n], &v))
            .collect();
        let half = dot(&w, &v) / two;
        w.iter_mut().zip(&v).for_each(|(x, &y)| *x -= half * y);
        for (i, (&vi, &wi)) in v.iter().zip(&w).enumerate() {
            let row = (start + i) * n;
            for ((x, &vj), &wj) in a[row + start..row + n].iter_mut().zip(&v).zip(&w) {
                *x -= vi * wj + wi * vj;
            }
        }
        reflections.push(v);
    }
    let d = (0..n).map(|i| a[i * n + i]).collect();

    let mut rows = vec![F::zero(); n * n];
    (0..n).for_each(|i| rows[i * n + i] = F::one());
    // q^T = h_last .. h_1 h_0; from the last one, only the rows and columns from `k + 1` change
    for (k, v) in reflections.iter().enumerate().rev() {
        if v.is_empty() {
            continue;
        }
        for i in k + 1..n {
            let row = &mut rows[i * n + k + 1..(i + 1) * n];
            let share = dot(row, v);
            row.iter_mut().zip(v).for_each(|(x, &y)| *x -= share * y);
        }
    }
    (d, e, rows)
}

/// Diagonalizes the tridiagonal matrix with the diagonal `d` and the elements `e` beside it, and
/// applies the rotations to the rows.
fn iterate<F: Float + NumAssign>(
    d: &mut [F],
    e: &mut [F],
    rows: &mut [F],
    n: usize,
) -> Result<(), MatrixFunctionError> {
    let two = F::one() + F::one();
    let mut left = 30 * n + 100;
    let mut high = n - 1;
    while high > 0 {
        for i in 0..high {
            let limit = F::epsilon() * (d[i].abs() + d[i + 1].abs()) + F::min_positive_value();
            if e[i].abs() <= limit {
                e[i] = F::zero();
            }
        }
        if e[high - 1] == F::zero() {
            high -= 1;
            continue;
        }
        if left == 0 {
            return Err(MatrixFunctionError::NoConvergence);
        }
        left -= 1;
        let mut low = high - 1;
        while low > 0 && e[low - 1] != F::zero() {
            low -= 1;
        }

        let last = e[high - 1];
        let half = (d[high - 1] - d[high]) / two;
        let root = half.hypot(last);
        let shift = d[high]
            - last
                * (last
                    / (if half < F::zero() {
                        half - root
                    } else {
                        half + root
                    }));
        let (mut x, mut z) = (d[low] - shift, e[low]);
        for k in low..high {
            let r = x.hypot(z);
            let (c, s) = if r == F::zero() {
                (F::one(), F::zero())
            } else {
                (x / r, z / r)
            };
            if k > low {
                e[k - 1] = r;
            }
            let (p, q, between) = (d[k], d[k + 1], e[k]);
            let change = s * (s * (q - p) + two * c * between);
            d[k] = p + change;
            d[k + 1] = q - change;
            e[k] = c * s * (q - p) + (c * c - s * s) * between;
            if k + 1 < high {
                x = e[k];
                z = s * e[k + 1];
                e[k + 1] *= c;
            }
            let (head, tail) = rows.split_at_mut((k + 1) * n);
            for (u, v) in head[k * n..].iter_mut().zip(&mut tail[..n]) {
                let (old_u, old_v) = (*u, *v);
                *u = c * old_u + s * old_v;
                *v = c * old_v - s * old_u;
            }
        }
    }
    Ok(())
}
