//! Decompositions of the small dense matrices that the projection methods solve.

use crate::error::{SparseError, SparseResult};
use scirs2_core::ndarray::Array2;
use scirs2_core::numeric::{Complex, Float};

const MAX_SWEEPS: usize = 60;

/// A rotation `(c, s)` that makes the columns with the inner products
/// `a = (x, x)`, `b = (y, y)`, `g = (x, y)` orthogonal.
fn jacobi_rotation<T: Float>(a: T, b: T, g: T) -> (T, T) {
    let two = T::one() + T::one();
    let zeta = (b - a) / (two * g);
    let sign = if zeta < T::zero() {
        -T::one()
    } else {
        T::one()
    };
    let t = sign / (zeta.abs() + T::one().hypot(zeta));
    let c = T::one() / T::one().hypot(t);
    (c, c * t)
}

/// Eigenvalues and eigenvectors (columns) of a symmetric matrix, in no
/// particular order: Householder's reduction to a tridiagonal matrix, then the
/// implicit QR algorithm with Wilkinson's shift (Golub & Van Loan, 8.3).
pub(crate) fn symmetric_eigen<T: Float>(matrix: &Array2<T>) -> SparseResult<(Vec<T>, Array2<T>)> {
    let n = matrix.nrows();
    let (zero, one) = (T::zero(), T::one());
    let two = one + one;
    let mut a: Vec<Vec<T>> = matrix.rows().into_iter().map(|r| r.to_vec()).collect();
    // Rows of `v` are the columns of the transformation.
    let mut v: Vec<Vec<T>> = (0..n)
        .map(|i| (0..n).map(|j| if i == j { one } else { zero }).collect())
        .collect();
    if a.iter().flatten().any(|x| !x.is_finite()) {
        return Err(SparseError::ComputationError(
            "The projected matrix is not finite".to_string(),
        ));
    }
    let dot = |x: &[T], y: &[T]| x.iter().zip(y).fold(zero, |s, (&p, &q)| s + p * q);

    let mut reflectors: Vec<Vec<T>> = Vec::with_capacity(n);
    for k in 0..n.saturating_sub(2) {
        let mut h = vec![zero; n];
        h[k + 1..].copy_from_slice(&a[k][k + 1..]);
        let norm = dot(&h, &h).sqrt();
        if dot(&h[k + 2..], &h[k + 2..]).sqrt() > zero {
            h[k + 1] = h[k + 1] + if h[k + 1] < zero { -norm } else { norm };
            let length = dot(&h, &h).sqrt();
            h.iter_mut().for_each(|x| *x = *x / length);
            // A - 2 h wᵀ - 2 w hᵀ with w = A h - (hᵀ A h) h
            let mut w: Vec<T> = a.iter().map(|r| dot(r, &h)).collect();
            let c = dot(&w, &h);
            w.iter_mut().zip(&h).for_each(|(w, &h)| *w = *w - c * h);
            for i in k..n {
                let (hi, wi) = (two * h[i], two * w[i]);
                for j in k..n {
                    a[i][j] = a[i][j] - hi * w[j] - wi * h[j];
                }
            }
            reflectors.push(h);
        } else {
            reflectors.push(Vec::new());
        }
    }
    for (k, h) in reflectors.iter().enumerate().rev() {
        if h.is_empty() {
            continue;
        }
        // Columns of the product of the reflections, as rows.
        for row in &mut v[k + 1..] {
            let c = two * dot(&row[k + 1..], &h[k + 1..]);
            for (x, &y) in row[k + 1..].iter_mut().zip(&h[k + 1..]) {
                *x = *x - c * y;
            }
        }
    }

    let mut d: Vec<T> = (0..n).map(|i| a[i][i]).collect();
    let mut e: Vec<T> = (1..n).map(|i| a[i - 1][i]).collect();
    let mut hi = n;
    let mut steps = 0;
    while hi > 1 {
        let small = |i: usize| e[i].abs() <= T::epsilon() * (d[i].abs() + d[i + 1].abs());
        let mut lo = hi - 1;
        while lo > 0 && !small(lo - 1) {
            lo -= 1;
        }
        if lo > 0 {
            e[lo - 1] = zero;
        }
        if lo == hi - 1 {
            hi -= 1;
            steps = 0;
            continue;
        }
        steps += 1;
        if steps > MAX_SWEEPS {
            return Err(SparseError::IterativeSolverFailure(
                "The QR algorithm did not converge".to_string(),
            ));
        }
        let b = e[hi - 2];
        let g = (d[hi - 2] - d[hi - 1]) / two;
        let root = g.hypot(b);
        let shift = d[hi - 1] - b * (b / (g + if g < zero { -root } else { root }));
        let mut x = d[lo] - shift;
        let mut z = e[lo];
        for k in lo..hi - 1 {
            let r = x.hypot(z);
            let (c, s) = if r > zero {
                (x / r, z / r)
            } else {
                (one, zero)
            };
            if k > lo {
                e[k - 1] = r;
            }
            let (p, q, f) = (d[k], d[k + 1], e[k]);
            d[k] = c * c * p + two * c * s * f + s * s * q;
            d[k + 1] = s * s * p - two * c * s * f + c * c * q;
            e[k] = c * s * (q - p) + (c * c - s * s) * f;
            if k + 2 < hi {
                x = e[k];
                z = s * e[k + 1];
                e[k + 1] = c * e[k + 1];
            }
            let (left, right) = v.split_at_mut(k + 1);
            for (x, y) in left[k].iter_mut().zip(right[0].iter_mut()) {
                let (p, q) = (*x, *y);
                *x = c * p + s * q;
                *y = c * q - s * p;
            }
        }
    }
    Ok((d, Array2::from_shape_fn((n, n), |(i, j)| v[j][i])))
}

/// Singular value decomposition `A = U diag(s) Vᵀ` of an `m × n` matrix by the
/// one-sided Jacobi method (G. H. Golub, C. F. Van Loan, Matrix Computations,
/// 8.6.3).
///
/// `a` holds the columns of `A`. Returns the columns of `U`, the singular
/// values in descending order and the columns of `V`, `n` of each; for a
/// singular value of zero the column of `U` is zero.
pub(crate) type JacobiSvd<T> = (Vec<Vec<T>>, Vec<T>, Vec<Vec<T>>);

pub(crate) fn jacobi_svd<T: Float>(mut a: Vec<Vec<T>>) -> SparseResult<JacobiSvd<T>> {
    let n = a.len();
    let dot = |x: &[T], y: &[T]| x.iter().zip(y).fold(T::zero(), |s, (&p, &q)| s + p * q);
    let mut v: Vec<Vec<T>> = (0..n)
        .map(|i| {
            (0..n)
                .map(|j| if i == j { T::one() } else { T::zero() })
                .collect()
        })
        .collect();
    let rotate = |columns: &mut [Vec<T>], p: usize, q: usize, c: T, s: T| {
        let (left, right) = columns.split_at_mut(q);
        for (x, y) in left[p].iter_mut().zip(right[0].iter_mut()) {
            let (xi, yi) = (*x, *y);
            *x = c * xi - s * yi;
            *y = s * xi + c * yi;
        }
    };
    let total = a.iter().fold(T::zero(), |s, c| s + dot(c, c)).sqrt();
    if !total.is_finite() {
        return Err(SparseError::ComputationError(
            "The projected matrix is not finite".to_string(),
        ));
    }
    let eight = T::from(8.0).unwrap_or_else(T::one);
    // Columns below this are rounding errors of the others.
    let floor = T::epsilon() * T::epsilon() * total * total;
    let mut done = false;
    for _ in 0..MAX_SWEEPS {
        let mut rotated = false;
        for p in 0..n {
            for q in p + 1..n {
                let (x, y) = (dot(&a[p], &a[p]), dot(&a[q], &a[q]));
                let g = dot(&a[p], &a[q]);
                if g.abs() <= eight * T::epsilon() * (x * y).sqrt() || x.min(y) <= floor {
                    continue;
                }
                rotated = true;
                let (c, s) = jacobi_rotation(x, y, g);
                rotate(&mut a, p, q, c, s);
                rotate(&mut v, p, q, c, s);
            }
        }
        if !rotated {
            done = true;
            break;
        }
    }
    if !done {
        return Err(SparseError::IterativeSolverFailure(
            "The one-sided Jacobi method did not converge".to_string(),
        ));
    }
    let norms: Vec<T> = a.iter().map(|c| dot(c, c).sqrt()).collect();
    let mut order: Vec<usize> = (0..n).collect();
    order.sort_by(|&i, &j| {
        norms[j]
            .partial_cmp(&norms[i])
            .unwrap_or(std::cmp::Ordering::Equal)
    });
    let u = order
        .iter()
        .map(|&i| {
            let s = norms[i];
            a[i].iter()
                .map(|&x| if s > T::zero() { x / s } else { T::zero() })
                .collect()
        })
        .collect();
    let s = order.iter().map(|&i| norms[i]).collect();
    let v = order.iter().map(|&i| v[i].clone()).collect();
    Ok((u, s, v))
}

/// A unitary rotation `[c, s; -s̄, c]` that maps `(x, y)` to `(r, 0)`.
fn complex_givens<T: Float>(x: Complex<T>, y: Complex<T>) -> (T, Complex<T>) {
    let zero = Complex::new(T::zero(), T::zero());
    let (nx, ny) = (x.norm(), y.norm());
    if ny == T::zero() {
        return (T::one(), zero);
    }
    if nx == T::zero() {
        return (T::zero(), y.conj() / ny);
    }
    let r = nx.hypot(ny);
    (nx / r, (x / nx) * y.conj() / r)
}

/// A Schur decomposition `A = Q T Qᴴ` with an upper triangular `T`.
pub(crate) struct Schur<T> {
    pub t: Array2<Complex<T>>,
    pub q: Array2<Complex<T>>,
}

impl<T: Float> Schur<T> {
    /// Complex QR algorithm with Wilkinson's shift after a reduction to
    /// Hessenberg form (Golub & Van Loan, 7.4 and 7.5).
    pub(crate) fn new(a: &Array2<Complex<T>>) -> SparseResult<Self> {
        let n = a.nrows();
        let zero = Complex::new(T::zero(), T::zero());
        let one = Complex::new(T::one(), T::zero());
        let mut schur = Self {
            t: a.clone(),
            q: Array2::from_shape_fn((n, n), |(i, j)| if i == j { one } else { zero }),
        };
        let norm = a.iter().fold(T::zero(), |s, x| s + x.norm_sqr()).sqrt();
        if !norm.is_finite() {
            return Err(SparseError::ComputationError(
                "The projected matrix is not finite".to_string(),
            ));
        }
        for k in 0..n.saturating_sub(2) {
            for i in (k + 2..n).rev() {
                let (c, s) = complex_givens(schur.t[[i - 1, k]], schur.t[[i, k]]);
                schur.rotate(i - 1, c, s);
                schur.t[[i, k]] = zero;
            }
        }

        let half = T::from(0.5).unwrap_or_else(T::one);
        let mut hi = n;
        let mut steps = 0;
        while hi > 1 {
            let mut lo = hi - 1;
            while lo > 0 {
                let near = schur.t[[lo, lo]].norm() + schur.t[[lo - 1, lo - 1]].norm();
                let scale = if near > T::zero() { near } else { norm };
                if schur.t[[lo, lo - 1]].norm() <= T::epsilon() * scale {
                    schur.t[[lo, lo - 1]] = zero;
                    break;
                }
                lo -= 1;
            }
            if lo == hi - 1 {
                hi -= 1;
                steps = 0;
                continue;
            }
            steps += 1;
            if steps > 30 * MAX_SWEEPS {
                return Err(SparseError::IterativeSolverFailure(
                    "The QR algorithm did not converge".to_string(),
                ));
            }
            let t = &schur.t;
            let (p, q) = (hi - 2, hi - 1);
            let shift = if steps % 11 == 10 {
                // A shift that is not derived from the matrix ends a cycle.
                t[[q, q]] + Complex::new(t[[q, p]].norm(), T::zero())
            } else {
                let d = (t[[p, p]] - t[[q, q]]) * half;
                let bc = t[[p, q]] * t[[q, p]];
                let root = (d * d + bc).sqrt();
                let far = if (d + root).norm() >= (d - root).norm() {
                    d + root
                } else {
                    d - root
                };
                if far.norm() > T::zero() {
                    t[[q, q]] - bc / far
                } else {
                    t[[q, q]]
                }
            };
            let mut x = t[[lo, lo]] - shift;
            let mut y = t[[lo + 1, lo]];
            for k in lo..hi - 1 {
                let (c, s) = complex_givens(x, y);
                schur.rotate(k, c, s);
                if k > lo {
                    schur.t[[k + 1, k - 1]] = zero;
                }
                if k + 2 < hi {
                    x = schur.t[[k + 1, k]];
                    y = schur.t[[k + 2, k]];
                }
            }
        }
        Ok(schur)
    }

    /// Similarity transformation by a rotation of the indices `k` and `k + 1`.
    fn rotate(&mut self, k: usize, c: T, s: Complex<T>) {
        let n = self.t.nrows();
        for j in 0..n {
            let (x, y) = (self.t[[k, j]], self.t[[k + 1, j]]);
            self.t[[k, j]] = x * c + s * y;
            self.t[[k + 1, j]] = y * c - s.conj() * x;
        }
        for m in [&mut self.t, &mut self.q] {
            for i in 0..n {
                let (x, y) = (m[[i, k]], m[[i, k + 1]]);
                m[[i, k]] = x * c + s.conj() * y;
                m[[i, k + 1]] = y * c - s * x;
            }
        }
    }

    pub(crate) fn eigenvalues(&self) -> Vec<Complex<T>> {
        self.t.diag().to_vec()
    }

    /// Brings the eigenvalues into the given order; `order[i]` is the present
    /// position of the one that is to be number `i`.
    pub(crate) fn reorder(&mut self, order: &[usize]) {
        let n = self.t.nrows();
        let mut position: Vec<usize> = (0..n).collect();
        for (target, &wanted) in order.iter().enumerate() {
            let Some(mut at) = position.iter().position(|&p| p == wanted) else {
                continue;
            };
            while at > target {
                let k = at - 1;
                let (c, s) =
                    complex_givens(self.t[[k, k + 1]], self.t[[k + 1, k + 1]] - self.t[[k, k]]);
                self.rotate(k, c, s);
                self.t[[k + 1, k]] = Complex::new(T::zero(), T::zero());
                position.swap(k, k + 1);
                at -= 1;
            }
        }
    }

    /// The eigenvector of `T` for its eigenvalue number `j`, with the norm one.
    pub(crate) fn triangular_eigenvector(&self, j: usize) -> Vec<Complex<T>> {
        let n = self.t.nrows();
        let norm = self
            .t
            .iter()
            .fold(T::zero(), |s, x| s + x.norm_sqr())
            .sqrt();
        let smallest = (T::epsilon() * norm).max(T::min_positive_value());
        let mut y = vec![Complex::new(T::zero(), T::zero()); n];
        y[j] = Complex::new(T::one(), T::zero());
        for i in (0..j).rev() {
            let mut sum = Complex::new(T::zero(), T::zero());
            for k in i + 1..=j {
                sum = sum - self.t[[i, k]] * y[k];
            }
            let mut d = self.t[[i, i]] - self.t[[j, j]];
            if d.norm() < smallest {
                d = Complex::new(smallest, T::zero());
            }
            y[i] = sum / d;
            // Multiple eigenvalues without enough eigenvectors let the
            // components grow without a limit.
            let size = y[i].norm();
            if size > T::one() / T::epsilon() {
                for v in &mut y {
                    *v = *v / size;
                }
            }
        }
        let length = y.iter().fold(T::zero(), |s, v| s + v.norm_sqr()).sqrt();
        y.iter().map(|&v| v / length).collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn entry(i: usize, j: usize) -> f64 {
        ((i * 7 + j * 13 + i * j) % 11) as f64 - 5.0
    }

    #[test]
    fn symmetric_eigen_reconstructs() {
        let n = 9;
        for kind in 0..4 {
            let a = Array2::from_shape_fn((n, n), |(i, j)| match kind {
                0 => entry(i.min(j), i.max(j)),
                1 => 1.0,
                2 => f64::from(u8::from(i == j)),
                _ => f64::from(u8::from(i.abs_diff(j) == 1)),
            });
            let (d, v) = symmetric_eigen(&a).expect("eigen");
            for i in 0..n {
                for j in 0..n {
                    let x: f64 = (0..n).map(|k| v[[i, k]] * d[k] * v[[j, k]]).sum();
                    assert!((x - a[[i, j]]).abs() < 1e-12);
                    let x: f64 = (0..n).map(|k| v[[k, i]] * v[[k, j]]).sum();
                    assert!((x - f64::from(u8::from(i == j))).abs() < 1e-13);
                }
            }
        }
    }

    #[test]
    fn jacobi_svd_of_a_rank_deficient_matrix() {
        let (m, n) = (7, 4);
        let mut a: Vec<Vec<f64>> = (0..n)
            .map(|j| (0..m).map(|i| entry(i, j)).collect())
            .collect();
        a[3] = a[0].iter().zip(&a[1]).map(|(x, y)| x - 2.0 * y).collect();
        let (u, s, v) = jacobi_svd(a.clone()).expect("svd");
        assert!(s[2] > 1.0 && s[3] < 1e-13 * s[0]);
        for j in 0..n {
            for i in 0..m {
                let x: f64 = (0..n).map(|k| u[k][i] * s[k] * v[k][j]).sum();
                assert!((x - a[j][i]).abs() < 1e-12);
            }
        }
    }

    #[test]
    fn schur_form_in_the_order_asked_for() {
        let n = 8;
        let a = Array2::from_shape_fn((n, n), |(i, j)| Complex::new(entry(i, j), 0.0));
        let mut schur = Schur::new(&a).expect("schur");
        let before = schur.eigenvalues();
        let order = [5, 0, 7, 2, 1, 3, 4, 6];
        schur.reorder(&order);
        for (i, &o) in order.iter().enumerate() {
            assert!((schur.t[[i, i]] - before[o]).norm() < 1e-11);
        }
        for i in 0..n {
            for j in 0..n {
                if j < i {
                    assert!(schur.t[[i, j]].norm() < 1e-12);
                }
                let mut x = Complex::new(0.0, 0.0);
                for k in 0..n {
                    for l in 0..n {
                        x += schur.q[[i, k]] * schur.t[[k, l]] * schur.q[[j, l]].conj();
                    }
                }
                assert!((x - a[[i, j]]).norm() < 1e-11);
            }
            let y = schur.triangular_eigenvector(i);
            for r in 0..n {
                let ty: Complex<f64> = (0..n).map(|k| schur.t[[r, k]] * y[k]).sum();
                assert!((ty - schur.t[[i, i]] * y[r]).norm() < 1e-11);
            }
        }
    }
}
