//! Eigenvalues of general real matrices, roots of polynomials, and the symmetric-definite
//! generalized eigenvalue problem

use super::{complex_schur, real_schur, symmetric_eigen, MatrixFunctionError};
use crate::ndarray::{Array1, Array2, ArrayView2};
use num_complex::Complex64;

/// Divides rows and multiplies columns by powers of two until they have about the same size
/// (B. N. Parlett and C. Reinsch, *Numer. Math.* 13 (1969) 293); the eigenvalues stay the same.
fn balance(a: &mut Array2<f64>) {
    let n = a.nrows();
    for _ in 0..100 {
        let mut changed = false;
        for i in 0..n {
            let (mut col, mut row) = (0.0_f64, 0.0_f64);
            for j in (0..n).filter(|j| *j != i) {
                col = col.hypot(a[[j, i]]);
                row = row.hypot(a[[i, j]]);
            }
            if col == 0.0 || row == 0.0 || !col.is_finite() || !row.is_finite() {
                continue;
            }
            let exponent = ((row / col).log2() / 2.0).round().clamp(-500.0, 500.0);
            let factor = exponent.exp2();
            if (col * factor).hypot(row / factor) < 0.95 * col.hypot(row) {
                changed = true;
                for j in 0..n {
                    a[[i, j]] /= factor;
                }
                for j in 0..n {
                    a[[j, i]] *= factor;
                }
            }
        }
        if !changed {
            break;
        }
    }
}

/// The two roots of `a x^2 + b x + c`, for `a` not zero
fn quadratic(a: f64, b: f64, c: f64) -> [Complex64; 2] {
    let half = -0.5 * b / a;
    let product = c / a;
    let discriminant = half * half - product;
    if discriminant < 0.0 {
        let im = (-discriminant).sqrt();
        return [Complex64::new(half, im), Complex64::new(half, -im)];
    }
    // The root with the larger absolute value has no cancellation; the other one follows from it.
    let large = half + discriminant.sqrt().copysign(half);
    let small = if large == 0.0 { 0.0 } else { product / large };
    [large.max(small), large.min(small)].map(|x| Complex64::new(x, 0.0))
}

/// All eigenvalues of a square matrix; the two of a pair of complex conjugates are neighbours, the
/// one with the positive imaginary part first
///
/// # Errors
///
/// The matrix is not square, has values that are not finite, or the iteration does not converge.
///
/// # Example
///
/// ```
/// use scirs2_core::ndarray::array;
/// use scirs2_core::numeric::matrix_functions::eigenvalues;
///
/// let values = eigenvalues(&array![[0.0, -4.0], [1.0, 0.0]].view()).expect("a square matrix");
/// assert!(values[0].re.abs() < 1e-15 && (values[0].im - 2.0).abs() < 1e-15);
/// ```
pub fn eigenvalues(a: &ArrayView2<f64>) -> Result<Vec<Complex64>, MatrixFunctionError> {
    let mut balanced = a.to_owned();
    if a.is_square() {
        balance(&mut balanced);
    }
    let (_, t) = real_schur(&balanced.view())?;
    let n = t.nrows();
    let mut values = Vec::with_capacity(n);
    while values.len() < n {
        let i = values.len();
        if i + 1 < n && t[[i + 1, i]] != 0.0 {
            let (p, q) = (t[[i, i]], t[[i + 1, i + 1]]);
            let mean = 0.5 * (p + q);
            let half = 0.5 * (p - q);
            let square = half * half + t[[i, i + 1]] * t[[i + 1, i]];
            let root = square.abs().sqrt();
            if square < 0.0 {
                values.push(Complex64::new(mean, root));
                values.push(Complex64::new(mean, -root));
            } else {
                values.push(Complex64::new(mean + root, 0.0));
                values.push(Complex64::new(mean - root, 0.0));
            }
        } else {
            values.push(Complex64::new(t[[i, i]], 0.0));
        }
    }
    Ok(values)
}

/// Eigenvalues of a square matrix, and an eigenvector of length one for each as the columns of a
/// matrix; the element of a vector with the largest absolute value is real and positive
///
/// If an eigenvalue has fewer vectors than its multiplicity, nearly equal columns belong to it.
///
/// # Errors
///
/// The matrix is not square, has values that are not finite, or the iteration does not converge.
pub fn eigenvectors(
    a: &ArrayView2<f64>,
) -> Result<(Vec<Complex64>, Array2<Complex64>), MatrixFunctionError> {
    let zero = Complex64::new(0.0, 0.0);
    let (z, t) = complex_schur(&a.mapv(|x| Complex64::new(x, 0.0)).view())?;
    let n = t.nrows();
    let size = t.iter().fold(0.0_f64, |m, x| m.max(x.norm()));
    let smallest = (f64::EPSILON * size).max(f64::MIN_POSITIVE);
    let mut vectors = Array2::from_elem((n, n), zero);
    for col in 0..n {
        let mut x = vec![zero; col + 1];
        x[col] = Complex64::new(1.0, 0.0);
        for i in (0..col).rev() {
            let sum: Complex64 = (i + 1..=col).map(|j| t[[i, j]] * x[j]).sum();
            let difference = t[[col, col]] - t[[i, i]];
            x[i] = if difference.norm() < smallest {
                sum / smallest
            } else {
                sum / difference
            };
            let length = x[i].norm();
            if length > 1.0 / f64::EPSILON {
                x[i..].iter_mut().for_each(|v| *v /= length);
            }
        }
        let y: Vec<Complex64> = (0..n)
            .map(|i| x.iter().enumerate().map(|(j, v)| z[[i, j]] * v).sum())
            .collect();
        let norm = y.iter().fold(0.0_f64, |s, v| s.hypot(v.norm()));
        let peak = y
            .iter()
            .fold(zero, |m, v| if v.norm() > m.norm() { *v } else { m });
        let factor = peak.conj() / (peak.norm() * norm);
        for (target, v) in vectors.column_mut(col).iter_mut().zip(&y) {
            *target = v * factor;
        }
    }
    Ok((t.diag().to_vec(), vectors))
}

/// All roots of the polynomial `c[0] x^n + c[1] x^(n-1) + ... + c[n]`, each as often as it occurs
///
/// They are the eigenvalues of the companion matrix, as in NumPy's `roots`. Zeros at the beginning
/// of the coefficients are ignored; a constant has no roots.
///
/// # Errors
///
/// A coefficient is not finite, or the iteration does not converge.
///
/// # Example
///
/// ```
/// use scirs2_core::numeric::matrix_functions::polynomial_roots;
///
/// // (x - 1) (x - 2) (x - 3)
/// let mut roots = polynomial_roots(&[1.0, -6.0, 11.0, -6.0]).expect("finite coefficients");
/// roots.sort_by(|a, b| a.re.total_cmp(&b.re));
/// assert!((0..3).all(|i| (roots[i].re - (i + 1) as f64).abs() < 1e-12));
/// ```
pub fn polynomial_roots(coefficients: &[f64]) -> Result<Vec<Complex64>, MatrixFunctionError> {
    if coefficients.iter().any(|c| !c.is_finite()) {
        return Err(MatrixFunctionError::NotFinite);
    }
    let Some(first) = coefficients.iter().position(|c| *c != 0.0) else {
        return Ok(Vec::new());
    };
    let last = coefficients
        .iter()
        .rposition(|c| *c != 0.0)
        .unwrap_or(first);
    let c = &coefficients[first..=last];
    let n = c.len() - 1;
    let mut roots = match n {
        0 => Vec::new(),
        1 => vec![Complex64::new(-c[1] / c[0], 0.0)],
        2 => quadratic(c[0], c[1], c[2]).to_vec(),
        _ => {
            let companion = Array2::from_shape_fn((n, n), |(i, j)| match i {
                0 => -c[j + 1] / c[0],
                _ => f64::from(u8::from(i == j + 1)),
            });
            eigenvalues(&companion.view())?
        }
    };
    roots.resize(coefficients.len() - 1 - first, Complex64::new(0.0, 0.0));
    Ok(roots)
}

/// All roots of a polynomial with complex coefficients, the highest power first; see
/// [`polynomial_roots`]
///
/// # Errors
///
/// A coefficient is not finite, or the iteration does not converge.
pub fn polynomial_roots_complex(
    coefficients: &[Complex64],
) -> Result<Vec<Complex64>, MatrixFunctionError> {
    let zero = Complex64::new(0.0, 0.0);
    if coefficients.iter().any(|c| !c.is_finite()) {
        return Err(MatrixFunctionError::NotFinite);
    }
    let Some(first) = coefficients.iter().position(|c| *c != zero) else {
        return Ok(Vec::new());
    };
    let last = coefficients
        .iter()
        .rposition(|c| *c != zero)
        .unwrap_or(first);
    let c = &coefficients[first..=last];
    let n = c.len() - 1;
    let mut roots = Vec::new();
    if n > 0 {
        let companion = Array2::from_shape_fn((n, n), |(i, j)| match i {
            0 => -c[j + 1] / c[0],
            _ => Complex64::new(f64::from(u8::from(i == j + 1)), 0.0),
        });
        let (_, t) = complex_schur(&companion.view())?;
        roots = t.diag().to_vec();
    }
    roots.resize(coefficients.len() - 1 - first, zero);
    Ok(roots)
}

/// All eigenvalues of a Hermitian matrix, the smallest first, and orthonormal eigenvectors as the
/// columns of a matrix
///
/// Of a matrix that is not Hermitian the Hermitian part `(a + a^H) / 2` is used.
///
/// # Errors
///
/// The matrix is not square, has values that are not finite, or the iteration does not converge.
pub fn hermitian_eigen(
    a: &ArrayView2<Complex64>,
) -> Result<(Array1<f64>, Array2<Complex64>), MatrixFunctionError> {
    let (n, cols) = a.dim();
    if n != cols {
        return Err(MatrixFunctionError::NotSquare { rows: n, cols });
    }
    let part = Array2::from_shape_fn((n, n), |(i, j)| 0.5 * (a[[i, j]] + a[[j, i]].conj()));
    let (z, t) = complex_schur(&part.view())?;
    let mut order: Vec<usize> = (0..n).collect();
    order.sort_by(|i, j| t[[*i, *i]].re.total_cmp(&t[[*j, *j]].re));
    let values = order.iter().map(|i| t[[*i, *i]].re).collect();
    Ok((values, z.select(crate::ndarray::Axis(1), &order)))
}

/// Solves `a x = lambda b x` for a symmetric `a` and a symmetric positive definite `b`
///
/// The eigenvalues are real and ascending; the eigenvectors are the columns of the matrix, and
/// `x^T b x` is the unit matrix (as with SciPy's `eigh(a, b)`).
///
/// # Errors
///
/// The matrices are not square or not of the same size, have values that are not finite, or `b` is
/// not positive definite.
///
/// # Example
///
/// ```
/// use scirs2_core::ndarray::array;
/// use scirs2_core::numeric::matrix_functions::symmetric_definite_eigen;
///
/// let (a, b) = (array![[2.0, 1.0], [1.0, 2.0]], array![[2.0, 0.0], [0.0, 1.0]]);
/// let (values, x) = symmetric_definite_eigen(&a.view(), &b.view()).expect("b is definite");
/// let error = &a.dot(&x) - &(b.dot(&x) * &values);
/// assert!(error.iter().all(|e| e.abs() < 1e-14));
/// ```
pub fn symmetric_definite_eigen(
    a: &ArrayView2<f64>,
    b: &ArrayView2<f64>,
) -> Result<(Array1<f64>, Array2<f64>), MatrixFunctionError> {
    let n = a.nrows();
    for m in [a, b] {
        if m.dim() != (n, n) {
            let (rows, cols) = m.dim();
            return Err(MatrixFunctionError::NotSquare { rows, cols });
        }
        if m.iter().any(|x| !x.is_finite()) {
            return Err(MatrixFunctionError::NotFinite);
        }
    }
    // b = l l^T
    let mut l = Array2::<f64>::zeros((n, n));
    for j in 0..n {
        for i in j..n {
            let sum: f64 = (0..j).map(|k| l[[i, k]] * l[[j, k]]).sum();
            let rest = 0.5 * (b[[i, j]] + b[[j, i]]) - sum;
            if i > j {
                l[[i, j]] = rest / l[[j, j]];
            } else if rest > n as f64 * f64::EPSILON * b[[j, j]].abs() {
                l[[j, j]] = rest.sqrt();
            } else {
                return Err(MatrixFunctionError::Undefined {
                    function: "generalized eigenvalue decomposition",
                    reason: "the second matrix is not positive definite",
                });
            }
        }
    }
    // c = l^-1 a l^-T
    let forward = |m: &mut Array2<f64>| {
        for col in 0..n {
            for i in 0..n {
                let sum: f64 = (0..i).map(|k| l[[i, k]] * m[[k, col]]).sum();
                m[[i, col]] = (m[[i, col]] - sum) / l[[i, i]];
            }
        }
    };
    let mut half = a.to_owned();
    forward(&mut half);
    let mut c = half.t().to_owned();
    forward(&mut c);
    let (values, mut x) = symmetric_eigen(&c.view())?;
    for col in 0..n {
        for i in (0..n).rev() {
            let sum: f64 = (i + 1..n).map(|k| l[[k, i]] * x[[k, col]]).sum();
            x[[i, col]] = (x[[i, col]] - sum) / l[[i, i]];
        }
    }
    Ok((values, x))
}
