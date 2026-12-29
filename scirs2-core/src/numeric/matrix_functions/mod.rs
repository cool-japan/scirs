//! Functions of square matrices: exponential, logarithm, square root, real powers,
//! sign, trigonometric and hyperbolic functions and their inverses.
//!
//! This is the one implementation that the crates of the workspace share. It works in
//! `f64` and [`Complex64`]; [`map_real`] runs any of the functions on another floating
//! point type (for `f32` the result is then the rounded `f64` result).
//!
//! # Methods
//!
//! * [`expm`]: scaling and squaring with the diagonal Padé approximants of degree 3 to 13,
//!   N. J. Higham, *SIAM J. Matrix Anal. Appl.* 26 (2005) 1179, and the choice of the
//!   scaling from the norms of powers, A. H. Al-Mohy and N. J. Higham, *SIAM J. Matrix
//!   Anal. Appl.* 31 (2009) 970
//! * [`logm`]: inverse scaling and squaring on the complex Schur form with Padé
//!   approximants in partial fraction form, A. H. Al-Mohy and N. J. Higham,
//!   *SIAM J. Sci. Comput.* 34 (2012) C153
//! * [`sqrtm`]: the recurrence of Å. Björck and S. Hammarling (1983) on the Schur form
//! * [`powm`]: the Schur-Padé method, N. J. Higham and L. Lin,
//!   *SIAM J. Matrix Anal. Appl.* 32 (2011) 1056
//! * [`signm`]: the Schur method of N. J. Higham, *Functions of Matrices* (2008), chapter 5
//!
//! # Real results
//!
//! The functions for real matrices return the principal function. If that is not a real
//! matrix, as for the logarithm of a matrix with a negative eigenvalue, they return
//! [`MatrixFunctionError::NoRealResult`]; the functions whose names end in `_complex` give
//! the complex result.

mod eigenvalues;
mod exponential;
mod real_schur;
mod roots_and_logarithm;
mod schur;
mod symmetric_eigen;
mod tridiagonal;
mod trigonometric;

pub use eigenvalues::{
    eigenvalues, eigenvectors, hermitian_eigen, polynomial_roots, polynomial_roots_complex,
    symmetric_definite_eigen,
};
pub use exponential::{expm, expm_complex, expm_frechet};
pub use real_schur::real_schur;
pub use roots_and_logarithm::{
    logm, logm_complex, logm_frechet, powm, powm_complex, signm, signm_complex, sqrtm,
    sqrtm_complex,
};
pub use schur::complex_schur;
pub use symmetric_eigen::symmetric_eigen;
pub use tridiagonal::tridiagonal_largest_eigen;
pub use trigonometric::{acosm, asinm, atanm, coshm, cosm, sinhm, sinm, tanhm, tanm};

use ::ndarray::{s, Array2, ArrayView2, LinalgScalar};
use num_complex::Complex64;
use num_traits::Float;

/// Why a function of a matrix could not be computed
#[derive(Debug, Clone, PartialEq, thiserror::Error)]
pub enum MatrixFunctionError {
    /// The matrix is not square
    #[error("the matrix must be square, got {rows} rows and {cols} columns")]
    NotSquare {
        /// Number of rows
        rows: usize,
        /// Number of columns
        cols: usize,
    },
    /// The matrix contains NaN or an infinity
    #[error("the matrix contains values that are not finite")]
    NotFinite,
    /// The principal function of this real matrix is not real
    #[error("the {function} of this matrix is not real: eigenvalue {re:e} {im:+e}i")]
    NoRealResult {
        /// Name of the function
        function: &'static str,
        /// Real part of the eigenvalue that is responsible
        re: f64,
        /// Imaginary part of the eigenvalue that is responsible
        im: f64,
    },
    /// The function does not exist, because the matrix is singular (or, for the sign and the
    /// inverse functions, has an eigenvalue at which the scalar function is not defined)
    #[error("the {function} of this matrix does not exist: {reason}")]
    Undefined {
        /// Name of the function
        function: &'static str,
        /// What is missing
        reason: &'static str,
    },
    /// The iteration for the Schur form or the eigenvalues did not converge
    #[error("the QR iteration did not converge")]
    NoConvergence,
}

/// Result of a function of a matrix
pub type MatrixFunctionResult<T> = Result<Array2<T>, MatrixFunctionError>;

/// Runs a function for `f64` matrices on a matrix of another floating point type.
///
/// # Errors
///
/// The errors of `function`, and [`MatrixFunctionError::NotFinite`] if an element cannot be
/// converted.
pub fn map_real<F, Func>(a: &ArrayView2<F>, function: Func) -> MatrixFunctionResult<F>
where
    F: Float,
    Func: FnOnce(&ArrayView2<f64>) -> MatrixFunctionResult<f64>,
{
    let mut wide = Array2::<f64>::zeros(a.raw_dim());
    for (w, x) in wide.iter_mut().zip(a.iter()) {
        *w = x.to_f64().ok_or(MatrixFunctionError::NotFinite)?;
    }
    let value = function(&wide.view())?;
    Ok(value.mapv(|x| F::from(x).unwrap_or_else(F::nan)))
}

/// Function and derivative from `f([[a, c e], [0, a]]) = [[f(a), c L(a, e)], [0, f(a)]]`.
fn block_derivative(
    a: &ArrayView2<f64>,
    e: &ArrayView2<f64>,
    function: impl FnOnce(Array2<f64>) -> MatrixFunctionResult<f64>,
) -> Result<(Array2<f64>, Array2<f64>), MatrixFunctionError> {
    check(a)?;
    check(e)?;
    let n = a.nrows();
    if e.nrows() != n {
        return Err(MatrixFunctionError::NotSquare {
            rows: n,
            cols: e.nrows(),
        });
    }
    let (size, direction) = (norm1(&a.to_owned()), norm1(&e.to_owned()));
    // a power of two, so that the scaling is exact
    let c = if size > 0.0 && direction > 0.0 {
        2.0_f64.powi((size / direction).log2().floor().clamp(-1000.0, 1000.0) as i32)
    } else {
        1.0
    };
    let mut block = Array2::<f64>::zeros((2 * n, 2 * n));
    block.slice_mut(s![..n, ..n]).assign(a);
    block.slice_mut(s![n.., n..]).assign(a);
    block.slice_mut(s![..n, n..]).assign(&e.mapv(|x| x * c));
    let x = function(block)?;
    Ok((
        x.slice(s![..n, ..n]).to_owned(),
        x.slice(s![..n, n..]).mapv(|y| y / c),
    ))
}

/// Real or complex elements
pub(crate) trait Element: LinalgScalar + std::ops::Neg<Output = Self> + Send + Sync {
    fn real(x: f64) -> Self;
    fn modulus(self) -> f64;
    fn finite(self) -> bool;
    fn exponential(self) -> Self;
    fn sinh(self) -> Self;
}

impl Element for f64 {
    fn real(x: f64) -> Self {
        x
    }
    fn modulus(self) -> f64 {
        self.abs()
    }
    fn finite(self) -> bool {
        self.is_finite()
    }
    fn exponential(self) -> Self {
        self.exp()
    }
    fn sinh(self) -> Self {
        f64::sinh(self)
    }
}

impl Element for Complex64 {
    fn real(x: f64) -> Self {
        Complex64::new(x, 0.0)
    }
    fn modulus(self) -> f64 {
        self.norm()
    }
    fn finite(self) -> bool {
        self.re.is_finite() && self.im.is_finite()
    }
    fn exponential(self) -> Self {
        self.exp()
    }
    fn sinh(self) -> Self {
        // sinh(x + iy) with sinh and sin of the parts, so that small values keep their digits
        Complex64::new(
            self.re.sinh() * self.im.cos(),
            self.re.cosh() * self.im.sin(),
        )
    }
}

/// Checks that the matrix is square and finite.
pub(crate) fn check<T: Element>(a: &ArrayView2<T>) -> Result<(), MatrixFunctionError> {
    let (rows, cols) = a.dim();
    if rows != cols {
        return Err(MatrixFunctionError::NotSquare { rows, cols });
    }
    if a.iter().any(|x| !x.finite()) {
        return Err(MatrixFunctionError::NotFinite);
    }
    Ok(())
}

/// Largest absolute column sum; NaN if there is one in the matrix.
pub(crate) fn norm1<T: Element>(a: &Array2<T>) -> f64 {
    let mut sums = vec![0.0_f64; a.ncols()];
    for row in a.rows() {
        for (s, x) in sums.iter_mut().zip(row.iter()) {
            *s += x.modulus();
        }
    }
    sums.into_iter()
        .fold(0.0, |m, x| if x > m || x.is_nan() { x } else { m })
}

pub(crate) fn is_upper<T: Element>(a: &Array2<T>) -> bool {
    a.indexed_iter()
        .all(|((i, j), x)| i <= j || x.modulus() == 0.0)
}

pub(crate) fn is_lower<T: Element>(a: &Array2<T>) -> bool {
    a.indexed_iter()
        .all(|((i, j), x)| i >= j || x.modulus() == 0.0)
}

pub(crate) fn is_diagonal<T: Element>(a: &Array2<T>) -> bool {
    a.indexed_iter()
        .all(|((i, j), x)| i == j || x.modulus() == 0.0)
}

/// Applies a scalar function to the diagonal of a diagonal matrix.
pub(crate) fn on_diagonal<T: Element>(a: &Array2<T>, f: impl Fn(T) -> T) -> Array2<T> {
    let mut x = Array2::from_elem(a.raw_dim(), T::zero());
    for (y, d) in x.diag_mut().iter_mut().zip(a.diag().iter()) {
        *y = f(*d);
    }
    x
}

pub(crate) fn to_complex(a: &ArrayView2<f64>) -> Array2<Complex64> {
    a.mapv(|x| Complex64::new(x, 0.0))
}

/// `a + shift * I`
pub(crate) fn add_identity<T: Element>(mut a: Array2<T>, shift: T) -> Array2<T> {
    a.diag_mut().map_inplace(|x| *x = *x + shift);
    a
}

/// Solves `A X = B` by Gaussian elimination with partial pivoting; `None` if `A` is singular.
pub(crate) fn solve<T: Element>(mut a: Array2<T>, mut b: Array2<T>) -> Option<Array2<T>> {
    let n = a.nrows();
    let m = b.ncols();
    for k in 0..n {
        let mut pivot = k;
        let mut size = a[[k, k]].modulus();
        for i in k + 1..n {
            let s = a[[i, k]].modulus();
            if s > size {
                size = s;
                pivot = i;
            }
        }
        if size.is_nan() || size <= 0.0 {
            return None;
        }
        if pivot != k {
            for j in k..n {
                a.swap([k, j], [pivot, j]);
            }
            for j in 0..m {
                b.swap([k, j], [pivot, j]);
            }
        }
        for i in k + 1..n {
            let factor = a[[i, k]] / a[[k, k]];
            if factor.modulus() == 0.0 {
                continue;
            }
            for j in k + 1..n {
                a[[i, j]] = a[[i, j]] - factor * a[[k, j]];
            }
            for j in 0..m {
                b[[i, j]] = b[[i, j]] - factor * b[[k, j]];
            }
        }
    }
    back_substitution(&a, &mut b);
    Some(b)
}

/// Solves `U X = B` in place for an upper triangular `U` without zeros on the diagonal.
pub(crate) fn back_substitution<T: Element>(u: &Array2<T>, b: &mut Array2<T>) {
    let n = u.nrows();
    let m = b.ncols();
    for i in (0..n).rev() {
        for k in i + 1..n {
            let factor = u[[i, k]];
            if factor.modulus() == 0.0 {
                continue;
            }
            for j in 0..m {
                b[[i, j]] = b[[i, j]] - factor * b[[k, j]];
            }
        }
        let pivot = u[[i, i]];
        for j in 0..m {
            b[[i, j]] = b[[i, j]] / pivot;
        }
    }
}

#[cfg(test)]
mod tests;
