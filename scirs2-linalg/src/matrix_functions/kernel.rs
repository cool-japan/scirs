//! The way from the functions of this crate to `scirs2_core::numeric::matrix_functions`, where
//! the algorithms are.

use crate::error::{LinalgError, LinalgResult};
use scirs2_core::ndarray::{Array2, ArrayView2, LinalgScalar};
use scirs2_core::numeric::matrix_functions::{
    complex_schur, map_real, MatrixFunctionError, MatrixFunctionResult,
};
use scirs2_core::numeric::{Complex64, Float};

impl From<MatrixFunctionError> for LinalgError {
    fn from(e: MatrixFunctionError) -> Self {
        let message = e.to_string();
        match e {
            MatrixFunctionError::NotSquare { .. } => LinalgError::ShapeError(message),
            MatrixFunctionError::NotFinite | MatrixFunctionError::NoRealResult { .. } => {
                LinalgError::InvalidInputError(message)
            }
            MatrixFunctionError::Undefined { .. } => LinalgError::SingularMatrixError(message),
            MatrixFunctionError::NoConvergence => LinalgError::ConvergenceError(message),
        }
    }
}

/// Evaluates a function of the kernel for any floating point type (in `f64`).
pub(crate) fn evaluate<F: Float>(
    a: &ArrayView2<F>,
    function: impl FnOnce(&ArrayView2<f64>) -> MatrixFunctionResult<f64>,
) -> LinalgResult<Array2<F>> {
    Ok(map_real(a, function)?)
}

/// What the derivatives of the kernel return
type ValueAndDerivative = Result<(Array2<f64>, Array2<f64>), MatrixFunctionError>;

/// Evaluates a derivative of the kernel, which returns the value and the derivative.
pub(crate) fn evaluate_derivative<F: Float>(
    a: &ArrayView2<F>,
    e: &ArrayView2<F>,
    function: fn(&ArrayView2<f64>, &ArrayView2<f64>) -> ValueAndDerivative,
) -> LinalgResult<(Array2<F>, Array2<F>)> {
    let wide = |x: &ArrayView2<F>| x.mapv(|v| v.to_f64().unwrap_or(f64::NAN));
    let narrow = |x: Array2<f64>| x.mapv(|v| F::from(v).unwrap_or_else(F::nan));
    let (value, derivative) = function(&wide(a).view(), &wide(e).view())?;
    Ok((narrow(value), narrow(derivative)))
}

/// Evaluates a function of the kernel for a matrix in nested vectors, of which the first `n`
/// rows and columns count.
pub(crate) fn evaluate_rows(
    a: &[Vec<f64>],
    n: usize,
    function: impl FnOnce(&ArrayView2<f64>) -> MatrixFunctionResult<f64>,
) -> LinalgResult<Vec<Vec<f64>>> {
    let x = function(&Array2::from_shape_fn((n, n), |(i, j)| a[i][j]).view())?;
    Ok(x.rows().into_iter().map(|row| row.to_vec()).collect())
}

/// Even power of two near the size of the largest element: iterations whose tolerances and
/// pivots are absolute run on `a / 2^e` and see elements near 1.
pub(crate) fn common_exponent<F: Float>(a: &ArrayView2<F>) -> i32 {
    let size = a.iter().fold(F::zero(), |m, x| m.max(x.abs()));
    match size.to_f64() {
        Some(s) if s > 0.0 && s.is_finite() => 2 * (s.log2() / 2.0).round() as i32,
        _ => 0,
    }
}

/// `a * 2^e`
pub(crate) fn times_power_of_two<F: Float>(a: &ArrayView2<F>, e: i32) -> Array2<F> {
    let two = F::one() + F::one();
    // in two steps, because the factor alone can leave the range
    let (p, q) = (two.powi(e / 2), two.powi(e - e / 2));
    a.mapv(|x| x * p * q)
}

/// `|| x x - a ||_F <= sqrt(EPSILON) ||a||_F`: did an iteration for the square root end at a root?
pub(crate) fn is_square_root<F: LinalgScalar + Float>(x: &Array2<F>, a: &Array2<F>) -> bool {
    let norm = |m: &Array2<F>| m.iter().fold(F::zero(), |s, v| s + *v * *v).sqrt();
    norm(&(x.dot(x) - a)) <= F::epsilon().sqrt() * norm(a)
}

/// Spectral decomposition `a = q diag(w) q'` of a symmetric matrix, as `(w, q)`.
///
/// # Errors
///
/// If the matrix is not symmetric up to rounding errors, or not square or not finite.
pub(crate) fn symmetric_eigen<F: Float>(
    a: &ArrayView2<F>,
) -> LinalgResult<(Vec<f64>, Array2<f64>)> {
    let wide = a.mapv(|x| x.to_f64().unwrap_or(f64::NAN));
    let size = wide.iter().fold(0.0_f64, |m, x| m.max(x.abs()));
    let unit = F::epsilon().to_f64().unwrap_or(f64::EPSILON);
    let level = 100.0 * unit * size;
    if wide.is_square()
        && wide
            .indexed_iter()
            .any(|((i, j), x)| (x - wide[[j, i]]).abs() > level)
    {
        return Err(LinalgError::InvalidInputError(
            "the matrix must be symmetric".to_string(),
        ));
    }
    let symmetric = Array2::from_shape_fn(wide.raw_dim(), |(i, j)| {
        let mirror = wide.get([j, i]).copied().unwrap_or(f64::NAN);
        Complex64::new(0.5 * wide[[i, j]] + 0.5 * mirror, 0.0)
    });
    // the Schur form of a real symmetric matrix is diagonal, and both factors are real
    let (q, t) = complex_schur(&symmetric.view())?;
    Ok((t.diag().iter().map(|z| z.re).collect(), q.mapv(|z| z.re)))
}

/// `q diag(w) q'`
pub(crate) fn from_eigen<F: Float>(w: &[F], q: &Array2<f64>) -> Array2<F> {
    let mut scaled = q.clone();
    for (mut column, x) in scaled.columns_mut().into_iter().zip(w) {
        let x = x.to_f64().unwrap_or(f64::NAN);
        column.mapv_inplace(|v| v * x);
    }
    scaled
        .dot(&q.t())
        .mapv(|x| F::from(x).unwrap_or_else(F::nan))
}
