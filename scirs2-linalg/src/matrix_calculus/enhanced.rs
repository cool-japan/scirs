//! Enhanced matrix calculus operations
//!
//! This module provides advanced utilities for matrix calculus including:
//! * Higher-order derivatives
//! * Jacobian-vector products
//! * Vector-Jacobian products
//! * Matrix-valued function derivatives
//! * Optimization-related derivatives
//! * Automatic differentiation support

use scirs2_core::ndarray::{Array1, Array2, ArrayView1, ArrayView2};
use scirs2_core::numeric::{Float, One, Zero};
use std::fmt::Debug;

use scirs2_core::validation::{check_1d, check_2d, check_sameshape};

use crate::error::{LinalgError, LinalgResult};

/// Combine a difference formula of second order at two steps to one of fourth order
///
/// Without a step given by the caller, it is `epsilon^(1/8)`: the errors of rounding and of
/// truncation are then about equal for a second derivative. Where the function is not defined
/// that far away, the step is made smaller, and once more after the first finite result: so near to
/// the edge of its domain a function changes on the scale of the distance to the edge.
fn difference<F: Float>(
    epsilon: Option<F>,
    formula: impl Fn(F) -> LinalgResult<F>,
) -> LinalgResult<F> {
    if let Some(step) = epsilon {
        return formula(step);
    }
    let two = F::one() + F::one();
    let (three, four) = (two + F::one(), two + two);
    let mut step = F::epsilon().sqrt().sqrt().sqrt();
    let at = |step: F| {
        formula(step).and_then(|wide| {
            let narrow = formula(step / two)?;
            Ok((four * narrow - wide) / three)
        })
    };
    let finite = |result: &LinalgResult<F>| matches!(result, Ok(value) if value.is_finite());
    let mut result = at(step);
    if finite(&result) {
        return result;
    }
    for _ in 0..6 {
        step = step / (four * two);
        let known = finite(&result);
        let next = at(step);
        if known {
            return if finite(&next) { next } else { result };
        }
        result = next;
    }
    result
}

/// `x + a * u + b * v`
fn moved<F: Float>(x: &ArrayView1<F>, a: F, u: &Array1<F>, b: F, v: &Array1<F>) -> Array1<F> {
    let mut point = x.to_owned();
    for ((p, &u), &v) in point.iter_mut().zip(u).zip(v) {
        *p = *p + a * u + b * v;
    }
    point
}

/// The unit vector of axis `i`, as long as `x[i]` when that is more than 1
fn axis_direction<F: Float>(x: &ArrayView1<F>, i: usize, scaled: bool) -> (Array1<F>, F) {
    let length = if scaled {
        x[i].abs().max(F::one())
    } else {
        F::one()
    };
    let mut direction = Array1::zeros(x.len());
    direction[i] = length;
    (direction, length)
}

/// Gradient by central differences
fn central_gradient<F: Float>(
    f: impl Fn(&ArrayView1<F>) -> LinalgResult<F> + Copy,
    x: &ArrayView1<F>,
    epsilon: Option<F>,
) -> LinalgResult<Array1<F>> {
    let two = F::one() + F::one();
    let mut grad = Array1::zeros(x.len());
    for i in 0..x.len() {
        let (u, length) = axis_direction(x, i, epsilon.is_none());
        let slope = difference(epsilon, |h| {
            let ahead = f(&moved(x, h, &u, F::zero(), &u).view())?;
            let behind = f(&moved(x, -h, &u, F::zero(), &u).view())?;
            Ok((ahead - behind) / (two * h))
        })?;
        grad[i] = slope / length;
    }
    Ok(grad)
}

/// Product of the Hessian and `v` by central differences, four evaluations per step and axis
fn central_hessian_product<F: Float>(
    f: impl Fn(&ArrayView1<F>) -> LinalgResult<F> + Copy,
    x: &ArrayView1<F>,
    v: &ArrayView1<F>,
    epsilon: Option<F>,
) -> LinalgResult<Array1<F>> {
    let two = F::one() + F::one();
    let mut product = Array1::zeros(x.len());
    if v.iter().all(|&c| c == F::zero()) {
        return Ok(product);
    }
    // No component moves further than its own size, or 1
    let stretch = if epsilon.is_none() {
        x.iter()
            .zip(v)
            .filter(|(_, &c)| c != F::zero())
            .fold(F::infinity(), |s, (x, c)| {
                s.min(x.abs().max(F::one()) / c.abs())
            })
    } else {
        F::one()
    };
    let v = v.mapv(|c| c * stretch);
    for i in 0..x.len() {
        let (u, length) = axis_direction(x, i, epsilon.is_none());
        let curvature = difference(epsilon, |h| {
            let value = |a: F, b: F| f(&moved(x, a, &u, b, &v).view());
            let same = value(h, h)? + value(-h, -h)?;
            let opposite = value(h, -h)? + value(-h, h)?;
            Ok((same - opposite) / (two * two * h * h))
        })?;
        product[i] = curvature / (length * stretch);
    }
    Ok(product)
}

/// Hessian by central differences
fn central_hessian<F: Float>(
    f: impl Fn(&ArrayView1<F>) -> LinalgResult<F> + Copy,
    x: &ArrayView1<F>,
    epsilon: Option<F>,
) -> LinalgResult<Array2<F>> {
    let n = x.len();
    let mut hessian = Array2::zeros((n, n));
    for i in 0..n {
        let (unit, _) = axis_direction(x, i, false);
        let column = central_hessian_product(f, x, &unit.view(), epsilon)?;
        hessian.column_mut(i).assign(&column);
    }
    Ok(hessian)
}

/// Compute the Jacobian-vector product (JVP) of a vector-valued function.
///
/// For a function f: R^n -> R^m and a vector v in R^n, computes J(f)(x) * v,
/// where J(f)(x) is the Jacobian matrix of f at x. This is more efficient
/// than computing the full Jacobian when only the product is needed.
///
/// # Arguments
///
/// * `f` - Function mapping an n-dimensional vector to an m-dimensional vector
/// * `x` - Point at which to evaluate the Jacobian-vector product
/// * `v` - Vector to right-multiply with the Jacobian
/// * `epsilon` - Step size for finite difference approximation
///
/// # Returns
///
/// * Jacobian-vector product as an m-dimensional vector
///
/// # Examples
///
/// ```
/// use scirs2_core::ndarray::{array, ArrayView1};
/// use scirs2_linalg::matrix_calculus::enhanced::jacobian_vector_product;
/// use scirs2_linalg::error::LinalgResult;
///
/// // Define a function f(x) = [x[0]^2, x[1]^3]
/// let f = |x: &ArrayView1<f64>| -> LinalgResult<scirs2_core::ndarray::Array1<f64>> {
///     let result = array![x[0] * x[0], x[1] * x[1] * x[1]];
///     Ok(result)
/// };
///
/// let x = array![2.0_f64, 3.0_f64];
/// let v = array![1.0_f64, 1.0_f64];
/// let jvp = jacobian_vector_product(f, &x.view(), &v.view(), None).expect("Operation failed");
///
/// // The Jacobian at [2,3] is [[4, 0], [0, 27]], so J*v = [4, 27]
/// assert!((jvp[0] - 4.0_f64).abs() < 1e-10_f64);
/// assert!((jvp[1] - 27.0_f64).abs() < 1e-10_f64);
/// ```
#[allow(dead_code)]
pub fn jacobian_vector_product<F>(
    f: impl Fn(&ArrayView1<F>) -> LinalgResult<Array1<F>>,
    x: &ArrayView1<F>,
    v: &ArrayView1<F>,
    epsilon: Option<F>,
) -> LinalgResult<Array1<F>>
where
    F: Float + Zero + One + Copy + Debug,
{
    // Validate inputs
    check_1d(x, "x")?;
    check_1d(v, "v")?;
    check_sameshape(x, "x", v, "v")?;

    let eps = epsilon.unwrap_or_else(|| F::epsilon().sqrt());

    // Evaluate f at x
    let f_x = f(x)?;

    // Create x + eps*v
    let mut x_plus = x.to_owned();
    for i in 0..x.len() {
        x_plus[i] = x_plus[i] + eps * v[i];
    }

    // Evaluate f at x + eps*v
    let f_x_plus = f(&x_plus.view())?;

    // Compute (f(x + eps*v) - f(x)) / eps which approximates J*v
    let mut jvp = Array1::zeros(f_x.len());
    for i in 0..f_x.len() {
        jvp[i] = (f_x_plus[i] - f_x[i]) / eps;
    }

    Ok(jvp)
}

/// Compute the vector-Jacobian product (VJP) of a vector-valued function.
///
/// For a function f: R^n -> R^m and a vector v in R^m, computes v^T * J(f)(x),
/// where J(f)(x) is the Jacobian matrix of f at x. This is more efficient
/// than computing the full Jacobian when only the product is needed.
///
/// # Arguments
///
/// * `f` - Function mapping an n-dimensional vector to an m-dimensional vector
/// * `x` - Point at which to evaluate the vector-Jacobian product
/// * `v` - Vector to left-multiply with the Jacobian
/// * `epsilon` - Step size for finite difference approximation
///
/// # Returns
///
/// * Vector-Jacobian product as an n-dimensional vector
///
/// # Examples
///
/// ```
/// use scirs2_core::ndarray::{array, ArrayView1};
/// use scirs2_linalg::matrix_calculus::enhanced::vector_jacobian_product;
/// use scirs2_linalg::error::LinalgResult;
///
/// // Define a function f(x) = [x[0]^2, x[1]^3]
/// let f = |x: &ArrayView1<f64>| -> LinalgResult<scirs2_core::ndarray::Array1<f64>> {
///     let result = array![x[0] * x[0], x[1] * x[1] * x[1]];
///     Ok(result)
/// };
///
/// let x = array![2.0_f64, 3.0_f64];
/// let v = array![1.0_f64, 1.0_f64];
/// let vjp = vector_jacobian_product(f, &x.view(), &v.view(), None).expect("Operation failed");
///
/// // The Jacobian at [2,3] is [[4, 0], [0, 27]], so v^T*J = [4, 27]
/// assert!((vjp[0] - 4.0_f64).abs() < 1e-10_f64);
/// assert!((vjp[1] - 27.0_f64).abs() < 1e-10_f64);
/// ```
#[allow(dead_code)]
pub fn vector_jacobian_product<F>(
    f: impl Fn(&ArrayView1<F>) -> LinalgResult<Array1<F>> + Copy,
    x: &ArrayView1<F>,
    v: &ArrayView1<F>,
    epsilon: Option<F>,
) -> LinalgResult<Array1<F>>
where
    F: Float + Zero + One + Copy + Debug + std::ops::AddAssign,
{
    // One approach is to compute the full Jacobian and then perform the product
    // But for efficiency, we can compute the product directly using the chain rule

    let n = x.len();
    let f_x = f(x)?;
    let m = f_x.len();

    // Check if v has the right dimension
    if v.len() != m {
        return Err(LinalgError::ShapeError(format!(
            "Vector v must have same dimension as f(x): got {} vs {}",
            v.len(),
            m
        )));
    }

    let eps = epsilon.unwrap_or_else(|| F::epsilon().sqrt());
    let mut vjp = Array1::zeros(n);

    // We can compute v^T * J by accumulating the contributions from each component of v
    for i in 0..m {
        if v[i] == F::zero() {
            continue; // Skip zero components for efficiency
        }

        for j in 0..n {
            // Compute df_i/dx_j (the (i,j) entry of the Jacobian)
            let mut x_plus = x.to_owned();
            x_plus[j] += eps;

            // Evaluate f at perturbed point
            let f_x_plus = f(&x_plus.view())?;

            // Compute finite difference and accumulate in the product
            vjp[j] += v[i] * (f_x_plus[i] - f_x[i]) / eps;
        }
    }

    Ok(vjp)
}

/// Compute the Hessian-vector product (HVP) of a scalar-valued function.
///
/// For a function f: R^n -> R and a vector v in R^n, computes H(f)(x) * v,
/// where H(f)(x) is the Hessian matrix of f at x. This is more efficient
/// than computing the full Hessian when only the product is needed.
///
/// # Arguments
///
/// * `f` - Function mapping an n-dimensional vector to a scalar
/// * `x` - Point at which to evaluate the Hessian-vector product
/// * `v` - Vector to right-multiply with the Hessian
/// * `epsilon` - Step size of the central differences. Without one, two steps are combined to a
///   formula of fourth order
///
/// # Returns
///
/// * Hessian-vector product as an n-dimensional vector
///
/// # Examples
///
/// ```
/// use scirs2_core::ndarray::{array, ArrayView1};
/// use scirs2_linalg::matrix_calculus::enhanced::hessian_vector_product;
/// use scirs2_linalg::error::LinalgResult;
///
/// // Define a function f(x) = x[0]^2 + 2*x[1]^2 (Hessian is diag([2, 4]))
/// let f = |x: &ArrayView1<f64>| -> LinalgResult<f64> {
///     Ok(x[0] * x[0] + 2.0_f64 * x[1] * x[1])
/// };
///
/// let x = array![3.0_f64, 2.0_f64];
/// let v = array![1.0_f64, 1.0_f64];
/// let hvp = hessian_vector_product(f, &x.view(), &v.view(), None).expect("Operation failed");
///
/// // H*v = [2, 4] * [1, 1] = [2, 4]
/// assert!((hvp[0] - 2.0_f64).abs() < 1e-10_f64);
/// assert!((hvp[1] - 4.0_f64).abs() < 1e-10_f64);
/// ```
#[allow(dead_code)]
pub fn hessian_vector_product<F>(
    f: impl Fn(&ArrayView1<F>) -> LinalgResult<F> + Copy,
    x: &ArrayView1<F>,
    v: &ArrayView1<F>,
    epsilon: Option<F>,
) -> LinalgResult<Array1<F>>
where
    F: Float + Zero + One + Copy + Debug,
{
    // Validate inputs
    check_1d(x, "x")?;
    check_1d(v, "v")?;
    check_sameshape(x, "x", v, "v")?;

    central_hessian_product(f, x, v, epsilon)
}

/// Compute the gradient of a matrix-valued function with respect to a matrix input.
///
/// For a function F: R^(n×m) -> R, computes the gradient as an n×m matrix
/// where each element is the partial derivative of F with respect to that element.
///
/// # Arguments
///
/// * `f` - Function mapping an n×m matrix to a scalar
/// * `x` - Matrix point at which to evaluate the gradient
/// * `epsilon` - Step size for finite difference approximation
///
/// # Returns
///
/// * Gradient matrix of same shape as input matrix
///
/// # Examples
///
/// ```
/// use scirs2_core::ndarray::{array, ArrayView2};
/// use scirs2_linalg::matrix_calculus::enhanced::matrix_gradient;
/// use scirs2_linalg::error::LinalgResult;
///
/// // Define a function f(X) = tr(X^T X) = sum of squares of all elements
/// let f = |x: &ArrayView2<f64>| -> LinalgResult<f64> {
///     let sum_of_squares = x.iter().fold(0.0_f64, |acc, &val| acc + val * val);
///     Ok(sum_of_squares)
/// };
///
/// let x = array![[1.0_f64, 2.0_f64], [3.0_f64, 4.0_f64]];
/// let grad = matrix_gradient(f, &x.view(), None).expect("Operation failed");
///
/// // The gradient of sum of squares is 2*X
/// assert!((grad[[0, 0]] - 2.0_f64).abs() < 1e-10_f64);
/// assert!((grad[[0, 1]] - 4.0_f64).abs() < 1e-10_f64);
/// assert!((grad[[1, 0]] - 6.0_f64).abs() < 1e-10_f64);
/// assert!((grad[[1, 1]] - 8.0_f64).abs() < 1e-10_f64);
/// ```
#[allow(dead_code)]
pub fn matrix_gradient<F>(
    f: impl Fn(&ArrayView2<F>) -> LinalgResult<F>,
    x: &ArrayView2<F>,
    epsilon: Option<F>,
) -> LinalgResult<Array2<F>>
where
    F: Float + Zero + One + Copy + Debug,
{
    // Validate input
    check_2d(x, "x")?;

    let shape = x.shape();
    let rows = shape[0];
    let cols = shape[1];
    let eps = epsilon.unwrap_or_else(|| F::epsilon().sqrt());

    let f_x = f(x)?;

    let mut grad = Array2::zeros((rows, cols));

    for i in 0..rows {
        for j in 0..cols {
            // Perturb the (i,j) element
            let mut x_plus = x.to_owned();
            x_plus[[i, j]] = x_plus[[i, j]] + eps;

            // Evaluate f at perturbed point
            let f_x_plus = f(&x_plus.view())?;

            // Compute finite difference approximation
            grad[[i, j]] = (f_x_plus - f_x) / eps;
        }
    }

    Ok(grad)
}

/// Compute the Jacobian of a matrix-valued function with respect to a matrix input.
///
/// For a function F: R^(n×m) -> R^p, computes the Jacobian tensor which maps
/// variations in the input matrix to variations in the output vector.
///
/// # Arguments
///
/// * `f` - Function mapping an n×m matrix to a p-dimensional vector
/// * `x` - Matrix point at which to evaluate the Jacobian
/// * `epsilon` - Step size for finite difference approximation
///
/// # Returns
///
/// * Jacobian tensor of shape (p, n, m)
///
/// # Examples
///
/// ```
/// use scirs2_core::ndarray::{array, ArrayView2};
/// use scirs2_linalg::matrix_calculus::enhanced::matrix_jacobian;
/// use scirs2_linalg::error::LinalgResult;
///
/// // Define a function f(X) = [sum(X), sum(X^2)]
/// let f = |x: &ArrayView2<f64>| -> LinalgResult<scirs2_core::ndarray::Array1<f64>> {
///     let sum = x.sum();
///     let sum_of_squares = x.iter().fold(0.0_f64, |acc, &val| acc + val * val);
///     Ok(array![sum, sum_of_squares])
/// };
///
/// let x = array![[1.0_f64, 2.0_f64], [3.0_f64, 4.0_f64]];
/// let jac = matrix_jacobian(f, &x.view(), None).expect("Operation failed");
///
/// // For the sum, the Jacobian contains all ones
/// assert!((jac[[0, 0, 0]] - 1.0_f64).abs() < 1e-10_f64);
/// assert!((jac[[0, 0, 1]] - 1.0_f64).abs() < 1e-10_f64);
/// assert!((jac[[0, 1, 0]] - 1.0_f64).abs() < 1e-10_f64);
/// assert!((jac[[0, 1, 1]] - 1.0_f64).abs() < 1e-10_f64);
///
/// // For the sum of squares, the Jacobian contains 2*X
/// assert!((jac[[1, 0, 0]] - 2.0_f64).abs() < 1e-10_f64);
/// assert!((jac[[1, 0, 1]] - 4.0_f64).abs() < 1e-10_f64);
/// assert!((jac[[1, 1, 0]] - 6.0_f64).abs() < 1e-10_f64);
/// assert!((jac[[1, 1, 1]] - 8.0_f64).abs() < 1e-10_f64);
/// ```
#[allow(dead_code)]
pub fn matrix_jacobian<F>(
    f: impl Fn(&ArrayView2<F>) -> LinalgResult<Array1<F>>,
    x: &ArrayView2<F>,
    epsilon: Option<F>,
) -> LinalgResult<scirs2_core::ndarray::Array3<F>>
where
    F: Float + Zero + One + Copy + Debug,
{
    // Validate input
    check_2d(x, "x")?;

    let shape = x.shape();
    let rows = shape[0];
    let cols = shape[1];
    let eps = epsilon.unwrap_or_else(|| F::epsilon().sqrt());

    let f_x = f(x)?;
    let p = f_x.len();

    // Create a 3D tensor for the Jacobian
    let mut jac = scirs2_core::ndarray::Array3::zeros((p, rows, cols));

    for i in 0..rows {
        for j in 0..cols {
            // Perturb the (i,j) element
            let mut x_plus = x.to_owned();
            x_plus[[i, j]] = x_plus[[i, j]] + eps;

            // Evaluate f at perturbed point
            let f_x_plus = f(&x_plus.view())?;

            // Compute finite difference approximation for each output dimension
            for k in 0..p {
                jac[[k, i, j]] = (f_x_plus[k] - f_x[k]) / eps;
            }
        }
    }

    Ok(jac)
}

/// Compute the Taylor approximation of a scalar-valued function around a point.
///
/// For a function f: R^n -> R, computes the Taylor series approximation up to the given order
/// at point x, evaluated at point y.
///
/// # Arguments
///
/// * `f` - Function to approximate
/// * `x` - Point around which to Taylor expand
/// * `y` - Point at which to evaluate the approximation
/// * `order` - Maximum order of derivatives to include (0 = constant, 1 = linear, 2 = quadratic;
///   higher orders give the quadratic approximation)
/// * `epsilon` - Step size of the central differences. Without one, two steps are combined to a
///   formula of fourth order
///
/// # Returns
///
/// * Taylor approximation of f(y) based on derivatives at x
///
/// # Examples
///
/// ```
/// use scirs2_core::ndarray::{array, ArrayView1};
/// use scirs2_linalg::matrix_calculus::enhanced::taylor_approximation;
/// use scirs2_linalg::error::LinalgResult;
///
/// // Define a function f(x) = x[0]^2 + x[1]^2
/// let f = |x: &ArrayView1<f64>| -> LinalgResult<f64> {
///     Ok(x[0] * x[0] + x[1] * x[1])
/// };
///
/// let x = array![1.0_f64, 1.0_f64];  // Point around which to expand
/// let y = array![1.1_f64, 1.2_f64];  // Point to evaluate
///
/// // Zero-order approximation (constant term only)
/// let approx0 = taylor_approximation(f, &x.view(), &y.view(), 0, None).expect("Operation failed");
/// assert!((approx0 - 2.0_f64).abs() < 1e-10_f64);  // f(1,1) = 2
///
/// // First-order approximation (add linear terms)
/// let approx1 = taylor_approximation(f, &x.view(), &y.view(), 1, None).expect("Operation failed");
/// // f(1,1) + ∇f(1,1)·(y-x) = 2 + [2,2]·[0.1,0.2] = 2 + 0.6 = 2.6
/// assert!((approx1 - 2.6_f64).abs() < 1e-10_f64);
///
/// // Second-order approximation (add quadratic terms)
/// let approx2 = taylor_approximation(f, &x.view(), &y.view(), 2, None).expect("Operation failed");
/// // Should be closer to true value f(1.1,1.2) = 1.21 + 1.44 = 2.65
/// assert!((approx2 - 2.65_f64).abs() < 1e-10_f64);
/// ```
#[allow(dead_code)]
pub fn taylor_approximation<F>(
    f: impl Fn(&ArrayView1<F>) -> LinalgResult<F> + Copy,
    x: &ArrayView1<F>,
    y: &ArrayView1<F>,
    order: usize,
    epsilon: Option<F>,
) -> LinalgResult<F>
where
    F: Float + Zero + One + Copy + Debug,
{
    // Validate inputs
    check_1d(x, "x")?;
    check_1d(y, "y")?;
    check_sameshape(x, "x", y, "y")?;

    // Start with the constant term
    let mut approx = f(x)?;

    if order == 0 {
        return Ok(approx);
    }

    // Compute the first order terms (gradient)
    let grad = central_gradient(f, x, epsilon)?;

    // Compute y - x
    let diff = y - x;

    // Add the linear term: approx += gradient · (y - x)
    let linear_term = grad
        .iter()
        .zip(diff.iter())
        .fold(F::zero(), |acc, (&g, &d)| acc + g * d);

    approx = approx + linear_term;

    if order == 1 {
        return Ok(approx);
    }

    // For higher order terms, we need the Hessian
    if order >= 2 {
        let n = x.len();
        let hessian = central_hessian(f, x, epsilon)?;

        // Add the quadratic term: approx += 0.5 * (y - x)^T * H * (y - x)
        let mut quadratic_term = F::zero();
        for i in 0..n {
            for j in 0..n {
                quadratic_term = quadratic_term + diff[i] * hessian[[i, j]] * diff[j];
            }
        }
        quadratic_term =
            quadratic_term * F::from(0.5).expect("Failed to convert constant to float");

        approx = approx + quadratic_term;
    }

    // Higher order terms could be added here for order > 2

    Ok(approx)
}

/// Compute the numerical critical points of a scalar-valued function.
///
/// From every point of a grid, a damped Newton iteration looks for a zero of the gradient. Each
/// point found inside of the domain is returned once. A critical point is missed when no
/// iteration ends there, so the grid should be finer than the distance between such points.
///
/// # Arguments
///
/// * `f` - Function to analyze
/// * `domain` - Array of (min, max) pairs defining the search domain
/// * `grid_points` - Number of points per dimension
/// * `threshold` - A point is returned when the length of the gradient there is below this value
///
/// # Returns
///
/// * Vector of critical points (local minima, maxima, or saddle points)
///
/// # Examples
///
/// ```
/// use scirs2_core::ndarray::{array, ArrayView1};
/// use scirs2_linalg::matrix_calculus::enhanced::find_critical_points;
/// use scirs2_linalg::error::LinalgResult;
///
/// // Define a function f(x) = (x[0]-1)^2 + (x[1]+2)^2 with minimum at (1,-2)
/// let f = |x: &ArrayView1<f64>| -> LinalgResult<f64> {
///     Ok((x[0] - 1.0_f64).powi(2) + (x[1] + 2.0_f64).powi(2))
/// };
///
/// let domain = array![[-3.0_f64, 3.0_f64], [-5.0_f64, 1.0_f64]];  // Search domain
/// let grid_points = 10;  // Use a 10x10 grid for this example
/// let threshold = 0.2_f64;   // Tolerance for gradient magnitude
///
/// let critical_points = find_critical_points(f, &domain.view(), grid_points, threshold).expect("Operation failed");
///
/// // Should find a point close to (1, -2)
/// assert!(critical_points.len() > 0);
/// let found_min = critical_points.iter().any(|point| {
///     (point[0] - 1.0_f64).abs() < 0.5_f64 && (point[1] + 2.0_f64).abs() < 0.5_f64
/// });
/// assert!(found_min);
/// ```
#[allow(dead_code)]
pub fn find_critical_points<F>(
    f: impl Fn(&ArrayView1<F>) -> LinalgResult<F> + Copy,
    domain: &ArrayView2<F>,
    grid_points: usize,
    threshold: F,
) -> LinalgResult<Vec<Array1<F>>>
where
    F: Float + Zero + One + Copy + Debug,
{
    // Validate inputs
    check_2d(domain, "domain")?;

    if domain.ncols() != 2 {
        return Err(LinalgError::ShapeError(format!(
            "Domain should be an nx2 array of (min, max) pairs, got shape {:?}",
            domain.shape()
        )));
    }

    if grid_points < 2 {
        return Err(LinalgError::InvalidInputError(
            "Grid _points must be at least 2 per dimension".to_string(),
        ));
    }

    let dims = domain.nrows();
    let mut critical_points = Vec::new();

    // Generate a grid of test _points
    // For each dimension, create a set of _points
    let mut grid_dimensions = Vec::with_capacity(dims);
    for i in 0..dims {
        let min = domain[[i, 0]];
        let max = domain[[i, 1]];

        let mut points = Vec::with_capacity(grid_points);
        for j in 0..grid_points {
            let t = F::from(j as f64 / (grid_points - 1) as f64).expect("Operation failed");
            points.push(min + t * (max - min));
        }

        grid_dimensions.push(points);
    }

    // Now generate all combinations of _points in the grid
    fn generate_grid_points<F: Float + Copy>(
        dims: &[Vec<F>],
        current: &mut Vec<F>,
        index: usize,
        result: &mut Vec<Array1<F>>,
    ) {
        if index == dims.len() {
            // We have a complete point
            result.push(Array1::from_vec(current.clone()));
            return;
        }

        for &value in &dims[index] {
            current.push(value);
            generate_grid_points(dims, current, index + 1, result);
            current.pop();
        }
    }

    let mut all_grid_points = Vec::new();
    generate_grid_points(&grid_dimensions, &mut Vec::new(), 0, &mut all_grid_points);

    // Two results closer than this are the same point
    let hundred = F::from(100.0).ok_or_else(|| {
        LinalgError::ComputationError("Failed to convert constant to float".to_string())
    })?;
    let cells = F::from(grid_points - 1).unwrap_or_else(F::one);
    let widths = Array1::from_shape_fn(dims, |i| (domain[[i, 1]] - domain[[i, 0]]).abs());

    for point in all_grid_points {
        let Some((point, slope)) = nearby_critical_point(f, point, &widths)? else {
            continue;
        };
        let inside = (0..dims).all(|i| {
            let margin = widths[i] * F::epsilon().sqrt();
            point[i] >= domain[[i, 0]] - margin && point[i] <= domain[[i, 1]] + margin
        });
        let known = critical_points.iter().any(|other: &Array1<F>| {
            (0..dims).all(|i| (other[i] - point[i]).abs() <= widths[i] / (cells * hundred))
        });
        if slope < threshold && inside && !known {
            critical_points.push(point);
        }
    }

    Ok(critical_points)
}

/// Follow the gradient's own Newton iteration from a start point to a zero of the gradient
///
/// Returns the point and the length of the gradient there, or `None` where the function has no
/// finite value. The steps are damped (Levenberg-Marquardt), so that a singular Hessian is allowed.
fn nearby_critical_point<F>(
    f: impl Fn(&ArrayView1<F>) -> LinalgResult<F> + Copy,
    start: Array1<F>,
    widths: &Array1<F>,
) -> LinalgResult<Option<(Array1<F>, F)>>
where
    F: Float + Debug,
{
    let ten = F::from(10.0).unwrap_or_else(F::one);
    let length = |g: &Array1<F>| g.iter().fold(F::zero(), |sum, &v| sum + v * v).sqrt();
    let n = start.len();
    let mut point = start;
    let mut grad = central_gradient(f, &point.view(), None)?;
    let mut slope = length(&grad);
    if !slope.is_finite() {
        return Ok(None);
    }
    let mut damping = F::epsilon().sqrt();

    'steps: for _ in 0..100 {
        if slope == F::zero() {
            break;
        }
        let hessian = central_hessian(f, &point.view(), None)?;
        let sum = |term: &dyn Fn(usize) -> F| (0..n).fold(F::zero(), |sum, k| sum + term(k));
        let normal =
            Array2::from_shape_fn((n, n), |(i, j)| sum(&|k| hessian[[k, i]] * hessian[[k, j]]));
        let right = Array1::from_shape_fn(n, |i| sum(&|k| hessian[[k, i]] * grad[k]));
        let size = (0..n).fold(F::zero(), |m, i| m.max(normal[[i, i]]));
        if size == F::zero() || !size.is_finite() {
            break;
        }
        for _ in 0..12 {
            let mut system = normal.clone();
            for i in 0..n {
                system[[i, i]] = system[[i, i]] + damping * size;
            }
            if let Some(step) = solve_positive(system, &right) {
                let next = Array1::from_shape_fn(n, |i| point[i] - step[i]);
                let next_grad = central_gradient(f, &next.view(), None);
                if let Ok(next_grad) = next_grad {
                    let next_slope = length(&next_grad);
                    if next_slope < slope {
                        let small =
                            (0..n).all(|i| step[i].abs() <= widths[i] * F::epsilon().sqrt() / ten);
                        point = next;
                        grad = next_grad;
                        slope = next_slope;
                        damping = damping / ten;
                        if small {
                            break 'steps;
                        }
                        continue 'steps;
                    }
                }
            }
            damping = damping.max(F::epsilon()) * ten;
        }
        break;
    }
    Ok(Some((point, slope)))
}

/// Solve a symmetric positive definite system by the Cholesky factorization
fn solve_positive<F: Float>(mut a: Array2<F>, b: &Array1<F>) -> Option<Array1<F>> {
    let n = b.len();
    let mut x = b.clone();
    for i in 0..n {
        for j in 0..=i {
            let mut sum = a[[i, j]];
            for k in 0..j {
                sum = sum - a[[i, k]] * a[[j, k]];
            }
            if i != j {
                a[[i, j]] = sum / a[[j, j]];
            } else if sum > F::zero() {
                a[[i, i]] = sum.sqrt();
            } else {
                return None;
            }
        }
        let mut sum = x[i];
        for k in 0..i {
            sum = sum - a[[i, k]] * x[k];
        }
        x[i] = sum / a[[i, i]];
    }
    for i in (0..n).rev() {
        let mut sum = x[i];
        for k in i + 1..n {
            sum = sum - a[[k, i]] * x[k];
        }
        x[i] = sum / a[[i, i]];
    }
    Some(x)
}

#[cfg(test)]
mod tests {
    use super::*;
    use approx::assert_abs_diff_eq;
    use scirs2_core::ndarray::array;

    #[test]
    fn test_jacobian_vector_product() {
        // Function: f(x) = [x[0]^2, x[1]^3]
        let f = |x: &ArrayView1<f64>| -> LinalgResult<Array1<f64>> {
            let result = array![x[0] * x[0], x[1] * x[1] * x[1]];
            Ok(result)
        };

        let x = array![2.0, 3.0];
        let v = array![1.0, 1.0];
        let jvp = jacobian_vector_product(f, &x.view(), &v.view(), None).expect("Operation failed");

        // The Jacobian at [2,3] is [[4, 0], [0, 27]], so J*v = [4, 27]
        assert_abs_diff_eq!(jvp[0], 4.0, epsilon = 1e-8);
        assert_abs_diff_eq!(jvp[1], 27.0, epsilon = 1e-8);
    }

    #[test]
    fn test_vector_jacobian_product() {
        // Function: f(x) = [x[0]^2, x[1]^3]
        let f = |x: &ArrayView1<f64>| -> LinalgResult<Array1<f64>> {
            let result = array![x[0] * x[0], x[1] * x[1] * x[1]];
            Ok(result)
        };

        let x = array![2.0, 3.0];
        let v = array![1.0, 1.0];
        let vjp = vector_jacobian_product(f, &x.view(), &v.view(), None).expect("Operation failed");

        // The Jacobian at [2,3] is [[4, 0], [0, 27]], so v^T*J = [4, 27]
        assert_abs_diff_eq!(vjp[0], 4.0, epsilon = 1e-8);
        assert_abs_diff_eq!(vjp[1], 27.0, epsilon = 1e-8);
    }

    #[test]
    fn test_hessian_vector_product() {
        // Function: f(x) = x[0]^2 + 2*x[1]^2
        let f = |x: &ArrayView1<f64>| -> LinalgResult<f64> { Ok(x[0] * x[0] + 2.0 * x[1] * x[1]) };

        let x = array![3.0, 2.0];
        let v = array![1.0, 1.0];
        let hvp = hessian_vector_product(f, &x.view(), &v.view(), None).expect("Operation failed");

        // Hessian is diag([2, 4]), so H*v = [2, 4]
        assert_abs_diff_eq!(hvp[0], 2.0, epsilon = 1e-6);
        assert_abs_diff_eq!(hvp[1], 4.0, epsilon = 1e-6);
    }

    #[test]
    fn testmatrix_gradient() {
        // Function: f(X) = tr(X^T X) = sum of squares of all elements
        let f = |x: &ArrayView2<f64>| -> LinalgResult<f64> {
            let sum_of_squares = x.iter().fold(0.0, |acc, &val| acc + val * val);
            Ok(sum_of_squares)
        };

        let x = array![[1.0, 2.0], [3.0, 4.0]];
        let grad = matrix_gradient(f, &x.view(), None).expect("Operation failed");

        // The gradient of sum of squares is 2*X
        assert_abs_diff_eq!(grad[[0, 0]], 2.0, epsilon = 1e-8);
        assert_abs_diff_eq!(grad[[0, 1]], 4.0, epsilon = 1e-8);
        assert_abs_diff_eq!(grad[[1, 0]], 6.0, epsilon = 1e-8);
        assert_abs_diff_eq!(grad[[1, 1]], 8.0, epsilon = 1e-8);
    }

    #[test]
    fn testmatrix_jacobian() {
        // Function: f(X) = [sum(X), sum(X^2)]
        let f = |x: &ArrayView2<f64>| -> LinalgResult<Array1<f64>> {
            let sum = x.sum();
            let sum_of_squares = x.iter().fold(0.0, |acc, &val| acc + val * val);
            Ok(array![sum, sum_of_squares])
        };

        let x = array![[1.0, 2.0], [3.0, 4.0]];
        let jac = matrix_jacobian(f, &x.view(), None).expect("Operation failed");

        // For the sum, the Jacobian contains all ones
        assert_abs_diff_eq!(jac[[0, 0, 0]], 1.0, epsilon = 1e-8);
        assert_abs_diff_eq!(jac[[0, 0, 1]], 1.0, epsilon = 1e-8);
        assert_abs_diff_eq!(jac[[0, 1, 0]], 1.0, epsilon = 1e-8);
        assert_abs_diff_eq!(jac[[0, 1, 1]], 1.0, epsilon = 1e-8);

        // For the sum of squares, the Jacobian contains 2*X
        assert_abs_diff_eq!(jac[[1, 0, 0]], 2.0, epsilon = 1e-8);
        assert_abs_diff_eq!(jac[[1, 0, 1]], 4.0, epsilon = 1e-8);
        assert_abs_diff_eq!(jac[[1, 1, 0]], 6.0, epsilon = 1e-8);
        assert_abs_diff_eq!(jac[[1, 1, 1]], 8.0, epsilon = 1e-8);
    }

    #[test]
    fn test_taylor_approximation() {
        // Function: f(x) = x[0]^2 + x[1]^2
        let f = |x: &ArrayView1<f64>| -> LinalgResult<f64> { Ok(x[0] * x[0] + x[1] * x[1]) };

        let x = array![1.0, 1.0]; // Point around which to expand
        let y = array![1.1, 1.2]; // Point to evaluate

        // Zero-order approximation (constant term only)
        let approx0 =
            taylor_approximation(f, &x.view(), &y.view(), 0, None).expect("Operation failed");
        assert_abs_diff_eq!(approx0, 2.0, epsilon = 1e-10); // f(1,1) = 2

        // First-order approximation (add linear terms)
        let approx1 =
            taylor_approximation(f, &x.view(), &y.view(), 1, None).expect("Operation failed");
        // f(1,1) + ∇f(1,1)·(y-x) = 2 + [2,2]·[0.1,0.2] = 2 + 0.6 = 2.6
        assert_abs_diff_eq!(approx1, 2.6, epsilon = 1e-8);

        // Second-order approximation (add quadratic terms)
        let approx2 =
            taylor_approximation(f, &x.view(), &y.view(), 2, None).expect("Operation failed");
        // Should be close to true value f(1.1,1.2) = 1.21 + 1.44 = 2.65
        assert_abs_diff_eq!(approx2, 2.65, epsilon = 1e-8);

        // Compare with actual value
        let actual = f(&y.view()).expect("Operation failed");
        assert_abs_diff_eq!(actual, 2.65, epsilon = 1e-10);
    }

    #[test]
    fn test_find_critical_points() {
        // Function: f(x) = (x[0]-1)^2 + (x[1]+2)^2 with minimum at (1,-2)
        let f = |x: &ArrayView1<f64>| -> LinalgResult<f64> {
            Ok((x[0] - 1.0).powi(2) + (x[1] + 2.0).powi(2))
        };

        let domain = array![[-3.0, 3.0], [-5.0, 1.0]]; // Search domain containing the minimum
        let grid_points = 10; // Use a 10x10 grid
        let threshold = 0.2; // Tolerance for gradient magnitude

        let critical_points = find_critical_points(f, &domain.view(), grid_points, threshold)
            .expect("Operation failed");

        // Should find a point close to (1, -2)
        assert!(!critical_points.is_empty());

        // Check if any point is close to the true minimum
        let found_min = critical_points
            .iter()
            .any(|point| (point[0] - 1.0).abs() < 0.5 && (point[1] + 2.0).abs() < 0.5);

        assert!(found_min);
    }
}
