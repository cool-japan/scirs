//! Shared kernels of the matrix equation solvers, in `f64`
//!
//! Every public Sylvester, Lyapunov, Stein and Riccati function of `matrix_equations`,
//! `matrix_dynamics`, `control`, `control_theory` and `matrix_functions` that needs an invariant
//! subspace ends here. The kernels work on complex Schur forms and on the matrix sign function,
//! because an invariant subspace of a real matrix is not spanned by the real parts of its complex
//! eigenvectors.

use crate::error::{LinalgError, LinalgResult};
use crate::matrix_functions::kernel::symmetric_eigen;
use scirs2_core::ndarray::{s, Array1, Array2, ArrayView2, Axis};
use scirs2_core::numeric::matrix_functions::{complex_schur, signm};
use scirs2_core::numeric::{Complex64, Float};

type Matrix = Array2<f64>;

pub(crate) fn widen<F: Float>(a: &ArrayView2<F>) -> Matrix {
    a.mapv(|x| x.to_f64().unwrap_or(f64::NAN))
}

pub(crate) fn narrow<F: Float>(a: &Matrix) -> Array2<F> {
    a.mapv(|x| F::from(x).unwrap_or_else(F::nan))
}

fn largest(a: &Matrix) -> f64 {
    a.iter().fold(0.0, |m, x| m.max(x.abs()))
}

fn symmetrized(a: &Matrix) -> Matrix {
    (a + &a.t()) * 0.5
}

/// Which equation [`linear_equation`] solves
#[derive(Clone, Copy, PartialEq)]
pub(crate) enum Equation {
    /// `A X + X B = C`
    Sylvester,
    /// `X - A X B = C`
    Stein,
}

/// Solves one of the equations on the complex Schur forms of `a` and `b` (Bartels and Stewart).
pub(crate) fn linear_equation(
    kind: Equation,
    a: &Matrix,
    b: &Matrix,
    c: &Matrix,
) -> LinalgResult<Matrix> {
    let (m, n) = c.dim();
    if m == 0 || n == 0 {
        return Ok(Matrix::zeros((m, n)));
    }
    let complex = |a: &Matrix| a.mapv(|x| Complex64::new(x, 0.0));
    let (q, t) = complex_schur(&complex(a).view())?;
    let (p, r) = complex_schur(&complex(b).view())?;
    let adjoint = |a: &Array2<Complex64>| a.t().mapv(|z| z.conj());
    let mut y = adjoint(&q).dot(&complex(c)).dot(&p);

    let size = |t: &Array2<Complex64>| t.iter().fold(0.0_f64, |m, z| m.max(z.norm()));
    let scale = match kind {
        Equation::Sylvester => size(&t) + size(&r),
        Equation::Stein => 1.0 + size(&t) * size(&r),
    };
    let level = f64::EPSILON * (m + n) as f64 * scale;
    for j in 0..n {
        // what the columns before this one contribute
        let known = y.slice(s![.., ..j]).dot(&r.slice(s![..j, j]));
        let mut column = match kind {
            Equation::Sylvester => &y.column(j) - &known,
            Equation::Stein => &y.column(j) + &t.dot(&known),
        };
        let shift = r[[j, j]];
        for i in (0..m).rev() {
            let tail = t.slice(s![i, i + 1..]).dot(&column.slice(s![i + 1..]));
            let (numerator, pivot) = match kind {
                Equation::Sylvester => (column[i] - tail, t[[i, i]] + shift),
                Equation::Stein => (column[i] + tail * shift, 1.0 - t[[i, i]] * shift),
            };
            if pivot.norm() <= level {
                return Err(LinalgError::SingularMatrixError(
                    match kind {
                        Equation::Sylvester => {
                            "AX + XB = C has no unique solution: A and -B share an eigenvalue"
                        }
                        Equation::Stein => {
                            "X - AXB = C has no unique solution: eigenvalues of A and B have the product 1"
                        }
                    }
                    .to_string(),
                ));
            }
            column[i] = numerator / pivot;
        }
        y.column_mut(j).assign(&column);
    }
    Ok(q.dot(&y).dot(&adjoint(&p)).mapv(|z| z.re))
}

/// The matrices of an algebraic Riccati equation
pub(crate) struct Riccati {
    a: Matrix,
    b: Matrix,
    q: Matrix,
    r: Matrix,
}

impl Riccati {
    /// # Errors
    ///
    /// If the shapes do not fit together.
    pub(crate) fn new<F: Float>(
        a: &ArrayView2<F>,
        b: &ArrayView2<F>,
        q: &ArrayView2<F>,
        r: &ArrayView2<F>,
    ) -> LinalgResult<Self> {
        let (n, m) = b.dim();
        for (name, shape, expected) in [("A", a.dim(), n), ("Q", q.dim(), n), ("R", r.dim(), m)] {
            if shape != (expected, expected) {
                return Err(LinalgError::ShapeError(format!(
                    "Riccati equation: B is {n}x{m}, so {name} must be {expected}x{expected}, not {}x{}",
                    shape.0, shape.1
                )));
            }
        }
        Ok(Self {
            a: widen(a),
            b: widen(b),
            q: widen(q),
            r: widen(r),
        })
    }

    /// `B R^-1 B'`
    fn control_weight(&self) -> LinalgResult<Matrix> {
        let weighted = crate::solve::solve_multiple(&self.r.view(), &self.b.t(), None)?;
        Ok(symmetrized(&self.b.dot(&weighted)))
    }

    /// The solution of `A'X + XA - X B R^-1 B' X + Q = 0` for which `A - B R^-1 B' X` is stable
    ///
    /// # Errors
    ///
    /// If no such solution exists.
    pub(crate) fn continuous(&self) -> LinalgResult<Matrix> {
        let (a, q, s) = (&self.a, &self.q, self.control_weight()?);
        let n = a.nrows();
        let scale = unit(q, &s);
        let mut h = Matrix::zeros((2 * n, 2 * n));
        h.slice_mut(s![..n, ..n]).assign(a);
        h.slice_mut(s![..n, n..]).assign(&(&s * -scale));
        h.slice_mut(s![n.., ..n]).assign(&(q / -scale));
        h.slice_mut(s![n.., n..]).assign(&a.t().mapv(|x| -x));
        let start = stable_graph(&h)? * scale;

        let residual = |x: &Matrix| {
            let (one, two) = (a.t().dot(x), x.dot(&s).dot(x));
            // the rounding errors of X S X follow the absolute values of its terms
            let sizes = x.mapv(f64::abs);
            let terms = largest(&sizes.dot(&s.mapv(f64::abs)).dot(&sizes));
            let size = largest(&one).max(terms).max(largest(q));
            (&one + &one.t() - two + q, size)
        };
        // Newton's method: A_c'D + D A_c = -residual with A_c = A - S X
        let step = |x: &Matrix, residual: &Matrix| {
            let closed = a - &s.dot(x);
            linear_equation(
                Equation::Sylvester,
                &closed.t().to_owned(),
                &closed,
                &-residual,
            )
        };
        refined(start, residual, step)
    }

    /// The solution of `X = A'XA - A'XB (R + B'XB)^-1 B'XA + Q` for which `A - B K` with
    /// `K = (R + B'XB)^-1 B'XA` is stable
    ///
    /// # Errors
    ///
    /// If no such solution exists.
    pub(crate) fn discrete(&self) -> LinalgResult<Matrix> {
        let (a, b, q, s) = (&self.a, &self.b, &self.q, self.control_weight()?);
        let n = a.nrows();
        let scale = unit(q, &s);
        // [I; X] spans the space of the eigenvalues inside the unit circle of the pencil
        // [A 0; -Q I] - z [I S; 0 A']. (z - 1) / (z + 1) maps the unit disk to the left half plane.
        let mut left = Matrix::eye(2 * n);
        left.slice_mut(s![..n, ..n]).assign(a);
        left.slice_mut(s![n.., ..n]).assign(&(q / -scale));
        let mut right = Matrix::eye(2 * n);
        right.slice_mut(s![..n, n..]).assign(&(&s * scale));
        right.slice_mut(s![n.., n..]).assign(&a.t());
        let h =
            crate::solve::solve_multiple(&(&left + &right).view(), &(&left - &right).view(), None)
                .map_err(|e| no_solution(&e.to_string()))?;
        let start = stable_graph(&h)? * scale;

        let gain = |x: &Matrix| {
            let xb = x.dot(b);
            let weight = &self.r + &b.t().dot(&xb);
            crate::solve::solve_multiple(&weight.view(), &xb.t().dot(a).view(), None)
        };
        let residual = |x: &Matrix| {
            let xa = x.dot(a);
            let (one, two) = match gain(x) {
                Ok(k) => (a.t().dot(&xa), xa.t().dot(b).dot(&k)),
                Err(_) => return (x.mapv(|_| f64::NAN), 0.0),
            };
            let size = largest(&one).max(largest(&two)).max(largest(q));
            (one - two + q - x, size)
        };
        // Newton's method (Hewer): D - A_c'D A_c = residual with A_c = A - B K
        let step = |x: &Matrix, residual: &Matrix| {
            let closed = a - &b.dot(&gain(x)?);
            linear_equation(Equation::Stein, &closed.t().to_owned(), &closed, residual)
        };
        refined(start, residual, step)
    }
}

fn no_solution(reason: &str) -> LinalgError {
    LinalgError::ComputationError(format!(
        "Riccati equation: no stabilizing solution ({reason})"
    ))
}

/// Power of two near the size of `X`, so that the units of `Q` and `R` do not matter
fn unit(q: &Matrix, s: &Matrix) -> f64 {
    let exponent = (0.5 * (largest(q) / largest(s)).log2()).round();
    if exponent.is_finite() {
        exponent.exp2()
    } else {
        1.0
    }
}

/// The matrix `X` for which the columns of `[I; X]` span the space of the eigenvalues of `h` with
/// negative real part, on which `sign(h)` is -1: `(sign(h) + I) [I; X] = 0`.
fn stable_graph(h: &Matrix) -> LinalgResult<Matrix> {
    let n = h.nrows() / 2;
    let sign = signm(&h.view()).map_err(|e| no_solution(&e.to_string()))?;
    let shifted = sign + Matrix::eye(2 * n);
    if (0.5 * shifted.diag().sum()).round() != n as f64 {
        return Err(no_solution("too few stable eigenvalues"));
    }
    // 2 n equations for each column of X. They contradict each other if there is no such X,
    // because B does not reach an unstable mode.
    let (left, right) = shifted.view().split_at(Axis(1), n);
    let mut x = Matrix::zeros((n, n));
    for (mut column, known) in x.columns_mut().into_iter().zip(left.columns()) {
        let solution = crate::lstsq(&right, &known.mapv(|v| -v).view(), None)?.x;
        let misfit = right.dot(&solution) + known;
        let length = |v: &Array1<f64>| v.dot(v).sqrt();
        let size =
            length(&right.mapv(f64::abs).dot(&solution.mapv(f64::abs))) + length(&known.to_owned());
        // also true for NaN
        let distance = length(&misfit);
        if distance.is_nan() || distance > f64::EPSILON.sqrt() * size {
            return Err(no_solution("(A, B) cannot be stabilized"));
        }
        column.assign(&solution);
    }
    Ok(symmetrized(&x))
}

/// Newton steps as long as the residual falls. `residual` returns the residual and the size of the
/// terms that it is the sum of.
fn refined(
    start: Matrix,
    residual: impl Fn(&Matrix) -> (Matrix, f64),
    step: impl Fn(&Matrix, &Matrix) -> LinalgResult<Matrix>,
) -> LinalgResult<Matrix> {
    let mut x = start;
    let (mut r, mut size) = residual(&x);
    for _ in 0..4 {
        let Ok(change) = step(&x, &symmetrized(&r)) else {
            break;
        };
        let next = symmetrized(&(&x + &change));
        let (next_r, next_size) = residual(&next);
        let (old, new) = (largest(&r), largest(&next_r));
        if new >= old || !new.is_finite() {
            break;
        }
        (x, r, size) = (next, next_r, next_size);
        if new > 0.5 * old {
            break;
        }
    }
    let error = r.iter().fold(0.0_f64, |m, v| m + v.abs());
    if error.is_nan() || error > f64::EPSILON.sqrt() * size.max(largest(&x)) {
        return Err(no_solution("the equation is too badly conditioned"));
    }
    Ok(x)
}

/// A model of lower order, `(W'A T, W'B, C T, T)`, and all Hankel singular values
pub(crate) struct Balanced {
    pub(crate) hankel_singular_values: Vec<f64>,
    /// `T`, one column per state that is kept
    pub(crate) transform: Matrix,
    /// `W` with `W'T = I`
    pub(crate) left: Matrix,
}

/// Square root method for balanced truncation to `order` states, from the Gramians `wc` and `wo`.
///
/// # Errors
///
/// If fewer than `order` states are both controllable and observable.
pub(crate) fn balance(wc: &Matrix, wo: &Matrix, order: usize) -> LinalgResult<Balanced> {
    // W = L L' also for a singular Gramian
    let root = |w: &Matrix| -> LinalgResult<Matrix> {
        let (values, mut vectors) = symmetric_eigen(&symmetrized(w).view())?;
        // the roots of rounding errors would look like small singular values
        let level = f64::EPSILON * values.len() as f64 * values.iter().fold(0.0, |m, v| v.max(m));
        for (mut column, value) in vectors.columns_mut().into_iter().zip(values) {
            column *= if value > level { value.sqrt() } else { 0.0 };
        }
        Ok(vectors)
    };
    let (l, k) = (root(wc)?, root(wo)?);
    let (u, values, vt) = crate::svd(&k.t().dot(&l).view(), false, None)?;
    let level = 1e2 * f64::EPSILON * values.first().copied().unwrap_or(0.0);
    if order > 0 && values.get(order - 1).is_none_or(|v| *v <= level) {
        return Err(LinalgError::ComputationError(format!(
            "balanced truncation: fewer than {order} states are both controllable and observable"
        )));
    }
    let mut transform = l.dot(&vt.t().slice(s![.., ..order]));
    let mut left = k.dot(&u.slice(s![.., ..order]));
    for i in 0..order {
        let factor = 1.0 / values[i].sqrt();
        transform.column_mut(i).mapv_inplace(|x| x * factor);
        left.column_mut(i).mapv_inplace(|x| x * factor);
    }
    Ok(Balanced {
        hankel_singular_values: values.to_vec(),
        transform,
        left,
    })
}
