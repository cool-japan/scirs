//! Linear equations and least squares, matrix equations, and their gradients.

use crate::op::{ComputeContext, GradientContext, Op, OpError};
use crate::tensor::Tensor;
use crate::tensor_ops::matrix_calculus::{append_unsupported_grad, solve_columns};
use crate::tensor_ops::matrix_ops::{compute_pseudo_inverse, pseudo_inverse_vjp};
use crate::Float;
use scirs2_core::ndarray::{s, Array2, ArrayD, ArrayView2, Axis, Ix2};

/// The equations that the operations of this module solve. The last input is the right-hand side.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Equation {
    /// `A X = B`
    Linear,
    /// `min ‖A X − B‖`, of all solutions the smallest
    LeastSquares,
    /// `A X = B` for a symmetric positive definite `A`
    PositiveDefinite,
    /// `A X + X B = C`
    Sylvester,
    /// `A X + X Aᵀ = Q`
    Lyapunov,
}

impl Equation {
    fn inputs(self) -> usize {
        if self == Equation::Sylvester {
            3
        } else {
            2
        }
    }

    fn solve<F: Float>(self, inputs: &[Array2<F>]) -> Result<Array2<F>, OpError> {
        let (a, right) = (inputs[0].view(), inputs[self.inputs() - 1].view());
        if self != Equation::LeastSquares && a.nrows() != a.ncols() {
            return Err(OpError::IncompatibleShape(format!(
                "{self:?} equation: the matrix A must be square"
            )));
        }
        if a.nrows() != right.nrows() {
            return Err(OpError::IncompatibleShape(format!(
                "{self:?} equation: {} rows on the left, {} on the right",
                a.nrows(),
                right.nrows()
            )));
        }
        match self {
            Equation::Linear => solve_columns(&a, &right),
            Equation::LeastSquares => Ok(compute_pseudo_inverse(&a)?.dot(&right)),
            Equation::PositiveDefinite => solve_positive_definite(&a, &right),
            Equation::Sylvester => solve_sylvester_schur(&a, &inputs[1].view(), &right),
            Equation::Lyapunov => solve_sylvester_schur(&a, &a.t(), &right),
        }
    }

    /// The gradients of all inputs for the solution `x` and its gradient `gx`
    fn backward<F: Float>(
        self,
        inputs: &[Array2<F>],
        x: &Array2<F>,
        gx: &Array2<F>,
    ) -> Result<Vec<Array2<F>>, OpError> {
        let a = inputs[0].view();
        let minus = |m: Array2<F>| m.mapv(|v| -v);
        Ok(match self {
            Equation::Linear => {
                let gb = solve_columns(&a.t(), &gx.view())?;
                vec![minus(gb.dot(&x.t())), gb]
            }
            Equation::PositiveDefinite => {
                // The gradient in the space of the symmetric matrices
                let gb = solve_positive_definite(&a, &gx.view())?;
                let half = F::from(0.5).unwrap_or_else(F::one);
                let ga = gb.dot(&x.t());
                vec![(&ga + &ga.t()).mapv(|v| -v * half), gb]
            }
            Equation::LeastSquares => {
                let p = compute_pseudo_inverse(&a)?;
                let gp = gx.dot(&inputs[1].t());
                vec![
                    pseudo_inverse_vjp(&a, &p.view(), &gp.view())?,
                    p.t().dot(gx),
                ]
            }
            Equation::Sylvester => {
                // The adjoint equation Aᵀ S + S Bᵀ = gx
                let gc = solve_sylvester_schur(&a.t(), &inputs[1].t(), &gx.view())?;
                vec![minus(gc.dot(&x.t())), minus(x.t().dot(&gc)), gc]
            }
            Equation::Lyapunov => {
                let gq = solve_sylvester_schur(&a.t(), &a, &gx.view())?;
                vec![minus(gq.dot(&x.t()) + gq.t().dot(x)), gq]
            }
        })
    }
}

/// The inputs as matrices, a vector as a column
fn matrices<F: Float>(ctx: &ComputeContext<F>, count: usize) -> Result<Vec<Array2<F>>, OpError> {
    (0..count)
        .map(|i| {
            let input = ctx.input(i);
            let input = if input.ndim() == 1 {
                input.insert_axis(Axis(1))
            } else {
                input
            };
            let matrix = input
                .into_dimensionality::<Ix2>()
                .map_err(|_| OpError::IncompatibleShape("Solver: matrices are required".into()))?;
            Ok(matrix.to_owned())
        })
        .collect()
}

/// Solves one of the [`Equation`]s
pub(crate) struct SolveOp(pub(crate) Equation);

impl<F: Float> Op<F> for SolveOp {
    fn name(&self) -> &'static str {
        match self.0 {
            Equation::Linear => "LinearSolve",
            Equation::LeastSquares => "LeastSquaresSolve",
            Equation::PositiveDefinite => "CholeskySolve",
            Equation::Sylvester => "SylvesterSolve",
            Equation::Lyapunov => "LyapunovSolve",
        }
    }

    fn compute(&self, ctx: &mut ComputeContext<F>) -> Result<(), OpError> {
        let count = self.0.inputs();
        let x = self.0.solve(&matrices(ctx, count)?)?;
        let vector = ctx.input(count - 1).ndim() == 1;
        ctx.append_output(if vector {
            x.remove_axis_of_column()?
        } else {
            x.into_dyn()
        });
        Ok(())
    }

    fn grad(&self, ctx: &mut GradientContext<F>) {
        // Nodes of their own: the values of the inputs are known only when the graph is evaluated.
        let count = self.0.inputs();
        for component in 0..count {
            let mut builder = Tensor::builder(ctx.graph());
            for i in 0..count {
                builder = builder.append_input(ctx.input(i), false);
            }
            let gx = builder
                .append_input(ctx.output(), false)
                .append_input(ctx.output_grad(), false)
                .build(SolveBackwardOp {
                    equation: self.0,
                    component,
                });
            ctx.append_input_grad(component, Some(gx));
        }
    }
}

/// Gradient of [`SolveOp`] for one of the inputs. Takes the inputs, the solution and its gradient.
struct SolveBackwardOp {
    equation: Equation,
    component: usize,
}

impl<F: Float> Op<F> for SolveBackwardOp {
    fn name(&self) -> &'static str {
        "SolveBackward"
    }

    fn compute(&self, ctx: &mut ComputeContext<F>) -> Result<(), OpError> {
        let count = self.equation.inputs();
        let mut all = matrices(ctx, count + 2)?;
        let gx = all.remove(count + 1);
        let x = all.remove(count);
        let gradient = self
            .equation
            .backward(&all, &x, &gx)?
            .swap_remove(self.component);
        let vector = ctx.input(self.component).ndim() == 1;
        ctx.append_output(if vector {
            gradient.remove_axis_of_column()?
        } else {
            gradient.into_dyn()
        });
        Ok(())
    }

    fn grad(&self, ctx: &mut GradientContext<F>) {
        append_unsupported_grad(
            ctx,
            "solvers: second-order differentiation is not implemented".into(),
        );
    }
}

/// Back from a matrix with one column to a vector
trait Column<F> {
    fn remove_axis_of_column(self) -> Result<ArrayD<F>, OpError>;
}

impl<F: Float> Column<F> for Array2<F> {
    fn remove_axis_of_column(self) -> Result<ArrayD<F>, OpError> {
        if self.ncols() != 1 {
            return Err(OpError::IncompatibleShape(
                "Solver: a vector was expected".into(),
            ));
        }
        Ok(self.index_axis_move(Axis(1), 0).into_dyn())
    }
}

/// `A X = B` by the decomposition of Cholesky
fn solve_positive_definite<F: Float>(
    a: &ArrayView2<F>,
    b: &ArrayView2<F>,
) -> Result<Array2<F>, OpError> {
    let n = a.nrows();
    let mut l = Array2::<F>::zeros((n, n));
    for i in 0..n {
        for j in 0..=i {
            let known = l.slice(s![i, ..j]).dot(&l.slice(s![j, ..j]));
            let rest = a[[i, j]] - known;
            if i != j {
                l[[i, j]] = rest / l[[j, j]];
            } else if rest > F::zero() {
                l[[i, i]] = rest.sqrt();
            } else {
                return Err(OpError::Other("Matrix is not positive definite".into()));
            }
        }
    }
    let mut x = b.to_owned();
    for mut column in x.columns_mut() {
        for i in 0..n {
            let known = l.slice(s![i, ..i]).dot(&column.slice(s![..i]));
            column[i] = (column[i] - known) / l[[i, i]];
        }
        for i in (0..n).rev() {
            let known = l.slice(s![i + 1.., i]).dot(&column.slice(s![i + 1..]));
            column[i] = (column[i] - known) / l[[i, i]];
        }
    }
    Ok(x)
}

/// `A X + X B = C` by the real Schur form `B = V S Vᵀ`: with `Y = X V` it is `A Y + Y S = C V`, which
/// is solved for one column after the other, or for two at a pair of complex eigenvalues.
fn solve_sylvester_schur<F: Float>(
    a: &ArrayView2<F>,
    b: &ArrayView2<F>,
    c: &ArrayView2<F>,
) -> Result<Array2<F>, OpError> {
    let (m, n) = (a.nrows(), b.nrows());
    if b.ncols() != n {
        return Err(OpError::IncompatibleShape(
            "Sylvester equation requires square matrix B".into(),
        ));
    }
    if c.dim() != (m, n) {
        return Err(OpError::IncompatibleShape(
            "Matrix C has incompatible dimensions".into(),
        ));
    }
    let convert = |matrix: &ArrayView2<F>| matrix.mapv(|x| x.to_f64().unwrap_or(f64::NAN));
    let (a, b, c) = (convert(a), convert(b), convert(c));
    let (v, s) = scirs2_core::numeric::matrix_functions::real_schur(&b.view())
        .map_err(|e| OpError::Other(format!("Sylvester equation: {e}")))?;
    let mut right = c.dot(&v);
    let mut y = Array2::<f64>::zeros((m, n));
    let mut k = 0;
    while k < n {
        let size = if k + 1 < n && s[[k + 1, k]] != 0.0 {
            2
        } else {
            1
        };
        let block = k..k + size;
        let known = y.slice(s![.., ..k]).dot(&s.slice(s![..k, block.clone()]));
        let mut part = right.slice_mut(s![.., block.clone()]);
        part -= &known;

        // The unknowns are the elements of the columns, one column after the other.
        let mut system = Array2::<f64>::zeros((size * m, size * m));
        for i in 0..size {
            system
                .slice_mut(s![i * m..(i + 1) * m, i * m..(i + 1) * m])
                .assign(&a);
            for j in 0..size {
                for l in 0..m {
                    system[[i * m + l, j * m + l]] += s[[k + j, k + i]];
                }
            }
        }
        let vector = Array2::from_shape_fn((size * m, 1), |(i, _)| part[[i % m, i / m]]);
        let solution = solve_columns(&system.view(), &vector.view()).map_err(|_| {
            OpError::Other(
                "Matrix is singular: the equation has no unique solution, because A and -B have a \
                 common eigenvalue"
                    .into(),
            )
        })?;
        for ((i, _), &value) in solution.indexed_iter() {
            y[[i % m, k + i / m]] = value;
        }
        k += size;
    }
    let x = y.dot(&v.t());
    let mut result = Array2::<F>::zeros((m, n));
    for (place, value) in result.iter_mut().zip(x) {
        *place = F::from(value)
            .ok_or_else(|| OpError::Other("Solver: a result is not representable".into()))?;
    }
    Ok(result)
}

// Public API functions

/// Solve the linear system `A x = b` for a vector or the columns of a matrix `b`
#[allow(dead_code)]
pub fn solve<'g, F: Float + scirs2_core::ndarray::ScalarOperand>(
    a: &Tensor<'g, F>,
    b: &Tensor<'g, F>,
) -> Tensor<'g, F> {
    Tensor::builder(a.graph())
        .append_input(a, false)
        .append_input(b, false)
        .setshape(&crate::tensor_ops::shape(b))
        .build(SolveOp(Equation::Linear))
}

/// Least squares solution of `A x = b`, the smallest if there are several
#[allow(dead_code)]
pub fn lstsq<'g, F: Float + scirs2_core::ndarray::ScalarOperand>(
    a: &Tensor<'g, F>,
    b: &Tensor<'g, F>,
) -> Tensor<'g, F> {
    Tensor::builder(a.graph())
        .append_input(a, false)
        .append_input(b, false)
        .build(SolveOp(Equation::LeastSquares))
}

#[cfg(test)]
mod grad_tests {
    use crate::tensor_ops as T;
    use scirs2_core::ndarray::{array, Array2};

    /// Reference solve `A X = B` (B a matrix) via Gaussian elimination, f64.
    fn solve_ref(a: &Array2<f64>, b: &Array2<f64>) -> Array2<f64> {
        let n = a.nrows();
        let mc = b.ncols();
        let mut aug = Array2::<f64>::zeros((n, n + mc));
        for i in 0..n {
            for j in 0..n {
                aug[[i, j]] = a[[i, j]];
            }
            for j in 0..mc {
                aug[[i, n + j]] = b[[i, j]];
            }
        }
        for i in 0..n {
            // partial pivot
            let mut mr = i;
            for k in (i + 1)..n {
                if aug[[k, i]].abs() > aug[[mr, i]].abs() {
                    mr = k;
                }
            }
            for j in 0..(n + mc) {
                aug.swap((i, j), (mr, j));
            }
            for k in (i + 1)..n {
                let f = aug[[k, i]] / aug[[i, i]];
                for j in i..(n + mc) {
                    aug[[k, j]] -= f * aug[[i, j]];
                }
            }
        }
        let mut x = Array2::<f64>::zeros((n, mc));
        for col in 0..mc {
            for i in (0..n).rev() {
                let mut s = aug[[i, n + col]];
                for j in (i + 1)..n {
                    s -= aug[[i, j]] * x[[j, col]];
                }
                x[[i, col]] = s / aug[[i, i]];
            }
        }
        x
    }

    /// Verify the linear-solver VJP (grad_A and grad_b) against finite
    /// differences for a 2×2 system with a 2-column RHS (fully 2D path).
    #[test]
    fn linear_solve_gradient_matches_fd() {
        let a = array![[3.0_f64, 1.0], [0.5, 2.0]];
        let b = array![[1.0_f64, 0.5], [-0.5, 2.0]];

        // Analytic grads of sum_all(solve(A, B)) via the autograd graph.
        let (ga, gb) = crate::run(|g| {
            let av = T::variable(a.clone(), g);
            let bv = T::variable(b.clone(), g);
            let x = T::linalg_solve(&av, &bv);
            let loss = T::sum_all(x);
            let grads = T::grad(&[&loss], &[&av, &bv]);
            let ga = grads[0]
                .eval(g)
                .expect("grad_a eval")
                .into_dimensionality::<scirs2_core::ndarray::Ix2>()
                .expect("ga 2D")
                .to_owned();
            let gb = grads[1]
                .eval(g)
                .expect("grad_b eval")
                .into_dimensionality::<scirs2_core::ndarray::Ix2>()
                .expect("gb 2D")
                .to_owned();
            (ga, gb)
        });

        let loss_of = |aa: &Array2<f64>, bb: &Array2<f64>| solve_ref(aa, bb).sum();
        let h = 1e-6_f64;

        // FD grad w.r.t. A.
        let mut ga_fd = Array2::<f64>::zeros((2, 2));
        for i in 0..2 {
            for j in 0..2 {
                let mut ap = a.clone();
                let mut am = a.clone();
                ap[[i, j]] += h;
                am[[i, j]] -= h;
                ga_fd[[i, j]] = (loss_of(&ap, &b) - loss_of(&am, &b)) / (2.0 * h);
            }
        }
        // FD grad w.r.t. b.
        let mut gb_fd = Array2::<f64>::zeros((2, 2));
        for i in 0..2 {
            for j in 0..2 {
                let mut bp = b.clone();
                let mut bm = b.clone();
                bp[[i, j]] += h;
                bm[[i, j]] -= h;
                gb_fd[[i, j]] = (loss_of(&a, &bp) - loss_of(&a, &bm)) / (2.0 * h);
            }
        }

        let err_a = ga
            .iter()
            .zip(ga_fd.iter())
            .fold(0.0_f64, |m, (x, y)| (x - y).abs().max(m));
        let err_b = gb
            .iter()
            .zip(gb_fd.iter())
            .fold(0.0_f64, |m, (x, y)| (x - y).abs().max(m));
        assert!(
            err_a < 1e-4,
            "linear_solve grad_A fd mismatch: err = {err_a}"
        );
        assert!(
            err_b < 1e-4,
            "linear_solve grad_b fd mismatch: err = {err_b}"
        );
    }
}
