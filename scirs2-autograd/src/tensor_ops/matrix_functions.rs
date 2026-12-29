use super::matrix_calculus::{self, MatrixFnKind};
use crate::op::{ComputeContext, GradientContext, Op, OpError};
use crate::tensor::Tensor;
use crate::Float;
use scirs2_core::ndarray::{Array2, Ix2};
use scirs2_core::numeric::FromPrimitive;

// ─────────────────────────────────────────────────────────────────────────────
// Public Op structs
// ─────────────────────────────────────────────────────────────────────────────

/// Matrix square root operation (SPD-restricted).
///
/// # Restriction
///
/// This operation is restricted to **symmetric positive-definite (SPD)** input
/// matrices.  During the forward pass the matrix is verified to be symmetric
/// (`||A - Aᵀ||_F / ||A||_F < 1e-8`) and to have all strictly positive
/// eigenvalues (verified by its eigenvalues).  Non-SPD inputs
/// return an `OpError`.
///
/// # Gradient
///
/// The reverse-mode gradient is derived from the Sylvester equation.  Given
/// `S = √A` and upstream cotangent `dS`, we solve
///
///   `S · X + X · S = dS`
///
/// for `X`, and the gradient w.r.t. `A` is `dA = X`.
///
/// This is well-posed because for an SPD matrix `S` all eigenvalues are
/// strictly positive, so the spectrum of `S` never intersects the negated
/// spectrum of `S`.
pub struct MatrixSqrtOp;

/// Matrix logarithm operation.
///
/// # Gradient
///
/// Uses the Daleckii-Krein spectral-expansion formula for symmetric inputs.
/// Given `A = V Λ Vᵀ` (Jacobi eigendecomposition), the reverse-mode gradient
/// with upstream cotangent `dB` is:
///
///   `dA = V · (Φ ⊙ (Vᵀ · dB · V)) · Vᵀ`
///
/// where the Loewner matrix `Φ_{ij} = (log λ_i − log λ_j) / (λ_i − λ_j)`
/// with the L'Hôpital limit `1/λ_i` when `i == j` (or `|λ_i - λ_j| < ε`).
pub struct MatrixLogOp;

/// Matrix power operation.
pub struct MatrixPowOp {
    pub power: f64,
}

// ─────────────────────────────────────────────────────────────────────────────
// Op implementations
// ─────────────────────────────────────────────────────────────────────────────

impl<F: Float + scirs2_core::ndarray::ScalarOperand + FromPrimitive> Op<F> for MatrixSqrtOp {
    fn name(&self) -> &'static str {
        "MatrixSqrt"
    }

    fn compute(&self, ctx: &mut ComputeContext<F>) -> Result<(), OpError> {
        let input = ctx.input(0);
        let shape = input.shape();

        if shape.len() != 2 || shape[0] != shape[1] {
            return Err(OpError::IncompatibleShape(
                "Matrix square root requires square matrix".into(),
            ));
        }

        let input_2d = input
            .view()
            .into_dimensionality::<Ix2>()
            .map_err(|_| OpError::IncompatibleShape("Failed to convert to 2D".into()))?;

        let result = f64_to_owned::<F>(&sqrtm_spd_f64(&view_to_f64(&input_2d))?);
        ctx.append_output(result.into_dyn());
        Ok(())
    }

    fn grad(&self, ctx: &mut GradientContext<F>) {
        append_backward(ctx, MatrixSqrtBackwardOp);
    }
}

impl<F: Float + scirs2_core::ndarray::ScalarOperand + FromPrimitive> Op<F> for MatrixLogOp {
    fn name(&self) -> &'static str {
        "MatrixLog"
    }

    fn compute(&self, ctx: &mut ComputeContext<F>) -> Result<(), OpError> {
        let input = ctx.input(0);
        let shape = input.shape();

        if shape.len() != 2 || shape[0] != shape[1] {
            return Err(OpError::IncompatibleShape(
                "Matrix logarithm requires square matrix".into(),
            ));
        }

        let input_2d = input
            .view()
            .into_dimensionality::<Ix2>()
            .map_err(|_| OpError::IncompatibleShape("Failed to convert to 2D".into()))?;

        // Compute matrix logarithm
        let result = matrix_calculus::logm(&input_2d)?;
        ctx.append_output(result.into_dyn());
        Ok(())
    }

    fn grad(&self, ctx: &mut GradientContext<F>) {
        append_backward(ctx, MatrixLogBackwardOp);
    }
}

impl<F: Float + scirs2_core::ndarray::ScalarOperand + FromPrimitive> Op<F> for MatrixPowOp {
    fn name(&self) -> &'static str {
        "MatrixPow"
    }

    fn compute(&self, ctx: &mut ComputeContext<F>) -> Result<(), OpError> {
        let input = ctx.input(0);
        let shape = input.shape();

        if shape.len() != 2 || shape[0] != shape[1] {
            return Err(OpError::IncompatibleShape(
                "Matrix power requires square matrix".into(),
            ));
        }

        let input_2d = input
            .view()
            .into_dimensionality::<Ix2>()
            .map_err(|_| OpError::IncompatibleShape("Failed to convert to 2D".into()))?;

        // Compute matrix power
        let result = matrix_calculus::powm(&input_2d, self.power)?;
        ctx.append_output(result.into_dyn());
        Ok(())
    }

    fn grad(&self, ctx: &mut GradientContext<F>) {
        append_backward(ctx, MatrixPowBackwardOp { power: self.power });
    }
}

/// Appends the gradient as a node of its own, which takes the matrix and the gradient that came in:
/// their values are known only when the graph is evaluated.
fn append_backward<F: Float, O: Op<F> + 'static>(ctx: &mut GradientContext<F>, backward: O) {
    let a = *ctx.input(0);
    let gy = *ctx.output_grad();
    let gx = Tensor::builder(ctx.graph())
        .append_input(a, false)
        .append_input(gy, false)
        .build(backward);
    ctx.append_input_grad(0, Some(gx));
}

// ─────────────────────────────────────────────────────────────────────────────
// Functions of symmetric matrices (f64)
// ─────────────────────────────────────────────────────────────────────────────

/// The square root of a symmetric positive definite matrix, `V diag(√λ) Vᵀ`.
fn sqrtm_spd_f64(a: &Array2<f64>) -> Result<Array2<f64>, OpError> {
    if !is_symmetric_f64(a) {
        return Err(OpError::Other(
            "sqrtm (SPD): matrix is not symmetric; use sqrtm_pd on SPD inputs only".into(),
        ));
    }
    let (eigenvalues, v) = matrix_calculus::symmetric_eigen(&a.view())?;
    if let Some(value) = eigenvalues.iter().find(|x| **x <= 0.0) {
        return Err(OpError::Other(format!(
            "sqrtm (SPD): matrix has non-positive eigenvalue {value:.6e}; \
             use sqrtm_pd on SPD inputs only"
        )));
    }
    let scaled = &v * &eigenvalues.mapv(f64::sqrt);
    Ok(scaled.dot(&v.t()))
}

/// The gradient of a function of a symmetric matrix `A = V Λ Vᵀ` by the formula of Daleckii and
/// Krein: `V (Φ ∘ (Vᵀ dB V)) Vᵀ` with the divided differences `Φ_ij = (f(λ_i) − f(λ_j)) / (λ_i − λ_j)`,
/// or `f'` where the eigenvalues are equal.
fn spectral_backward(
    a: &Array2<f64>,
    db: &Array2<f64>,
    f: impl Fn(f64) -> f64,
    derivative: impl Fn(f64) -> f64,
) -> Result<Array2<f64>, OpError> {
    let (eigenvalues, v) = matrix_calculus::symmetric_eigen(&a.view())?;
    let mut middle = v.t().dot(db).dot(&v);
    for ((i, j), value) in middle.indexed_iter_mut() {
        let (x, y) = (eigenvalues[i], eigenvalues[j]);
        // Between close eigenvalues the derivative in the middle is more precise than the quotient.
        let factor = if (x - y).abs() <= 1e-5 * (x.abs() + y.abs()) {
            derivative(0.5 * (x + y))
        } else {
            (f(x) - f(y)) / (x - y)
        };
        if !factor.is_finite() {
            return Err(OpError::Other(
                "The function of the matrix has no derivative at one of its eigenvalues".into(),
            ));
        }
        *value *= factor;
    }
    Ok(v.dot(&middle).dot(&v.t()))
}

// ─────────────────────────────────────────────────────────────────────────────
// Backward ops. The numerics run in f64.
// ─────────────────────────────────────────────────────────────────────────────

/// Convert an `F` view to an owned `f64` matrix (NumCast-based; `Float`-only).
fn view_to_f64<F: Float>(m: &scirs2_core::ndarray::ArrayView2<F>) -> Array2<f64> {
    let (r, c) = (m.nrows(), m.ncols());
    let mut out = Array2::<f64>::zeros((r, c));
    for i in 0..r {
        for j in 0..c {
            out[[i, j]] = m[[i, j]].to_f64().unwrap_or(0.0);
        }
    }
    out
}

/// Convert an `f64` matrix back to `F` (NumCast-based; `Float`-only).
fn f64_to_owned<F: Float>(m: &Array2<f64>) -> Array2<F> {
    let (r, c) = (m.nrows(), m.ncols());
    let mut out = Array2::<F>::zeros((r, c));
    for i in 0..r {
        for j in 0..c {
            out[[i, j]] = F::from(m[[i, j]]).unwrap_or_else(F::zero);
        }
    }
    out
}

/// Symmetry test on an `f64` matrix: `‖A − Aᵀ‖_F / ‖A‖_F < 1e-8`.
fn is_symmetric_f64(a: &Array2<f64>) -> bool {
    let n = a.nrows();
    if n != a.ncols() {
        return false;
    }
    let mut frob_sq = 0.0_f64;
    let mut asym_sq = 0.0_f64;
    for i in 0..n {
        for j in 0..n {
            frob_sq += a[[i, j]] * a[[i, j]];
        }
        for j in (i + 1)..n {
            let d = a[[i, j]] - a[[j, i]];
            asym_sq += d * d;
        }
    }
    let frob = frob_sq.sqrt();
    let asym = (2.0 * asym_sq).sqrt();
    if frob > 1e-300 {
        asym / frob < 1e-8
    } else {
        asym < 1e-8
    }
}

/// Backward op for `sqrtm` (SPD).  Solves the Sylvester equation
/// `S·X + X·S = dS` for `dA = X`, where `S = √A`.
pub(crate) struct MatrixSqrtBackwardOp;

impl<F: Float> Op<F> for MatrixSqrtBackwardOp {
    fn name(&self) -> &'static str {
        "MatrixSqrtBackward"
    }

    fn compute(&self, ctx: &mut ComputeContext<F>) -> Result<(), OpError> {
        let a_input = ctx.input(0);
        let ds_input = ctx.input(1);

        let a = a_input
            .view()
            .into_dimensionality::<Ix2>()
            .map_err(|_| OpError::IncompatibleShape("MatrixSqrtBackward: A must be 2D".into()))?;
        let ds = ds_input
            .view()
            .into_dimensionality::<Ix2>()
            .map_err(|_| OpError::IncompatibleShape("MatrixSqrtBackward: dS must be 2D".into()))?;

        let a_f64 = view_to_f64(&a);
        let ds_f64 = view_to_f64(&ds);

        // Only for the matrices that the function itself takes
        sqrtm_spd_f64(&a_f64)?;
        // The solution of S·X + X·S = dS for S = √A
        let da_f64 = spectral_backward(&a_f64, &ds_f64, f64::sqrt, |x| 0.5 / x.sqrt())?;
        let da = f64_to_owned::<F>(&da_f64);
        ctx.append_output(da.into_dyn());
        Ok(())
    }

    fn grad(&self, ctx: &mut GradientContext<F>) {
        let message = "sqrtm: second-order differentiation is not implemented";
        matrix_calculus::append_unsupported_grad(ctx, message.into());
    }
}

/// Backward op for `logm`: the Daleckii-Krein spectral formula for symmetric matrices, the
/// Fréchet derivative from a block matrix for others.
pub(crate) struct MatrixLogBackwardOp;

impl<F: Float> Op<F> for MatrixLogBackwardOp {
    fn name(&self) -> &'static str {
        "MatrixLogBackward"
    }

    fn compute(&self, ctx: &mut ComputeContext<F>) -> Result<(), OpError> {
        let a_input = ctx.input(0);
        let db_input = ctx.input(1);

        let a = a_input
            .view()
            .into_dimensionality::<Ix2>()
            .map_err(|_| OpError::IncompatibleShape("MatrixLogBackward: A must be 2D".into()))?;
        let db = db_input
            .view()
            .into_dimensionality::<Ix2>()
            .map_err(|_| OpError::IncompatibleShape("MatrixLogBackward: dB must be 2D".into()))?;

        let a_f64 = view_to_f64(&a);
        let db_f64 = view_to_f64(&db);

        let da_f64 = if is_symmetric_f64(&a_f64) {
            spectral_backward(&a_f64, &db_f64, f64::ln, |x| 1.0 / x)?
        } else {
            matrix_calculus::frechet_vjp(&a_f64.view(), &db_f64.view(), MatrixFnKind::Log)?
        };
        let da = f64_to_owned::<F>(&da_f64);
        ctx.append_output(da.into_dyn());
        Ok(())
    }

    fn grad(&self, ctx: &mut GradientContext<F>) {
        let message = "logm: second-order differentiation is not implemented";
        matrix_calculus::append_unsupported_grad(ctx, message.into());
    }
}

/// Backward op for `powm`: the spectral divided-difference for symmetric matrices, the Fréchet
/// derivative from a block matrix for others.
pub(crate) struct MatrixPowBackwardOp {
    pub(crate) power: f64,
}

impl<F: Float> Op<F> for MatrixPowBackwardOp {
    fn name(&self) -> &'static str {
        "MatrixPowBackward"
    }

    fn compute(&self, ctx: &mut ComputeContext<F>) -> Result<(), OpError> {
        let a_input = ctx.input(0);
        let db_input = ctx.input(1);

        let a = a_input
            .view()
            .into_dimensionality::<Ix2>()
            .map_err(|_| OpError::IncompatibleShape("MatrixPowBackward: A must be 2D".into()))?;
        let db = db_input
            .view()
            .into_dimensionality::<Ix2>()
            .map_err(|_| OpError::IncompatibleShape("MatrixPowBackward: dB must be 2D".into()))?;

        let a_f64 = view_to_f64(&a);
        let db_f64 = view_to_f64(&db);

        let da_f64 = if is_symmetric_f64(&a_f64) {
            let p = self.power;
            let derivative = |x: f64| if p == 0.0 { 0.0 } else { p * x.powf(p - 1.0) };
            spectral_backward(&a_f64, &db_f64, |x| x.powf(p), derivative)?
        } else {
            let kind = MatrixFnKind::Power(self.power);
            matrix_calculus::frechet_vjp(&a_f64.view(), &db_f64.view(), kind)?
        };
        let da = f64_to_owned::<F>(&da_f64);
        ctx.append_output(da.into_dyn());
        Ok(())
    }

    fn grad(&self, ctx: &mut GradientContext<F>) {
        let message = "powm: second-order differentiation is not implemented";
        matrix_calculus::append_unsupported_grad(ctx, message.into());
    }
}

// ─────────────────────────────────────────────────────────────────────────────
// Public API functions
// ─────────────────────────────────────────────────────────────────────────────

/// Compute matrix square root (SPD-restricted).
///
/// Applies to **symmetric positive-definite** inputs only.  Errors on non-SPD
/// matrices — see `MatrixSqrtOp` for the restriction rationale.
///
/// Alias: `sqrtm_pd`.
#[allow(dead_code)]
pub fn matrix_sqrt<'g, F: Float + scirs2_core::ndarray::ScalarOperand + FromPrimitive>(
    matrix: &Tensor<'g, F>,
) -> Tensor<'g, F> {
    let g = matrix.graph();
    let matrixshape = crate::tensor_ops::shape(matrix);

    Tensor::builder(g)
        .append_input(matrix, false)
        .setshape(&matrixshape)
        .build(MatrixSqrtOp)
}

/// Compute matrix square root (SPD-restricted) — explicit alias of [`matrix_sqrt`].
///
/// Errors if the input is not symmetric positive-definite.  The backward pass
/// solves the Sylvester equation `S · X + X · S = dS` for `dA = X`.
#[allow(dead_code)]
pub fn sqrtm_pd<'g, F: Float + scirs2_core::ndarray::ScalarOperand + FromPrimitive>(
    matrix: &Tensor<'g, F>,
) -> Tensor<'g, F> {
    matrix_sqrt(matrix)
}

/// Compute matrix logarithm.
///
/// This is the principal logarithm; a matrix with an eigenvalue on the closed negative real axis
/// is an error. The gradient is that of the Fréchet derivative.
#[allow(dead_code)]
pub fn matrix_log<'g, F: Float + scirs2_core::ndarray::ScalarOperand + FromPrimitive>(
    matrix: &Tensor<'g, F>,
) -> Tensor<'g, F> {
    let g = matrix.graph();
    let matrixshape = crate::tensor_ops::shape(matrix);

    Tensor::builder(g)
        .append_input(matrix, false)
        .setshape(&matrixshape)
        .build(MatrixLogOp)
}

/// Compute matrix power
#[allow(dead_code)]
pub fn matrix_power<'g, F: Float + scirs2_core::ndarray::ScalarOperand + FromPrimitive>(
    matrix: &Tensor<'g, F>,
    power: f64,
) -> Tensor<'g, F> {
    let g = matrix.graph();
    let matrixshape = crate::tensor_ops::shape(matrix);

    Tensor::builder(g)
        .append_input(matrix, false)
        .setshape(&matrixshape)
        .build(MatrixPowOp { power })
}

// Aliases
pub use self::matrix_log as logm;
pub use self::matrix_power as powm;
pub use self::matrix_sqrt as sqrtm;

#[cfg(test)]
mod grad_tests {
    //! End-to-end finite-difference gradient checks for the matrix functions.
    //!
    //! These verify the *live* gradient path (gradient.rs string dispatch →
    //! MatrixSqrt/Log/Pow backward ops), guarding against the prior silent-zero
    //! regression.
    use crate::tensor_ops as T;
    use scirs2_core::ndarray::{array, Array2};

    /// A fixed 3×3 symmetric positive-definite matrix with distinct eigenvalues.
    fn spd_3x3() -> Array2<f64> {
        array![[4.0, 1.0, 0.5], [1.0, 3.0, 0.25], [0.5, 0.25, 2.0]]
    }

    /// Symmetric central finite difference of `f(A) = sum_all(op(A))`.
    ///
    /// The matrix functions here are defined on **symmetric** inputs, so a valid
    /// directional derivative must keep `A` symmetric: off-diagonal entries are
    /// perturbed in the symmetric pair `(i,j)` & `(j,i)` together.  The resulting
    /// gradient is the symmetric gradient, which is what the spectral backward
    /// (Daleckii-Krein / Sylvester) produces.
    fn fd_loss<FwOp>(a: &Array2<f64>, forward: FwOp) -> Array2<f64>
    where
        FwOp: Fn(&Array2<f64>) -> f64,
    {
        let n = a.nrows();
        assert_eq!(n, a.ncols());
        let h = 1e-6_f64;
        let mut grad = Array2::<f64>::zeros((n, n));
        for i in 0..n {
            for j in i..n {
                let mut ap = a.clone();
                let mut am = a.clone();
                if i == j {
                    ap[[i, i]] += h;
                    am[[i, i]] -= h;
                    grad[[i, i]] = (forward(&ap) - forward(&am)) / (2.0 * h);
                } else {
                    ap[[i, j]] += h;
                    ap[[j, i]] += h;
                    am[[i, j]] -= h;
                    am[[j, i]] -= h;
                    let d = (forward(&ap) - forward(&am)) / (2.0 * h);
                    // Split across the symmetric pair (matches symmetric grad).
                    grad[[i, j]] = 0.5 * d;
                    grad[[j, i]] = 0.5 * d;
                }
            }
        }
        grad
    }

    /// Symmetrise a gradient matrix: `(G + Gᵀ)/2`.  The analytic backward may
    /// return an unsymmetrised gradient; comparing the symmetric parts is the
    /// meaningful check for functions restricted to symmetric inputs.
    fn symmetrize(g: &Array2<f64>) -> Array2<f64> {
        let n = g.nrows();
        let mut out = Array2::<f64>::zeros((n, n));
        for i in 0..n {
            for j in 0..n {
                out[[i, j]] = 0.5 * (g[[i, j]] + g[[j, i]]);
            }
        }
        out
    }

    /// Forward `sum_all(op(A))` evaluated in the autograd graph.
    fn fwd_sum<BuildOp>(a: &Array2<f64>, build: BuildOp) -> f64
    where
        BuildOp: for<'g> Fn(&crate::tensor::Tensor<'g, f64>) -> crate::tensor::Tensor<'g, f64>,
    {
        crate::run(|g| {
            let av = T::variable(a.clone(), g);
            let y = build(&av);
            let loss = T::sum_all(y);
            loss.eval(g).expect("forward eval").iter().copied().sum()
        })
    }

    /// Analytic gradient `d sum_all(op(A)) / dA` via the autograd graph.
    fn analytic_grad<BuildOp>(a: &Array2<f64>, build: BuildOp) -> Array2<f64>
    where
        BuildOp: for<'g> Fn(&crate::tensor::Tensor<'g, f64>) -> crate::tensor::Tensor<'g, f64>,
    {
        crate::run(|g| {
            let av = T::variable(a.clone(), g);
            let y = build(&av);
            let loss = T::sum_all(y);
            let grads = T::grad(&[&loss], &[&av]);
            let ga = grads[0].eval(g).expect("grad eval");
            ga.into_dimensionality::<scirs2_core::ndarray::Ix2>()
                .expect("grad 2D")
                .to_owned()
        })
    }

    fn max_abs_diff(a: &Array2<f64>, b: &Array2<f64>) -> f64 {
        a.iter()
            .zip(b.iter())
            .fold(0.0_f64, |m, (x, y)| (x - y).abs().max(m))
    }

    #[test]
    fn matrix_sqrt_gradient_matches_fd() {
        let a = spd_3x3();
        let analytic = symmetrize(&analytic_grad(&a, T::matrix_sqrt));
        let numeric = fd_loss(&a, |ap| fwd_sum(ap, T::matrix_sqrt));
        // Gradient must NOT be all-zero (the regression we are fixing).
        let max_g = analytic.iter().fold(0.0_f64, |m, &x| x.abs().max(m));
        assert!(max_g > 1e-6, "sqrt gradient is all-zero (regression!)");
        let err = max_abs_diff(&analytic, &numeric);
        assert!(err < 1e-4, "matrix_sqrt grad fd mismatch: err = {err}");
    }

    #[test]
    fn matrix_log_gradient_matches_fd() {
        let a = spd_3x3();
        let analytic = symmetrize(&analytic_grad(&a, T::matrix_log));
        let numeric = fd_loss(&a, |ap| fwd_sum(ap, T::matrix_log));
        let max_g = analytic.iter().fold(0.0_f64, |m, &x| x.abs().max(m));
        assert!(max_g > 1e-6, "log gradient is all-zero (regression!)");
        let err = max_abs_diff(&analytic, &numeric);
        assert!(err < 1e-4, "matrix_log grad fd mismatch: err = {err}");
    }

    #[test]
    fn matrix_power_gradient_matches_fd() {
        let a = spd_3x3();
        // Use a fractional power so the spectral divided-difference path runs.
        let p = 1.5_f64;
        let analytic = symmetrize(&analytic_grad(&a, move |t| T::matrix_power(t, p)));
        let numeric = fd_loss(&a, |ap| fwd_sum(ap, move |t| T::matrix_power(t, p)));
        let max_g = analytic.iter().fold(0.0_f64, |m, &x| x.abs().max(m));
        assert!(max_g > 1e-6, "pow gradient is all-zero (regression!)");
        let err = max_abs_diff(&analytic, &numeric);
        assert!(err < 1e-3, "matrix_power grad fd mismatch: err = {err}");
    }
}
