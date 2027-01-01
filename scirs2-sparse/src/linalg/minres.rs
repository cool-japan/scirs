use crate::error::SparseResult;
use crate::linalg::interface::LinearOperator;
use crate::linalg::iterative::{check_square_system, norm2};
use crate::linalg::krylov_core::{self, initial_guess};
use scirs2_core::numeric::{Float, NumAssign, SparseElement};
use std::iter::Sum;

/// Result of MINRES solver
#[derive(Debug, Clone)]
pub struct MINRESResult<F> {
    pub x: Vec<F>,
    pub iterations: usize,
    pub residual_norm: F,
    pub converged: bool,
    pub message: String,
}

/// Options for MINRES solver
pub struct MINRESOptions<F> {
    pub max_iter: usize,
    pub rtol: F,
    pub atol: F,
    pub x0: Option<Vec<F>>,
    pub preconditioner: Option<Box<dyn LinearOperator<F>>>,
}

impl<F: Float> Default for MINRESOptions<F> {
    fn default() -> Self {
        Self {
            max_iter: 1000,
            rtol: F::from(1e-8).expect("Failed to convert constant to float"),
            atol: F::from(1e-12).expect("Failed to convert constant to float"),
            x0: None,
            preconditioner: None,
        }
    }
}

/// MINRES solver for symmetric indefinite systems
///
/// Solves Ax = b where A is symmetric (possibly indefinite)
/// using the Minimal Residual method.
///
/// Based on:
/// C. C. Paige and M. A. Saunders (1975),
/// "Solution of sparse indefinite systems of linear equations",
/// SIAM J. Numer. Anal. 12(4), pp. 617-629.
///
/// The iteration has converged when `||b - A x|| <= max(rtol ||b||, atol)`.
///
/// # Arguments
/// * `a` - The linear operator representing the matrix A
/// * `b` - The right-hand side vector
/// * `options` - Solver options including maximum iterations and tolerances
///
/// # Returns
/// A `MINRESResult` containing the solution vector, iteration count, residual norm,
/// and convergence status.
///
/// # Example
/// ```
/// use scirs2_sparse::linalg::{minres, MINRESOptions, IdentityOperator};
///
/// let identity = IdentityOperator::<f64>::new(3);
/// let b = vec![1.0, 2.0, 3.0];
/// let options = MINRESOptions::default();
/// let result = minres(&identity, &b, options).expect("Operation failed");
/// assert!(result.converged);
/// ```
#[allow(dead_code)]
pub fn minres<F>(
    a: &dyn LinearOperator<F>,
    b: &[F],
    options: MINRESOptions<F>,
) -> SparseResult<MINRESResult<F>>
where
    F: Float + NumAssign + Sum + SparseElement + 'static,
{
    check_square_system(a, b, "MINRES")?;
    let x0 = initial_guess(options.x0.as_ref(), b.len())?;
    let tolerance = F::max(options.atol, options.rtol * norm2(b));
    let forward = |x: &[F]| match &options.preconditioner {
        Some(m) => m.matvec(x),
        None => Ok(x.to_vec()),
    };
    let outcome = krylov_core::minres(
        &|x| a.matvec(x),
        options
            .preconditioner
            .is_some()
            .then_some(&forward as krylov_core::Apply<F>),
        b,
        x0,
        tolerance,
        options.max_iter,
    )?;
    Ok(MINRESResult {
        x: outcome.x,
        iterations: outcome.iterations,
        residual_norm: outcome.residual_norm,
        converged: outcome.converged,
        message: outcome.message,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::csr::CsrMatrix;
    use crate::linalg::interface::{AsLinearOperator, DiagonalOperator, IdentityOperator};

    #[test]
    fn test_minres_identity() {
        // Test MINRES on identity matrix: I * x = b => x = b
        let identity = IdentityOperator::<f64>::new(3);
        let b = vec![1.0, 2.0, 3.0];
        let options = MINRESOptions::default();
        let result = minres(&identity, &b, options).expect("Operation failed");

        println!("Identity test result: {:?}", result);
        println!("Expected x: {:?}", b);
        println!("Actual x: {:?}", result.x);

        // Verify solution
        let ax = identity.matvec(&result.x).expect("Operation failed");
        println!("Ax = {:?}", ax);
        println!("b  = {:?}", b);

        assert!(result.converged);
        for (i, (xi, bi)) in result.x.iter().zip(&b).enumerate() {
            let diff = (xi - bi).abs();
            println!("x[{}]: expected {}, got {}, diff {}", i, bi, xi, diff);
            assert!(
                diff < 1e-10,
                "x[{}]: expected {}, got {}, diff {}",
                i,
                bi,
                xi,
                diff
            );
        }
    }

    #[test]
    fn test_minres_diagonal() {
        // Test MINRES on diagonal matrix
        let diag = DiagonalOperator::new(vec![2.0, -3.0, 4.0]); // Note: can have negative values
        let b = vec![2.0, -6.0, 12.0];
        let options = MINRESOptions::default();
        let result = minres(&diag, &b, options).expect("Operation failed");

        println!("Result: {:?}", result);
        println!("Solution x: {:?}", result.x);
        println!("Iterations: {}", result.iterations);
        println!("Converged: {}", result.converged);
        println!("Residual norm: {}", result.residual_norm);

        // Verify solution
        let ax = diag.matvec(&result.x).expect("Operation failed");
        println!("Ax = {:?}", ax);
        println!("b  = {:?}", b);

        assert!(result.converged);
        let expected = vec![1.0, 2.0, 3.0];
        for (xi, ei) in result.x.iter().zip(&expected) {
            assert!((xi - ei).abs() < 1e-9, "Expected {}, got {}", ei, xi);
        }
    }

    #[test]
    fn test_minres_symmetric_indefinite() {
        // Test MINRES on a symmetric indefinite matrix
        // A = [ 4  -1  0]
        //     [-1   2 -1]
        //     [ 0  -1  4]
        // This is symmetric but not positive definite
        let rows = vec![0, 0, 1, 1, 1, 2, 2];
        let cols = vec![0, 1, 0, 1, 2, 1, 2];
        let data = vec![4.0, -1.0, -1.0, 2.0, -1.0, -1.0, 4.0];
        let shape = (3, 3);

        let matrix = CsrMatrix::new(data, rows, cols, shape).expect("Operation failed");
        let op = matrix.as_linear_operator();

        let b = vec![1.0, 0.0, 1.0];
        let options = MINRESOptions::default();
        let result = minres(op.as_ref(), &b, options).expect("Operation failed");

        assert!(result.converged);
        // Verify solution by checking Ax = b
        let ax = op.matvec(&result.x).expect("Operation failed");
        for (axi, bi) in ax.iter().zip(&b) {
            assert!((axi - bi).abs() < 1e-9);
        }
    }

    #[test]
    fn test_minres_preconditioned() {
        // Test MINRES with a preconditioner
        let rows = vec![0, 0, 1, 1, 1, 2, 2];
        let cols = vec![0, 1, 0, 1, 2, 1, 2];
        let data = vec![4.0, -1.0, -1.0, 4.0, -1.0, -1.0, 4.0];
        let shape = (3, 3);

        let matrix = CsrMatrix::new(data, rows, cols, shape).expect("Operation failed");
        let op = matrix.as_linear_operator();

        let b = vec![1.0, 2.0, 3.0];

        // Use Jacobi preconditioner (diagonal matrix)
        let preconditioner = Box::new(DiagonalOperator::new(vec![1.0 / 4.0, 1.0 / 4.0, 1.0 / 4.0]));

        let options = MINRESOptions {
            preconditioner: Some(preconditioner),
            ..Default::default()
        };

        let result = minres(op.as_ref(), &b, options).expect("Operation failed");

        assert!(result.converged);
        // Verify solution by checking Ax = b
        let ax = op.matvec(&result.x).expect("Operation failed");
        for (axi, bi) in ax.iter().zip(&b) {
            assert!((axi - bi).abs() < 1e-9);
        }
    }
}
