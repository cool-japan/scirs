//! Block-structured Preconditioners for DAE Systems
//!
//! This module provides block-structured preconditioners for improving the
//! convergence of Krylov subspace methods when solving large DAE systems.
//! These preconditioners exploit the natural block structure of DAE systems,
//! especially for semi-explicit DAEs, which have a clear separation between
//! differential and algebraic variables.
//!
//! The preconditioners in this module are designed to be used with the
//! Krylov-based DAE solvers in the `krylov_dae` module.

use crate::IntegrateFloat;
use scirs2_core::ndarray::{Array1, Array2};

/// Block ILU(0) Preconditioner for Semi-explicit DAE Systems
///
/// This struct implements an incomplete LU factorization preconditioner that
/// exploits the block structure of semi-explicit DAE systems.
///
/// The semi-explicit DAE system:
/// ```text
/// x' = f(x, y, t)
/// 0 = g(x, y, t)
/// ```
///
/// leads to a Jacobian matrix of the form:
/// ```text
/// | I - h*β*∂f/∂x  -h*β*∂f/∂y |
/// | ∂g/∂x          ∂g/∂y      |
/// ```
///
/// This block structure is exploited by the preconditioner for more efficient
/// solution of the linear systems arising in Newton iterations.
pub struct BlockILUPreconditioner<F: IntegrateFloat> {
    // Sizes of differential and algebraic parts
    n_x: usize,
    n_y: usize,

    // Block components
    #[allow(dead_code)]
    a_block: Array2<F>, // I - h*β*∂f/∂x
    #[allow(dead_code)]
    b_block: Array2<F>, // -h*β*∂f/∂y
    #[allow(dead_code)]
    c_block: Array2<F>, // ∂g/∂x
    #[allow(dead_code)]
    d_block: Array2<F>, // ∂g/∂y

    // ILU(0) factors for the blocks
    l_factors: Array2<F>,
    u_factors: Array2<F>,

    // Diagonal scaling factors
    d_scaling: Array1<F>,
}

impl<F: IntegrateFloat> BlockILUPreconditioner<F> {
    /// Create a new block ILU(0) preconditioner for semi-explicit DAE systems
    ///
    /// # Arguments
    /// * `f_x` - Jacobian of f with respect to x variables (∂f/∂x)
    /// * `f_y` - Jacobian of f with respect to y variables (∂f/∂y)
    /// * `g_x` - Jacobian of g with respect to x variables (∂g/∂x)
    /// * `g_y` - Jacobian of g with respect to y variables (∂g/∂y)
    /// * `h` - Step size
    /// * `beta` - BDF method coefficient
    pub fn new(
        f_x: &Array2<F>,
        f_y: &Array2<F>,
        g_x: &Array2<F>,
        g_y: &Array2<F>,
        h: F,
        beta: F,
    ) -> Self {
        let n_x = f_x.shape()[0];
        let n_y = g_y.shape()[0];

        // Compute the blocks of the Jacobian matrix
        let mut a_block = Array2::<F>::eye(n_x); // Identity matrix

        // Subtract h*β*∂f/∂_x from the identity
        for i in 0..n_x {
            for j in 0..n_x {
                a_block[[i, j]] -= h * beta * f_x[[i, j]];
            }
        }

        // Compute -h*β*∂f/∂_y
        let b_block = f_y.mapv(|x| -h * beta * x);

        // Direct copies of the constraint Jacobians
        let c_block = g_x.clone();
        let d_block = g_y.clone();

        // Compute ILU(0) factorization for the blocks
        let (l_factors, u_factors, d_scaling) =
            Self::compute_block_ilu0(&a_block, &b_block, &c_block, &d_block);

        BlockILUPreconditioner {
            n_x,
            n_y,
            a_block,
            b_block,
            c_block,
            d_block,
            l_factors,
            u_factors,
            d_scaling,
        }
    }

    /// Compute ILU(0) factorization for the block Jacobian
    ///
    /// Uses an approximate factorization that preserves the block structure
    /// and only computes entries where the original matrix has nonzeros.
    fn compute_block_ilu0(
        a: &Array2<F>,
        b: &Array2<F>,
        c: &Array2<F>,
        d: &Array2<F>,
    ) -> (Array2<F>, Array2<F>, Array1<F>) {
        let n_x = a.shape()[0];
        let n_y = d.shape()[0];
        let n_total = n_x + n_y;

        // Allocate storage for L and U factors
        let mut l = Array2::<F>::zeros((n_total, n_total));
        let mut u = Array2::<F>::zeros((n_total, n_total));

        // Initialize L and U with the blocks
        // L gets the lower triangular part of the block structure
        // U gets the upper triangular part of the block structure

        // Fill in the A block (split between L and U)
        for i in 0..n_x {
            for j in 0..n_x {
                match i.cmp(&j) {
                    std::cmp::Ordering::Greater => {
                        // Lower triangular part goes to L
                        l[[i, j]] = a[[i, j]];
                    }
                    std::cmp::Ordering::Equal => {
                        // Diagonal goes to U
                        u[[i, j]] = a[[i, j]];
                    }
                    std::cmp::Ordering::Less => {
                        // Upper triangular part goes to U
                        u[[i, j]] = a[[i, j]];
                    }
                }
            }
        }

        // Fill in the B block (goes to U as it's in the upper-right)
        for i in 0..n_x {
            for j in 0..n_y {
                u[[i, n_x + j]] = b[[i, j]];
            }
        }

        // Fill in the C block (goes to L as it's in the lower-left)
        for i in 0..n_y {
            for j in 0..n_x {
                l[[n_x + i, j]] = c[[i, j]];
            }
        }

        // Fill in the D block (split between L and U)
        for i in 0..n_y {
            for j in 0..n_y {
                match i.cmp(&j) {
                    std::cmp::Ordering::Greater => {
                        // Lower triangular part goes to L
                        l[[n_x + i, n_x + j]] = d[[i, j]];
                    }
                    std::cmp::Ordering::Equal => {
                        // Diagonal goes to U
                        u[[n_x + i, n_x + j]] = d[[i, j]];
                    }
                    std::cmp::Ordering::Less => {
                        // Upper triangular part goes to U
                        u[[n_x + i, n_x + j]] = d[[i, j]];
                    }
                }
            }
        }

        // Set the unit diagonal in L
        for i in 0..n_total {
            l[[i, i]] = F::one();
        }

        // Perform the incomplete LU factorization (ILU(0))
        // We only update entries that are non-zero in the original matrix
        for k in 0..n_total {
            // Process the entries below the diagonal in column k
            for i in (k + 1)..n_total {
                // Only process entries that are non-zero in L
                if l[[i, k]].abs() > F::from_f64(1e-14).expect("Operation failed") {
                    l[[i, k]] /= u[[k, k]];

                    // Update the remaining entries in row i
                    for j in (k + 1)..n_total {
                        // Only update entries that are non-zero in U
                        if u[[k, j]].abs() > F::from_f64(1e-14).expect("Operation failed") {
                            // Only update if the entry is non-zero in L or U
                            if l[[i, j]].abs() > F::from_f64(1e-14).expect("Operation failed")
                                || u[[i, j]].abs() > F::from_f64(1e-14).expect("Operation failed")
                            {
                                l[[i, j]] = l[[i, j]] - l[[i, k]] * u[[k, j]];
                            }
                        }
                    }
                }
            }
        }

        // Extract diagonal scaling factors for better conditioning
        let mut d_scaling = Array1::<F>::ones(n_total);
        for i in 0..n_total {
            // Ensure diagonal elements are not too small
            if u[[i, i]].abs() < F::from_f64(1e-14).expect("Operation failed") {
                u[[i, i]] = F::from_f64(1e-14).expect("Operation failed") * u[[i, i]].signum();
            }
            // Store inverse of diagonal for faster application
            d_scaling[i] = F::one() / u[[i, i]];
        }

        (l, u, d_scaling)
    }

    /// Apply the preconditioner: P⁻¹v
    ///
    /// Solves the system P * z = v for z, where P is the block ILU(0) preconditioner
    pub fn apply(&self, v: &Array1<F>) -> Array1<F> {
        let n_total = self.n_x + self.n_y;
        let mut result = Array1::<F>::zeros(n_total);

        // First solve L * y = v for y
        let mut y = Array1::<F>::zeros(n_total);

        // Forward substitution
        for i in 0..n_total {
            y[i] = v[i];
            for j in 0..i {
                y[i] = y[i] - self.l_factors[[i, j]] * y[j];
            }
        }

        // Then solve U * z = y for z
        // Backward substitution, but using the pre-computed diagonal scaling
        for i in (0..n_total).rev() {
            result[i] = y[i];
            for j in (i + 1)..n_total {
                result[i] = result[i] - self.u_factors[[i, j]] * result[j];
            }
            // Apply diagonal scaling
            result[i] *= self.d_scaling[i];
        }

        result
    }
}

/// Block Jacobi Preconditioner for General DAE Systems
///
/// This struct implements a block Jacobi preconditioner that exploits the natural
/// block structure in DAE systems. The preconditioner uses approximate inverses
/// of the diagonal blocks, which is computationally efficient and preserves sparsity.
pub struct BlockJacobiPreconditioner<F: IntegrateFloat> {
    // Total size of the system
    n: usize,

    // Block size (for block diagonal structure)
    block_size: usize,

    // Number of blocks
    n_blocks: usize,

    // Block diagonal inverses
    block_inverses: Vec<Array2<F>>,
}

impl<F: IntegrateFloat> BlockJacobiPreconditioner<F> {
    /// Create a new block Jacobi preconditioner with automatic block detection
    ///
    /// This constructor attempts to identify natural blocks in the Jacobian
    /// based on the sparsity pattern and the structure of the DAE system.
    ///
    /// # Arguments
    /// * `jacobian` - The full Jacobian matrix to be preconditioned
    /// * `block_size` - Size of the diagonal blocks (typically related to the physics of the problem)
    pub fn new(jacobian: &Array2<F>, blocksize: usize) -> Self {
        let n = jacobian.shape()[0];

        // Ensure block _size divides the matrix _size evenly
        assert!(
            n.is_multiple_of(blocksize),
            "Matrix _size must be divisible by block _size"
        );

        let n_blocks = n / blocksize;
        let mut block_inverses = Vec::with_capacity(n_blocks);

        // Extract and invert each diagonal block
        for i in 0..n_blocks {
            let start = i * blocksize;
            let end = start + blocksize;

            // Extract the diagonal block
            let block = jacobian
                .slice(scirs2_core::ndarray::s![start..end, start..end])
                .to_owned();

            // Compute the inverse of the block (or an approximation)
            let block_inv = Self::compute_block_inverse(&block);

            block_inverses.push(block_inv);
        }

        BlockJacobiPreconditioner {
            n,
            block_size: blocksize,
            n_blocks,
            block_inverses,
        }
    }

    /// Compute the inverse of a small block matrix
    ///
    /// The diagonal of a singular block is shifted by a small part of its largest element, and a
    /// block of zeros is left alone, so that the preconditioner stays regular.
    fn compute_block_inverse(block: &Array2<F>) -> Array2<F> {
        use scirs2_core::numeric::small_matrix::inverse;

        let n = block.nrows();
        let mut elements: Vec<F> = block.iter().copied().collect();
        let found = inverse(n, &elements).or_else(|| {
            let largest = elements.iter().fold(F::zero(), |m, v| m.max(v.abs()));
            for i in 0..n {
                elements[i * n + i] += largest * F::epsilon().sqrt();
            }
            inverse(n, &elements)
        });
        found
            .and_then(|inverse| Array2::from_shape_vec((n, n), inverse).ok())
            .unwrap_or_else(|| Array2::eye(n))
    }

    /// Apply the preconditioner: P⁻¹v
    ///
    /// Multiplies the input vector by the block diagonal inverse
    pub fn apply(&self, v: &Array1<F>) -> Array1<F> {
        let mut result = Array1::<F>::zeros(self.n);

        // Apply each block inverse to the corresponding segment of the input vector
        for i in 0..self.n_blocks {
            let start = i * self.block_size;
            let end = start + self.block_size;

            // Extract the segment of the input vector
            let v_segment = v.slice(scirs2_core::ndarray::s![start..end]).to_owned();

            // Apply the block inverse
            let block_result = &self.block_inverses[i].dot(&v_segment);

            // Copy the result to the output vector
            for j in 0..self.block_size {
                result[start + j] = block_result[j];
            }
        }

        result
    }
}

/// Create a block ILU preconditioner for semi-explicit DAE systems
///
/// This is a factory function that creates a block ILU preconditioner
/// for semi-explicit DAE systems from the Jacobian components.
///
/// # Arguments
/// * `f_x` - Jacobian of f with respect to x variables (∂f/∂x)
/// * `f_y` - Jacobian of f with respect to y variables (∂f/∂y)
/// * `g_x` - Jacobian of g with respect to x variables (∂g/∂x)
/// * `g_y` - Jacobian of g with respect to y variables (∂g/∂y)
/// * `h` - Step size
/// * `beta` - BDF method coefficient
///
/// # Returns
/// * A function that applies the preconditioner to a vector
#[allow(dead_code)]
pub fn create_block_ilu_preconditioner<F>(
    f_x: &Array2<F>,
    f_y: &Array2<F>,
    g_x: &Array2<F>,
    g_y: &Array2<F>,
    h: F,
    beta: F,
) -> impl Fn(&Array1<F>) -> Array1<F>
where
    F: IntegrateFloat,
{
    // Create the preconditioner
    let preconditioner = BlockILUPreconditioner::new(f_x, f_y, g_x, g_y, h, beta);

    // Return a closure that applies the preconditioner
    move |v: &Array1<F>| preconditioner.apply(v)
}

/// Create a block Jacobi preconditioner for a general DAE system
///
/// This is a factory function that creates a block Jacobi preconditioner
/// for general DAE systems from the full Jacobian matrix.
///
/// # Arguments
/// * `jacobian` - The full Jacobian matrix of the DAE system
/// * `block_size` - Size of the diagonal blocks (typically related to the physics of the problem)
///
/// # Returns
/// * A function that applies the preconditioner to a vector
#[allow(dead_code)]
pub fn create_block_jacobi_preconditioner<F>(
    jacobian: &Array2<F>,
    block_size: usize,
) -> impl Fn(&Array1<F>) -> Array1<F>
where
    F: IntegrateFloat,
{
    // Create the preconditioner
    let preconditioner = BlockJacobiPreconditioner::new(jacobian, block_size);

    // Return a closure that applies the preconditioner
    move |v: &Array1<F>| preconditioner.apply(v)
}
