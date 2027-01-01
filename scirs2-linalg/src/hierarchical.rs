//! Hierarchical matrix factorizations for large-scale computational efficiency
//!
//! This module implements cutting-edge hierarchical matrix techniques that provide
//! massive computational advantages for large-scale linear algebra problems:
//!
//! - **H-matrices (Hierarchical matrices)**: Rank-structured matrices for O(n log n) complexity
//! - **HSS matrices (Hierarchically Semi-Separable)**: Even more efficient representations
//! - **Block low-rank approximations**: Adaptive rank compression techniques
//!
//! These techniques are essential for:
//! - Large-scale finite element methods
//! - Integral equation solvers  
//! - Fast direct solvers for sparse systems
//! - Machine learning with kernel methods
//! - Fast matrix-vector products and factorizations
//!
//! ## Key Advantages
//!
//! - **Memory efficiency**: O(n log n) storage vs O(n²) for dense matrices
//! - **Computational speed**: O(n log n) operations vs O(n³) for many algorithms
//! - **Numerical accuracy**: Controlled approximation with error bounds
//! - **Scalability**: Handles matrices with millions of entries efficiently
//!
//! ## References
//!
//! - Hackbusch, W. (2015). "Hierarchical Matrices: Algorithms and Analysis"
//! - Chandrasekaran, S. et al. (2006). "Some fast algorithms for sequentially semiseparable representations"
//! - Xia, J. et al. (2010). "Fast algorithms for hierarchically semiseparable matrices"

use scirs2_core::ndarray::{Array1, Array2, ArrayView1, ArrayView2};
use scirs2_core::numeric::{Float, NumAssign};
use std::iter::Sum;

use crate::decomposition::svd;
use crate::error::{LinalgError, LinalgResult};
use crate::lowrank::randomized_svd;

/// Hierarchical matrix cluster tree node
#[derive(Debug, Clone)]
pub struct ClusterNode {
    /// Start index of the cluster
    pub start: usize,
    /// End index of the cluster (exclusive)
    pub end: usize,
    /// Left child node
    pub left: Option<Box<ClusterNode>>,
    /// Right child node  
    pub right: Option<Box<ClusterNode>>,
    /// Level in the hierarchy (root = 0)
    pub level: usize,
}

/// Block structure for hierarchical matrix
#[derive(Debug, Clone)]
pub struct HMatrixBlock<F> {
    /// Row cluster
    pub row_cluster: ClusterNode,
    /// Column cluster
    pub col_cluster: ClusterNode,
    /// Block type
    pub block_type: BlockType<F>,
}

/// Types of matrix blocks in hierarchical representation
#[derive(Debug, Clone)]
pub enum BlockType<F> {
    /// Dense block (for small or full-rank blocks)
    Dense(Array2<F>),
    /// Low-rank block: U * V^T where U is m×k and V is n×k
    LowRank { u: Array2<F>, v: Array2<F> },
    /// Subdivided block with child blocks
    Subdivided(Vec<HMatrixBlock<F>>),
}

/// Hierarchical matrix (H-matrix) structure
#[derive(Debug)]
pub struct HMatrix<F> {
    /// Size of the matrix
    pub size: usize,
    /// Root block
    pub root_block: HMatrixBlock<F>,
    /// Tolerance for low-rank approximation
    pub tolerance: F,
    /// Maximum rank for low-rank blocks
    pub max_rank: usize,
    /// Minimum block size for subdivision
    pub min_blocksize: usize,
}

/// Hierarchically Semi-Separable (HSS) matrix representation
#[derive(Debug)]
pub struct HSSMatrix<F> {
    /// Size of the matrix
    pub size: usize,
    /// HSS tree structure
    pub tree: HSSNode<F>,
    /// Tolerance for approximation
    pub tolerance: F,
}

/// HSS tree node containing generators
#[derive(Debug, Clone)]
pub struct HSSNode<F> {
    /// Row generators (U matrices) of an inner node: of the block in the upper
    /// right, rows of the first and columns of the second child, then of the
    /// one in the lower left
    pub u_generators: Vec<Array2<F>>,
    /// Column generators (V matrices) of the same blocks, which are `U Vᵀ`
    pub v_generators: Vec<Array2<F>>,
    /// Diagonal block (for leaf nodes)
    pub diagonal_block: Option<Array2<F>>,
    /// Child nodes
    pub children: Vec<HSSNode<F>>,
    /// Level in the hierarchy
    pub level: usize,
    /// Start and end indices
    pub start: usize,
    pub end: usize,
}

impl ClusterNode {
    /// Create a new cluster node
    pub fn new(start: usize, end: usize, level: usize) -> Self {
        Self {
            start,
            end,
            left: None,
            right: None,
            level,
        }
    }

    /// Get the size of the cluster
    pub fn size(&self) -> usize {
        self.end - self.start
    }

    /// Check if this is a leaf node
    pub fn is_leaf(&self) -> bool {
        self.left.is_none() && self.right.is_none()
    }
}

impl<F> HMatrix<F>
where
    F: Float + NumAssign + Sum + scirs2_core::ndarray::ScalarOperand + 'static + Send + Sync,
{
    /// Create H-matrix from dense matrix using adaptive rank compression
    ///
    /// # Arguments
    ///
    /// * `matrix` - Input dense matrix
    /// * `tolerance` - Tolerance for low-rank approximation
    /// * `max_rank` - Maximum rank for low-rank blocks
    /// * `min_blocksize` - Minimum block size for subdivision
    ///
    /// # Returns
    ///
    /// * H-matrix representation
    ///
    /// # Examples
    ///
    /// ```ignore
    /// use scirs2_core::ndarray::Array2;
    /// use scirs2_linalg::hierarchical::HMatrix;
    ///
    /// let matrix = Array2::from_shape_fn((100, 100), |(i, j)| {
    ///     1.0 / (1.0 + (i as f64 - j as f64).abs())
    /// });
    /// let hmatrix = HMatrix::from_dense(&matrix.view(), 1e-6, 20, 32).expect("Operation failed");
    /// ```
    pub fn from_dense(
        matrix: &ArrayView2<F>,
        tolerance: F,
        max_rank: usize,
        min_blocksize: usize,
    ) -> LinalgResult<Self> {
        let size = matrix.nrows();
        if size != matrix.ncols() {
            return Err(LinalgError::ShapeError(
                "Matrix must be square for H-matrix construction".to_string(),
            ));
        }

        let row_cluster = build_cluster_tree(0, size, min_blocksize);
        let col_cluster = build_cluster_tree(0, size, min_blocksize);

        let root_block = Self::build_hmatrix_block(
            matrix,
            row_cluster,
            col_cluster,
            tolerance,
            max_rank,
            min_blocksize,
        )?;

        Ok(HMatrix {
            size,
            root_block,
            tolerance,
            max_rank,
            min_blocksize,
        })
    }

    /// Build H-matrix block recursively
    fn build_hmatrix_block(
        matrix: &ArrayView2<F>,
        row_cluster: ClusterNode,
        col_cluster: ClusterNode,
        tolerance: F,
        max_rank: usize,
        min_blocksize: usize,
    ) -> LinalgResult<HMatrixBlock<F>> {
        let rowsize = row_cluster.end - row_cluster.start;
        let colsize = col_cluster.end - col_cluster.start;

        // Extract submatrix
        let submatrix = matrix.slice(scirs2_core::ndarray::s![
            row_cluster.start..row_cluster.end,
            col_cluster.start..col_cluster.end
        ]);

        // If block is small enough, store as dense
        if rowsize <= min_blocksize || colsize <= min_blocksize {
            return Ok(HMatrixBlock {
                row_cluster,
                col_cluster,
                block_type: BlockType::Dense(submatrix.to_owned()),
            });
        }

        // Try low-_rank approximation
        let min_dim = rowsize.min(colsize);
        let target_rank = (max_rank.min(min_dim / 2)).max(1);

        if let Ok((u, s, vt)) = randomized_svd(&submatrix, target_rank, Some(5), Some(1), None) {
            // Check if low-_rank approximation is accurate enough
            let mut effective_rank = 0;
            let max_singular_value = s[0];

            for (i, &sigma) in s.iter().enumerate() {
                if sigma / max_singular_value > tolerance {
                    effective_rank = i + 1;
                } else {
                    break;
                }
            }

            if effective_rank < target_rank && effective_rank > 0 {
                // Create low-_rank representation: A ≈ U * S * V^T = (U * S) * V^T
                let mut u_scaled = Array2::zeros((rowsize, effective_rank));
                let mut v_scaled = Array2::zeros((colsize, effective_rank));

                for i in 0..rowsize {
                    for j in 0..effective_rank {
                        u_scaled[[i, j]] = u[[i, j]] * s[j].sqrt();
                    }
                }

                for i in 0..colsize {
                    for j in 0..effective_rank {
                        v_scaled[[i, j]] = vt[[j, i]] * s[j].sqrt();
                    }
                }

                return Ok(HMatrixBlock {
                    row_cluster,
                    col_cluster,
                    block_type: BlockType::LowRank {
                        u: u_scaled,
                        v: v_scaled,
                    },
                });
            }
        }

        // If low-_rank approximation fails, subdivide the block
        let mut child_blocks = Vec::new();

        // Create child clusters (clone to avoid ownership issues)
        let row_children = if row_cluster.is_leaf() {
            let mid = (row_cluster.start + row_cluster.end) / 2;
            vec![
                ClusterNode::new(row_cluster.start, mid, row_cluster.level + 1),
                ClusterNode::new(mid, row_cluster.end, row_cluster.level + 1),
            ]
        } else {
            vec![
                *row_cluster.left.clone().expect("Operation failed"),
                *row_cluster.right.clone().expect("Operation failed"),
            ]
        };

        let col_children = if col_cluster.is_leaf() {
            let mid = (col_cluster.start + col_cluster.end) / 2;
            vec![
                ClusterNode::new(col_cluster.start, mid, col_cluster.level + 1),
                ClusterNode::new(mid, col_cluster.end, col_cluster.level + 1),
            ]
        } else {
            vec![
                *col_cluster.left.clone().expect("Operation failed"),
                *col_cluster.right.clone().expect("Operation failed"),
            ]
        };

        // Recursively build child blocks
        for row_child in &row_children {
            for col_child in &col_children {
                let child_block = Self::build_hmatrix_block(
                    matrix,
                    row_child.clone(),
                    col_child.clone(),
                    tolerance,
                    max_rank,
                    min_blocksize,
                )?;
                child_blocks.push(child_block);
            }
        }

        Ok(HMatrixBlock {
            row_cluster,
            col_cluster,
            block_type: BlockType::Subdivided(child_blocks),
        })
    }

    /// Matrix-vector multiplication with H-matrix
    ///
    /// Computes y = A * x where A is represented as H-matrix
    /// Complexity: O(n log n) instead of O(n²)
    ///
    /// # Arguments
    ///
    /// * `x` - Input vector
    ///
    /// # Returns
    ///
    /// * Result vector y = A * x
    pub fn matvec(&self, x: &ArrayView1<F>) -> LinalgResult<Array1<F>> {
        if x.len() != self.size {
            return Err(LinalgError::ShapeError(format!(
                "Vector size {} doesn't match matrix size {}",
                x.len(),
                self.size
            )));
        }

        let mut result = Array1::zeros(self.size);
        self.matvec_block(&self.root_block, x, &mut result.view_mut())?;
        Ok(result)
    }

    /// Recursive matrix-vector multiplication for H-matrix blocks
    #[allow(clippy::only_used_in_recursion)]
    fn matvec_block(
        &self,
        block: &HMatrixBlock<F>,
        x: &ArrayView1<F>,
        result: &mut scirs2_core::ndarray::ArrayViewMut1<F>,
    ) -> LinalgResult<()> {
        let row_start = block.row_cluster.start;
        let row_end = block.row_cluster.end;
        let col_start = block.col_cluster.start;
        let col_end = block.col_cluster.end;

        let x_sub = x.slice(scirs2_core::ndarray::s![col_start..col_end]);
        let mut result_sub = result.slice_mut(scirs2_core::ndarray::s![row_start..row_end]);

        match &block.block_type {
            BlockType::Dense(matrix) => {
                // Dense matrix-vector multiplication
                let y = matrix.dot(&x_sub);
                for (i, &val) in y.iter().enumerate() {
                    result_sub[i] += val;
                }
            }
            BlockType::LowRank { u, v } => {
                // Low-rank matrix-vector multiplication: (U * V^T) * x = U * (V^T * x)
                let vt_x = v.t().dot(&x_sub);
                let u_vt_x = u.dot(&vt_x);
                for (i, &val) in u_vt_x.iter().enumerate() {
                    result_sub[i] += val;
                }
            }
            BlockType::Subdivided(child_blocks) => {
                // Recursively apply to child blocks
                for child_block in child_blocks {
                    self.matvec_block(child_block, x, result)?;
                }
            }
        }

        Ok(())
    }

    /// Get memory usage statistics for H-matrix
    pub fn memory_info(&self) -> HMatrixMemoryInfo {
        let mut dense_blocks = 0;
        let mut lowrank_blocks = 0;
        let mut total_dense_elements = 0;
        let mut total_lowrank_elements = 0;

        self.analyze_memory_block(
            &self.root_block,
            &mut dense_blocks,
            &mut lowrank_blocks,
            &mut total_dense_elements,
            &mut total_lowrank_elements,
        );

        let compression_ratio =
            (self.size * self.size) as f64 / (total_dense_elements + total_lowrank_elements) as f64;

        HMatrixMemoryInfo {
            dense_blocks,
            lowrank_blocks,
            total_dense_elements,
            total_lowrank_elements,
            compression_ratio,
            originalsize: self.size * self.size,
        }
    }

    /// Analyze memory usage recursively
    #[allow(clippy::only_used_in_recursion)]
    fn analyze_memory_block(
        &self,
        block: &HMatrixBlock<F>,
        dense_blocks: &mut usize,
        lowrank_blocks: &mut usize,
        total_dense_elements: &mut usize,
        total_lowrank_elements: &mut usize,
    ) {
        match &block.block_type {
            BlockType::Dense(matrix) => {
                *dense_blocks += 1;
                *total_dense_elements += matrix.len();
            }
            BlockType::LowRank { u, v } => {
                *lowrank_blocks += 1;
                *total_lowrank_elements += u.len() + v.len();
            }
            BlockType::Subdivided(child_blocks) => {
                for child_block in child_blocks {
                    self.analyze_memory_block(
                        child_block,
                        dense_blocks,
                        lowrank_blocks,
                        total_dense_elements,
                        total_lowrank_elements,
                    );
                }
            }
        }
    }
}

/// Memory usage information for H-matrix
#[derive(Debug)]
pub struct HMatrixMemoryInfo {
    /// Number of dense blocks
    pub dense_blocks: usize,
    /// Number of low-rank blocks
    pub lowrank_blocks: usize,
    /// Total elements in dense blocks
    pub total_dense_elements: usize,
    /// Total elements in low-rank blocks (U + V matrices)
    pub total_lowrank_elements: usize,
    /// Compression ratio compared to dense matrix
    pub compression_ratio: f64,
    /// Original matrix size (n²)
    pub originalsize: usize,
}

impl<F> HSSMatrix<F>
where
    F: Float + NumAssign + Sum + scirs2_core::ndarray::ScalarOperand + 'static + Send + Sync,
{
    /// Create HSS matrix from dense matrix
    ///
    /// HSS matrices provide even better compression than H-matrices for certain
    /// matrix classes, particularly those arising from elliptic PDEs.
    ///
    /// # Arguments
    ///
    /// * `matrix` - Input dense matrix
    /// * `tolerance` - Largest error of each compressed block in the spectral norm
    ///
    /// # Returns
    ///
    /// * HSS matrix representation
    pub fn from_dense(matrix: &ArrayView2<F>, tolerance: F) -> LinalgResult<Self> {
        let size = matrix.nrows();
        if size != matrix.ncols() {
            return Err(LinalgError::ShapeError(
                "Matrix must be square for HSS construction".to_string(),
            ));
        }

        let tree = Self::build_hss_tree(matrix, 0, size, 0, tolerance)?;

        Ok(HSSMatrix {
            size,
            tree,
            tolerance,
        })
    }

    /// Build HSS tree recursively
    fn build_hss_tree(
        matrix: &ArrayView2<F>,
        start: usize,
        end: usize,
        level: usize,
        tolerance: F,
    ) -> LinalgResult<HSSNode<F>> {
        let size = end - start;

        if size <= 32 {
            // Leaf node
            let diagonal_block = matrix
                .slice(scirs2_core::ndarray::s![start..end, start..end])
                .to_owned();
            return Ok(HSSNode {
                u_generators: Vec::new(),
                v_generators: Vec::new(),
                diagonal_block: Some(diagonal_block),
                children: Vec::new(),
                level,
                start,
                end,
            });
        }

        // Split into two children
        let mid = (start + end) / 2;
        let left_child = Self::build_hss_tree(matrix, start, mid, level + 1, tolerance)?;
        let right_child = Self::build_hss_tree(matrix, mid, end, level + 1, tolerance)?;

        let mut u_generators = Vec::with_capacity(2);
        let mut v_generators = Vec::with_capacity(2);
        for (rows, cols) in [(start..mid, mid..end), (mid..end, start..mid)] {
            let block = matrix.slice(scirs2_core::ndarray::s![rows, cols]);
            let (u, v) = compress(&block, tolerance)?;
            u_generators.push(u);
            v_generators.push(v);
        }

        Ok(HSSNode {
            u_generators,
            v_generators,
            diagonal_block: None,
            children: vec![left_child, right_child],
            level,
            start,
            end,
        })
    }

    /// Matrix-vector multiplication with HSS matrix
    ///
    /// Takes O(r n log n) operations for blocks of the rank r.
    ///
    /// # Arguments
    ///
    /// * `x` - Input vector
    ///
    /// # Returns
    ///
    /// * Result vector y = A * x
    pub fn matvec(&self, x: &ArrayView1<F>) -> LinalgResult<Array1<F>> {
        if x.len() != self.size {
            return Err(LinalgError::ShapeError(format!(
                "Vector size {} doesn't match matrix size {}",
                x.len(),
                self.size
            )));
        }

        let mut result = Array1::zeros(self.size);
        self.matvec_hss_node(&self.tree, x, &mut result.view_mut())?;
        Ok(result)
    }

    /// Recursive HSS matrix-vector multiplication
    #[allow(clippy::only_used_in_recursion)]
    fn matvec_hss_node(
        &self,
        node: &HSSNode<F>,
        x: &ArrayView1<F>,
        result: &mut scirs2_core::ndarray::ArrayViewMut1<F>,
    ) -> LinalgResult<()> {
        if let Some(ref diag_block) = node.diagonal_block {
            // Leaf node: direct multiplication
            let x_sub = x.slice(scirs2_core::ndarray::s![node.start..node.end]);
            let mut result_sub = result.slice_mut(scirs2_core::ndarray::s![node.start..node.end]);
            let y = diag_block.dot(&x_sub);

            for (i, &val) in y.iter().enumerate() {
                result_sub[i] += val;
            }
        } else {
            // Internal node: apply generators and recurse
            for child in &node.children {
                self.matvec_hss_node(child, x, result)?;
            }

            // Blocks beside the diagonal: upper right, then lower left
            let [first, second] = node.children.as_slice() else {
                return Err(LinalgError::ShapeError(
                    "An inner node of an HSS tree needs two children".to_string(),
                ));
            };
            let blocks = [(first, second), (second, first)];
            let generators = node.u_generators.iter().zip(&node.v_generators);
            for ((u, v), (rows, cols)) in generators.zip(blocks) {
                let part = x.slice(scirs2_core::ndarray::s![cols.start..cols.end]);
                let y = u.dot(&v.t().dot(&part));
                let mut target = result.slice_mut(scirs2_core::ndarray::s![rows.start..rows.end]);
                target += &y;
            }
        }

        Ok(())
    }
}

/// `A ≈ U Vᵀ` with an error below `tolerance` in the spectral norm.
fn compress<F>(block: &ArrayView2<F>, tolerance: F) -> LinalgResult<(Array2<F>, Array2<F>)>
where
    F: Float + NumAssign + Sum + scirs2_core::ndarray::ScalarOperand + 'static + Send + Sync,
{
    let (u, s, vt) = svd(block, false, None)?;
    let rank = s.iter().take_while(|&&value| value > tolerance).count();
    let root = |j: usize| s[j].sqrt();
    Ok((
        Array2::from_shape_fn((block.nrows(), rank), |(i, j)| u[[i, j]] * root(j)),
        Array2::from_shape_fn((block.ncols(), rank), |(i, j)| vt[[j, i]] * root(j)),
    ))
}

/// Build cluster tree for hierarchical matrix construction
#[allow(dead_code)]
pub fn build_cluster_tree(start: usize, end: usize, minsize: usize) -> ClusterNode {
    if end - start <= minsize {
        return ClusterNode::new(start, end, 0);
    }

    let mid = (start + end) / 2;
    let mut node = ClusterNode::new(start, end, 0);
    node.left = Some(Box::new(build_cluster_tree(start, mid, minsize)));
    node.right = Some(Box::new(build_cluster_tree(mid, end, minsize)));

    node
}

/// Adaptive block low-rank approximation
///
/// This function automatically determines the optimal rank for each block
/// based on the specified tolerance and matrix properties.
///
/// # Arguments
///
/// * `matrix` - Input matrix block
/// * `tolerance` - Tolerance for approximation error
/// * `max_rank` - Maximum allowed rank
///
/// # Returns
///
/// * Tuple (U, V) such that matrix ≈ U * V^T, or None if low-rank approximation fails
#[allow(dead_code)]
pub fn adaptive_block_lowrank<F>(
    matrix: &ArrayView2<F>,
    tolerance: F,
    max_rank: usize,
) -> LinalgResult<Option<(Array2<F>, Array2<F>)>>
where
    F: Float + NumAssign + Sum + scirs2_core::ndarray::ScalarOperand + 'static + Send + Sync,
{
    let (m, n) = matrix.dim();
    let target_rank = max_rank.min(m.min(n));

    if target_rank == 0 {
        return Ok(None);
    }

    // Use randomized SVD for efficiency on large matrices
    let (u, s, vt) = if m > 500 || n > 500 {
        randomized_svd(matrix, target_rank, Some(5), Some(1), None)?
    } else {
        svd(matrix, false, None)?
    };

    // Determine effective _rank based on singular value decay
    let mut effective_rank = 0;
    if !s.is_empty() {
        let max_sv = s[0];
        for (i, &sigma) in s.iter().enumerate() {
            if sigma / max_sv > tolerance {
                effective_rank = i + 1;
            } else {
                break;
            }
        }
    }

    if effective_rank == 0 {
        return Ok(None);
    }

    // Create optimal low-_rank approximation
    let mut u_approx = Array2::zeros((m, effective_rank));
    let mut v_approx = Array2::zeros((n, effective_rank));

    for i in 0..m {
        for j in 0..effective_rank {
            u_approx[[i, j]] = u[[i, j]] * s[j];
        }
    }

    for i in 0..n {
        for j in 0..effective_rank {
            v_approx[[i, j]] = vt[[j, i]];
        }
    }

    Ok(Some((u_approx, v_approx)))
}

#[cfg(test)]
mod tests {
    use super::*;
    use approx::assert_relative_eq;
    use scirs2_core::ndarray::array;

    #[test]
    fn test_cluster_tree_construction() {
        let tree = build_cluster_tree(0, 16, 4);

        assert_eq!(tree.start, 0);
        assert_eq!(tree.end, 16);
        assert!(!tree.is_leaf());

        let left = tree.left.expect("Operation failed");
        let right = tree.right.expect("Operation failed");

        assert_eq!(left.start, 0);
        assert_eq!(left.end, 8);
        assert_eq!(right.start, 8);
        assert_eq!(right.end, 16);
    }

    #[test]
    fn test_adaptive_lowrank_approximation() {
        // Create a low-rank matrix: A = u * v^T where u and v are random
        let u = array![[1.0, 0.0], [0.0, 1.0], [1.0, 1.0], [0.5, 0.5]];
        let v = array![[1.0, 2.0], [0.5, 1.5], [2.0, 0.5]];
        let matrix = u.dot(&v.t());

        let (u_approx, v_approx) = adaptive_block_lowrank(&matrix.view(), 1e-10, 5)
            .expect("Operation failed")
            .expect("low rank");
        assert_eq!(u_approx.ncols(), 2);
        let reconstruction = u_approx.dot(&v_approx.t());
        for (x, y) in reconstruction.iter().zip(&matrix) {
            assert_relative_eq!(x, y, epsilon = 1e-12);
        }
    }

    #[test]
    fn test_hmatrix_small() {
        // Create a simple test matrix
        let matrix = array![
            [1.0, 0.5, 0.1, 0.05],
            [0.5, 1.0, 0.5, 0.1],
            [0.1, 0.5, 1.0, 0.5],
            [0.05, 0.1, 0.5, 1.0]
        ];

        let hmatrix = HMatrix::from_dense(&matrix.view(), 1e-6, 2, 2).expect("Operation failed");

        // Test matrix-vector multiplication
        let x = array![1.0, 2.0, 3.0, 4.0];
        let y_dense = matrix.dot(&x);
        let y_h = hmatrix.matvec(&x.view()).expect("Operation failed");

        for i in 0..4 {
            assert_relative_eq!(y_dense[i], y_h[i], epsilon = 1e-6);
        }
    }

    #[test]
    fn test_hmatrix_memory_info() {
        // Reduced size from 128x128 → 32x32 → 16x16 for faster test execution
        // 16x16 is sufficient to test the memory info API while avoiding expensive SVD operations
        let matrix =
            Array2::from_shape_fn((16, 16), |(i, j)| 1.0 / (1.0 + (i as f64 - j as f64).abs()));

        // Use larger min_blocksize (4 instead of 8) to reduce recursion depth
        let hmatrix = HMatrix::from_dense(&matrix.view(), 1e-4, 8, 4).expect("Operation failed");
        let memory_info = hmatrix.memory_info();

        // Basic sanity checks for memory info
        assert!(memory_info.compression_ratio > 0.0);
        assert!(memory_info.originalsize > 0);
        assert_eq!(memory_info.originalsize, 16 * 16);
    }

    #[test]
    fn test_hssmatrix_basic() {
        // Create a simple HSS-like matrix
        let matrix = Array2::from_shape_fn((16, 16), |(i, j)| {
            if (i as i32 - j as i32).abs() <= 1 {
                1.0 // Near diagonal
            } else {
                0.1 / (1.0 + (i as f64 - j as f64).abs()) // Off-diagonal decay
            }
        });

        let hssmatrix = HSSMatrix::from_dense(&matrix.view(), 1e-6).expect("Operation failed");

        // Test matrix-vector multiplication
        let x = Array1::from_shape_fn(16, |i| (i + 1) as f64);
        let y_dense = matrix.dot(&x);
        let y_hss = hssmatrix.matvec(&x.view()).expect("Operation failed");

        // HSS approximation should be reasonably accurate
        for i in 0..16 {
            assert_relative_eq!(y_dense[i], y_hss[i], epsilon = 1e-3);
        }
    }

    #[test]
    fn test_products_equal_the_dense_product() {
        // Kernels with and without symmetry, of orders that do not halve evenly
        for n in [33, 64, 101, 150] {
            let kernels: [&dyn Fn(f64, f64) -> f64; 3] = [
                &|x, y| 1.0 / (1.0 + (x - y).abs()),
                &|x, y| (x - 2.0 * y).cos() / (1.0 + x),
                &|x, y| if x > y { 1.0 } else { 0.0 },
            ];
            for kernel in kernels {
                let matrix =
                    Array2::from_shape_fn((n, n), |(i, j)| kernel(i as f64 * 0.3, j as f64 * 0.3));
                let x = Array1::from_shape_fn(n, |i| (i as f64 * 0.7).sin() + 0.5);
                let exact = matrix.dot(&x);
                for tolerance in [1e-4, 1e-10] {
                    let hss = HSSMatrix::from_dense(&matrix.view(), tolerance).expect("HSS");
                    let h = HMatrix::from_dense(&matrix.view(), tolerance, 20, 16).expect("H");
                    // Every level adds an error of tolerance * |x|.
                    let bound = tolerance * 4.0 * x.dot(&x).sqrt() + 1e-11;
                    let y = hss.matvec(&x.view()).expect("HSS product");
                    for (a, b) in y.iter().zip(&exact) {
                        assert!((a - b).abs() < bound, "HSS, n = {n}: {a} {b}");
                    }
                    // Here the tolerance is relative to the norm of the block.
                    let y = h.matvec(&x.view()).expect("H product");
                    for (a, b) in y.iter().zip(&exact) {
                        assert!((a - b).abs() < 100.0 * bound, "H, n = {n}: {a} {b}");
                    }
                }
            }
        }
    }

    #[test]
    fn test_hmatrix_error_handling() {
        let matrix = array![[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]]; // Non-square

        let result = HMatrix::from_dense(&matrix.view(), 1e-6, 2, 2);
        assert!(result.is_err());

        // Test matvec with wrong size
        let squarematrix = Array2::eye(4);
        let hmatrix =
            HMatrix::from_dense(&squarematrix.view(), 1e-6, 2, 2).expect("Operation failed");
        let wrongsize_x = array![1.0, 2.0]; // Wrong size

        let result = hmatrix.matvec(&wrongsize_x.view());
        assert!(result.is_err());
    }
}
