//! Integration utilities for scirs2-linalg module
//!
//! This module provides seamless integration between scirs2-autograd and scirs2-linalg,
//! including matrix operations, decompositions, and advanced linear algebra functions
//! with automatic differentiation support.

use super::{core::SciRS2Data, known_shape, IntegrationError, SciRS2Integration};
use crate::tensor::Tensor;
use crate::Float;
use std::collections::HashMap;

/// Type alias for complex linear algebra decomposition result
type TensorTriple<'a, F> = Result<(Tensor<'a, F>, Tensor<'a, F>, Tensor<'a, F>), IntegrationError>;

/// Linear algebra operation context for autograd integration
#[derive(Debug, Clone)]
pub struct LinalgContext<'a, F: Float> {
    /// Operation type
    pub operation: LinalgOperation,
    /// Input tensors
    pub inputs: Vec<Tensor<'a, F>>,
    /// Operation parameters
    pub parameters: HashMap<String, LinalgParameter>,
    /// Gradient computation mode
    pub grad_mode: GradientMode,
    /// Numerical stability settings
    pub stability_config: StabilityConfig,
}

impl<'a, F: Float> LinalgContext<'a, F> {
    /// Create new linalg context
    pub fn new(operation: LinalgOperation) -> Self {
        Self {
            operation,
            inputs: Vec::new(),
            parameters: HashMap::new(),
            grad_mode: GradientMode::Forward,
            stability_config: StabilityConfig::default(),
        }
    }

    /// Add input tensor
    pub fn add_input(mut self, tensor: Tensor<'a, F>) -> Self {
        self.inputs.push(tensor);
        self
    }

    /// Add parameter
    pub fn add_parameter(mut self, name: String, param: LinalgParameter) -> Self {
        self.parameters.insert(name, param);
        self
    }

    /// Set gradient mode
    pub fn gradient_mode(mut self, mode: GradientMode) -> Self {
        self.grad_mode = mode;
        self
    }

    /// Execute the operation
    ///
    /// The results are lazy: whether a matrix is singular, for instance, is found when they are
    /// evaluated. `f32` and `f64` satisfy the bounds.
    pub fn execute(&self) -> Result<LinalgResult<'a, F>, IntegrationError>
    where
        F: scirs2_core::ndarray::ScalarOperand + scirs2_core::numeric::FromPrimitive,
    {
        match &self.operation {
            LinalgOperation::MatMul => self.execute_matmul(),
            LinalgOperation::SVD => self.execute_svd(),
            LinalgOperation::QR => self.execute_qr(),
            LinalgOperation::LU => self.execute_lu(),
            LinalgOperation::Cholesky => self.execute_cholesky(),
            LinalgOperation::Eigenvalue => self.execute_eigenvalue(),
            LinalgOperation::Inverse => self.execute_inverse(),
            LinalgOperation::Solve => self.execute_solve(),
            LinalgOperation::Norm => self.execute_norm(),
            LinalgOperation::Det => self.execute_det(),
            LinalgOperation::Trace => self.execute_trace(),
            LinalgOperation::Custom(name) => self.execute_custom(name),
        }
    }

    fn require_inputs(&self, count: usize, what: &str) -> Result<(), IntegrationError> {
        if self.inputs.len() == count {
            return Ok(());
        }
        let plural = if count == 1 { "" } else { "s" };
        Err(IntegrationError::ModuleCompatibility(format!(
            "{what} requires exactly {count} input tensor{plural}"
        )))
    }

    /// The single input, which has to be a matrix, and a square one if `square` is set
    fn matrix_input(&self, what: &str, square: bool) -> Result<Tensor<'a, F>, IntegrationError> {
        self.require_inputs(1, what)?;
        let input = self.inputs[0];
        Self::check_matrix(&input, what, square)?;
        Ok(input)
    }

    fn check_matrix(
        tensor: &Tensor<'a, F>,
        what: &str,
        square: bool,
    ) -> Result<(), IntegrationError> {
        match known_shape(tensor) {
            Some(shape) if shape.len() != 2 => Err(IntegrationError::TensorConversion(format!(
                "{what} requires a 2D tensor, got the shape {shape:?}"
            ))),
            Some(shape) if square && shape[0] != shape[1] => {
                Err(IntegrationError::TensorConversion(format!(
                    "{what} requires a square 2D tensor, got the shape {shape:?}"
                )))
            }
            _ => Ok(()),
        }
    }

    fn finish(
        &self,
        primary_output: Tensor<'a, F>,
        auxiliary: Vec<(&str, Tensor<'a, F>)>,
    ) -> LinalgResult<'a, F> {
        LinalgResult {
            primary_output,
            auxiliary_outputs: auxiliary
                .into_iter()
                .map(|(name, tensor)| (name.to_string(), tensor))
                .collect(),
            operation_info: OperationInfo {
                operation: self.operation.clone(),
                computational_cost: self.estimate_cost(),
                numerical_stability: self.operation.stability(),
                memory_usage: self.input_elements() * std::mem::size_of::<F>(),
            },
        }
    }

    // Operation implementations. Every result is a node of the graph of the input, so that it
    // has the gradients of the functions in `tensor_ops`.
    fn execute_matmul(&self) -> Result<LinalgResult<'a, F>, IntegrationError> {
        self.require_inputs(2, "MatMul")?;
        let (a, b) = (self.inputs[0], self.inputs[1]);
        let shapes = (known_shape(&a), known_shape(&b));
        for shape in [&shapes.0, &shapes.1].into_iter().flatten() {
            if shape.len() < 2 {
                return Err(IntegrationError::TensorConversion(
                    "Tensors must be at least 2D for matrix multiplication".to_string(),
                ));
            }
        }
        if let (Some(left), Some(right)) = &shapes {
            if left[left.len() - 1] != right[right.len() - 2] {
                return Err(IntegrationError::TensorConversion(format!(
                    "Matrix dimensions do not match for multiplication: {left:?} and {right:?}"
                )));
            }
        }
        let batched = [&shapes.0, &shapes.1]
            .into_iter()
            .flatten()
            .any(|shape| shape.len() > 2);
        let product = if batched {
            crate::tensor_ops::batch_matmul(a, b)
        } else {
            crate::tensor_ops::matmul(a, b)
        };
        Ok(self.finish(product, Vec::new()))
    }

    /// `A = U diag(S) VT` with the singular values in descending order. With the parameter
    /// `full_matrices` set to true `U` and `VT` are square; these have no gradient unless `A`
    /// is square, because the added vectors are not determined by `A`.
    fn execute_svd(&self) -> Result<LinalgResult<'a, F>, IntegrationError>
    where
        F: scirs2_core::ndarray::ScalarOperand + scirs2_core::numeric::FromPrimitive,
    {
        let input = self.matrix_input("SVD", false)?;
        let full = match self.parameters.get("full_matrices") {
            None => false,
            Some(LinalgParameter::Bool(full)) => *full,
            Some(other) => {
                return Err(IntegrationError::ModuleCompatibility(format!(
                    "SVD: full_matrices must be a Bool, got {other:?}"
                )))
            }
        };
        let (mut u, s, mut vt) = crate::tensor_ops::decomposition_ops::svd(&input);
        let square = known_shape(&input).is_some_and(|shape| shape[0] == shape[1]);
        if full && !square {
            let basis = |right| {
                Tensor::builder(input.graph())
                    .append_input(input, false)
                    .build(FullSingularVectors { right })
            };
            (u, vt) = (basis(false), basis(true));
        }
        Ok(self.finish(s, vec![("U", u), ("S", s), ("VT", vt)]))
    }

    /// `A = Q R` in the reduced form: for an m × n matrix and k = min(m, n), `Q` is m × k with
    /// orthonormal columns and `R` is k × n.
    fn execute_qr(&self) -> Result<LinalgResult<'a, F>, IntegrationError> {
        let input = self.matrix_input("QR", false)?;
        let (q, r) = crate::tensor_ops::decomposition_ops::qr(&input);
        Ok(self.finish(q, vec![("Q", q), ("R", r)]))
    }

    /// `P A = L U` with partial pivoting
    fn execute_lu(&self) -> Result<LinalgResult<'a, F>, IntegrationError>
    where
        F: scirs2_core::ndarray::ScalarOperand,
    {
        let input = self.matrix_input("LU", true)?;
        let (p, l, u) = crate::tensor_ops::decomposition_ops::lu(&input);
        Ok(self.finish(l, vec![("L", l), ("U", u), ("P", p)]))
    }

    /// The lower triangular `L` of `A = L Lᵀ`
    fn execute_cholesky(&self) -> Result<LinalgResult<'a, F>, IntegrationError> {
        let input = self.matrix_input("Cholesky", true)?;
        let l = crate::tensor_ops::decomposition_ops::cholesky(&input);
        Ok(self.finish(l, Vec::new()))
    }

    /// Eigenvalues in descending order and the unit eigenvectors as columns. A matrix with
    /// complex eigenvalues is an error at the evaluation.
    fn execute_eigenvalue(&self) -> Result<LinalgResult<'a, F>, IntegrationError>
    where
        F: scirs2_core::ndarray::ScalarOperand + scirs2_core::numeric::FromPrimitive,
    {
        let input = self.matrix_input("Eigenvalue", true)?;
        let (values, vectors) = crate::tensor_ops::eig(&input);
        Ok(self.finish(values, vec![("eigenvectors", vectors)]))
    }

    fn execute_inverse(&self) -> Result<LinalgResult<'a, F>, IntegrationError> {
        let input = self.matrix_input("Inverse", true)?;
        let inverse = crate::tensor_ops::matinv(&input);
        Ok(self.finish(inverse, Vec::new()))
    }

    /// The solution of `A x = b`; `b` is a vector or has one right-hand side per column.
    fn execute_solve(&self) -> Result<LinalgResult<'a, F>, IntegrationError>
    where
        F: scirs2_core::ndarray::ScalarOperand,
    {
        self.require_inputs(2, "Solve (A, b)")?;
        let (a, b) = (self.inputs[0], self.inputs[1]);
        Self::check_matrix(&a, "Solve", true)?;
        if let (Some(left), Some(right)) = (known_shape(&a), known_shape(&b)) {
            if right.first() != Some(&left[0]) {
                return Err(IntegrationError::TensorConversion(
                    "Dimension mismatch between A and b".to_string(),
                ));
            }
        }
        let x = crate::tensor_ops::solver_ops::solve(&a, &b);
        Ok(self.finish(x, Vec::new()))
    }

    fn execute_norm(&self) -> Result<LinalgResult<'a, F>, IntegrationError> {
        self.require_inputs(1, "Norm")?;
        let norm_type = self
            .parameters
            .get("ord")
            .and_then(|p| p.as_string())
            .unwrap_or("2".to_string());
        let norm = self.compute_norm(&self.inputs[0], &norm_type)?;
        Ok(self.finish(norm, Vec::new()))
    }

    /// The determinant in the shape `[1]`
    fn execute_det(&self) -> Result<LinalgResult<'a, F>, IntegrationError>
    where
        F: scirs2_core::ndarray::ScalarOperand,
    {
        let input = self.matrix_input("Determinant", true)?;
        let det = crate::tensor_ops::reshape(crate::tensor_ops::det(&input), &[1_isize]);
        Ok(self.finish(det, Vec::new()))
    }

    /// The trace in the shape `[1]`
    fn execute_trace(&self) -> Result<LinalgResult<'a, F>, IntegrationError> {
        let input = self.matrix_input("Trace", true)?;
        let trace = crate::tensor_ops::reshape(crate::tensor_ops::trace(input), &[1_isize]);
        Ok(self.finish(trace, Vec::new()))
    }

    fn execute_custom(&self, name: &str) -> Result<LinalgResult<'a, F>, IntegrationError> {
        Err(IntegrationError::ModuleCompatibility(format!(
            "There is no linear algebra operation with the name '{name}'; build it from the \
             functions in tensor_ops"
        )))
    }

    /// Norms are computed element-wise (entry-wise) over the flattened tensor,
    /// matching the documented vector-norm semantics of this integration helper:
    /// - `"1"`   -> sum of absolute values (L1)
    /// - `"2"`/`"fro"` -> Euclidean / Frobenius norm: sqrt(sum of squares)
    /// - `"inf"` -> maximum absolute value
    ///
    /// The scalar result is reshaped to the documented `[1]` shape.
    fn compute_norm(
        &self,
        input: &Tensor<'a, F>,
        norm_type: &str,
    ) -> Result<Tensor<'a, F>, IntegrationError> {
        let scalar = match norm_type {
            "1" => {
                let abs = crate::tensor_ops::arithmetic::abs(input);
                crate::tensor_ops::sum_all(abs)
            }
            "2" | "fro" => {
                let squared = crate::tensor_ops::arithmetic::square(input);
                let sum_sq = crate::tensor_ops::sum_all(squared);
                crate::tensor_ops::arithmetic::sqrt(sum_sq)
            }
            "inf" => {
                let abs = crate::tensor_ops::arithmetic::abs(input);
                // Reduce over all axes; the entry-wise inf-norm is the global max.
                let flat = crate::tensor_ops::reshape(abs, &[-1_isize]);
                crate::tensor_ops::reduce_max(flat, &[0_isize], false)
            }
            _ => {
                return Err(IntegrationError::ModuleCompatibility(format!(
                    "Unsupported norm _type: {norm_type}"
                )))
            }
        };

        Ok(crate::tensor_ops::reshape(scalar, &[1_isize]))
    }

    /// Number of elements of all inputs, without those of an unknown shape
    fn input_elements(&self) -> usize {
        self.inputs
            .iter()
            .filter_map(known_shape)
            .map(|shape| shape.iter().product::<usize>())
            .sum()
    }

    /// Leading terms of the operation counts for dense matrices (Golub and Van Loan, Matrix
    /// Computations). Zero if the shape of an input is not known before the evaluation.
    fn estimate_cost(&self) -> ComputationalCost {
        let shapes: Vec<Vec<usize>> = self.inputs.iter().filter_map(known_shape).collect();
        let memory_accesses = self.input_elements() as u64;
        let first = match shapes.first() {
            Some(first) if shapes.len() == self.inputs.len() => first,
            _ => {
                return ComputationalCost {
                    flops: 0,
                    memory_accesses,
                }
            }
        };
        let elements = first.iter().product::<usize>() as u64;
        let columns = first.last().map_or(1, |&x| x as u64);
        let rows = elements.checked_div(columns).unwrap_or(0);
        let (long, short) = (rows.max(columns), rows.min(columns));
        let cube = rows * rows * rows;
        let flops = match self.operation {
            LinalgOperation::MatMul => {
                let right = shapes
                    .get(1)
                    .and_then(|s| s.last())
                    .map_or(1, |&x| x as u64);
                2 * elements * right
            }
            LinalgOperation::SVD => 4 * long * short * short + 22 * short * short * short,
            LinalgOperation::QR => 2 * long * short * short - 2 * short * short * short / 3,
            LinalgOperation::LU | LinalgOperation::Det => 2 * cube / 3,
            LinalgOperation::Cholesky => cube / 3,
            LinalgOperation::Eigenvalue => 10 * cube,
            LinalgOperation::Inverse => 2 * cube,
            LinalgOperation::Solve => {
                let right = shapes
                    .get(1)
                    .filter(|s| s.len() > 1)
                    .and_then(|s| s.last())
                    .map_or(1, |&x| x as u64);
                2 * cube / 3 + 2 * rows * rows * right
            }
            LinalgOperation::Norm => 2 * elements,
            LinalgOperation::Trace => rows,
            LinalgOperation::Custom(_) => 0,
        };
        ComputationalCost {
            flops,
            memory_accesses,
        }
    }
}

/// The square matrix `U` or `Vᵀ` of the singular value decomposition of a matrix that need not be
/// square
struct FullSingularVectors {
    right: bool,
}

impl<F: Float> crate::op::Op<F> for FullSingularVectors {
    fn name(&self) -> &'static str {
        "FullSingularVectors"
    }

    fn compute(&self, ctx: &mut crate::op::ComputeContext<F>) -> Result<(), crate::op::OpError> {
        let input = ctx.input(0);
        let matrix = input
            .into_dimensionality::<scirs2_core::ndarray::Ix2>()
            .map_err(|_| crate::op::OpError::IncompatibleShape("SVD requires 2D matrix".into()))?;
        let (u, _, vt) =
            crate::tensor_ops::advanced_decompositions::compute_svd_jacobi(&matrix, true)?;
        ctx.append_output(if self.right { vt } else { u }.into_dyn());
        Ok(())
    }

    fn grad(&self, ctx: &mut crate::op::GradientContext<F>) {
        crate::tensor_ops::matrix_calculus::append_unsupported_grad(
            ctx,
            "SVD with full_matrices: the added vectors are not a function of the matrix and have \
             no gradient; leave full_matrices out"
                .into(),
        );
    }
}

/// Linear algebra operations supported by the integration
#[derive(Debug, Clone, PartialEq)]
pub enum LinalgOperation {
    MatMul,
    SVD,
    QR,
    LU,
    Cholesky,
    Eigenvalue,
    Inverse,
    Solve,
    Norm,
    Det,
    Trace,
    Custom(String),
}

impl LinalgOperation {
    /// Stability of the algorithm behind the operation for well conditioned input. The
    /// condition of a certain matrix is not examined.
    fn stability(&self) -> NumericalStability {
        match self {
            // Partial pivoting allows a growth of the elements, which is small in practice; an
            // eigenvalue of a matrix that is not normal can be far more sensitive than the matrix.
            LinalgOperation::LU
            | LinalgOperation::Det
            | LinalgOperation::Inverse
            | LinalgOperation::Solve
            | LinalgOperation::Eigenvalue => NumericalStability::ModeratelyStable,
            _ => NumericalStability::Stable,
        }
    }
}

/// Parameters for linear algebra operations
#[derive(Debug, Clone)]
pub enum LinalgParameter {
    Float(f64),
    Int(i64),
    Bool(bool),
    String(String),
    FloatArray(Vec<f64>),
}

impl LinalgParameter {
    /// Get as float
    pub fn as_float(&self) -> Option<f64> {
        match self {
            LinalgParameter::Float(val) => Some(*val),
            LinalgParameter::Int(val) => Some(*val as f64),
            _ => None,
        }
    }

    /// Get as string
    pub fn as_string(&self) -> Option<String> {
        match self {
            LinalgParameter::String(val) => Some(val.clone()),
            _ => None,
        }
    }
}

/// Gradient computation modes
#[derive(Debug, Clone, PartialEq)]
pub enum GradientMode {
    /// Forward-mode automatic differentiation
    Forward,
    /// Reverse-mode automatic differentiation
    Reverse,
    /// Mixed-mode (forward + reverse)
    Mixed,
    /// No gradient computation
    None,
}

/// Numerical stability configuration
#[derive(Debug, Clone)]
pub struct StabilityConfig {
    /// Use double precision for intermediate computations
    pub use_double_precision: bool,
    /// Apply iterative refinement
    pub iterative_refinement: bool,
    /// Pivot threshold for LU decomposition
    pub pivot_threshold: f64,
    /// Condition number threshold
    pub condition_threshold: f64,
}

impl Default for StabilityConfig {
    fn default() -> Self {
        Self {
            use_double_precision: false,
            iterative_refinement: false,
            pivot_threshold: 1e-3,
            condition_threshold: 1e12,
        }
    }
}

/// Result of linear algebra operation
#[derive(Debug, Clone)]
pub struct LinalgResult<'a, F: Float> {
    /// Primary output tensor
    pub primary_output: Tensor<'a, F>,
    /// Additional outputs (e.g., U, S, V for SVD)
    pub auxiliary_outputs: HashMap<String, Tensor<'a, F>>,
    /// Operation information
    pub operation_info: OperationInfo,
}

/// Information about the performed operation
#[derive(Debug, Clone)]
pub struct OperationInfo {
    /// Operation type
    pub operation: LinalgOperation,
    /// Computational cost
    pub computational_cost: ComputationalCost,
    /// Numerical stability assessment
    pub numerical_stability: NumericalStability,
    /// Memory usage in bytes
    pub memory_usage: usize,
}

/// Computational cost metrics
#[derive(Debug, Clone)]
pub struct ComputationalCost {
    /// Floating point operations
    pub flops: u64,
    /// Memory accesses
    pub memory_accesses: u64,
}

/// Numerical stability assessment
#[derive(Debug, Clone, PartialEq)]
pub enum NumericalStability {
    Stable,
    ModeratelyStable,
    Unstable,
    HighlyUnstable,
}

impl<'a, F: Float> LinalgResult<'a, F> {
    /// Convert result back to autograd tensor
    pub fn to_autograd_tensor(&self) -> Result<Tensor<'a, F>, IntegrationError> {
        Ok(self.primary_output)
    }
}

/// Implement SciRS2Integration for LinalgResult
impl<F: Float> SciRS2Integration for LinalgResult<'_, F> {
    fn module_name() -> &'static str {
        "scirs2-linalg"
    }

    fn module_version() -> &'static str {
        "0.1.0"
    }

    fn check_compatibility() -> Result<(), IntegrationError> {
        // Basic compatibility check
        Ok(())
    }
}

/// Utility functions for linear algebra integration
/// Create a matrix multiplication context
#[allow(dead_code)]
pub fn create_matmul_context<'a, F: Float>(
    a: Tensor<'a, F>,
    b: Tensor<'a, F>,
) -> LinalgContext<'a, F> {
    LinalgContext::new(LinalgOperation::MatMul)
        .add_input(a)
        .add_input(b)
        .gradient_mode(GradientMode::Reverse)
}

/// Create an SVD context
#[allow(dead_code)]
pub fn create_svd_context<F: Float>(input: Tensor<F>, full_matrices: bool) -> LinalgContext<F> {
    LinalgContext::new(LinalgOperation::SVD)
        .add_input(input)
        .add_parameter(
            "full_matrices".to_string(),
            LinalgParameter::Bool(full_matrices),
        )
        .gradient_mode(GradientMode::Reverse)
}

/// Create a solve context
#[allow(dead_code)]
pub fn create_solve_context<'a, F: Float>(
    a: Tensor<'a, F>,
    b: Tensor<'a, F>,
) -> LinalgContext<'a, F> {
    LinalgContext::new(LinalgOperation::Solve)
        .add_input(a)
        .add_input(b)
        .gradient_mode(GradientMode::Reverse)
}

/// Execute linear algebra operation with error handling
#[allow(dead_code)]
pub fn execute_linalg_operation<
    'a,
    F: Float + scirs2_core::ndarray::ScalarOperand + scirs2_core::numeric::FromPrimitive,
>(
    context: &LinalgContext<'a, F>,
) -> Result<LinalgResult<'a, F>, IntegrationError> {
    context.execute()
}

/// Convert LinalgResult to SciRS2Data
#[allow(dead_code)]
pub fn linalg_result_to_scirs2_data<'a, F: Float>(
    result: &LinalgResult<'a, F>,
) -> SciRS2Data<'a, F> {
    let mut data = SciRS2Data::new();

    // Add primary output
    data = data.add_tensor("primary_output".to_string(), result.primary_output);

    // Add auxiliary outputs
    for (name, tensor) in &result.auxiliary_outputs {
        data = data.add_tensor(name.clone(), *tensor);
    }

    // Add metadata
    data = data.add_metadata("module_name".to_string(), "scirs2-linalg".to_string());
    data = data.add_metadata(
        "operation".to_string(),
        format!("{:?}", result.operation_info.operation),
    );
    data = data.add_metadata(
        "flops".to_string(),
        result.operation_info.computational_cost.flops.to_string(),
    );
    data = data.add_metadata(
        "stability".to_string(),
        format!("{:?}", result.operation_info.numerical_stability),
    );

    data
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_linalg_context_creation() {
        let context = LinalgContext::<f32>::new(LinalgOperation::MatMul);
        assert_eq!(context.operation, LinalgOperation::MatMul);
        assert_eq!(context.grad_mode, GradientMode::Forward);
    }

    #[test]
    fn test_matmul_context() {
        crate::run(|g| {
            let a = Tensor::from_vec(vec![1.0f32, 2.0, 3.0, 4.0], vec![2, 2], g);
            let b = Tensor::from_vec(vec![5.0f32, 6.0, 7.0, 8.0], vec![2, 2], g);

            let context = create_matmul_context(a, b);
            assert_eq!(context.inputs.len(), 2);
            assert_eq!(context.operation, LinalgOperation::MatMul);
        });
    }

    #[test]
    fn test_svd_context() {
        crate::run(|g| {
            let input = Tensor::from_vec(vec![1.0f32, 2.0, 3.0, 4.0, 5.0, 6.0], vec![2, 3], g);

            let context = create_svd_context(input, true);
            assert_eq!(context.inputs.len(), 1);
            assert_eq!(context.operation, LinalgOperation::SVD);
            assert!(context.parameters.contains_key("full_matrices"));
        });
    }

    #[test]
    fn test_trace_computation() {
        crate::run(|g| {
            let input = Tensor::from_vec(vec![1.0f32, 2.0, 3.0, 4.0], vec![2, 2], g);
            let context = LinalgContext::new(LinalgOperation::Trace).add_input(input);

            let result = context.execute().expect("Operation failed");

            let evaluated = result.primary_output.eval(g).expect("trace must evaluate");
            assert_eq!(evaluated[scirs2_core::ndarray::IxDyn(&[0])], 5.0f32);
        });
    }

    #[test]
    fn test_norm_computation() {
        crate::run(|g| {
            let input = Tensor::from_vec(vec![3.0f32, 4.0], vec![2], g);
            let context = LinalgContext::new(LinalgOperation::Norm)
                .add_input(input)
                .add_parameter("ord".to_string(), LinalgParameter::String("2".to_string()));

            let result = context.execute().expect("Operation failed");

            // The norm must be the REAL value, computed via graph ops — not a
            // fabricated constant. ||[3,4]||_2 = sqrt(9 + 16) = 5.
            let evaluated = result
                .primary_output
                .eval(g)
                .expect("norm tensor must evaluate");
            assert!((evaluated[scirs2_core::ndarray::IxDyn(&[0])] - 5.0f32).abs() < 1e-5);
        });
    }

    #[test]
    fn test_norm_l1_l2_inf_are_real() {
        crate::run(|g| {
            // Use values that distinguish all three norms and do NOT match the
            // old fabricated fallbacks (7.0 / 5.0 / 4.0).
            let make = |ord: &str| {
                let input = Tensor::from_vec(vec![1.0f32, -2.0, 2.0], vec![3], g);
                LinalgContext::new(LinalgOperation::Norm)
                    .add_input(input)
                    .add_parameter("ord".to_string(), LinalgParameter::String(ord.to_string()))
                    .execute()
                    .expect("Operation failed")
                    .primary_output
                    .eval(g)
                    .expect("norm must evaluate")[scirs2_core::ndarray::IxDyn(&[0])]
            };

            // L1 = |1| + |-2| + |2| = 5
            assert!((make("1") - 5.0f32).abs() < 1e-5);
            // L2 = sqrt(1 + 4 + 4) = 3
            assert!((make("2") - 3.0f32).abs() < 1e-5);
            // inf = max(1, 2, 2) = 2
            assert!((make("inf") - 2.0f32).abs() < 1e-5);
        });
    }

    #[test]
    fn test_det_computation_is_real() {
        crate::run(|g| {
            // det([[1,2],[3,4]]) = 1*4 - 2*3 = -2. The old impl returned the
            // placeholder 1.0 for every matrix.
            let input = Tensor::from_vec(vec![1.0f32, 2.0, 3.0, 4.0], vec![2, 2], g);
            let context = LinalgContext::new(LinalgOperation::Det).add_input(input);

            let result = context.execute().expect("Operation failed");
            let evaluated = result
                .primary_output
                .eval(g)
                .expect("det tensor must evaluate");
            let value = evaluated[scirs2_core::ndarray::IxDyn(&[0])];
            assert!(
                (value - (-2.0f32)).abs() < 1e-4,
                "expected det -2, got {value}"
            );
        });
    }

    #[test]
    fn test_computational_cost() {
        crate::run(|g| {
            let a = Tensor::from_vec(vec![1.0f32; 100], vec![10, 10], g);
            let b = Tensor::from_vec(vec![1.0f32; 100], vec![10, 10], g);
            let cost = create_matmul_context(a, b).estimate_cost();
            assert_eq!(cost.flops, 2000); // 2 * 10 * 10 * 10
        });
    }

    #[test]
    fn test_linalg_parameter() {
        let float_param = LinalgParameter::Float(std::f64::consts::PI);
        assert_eq!(
            float_param.as_float().expect("Operation failed"),
            std::f64::consts::PI
        );

        let string_param = LinalgParameter::String("test".to_string());
        assert_eq!(string_param.as_string().expect("Operation failed"), "test");
    }

    #[test]
    fn test_scirs2_integration() {
        crate::run(|g| {
            let tensor = Tensor::from_vec(vec![1.0f32, 2.0], vec![2], g);
            let result = LinalgResult {
                primary_output: tensor,
                auxiliary_outputs: HashMap::new(),
                operation_info: OperationInfo {
                    operation: LinalgOperation::MatMul,
                    computational_cost: ComputationalCost {
                        flops: 1,
                        memory_accesses: tensor.data().len() as u64,
                    },
                    numerical_stability: NumericalStability::Stable,
                    memory_usage: tensor.data().len() * std::mem::size_of::<f32>(),
                },
            };

            assert_eq!(result.primary_output.data(), tensor.data());

            let reconstructed_tensor = result.to_autograd_tensor().expect("Operation failed");
            assert_eq!(reconstructed_tensor.data(), tensor.data());
        });
    }

    #[test]
    fn test_stability_config() {
        let config = StabilityConfig {
            use_double_precision: true,
            iterative_refinement: true,
            ..Default::default()
        };

        assert!(config.use_double_precision);
        assert!(config.iterative_refinement);
        assert_eq!(config.pivot_threshold, 1e-3);
    }
}
