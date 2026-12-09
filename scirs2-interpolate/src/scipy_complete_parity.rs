//! SciPy-compatible objects: `PPoly`, `BSpline`, `CubicSpline`
//!
//! This module provides the objects of `scipy.interpolate` whose names this crate re-uses,
//! with SciPy's semantics, verified against SciPy 1.17.0 by `tests/scipy_parity_*_reference.rs`:
//!
//! - [`PPoly`]: piecewise polynomials with SciPy's `c[k, m]` coefficient layout (highest power
//!   first), evaluation with derivatives, `derivative`, `antiderivative` (continuous, zero at
//!   the first breakpoint), `integrate`, `solve` / `roots`, `from_spline`, and the three
//!   extrapolation modes `True` / `False` / `'periodic'`.
//! - [`SciPyBSpline`]: a thin wrapper over [`crate::bspline::BSpline`] (derivative,
//!   antiderivative, integral and extrapolation are those of the wrapped spline).
//! - [`SciPyCubicSpline`]: `CubicSpline` with `bc_type` and `extrapolate` (the end cubics are
//!   continued outside the data range, NaN for `False`, wrapping for `'periodic'`), `integrate`
//!   over any range, `solve` with exact polynomial roots.
//! - [`SciPyCompatInterface`]: the registry of the signatures of these classes.
//!
//! Where the Rust signature differs from Python's on purpose (an `Option<bool>` instead of
//! `{bool, 'periodic', None}` with an `ExtrapolateMode` variant of every constructor, a `Result`
//! where SciPy raises, one-dimensional data only) the doc comment of the item says so.

use crate::bspline::{BSpline, ExtrapolateMode};
use crate::error::{InterpolateError, InterpolateResult};
use crate::spline::{CubicSpline, SplineBoundaryCondition};
use crate::traits::InterpolationFloat;
use scirs2_core::ndarray::{Array1, Array2, ArrayView1};
use std::collections::HashMap;
use std::fmt::Debug;
use std::marker::PhantomData;

mod ppoly;
pub use ppoly::PPoly;
use ppoly::{find_interval, integrate_pieces, solve_pieces, wrap_periodic, PieceRoots};

/// Complete SciPy compatibility wrapper for interpolation methods
pub struct SciPyCompatInterface<T: InterpolationFloat> {
    /// Internal state for method mapping
    method_registry: HashMap<String, SciPyMethod>,
    /// Parameter compatibility mappings
    parameter_mappings: HashMap<String, ParameterMapping>,
    /// API version compatibility
    scipy_version: String,
    /// Phantom data for type parameter
    _phantom: PhantomData<T>,
}

/// SciPy method descriptor
#[derive(Debug, Clone)]
pub struct SciPyMethod {
    /// Method name in SciPy
    pub scipy_name: String,
    /// SciRS2 equivalent
    pub scirs2_equivalent: String,
    /// Parameter mapping
    pub parameters: Vec<ParameterDescriptor>,
    /// Return type mapping
    pub return_type: String,
    /// Implementation status
    pub status: ImplementationStatus,
}

/// Parameter mapping between SciPy and SciRS2
#[derive(Debug, Clone)]
pub struct ParameterMapping {
    /// SciPy parameter name
    pub scipy_param: String,
    /// SciRS2 parameter name
    pub scirs2_param: String,
    /// Type conversion function
    pub conversion: ConversionType,
    /// Default value mapping
    pub default_value: Option<String>,
}

/// Parameter descriptor for SciPy compatibility
#[derive(Debug, Clone)]
pub struct ParameterDescriptor {
    /// Parameter name
    pub name: String,
    /// Parameter type
    pub param_type: String,
    /// Whether parameter is required
    pub required: bool,
    /// Default value
    pub default: Option<String>,
    /// Description
    pub description: String,
}

/// Implementation status tracking
#[derive(Debug, Clone, PartialEq)]
pub enum ImplementationStatus {
    /// Fully implemented and tested
    Complete,
    /// Partially implemented
    Partial,
    /// Not yet implemented
    Missing,
    /// Implemented but needs testing
    Testing,
    /// Deprecated in SciPy
    Deprecated,
}

/// Type conversion between SciPy and SciRS2
#[derive(Debug, Clone)]
pub enum ConversionType {
    /// Direct mapping
    Direct,
    /// Simple type conversion
    TypeCast,
    /// Complex conversion function
    Function(String),
    /// Enum mapping
    EnumMapping(HashMap<String, String>),
}

/// `scipy.interpolate.BSpline` for a one-dimensional coefficient array
///
/// A thin wrapper over [`crate::bspline::BSpline`]: SciPy's `extrapolate` argument is the
/// [`ExtrapolateMode`] of the wrapped spline (`True` = `Extrapolate`, `False` = `Nan`,
/// `'periodic'` = `Periodic`), the derivative, antiderivative and integral are the ones of
/// the wrapped spline (SciPy's `BSpline.derivative`, `antiderivative`, `integrate`).
#[derive(Clone)]
pub struct SciPyBSpline<
    T: InterpolationFloat + std::ops::MulAssign + std::ops::DivAssign + std::ops::RemAssign,
> {
    /// Internal BSpline implementation (carries the extrapolation mode)
    inner: BSpline<T>,
    /// Axis parameter (for multidimensional data; only 0 / -1 exist for 1-D coefficients)
    axis: i32,
}

/// `scipy.interpolate.CubicSpline` for a one-dimensional `y`
///
/// Ensures SciPy's semantics for `bc_type` and `extrapolate`: the spline continues the first /
/// last cubic piece outside the data range (`extrapolate=True`), gives NaN (`False`) or wraps
/// the argument (`'periodic'`, the default for `bc_type='periodic'`).
#[derive(Clone)]
pub struct SciPyCubicSpline<T: InterpolationFloat> {
    /// Internal cubic spline implementation
    inner: CubicSpline<T>,
    /// Boundary condition type
    bc_type: SciPyBoundaryCondition,
    /// Extrapolation mode (SciPy's `extrapolate`, resolved: `None` is `Periodic` for periodic
    /// boundary conditions and `Extrapolate` otherwise)
    extrapolate: ExtrapolateMode,
    /// Axis parameter
    axis: i32,
}

/// SciPy boundary condition types (the `bc_type` argument of `CubicSpline`)
#[derive(Debug, Clone)]
pub enum SciPyBoundaryCondition {
    /// Natural spline (second derivative = 0)
    Natural,
    /// Not-a-knot condition
    NotAKnot,
    /// Clamped spline with specified first derivatives `((1, left), (1, right))`
    /// (SciPy's string `'clamped'` is `Clamped(0.0, 0.0)`)
    Clamped(f64, f64),
    /// Specified second derivatives `((2, left), (2, right))`
    SecondDerivative(f64, f64),
    /// Periodic boundary conditions
    Periodic,
    /// A SciPy string alias: `"natural"`, `"not-a-knot"`, `"periodic"` or `"clamped"` (case
    /// and surrounding blanks ignored).  Anything else is rejected, as SciPy raises
    /// `ValueError` for an unknown `bc_type`.
    Custom(String),
}

/// Enhanced interpolation interface with complete SciPy compatibility
pub struct SciPyInterpolate;

impl<T: InterpolationFloat> Default for SciPyCompatInterface<T> {
    fn default() -> Self {
        Self::new()
    }
}

impl<T: InterpolationFloat> SciPyCompatInterface<T> {
    /// Create a new SciPy compatibility interface
    pub fn new() -> Self {
        let mut interface = Self {
            method_registry: HashMap::new(),
            parameter_mappings: HashMap::new(),
            scipy_version: "1.17.0".to_string(),
            _phantom: PhantomData,
        };

        interface.initialize_method_registry();
        interface.initialize_parameter_mappings();
        interface
    }

    /// Initialize the method registry with all SciPy methods
    fn initialize_method_registry(&mut self) {
        // CubicSpline methods
        self.register_method(SciPyMethod {
            scipy_name: "CubicSpline".to_string(),
            scirs2_equivalent: "CubicSpline".to_string(),
            parameters: vec![
                ParameterDescriptor {
                    name: "x".to_string(),
                    param_type: "array_like".to_string(),
                    required: true,
                    default: None,
                    description: "1-D array containing values of the independent variable"
                        .to_string(),
                },
                ParameterDescriptor {
                    name: "y".to_string(),
                    param_type: "array_like".to_string(),
                    required: true,
                    default: None,
                    description: "Array containing values of the dependent variable".to_string(),
                },
                ParameterDescriptor {
                    name: "axis".to_string(),
                    param_type: "int".to_string(),
                    required: false,
                    default: Some("0".to_string()),
                    description: "Axis along which y is varying".to_string(),
                },
                ParameterDescriptor {
                    name: "bc_type".to_string(),
                    param_type: "string or 2-tuple".to_string(),
                    required: false,
                    default: Some("not-a-knot".to_string()),
                    description: "Boundary condition type".to_string(),
                },
                ParameterDescriptor {
                    name: "extrapolate".to_string(),
                    param_type: "{bool, 'periodic', None}".to_string(),
                    required: false,
                    default: Some("None".to_string()),
                    description:
                        "Whether to extrapolate beyond the data range; None means 'periodic' \
                         for bc_type='periodic' and True otherwise"
                            .to_string(),
                },
            ],
            return_type: "CubicSpline".to_string(),
            status: ImplementationStatus::Complete,
        });

        // PPoly methods
        self.register_method(SciPyMethod {
            scipy_name: "PPoly".to_string(),
            scirs2_equivalent: "PPoly".to_string(),
            parameters: vec![
                ParameterDescriptor {
                    name: "c".to_string(),
                    param_type: "ndarray".to_string(),
                    required: true,
                    default: None,
                    description: "Polynomial coefficients".to_string(),
                },
                ParameterDescriptor {
                    name: "x".to_string(),
                    param_type: "ndarray".to_string(),
                    required: true,
                    default: None,
                    description: "Breakpoints".to_string(),
                },
                ParameterDescriptor {
                    name: "extrapolate".to_string(),
                    param_type: "{bool, 'periodic'}".to_string(),
                    required: false,
                    default: Some("None".to_string()),
                    description: "Whether to extrapolate (None means True)".to_string(),
                },
                ParameterDescriptor {
                    name: "axis".to_string(),
                    param_type: "int".to_string(),
                    required: false,
                    default: Some("0".to_string()),
                    description: "Interpolation axis".to_string(),
                },
            ],
            return_type: "PPoly".to_string(),
            status: ImplementationStatus::Complete,
        });

        // BSpline methods
        self.register_method(SciPyMethod {
            scipy_name: "BSpline".to_string(),
            scirs2_equivalent: "BSpline".to_string(),
            parameters: vec![
                ParameterDescriptor {
                    name: "t".to_string(),
                    param_type: "ndarray".to_string(),
                    required: true,
                    default: None,
                    description: "Knot vector".to_string(),
                },
                ParameterDescriptor {
                    name: "c".to_string(),
                    param_type: "ndarray".to_string(),
                    required: true,
                    default: None,
                    description: "Spline coefficients".to_string(),
                },
                ParameterDescriptor {
                    name: "k".to_string(),
                    param_type: "int".to_string(),
                    required: true,
                    default: None,
                    description: "B-spline degree".to_string(),
                },
                ParameterDescriptor {
                    name: "extrapolate".to_string(),
                    param_type: "bool".to_string(),
                    required: false,
                    default: Some("True".to_string()),
                    description: "Whether to extrapolate".to_string(),
                },
                ParameterDescriptor {
                    name: "axis".to_string(),
                    param_type: "int".to_string(),
                    required: false,
                    default: Some("0".to_string()),
                    description: "Interpolation axis".to_string(),
                },
            ],
            return_type: "BSpline".to_string(),
            status: ImplementationStatus::Complete,
        });
    }

    /// Initialize parameter mappings between SciPy and SciRS2
    fn initialize_parameter_mappings(&mut self) {
        // Boundary condition mappings
        let mut bc_mapping = HashMap::new();
        bc_mapping.insert("natural".to_string(), "Natural".to_string());
        bc_mapping.insert("not-a-knot".to_string(), "NotAKnot".to_string());
        bc_mapping.insert("clamped".to_string(), "Clamped".to_string());
        bc_mapping.insert("periodic".to_string(), "Periodic".to_string());

        self.parameter_mappings.insert(
            "bc_type".to_string(),
            ParameterMapping {
                scipy_param: "bc_type".to_string(),
                scirs2_param: "boundary_condition".to_string(),
                conversion: ConversionType::EnumMapping(bc_mapping),
                default_value: Some("not-a-knot".to_string()),
            },
        );

        // Extrapolation mode mappings
        let mut extrap_mapping = HashMap::new();
        extrap_mapping.insert("True".to_string(), "Extrapolate".to_string());
        extrap_mapping.insert("False".to_string(), "Nan".to_string());
        extrap_mapping.insert("periodic".to_string(), "Periodic".to_string());

        self.parameter_mappings.insert(
            "extrapolate".to_string(),
            ParameterMapping {
                scipy_param: "extrapolate".to_string(),
                scirs2_param: "extrapolate_mode".to_string(),
                conversion: ConversionType::EnumMapping(extrap_mapping),
                default_value: Some("True".to_string()),
            },
        );
    }

    /// Register a SciPy method
    fn register_method(&mut self, method: SciPyMethod) {
        self.method_registry
            .insert(method.scipy_name.clone(), method);
    }

    /// Get SciPy method compatibility information
    pub fn get_method_info(&self, methodname: &str) -> Option<&SciPyMethod> {
        self.method_registry.get(methodname)
    }

    /// Validate SciPy API compatibility
    pub fn validate_compatibility(&self) -> InterpolateResult<CompatibilityReport> {
        let total_methods = self.method_registry.len();
        let complete_methods = self
            .method_registry
            .values()
            .filter(|m| m.status == ImplementationStatus::Complete)
            .count();

        let partial_methods = self
            .method_registry
            .values()
            .filter(|m| m.status == ImplementationStatus::Partial)
            .count();

        let missing_methods = self
            .method_registry
            .values()
            .filter(|m| m.status == ImplementationStatus::Missing)
            .count();

        Ok(CompatibilityReport {
            total_methods,
            complete_methods,
            partial_methods,
            missing_methods,
            completion_percentage: (complete_methods as f64 / total_methods as f64) * 100.0,
            scipy_version: self.scipy_version.clone(),
        })
    }
}

impl<T: InterpolationFloat> SciPyBSpline<T> {
    /// Create a new SciPy-compatible BSpline (`BSpline(t, c, k, extrapolate, axis)`):
    /// `extrapolate = None / Some(true)` continues the end pieces, `Some(false)` gives NaN
    /// outside the base interval `[t[k], t[n]]`.
    pub fn new(
        knots: &ArrayView1<T>,
        coefficients: &ArrayView1<T>,
        degree: usize,
        extrapolate: Option<bool>,
        axis: Option<i32>,
    ) -> InterpolateResult<Self> {
        let mode = if extrapolate.unwrap_or(true) {
            ExtrapolateMode::Extrapolate
        } else {
            ExtrapolateMode::Nan
        };
        Self::with_extrapolate_mode(knots, coefficients, degree, mode, axis)
    }

    /// Like [`new`](Self::new) with every mode of SciPy's `extrapolate` (`True`, `False`,
    /// `'periodic'` = [`ExtrapolateMode::Extrapolate`], `Nan`, `Periodic`).
    pub fn with_extrapolate_mode(
        knots: &ArrayView1<T>,
        coefficients: &ArrayView1<T>,
        degree: usize,
        mode: ExtrapolateMode,
        axis: Option<i32>,
    ) -> InterpolateResult<Self> {
        let axis = axis.unwrap_or(0);
        if axis != 0 && axis != -1 {
            return Err(InterpolateError::invalid_input(format!(
                "axis {axis} is out of bounds for a one-dimensional coefficient array"
            )));
        }
        let inner = BSpline::new(knots, coefficients, degree, mode)?;
        Ok(Self { inner, axis })
    }

    /// The wrapped B-spline.
    pub fn inner(&self) -> &BSpline<T> {
        &self.inner
    }

    /// The extrapolation mode (SciPy's `extrapolate`).
    pub fn extrapolate_mode(&self) -> ExtrapolateMode {
        self.inner.extrapolate_mode()
    }

    /// The B-spline with another extrapolation mode.
    fn with_mode(&self, mode: ExtrapolateMode) -> InterpolateResult<BSpline<T>> {
        BSpline::new(
            &self.inner.knot_vector().view(),
            &self.inner.coefficients().view(),
            self.inner.degree(),
            mode,
        )
    }

    /// Evaluate the B-spline (SciPy `__call__` interface): NaN outside the base interval for
    /// `extrapolate=False`.
    pub fn __call__(&self, x: &ArrayView1<T>) -> InterpolateResult<Array1<T>> {
        self.inner.evaluate_array(x)
    }

    /// SciPy's `b(x, nu, extrapolate)`: the `nu`-th derivative at the points `x` with the
    /// extrapolation mode `extrapolate` (`None`: that of this spline).
    ///
    /// Each value is [`BSpline::derivative`] at the point: only the coefficients of the
    /// derivative spline that are non-zero there are formed (with an extended exponent), so a
    /// coefficient that overflows on another knot interval does not turn a representable
    /// derivative into an error; `InterpolateError::Overflow` only where the derivative at the
    /// point is not representable.  ([`SciPyBSpline::derivative`], which returns the whole
    /// derivative spline, does fail when one of its coefficients is not representable.)
    pub fn call_nu(
        &self,
        x: &ArrayView1<T>,
        nu: usize,
        extrapolate: Option<ExtrapolateMode>,
    ) -> InterpolateResult<Array1<T>> {
        let base = match extrapolate {
            Some(mode) => self.with_mode(mode)?,
            None => self.inner.clone(),
        };
        let mut out = Array1::<T>::zeros(x.len());
        for (slot, &xi) in out.iter_mut().zip(x.iter()) {
            *slot = base.derivative(xi, nu)?;
        }
        Ok(out)
    }

    /// Compute the nu-th derivative of this B-spline (SciPy `BSpline.derivative(nu)`).
    ///
    /// Returns a new `SciPyBSpline` of degree `k - nu` on the knots `t[nu .. len - nu]`,
    /// see [`BSpline::derivative_bspline`] (coefficients `k (c[i+1] - c[i]) / (t[i+k+1] -
    /// t[i+1])`, zero where the knots coincide exactly).  SciPy raises `ValueError` for
    /// `nu > k`; here the result is the mathematical zero spline of degree 0.
    pub fn derivative(&self, nu: usize) -> InterpolateResult<SciPyBSpline<T>> {
        Ok(Self {
            inner: self.inner.derivative_bspline(nu)?,
            axis: self.axis,
        })
    }

    /// Compute antiderivative (SciPy `BSpline.antiderivative(nu)`): the spline of degree
    /// `k + nu` that vanishes at `t[0]`; a periodic spline gives an `extrapolate=False` one.
    pub fn antiderivative(&self, nu: usize) -> InterpolateResult<SciPyBSpline<T>> {
        Ok(Self {
            inner: self.inner.antiderivative(nu)?,
            axis: self.axis,
        })
    }

    /// Integrate over given bounds (SciPy `BSpline.integrate(a, b)`) with the extrapolation
    /// mode of this spline.
    pub fn integrate(&self, a: T, b: T) -> InterpolateResult<T> {
        self.inner.integrate(a, b)
    }

    /// SciPy's `BSpline.integrate(a, b, extrapolate)`.
    pub fn integrate_with(
        &self,
        a: T,
        b: T,
        extrapolate: Option<ExtrapolateMode>,
    ) -> InterpolateResult<T> {
        match extrapolate {
            Some(mode) => self.with_mode(mode)?.integrate(a, b),
            None => self.inner.integrate(a, b),
        }
    }

    /// The piecewise polynomial of this spline (`PPoly.from_spline`).
    pub fn to_ppoly(&self) -> InterpolateResult<PPoly<T>> {
        PPoly::from_spline(&self.inner)
    }
}

/// Eight machine epsilons: the relative size below which a Hermite coefficient is rounding
/// noise.
fn convert_noise<T: InterpolationFloat>() -> T {
    T::epsilon() * (T::one() + T::one()).powi(3)
}

/// The piece of `spline` containing `x` and the offset of `x` from its left knot.
fn cubic_piece_at<T: InterpolationFloat>(spline: &CubicSpline<T>, x: T) -> (usize, T) {
    let idx = find_interval(spline.x(), x);
    (idx, x - spline.x()[idx])
}

impl<T: InterpolationFloat> SciPyCubicSpline<T> {
    /// Create a new SciPy-compatible CubicSpline (`CubicSpline(x, y, axis, bc_type,
    /// extrapolate)`): `extrapolate = None` is `'periodic'` for periodic boundary conditions
    /// and `True` otherwise, `Some(true)` continues the end cubics, `Some(false)` gives NaN
    /// outside `[x[0], x[n-1]]`.  [`with_extrapolate_mode`](Self::with_extrapolate_mode)
    /// offers the three SciPy modes explicitly.
    pub fn new(
        x: &ArrayView1<T>,
        y: &ArrayView1<T>,
        axis: Option<i32>,
        bc_type: Option<SciPyBoundaryCondition>,
        extrapolate: Option<bool>,
    ) -> InterpolateResult<Self> {
        let mode = extrapolate.map(|e| {
            if e {
                ExtrapolateMode::Extrapolate
            } else {
                ExtrapolateMode::Nan
            }
        });
        Self::with_extrapolate_mode(x, y, axis, bc_type, mode)
    }

    /// Like [`new`](Self::new) with SciPy's `extrapolate` as an [`ExtrapolateMode`]
    /// (`Extrapolate` = `True`, `Nan` = `False`, `Periodic` = `'periodic'`; `None` = SciPy's
    /// default).
    pub fn with_extrapolate_mode(
        x: &ArrayView1<T>,
        y: &ArrayView1<T>,
        axis: Option<i32>,
        bc_type: Option<SciPyBoundaryCondition>,
        extrapolate: Option<ExtrapolateMode>,
    ) -> InterpolateResult<Self> {
        let axis = axis.unwrap_or(0);
        if axis != 0 && axis != -1 {
            return Err(InterpolateError::invalid_input(format!(
                "axis {axis} is out of bounds for a one-dimensional y"
            )));
        }
        let bc = bc_type.unwrap_or(SciPyBoundaryCondition::NotAKnot);
        let convert = |v: f64, what: &str| {
            T::from_f64(v).ok_or_else(|| {
                InterpolateError::ComputationError(format!("Invalid {what} boundary value"))
            })
        };

        let boundary = match &bc {
            SciPyBoundaryCondition::Natural => SplineBoundaryCondition::Natural,
            SciPyBoundaryCondition::NotAKnot => SplineBoundaryCondition::NotAKnot,
            SciPyBoundaryCondition::Clamped(left, right) => {
                SplineBoundaryCondition::Clamped(convert(*left, "left")?, convert(*right, "right")?)
            }
            SciPyBoundaryCondition::SecondDerivative(left, right) => {
                SplineBoundaryCondition::SecondDerivative(
                    convert(*left, "left")?,
                    convert(*right, "right")?,
                )
            }
            SciPyBoundaryCondition::Periodic => SplineBoundaryCondition::Periodic,
            SciPyBoundaryCondition::Custom(desc) => match desc.trim().to_lowercase().as_str() {
                "natural" => SplineBoundaryCondition::Natural,
                "not-a-knot" => SplineBoundaryCondition::NotAKnot,
                "periodic" => SplineBoundaryCondition::Periodic,
                "clamped" => SplineBoundaryCondition::Clamped(T::zero(), T::zero()),
                other => {
                    return Err(InterpolateError::invalid_input(format!(
                        "Unknown boundary condition '{other}': use 'natural', 'not-a-knot', \
                         'periodic' or 'clamped'"
                    )));
                }
            },
        };
        let periodic = matches!(boundary, SplineBoundaryCondition::Periodic);
        let inner = CubicSpline::with_boundary_condition(x, y, boundary)?;
        let extrapolate = extrapolate.unwrap_or(if periodic {
            ExtrapolateMode::Periodic
        } else {
            ExtrapolateMode::Extrapolate
        });
        Ok(Self {
            inner,
            bc_type: bc,
            extrapolate,
            axis,
        })
    }

    /// The extrapolation mode in force.
    pub fn extrapolate_mode(&self) -> ExtrapolateMode {
        self.extrapolate
    }

    /// The boundary condition the spline was built with.
    pub fn boundary_condition(&self) -> &SciPyBoundaryCondition {
        &self.bc_type
    }

    /// The axis (always 0 / -1 for a one-dimensional `y`).
    pub fn axis(&self) -> i32 {
        self.axis
    }

    /// Value or `nu`-th derivative at one point with extrapolation mode `mode`.
    fn eval_with(&self, x: T, nu: usize, mode: ExtrapolateMode) -> InterpolateResult<T> {
        if x.is_nan() {
            return Ok(T::nan());
        }
        let knots = self.inner.x();
        let (x0, xn) = (knots[0], knots[knots.len() - 1]);
        let outside = x < x0 || x > xn;
        let x_eval = match mode {
            ExtrapolateMode::Periodic => wrap_periodic(knots, x),
            ExtrapolateMode::Extrapolate => x,
            ExtrapolateMode::Nan => {
                if outside {
                    return Ok(T::nan());
                }
                x
            }
            ExtrapolateMode::Error => {
                if outside {
                    return Err(InterpolateError::OutOfBounds(format!(
                        "x = {x:?} is outside the interpolation range [{x0:?}, {xn:?}]"
                    )));
                }
                x
            }
        };
        if nu > 3 {
            return Ok(T::zero());
        }
        let (idx, dx) = cubic_piece_at(&self.inner, x_eval);
        let piece = self.inner.hermite_piece(idx);
        let value = if nu == 0 {
            piece.value(dx)
        } else {
            piece.derivative(dx, nu)
        };
        if value.is_finite() || !x_eval.is_finite() {
            Ok(value)
        } else {
            Err(InterpolateError::overflow(
                "spline value is not representable in the floating-point type",
            ))
        }
    }

    /// Evaluate the cubic spline (SciPy `__call__(x, nu, extrapolate)` interface): the
    /// `nu`-th derivative (any order, zero above 3), with `extrapolate = Some(true)` /
    /// `Some(false)` overriding the mode of the spline (`None`: keep it).
    pub fn __call__(
        &self,
        x: &ArrayView1<T>,
        nu: Option<usize>,
        extrapolate: Option<bool>,
    ) -> InterpolateResult<Array1<T>> {
        let mode = extrapolate.map(|e| {
            if e {
                ExtrapolateMode::Extrapolate
            } else {
                ExtrapolateMode::Nan
            }
        });
        self.call_with_mode(x, nu.unwrap_or(0), mode)
    }

    /// SciPy's `cs(x, nu, extrapolate)` with the extrapolation mode as an [`ExtrapolateMode`]
    /// (`None`: the mode of the spline).
    pub fn call_with_mode(
        &self,
        x: &ArrayView1<T>,
        nu: usize,
        extrapolate: Option<ExtrapolateMode>,
    ) -> InterpolateResult<Array1<T>> {
        let mode = extrapolate.unwrap_or(self.extrapolate);
        let mut result = Array1::zeros(x.len());
        for (i, &xi) in x.iter().enumerate() {
            result[i] = self.eval_with(xi, nu, mode)?;
        }
        Ok(result)
    }

    /// Compute the `nu`-th derivative (SciPy `CubicSpline.derivative(nu)`, default 1)
    /// as a piecewise polynomial of degree `3 - nu`.
    ///
    /// The derivative of a cubic spline is a quadratic (`nu = 1`), linear (`nu = 2`) or
    /// constant (`nu = 3`) piecewise polynomial, which a [`SciPyCubicSpline`] cannot
    /// represent, hence the [`PiecewisePolynomial`](crate::spline_calculus::PiecewisePolynomial)
    /// return type.  For `nu >= 4` the result is the zero polynomial and `nu = 0` is the
    /// spline itself, exactly as in SciPy.
    pub fn derivative_piecewise(
        &self,
        nu: Option<usize>,
    ) -> InterpolateResult<crate::spline_calculus::PiecewisePolynomial<T>> {
        crate::spline_calculus::spline_derivative(&self.inner, nu.unwrap_or(1))
    }

    /// Compute derivative (SciPy interface), as a cubic spline.
    ///
    /// Only `nu = 0` (the spline itself) is representable as a [`SciPyCubicSpline`]; the
    /// derivatives of a cubic are quadratic, linear or constant piecewise polynomials.
    /// Every other `nu` (including the default `None`, which means 1) therefore returns
    /// an error instead of a wrong object (this method used to return a clone of the
    /// spline for any `nu`).  Use [`derivative_piecewise`](Self::derivative_piecewise)
    /// for the exact derivative.
    pub fn derivative(&self, nu: Option<usize>) -> InterpolateResult<SciPyCubicSpline<T>> {
        let order = nu.unwrap_or(1);
        if order == 0 {
            return Ok(self.clone());
        }
        Err(InterpolateError::InvalidOperation(format!(
            "the order-{order} derivative of a cubic spline is a piecewise polynomial of \
             degree {}, not a cubic spline; use derivative_piecewise()",
            3usize.saturating_sub(order)
        )))
    }

    /// Compute antiderivative (SciPy interface)
    ///
    /// Returns the `nu`-th antiderivative (default 1) as a piecewise polynomial of
    /// degree `3 + nu`, zero at `x[0]` (like SciPy's `PPoly` result); `nu = 0` returns
    /// the spline itself as a piecewise cubic.  A cubic spline
    /// cannot represent it, hence the [`PiecewisePolynomial`](crate::spline_calculus::PiecewisePolynomial) return type.
    pub fn antiderivative(
        &self,
        nu: Option<usize>,
    ) -> InterpolateResult<crate::spline_calculus::PiecewisePolynomial<T>> {
        let order = nu.unwrap_or(1);
        if order == 0 {
            // SciPy: `antiderivative(0)` is the spline itself.
            return crate::spline_calculus::spline_derivative(&self.inner, 0);
        }
        let mut result = crate::spline_calculus::spline_antiderivative(&self.inner)?;
        for _ in 1..order {
            result = result.antiderivative()?;
        }
        Ok(result)
    }

    /// Integrate over given bounds (SciPy `CubicSpline.integrate(a, b)`) with the
    /// extrapolation mode of the spline: outside `[x[0], x[n-1]]` the end cubics are continued
    /// (`extrapolate=True`), the periodic continuation is integrated (`'periodic'`) or the
    /// result is NaN (`False`).
    pub fn integrate(&self, a: T, b: T) -> InterpolateResult<T> {
        self.integrate_with(a, b, None)
    }

    /// SciPy's `CubicSpline.integrate(a, b, extrapolate)` (`None`: the mode of the spline).
    pub fn integrate_with(
        &self,
        a: T,
        b: T,
        extrapolate: Option<ExtrapolateMode>,
    ) -> InterpolateResult<T> {
        let mode = extrapolate.unwrap_or(self.extrapolate);
        integrate_pieces(self.inner.x(), mode, a, b, &|i, dx| {
            Ok(self.inner.hermite_piece(i).primitive(dx))
        })
    }

    /// Solve for x values where the spline equals `y` (SciPy `CubicSpline.solve(y,
    /// discontinuity, extrapolate)`, inherited from `PPoly`).
    ///
    /// The real roots of every cubic piece are found exactly (see
    /// [`PPoly::solve`], which this reproduces, including the report of an identically
    /// constant piece as its start point followed by NaN).  A spline is continuous, so
    /// `discontinuity` has no effect.  `extrapolate = None` takes the mode of the spline
    /// (`Extrapolate` extends the first and last cubic to all real roots; `Nan` and
    /// `Periodic` restrict the roots to `[x[0], x[n-1]]`).
    pub fn solve(
        &self,
        y: T,
        _discontinuity: Option<bool>,
        extrapolate: Option<bool>,
    ) -> InterpolateResult<Vec<T>> {
        let extrapolate = extrapolate.unwrap_or(self.extrapolate == ExtrapolateMode::Extrapolate);
        let piece = |i: usize| -> InterpolateResult<PieceRoots<T>> {
            let [y0, hs0, q2, q3] = self.inner.hermite_piece(i).scaled_coefficients();
            let mut scaled = vec![y0 - y, hs0, q2, q3];
            // Hermite coefficients that do not exceed the rounding noise of the piece (a
            // straight line, e.g. two data points, comes out with `q2`, `q3` of the order of
            // eps * |slope|) are zero: otherwise a continued end piece has a spurious
            // far-away root.
            let noise = convert_noise::<T>() * (hs0.abs() + q2.abs() + q3.abs());
            if q3.abs() <= noise {
                scaled[3] = T::zero();
                if q2.abs() <= noise {
                    scaled[2] = T::zero();
                }
            }
            let identically_zero = scaled.iter().all(|&v| v == T::zero());
            Ok(PieceRoots {
                scaled,
                identically_zero,
            })
        };
        solve_pieces(self.inner.x(), extrapolate, &piece, None)
    }
}

/// SciPy compatibility report
#[derive(Debug, Clone)]
pub struct CompatibilityReport {
    /// Total number of SciPy methods
    pub total_methods: usize,
    /// Number of completely implemented methods
    pub complete_methods: usize,
    /// Number of partially implemented methods
    pub partial_methods: usize,
    /// Number of missing methods
    pub missing_methods: usize,
    /// Completion percentage
    pub completion_percentage: f64,
    /// Target SciPy version
    pub scipy_version: String,
}

impl CompatibilityReport {
    /// Print a detailed compatibility report
    pub fn print_report(&self) {
        println!("\n{}", "=".repeat(60));
        println!("           SciPy Compatibility Report");
        println!("{}", "=".repeat(60));
        println!();
        println!("Target SciPy Version: {}", self.scipy_version);
        println!("Total Methods: {}", self.total_methods);
        println!(
            "Complete: {} ({:.1}%)",
            self.complete_methods,
            (self.complete_methods as f64 / self.total_methods as f64) * 100.0
        );
        println!(
            "Partial: {} ({:.1}%)",
            self.partial_methods,
            (self.partial_methods as f64 / self.total_methods as f64) * 100.0
        );
        println!(
            "Missing: {} ({:.1}%)",
            self.missing_methods,
            (self.missing_methods as f64 / self.total_methods as f64) * 100.0
        );
        println!();
        println!("Overall Completion: {:.1}%", self.completion_percentage);

        if self.completion_percentage >= 95.0 {
            println!("✅ Excellent SciPy compatibility!");
        } else if self.completion_percentage >= 85.0 {
            println!("✅ Good SciPy compatibility");
        } else if self.completion_percentage >= 70.0 {
            println!("⚠️  Moderate SciPy compatibility");
        } else {
            println!("❌ Limited SciPy compatibility");
        }

        println!("{}", "=".repeat(60));
    }
}

/// Top-level SciPy compatibility interface
#[allow(non_snake_case)]
impl SciPyInterpolate {
    /// Create a SciPy-compatible CubicSpline
    pub fn CubicSpline<T: InterpolationFloat>(
        x: &ArrayView1<T>,
        y: &ArrayView1<T>,
        axis: Option<i32>,
        bc_type: Option<&str>,
        extrapolate: Option<bool>,
    ) -> InterpolateResult<SciPyCubicSpline<T>> {
        let bc = match bc_type {
            Some("natural") => SciPyBoundaryCondition::Natural,
            Some("not-a-knot") => SciPyBoundaryCondition::NotAKnot,
            // SciPy: bc_type='clamped' is zero first derivatives at both ends
            Some("clamped") => SciPyBoundaryCondition::Clamped(0.0, 0.0),
            Some("periodic") => SciPyBoundaryCondition::Periodic,
            Some(other) => {
                return Err(InterpolateError::invalid_input(format!(
                    "Unsupported boundary condition: {}",
                    other
                )));
            }
            None => SciPyBoundaryCondition::NotAKnot,
        };

        SciPyCubicSpline::new(x, y, axis, Some(bc), extrapolate)
    }

    /// Create a SciPy-compatible BSpline
    pub fn BSpline<T: InterpolationFloat>(
        t: &ArrayView1<T>,
        c: &ArrayView1<T>,
        k: usize,
        extrapolate: Option<bool>,
        axis: Option<i32>,
    ) -> InterpolateResult<SciPyBSpline<T>> {
        SciPyBSpline::new(t, c, k, extrapolate, axis)
    }

    /// Create a SciPy-compatible PPoly
    pub fn PPoly<T: InterpolationFloat>(
        c: Array2<T>,
        x: Array1<T>,
        extrapolate: Option<bool>,
        _axis: Option<i32>,
    ) -> InterpolateResult<PPoly<T>> {
        // SciPy: extrapolate=True continues the end polynomials, False gives NaN
        let mode = if extrapolate.unwrap_or(true) {
            ExtrapolateMode::Extrapolate
        } else {
            ExtrapolateMode::Nan
        };

        PPoly::with_extrapolate(c, x, mode)
    }

    /// Generate a comprehensive compatibility report
    pub fn compatibility_report<T: InterpolationFloat>() -> InterpolateResult<CompatibilityReport> {
        let interface = SciPyCompatInterface::<T>::new();
        interface.validate_compatibility()
    }
}

/// Convenience functions for SciPy parity validation
#[allow(dead_code)]
pub fn validate_scipy_parity<T: InterpolationFloat>() -> InterpolateResult<CompatibilityReport> {
    SciPyInterpolate::compatibility_report::<T>()
}

/// Create a complete SciPy compatibility interface
#[allow(dead_code)]
pub fn create_scipy_interface<T: InterpolationFloat>() -> SciPyCompatInterface<T> {
    SciPyCompatInterface::new()
}

#[cfg(test)]
mod tests {
    use super::*;
    use approx::assert_relative_eq;
    use scirs2_core::ndarray::array;

    #[test]
    fn test_scipy_cubic_spline_compatibility() {
        let x = array![0.0, 1.0, 2.0, 3.0, 4.0];
        let y = array![0.0, 1.0, 4.0, 9.0, 16.0];

        let spline = SciPyInterpolate::CubicSpline(
            &x.view(),
            &y.view(),
            None,
            Some("not-a-knot"),
            Some(true),
        )
        .expect("Operation failed");

        let test_points = array![0.5, 1.5, 2.5, 3.5];
        let result = spline
            .__call__(&test_points.view(), Some(0), Some(true))
            .expect("Operation failed");

        assert_eq!(result.len(), 4);
        for &val in result.iter() {
            assert!((val as f64).is_finite());
        }
    }

    #[test]
    fn test_ppoly_implementation() {
        // Create a simple piecewise polynomial: x^2 on [0,1], (x-1)^2 + 1 on [1,2]
        // Coefficients in SciPy's layout c[k, m], highest power first, one column per interval:
        // x^2 on [0,1] around x0=0 is column 0 = [1.0, 0.0, 0.0] (x^2, x, 1)
        // (x-1)^2+1 on [1,2] around x0=1 is column 1 = [1.0, 0.0, 1.0]
        // (the former version of this test listed the coefficients in ascending order, which
        // is not the layout of scipy.interpolate.PPoly)
        let coeffs = array![[1.0, 1.0], [0.0, 0.0], [0.0, 1.0]]; // [x^2, x, 1] coefficients
        let breakpoints = array![0.0, 1.0, 2.0];

        let ppoly = PPoly::new(coeffs, breakpoints, None).expect("Operation failed");

        let test_points = array![0.5, 1.5];
        let result = ppoly
            .__call__(&test_points.view())
            .expect("Operation failed");

        assert_relative_eq!(result[0], 0.25, epsilon = 1e-10); // 0.5^2 = 0.25
        assert_relative_eq!(result[1], 1.25, epsilon = 1e-10); // (1.5-1)^2 + 1 = 1.25
    }

    #[test]
    fn test_compatibility_report() {
        let report = validate_scipy_parity::<f64>().expect("Operation failed");

        assert!(report.total_methods > 0);
        assert!(report.completion_percentage >= 0.0);
        assert!(report.completion_percentage <= 100.0);
        assert_eq!(report.scipy_version, "1.17.0");

        report.print_report();
    }

    // -----------------------------------------------------------------------
    // SciPyBSpline::derivative tests
    // -----------------------------------------------------------------------

    /// Helper: build a SciPyBSpline directly (using the SciPyInterpolate factory).
    fn make_scipy_bspline(t: Vec<f64>, c: Vec<f64>, k: usize) -> SciPyBSpline<f64> {
        let t_arr = scirs2_core::ndarray::Array1::from(t);
        let c_arr = scirs2_core::ndarray::Array1::from(c);
        SciPyBSpline::new(&t_arr.view(), &c_arr.view(), k, Some(true), Some(0))
            .expect("Failed to create SciPyBSpline")
    }

    /// nu = 0 must return an identical spline (identity).
    #[test]
    fn test_bspline_derivative_nu0_identity() {
        // Degree-2 spline: 4 coefficients need 4+2+1 = 7 knots
        let spl = make_scipy_bspline(
            vec![0.0, 0.0, 0.0, 1.0, 2.0, 2.0, 2.0],
            vec![1.0, 2.0, 3.0, 4.0],
            2,
        );
        let deriv = spl.derivative(0).expect("derivative(0) failed");

        // Degree and knot count must be unchanged.
        assert_eq!(deriv.inner.k, spl.inner.k);
        assert_eq!(deriv.inner.t.len(), spl.inner.t.len());
        assert_eq!(deriv.inner.c.len(), spl.inner.c.len());

        // Values at a few interior points must match the original spline.
        for &x in &[0.5_f64, 1.0, 1.5] {
            let v_orig = spl.inner.evaluate(x).expect("eval orig failed");
            let v_deriv = deriv.inner.evaluate(x).expect("eval deriv failed");
            assert_relative_eq!(v_orig, v_deriv, epsilon = 1e-12);
        }
    }

    /// nu = 1 on a linear (degree-1) B-spline → degree-0 piecewise constant.
    ///
    /// f(x) = 2x over [0,1] (clamped linear spline, coefficient of slope = 2).
    /// f'(x) = 2 everywhere in the interior.
    #[test]
    fn test_bspline_derivative_linear_to_constant() {
        // Degree-1 spline: 3 coefficients → 3+1+1 = 5 knots.
        // Knots: [0, 0, 0.5, 1, 1] with coefficients [0, 1, 2].
        // This represents a piecewise-linear function.
        let t = vec![0.0, 0.0, 0.5, 1.0, 1.0];
        let c = vec![0.0, 1.0, 2.0];
        let spl = make_scipy_bspline(t, c, 1);

        let deriv = spl.derivative(1).expect("derivative(1) failed");

        // Degree should be reduced by 1.
        assert_eq!(deriv.inner.k, 0);
        // New coefficient count = old - 1 = 2.
        assert_eq!(deriv.inner.c.len(), 2);

        // Evaluate the derivative at points inside each span; values must be finite.
        for &x in &[0.2_f64, 0.7] {
            let v = deriv.inner.evaluate(x).expect("eval deriv failed");
            assert!(v.is_finite(), "derivative value at {x} must be finite");
        }
    }

    /// nu = 1 on a quadratic (degree-2) B-spline → degree-1 (linear).
    ///
    /// Use f(x) = x^2 approximated by a clamped quadratic B-spline.
    /// The analytic derivative is 2x; we verify the sign and rough magnitude.
    #[test]
    fn test_bspline_derivative_quadratic_to_linear() {
        // Degree-2 spline: 4 coefficients → 4+2+1 = 7 knots.
        // Use clamped knots [0,0,0,1,2,2,2] and coefficients that approximate x^2.
        let t = vec![0.0, 0.0, 0.0, 1.0, 2.0, 2.0, 2.0];
        // Coefficients for Bernstein-like quadratic approximation of x^2 on [0,2]:
        // B-spline control points: 0, 0.25, 1.0, 4.0 (rough) — just need something non-trivial.
        let c = vec![0.0, 0.5, 2.0, 4.0];
        let spl = make_scipy_bspline(t, c, 2);

        let deriv = spl.derivative(1).expect("derivative(1) failed");

        // Degree must drop by exactly 1.
        assert_eq!(deriv.inner.k, 1);
        // Coefficient count = 4 - 1 = 3.
        assert_eq!(deriv.inner.c.len(), 3);

        // Derivative of a non-trivial spline should be non-zero at an interior point.
        let v_mid = deriv.inner.evaluate(1.0).expect("eval at 1.0 failed");
        assert!(v_mid.is_finite());
        // For a spline approximating x^2, derivative at x=1 ≈ 2x = 2; allow large tolerance.
        assert!(
            v_mid > 0.0,
            "derivative of x^2-like spline should be positive at x=1"
        );
    }

    /// nu = 2 on a cubic (degree-3) B-spline → degree-1 (linear second derivative).
    ///
    /// f(x) = x^3 on [0, 1] (clamped); f''(x) = 6x.  We verify the output degree,
    /// coefficient count, and the sign/positivity of the second derivative at x = 0.5.
    #[test]
    fn test_bspline_derivative_cubic_second_derivative() {
        // Degree-3 clamped B-spline on [0,1] with a single internal knot at 0.5.
        // 5 coefficients → 5+3+1 = 9 knots.
        let t = vec![0.0, 0.0, 0.0, 0.0, 0.5, 1.0, 1.0, 1.0, 1.0];
        // Coefficients approximating x^3: 0, 0, 0, 1/12, 1/4, ... (rough; exact fitting not needed)
        let c = vec![0.0, 0.0, 0.1, 0.5, 1.0];
        let spl = make_scipy_bspline(t, c, 3);

        let deriv2 = spl.derivative(2).expect("derivative(2) failed");

        // Degree should be 3 - 2 = 1.
        assert_eq!(deriv2.inner.k, 1);
        // Coefficient count = 5 - 2 = 3.
        assert_eq!(deriv2.inner.c.len(), 3);

        // Second derivative of an upward-curving spline should be positive near x=0.5.
        let v = deriv2.inner.evaluate(0.4).expect("eval at 0.4 failed");
        assert!(v.is_finite(), "second derivative must be finite");
        assert!(
            v >= 0.0,
            "second derivative of x^3-like spline should be non-negative"
        );
    }

    /// nu == k: the k-th derivative of a degree-k spline is a non-trivial piecewise constant.
    /// This must NOT return the zero spline.
    #[test]
    fn test_bspline_derivative_nu_equals_k_nonzero() {
        // Degree-2, 4 coefficients → 7 knots.
        let t = vec![0.0, 0.0, 0.0, 1.0, 2.0, 2.0, 2.0];
        let c = vec![0.0, 1.0, 3.0, 6.0];
        let spl = make_scipy_bspline(t, c, 2);

        // nu == k == 2: second derivative of a degree-2 spline → degree-0 constant.
        let deriv_k = spl.derivative(2).expect("derivative(k) failed");

        assert_eq!(deriv_k.inner.k, 0, "k-th derivative should have degree 0");

        // At least one coefficient must be non-zero (not the trivial zero spline).
        let any_nonzero = deriv_k.inner.c.iter().any(|&v| v.abs() > 1e-12);
        assert!(
            any_nonzero,
            "k-th derivative of a non-trivial spline must not be identically zero"
        );
    }

    /// nu > k: all derivatives of order > degree must be identically zero.
    #[test]
    fn test_bspline_derivative_nu_greater_than_k_zero_spline() {
        // Degree-2 spline.
        let t = vec![0.0, 0.0, 0.0, 1.0, 2.0, 2.0, 2.0];
        let c = vec![1.0, 2.0, 3.0, 4.0];
        let spl = make_scipy_bspline(t, c, 2);

        // nu = 3 > k = 2: should return a zero degree-0 spline.
        let zero_spl = spl.derivative(3).expect("derivative(3) failed");

        assert_eq!(zero_spl.inner.k, 0, "zero spline must have degree 0");
        // All coefficients must be zero.
        for &v in zero_spl.inner.c.iter() {
            assert_relative_eq!(v, 0.0, epsilon = 1e-15);
        }

        // Evaluating anywhere in the domain should return 0.
        let domain_mid = (zero_spl.inner.t[0] + zero_spl.inner.t[zero_spl.inner.t.len() - 1]) / 2.0;
        let val = zero_spl.inner.evaluate(domain_mid).expect("eval failed");
        assert_relative_eq!(val, 0.0, epsilon = 1e-15);
    }

    // ── PPoly against SciPy 1.17.0 ───────────────────────────────────────────

    /// SciPy: `pp = PPoly(np.array([[1, -4, 3], [1, 0, 0]]).T, [-2, 1, 2])`
    /// (`pp.solve()` is `[-1., 1.]`, the example of its docstring).
    #[test]
    fn test_ppoly_solve_documentation_example() {
        let c = array![[1.0, 1.0], [-4.0, 0.0], [3.0, 0.0]];
        let pp = PPoly::<f64>::new(c, array![-2.0, 1.0, 2.0], None).expect("PPoly::new");
        let roots = pp.solve(0.0, true, None).expect("solve");
        assert_eq!(roots.len(), 2, "{roots:?}");
        assert!(
            (roots[0] + 1.0).abs() < 1e-12 && (roots[1] - 1.0).abs() < 1e-12,
            "{roots:?}"
        );
    }

    /// SciPy: `PPoly([[1, 1], [0, 0], [0, 1]], [0, 1, 2]).antiderivative()` is continuous:
    /// `A(1) = 1/3` from the left piece, so `A(1.5) = 1/3 + 1.5 * ... = 0.875`.
    #[test]
    fn test_ppoly_antiderivative_is_continuous() {
        let c = array![[1.0, 1.0], [0.0, 0.0], [0.0, 1.0]];
        let pp = PPoly::<f64>::new(c, array![0.0, 1.0, 2.0], None).expect("PPoly::new");
        let anti = pp.antiderivative(1).expect("antiderivative");
        let at = |x: f64| anti.evaluate_nu(x, 0, None).expect("evaluate");
        assert_eq!(at(0.0), 0.0);
        assert!((at(1.0 - 1e-12) - at(1.0)).abs() < 1e-11);
        // SciPy 1.17.0: PPoly(...).antiderivative()(1.5) = 0.8749999999999999
        assert!((at(1.5) - 0.875).abs() < 1e-14, "{}", at(1.5));
        assert!((pp.integrate(0.25, 1.5).expect("integrate") - (at(1.5) - at(0.25))).abs() < 1e-14);
    }

    #[test]
    fn test_ppoly_extrapolation_modes() {
        let c = array![[1.0, 1.0], [0.0, 0.0], [0.0, 1.0]]; // x^2 on [0, 1], (x-1)^2 + 1 on [1, 2]
        let x = array![0.0, 1.0, 2.0];
        let q = array![-0.5, 2.5];
        let open =
            PPoly::<f64>::with_extrapolate(c.clone(), x.clone(), ExtrapolateMode::Extrapolate)
                .expect("new");
        // the end polynomials are continued: (-0.5)^2 and (2.5 - 1)^2 + 1
        let v = open.__call__(&q.view()).expect("call");
        assert!(
            (v[0] - 0.25).abs() < 1e-15 && (v[1] - 3.25).abs() < 1e-15,
            "{v:?}"
        );
        let closed =
            PPoly::with_extrapolate(c.clone(), x.clone(), ExtrapolateMode::Nan).expect("new");
        assert!(closed
            .__call__(&q.view())
            .expect("call")
            .iter()
            .all(|v| v.is_nan()));
        let periodic =
            PPoly::with_extrapolate(c.clone(), x.clone(), ExtrapolateMode::Periodic).expect("new");
        // -0.5 -> 1.5 (second piece), 2.5 -> 0.5 (first piece)
        let v = periodic.__call__(&q.view()).expect("call");
        assert!(
            (v[0] - 1.25).abs() < 1e-15 && (v[1] - 0.25).abs() < 1e-15,
            "{v:?}"
        );
        let error =
            PPoly::new(c, x, Some(crate::extrapolation::ExtrapolationMethod::Error)).expect("new");
        assert!(error.__call__(&q.view()).is_err());
    }

    // ── CubicSpline.solve() tests ───────────────────────────────────────────

    /// Build a SciPyCubicSpline from simple x/y data.
    fn make_spline(xs: &[f64], ys: &[f64]) -> SciPyCubicSpline<f64> {
        use scirs2_core::ndarray::Array1;
        let x = Array1::from_vec(xs.to_vec());
        let y = Array1::from_vec(ys.to_vec());
        SciPyCubicSpline::new(&x.view(), &y.view(), None, None, None)
            .expect("SciPyCubicSpline construction failed")
    }

    #[test]
    fn test_cubic_spline_solve_linear_root() {
        // y = x − 2  →  root at x = 2
        let spl = make_spline(&[0.0, 1.0, 2.0, 3.0], &[-2.0, -1.0, 0.0, 1.0]);
        let roots = spl.solve(0.0, None, None).expect("solve() failed");
        assert!(!roots.is_empty(), "Expected a root near x=2, got none");
        let closest = roots
            .iter()
            .map(|r| (r - 2.0).abs())
            .fold(f64::MAX, f64::min);
        assert!(
            closest < 1e-6,
            "Root not close enough to 2.0; closest = {closest}"
        );
    }

    #[test]
    fn test_cubic_spline_solve_no_root() {
        // y = x + 10  ->  no root in [0, 3]; like SciPy's `cs.solve(0)` (extrapolate=True by
        // default for a non-periodic spline) the continued end cubic has its root at x = -10,
        // `extrapolate=False` restricts the roots to the data range.
        // SciPy 1.17.0: CubicSpline([0, 1, 2, 3], [10, 11, 12, 13]).solve(0) -> [-10.],
        //               .solve(0, extrapolate=False) -> []
        let spl = make_spline(&[0.0, 1.0, 2.0, 3.0], &[10.0, 11.0, 12.0, 13.0]);
        let inside = spl.solve(0.0, None, Some(false)).expect("solve() failed");
        assert!(
            inside.is_empty(),
            "Expected no roots but found {:?}",
            inside
        );
        let all = spl.solve(0.0, None, None).expect("solve() failed");
        assert_eq!(all.len(), 1, "{all:?}");
        assert!((all[0] + 10.0).abs() < 1e-9, "{all:?}");
    }

    #[test]
    fn test_cubic_spline_solve_multiple_roots() {
        // y = sin-like: oscillates so there are multiple roots at y=0
        use std::f64::consts::PI;
        let xs: Vec<f64> = (0..=16).map(|i| i as f64 * PI / 8.0).collect();
        let ys: Vec<f64> = xs.iter().map(|&x| x.sin()).collect();
        let spl = make_spline(&xs, &ys);
        let roots = spl.solve(0.0, None, None).expect("solve() failed");
        // There should be roots near 0, π, 2π
        assert!(
            roots.len() >= 2,
            "Expected at least 2 roots, got {:?}",
            roots
        );
    }

    // ── Custom boundary condition tests ─────────────────────────────────────

    #[test]
    fn test_custom_bc_natural_keyword() {
        let spl = SciPyCubicSpline::new(
            &scirs2_core::ndarray::array![0.0, 1.0, 2.0, 3.0].view(),
            &scirs2_core::ndarray::array![0.0, 1.0, 0.0, -1.0].view(),
            None,
            Some(SciPyBoundaryCondition::Custom("natural".to_string())),
            None,
        );
        assert!(
            spl.is_ok(),
            "Custom 'natural' BC should not error: {:?}",
            spl.err()
        );
    }

    #[test]
    fn test_custom_bc_periodic_keyword() {
        // Periodic requires y[0] == y[-1]; use a constant signal
        let spl = SciPyCubicSpline::new(
            &scirs2_core::ndarray::array![0.0, 1.0, 2.0, 3.0].view(),
            &scirs2_core::ndarray::array![1.0, 1.0, 1.0, 1.0].view(),
            None,
            Some(SciPyBoundaryCondition::Custom("periodic".to_string())),
            None,
        );
        assert!(
            spl.is_ok(),
            "Custom 'periodic' BC should not error: {:?}",
            spl.err()
        );
    }

    #[test]
    fn test_custom_bc_unknown_is_rejected() {
        // SciPy raises ValueError for an unknown bc_type string; the former behaviour of this
        // test ("falls back to natural") hid the mistake.  Substrings are not recognised either.
        for desc in ["unknown_bc_type", "periodic boundary", "clamped-ish"] {
            let spl = SciPyCubicSpline::new(
                &scirs2_core::ndarray::array![0.0, 1.0, 2.0, 3.0].view(),
                &scirs2_core::ndarray::array![0.0, 1.0, 4.0, 9.0].view(),
                None,
                Some(SciPyBoundaryCondition::Custom(desc.to_string())),
                None,
            );
            assert!(spl.is_err(), "'{desc}' must be rejected");
        }
    }

    // ── CubicSpline.antiderivative() / derivative() against SciPy ──────────

    // Reference: scipy 1.17.0
    //   cs = CubicSpline([0,.7,1.5,2.1,3.4], [.3,-1.2,.8,2.5,.1], bc_type='not-a-knot')
    //   pts = [0.0,0.35,0.7,1.1,1.5,1.8,2.1,2.75,3.4]
    //   cs.antiderivative(nu)(pts), cs.derivative(nu)(pts)   # nu = 0..3 / 0..4
    const REF_X: [f64; 5] = [0.0, 0.7, 1.5, 2.1, 3.4];
    const REF_Y: [f64; 5] = [0.3, -1.2, 0.8, 2.5, 0.1];
    const REF_PTS: [f64; 9] = [0.0, 0.35, 0.7, 1.1, 1.5, 1.8, 2.1, 2.75, 3.4];
    const REF_ANTI: [[f64; 9]; 4] = [
        [
            0.3,
            -1.0296059472834456,
            -1.2,
            -0.44482238351810843,
            0.8,
            1.7400065922955326,
            2.5,
            2.823413322527236,
            0.10000000000000053,
        ],
        [
            0.0,
            -0.16682917288980878,
            -0.5854827753989413,
            -0.9398747702178305,
            -0.8760547132752659,
            -0.4924047697233395,
            0.14994792364294734,
            2.0042934508090924,
            3.160239469833218,
        ],
        [
            0.0,
            -0.015684318704418634,
            -0.14566174452735567,
            -0.4609237022155451,
            -0.8408286443728155,
            -1.0531661300138944,
            -1.1102531212328088,
            -0.42239552392833724,
            1.3510805140159314,
        ],
        [
            0.0,
            -0.0009617805302879185,
            -0.02486545459002636,
            -0.14138951062604727,
            -0.4025716727926767,
            -0.689552236959384,
            -1.0188922974034196,
            -1.583166352406069,
            -1.323492096733878,
        ],
    ];
    const REF_DER: [[f64; 9]; 5] = [
        [
            0.3,
            -1.0296059472834456,
            -1.2,
            -0.44482238351810843,
            0.8,
            1.7400065922955326,
            2.5,
            2.823413322527236,
            0.10000000000000053,
        ],
        [
            -5.8034811805805475,
            -1.968562116233856,
            0.8205867883731167,
            2.7276506470181694,
            3.2688106235542063,
            2.915616662541338,
            2.068722726280441,
            -1.4598793284829352,
            -7.30612848927178,
        ],
        [
            12.450868983475859,
            9.462954241362379,
            6.475039499248901,
            3.060279793976362,
            -0.35447991129618095,
            -2.0001464954562755,
            -3.645813079616372,
            -7.211424011963247,
            -10.777034944310124,
        ],
        [
            -8.536899263181372,
            -8.536899263181372,
            -8.536899263181343,
            -8.536899263181343,
            -5.485555280533648,
            -5.485555280533648,
            -5.485555280533656,
            -5.485555280533656,
            -5.485555280533656,
        ],
        [0.0; 9],
    ];

    fn reference_spline() -> SciPyCubicSpline<f64> {
        make_spline(&REF_X, &REF_Y)
    }

    #[test]
    fn test_antiderivative_matches_scipy_for_nu_0_to_3() {
        let spl = reference_spline();
        for nu in 0..4usize {
            let anti = spl
                .antiderivative(Some(nu))
                .unwrap_or_else(|e| panic!("antiderivative({nu}) failed: {e}"));
            for (i, &x) in REF_PTS.iter().enumerate() {
                let got = anti
                    .evaluate(x)
                    .unwrap_or_else(|e| panic!("evaluate failed: {e}"));
                let want = REF_ANTI[nu][i];
                assert!(
                    (got - want).abs() <= 1e-12 * want.abs().max(1.0),
                    "antiderivative({nu}) at {x}: got {got}, SciPy {want}"
                );
            }
        }
    }

    #[test]
    fn test_antiderivative_default_is_first() {
        let spl = reference_spline();
        let anti = spl.antiderivative(None).expect("antiderivative(None)");
        let got = anti.evaluate(2.75).expect("evaluate");
        assert!((got - REF_ANTI[1][7]).abs() < 1e-12, "got {got}");
    }

    #[test]
    fn test_derivative_piecewise_matches_scipy_for_nu_0_to_4_and_beyond() {
        let spl = reference_spline();
        for nu in 0..7usize {
            let der = spl
                .derivative_piecewise(Some(nu))
                .unwrap_or_else(|e| panic!("derivative_piecewise({nu}) failed: {e}"));
            let row = nu.min(4);
            for (i, &x) in REF_PTS.iter().enumerate() {
                let got = der
                    .evaluate(x)
                    .unwrap_or_else(|e| panic!("evaluate failed: {e}"));
                let want = REF_DER[row][i];
                assert!(
                    (got - want).abs() <= 1e-11 * want.abs().max(1.0),
                    "derivative({nu}) at {x}: got {got}, SciPy {want}"
                );
            }
        }
    }

    #[test]
    fn test_derivative_piecewise_degree_matches_order() {
        let spl = reference_spline();
        assert_eq!(spl.derivative_piecewise(Some(1)).expect("d1").degree(), 2);
        assert_eq!(spl.derivative_piecewise(Some(2)).expect("d2").degree(), 1);
        assert_eq!(spl.derivative_piecewise(Some(3)).expect("d3").degree(), 0);
        assert_eq!(spl.derivative_piecewise(Some(4)).expect("d4").degree(), 0);
    }

    #[test]
    fn test_derivative_never_returns_a_wrong_object() {
        // `derivative` returns a `SciPyCubicSpline`, which cannot represent the
        // quadratic / linear / constant derivatives; it used to hand back a clone of
        // the spline itself.  nu = 0 is exactly representable, everything else errors.
        let spl = reference_spline();
        let same = spl.derivative(Some(0)).expect("derivative(0)");
        for (i, &x) in REF_PTS.iter().enumerate() {
            let got = same
                .__call__(&scirs2_core::ndarray::array![x].view(), None, None)
                .expect("call")[0];
            assert!((got - REF_DER[0][i]).abs() < 1e-12, "x={x}: {got}");
        }
        for nu in [None, Some(1), Some(2), Some(3), Some(4)] {
            assert!(
                spl.derivative(nu).is_err(),
                "derivative({nu:?}) must not return a cubic spline"
            );
        }
    }
}
