//! SciPy compatibility validation and API parity checker
//!
//! This module reports how far scirs2-interpolate covers `scipy.interpolate`.  Every number it
//! reports is derived from a table of facts, none is a constant to look good:
//!
//! - **API coverage**: [`SciPyCompatibilityChecker::api_table`] lists the SciPy names, the
//!   scirs2 item that corresponds to each (or `None`) and whether the correspondence is
//!   [`ApiStatus::Verified`] (a reference test in `tests/` compares it with SciPy 1.17.0 values),
//!   [`ApiStatus::Present`] (an equivalent exists, nothing compares it with SciPy) or
//!   [`ApiStatus::Absent`].  Counts and the per-module coverage are computed from it.
//! - **Parameter compatibility**: the known differences of the parameter lists of
//!   `interp1d`, `CubicSpline`, `BSpline` and `PPoly` (names not listed are not assessed).
//! - **Behavior validation**: the functions are run on small data sets and compared with the
//!   numbers SciPy 1.17.0 computed for the same input (the calls are named next to each
//!   constant).
//!
//! `scipy.interpolate.interp2d` is not listed: it was removed from SciPy (the name remains and
//! raises `NotImplementedError`).

use crate::error::InterpolateResult;
use std::collections::HashMap;

/// SciPy compatibility report
#[derive(Debug, Clone)]
pub struct CompatibilityReport {
    /// Overall compatibility score (0.0 to 1.0)
    pub compatibility_score: f64,
    /// API coverage results
    pub api_coverage: ApiCoverageResults,
    /// Parameter compatibility results
    pub parameter_compatibility: ParameterCompatibilityResults,
    /// Behavior validation results
    pub behavior_validation: BehaviorValidationResults,
    /// Missing features
    pub missing_features: Vec<MissingFeature>,
    /// Recommendations for full compatibility
    pub recommendations: Vec<String>,
}

/// API coverage analysis results
#[derive(Debug, Clone)]
pub struct ApiCoverageResults {
    /// Total SciPy functions analyzed
    pub total_scipy_functions: usize,
    /// Functions with scirs2 equivalents
    pub covered_functions: usize,
    /// Functions with partial coverage
    pub partially_covered_functions: usize,
    /// Completely missing functions
    pub missing_functions: Vec<String>,
    /// Coverage by module
    pub module_coverage: HashMap<String, f64>,
}

/// Parameter compatibility results
#[derive(Debug, Clone)]
pub struct ParameterCompatibilityResults {
    /// Functions with identical parameter signatures
    pub identical_signatures: usize,
    /// Functions with compatible but different signatures
    pub compatible_signatures: usize,
    /// Functions with incompatible signatures
    pub incompatible_signatures: usize,
    /// Parameter differences found
    pub parameter_differences: Vec<ParameterDifference>,
}

/// Behavior validation results
#[derive(Debug, Clone)]
pub struct BehaviorValidationResults {
    /// Number of test cases passed
    pub tests_passed: usize,
    /// Number of test cases failed
    pub tests_failed: usize,
    /// Maximum relative error found
    pub max_relative_error: f64,
    /// Average relative error
    pub avg_relative_error: f64,
    /// Failed test details
    pub failed_tests: Vec<BehaviorTestFailure>,
}

/// Missing feature description
#[derive(Debug, Clone)]
pub struct MissingFeature {
    /// SciPy module name
    pub scipy_module: String,
    /// Function or feature name
    pub feature_name: String,
    /// Description of the feature
    pub description: String,
    /// Priority level for implementation
    pub priority: FeaturePriority,
    /// Estimated implementation effort
    pub implementation_effort: ImplementationEffort,
}

/// Parameter difference between SciPy and scirs2
#[derive(Debug, Clone)]
pub struct ParameterDifference {
    /// Function name
    pub functionname: String,
    /// Parameter name
    pub parameter_name: String,
    /// SciPy parameter type/description
    pub scipy_param: String,
    /// scirs2 parameter type/description
    pub scirs2_param: String,
    /// Severity of the difference
    pub severity: DifferenceSeverity,
}

/// Behavior test failure details
#[derive(Debug, Clone)]
pub struct BehaviorTestFailure {
    /// Test case name
    pub test_name: String,
    /// Input parameters used
    pub input_description: String,
    /// Expected result (from SciPy)
    pub expected_result: String,
    /// Actual result (from scirs2)
    pub actual_result: String,
    /// Relative error
    pub relative_error: f64,
    /// Error type
    pub error_type: ErrorType,
}

/// Priority level for missing features
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum FeaturePriority {
    /// Critical for basic compatibility
    Critical,
    /// Important for most use cases
    High,
    /// Useful for specific scenarios
    Medium,
    /// Nice to have, rarely used
    Low,
}

/// Implementation effort estimation
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ImplementationEffort {
    /// Can be implemented quickly (< 1 day)
    Trivial,
    /// Moderate effort required (1-3 days)
    Small,
    /// Significant implementation needed (1-2 weeks)
    Medium,
    /// Major feature requiring substantial work (> 2 weeks)
    Large,
    /// Extremely complex, potentially infeasible
    VeryLarge,
}

/// Severity of parameter differences
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum DifferenceSeverity {
    /// Minor naming or documentation differences
    Minor,
    /// Different defaults but same functionality
    Moderate,
    /// Different parameter types but convertible
    Major,
    /// Incompatible parameters requiring code changes
    Breaking,
}

/// Type of behavior validation error
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ErrorType {
    /// Numerical precision differences
    NumericalError,
    /// Algorithm produces different results
    AlgorithmicDifference,
    /// Function raises different exceptions
    ExceptionDifference,
    /// Performance significantly different
    PerformanceDifference,
}

/// How well a SciPy name is covered by this crate
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ApiStatus {
    /// An equivalent exists and a reference test in `tests/` compares it with SciPy values
    Verified,
    /// An equivalent exists, but no test compares it with SciPy (or it has documented gaps)
    Present,
    /// No equivalent
    Absent,
}

/// One SciPy name and the scirs2 item that corresponds to it
#[derive(Debug, Clone, Copy)]
pub struct ApiEntry {
    /// Name in `scipy.interpolate`
    pub scipy_name: &'static str,
    /// `scipy.interpolate` sub-area: `interpolate.1d`, `interpolate.nd`, `interpolate.splines`
    /// or `interpolate.rbf`
    pub module: &'static str,
    /// Coverage
    pub status: ApiStatus,
    /// The corresponding item of this crate
    pub scirs2_item: Option<&'static str>,
    /// For [`ApiStatus::Verified`]: the reference test (path relative to the crate root)
    pub reference_test: Option<&'static str>,
    /// What differs or is missing
    pub note: &'static str,
    /// Priority of an absent item
    pub priority: FeaturePriority,
    /// Effort to implement an absent item
    pub effort: ImplementationEffort,
}

const fn verified(
    scipy_name: &'static str,
    module: &'static str,
    item: &'static str,
    test: &'static str,
    note: &'static str,
) -> ApiEntry {
    ApiEntry {
        scipy_name,
        module,
        status: ApiStatus::Verified,
        scirs2_item: Some(item),
        reference_test: Some(test),
        note,
        priority: FeaturePriority::Low,
        effort: ImplementationEffort::Trivial,
    }
}

const fn present(
    scipy_name: &'static str,
    module: &'static str,
    item: &'static str,
    note: &'static str,
) -> ApiEntry {
    ApiEntry {
        scipy_name,
        module,
        status: ApiStatus::Present,
        scirs2_item: Some(item),
        reference_test: None,
        note,
        priority: FeaturePriority::Low,
        effort: ImplementationEffort::Trivial,
    }
}

const fn absent(
    scipy_name: &'static str,
    module: &'static str,
    note: &'static str,
    priority: FeaturePriority,
    effort: ImplementationEffort,
) -> ApiEntry {
    ApiEntry {
        scipy_name,
        module,
        status: ApiStatus::Absent,
        scirs2_item: None,
        reference_test: None,
        note,
        priority,
        effort,
    }
}

/// The SciPy names of `scipy.interpolate` assessed by the checker (every name exists in SciPy
/// 1.17.0; `interp2d`, which only raises there, is left out).
static API_TABLE: &[ApiEntry] = &[
    verified("interp1d", "interpolate.1d", "spline::interp1d_scipy / interp1d_scipy_with", "tests/scipy_parity_interp1d_reference.rs", "all kinds; y is one-dimensional (no axis), no integer kind"),
    verified("CubicSpline", "interpolate.1d", "spline::CubicSpline, scipy_complete_parity::SciPyCubicSpline", "tests/cubic_spline_reference.rs, tests/scipy_parity_wrappers_reference.rs", "bc_type tuples of mixed order are not supported; y is one-dimensional"),
    verified("PchipInterpolator", "interpolate.1d", "interp1d::pchip::PchipInterpolator", "tests/pchip_reference.rs", ""),
    verified("pchip_interpolate", "interpolate.1d", "interp1d::pchip::pchip_interpolate", "tests/pchip_reference.rs", ""),
    verified("Akima1DInterpolator", "interpolate.1d", "advanced::akima::AkimaSpline", "tests/akima_reference.rs", ""),
    verified("BarycentricInterpolator", "interpolate.1d", "advanced::barycentric::BarycentricInterpolator", "tests/barycentric_reference.rs", ""),
    verified("barycentric_interpolate", "interpolate.1d", "advanced::barycentric::make_barycentric_interpolator", "tests/barycentric_reference.rs", ""),
    verified("CubicHermiteSpline", "interpolate.1d", "hermite::HermiteSpline (new, new_quintic)", "tests/hermite_polynomial_reference.rs", "one-dimensional y; extrapolate='periodic' is the opt-in with_periodic_extension; no roots / solve; the quintic (BPoly.from_derivatives, orders (3, 3)) and the numpy.gradient derivative estimation are covered, other BPoly orders and the BPoly object are not"),
    verified("lagrange", "interpolate.1d", "polynomial_interpolation::lagrange_interpolate", "tests/hermite_polynomial_poly_reference.rs", "evaluates the polynomial at one point (SciPy returns a poly1d: no coefficient output); compared with SciPy for up to 8 nodes, with exact mpmath values everywhere (SciPy's own result is unstable beyond about 20 nodes)"),
    verified("KroghInterpolator", "interpolate.1d", "polynomial_interpolation::KroghInterpolator", "tests/hermite_polynomial_krogh_reference.rs", "one-dimensional yi (no axis, no vector data); derivatives(x, n) takes an explicit count; solved as a collocation problem in a Chebyshev basis, not by SciPy's Newton recursion"),
    verified("krogh_interpolate", "interpolate.1d", "polynomial_interpolation::krogh_interpolate", "tests/hermite_polynomial_krogh_reference.rs", "der is a single order (no list of orders); one-dimensional yi"),
    absent("AAA", "interpolate.1d", "no equivalent", FeaturePriority::Low, ImplementationEffort::Medium),
    verified("FloaterHormannInterpolator", "interpolate.1d", "rational_interpolation::FloaterHormann (make_floater_hormann)", "tests/hermite_polynomial_rational_reference.rs", "real one-dimensional data, x must be sorted (SciPy sorts); weights and values compared with SciPy and an mpmath evaluation of the paper's definition; derivative and order selection (auto_select_order) are extras without a SciPy counterpart, pinned with mpmath / SciPy-based leave-one-out"),
    verified("BSpline", "interpolate.splines", "bspline::BSpline, scipy_complete_parity::SciPyBSpline", "tests/bspline_reference.rs, tests/scipy_parity_wrappers_reference.rs", "one-dimensional coefficients; derivative(nu > k) is the zero spline (SciPy raises)"),
    verified("make_interp_spline", "interpolate.splines", "bspline::make_interp_bspline, make_periodic_bspline", "tests/bspline_reference.rs", "bc_type='periodic' is make_periodic_bspline; other bc_type values with derivative data are not available"),
    verified("PPoly", "interpolate.splines", "scipy_complete_parity::PPoly", "tests/scipy_parity_reference.rs", "one-dimensional; no extend / from_bernstein_basis"),
    verified("make_lsq_spline", "interpolate.splines", "bspline::make_lsq_bspline", "tests/bspline_fit_reference.rs", "one-dimensional real y, method=\"qr\" only (no \"norm-eq\"); weights multiply the residuals as in SciPy; solved by banded Givens QR; inputs SciPy rejects are errors, and so are rank-deficient problems on which SciPy returns NaN or an arbitrary minimiser (Schoenberg-Whitney check); data must lie in [t[k], t[n]]; no axis / complex y / check_finite=False"),
    verified("make_smoothing_spline", "interpolate.splines", "bspline::make_smoothing_bspline (k = 3, lam given), bspline_modules::factory::make_smoothing_spline (weights, lam = None for GCV), gcv_smoothing_lambda", "tests/bspline_fit_reference.rs", "one-dimensional real y, no axis; lam = None runs a port of SciPy's bounded Brent search, so the chosen lambda agrees with SciPy's only to its xatol of 1e-5 (the GCV minimum is flat); make_smoothing_bspline refuses k != 3 (its former, different P-spline penalty is gone)"),
    verified("BivariateSpline", "interpolate.splines", "bivariate::BivariateSpline", "tests/bivariate_reference.rs", "evaluation (grid / pointwise, clamped outside the box), partial_derivative, integral, ev; derivatives with dx >= kx are returned (SciPy raises); grid=false returns an (n, 1) array instead of the broadcast shape; no SphereBivariateSpline / bisplrep"),
    verified("RectBivariateSpline", "interpolate.splines", "bivariate::RectBivariateSpline", "tests/bivariate_reference.rs", "port of FITPACK regrid: knots, coefficients, residual for s = 0 and s > 0 (incl. the onlyxknots branch); NaN in z is an error (SciPy returns NaN coefficients); where SciPy's fpregr returns a non-monotone knot vector (odd kx, onlyxknots branch) this is an error"),
    verified("SmoothBivariateSpline", "interpolate.splines", "bivariate::SmoothBivariateSpline", "tests/bivariate_reference.rs", "port of FITPACK surfit (iopt = 0): same knots, coefficients, residual and ier (status()); SciPy's warnings are the status; w = 0 and data outside bbox are errors (SciPy warns and returns garbage)"),
    absent("BPoly", "interpolate.splines", "no Bernstein-basis piecewise polynomial", FeaturePriority::Medium, ImplementationEffort::Small),
    absent("NdPPoly", "interpolate.splines", "no equivalent", FeaturePriority::Low, ImplementationEffort::Medium),
    absent("NdBSpline", "interpolate.splines", "no equivalent", FeaturePriority::Low, ImplementationEffort::Medium),
    absent("UnivariateSpline", "interpolate.splines", "no FITPACK smoothing spline", FeaturePriority::High, ImplementationEffort::Large),
    absent("InterpolatedUnivariateSpline", "interpolate.splines", "no FITPACK interpolating spline class", FeaturePriority::High, ImplementationEffort::Medium),
    absent("LSQUnivariateSpline", "interpolate.splines", "no equivalent (see make_lsq_spline)", FeaturePriority::Medium, ImplementationEffort::Medium),
    absent("splrep", "interpolate.splines", "no FITPACK interface", FeaturePriority::Medium, ImplementationEffort::Large),
    absent("splev", "interpolate.splines", "no FITPACK interface", FeaturePriority::Medium, ImplementationEffort::Small),
    absent("sproot", "interpolate.splines", "no FITPACK interface", FeaturePriority::Low, ImplementationEffort::Small),
    absent("splint", "interpolate.splines", "no FITPACK interface (BSpline::integrate)", FeaturePriority::Low, ImplementationEffort::Trivial),
    absent("spalde", "interpolate.splines", "no FITPACK interface", FeaturePriority::Low, ImplementationEffort::Small),
    absent("splprep", "interpolate.splines", "no FITPACK interface", FeaturePriority::Medium, ImplementationEffort::Large),
    absent("make_splrep", "interpolate.splines", "no equivalent", FeaturePriority::Medium, ImplementationEffort::Large),
    absent("make_splprep", "interpolate.splines", "no equivalent", FeaturePriority::Medium, ImplementationEffort::Large),
    absent("bisplrep", "interpolate.splines", "no FITPACK interface", FeaturePriority::Low, ImplementationEffort::Large),
    absent("bisplev", "interpolate.splines", "no FITPACK interface", FeaturePriority::Low, ImplementationEffort::Small),
    verified("LSQBivariateSpline", "interpolate.splines", "bivariate::LSQBivariateSpline", "tests/bivariate_reference.rs", "port of FITPACK surfit (iopt = -1) incl. rank-deficient minimum-norm solutions; default bbox is min/max(x, tx) as documented (SciPy's wrapper computes it from zero-padded knots)"),
    verified("griddata", "interpolate.nd", "griddata::griddata (Nearest / Linear / Cubic; the Rbf* methods have no SciPy counterpart)", "tests/scattered_nd_reference.rs", "no rescale argument; fill_value is a Option<F>; 1-D goes through interp1d (duplicate abscissae: first kept, cubic errors); cubic only in 1-D and 2-D (error otherwise, no RBF fallback); NaN / infinite points are errors; non-finite queries give fill_value (linear, cubic) or an error (nearest, as SciPy); Qhull options (joggle, Qz) are not reproduced, co-spherical sets get a valid but possibly different triangulation than Qhull; point sets in general position give Qhull's triangulation (checked)"),
    verified("interpn", "interpolate.nd", "interpnd::make_interp_nd + RegularGridInterpolator::__call__", "tests/regular_grid_reference.rs", "no splinef2d method; no trailing value dimensions, complex data, nu derivatives or per-call method override; spline / PCHIP methods refuse NaN data at construction; infinite grid coordinates are rejected (SciPy accepts them)"),
    verified("RegularGridInterpolator", "interpolate.nd", "interpnd::RegularGridInterpolator", "tests/regular_grid_reference.rs", "methods linear/nearest/slinear/cubic/quintic/pchip, ndim 1-4, descending axes, bounds_error/fill_value=nan|number|None (fill number via with_fill_value); spline references use SciPy exact spsolve (SciPy default gcrotmk deviates up to 1e-4 inside, 1e-2 outside); not covered: trailing value dims, complex data, nu, method override, solver args; ExtrapolateMode::Nearest (clip to the box) has no SciPy mode; NaN in last coordinate gives NaN for pchip (SciPy raises)"),
    verified("LinearNDInterpolator", "interpolate.nd", "triangulation_interp::LinearNdInterpolator (any dimension >= 2) and TriangulationInterpolator (2-D, linear)", "tests/scattered_nd_reference.rs", "no rescale; no trailing value dimensions or complex data; points in general position in 2-D..5-D compared with SciPy (3-D and above only through values, the 2-D triangle sets are compared with Qhull's); co-spherical data (lattices) only through properties valid for any triangulation (exactness for affine data, continuity, bounds)"),
    verified("NearestNDInterpolator", "interpolate.nd", "scattered_nd::make_nearest_neighbor_interpolator (and griddata Nearest)", "tests/scattered_nd_reference.rs", "no rescale / tree_options / query options; ties go to the smallest index (SciPy: unspecified, observed: smallest index in the cases tried); non-finite queries and points are errors (as SciPy); 2-D, 3-D, 5-D compared"),
    verified("CloughTocher2DInterpolator", "interpolate.nd", "triangulation_interp::TriangulationInterpolator (TriangulationMethod::CloughTocher, with_gradients, clough_tocher_with_options)", "tests/scattered_nd_reference.rs", "no rescale; tol / maxiter via clough_tocher_with_options; a gradient iteration that does not converge is an error (SciPy warns); NaN data give NaN everywhere inside (as SciPy); element and gradient estimator agree with SciPy to rounding (1e-15 scaled) on 6 point sets, only point sets in general position were compared"),
    verified("RBFInterpolator", "interpolate.rbf", "advanced::rbf::RBFInterpolator", "tests/rbf_reference.rs", ""),
];

/// SciPy compatibility checker
pub struct SciPyCompatibilityChecker {
    /// Configuration for compatibility checking
    config: CompatibilityConfig,
    /// Results cache
    cached_results: Option<CompatibilityReport>,
}

/// Configuration for compatibility checking
#[derive(Debug, Clone)]
pub struct CompatibilityConfig {
    /// Tolerance for numerical comparisons
    pub numerical_tolerance: f64,
    /// Maximum acceptable relative error
    pub max_acceptable_error: f64,
    /// Include performance comparisons (not implemented: no performance numbers are reported)
    pub include_performance_tests: bool,
    /// Test data size for validation (the behaviour checks use fixed small data sets)
    pub test_data_size: usize,
    /// Number of random test cases per function (the behaviour checks are deterministic)
    pub random_test_cases: usize,
}

impl Default for CompatibilityConfig {
    fn default() -> Self {
        Self {
            numerical_tolerance: 1e-12,
            max_acceptable_error: 1e-10,
            include_performance_tests: false,
            test_data_size: 100,
            random_test_cases: 10,
        }
    }
}

impl SciPyCompatibilityChecker {
    /// Create a new compatibility checker
    pub fn new(config: CompatibilityConfig) -> Self {
        Self {
            config,
            cached_results: None,
        }
    }

    /// The table of assessed SciPy names (see the module documentation).
    pub fn api_table() -> &'static [ApiEntry] {
        API_TABLE
    }

    /// Run comprehensive compatibility analysis
    pub fn run_full_analysis(&mut self) -> InterpolateResult<CompatibilityReport> {
        let api_coverage = self.analyze_api_coverage()?;
        let parameter_compatibility = self.analyze_parameter_compatibility()?;
        let behavior_validation = self.validate_behavior()?;
        let missing_features = self.identify_missing_features()?;
        let recommendations = self.generate_recommendations(&api_coverage, &missing_features);

        let compatibility_score = self.calculate_compatibility_score(
            &api_coverage,
            &parameter_compatibility,
            &behavior_validation,
        );

        let report = CompatibilityReport {
            compatibility_score,
            api_coverage,
            parameter_compatibility,
            behavior_validation,
            missing_features,
            recommendations,
        };

        self.cached_results = Some(report.clone());
        Ok(report)
    }

    /// Analyze API coverage compared to SciPy: counts from [`api_table`](Self::api_table),
    /// `covered_functions` = [`ApiStatus::Verified`], `partially_covered_functions` =
    /// [`ApiStatus::Present`], and the coverage of a sub-area is `(verified + present / 2) /
    /// total` of its names.
    fn analyze_api_coverage(&self) -> InterpolateResult<ApiCoverageResults> {
        let mut covered = 0;
        let mut partially_covered = 0;
        let mut missing_functions = Vec::new();
        let mut per_module: HashMap<String, (f64, usize)> = HashMap::new();

        for entry in API_TABLE {
            let weight = match entry.status {
                ApiStatus::Verified => {
                    covered += 1;
                    1.0
                }
                ApiStatus::Present => {
                    partially_covered += 1;
                    0.5
                }
                ApiStatus::Absent => {
                    missing_functions.push(entry.scipy_name.to_string());
                    0.0
                }
            };
            let slot = per_module
                .entry(entry.module.to_string())
                .or_insert((0.0, 0));
            slot.0 += weight;
            slot.1 += 1;
        }
        let module_coverage = per_module
            .into_iter()
            .map(|(module, (weight, count))| (module, weight / count as f64))
            .collect();

        Ok(ApiCoverageResults {
            total_scipy_functions: API_TABLE.len(),
            covered_functions: covered,
            partially_covered_functions: partially_covered,
            missing_functions,
            module_coverage,
        })
    }

    /// Analyze parameter compatibility (the functions of
    /// [`parameter_differences`](Self::parameter_differences))
    fn analyze_parameter_compatibility(&self) -> InterpolateResult<ParameterCompatibilityResults> {
        let mut identical = 0;
        let mut compatible = 0;
        let mut incompatible = 0;
        let mut differences = Vec::new();

        for func in ["interp1d", "CubicSpline", "BSpline", "PPoly"] {
            match Self::check_parameter_compatibility(func) {
                ParameterCompatibilityLevel::Identical => identical += 1,
                ParameterCompatibilityLevel::Compatible(diffs) => {
                    compatible += 1;
                    differences.extend(diffs);
                }
                ParameterCompatibilityLevel::Incompatible(diffs) => {
                    incompatible += 1;
                    differences.extend(diffs);
                }
            }
        }

        Ok(ParameterCompatibilityResults {
            identical_signatures: identical,
            compatible_signatures: compatible,
            incompatible_signatures: incompatible,
            parameter_differences: differences,
        })
    }

    /// The known differences between the parameter lists of the SciPy class / function
    /// `functionname` and its scirs2 counterpart.
    pub fn parameter_differences(functionname: &str) -> Vec<ParameterDifference> {
        let diff = |parameter_name: &str, scipy_param: &str, scirs2_param: &str, severity| {
            ParameterDifference {
                functionname: functionname.to_string(),
                parameter_name: parameter_name.to_string(),
                scipy_param: scipy_param.to_string(),
                scirs2_param: scirs2_param.to_string(),
                severity,
            }
        };
        match functionname {
            "interp1d" => vec![
                diff("axis", "int: interpolation axis of an n-d y", "y is one-dimensional", DifferenceSeverity::Major),
                diff("kind", "str or int (spline order)", "str (an integer order is not accepted)", DifferenceSeverity::Minor),
                diff("bounds_error", "bool or None", "bool in interp1d_scipy, Option<bool> in interp1d_scipy_with", DifferenceSeverity::Minor),
                diff("fill_value", "scalar, (below, above) or 'extrapolate'", "Option<F> in interp1d_scipy (None = NaN); Interp1dFill in interp1d_scipy_with", DifferenceSeverity::Minor),
                diff("copy", "bool", "not applicable (data are always copied)", DifferenceSeverity::Minor),
                diff("assume_sorted", "bool", "only in interp1d_scipy_with (interp1d_scipy sorts)", DifferenceSeverity::Minor),
            ],
            "CubicSpline" => vec![
                diff("bc_type", "str or ((order, value), (order, value))", "SciPyBoundaryCondition enum; both ends of a tuple must have the same order", DifferenceSeverity::Major),
                diff("axis", "int: interpolation axis of an n-d y", "y is one-dimensional", DifferenceSeverity::Major),
                diff("extrapolate", "bool, 'periodic' or None", "Option<bool> in new, Option<ExtrapolateMode> in with_extrapolate_mode", DifferenceSeverity::Minor),
                diff("derivative(nu)", "returns a PPoly", "returns an error for nu >= 1 (a cubic spline is not a derivative); derivative_piecewise returns the PiecewisePolynomial", DifferenceSeverity::Moderate),
            ],
            "BSpline" => vec![
                diff("axis", "int: axis of an n-d c", "c is one-dimensional", DifferenceSeverity::Major),
                diff("extrapolate", "bool or 'periodic'", "Option<bool> in new, ExtrapolateMode in with_extrapolate_mode", DifferenceSeverity::Minor),
                diff("derivative(nu > k)", "raises ValueError", "the zero spline of degree 0", DifferenceSeverity::Minor),
            ],
            "PPoly" => vec![
                diff("axis", "int: axis of an n-d c", "c is two-dimensional (k, m)", DifferenceSeverity::Major),
                diff("extrapolate", "bool or 'periodic'", "Option<ExtrapolationMethod> in new, ExtrapolateMode in with_extrapolate", DifferenceSeverity::Minor),
                diff("extend / from_bernstein_basis", "methods", "not implemented", DifferenceSeverity::Moderate),
            ],
            _ => Vec::new(),
        }
    }

    /// Validate behavior against SciPy: every case runs this crate's code on a small input
    /// and compares with the numbers SciPy 1.17.0 produced for it.
    fn validate_behavior(&self) -> InterpolateResult<BehaviorValidationResults> {
        let mut tests_passed = 0;
        let mut tests_failed = 0;
        let mut max_error: f64 = 0.0;
        let mut total_error = 0.0;
        let mut failed_tests = Vec::new();

        for test_case in self.generate_test_cases() {
            match self.run_behavior_test(&test_case) {
                Ok(error) => {
                    tests_passed += 1;
                    total_error += error;
                    max_error = max_error.max(error);
                }
                Err(failure) => {
                    tests_failed += 1;
                    if failure.relative_error.is_finite() {
                        max_error = max_error.max(failure.relative_error);
                        total_error += failure.relative_error;
                    } else {
                        max_error = f64::INFINITY;
                        total_error = f64::INFINITY;
                    }
                    failed_tests.push(failure);
                }
            }
        }

        let avg_error = if tests_passed + tests_failed > 0 {
            total_error / (tests_passed + tests_failed) as f64
        } else {
            0.0
        };

        Ok(BehaviorValidationResults {
            tests_passed,
            tests_failed,
            max_relative_error: max_error,
            avg_relative_error: avg_error,
            failed_tests,
        })
    }

    /// Identify missing features: the absent names of the table, highest priority first
    fn identify_missing_features(&self) -> InterpolateResult<Vec<MissingFeature>> {
        let mut missing: Vec<MissingFeature> = API_TABLE
            .iter()
            .filter(|e| e.status == ApiStatus::Absent)
            .map(|e| MissingFeature {
                scipy_module: "scipy.interpolate".to_string(),
                feature_name: e.scipy_name.to_string(),
                description: e.note.to_string(),
                priority: e.priority,
                implementation_effort: e.effort,
            })
            .collect();
        missing.sort_by_key(|f| f.priority);
        Ok(missing)
    }

    /// Generate recommendations for improving compatibility
    fn generate_recommendations(
        &self,
        api_coverage: &ApiCoverageResults,
        missing_features: &[MissingFeature],
    ) -> Vec<String> {
        let mut recommendations = Vec::new();

        let unverified = api_coverage.partially_covered_functions;
        if unverified > 0 {
            recommendations.push(format!(
                "Compare the {unverified} present-but-unverified items with SciPy reference \
                 values (see the tests/*_reference.rs files for the pattern)"
            ));
        }

        let high: Vec<_> = missing_features
            .iter()
            .filter(|f| f.priority <= FeaturePriority::High)
            .collect();
        if !high.is_empty() {
            recommendations.push(format!(
                "Implement {} high-priority missing features: {}",
                high.len(),
                high.iter()
                    .map(|f| f.feature_name.as_str())
                    .collect::<Vec<_>>()
                    .join(", ")
            ));
        }

        recommendations.push(
            "Support n-dimensional y (the axis argument) in the SciPy-compatible wrappers"
                .to_string(),
        );

        recommendations
    }

    /// Calculate overall compatibility score
    fn calculate_compatibility_score(
        &self,
        api_coverage: &ApiCoverageResults,
        parameter_compatibility: &ParameterCompatibilityResults,
        behavior_validation: &BehaviorValidationResults,
    ) -> f64 {
        let api_score = (api_coverage.covered_functions as f64
            + 0.5 * api_coverage.partially_covered_functions as f64)
            / api_coverage.total_scipy_functions as f64;

        let param_total = parameter_compatibility.identical_signatures
            + parameter_compatibility.compatible_signatures
            + parameter_compatibility.incompatible_signatures;
        let param_score = if param_total > 0 {
            (parameter_compatibility.identical_signatures as f64
                + parameter_compatibility.compatible_signatures as f64 * 0.7)
                / param_total as f64
        } else {
            1.0
        };

        let behavior_total = behavior_validation.tests_passed + behavior_validation.tests_failed;
        let behavior_score = if behavior_total > 0 {
            behavior_validation.tests_passed as f64 / behavior_total as f64
        } else {
            1.0
        };

        // Weighted average
        (api_score * 0.4 + param_score * 0.3 + behavior_score * 0.3).min(1.0)
    }

    // Helper methods

    fn check_parameter_compatibility(functionname: &str) -> ParameterCompatibilityLevel {
        let diffs = Self::parameter_differences(functionname);
        if diffs.is_empty() {
            ParameterCompatibilityLevel::Identical
        } else if diffs
            .iter()
            .any(|d| d.severity == DifferenceSeverity::Breaking)
        {
            ParameterCompatibilityLevel::Incompatible(diffs)
        } else {
            ParameterCompatibilityLevel::Compatible(diffs)
        }
    }

    fn generate_test_cases(&self) -> Vec<BehaviorTestCase> {
        // Data of every case: x = [0, 0.5, 1.25, 2, 3], y = [1, -0.5, 0.75, 2, 0.25]
        vec![
            BehaviorTestCase {
                name: "interp1d_linear".to_string(),
                description: "interp1d(x, y, kind='linear')(q), q = [0.3, 1.0, 2.5]".to_string(),
                expected: vec![0.10000000000000003, 0.33333333333333337, 1.125],
            },
            BehaviorTestCase {
                name: "interp1d_nearest".to_string(),
                description: "interp1d(x, y, kind='nearest')(q), q = [0.3, 1.0, 2.5]".to_string(),
                expected: vec![-0.5, 0.75, 2.0],
            },
            BehaviorTestCase {
                name: "interp1d_cubic".to_string(),
                description: "interp1d(x, y, kind='cubic')(q), q = [0.3, 1.0, 2.5]".to_string(),
                expected: vec![-0.24791482479784374, 0.1384097035040432, 1.7803234501347711],
            },
            BehaviorTestCase {
                name: "cubic_spline_natural".to_string(),
                description: "CubicSpline(x, y, bc_type='natural')(q), q = [0.3, 1.0, 2.5]"
                    .to_string(),
                expected: vec![
                    -0.08655737704918023,
                    0.06267076502732244,
                    1.4705430327868851,
                ],
            },
            BehaviorTestCase {
                name: "cubic_spline_integrate".to_string(),
                description: "CubicSpline(x, y).integrate(0.2, 2.7) (not-a-knot)".to_string(),
                expected: vec![2.29686329739443],
            },
            BehaviorTestCase {
                name: "ppoly_antiderivative".to_string(),
                description: "PPoly([[1, 1], [0, 0], [0, 1]], [0, 1, 2]).antiderivative()(1.5)"
                    .to_string(),
                expected: vec![0.8749999999999999],
            },
            BehaviorTestCase {
                name: "bspline_evaluate".to_string(),
                description:
                    "BSpline(t, c, 3)([0.4, 1.7, 2.9]), t = [0, 0, 0, 0, 1, 2, 3, 3, 3, 3], \
                              c = [1, -1, 2, 0.5, 1.5, -0.25]"
                        .to_string(),
                expected: vec![-0.008000000000000028, 1.0945, 0.21025000000000035],
            },
        ]
    }

    fn run_behavior_test(&self, testcase: &BehaviorTestCase) -> Result<f64, BehaviorTestFailure> {
        use crate::bspline::{BSpline, ExtrapolateMode};
        use crate::scipy_complete_parity::{PPoly, SciPyCubicSpline};
        use crate::spline::{interp1d_scipy, CubicSpline};
        use scirs2_core::ndarray::{array, Array1, Array2};

        let make_failure = |relative_error: f64, actual: String| BehaviorTestFailure {
            test_name: testcase.name.clone(),
            input_description: testcase.description.clone(),
            expected_result: format!("{:?}", testcase.expected),
            actual_result: actual,
            relative_error,
            error_type: ErrorType::NumericalError,
        };
        let failed = |what: &str, e: &dyn std::fmt::Display| {
            make_failure(f64::INFINITY, format!("{what} error: {e}"))
        };

        let x = Array1::from(vec![0.0_f64, 0.5, 1.25, 2.0, 3.0]);
        let y = Array1::from(vec![1.0_f64, -0.5, 0.75, 2.0, 0.25]);
        let q = Array1::from(vec![0.3_f64, 1.0, 2.5]);

        let computed: Vec<f64> = match testcase.name.as_str() {
            "interp1d_linear" | "interp1d_nearest" | "interp1d_cubic" => {
                let kind = testcase.name.trim_start_matches("interp1d_");
                let f = interp1d_scipy(&x.view(), &y.view(), kind, true, None)
                    .map_err(|e| failed("constructor", &e))?;
                f(&q.view()).map_err(|e| failed("evaluation", &e))?.to_vec()
            }
            "cubic_spline_natural" => {
                let spline = CubicSpline::new(&x.view(), &y.view())
                    .map_err(|e| failed("constructor", &e))?;
                q.iter()
                    .map(|&v| spline.evaluate(v))
                    .collect::<Result<Vec<f64>, _>>()
                    .map_err(|e| failed("evaluation", &e))?
            }
            "cubic_spline_integrate" => {
                let spline = SciPyCubicSpline::new(&x.view(), &y.view(), None, None, None)
                    .map_err(|e| failed("constructor", &e))?;
                vec![spline
                    .integrate(0.2, 2.7)
                    .map_err(|e| failed("integration", &e))?]
            }
            "ppoly_antiderivative" => {
                // SciPy layout c[k, m]: x^2 on [0, 1], (x - 1)^2 + 1 on [1, 2]
                let c = Array2::from_shape_vec((3, 2), vec![1.0, 1.0, 0.0, 0.0, 0.0, 1.0])
                    .map_err(|e| failed("input", &e))?;
                let pp = PPoly::new(c, array![0.0, 1.0, 2.0], None)
                    .map_err(|e| failed("constructor", &e))?;
                let anti = pp
                    .antiderivative(1)
                    .map_err(|e| failed("antiderivative", &e))?;
                anti.__call__(&array![1.5].view())
                    .map_err(|e| failed("evaluation", &e))?
                    .to_vec()
            }
            "bspline_evaluate" => {
                let t = array![0.0, 0.0, 0.0, 0.0, 1.0, 2.0, 3.0, 3.0, 3.0, 3.0];
                let c = array![1.0, -1.0, 2.0, 0.5, 1.5, -0.25];
                let spline = BSpline::new(&t.view(), &c.view(), 3, ExtrapolateMode::Extrapolate)
                    .map_err(|e| failed("constructor", &e))?;
                spline
                    .evaluate_array(&array![0.4, 1.7, 2.9].view())
                    .map_err(|e| failed("evaluation", &e))?
                    .to_vec()
            }
            other => {
                return Err(make_failure(
                    f64::INFINITY,
                    format!("no reference implementation for test case '{other}'"),
                ));
            }
        };

        if computed.len() != testcase.expected.len() {
            return Err(make_failure(
                f64::INFINITY,
                format!(
                    "{} values instead of {}",
                    computed.len(),
                    testcase.expected.len()
                ),
            ));
        }
        // error relative to the largest reference value of the case
        let scale = testcase
            .expected
            .iter()
            .fold(0.0_f64, |m, v| m.max(v.abs()))
            .max(f64::MIN_POSITIVE);
        let relative_error = computed
            .iter()
            .zip(&testcase.expected)
            .fold(0.0_f64, |m, (g, w)| m.max((g - w).abs() / scale));

        if relative_error <= self.config.max_acceptable_error {
            Ok(relative_error)
        } else {
            Err(make_failure(relative_error, format!("{computed:?}")))
        }
    }
}

// Helper enums and structs

#[derive(Debug, Clone)]
enum ParameterCompatibilityLevel {
    Identical,
    Compatible(Vec<ParameterDifference>),
    Incompatible(Vec<ParameterDifference>),
}

#[derive(Debug, Clone)]
struct BehaviorTestCase {
    name: String,
    description: String,
    /// The numbers SciPy 1.17.0 returned for the call named in `description`
    expected: Vec<f64>,
}

impl CompatibilityReport {
    /// Print a summary of the compatibility report
    pub fn print_summary(&self) {
        println!("=== SciPy Compatibility Report ===");
        println!(
            "Overall Compatibility Score: {:.1}%",
            self.compatibility_score * 100.0
        );
        println!();

        println!("API Coverage:");
        println!(
            "  Functions covered: {}/{}",
            self.api_coverage.covered_functions, self.api_coverage.total_scipy_functions
        );
        println!(
            "  Coverage rate: {:.1}%",
            self.api_coverage.covered_functions as f64
                / self.api_coverage.total_scipy_functions as f64
                * 100.0
        );
        println!();

        println!("Behavior Validation:");
        println!("  Tests passed: {}", self.behavior_validation.tests_passed);
        println!("  Tests failed: {}", self.behavior_validation.tests_failed);
        if self.behavior_validation.tests_failed > 0 {
            println!(
                "  Max error: {:.2e}",
                self.behavior_validation.max_relative_error
            );
        }
        println!();

        if !self.missing_features.is_empty() {
            println!("Critical Missing Features:");
            for feature in &self.missing_features {
                if feature.priority == FeaturePriority::Critical {
                    println!("  - {}: {}", feature.feature_name, feature.description);
                }
            }
            println!();
        }

        if !self.recommendations.is_empty() {
            println!("Recommendations:");
            for (i, rec) in self.recommendations.iter().enumerate() {
                println!("  {}. {}", i + 1, rec);
            }
        }
    }

    /// Get compatibility level as string
    pub fn compatibility_level(&self) -> &'static str {
        match self.compatibility_score {
            s if s >= 0.95 => "Excellent",
            s if s >= 0.90 => "Very Good",
            s if s >= 0.80 => "Good",
            s if s >= 0.70 => "Fair",
            s if s >= 0.60 => "Poor",
            _ => "Very Poor",
        }
    }
}

/// Create a default compatibility checker
#[allow(dead_code)]
pub fn create_compatibility_checker() -> SciPyCompatibilityChecker {
    SciPyCompatibilityChecker::new(CompatibilityConfig::default())
}

/// Run a quick compatibility assessment
#[allow(dead_code)]
pub fn quick_compatibility_check() -> InterpolateResult<f64> {
    let mut checker = create_compatibility_checker();
    let report = checker.run_full_analysis()?;
    Ok(report.compatibility_score)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_compatibility_checker_creation() {
        let checker = create_compatibility_checker();
        assert_eq!(checker.config.numerical_tolerance, 1e-12);
    }

    #[test]
    fn test_quick_compatibility_check() {
        let score = quick_compatibility_check().expect("Operation failed");
        assert!((0.0..=1.0).contains(&score));
        // The score is computed from the API table (about a quarter of the names verified
        // against SciPy, another quarter present but unverified), the parameter differences and
        // the behaviour checks, so it reflects partial parity.
        assert!(score > 0.4, "Expected score > 0.4, got: {}", score);
        assert!(
            score < 0.9,
            "A partial implementation must not score {score}"
        );
    }

    #[test]
    fn test_behavior_validation_compares_with_scipy_values() {
        // Every behaviour check runs this crate's code and compares with numbers SciPy 1.17.0
        // returned for the same call (see `generate_test_cases`): all of them must pass, and
        // the reported error is a measured one.
        let checker = create_compatibility_checker();
        let results = checker
            .validate_behavior()
            .expect("behavior validation should succeed");

        assert_eq!(results.tests_passed, 7, "{:?}", results.failed_tests);
        assert_eq!(results.tests_failed, 0, "{:?}", results.failed_tests);
        assert!(
            results.max_relative_error <= checker.config.max_acceptable_error,
            "real max relative error {} exceeded tolerance",
            results.max_relative_error
        );
    }

    #[test]
    fn test_api_table_is_consistent() {
        let table = SciPyCompatibilityChecker::api_table();
        let mut names: Vec<&str> = table.iter().map(|e| e.scipy_name).collect();
        names.sort_unstable();
        names.dedup();
        assert_eq!(names.len(), table.len(), "every SciPy name is listed once");
        for e in table {
            match e.status {
                ApiStatus::Verified => {
                    assert!(
                        e.scirs2_item.is_some() && e.reference_test.is_some(),
                        "{}",
                        e.scipy_name
                    )
                }
                ApiStatus::Present => {
                    assert!(
                        e.scirs2_item.is_some() && e.reference_test.is_none(),
                        "{}",
                        e.scipy_name
                    )
                }
                ApiStatus::Absent => assert!(e.scirs2_item.is_none(), "{}", e.scipy_name),
            }
        }
        let mut checker = create_compatibility_checker();
        let report = checker.run_full_analysis().expect("analysis failed");
        let coverage = &report.api_coverage;
        assert_eq!(coverage.total_scipy_functions, table.len());
        assert_eq!(
            coverage.covered_functions
                + coverage.partially_covered_functions
                + coverage.missing_functions.len(),
            table.len()
        );
    }

    #[test]
    fn test_compatibility_report_methods() {
        let mut checker = create_compatibility_checker();
        let report = checker.run_full_analysis().expect("Operation failed");

        let level = report.compatibility_level();
        assert!(matches!(
            level,
            "Excellent" | "Very Good" | "Good" | "Fair" | "Poor" | "Very Poor"
        ));

        // Test print summary doesn't panic
        report.print_summary();
    }
}
