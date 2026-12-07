//! Beta function and related implementations

use crate::error::{SpecialError, SpecialResult};
use crate::validation;
use scirs2_core::numeric::{Float, FromPrimitive};
use std::fmt::{Debug, Display};

use super::core::{betaln, gammaln};
use super::real_kernels::{beta_general, from_f64, to_f64};

/// Helper to convert f64 constants to generic Float type
#[inline(always)]
fn const_f64<F: Float + FromPrimitive>(value: f64) -> F {
    F::from(value).expect("Failed to convert constant to target float type")
}

/// Beta function with comprehensive mathematical foundation and enhanced numerical stability.
///
/// ## Mathematical Theory
///
/// The **Beta function** B(a,b), also known as the **Euler integral of the first kind**,
/// is a fundamental special function closely related to the gamma function and central
/// to probability theory, statistics, and combinatorics.
///
/// ### Primary Definition
///
/// **Integral Definition**:
/// ```text
/// B(a,b) = ∫₀¹ t^(a-1) (1-t)^(b-1) dt,    Re(a) > 0, Re(b) > 0
/// ```
///
/// This integral representation provides the most intuitive understanding of the function's
/// geometric and probabilistic interpretation.
///
/// ### Fundamental Relationships
///
/// **1. Gamma Function Relationship**:
/// ```text
/// B(a,b) = Γ(a)Γ(b)/Γ(a+b)
/// ```
/// **Proof Outline**: Transform the gamma integrals using substitution t = u/(1+u) and
/// apply Fubini's theorem to the double integral.
///
/// **2. Symmetry Property**:
/// ```text
/// B(a,b) = B(b,a)
/// ```
/// **Proof**: Direct from integral definition using substitution u = 1-t.
///
/// **3. Recurrence Relations**:
/// ```text
/// B(a,b+1) = [b/(a+b)] · B(a,b)
/// B(a+1,b) = [a/(a+b)] · B(a,b)
/// (a+b)B(a,b) = a·B(a+1,b) + b·B(a,b+1)
/// ```
///
/// ## Algorithm and accuracy
///
/// Computed in double precision and rounded to `F`.  For a, b < 10:
/// Γ(a) · Γ(b) / Γ(a + b), ordered so that nothing overflows early and with
/// the rounding of a + b corrected to first order.  Otherwise the Stirling
/// form B = exp[(a − ½) ln(a/c) − (b − ½) ln(1 + a/b) − ½ ln c + ½ ln 2π +
/// δ(a) + δ(b) − δ(c)] (c = a + b, δ the Stirling correction; for a < 10 the
/// factor Γ(a) is used directly), whose exponent is assembled in double-double
/// arithmetic: large arguments neither overflow nor lose the ~|ln B|·ε a plain
/// exp(ln B) would.  Both arguments subnormal: B = 1/a + 1/b (+∞).
///
/// Negative non-integer arguments (SciPy returns Γ(a)Γ(b)/Γ(a + b) there
/// too): reflection to a beta function of positive arguments,
/// B(a, b) = π / (sin(πa) b B(1 − a, a + b)) (a < 0 < a + b),
/// sin(π(a + b))/sin(πa) · B(b, 1 − a − b) (a + b < 0 < b), or
/// π sin(π(a + b)) / (sin πa sin πb (1 − a − b) B(1 − a, 1 − b)) (a, b < 0),
/// with the rounding of 1 − a, a + b, … corrected to first order.
///
/// Measured against mpmath (`tests/gamma_reference.rs`): relative error
/// ≤ 4e-15 for positive arguments from 1e-300 to 1e300 and for the negative
/// non-integer arguments of the test table, e.g.
/// B(200, 200) = 9.713217247611182e-122 and B(1e5, 0.5) = 5.6049982e-3.
///
/// # Arguments
///
/// * `a` - First parameter (any real number)
/// * `b` - Second parameter (any real number)
///
/// # Returns
///
/// * Γ(a)Γ(b)/Γ(a + b) as type F; ±0 where a + b is a pole of Γ
/// * At a pole n = 0, −1, −2, … of Γ(a) (checked first) or Γ(b), SciPy's
///   (Cephes) convention: (−1)^m B(1 − n − m, m) if the other argument m is
///   an integer with 1 − n − m > 0, otherwise +∞ (−∞ for odd m ≤ 0)
/// * NaN for NaN, and for an infinite argument paired with a non-positive one
///
/// # Examples
///
/// ```
/// use scirs2_special::beta;
///
/// // Standard cases
/// assert!((beta(2.0f64, 3.0f64) - 1.0/12.0).abs() < 1e-16);
/// assert!((beta(1.0f64, 1.0f64) - 1.0).abs() < 1e-16);
/// // large arguments
/// let v: f64 = beta(200.0, 200.0);
/// assert!((v / 9.713_217_247_611_182e-122 - 1.0).abs() < 4e-15);
/// let w: f64 = beta(1e5, 0.5);
/// assert!((w / 5.604_998_222_641_328e-3 - 1.0).abs() < 4e-15);
/// // negative non-integer argument: B(-1/2, 2) = Γ(-1/2) Γ(2) / Γ(3/2) = -4
/// assert!((beta(-0.5f64, 2.0) / -4.0 - 1.0).abs() < 4e-15);
/// ```
pub fn beta<F: Float + FromPrimitive + Debug + std::ops::AddAssign>(a: F, b: F) -> F {
    from_f64(beta_general(to_f64(a), to_f64(b)))
}

/// Beta function with full error handling and validation.
///
/// This is the safe version of the beta function that returns a Result type
/// with comprehensive error handling and validation.
///
/// # Arguments
///
/// * `a` - First parameter (must be positive)
/// * `b` - Second parameter (must be positive)
///
/// # Returns
///
/// * `Ok(beta(a, b))` if computation is successful
/// * `Err(SpecialError)` if there's a domain error or computation failure
///
/// # Examples
///
/// ```
/// use scirs2_special::beta_safe;
///
/// // Valid inputs
/// let result = beta_safe(2.0, 3.0);
/// assert!(result.is_ok());
///
/// // Domain error for negative input
/// let result = beta_safe(-1.0, 2.0);
/// assert!(result.is_err());
/// ```
#[allow(dead_code)]
pub fn beta_safe<F>(a: F, b: F) -> SpecialResult<F>
where
    F: Float + FromPrimitive + Debug + Display + std::ops::AddAssign,
{
    // Validate inputs
    validation::check_positive(a, "a")?;
    validation::check_positive(b, "b")?;

    // Use the existing beta implementation
    let result = beta(a, b);

    // Validate output
    if result.is_nan() {
        return Err(SpecialError::ComputationError(format!(
            "Beta function computation failed for a = {a}, b = {b}"
        )));
    }

    Ok(result)
}

/// Incomplete beta function with enhanced numerical stability.
///
/// Computes the incomplete beta function B(x; a, b) = ∫₀ˣ t^(a-1) (1-t)^(b-1) dt
///
/// # Arguments
///
/// * `x` - Upper limit of integration (0 ≤ x ≤ 1)
/// * `a` - First parameter (must be positive)
/// * `b` - Second parameter (must be positive)
///
/// # Returns
///
/// * Result containing the incomplete beta function value B(x; a, b)
///
/// # Examples
///
/// ```
/// use scirs2_special::betainc;
///
/// let x = 0.5f64;
/// let a = 2.0f64;
/// let b = 3.0f64;
///
/// let inc_beta = betainc(x, a, b).expect("Test/example failed");
/// assert!(inc_beta > 0.0 && inc_beta.is_finite());
/// ```
pub fn betainc<
    F: Float + FromPrimitive + Debug + std::ops::AddAssign + std::ops::SubAssign + std::ops::MulAssign,
>(
    x: F,
    a: F,
    b: F,
) -> SpecialResult<F> {
    if x < F::zero() || x > F::one() {
        return Err(SpecialError::DomainError(format!(
            "x must be in [0, 1], got {x:?}"
        )));
    }

    if a <= F::zero() || b <= F::zero() {
        return Err(SpecialError::DomainError(format!(
            "a and b must be positive, got a={a:?}, b={b:?}"
        )));
    }

    // Special cases
    if x == F::zero() {
        return Ok(F::zero());
    }

    if x == F::one() {
        return Ok(beta(a, b));
    }

    let a_f64 = a.to_f64().expect("Test/example failed");
    let b_f64 = b.to_f64().expect("Test/example failed");

    // Specific case for a=1 or b=1
    if (a_f64 - 1.0).abs() < 1e-14 {
        // For a=1, B(x; 1, b) = (1-(1-x)^b)/b
        return Ok((F::one() - (F::one() - x).powf(b)) / b);
    }

    if (b_f64 - 1.0).abs() < 1e-14 {
        // For b=1, B(x; a, 1) = x^a/a
        return Ok(x.powf(a) / a);
    }

    // Use the regularized incomplete beta function for better numerical stability
    let bt = beta(a, b);
    let reg_inc_beta = betainc_regularized(x, a, b)?;

    // Avoid potential overflow/underflow
    if bt.is_infinite() || reg_inc_beta.is_infinite() {
        // Compute logarithmically
        let log_bt = betaln(a, b);
        let log_reg_inc_beta = (reg_inc_beta + const_f64::<F>(1e-100)).ln();

        if (log_bt + log_reg_inc_beta)
            < F::from(std::f64::MAX.ln() * 0.9).expect("Failed to convert to target float type")
        {
            return Ok((log_bt + log_reg_inc_beta).exp());
        } else {
            return Ok(F::infinity());
        }
    }

    Ok(bt * reg_inc_beta)
}

/// Regularized incomplete beta function with improved numerical stability.
///
/// The regularized incomplete beta function is defined as:
///
/// I(x; a, b) = B(x; a, b) / B(a, b)
///
/// This implementation features enhanced handling of:
/// - Extreme parameter values
/// - Improved convergence of continued fraction evaluation
/// - Better handling of near-boundary values of x
///
/// # Arguments
///
/// * `x` - Upper limit of integration (0 ≤ x ≤ 1)
/// * `a` - First parameter (must be positive)
/// * `b` - Second parameter (must be positive)
///
/// # Returns
///
/// * Result of regularized incomplete beta function I(x; a, b)
///
/// # Examples
///
/// ```
/// use scirs2_special::betainc_regularized;
///
/// let x = 0.5;
/// let a = 2.0;
/// let b = 2.0;
///
/// // For a=b=2, I(0.5; 2, 2) = 0.5
/// let reg_inc_beta = betainc_regularized(x, a, b).expect("Test/example failed");
/// assert!((reg_inc_beta - 0.5f64).abs() < 1e-10f64);
/// ```
#[allow(dead_code)]
pub fn betainc_regularized<
    F: Float + FromPrimitive + Debug + std::ops::AddAssign + std::ops::SubAssign + std::ops::MulAssign,
>(
    x: F,
    a: F,
    b: F,
) -> SpecialResult<F> {
    if x < F::zero() || x > F::one() {
        return Err(SpecialError::DomainError(format!(
            "x must be in [0, 1], got {x:?}"
        )));
    }

    if a <= F::zero() || b <= F::zero() {
        return Err(SpecialError::DomainError(format!(
            "a and b must be positive, got a={a:?}, b={b:?}"
        )));
    }

    // Special cases
    if x == F::zero() {
        return Ok(F::zero());
    }

    if x == F::one() {
        return Ok(F::one());
    }

    // Enhanced handling of near-boundary values
    let epsilon = const_f64::<F>(1e-14);
    if x < epsilon {
        // For x very close to 0: I(x; a, b) ≈ (x^a)/a·B(a,b) + O(x^(a+1))
        return Ok(x.powf(a) / (a * beta(a, b)));
    }

    if x > F::one() - epsilon {
        // For x very close to 1: I(x; a, b) ≈ 1 - (1-x)^b/b·B(a,b) + O((1-x)^(b+1))
        return Ok(F::one() - (F::one() - x).powf(b) / (b * beta(a, b)));
    }

    let a_f64 = a.to_f64().expect("Test/example failed");
    let b_f64 = b.to_f64().expect("Test/example failed");
    let x_f64 = x.to_f64().expect("Test/example failed");

    // Direct computation for a=1 case (which is just the CDF of Beta(1,b) distribution)
    if (a_f64 - 1.0).abs() < 1e-14 {
        return Ok(F::one() - (F::one() - x).powf(b));
    }

    // Direct computation for a=2 case
    if (a_f64 - 2.0).abs() < 1e-14 {
        // For I(x, 2, b), we have a simple formula
        return Ok(F::one() - (F::one() - x).powf(b) * (F::one() + b * x));
    }

    // Use transformation for better numerical stability
    // Following Numerical Recipes: use direct formula when x < (a+1)/(a+b+2)
    // Otherwise use the symmetry relationship I(x;a,b) = 1 - I(1-x;b,a)
    let threshold = (a + F::one()) / (a + b + const_f64::<F>(2.0));

    if x < threshold {
        improved_continued_fraction_betainc(x, a, b)
    } else {
        let result = F::one() - improved_continued_fraction_betainc(F::one() - x, b, a)?;
        Ok(result)
    }
}

/// Inverse of the regularized incomplete beta function with enhanced numerical stability.
///
/// For given y, a, b, computes x such that betainc_regularized(x, a, b) = y.
///
/// This implementation features enhanced handling of:
/// - Edge cases (y = 0, y = 1)
/// - Special parameter values (a=1, b=1, a=b)
/// - Improved search bounds and convergence
/// - Better handling of extreme parameter values
///
/// # Arguments
///
/// * `y` - Target value (0 ≤ y ≤ 1)
/// * `a` - First parameter (must be positive)
/// * `b` - Second parameter (must be positive)
///
/// # Returns
///
/// * Value x such that betainc_regularized(x, a, b) = y
///
/// # Examples
///
/// ```
/// use scirs2_special::betaincinv;
///
/// let a = 2.0f64;
/// let b = 3.0f64;
/// let y = 0.5f64;
///
/// // Find x where the regularized incomplete beta function equals 0.5
/// let x = betaincinv(y, a, b).expect("Test/example failed");
/// assert!((x - 0.38).abs() < 1e-2);
/// ```
#[allow(dead_code)]
pub fn betaincinv<
    F: Float + FromPrimitive + Debug + std::ops::AddAssign + std::ops::SubAssign + std::ops::MulAssign,
>(
    y: F,
    a: F,
    b: F,
) -> SpecialResult<F> {
    if y < F::zero() || y > F::one() {
        return Err(SpecialError::DomainError(format!(
            "y must be in [0, 1], got {y:?}"
        )));
    }

    if a <= F::zero() || b <= F::zero() {
        return Err(SpecialError::DomainError(format!(
            "a and b must be positive, got a={a:?}, b={b:?}"
        )));
    }

    // Special cases
    if y == F::zero() {
        return Ok(F::zero());
    }

    if y == F::one() {
        return Ok(F::one());
    }

    // Handle symmetric case where a = b
    let a_f64 = a.to_f64().expect("Test/example failed");
    let b_f64 = b.to_f64().expect("Test/example failed");

    if (a_f64 - b_f64).abs() < 1e-14 && y.to_f64().expect("Failed to convert to f64") == 0.5 {
        return Ok(const_f64::<F>(0.5));
    }

    // Special cases for common parameter values
    if (a_f64 - 1.0).abs() < 1e-14 {
        // For a=1, I(x; 1, b) = 1 - (1-x)^b
        // So x = 1 - (1-y)^(1/b)
        return Ok(F::one() - (F::one() - y).powf(F::one() / b));
    }

    if (b_f64 - 1.0).abs() < 1e-14 {
        // For b=1, I(x; a, 1) = x^a
        // So x = y^(1/a)
        return Ok(y.powf(F::one() / a));
    }

    // Enhanced initial guess
    let mut x = improved_initial_guess(y, a, b);

    // Now improve the estimate using a hybrid algorithm:
    // 1. First use a robust search method to get close
    // 2. Then switch to Newton's method for faster convergence

    // Step 1: Use a modified bisection-secant method to get close
    let tolerance = const_f64::<F>(1e-10);
    let mut low = const_f64::<F>(0.0);
    let mut high = F::one();

    // Maximum iterations to prevent infinite loops
    let max_iter = 50;

    for _ in 0..max_iter {
        // Evaluate I(x; a, b) - y
        let i_x = match betainc_regularized(x, a, b) {
            Ok(val) => val - y,
            Err(_) => {
                // If there's a numerical issue, adjust x and try again
                x = (low + high) / const_f64::<F>(2.0);
                continue;
            }
        };

        // Check if we're close enough
        if i_x.abs() < tolerance {
            return Ok(x);
        }

        // Update bounds and estimate
        if i_x > F::zero() {
            high = x;
        } else {
            low = x;
        }

        // Update estimate using a combination of bisection and secant methods
        // This keeps the robustness of bisection while gaining some speed from secant
        if high - low < const_f64::<F>(0.1) {
            // Near convergence, use bisection for safety
            x = (low + high) / const_f64::<F>(2.0);
        } else {
            // Otherwise, use a more aggressive approach
            // Use a weighted average that favors the side with smaller function value
            let i_low = match betainc_regularized(low, a, b) {
                Ok(val) => (val - y).abs(),
                Err(_) => F::one(), // If error, don't favor this direction
            };

            let i_high = match betainc_regularized(high, a, b) {
                Ok(val) => (val - y).abs(),
                Err(_) => F::one(), // If error, don't favor this direction
            };

            // Weight based on function values (smaller value gets more weight)
            let weight_low = i_high / (i_low + i_high);
            let weight_high = i_low / (i_low + i_high);

            x = low * weight_low + high * weight_high;

            // Safety check to make sure x remains in bounds
            if x <= low || x >= high {
                x = (low + high) / const_f64::<F>(2.0);
            }
        }
    }

    // Final check: if we've reached here, we've used all iterations
    // Check if our current estimate is close enough
    if let Ok(val) = betainc_regularized(x, a, b) {
        if (val - y).abs() < const_f64::<F>(1e-8) {
            return Ok(x);
        }
    }

    // If not converged but we're close, return our best estimate with a warning
    Err(SpecialError::ComputationError(format!(
        "Failed to fully converge finding x where I(x; {a:?}, {b:?}) = {y:?}. Best estimate: {x:?}"
    )))
}

/// Improved continued fraction for regularized incomplete beta function
fn improved_continued_fraction_betainc<
    F: Float + FromPrimitive + Debug + std::ops::MulAssign + std::ops::AddAssign,
>(
    x: F,
    a: F,
    b: F,
) -> SpecialResult<F> {
    let max_iterations = 300; // Increased for difficult cases
    let epsilon = const_f64::<F>(1e-15);

    // Compute the leading factor with care to avoid overflow
    let factor_exp = a * x.ln() + b * (F::one() - x).ln() - betaln(a, b);

    // Only exponentiate if it won't overflow
    let factor = if factor_exp
        < F::from(std::f64::MAX.ln() * 0.9).expect("Failed to convert to target float type")
    {
        factor_exp.exp()
    } else {
        return Ok(F::infinity());
    };

    // Initialize variables for Lentz's algorithm with beta function specific initialization
    // Following Numerical Recipes approach
    let mut c = const_f64::<F>(1.0);
    let mut d = const_f64::<F>(1.0) - (a + b) * x / (a + const_f64::<F>(1.0));
    if d.abs() < const_f64::<F>(1e-30) {
        d = const_f64::<F>(1e-30);
    }
    d = const_f64::<F>(1.0) / d;
    let mut h = d;

    for m in 1..max_iterations {
        let m_f = F::from(m).expect("Failed to convert to float");
        let m2 = F::from(2 * m).expect("Failed to convert to float");

        // Calculate a_m
        let a_m = m_f * (b - m_f) * x / ((a + m2 - F::one()) * (a + m2));

        // Apply a_m to the recurrence with safeguards
        d = F::one() / (F::one() + a_m * d);
        if d.abs() < const_f64::<F>(1e-30) {
            d = const_f64::<F>(1e-30); // Avoid division by zero
        }

        c = F::one() + a_m / c;
        if c.abs() < const_f64::<F>(1e-30) {
            c = const_f64::<F>(1e-30); // Avoid division by zero
        }

        h = h * d * c;

        // Calculate b_m
        let b_m = -(a + m_f) * (a + b + m_f) * x / ((a + m2) * (a + m2 + F::one()));

        // Apply b_m to the recurrence with safeguards
        d = F::one() / (F::one() + b_m * d);
        if d.abs() < const_f64::<F>(1e-30) {
            d = const_f64::<F>(1e-30); // Avoid division by zero
        }

        c = F::one() + b_m / c;
        if c.abs() < const_f64::<F>(1e-30) {
            c = const_f64::<F>(1e-30); // Avoid division by zero
        }

        let del = d * c;
        h *= del;

        // Check for convergence with increased robustness
        if (del - F::one()).abs() < epsilon {
            return Ok(factor * h / a);
        }

        // Additional convergence check for difficult cases
        if m > 50 && (del - F::one()).abs() < const_f64::<F>(1e-10) {
            return Ok(factor * h / a);
        }
    }

    // If we didn't converge but got close enough, return the result with a warning
    // In case of difficult convergence, use a more flexible criterion
    Err(SpecialError::ComputationError(format!(
        "Failed to fully converge for x={x:?}, a={a:?}, b={b:?}. Consider using a different approach."
    )))
}

/// Improved initial guess for the inverse regularized incomplete beta function.
/// This function provides a better starting point for numerical methods.
#[allow(dead_code)]
fn improved_initial_guess<F: Float + FromPrimitive>(y: F, a: F, b: F) -> F {
    let a_f64 = a.to_f64().expect("Test/example failed");
    let b_f64 = b.to_f64().expect("Test/example failed");
    let y_f64 = y.to_f64().expect("Test/example failed");

    // For symmetric beta distribution with a = b
    if (a_f64 - b_f64).abs() < 1e-8 {
        // Handle case where regularized incomplete beta is symmetric
        return F::from(y_f64).expect("Failed to convert to float");
    }

    // Use mean of beta distribution as a starting point
    let mean = a_f64 / (a_f64 + b_f64);

    // Adjust based on y's position relative to the mean
    if y_f64 > mean {
        // For y > mean, use an adjusted estimate that recognizes
        // the regularized incomplete beta function rises more quickly near 1
        let t = (-2.0 * (1.0 - y_f64).ln()).sqrt();
        let x = 1.0 - (b_f64 / (a_f64 + b_f64 * t)) / (1.0 + (1.0 - mean) * t);
        F::from(x.clamp(0.05, 0.95)).expect("Failed to convert to target float type")
    } else {
        // For y < mean, use an adjusted estimate that recognizes
        // the regularized incomplete beta function rises more slowly near 0
        let t = (-2.0 * y_f64.ln()).sqrt();
        let x = (a_f64 / (b_f64 + a_f64 * t)) / (1.0 + mean * t);
        F::from(x.clamp(0.05, 0.95)).expect("Failed to convert to target float type")
    }
}
