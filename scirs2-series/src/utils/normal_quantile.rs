//! Exact two-sided standard-normal critical values.
//!
//! Every forecast / confidence interval in this crate that needs a normal
//! multiplier goes through these helpers, which delegate to the accurate
//! inverse kernel `scirs2_core::numeric::erf::norm_isf` (relative error below
//! 3e-16).
//!
//! The helpers have **no sentinel**: a level outside the open interval `(0, 1)`
//! (including NaN, infinities and percentages such as `95.0`) yields `None`.
//! Each caller decides how to report that: routines returning a `Result` reject
//! the input with an error naming the parameter and its value (see
//! [`open_unit_message`]); routines whose return type cannot carry an error
//! return NaN bounds and say so in their rustdoc.

use crate::error::{Result, TimeSeriesError};
use scirs2_core::numeric::erf::{erfinv, norm_isf};
use scirs2_core::numeric::{Float, FromPrimitive};

/// Two-sided 95 % critical value `Φ⁻¹(0.975)` (mpmath 1.3.0:
/// `mp.sqrt(2) * erfinv(mpf('0.95'))` = 1.9599639845400542320).
pub(crate) const Z_95: f64 = 1.959_963_984_540_054_2;

/// `true` iff `x` lies strictly inside `(0, 1)` (NaN and infinities are outside).
pub(crate) fn in_open_unit(x: f64) -> bool {
    x > 0.0 && x < 1.0
}

/// Error text for a level / significance parameter outside `(0, 1)`; names the value.
///
/// Callers pair it with the error variant their neighbouring validation uses.
pub(crate) fn open_unit_message(name: &str, value: f64) -> String {
    format!("{name} must lie in the open interval (0, 1), got {value}")
}

/// Two-sided critical value `z = Φ⁻¹(1 - alpha / 2)` for the significance level `alpha`
/// (for example `alpha = 0.05` gives `1.959963984540054`).
///
/// `None` unless `0 < alpha < 1`.
pub(crate) fn z_two_sided(alpha: f64) -> Option<f64> {
    if !in_open_unit(alpha) {
        return None;
    }
    if alpha > 0.5 {
        // Near-zero quantile: `1 - alpha` is exact here and `erfinv` keeps full relative accuracy.
        return Some(std::f64::consts::SQRT_2 * erfinv(1.0 - alpha));
    }
    Some(norm_isf(alpha / 2.0))
}

/// Two-sided critical value `z = Φ⁻¹((1 + confidence) / 2)` for a confidence level such as `0.95`.
///
/// `None` unless `0 < confidence < 1`.
pub(crate) fn z_critical(confidence: f64) -> Option<f64> {
    if !in_open_unit(confidence) {
        return None;
    }
    if confidence < 0.5 {
        // Φ⁻¹((1 + c) / 2) = √2 · erfinv(c): full relative accuracy for tiny levels.
        return Some(std::f64::consts::SQRT_2 * erfinv(confidence));
    }
    z_two_sided(1.0 - confidence)
}

/// [`z_critical`] converted to the caller's float type (`None` also if not representable).
pub(crate) fn z_critical_as<F: Float + FromPrimitive>(confidence: f64) -> Option<F> {
    z_critical(confidence).and_then(F::from_f64)
}

/// [`z_two_sided`] converted to the caller's float type (`None` also if not representable).
pub(crate) fn z_two_sided_as<F: Float + FromPrimitive>(alpha: f64) -> Option<F> {
    z_two_sided(alpha).and_then(F::from_f64)
}

/// [`Z_95`] in the caller's float type.
pub(crate) fn z_95_as<F: Float + FromPrimitive>() -> F {
    F::from_f64(Z_95).unwrap_or_else(F::nan)
}

/// [`z_critical`] for a `Result`-returning caller: `Err(InvalidInput)` naming `name` and its value.
pub(crate) fn z_critical_checked(name: &str, confidence: f64) -> Result<f64> {
    z_critical(confidence)
        .ok_or_else(|| TimeSeriesError::InvalidInput(open_unit_message(name, confidence)))
}

/// [`z_critical_checked`] in the caller's float type.
pub(crate) fn z_critical_checked_as<F: Float + FromPrimitive>(
    name: &str,
    confidence: f64,
) -> Result<F> {
    let z = z_critical_checked(name, confidence)?;
    F::from_f64(z).ok_or_else(|| {
        TimeSeriesError::NumericalInstability(format!("z-score {z} is not representable"))
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    // python3 -c "from mpmath import mp, mpf, erfinv; mp.dps = 50;
    //   print(mp.nstr(mp.sqrt(2) * erfinv(1 - mpf(a)), 20))"  (mpmath 1.3.0), a = 0.05, 0.01, 0.2, 1e-12
    #[test]
    fn z_two_sided_matches_mpmath() {
        let cases: [(f64, f64); 4] = [
            (0.05, 1.9599639845400542),
            (0.01, 2.5758293035489008),
            (0.2, 1.2815515655446004),
            (1e-12, 7.1305068481713245),
        ];
        for (alpha, want) in cases {
            let got = z_two_sided(alpha).expect("alpha is inside (0, 1)");
            assert!(
                ((got - want) / want).abs() < 1e-12,
                "alpha={alpha}: got {got}, want {want}"
            );
        }
        assert_eq!(Z_95, 1.9599639845400542);
    }

    #[test]
    fn invalid_levels_have_no_value() {
        let bad = [
            0.0,
            -3.0,
            1.0,
            7.0,
            95.0,
            f64::NAN,
            f64::INFINITY,
            f64::NEG_INFINITY,
        ];
        for x in bad {
            assert!(z_critical(x).is_none(), "z_critical({x})");
            assert!(z_two_sided(x).is_none(), "z_two_sided({x})");
            assert!(z_critical_as::<f64>(x).is_none());
            assert!(z_two_sided_as::<f32>(x).is_none());
            let err = z_critical_checked("level", x).expect_err("must reject");
            assert!(err.to_string().contains(&format!("{x}")), "{err}");
            assert!(err.to_string().contains("level"), "{err}");
        }
        assert!(z_critical(0.95).is_some());
        assert!(z_critical_checked_as::<f32>("level", 0.95).is_ok());
    }

    // mpmath 1.3.0: sqrt(2) * erfinv(mpf(1e-6)) = 1.2533141373158283114e-6 (tiny level: no cancellation)
    #[test]
    fn z_critical_is_accurate_for_tiny_and_extreme_levels() {
        let got = z_critical(1e-6).expect("inside (0, 1)");
        assert!(
            ((got - 1.2533141373158283e-6) / 1.2533141373158283e-6).abs() < 1e-12,
            "got {got}"
        );
        // sqrt(2) * erfinv(0.999999) = 4.8916384756929317718
        let got = z_critical(0.999999).expect("inside (0, 1)");
        assert!(
            ((got - 4.891638475692932) / 4.891638475692932).abs() < 1e-12,
            "got {got}"
        );
        // alpha > 1/2: z_two_sided(0.9) = sqrt(2) * erfinv(0.1) = 0.125661346855074
        let got = z_two_sided(0.9).expect("inside (0, 1)");
        assert!(
            ((got - 0.125661346855074) / 0.125661346855074).abs() < 1e-12,
            "got {got}"
        );
    }
}
