//! Common kernel of the truncated gamma and the truncated beta distribution.
//!
//! In the variable `ln x` (gamma) or `ln(x / (1 - x))` (beta) the logarithm of either density is
//! concave for all shape parameters, with a known peak. Everything is measured from the point
//! `x0` of `[lower, upper]` where the density in that variable is largest. Masses are integrals
//! relative to the density at `x0`, so an interval deep in a tail (whose mass underflows, or is
//! lost in `F(upper) - F(lower)`) and a very narrow interval are treated like any other.

use super::special::{integrate_peaked, ScaledIntegral};

/// The base distribution
#[derive(Debug, Clone, Copy)]
pub(super) enum Family {
    /// Gamma distribution with shape and rate
    Gamma { shape: f64, rate: f64 },
    /// Beta distribution with its two shape parameters
    Beta { a: f64, b: f64 },
}

impl Family {
    /// The peak of the density in the transformed variable
    fn peak(self) -> f64 {
        match self {
            Family::Gamma { shape, rate } => shape / rate,
            Family::Beta { a, b } => a / (a + b),
        }
    }
}

/// A gamma or beta distribution restricted to `[lower, upper]`
#[derive(Debug, Clone)]
pub(super) struct TruncatedKernel {
    family: Family,
    lower: f64,
    upper: f64,
    /// Reference point; the transformed variable `s` is 0 there
    x0: f64,
    s_lower: f64,
    s_upper: f64,
    total: ScaledIntegral,
}

impl TruncatedKernel {
    /// `None` if the mass of the interval cannot be represented relative to its largest density
    pub(super) fn new(family: Family, lower: f64, upper: f64) -> Option<Self> {
        let mut kernel = Self {
            family,
            lower,
            upper,
            x0: family.peak().max(lower).min(upper),
            s_lower: 0.0,
            s_upper: 0.0,
            total: ScaledIntegral {
                ln_scale: 0.0,
                value: 1.0,
            },
        };
        // A peak at the very end of the beta support has no finite transformed coordinate
        if let Family::Beta { .. } = family {
            kernel.x0 = kernel.x0.clamp(f64::MIN_POSITIVE, 1.0 - 0.5 * f64::EPSILON);
        }
        if !(kernel.x0 > 0.0 && kernel.x0.is_finite()) {
            return None;
        }
        kernel.s_lower = kernel.to_s(lower);
        kernel.s_upper = kernel.to_s(upper);
        kernel.total = kernel.mass(kernel.s_lower, kernel.s_upper);
        (kernel.total.value > 0.0 && kernel.total.value.is_finite()).then_some(kernel)
    }

    /// Transformed coordinate relative to `x0`
    fn to_s(&self, x: f64) -> f64 {
        let ratio = (x - self.x0) / self.x0;
        match self.family {
            Family::Gamma { .. } => ratio.ln_1p(),
            Family::Beta { .. } => ratio.ln_1p() - ((self.x0 - x) / (1.0 - self.x0)).ln_1p(),
        }
    }

    /// `x - x0` for a transformed coordinate
    fn offset(&self, s: f64) -> f64 {
        match self.family {
            Family::Gamma { .. } => self.x0 * s.exp_m1(),
            Family::Beta { .. } => {
                let y0 = 1.0 - self.x0;
                if s > 0.0 {
                    let shrink = (-s).exp_m1();
                    -self.x0 * y0 * shrink / (1.0 + y0 * shrink)
                } else {
                    let growth = s.exp_m1();
                    self.x0 * y0 * growth / (1.0 + self.x0 * growth)
                }
            }
        }
    }

    /// Logarithm of the density in the transformed variable, relative to `x0`
    fn exponent(&self, s: f64) -> f64 {
        match self.family {
            Family::Gamma { shape, rate } => {
                if s == f64::NEG_INFINITY {
                    s
                } else {
                    shape * s - rate * self.x0 * s.exp_m1()
                }
            }
            Family::Beta { a, b } => {
                let y0 = 1.0 - self.x0;
                if s > 0.0 {
                    -b * s - (a + b) * (y0 * (-s).exp_m1()).ln_1p()
                } else {
                    a * s - (a + b) * (self.x0 * s.exp_m1()).ln_1p()
                }
            }
        }
    }

    fn weighted(&self, weight: impl Fn(f64) -> f64, lo: f64, hi: f64) -> ScaledIntegral {
        integrate_peaked(|s| self.exponent(s), weight, lo, hi, 0.0)
    }

    fn mass(&self, lo: f64, hi: f64) -> ScaledIntegral {
        self.weighted(|_| 1.0, lo, hi)
    }

    /// Log-density at `x`
    pub(super) fn ln_pdf(&self, x: f64) -> f64 {
        if x.is_nan() {
            return x;
        }
        if !(x >= self.lower && x <= self.upper) || x == f64::INFINITY {
            return f64::NEG_INFINITY;
        }
        let y0 = 1.0 - self.x0;
        // (shape - 1) ln(x / x0) and its limit at the end of the support
        let power = |shape: f64, ln_ratio: f64| {
            if shape == 1.0 {
                0.0
            } else {
                (shape - 1.0) * ln_ratio
            }
        };
        let ln_ratio = ((x - self.x0) / self.x0).ln_1p();
        let ln_density = match self.family {
            Family::Gamma { shape, rate } => {
                power(shape, ln_ratio) - rate * (x - self.x0) - self.x0.ln()
            }
            Family::Beta { a, b } => {
                power(a, ln_ratio) + power(b, ((self.x0 - x) / y0).ln_1p()) - (self.x0 * y0).ln()
            }
        };
        ln_density - self.total.ln()
    }

    /// Mass between the lower bound and `x`
    pub(super) fn cdf(&self, x: f64) -> f64 {
        if x.is_nan() {
            return x;
        }
        if x <= self.lower {
            return 0.0;
        }
        if x >= self.upper {
            return 1.0;
        }
        self.mass(self.s_lower, self.to_s(x))
            .ratio(self.total)
            .min(1.0)
    }

    /// The `x` with `cdf(x) = p`
    pub(super) fn quantile(&self, p: f64) -> f64 {
        if p <= 0.0 {
            return self.lower;
        }
        if p >= 1.0 {
            return self.upper;
        }
        (self.x0 + self.offset(self.transformed_quantile(p))).clamp(self.lower, self.upper)
    }

    /// The quantile for `0 < p < 1` in the transformed variable relative to `x0`
    fn transformed_quantile(&self, p: f64) -> f64 {
        // The logarithm of either tail mass is concave in s, for which Newton's method is
        // safe; the smaller tail is the one that determines x accurately.
        let from_below = p <= 0.5;
        let ln_target = if from_below { p } else { 1.0 - p }.ln();
        let (mut low, mut high) = (self.s_lower, self.s_upper);
        let mut s = 0.0;
        if !(s > low && s < high) {
            // The peak is at a bound: the mass per unit density is the width of the decay
            let guess = if high > 0.0 { 0.5 } else { -0.5 } * self.total.value;
            s = if guess > low && guess < high {
                guess
            } else {
                0.5 * (low + high)
            };
        }
        for _ in 0..200 {
            let tail = if from_below {
                self.mass(self.s_lower, s)
            } else {
                self.mass(s, self.s_upper)
            };
            let excess = (tail.ratio(self.total)).ln() - ln_target;
            // The lower tail grows with s, the upper one falls
            if (excess > 0.0) == from_below {
                high = s;
            } else {
                low = s;
            }
            let hazard = (self.exponent(s) - tail.ln()).exp();
            let step = if from_below { excess } else { -excess } / hazard;
            let mut next = s - step;
            // The step squares an error this small, so nothing is left but rounding
            if excess.abs() <= 1e-13 {
                s = next.max(low).min(high);
                break;
            }
            if !(next > low && next < high) {
                next = match (low.is_finite(), high.is_finite()) {
                    (true, true) => 0.5 * (low + high),
                    (true, false) => low + low.abs().max(1.0),
                    (false, true) => high - high.abs().max(1.0),
                    (false, false) => 0.0,
                };
            }
            let moved = (next - s).abs();
            s = next;
            if moved <= 2.0 * f64::EPSILON * s.abs() {
                break;
            }
        }
        s
    }

    /// Mean and variance
    pub(super) fn moments(&self) -> (f64, f64) {
        let (lo, hi) = (self.s_lower, self.s_upper);
        let shift = self.weighted(|s| self.offset(s), lo, hi).ratio(self.total);
        let variance = self
            .weighted(|s| (self.offset(s) - shift).powi(2), lo, hi)
            .ratio(self.total);
        ((self.x0 + shift).clamp(self.lower, self.upper), variance)
    }
}

/// The quantile of the whole beta distribution for `0 < p < 1`
pub(super) fn beta_quantile(a: f64, b: f64, p: f64) -> Option<f64> {
    TruncatedKernel::new(Family::Beta { a, b }, 0.0, 1.0).map(|kernel| kernel.quantile(p))
}

/// The quantile of the F distribution for `0 < p < 1`
///
/// `Z = d1 X / (d1 X + d2)` has the distribution Beta(d1/2, d2/2), with a peak at
/// `d1 / (d1 + d2)`, where X is 1. The transformed variable is the logarithm of the odds of Z
/// relative to the peak, and so that of X.
pub(super) fn f_quantile(d1: f64, d2: f64, p: f64) -> Option<f64> {
    let family = Family::Beta {
        a: 0.5 * d1,
        b: 0.5 * d2,
    };
    let kernel = TruncatedKernel::new(family, 0.0, 1.0)?;
    Some(kernel.transformed_quantile(p).exp())
}
