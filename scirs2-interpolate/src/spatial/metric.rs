//! Distance functions of the exact spatial trees.
//!
//! A [`Metric`] together with optional per-coordinate scales defines the distance
//!
//! ```text
//! Euclidean         sqrt( sum_k (s_k (a_k - b_k))^2 )
//! SquaredEuclidean  sum_k (s_k (a_k - b_k))^2                 (not a metric: no triangle inequality)
//! Manhattan         sum_k |s_k (a_k - b_k)|
//! Chebyshev         max_k |s_k (a_k - b_k)|
//! Minkowski(p)      ( sum_k |s_k (a_k - b_k)|^p )^(1/p)       (p > 0)
//! ```
//!
//! The sums run in coordinate order starting from `0`, the products are evaluated as
//! `(a_k - b_k) * s_k`; with unit scales the product is exact, so the unscaled Euclidean distance
//! is `sqrt(sum (a_k - b_k)^2)` bit for bit.  Every tree prunes with a lower bound computed by the
//! *same* operations on the distance from the query to a bounding box, and floating point
//! rounding is monotone, so the bound never exceeds the computed distance of a point inside the
//! box: the searches are exact, not "exact up to a tolerance".  (For `Minkowski(p)` with a `p`
//! other than 1 the final `powf(1/p)` is assumed to be monotone, which holds for the platform
//! `libm` in practice but is not guaranteed by IEEE 754.)

use crate::error::{InterpolateError, InterpolateResult};
use scirs2_core::numeric::{Float, NumCast};

/// The distance function of a [`KdTree`](super::KdTree); see the module documentation for the
/// formulas.  `Euclidean` is the default of every constructor that does not take a metric.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Metric {
    /// `sqrt(sum d^2)` (SciPy `p = 2`)
    Euclidean,
    /// `sum d^2`: the reported distance is the squared Euclidean distance (radius queries take a
    /// squared radius).  Not a metric, but the searches remain exact.
    SquaredEuclidean,
    /// `sum |d|` (SciPy `p = 1`)
    Manhattan,
    /// `max |d|` (SciPy `p = inf`)
    Chebyshev,
    /// `(sum |d|^p)^(1/p)` for a finite `p > 0` (SciPy `p = p`)
    Minkowski(f64),
}

/// A metric bound to a dimension and to per-coordinate scales.
#[derive(Debug, Clone)]
pub(crate) struct Kernel<F> {
    metric: Metric,
    scales: Vec<F>,
    p: F,
    inv_p: F,
}

impl<F: Float> Kernel<F> {
    /// Validates metric and scales (`scales` empty means unit scales).
    pub(crate) fn new(metric: Metric, dim: usize, scales: &[F]) -> InterpolateResult<Self> {
        let scales = if scales.is_empty() {
            vec![F::one(); dim]
        } else if scales.len() == dim {
            scales.to_vec()
        } else {
            return Err(InterpolateError::DimensionMismatch(format!(
                "{} scales given for {dim}-dimensional points",
                scales.len()
            )));
        };
        if scales.iter().any(|s| !s.is_finite() || *s <= F::zero()) {
            return Err(InterpolateError::InvalidValue(
                "Scales must be finite and positive".to_string(),
            ));
        }
        let (p, inv_p) = match metric {
            Metric::Minkowski(p) => {
                if !p.is_finite() || p <= 0.0 {
                    return Err(InterpolateError::InvalidValue(
                        "Minkowski exponent must be finite and positive".to_string(),
                    ));
                }
                let p_f = <F as NumCast>::from(p).ok_or_else(|| {
                    InterpolateError::InvalidValue(
                        "Minkowski exponent is not representable in the float type".to_string(),
                    )
                })?;
                (p_f, F::one() / p_f)
            }
            _ => (F::one(), F::one()),
        };
        Ok(Self {
            metric,
            scales,
            p,
            inv_p,
        })
    }

    pub(crate) fn metric(&self) -> Metric {
        self.metric
    }

    pub(crate) fn scales(&self) -> &[F] {
        &self.scales
    }

    /// Contribution of coordinate `k` with coordinate difference `diff` (sign irrelevant).
    #[inline]
    fn term(&self, k: usize, diff: F) -> F {
        let u = diff * self.scales[k];
        match self.metric {
            Metric::Euclidean | Metric::SquaredEuclidean => u * u,
            Metric::Manhattan | Metric::Chebyshev => u.abs(),
            Metric::Minkowski(_) => u.abs().powf(self.p),
        }
    }

    #[inline]
    fn combine(&self, acc: F, term: F) -> F {
        match self.metric {
            Metric::Chebyshev => {
                if term > acc {
                    term
                } else {
                    acc
                }
            }
            _ => acc + term,
        }
    }

    /// Turns the accumulated value into the reported distance.
    #[inline]
    fn finish(&self, acc: F) -> F {
        match self.metric {
            Metric::Euclidean => acc.sqrt(),
            Metric::Minkowski(_) => acc.powf(self.inv_p),
            Metric::SquaredEuclidean | Metric::Manhattan | Metric::Chebyshev => acc,
        }
    }

    /// Reported distance between two points of the kernel's dimension.
    pub(crate) fn distance(&self, a: &[F], b: &[F]) -> F {
        let mut acc = F::zero();
        for k in 0..a.len().min(b.len()) {
            acc = self.combine(acc, self.term(k, a[k] - b[k]));
        }
        self.finish(acc)
    }

    /// Reported lower bound of the distance from `query` to any point of the box
    /// `[low, high]` (componentwise).
    pub(crate) fn box_distance(&self, query: &[F], low: &[F], high: &[F]) -> F {
        let mut acc = F::zero();
        for k in 0..query.len() {
            let gap = if query[k] < low[k] {
                low[k] - query[k]
            } else if query[k] > high[k] {
                query[k] - high[k]
            } else {
                F::zero()
            };
            acc = self.combine(acc, self.term(k, gap));
        }
        self.finish(acc)
    }

    /// Extent of a box in distance units along coordinate `k` (used to choose a split axis).
    pub(crate) fn extent(&self, k: usize, low: F, high: F) -> F {
        (high - low) * self.scales[k]
    }
}
