//! Polynomial trend bases for universal kriging.
//!
//! A trend basis is a list of monomials `x₁^a₁ ⋯ x_d^a_d`.  The model works
//! with the same monomials of the normalized coordinates
//! `t_i = (x_i − c_i) / h_i` (`c_i` the midpoint and `h_i` the half-width of
//! the sample points along coordinate `i`): they span the same polynomial
//! space, so predictions do not change, but the trend matrix stays well
//! conditioned when the coordinates are far from the origin or badly
//! scaled.  [`TrendBasis::raw_coefficients`] converts coefficients back to
//! the monomials of the original coordinates.

use super::{EnhancedKrigingFloat, TrendFunction};
use crate::error::{InterpolateError, InterpolateResult};
use scirs2_core::ndarray::{Array2, ArrayView1};

/// Largest number of trend functions accepted (a full polynomial of high
/// degree in many dimensions is a mistake, not a model)
const MAX_TREND_FUNCTIONS: usize = 4096;

/// Monomial basis of a trend function, with the normalization of the
/// coordinates it is evaluated in
#[derive(Debug, Clone)]
pub(crate) struct TrendBasis<F> {
    /// Exponent vector of every basis monomial, in the documented order
    exponents: Vec<Vec<usize>>,
    /// Midpoint of the sample points along each coordinate
    centre: Vec<F>,
    /// Half-width of the sample points along each coordinate (1 if zero)
    half_width: Vec<F>,
}

/// Exponent vectors of the monomials of `trend` in `n_dims` coordinates.
///
/// * `Constant` — `1`
/// * `Linear` — `1, x₁, …, x_d`
/// * `Quadratic` — `1, x₁, …, x_d`, then `x_i x_j` for `i ≤ j`, row by row
/// * `Custom(n)` — every monomial of total degree at most `n`, exponent
///   vectors in ascending lexicographic order (first coordinate slowest)
pub(super) fn exponent_vectors(
    trend: TrendFunction,
    n_dims: usize,
) -> InterpolateResult<Vec<Vec<usize>>> {
    let zero = vec![0_usize; n_dims];
    let unit = |i: usize| {
        let mut e = vec![0_usize; n_dims];
        e[i] = 1;
        e
    };
    match trend {
        TrendFunction::Constant => Ok(vec![zero]),
        TrendFunction::Linear => {
            let mut out = vec![zero];
            out.extend((0..n_dims).map(unit));
            Ok(out)
        }
        TrendFunction::Quadratic => {
            let mut out = vec![zero];
            out.extend((0..n_dims).map(unit));
            for i in 0..n_dims {
                for j in i..n_dims {
                    let mut e = vec![0_usize; n_dims];
                    e[i] += 1;
                    e[j] += 1;
                    out.push(e);
                }
            }
            Ok(out)
        }
        TrendFunction::Custom(degree) => {
            let mut out = Vec::new();
            let mut current = vec![0_usize; n_dims];
            push_exponents(&mut out, &mut current, 0, degree)?;
            Ok(out)
        }
    }
}

/// Depth-first enumeration of the exponent vectors of total degree at most
/// `remaining`, coordinate `dim` onwards
fn push_exponents(
    out: &mut Vec<Vec<usize>>,
    current: &mut Vec<usize>,
    dim: usize,
    remaining: usize,
) -> InterpolateResult<()> {
    if dim == current.len() {
        if out.len() >= MAX_TREND_FUNCTIONS {
            return Err(InterpolateError::invalid_input(format!(
                "the polynomial trend has more than {MAX_TREND_FUNCTIONS} terms"
            )));
        }
        out.push(current.clone());
        return Ok(());
    }
    for power in 0..=remaining {
        current[dim] = power;
        push_exponents(out, current, dim + 1, remaining - power)?;
    }
    current[dim] = 0;
    Ok(())
}

/// `base^power` by repeated multiplication (exact for the small powers of a
/// trend basis, and defined for a zero base)
fn int_power<F: EnhancedKrigingFloat>(base: F, power: usize) -> F {
    let mut value = F::one();
    for _ in 0..power {
        value *= base;
    }
    value
}

/// Binomial coefficient as a float
fn binomial<F: EnhancedKrigingFloat>(n: usize, k: usize) -> F {
    let k = k.min(n - k);
    let mut value = F::one();
    for i in 0..k {
        let numerator = F::from_usize(n - i).unwrap_or_else(F::one);
        let denominator = F::from_usize(i + 1).unwrap_or_else(F::one);
        value = value * numerator / denominator;
    }
    value
}

impl<F: EnhancedKrigingFloat> TrendBasis<F> {
    /// Basis of `trend` for the given sample points
    pub(crate) fn new(trend: TrendFunction, points: &Array2<F>) -> InterpolateResult<Self> {
        let n_dims = points.ncols();
        let exponents = exponent_vectors(trend, n_dims)?;
        let two = F::one() + F::one();
        let mut centre = Vec::with_capacity(n_dims);
        let mut half_width = Vec::with_capacity(n_dims);
        for column in points.columns() {
            let low = column.iter().fold(F::infinity(), |m, &v| m.min(v));
            let high = column.iter().fold(F::neg_infinity(), |m, &v| m.max(v));
            // low / 2 + high / 2 cannot overflow
            centre.push(low / two + high / two);
            let half = high / two - low / two;
            half_width.push(if half > F::zero() && half.is_finite() {
                half
            } else {
                F::one()
            });
        }
        Ok(Self {
            exponents,
            centre,
            half_width,
        })
    }

    /// Number of basis functions
    pub(crate) fn len(&self) -> usize {
        self.exponents.len()
    }

    /// The basis monomials of the normalized coordinates at `x`
    pub(crate) fn normalized(&self, x: &ArrayView1<F>) -> Vec<F> {
        let t: Vec<F> = x
            .iter()
            .zip(self.centre.iter().zip(self.half_width.iter()))
            .map(|(&v, (&c, &h))| (v - c) / h)
            .collect();
        self.exponents
            .iter()
            .map(|e| {
                e.iter()
                    .zip(t.iter())
                    .fold(F::one(), |acc, (&power, &base)| {
                        acc * int_power(base, power)
                    })
            })
            .collect()
    }

    /// The basis monomials of the original coordinates at `x`
    pub(super) fn raw(&self, x: &ArrayView1<F>) -> Vec<F> {
        self.exponents
            .iter()
            .map(|e| {
                e.iter()
                    .zip(x.iter())
                    .fold(F::one(), |acc, (&power, &base)| {
                        acc * int_power(base, power)
                    })
            })
            .collect()
    }

    /// Matrix of the raw monomials at every sample point (one row per point)
    pub(super) fn raw_matrix(&self, points: &Array2<F>) -> Array2<F> {
        let mut out = Array2::zeros((points.nrows(), self.len()));
        for (i, row) in points.rows().into_iter().enumerate() {
            for (j, value) in self.raw(&row).into_iter().enumerate() {
                out[[i, j]] = value;
            }
        }
        out
    }

    /// Matrix of the normalized monomials at every sample point
    pub(super) fn normalized_matrix(&self, points: &Array2<F>) -> Array2<F> {
        let mut out = Array2::zeros((points.nrows(), self.len()));
        for (i, row) in points.rows().into_iter().enumerate() {
            for (j, value) in self.normalized(&row).into_iter().enumerate() {
                out[[i, j]] = value;
            }
        }
        out
    }

    /// The matrix `T` with `raw coefficients = T · normalized coefficients`.
    ///
    /// `∏ ((x_i − c_i) / h_i)^a_i = Σ_{b ≤ a} ∏ C(a_i, b_i) (−c_i)^(a_i − b_i)
    /// / h_i^a_i · ∏ x_i^b_i`; every basis used here contains the exponent
    /// vector `b` with each `a` it contains.
    pub(crate) fn to_raw_matrix(&self) -> InterpolateResult<Array2<F>> {
        let p = self.len();
        let n_dims = self.centre.len();
        let mut out = Array2::zeros((p, p));
        for (column, a) in self.exponents.iter().enumerate() {
            // every b with 0 <= b_i <= a_i, by a mixed-radix counter
            let mut b = vec![0_usize; n_dims];
            loop {
                let mut factor = F::one();
                for i in 0..n_dims {
                    factor = factor
                        * binomial::<F>(a[i], b[i])
                        * int_power(-self.centre[i], a[i] - b[i])
                        / int_power(self.half_width[i], a[i]);
                }
                let row = self.exponents.iter().position(|e| *e == b).ok_or_else(|| {
                    InterpolateError::ComputationError(
                        "the trend basis is not closed under lowering exponents".to_string(),
                    )
                })?;
                out[[row, column]] += factor;

                let mut i = 0;
                loop {
                    if i == n_dims {
                        break;
                    }
                    if b[i] < a[i] {
                        b[i] += 1;
                        break;
                    }
                    b[i] = 0;
                    i += 1;
                }
                if i == n_dims {
                    break;
                }
            }
        }
        Ok(out)
    }

    /// `ln |det T|` of [`TrendBasis::to_raw_matrix`]: `T` is triangular in a
    /// suitable order with diagonal `∏ h_i^(−a_i)`
    pub(super) fn log_abs_det_to_raw(&self) -> F {
        let mut total = F::zero();
        for e in &self.exponents {
            for (&power, &half) in e.iter().zip(self.half_width.iter()) {
                if power > 0 {
                    let power = F::from_usize(power).unwrap_or_else(F::one);
                    total -= power * half.ln();
                }
            }
        }
        total
    }
}
