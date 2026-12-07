//! Maximum-a-posteriori estimation of the covariance parameters (overall
//! length scale, signal variance, nugget).
//!
//! The objective is the log marginal likelihood of the data plus the log
//! prior densities of the free parameters.  It is maximized over a box in
//! the logarithms of the parameters: a coarse grid first, then Nelder–Mead
//! from the best grid point, restarted until it stops improving.

use super::{EnhancedKrigingFloat, ParameterPrior};
use crate::error::{InterpolateError, InterpolateResult};

/// Covariance parameters that the estimation works on
#[derive(Debug, Clone, Copy)]
pub(super) struct Hyper<F> {
    /// Geometric mean of the length scales
    pub(super) length_scale: F,
    pub(super) sigma_sq: F,
    pub(super) nugget: F,
}

/// Priors of the three covariance parameters
#[derive(Debug, Clone)]
pub(super) struct HyperPriors<F: EnhancedKrigingFloat> {
    pub(super) length_scale: ParameterPrior<F>,
    pub(super) sigma_sq: ParameterPrior<F>,
    pub(super) nugget: ParameterPrior<F>,
}

/// Sizes of the data that the default search box is built from
#[derive(Debug, Clone, Copy)]
pub(super) struct DataScales<F> {
    /// Largest distance between two sample points for unit length scales
    pub(super) diameter: F,
    /// Sample variance of the values (1 if they are constant)
    pub(super) variance: F,
}

fn constant<F: EnhancedKrigingFloat>(value: f64) -> F {
    F::from_f64(value).unwrap_or_else(F::one)
}

/// Check the parameters of a prior of a positive quantity
pub(super) fn validate_prior<F: EnhancedKrigingFloat>(
    prior: &ParameterPrior<F>,
    name: &str,
    zero_allowed: bool,
) -> InterpolateResult<()> {
    let positive = |v: F| v.is_finite() && v > F::zero();
    let ok = match *prior {
        ParameterPrior::Uniform(low, high) => {
            low.is_finite() && high.is_finite() && low >= F::zero() && high > low
        }
        ParameterPrior::Normal(mean, std) => mean.is_finite() && positive(std),
        ParameterPrior::Gamma(shape, scale) | ParameterPrior::InverseGamma(shape, scale) => {
            positive(shape) && positive(scale)
        }
        ParameterPrior::Fixed(value) => positive(value) || (zero_allowed && value == F::zero()),
    };
    if ok {
        Ok(())
    } else {
        Err(InterpolateError::invalid_input(format!(
            "invalid prior for {name}: {prior:?} (uniform bounds need 0 <= low < high; a normal \
             prior a positive standard deviation; gamma and inverse-gamma priors positive shape \
             and scale; a fixed value must be positive)"
        )))
    }
}

/// Logarithm of the prior density at `x > 0`, up to an additive constant
/// (`-inf` outside the support)
pub(super) fn log_prior<F: EnhancedKrigingFloat>(prior: &ParameterPrior<F>, x: F) -> F {
    let two = F::one() + F::one();
    match *prior {
        ParameterPrior::Uniform(low, high) => {
            if x >= low && x <= high {
                F::zero()
            } else {
                F::neg_infinity()
            }
        }
        ParameterPrior::Normal(mean, std) => -(x - mean) * (x - mean) / (two * std * std),
        ParameterPrior::Gamma(shape, scale) => (shape - F::one()) * x.ln() - x / scale,
        ParameterPrior::InverseGamma(shape, scale) => -(shape + F::one()) * x.ln() - scale / x,
        ParameterPrior::Fixed(_) => F::zero(),
    }
}

/// Search interval of a free parameter, `None` for a fixed one.
///
/// A uniform prior is searched on its support.  The other priors are
/// searched on the data-driven default interval, widened to cover the bulk
/// of the prior.
fn search_interval<F: EnhancedKrigingFloat>(
    prior: &ParameterPrior<F>,
    default_low: F,
    default_high: F,
) -> Option<(F, F)> {
    let floor = default_low * constant(1e-3);
    let (low, high) = match *prior {
        ParameterPrior::Fixed(_) => return None,
        ParameterPrior::Uniform(low, high) => (low.max(floor), high),
        ParameterPrior::Normal(mean, std) => {
            let reach = constant::<F>(6.0) * std;
            (
                default_low.min((mean - reach).max(floor)),
                default_high.max(mean + reach),
            )
        }
        ParameterPrior::Gamma(shape, scale) => {
            let upper = (shape + constant::<F>(10.0) * shape.sqrt() + constant(10.0)) * scale;
            (
                default_low.min((scale * constant(1e-3)).max(floor)),
                default_high.max(upper),
            )
        }
        ParameterPrior::InverseGamma(shape, scale) => {
            let mode = scale / (shape + F::one());
            (
                default_low.min((mode * constant(1e-2)).max(floor)),
                default_high.max(mode * constant(1e2)),
            )
        }
    };
    Some((low, high.max(low)))
}

/// Nelder–Mead maximization of `f` on a box, from `start` with the given
/// initial steps.  Returns the best point and its value.
fn nelder_mead<F, G>(
    f: &mut G,
    start: &[F],
    start_value: F,
    steps: &[F],
    bounds: &[(F, F)],
    max_iterations: usize,
) -> (Vec<F>, F)
where
    F: EnhancedKrigingFloat,
    G: FnMut(&[F]) -> F,
{
    let k = start.len();
    let two = F::one() + F::one();
    let half = F::one() / two;
    let clamp = |x: &mut [F]| {
        for (v, &(low, high)) in x.iter_mut().zip(bounds.iter()) {
            *v = v.max(low).min(high);
        }
    };
    let tolerance = F::epsilon().sqrt() / constant(16.0);

    // simplex[i] = (point, value), kept sorted from best to worst
    let mut simplex: Vec<(Vec<F>, F)> = Vec::with_capacity(k + 1);
    simplex.push((start.to_vec(), start_value));
    for i in 0..k {
        let mut x = start.to_vec();
        // step towards the interior of the box
        x[i] = if x[i] + steps[i] <= bounds[i].1 {
            x[i] + steps[i]
        } else {
            x[i] - steps[i]
        };
        clamp(&mut x);
        let value = f(&x);
        simplex.push((x, value));
    }
    let by_value = |a: &(Vec<F>, F), b: &(Vec<F>, F)| {
        b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal)
    };

    for _ in 0..max_iterations {
        simplex.sort_by(by_value);
        let spread = simplex.iter().skip(1).fold(F::zero(), |m, (x, _)| {
            x.iter()
                .zip(simplex[0].0.iter())
                .fold(m, |m, (&a, &b)| m.max((a - b).abs()))
        });
        if spread < tolerance {
            break;
        }
        let worst = simplex[k].clone();
        let mut centroid = vec![F::zero(); k];
        for (x, _) in simplex.iter().take(k) {
            for (c, &v) in centroid.iter_mut().zip(x.iter()) {
                *c += v;
            }
        }
        let count = F::from_usize(k).unwrap_or_else(F::one);
        for c in centroid.iter_mut() {
            *c /= count;
        }
        let along = |t: F| {
            let mut x: Vec<F> = centroid
                .iter()
                .zip(worst.0.iter())
                .map(|(&c, &w)| c + t * (c - w))
                .collect();
            clamp(&mut x);
            x
        };

        let reflected = along(F::one());
        let reflected_value = f(&reflected);
        if reflected_value > simplex[0].1 {
            let expanded = along(two);
            let expanded_value = f(&expanded);
            simplex[k] = if expanded_value > reflected_value {
                (expanded, expanded_value)
            } else {
                (reflected, reflected_value)
            };
            continue;
        }
        if reflected_value > simplex[k - 1].1 {
            simplex[k] = (reflected, reflected_value);
            continue;
        }
        let contracted = if reflected_value > worst.1 {
            along(half)
        } else {
            along(-half)
        };
        let contracted_value = f(&contracted);
        if contracted_value > worst.1.max(reflected_value) {
            simplex[k] = (contracted, contracted_value);
            continue;
        }
        // shrink towards the best point
        let best = simplex[0].0.clone();
        for entry in simplex.iter_mut().skip(1) {
            for (v, &b) in entry.0.iter_mut().zip(best.iter()) {
                *v = b + half * (*v - b);
            }
            entry.1 = f(&entry.0);
        }
    }
    simplex.sort_by(by_value);
    let (point, value) = simplex.swap_remove(0);
    (point, value)
}

/// Maximize `log marginal likelihood + log priors` over the free
/// parameters.
///
/// `log_likelihood` returns `None` where the model cannot be fitted (the
/// covariance matrix is not positive definite to working precision).
pub(super) fn maximize_posterior<F, G>(
    priors: &HyperPriors<F>,
    start: Hyper<F>,
    scales: DataScales<F>,
    log_likelihood: G,
) -> InterpolateResult<Hyper<F>>
where
    F: EnhancedKrigingFloat,
    G: Fn(&Hyper<F>) -> Option<F>,
{
    validate_prior(&priors.length_scale, "the length scale", false)?;
    validate_prior(&priors.sigma_sq, "sigma_sq", false)?;
    validate_prior(&priors.nugget, "the nugget", true)?;

    let fixed_or = |prior: &ParameterPrior<F>, fallback: F| match *prior {
        ParameterPrior::Fixed(value) => value,
        _ => fallback,
    };
    let base = Hyper {
        length_scale: fixed_or(&priors.length_scale, start.length_scale),
        sigma_sq: fixed_or(&priors.sigma_sq, start.sigma_sq),
        nugget: fixed_or(&priors.nugget, start.nugget),
    };

    let intervals = [
        search_interval(
            &priors.length_scale,
            scales.diameter * constant(1e-3),
            scales.diameter * constant(1e2),
        ),
        search_interval(
            &priors.sigma_sq,
            scales.variance * constant(1e-6),
            scales.variance * constant(1e4),
        ),
        search_interval(
            &priors.nugget,
            scales.variance * constant(1e-12),
            scales.variance * constant(1e2),
        ),
    ];
    // (parameter index, bounds of its logarithm)
    let free: Vec<(usize, (F, F))> = intervals
        .iter()
        .enumerate()
        .filter_map(|(index, interval)| interval.map(|(low, high)| (index, (low.ln(), high.ln()))))
        .collect();
    if free.is_empty() {
        return Ok(base);
    }
    let bounds: Vec<(F, F)> = free.iter().map(|&(_, b)| b).collect();
    let k = free.len();

    let unpack = |x: &[F]| {
        let mut hyper = base;
        for (&(index, _), &log_value) in free.iter().zip(x.iter()) {
            let value = log_value.exp();
            match index {
                0 => hyper.length_scale = value,
                1 => hyper.sigma_sq = value,
                _ => hyper.nugget = value,
            }
        }
        hyper
    };
    let mut objective = |x: &[F]| -> F {
        let hyper = unpack(x);
        let prior = log_prior(&priors.length_scale, hyper.length_scale)
            + log_prior(&priors.sigma_sq, hyper.sigma_sq)
            + log_prior(&priors.nugget, hyper.nugget);
        if prior == F::neg_infinity() || prior.is_nan() {
            return F::neg_infinity();
        }
        match log_likelihood(&hyper) {
            Some(value) if value.is_finite() => value + prior,
            _ => F::neg_infinity(),
        }
    };

    // coarse grid over the box
    let per_axis = [17_usize, 9, 6][k - 1];
    let spacing: Vec<F> = bounds
        .iter()
        .map(|&(low, high)| (high - low) / F::from_usize(per_axis - 1).unwrap_or_else(F::one))
        .collect();
    let mut best_point = vec![F::zero(); k];
    let mut best_value = F::neg_infinity();
    let mut index = vec![0_usize; k];
    loop {
        let x: Vec<F> = (0..k)
            .map(|i| bounds[i].0 + spacing[i] * F::from_usize(index[i]).unwrap_or_else(F::zero))
            .collect();
        let value = objective(&x);
        if value > best_value {
            best_value = value;
            best_point = x;
        }
        let mut axis = 0;
        while axis < k {
            index[axis] += 1;
            if index[axis] < per_axis {
                break;
            }
            index[axis] = 0;
            axis += 1;
        }
        if axis == k {
            break;
        }
    }
    if best_value == F::neg_infinity() {
        return Err(InterpolateError::ComputationError(
            "no admissible covariance parameters: the covariance matrix is not positive \
             definite anywhere in the search box"
                .to_string(),
        ));
    }

    // local refinement, restarted with a fresh simplex while it improves
    let mut steps: Vec<F> = spacing.iter().map(|&s| s / (F::one() + F::one())).collect();
    for _ in 0..4 {
        let (point, value) = nelder_mead(
            &mut objective,
            &best_point,
            best_value,
            &steps,
            &bounds,
            250 * k,
        );
        let gain = value - best_value;
        if value > best_value {
            best_value = value;
            best_point = point;
        }
        if gain.is_nan() || gain <= F::epsilon() * constant(64.0) * best_value.abs().max(F::one()) {
            break;
        }
        for (step, &(low, high)) in steps.iter_mut().zip(bounds.iter()) {
            *step = (high - low) * constant(1e-3);
        }
    }
    Ok(unpack(&best_point))
}
