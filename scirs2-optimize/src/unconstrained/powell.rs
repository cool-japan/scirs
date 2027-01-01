//! Powell's method for unconstrained optimization

use crate::error::OptimizeError;
use crate::unconstrained::descent::{
    below_rounding, norm, Problem, CONVERGED, MAX_EVALUATIONS, MAX_ITERATIONS,
};
use crate::unconstrained::result::OptimizeResult;
use crate::unconstrained::Options;
use scirs2_core::ndarray::{Array1, ArrayView1};

/// Relative accuracy with which the place of a minimum can be told from values alone
const PLACE_ACCURACY: f64 = 1.5e-8;

/// Implements Powell's method for unconstrained optimization with optional bounds support
///
/// Powell, "An efficient method for finding the minimum of a function of several variables
/// without calculating derivatives", Comput. J. 7, 1964. The method stops only when a round with
/// the coordinate axes as directions brings nothing more: the directions that it has collected
/// can become dependent, or can all lead out of the box.
#[allow(dead_code)]
pub fn minimize_powell<F, S>(
    mut fun: F,
    x0: Array1<f64>,
    options: &Options,
) -> Result<OptimizeResult<S>, OptimizeError>
where
    F: FnMut(&ArrayView1<f64>) -> S,
    S: Into<f64> + Clone,
{
    let mut value = |x: &ArrayView1<f64>| fun(x).into();
    let mut problem = Problem::new(&mut value, None, None, options.bounds.as_ref(), options.eps);
    let mut x = problem.start(x0)?;
    let n = x.len();
    let mut f = problem.value(&x);
    if !f.is_finite() {
        return Err(OptimizeError::ComputationError(
            "Initial function value is not finite".to_string(),
        ));
    }

    let axes = || -> Vec<Array1<f64>> {
        (0..n)
            .map(|i| {
                let mut axis = Array1::zeros(n);
                axis[i] = 1.0;
                axis
            })
            .collect()
    };
    let mut directions = axes();
    let mut only_axes = true;
    let mut nit = 0;

    let (success, message) = loop {
        if nit >= options.max_iter {
            break (false, MAX_ITERATIONS);
        }
        if options.max_fev.is_some_and(|limit| problem.nfev >= limit) {
            break (false, MAX_EVALUATIONS);
        }
        nit += 1;
        let (x_old, f_old) = (x.clone(), f);
        let mut largest = (0.0, 0);
        for (i, direction) in directions.iter().enumerate() {
            let before = f;
            (x, f) = minimize_along(&mut problem, &x, f, direction);
            if before - f > largest.0 {
                largest = (before - f, i);
            }
        }

        let moved = &x - &x_old;
        let step = norm(&moved);
        let decrease = f_old - f;
        let small_step = step <= options.xtol.max(10.0 * PLACE_ACCURACY) * (1.0 + norm(&x));
        if below_rounding(decrease, f) || (small_step && decrease <= options.ftol * (1.0 + f.abs()))
        {
            if only_axes {
                break (true, CONVERGED);
            }
            directions = axes();
            only_axes = true;
            continue;
        }

        // Powell's test whether the direction of the whole round is worth to be kept: only if
        // the function goes on to fall along it, and the round was not the work of one
        // direction.
        let beyond = problem.projected(&x + &moved);
        let f_beyond = problem.value(&beyond);
        if f_beyond < f_old {
            let left = 2.0 * (f_old - 2.0 * f + f_beyond) * (f_old - f - largest.0).powi(2);
            if left < largest.0 * (f_old - f_beyond).powi(2) {
                (x, f) = minimize_along(&mut problem, &x, f, &moved);
                directions.remove(largest.1);
                directions.push(moved / step);
                only_axes = false;
            }
        }
    };

    let nfev = problem.nfev + 1;
    let final_fun = fun(&x.view());
    Ok(OptimizeResult {
        x,
        fun: final_fun,
        nit,
        func_evals: nfev,
        nfev,
        success,
        message: message.to_string(),
        jacobian: None,
        hessian: None,
    })
}

/// The multiples of `direction` that stay in the box
fn line_bounds(problem: &Problem<'_>, x: &Array1<f64>, direction: &Array1<f64>) -> (f64, f64) {
    let (mut low, mut high) = (f64::NEG_INFINITY, f64::INFINITY);
    for i in 0..x.len() {
        let (lower, upper) = problem.limits(i);
        if direction[i] != 0.0 {
            let ends = ((lower - x[i]) / direction[i], (upper - x[i]) / direction[i]);
            low = low.max(ends.0.min(ends.1));
            high = high.min(ends.0.max(ends.1));
        }
    }
    (low.min(0.0), high.max(0.0))
}

/// One-dimensional minimization along `x + α·direction`
///
/// The result is never worse than the start.
fn minimize_along(
    problem: &mut Problem<'_>,
    x: &Array1<f64>,
    f_x: f64,
    direction: &Array1<f64>,
) -> (Array1<f64>, f64) {
    let length = norm(direction);
    let (low, high) = line_bounds(problem, x, direction);
    if length == 0.0 || low >= high {
        return (x.clone(), f_x);
    }
    let resolution = PLACE_ACCURACY * (1.0 + norm(x)) / length;
    let mut best = (0.0, f_x);
    let mut phi = |alpha: f64| {
        let value = problem.value(&problem.projected(x + &(direction * alpha)));
        let value = if value.is_nan() { f64::INFINITY } else { value };
        if value < best.1 {
            best = (alpha, value);
        }
        value
    };

    // Look for three points of which the middle one is the lowest.
    let mut step = 1.0 / length.max(f64::MIN_POSITIVE);
    let mut bracket = None;
    while step > resolution {
        let (left, right) = ((-step).max(low), step.min(high));
        let f_right = if right > 0.0 {
            phi(right)
        } else {
            f64::INFINITY
        };
        let f_left = if left < 0.0 { phi(left) } else { f64::INFINITY };
        if f_right.min(f_left) < f_x {
            let sign = if f_right < f_left { 1.0 } else { -1.0 };
            let limit = if sign > 0.0 { high } else { low };
            let mut a = 0.0;
            let (mut b, mut f_b) = if sign > 0.0 {
                (right, f_right)
            } else {
                (left, f_left)
            };
            let mut c = limit;
            while b != limit && b.abs() < 1e100 {
                c = b + 2.0 * (b - a);
                if (c - limit) * sign >= 0.0 {
                    c = limit;
                }
                let f_c = phi(c);
                if f_c >= f_b {
                    break;
                }
                (a, b, f_b) = (b, c, f_c);
            }
            bracket = Some((a, b, f_b, c));
            break;
        }
        if f_right.is_finite() && f_left.is_finite() {
            bracket = Some((left, 0.0, f_x, right));
            break;
        }
        step *= 0.25;
    }
    if let Some((a, b, f_b, c)) = bracket {
        minimize_in_bracket(&mut phi, (a.min(c), a.max(c)), (b, f_b), resolution);
    }
    if best.0 == 0.0 {
        return (x.clone(), f_x);
    }
    let (alpha, value) = best;
    (problem.projected(x + &(direction * alpha)), value)
}

/// Successive parabolas, safeguarded by the golden section (Brent, "Algorithms for Minimization
/// without Derivatives", chapter 5)
fn minimize_in_bracket(
    phi: &mut impl FnMut(f64) -> f64,
    (mut a, mut c): (f64, f64),
    middle: (f64, f64),
    resolution: f64,
) {
    const GOLDEN: f64 = 0.381_966_011_250_105;
    let (mut best, mut second, mut third) = (middle, middle, middle);
    let (mut before_last, mut last) = (c - a, c - a);
    for _ in 0..100 {
        let centre = 0.5 * (a + c);
        let tolerance = 0.5 * PLACE_ACCURACY * best.0.abs() + 0.5 * resolution;
        if (best.0 - centre).abs() <= 2.0 * tolerance - 0.5 * (c - a) {
            return;
        }
        // The vertex of the parabola through the three best points
        let r = (best.0 - second.0) * (best.1 - third.1);
        let q = (best.0 - third.0) * (best.1 - second.1);
        let p = (best.0 - third.0) * q - (best.0 - second.0) * r;
        let shift = -0.5 * p / (q - r);
        let usable = shift.is_finite()
            && shift.abs() < 0.5 * before_last.abs()
            && best.0 + shift > a
            && best.0 + shift < c;
        before_last = last;
        let mut step = if usable {
            shift
        } else {
            before_last = if best.0 >= centre {
                a - best.0
            } else {
                c - best.0
            };
            GOLDEN * before_last
        };
        if step.abs() < tolerance {
            step = tolerance.copysign(if step == 0.0 { centre - best.0 } else { step });
        }
        last = step;
        let trial = best.0 + step;
        let value = phi(trial);
        if value <= best.1 {
            if trial >= best.0 {
                a = best.0;
            } else {
                c = best.0;
            }
            (third, second, best) = (second, best, (trial, value));
        } else {
            if trial < best.0 {
                a = trial;
            } else {
                c = trial;
            }
            if value <= second.1 || second.0 == best.0 {
                (third, second) = (second, (trial, value));
            } else if value <= third.1 || third.0 == best.0 || third.0 == second.0 {
                third = (trial, value);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::unconstrained::Bounds;
    use approx::assert_abs_diff_eq;

    #[test]
    fn test_powell_simple() {
        let quadratic = |x: &ArrayView1<f64>| -> f64 { x[0] * x[0] + x[1] * x[1] };

        let x0 = Array1::from_vec(vec![1.0, 1.0]);
        let options = Options::default();

        let result = minimize_powell(quadratic, x0, &options).expect("Operation failed");

        assert!(result.success);
        assert_abs_diff_eq!(result.x[0], 0.0, epsilon = 1e-6);
        assert_abs_diff_eq!(result.x[1], 0.0, epsilon = 1e-6);
    }

    #[test]
    fn test_powell_rosenbrock() {
        let rosenbrock = |x: &ArrayView1<f64>| -> f64 {
            let a = 1.0;
            let b = 100.0;
            (a - x[0]).powi(2) + b * (x[1] - x[0].powi(2)).powi(2)
        };

        let x0 = Array1::from_vec(vec![0.0, 0.0]);
        let options = Options::default();

        let result = minimize_powell(rosenbrock, x0, &options).expect("Operation failed");

        assert!(result.success);
        assert_abs_diff_eq!(result.x[0], 1.0, epsilon = 1e-3);
        assert_abs_diff_eq!(result.x[1], 1.0, epsilon = 1e-3);
    }

    #[test]
    fn test_powell_with_bounds() {
        let quadratic =
            |x: &ArrayView1<f64>| -> f64 { (x[0] - 2.0).powi(2) + (x[1] - 3.0).powi(2) };

        let x0 = Array1::from_vec(vec![0.0, 0.0]);
        let mut options = Options::default();

        // Constrain solution to [0, 1] x [0, 1]
        let bounds = Bounds::new(&[(Some(0.0), Some(1.0)), (Some(0.0), Some(1.0))]);
        options.bounds = Some(bounds);

        let result = minimize_powell(quadratic, x0, &options).expect("Operation failed");

        assert!(result.success);
        // The optimal point (2, 3) is outside the bounds, so we should get (1, 1)
        assert_abs_diff_eq!(result.x[0], 1.0, epsilon = 1e-6);
        assert_abs_diff_eq!(result.x[1], 1.0, epsilon = 1e-6);
    }
}
