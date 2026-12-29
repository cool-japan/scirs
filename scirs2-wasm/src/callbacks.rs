//! Solvers that call a JavaScript function
//!
//! [`minimize`], [`minimize_scalar`], [`find_root`] and [`solve_ivp`] take the function to work on
//! as their first argument and evaluate it as often as they need. An exception thrown by the
//! function ends the solver and reaches the caller unchanged.

use crate::error::WasmError;
use crate::utils::{json_to_js, vec_f64_to_typed_array};
use js_sys::{Array, Function};
use wasm_bindgen::prelude::*;

type Evaluation<T> = Result<T, JsValue>;

fn invalid(message: &str) -> JsValue {
    WasmError::InvalidParameter(message.to_string()).into()
}

fn number(value: JsValue) -> Evaluation<f64> {
    value
        .as_f64()
        .ok_or_else(|| invalid("The function must return a number"))
}

/// Minimize a function of several variables with the Nelder-Mead simplex method
///
/// `f` receives a `Float64Array` and returns a number. The search ends when both the function
/// values and the coordinates of the simplex differ by at most `tol` from those of its best
/// vertex, or after `max_iter` iterations.
///
/// Returns `{ x, fun, nit, nfev, success }`; `success` is `false` if `max_iter` was reached.
#[wasm_bindgen]
pub fn minimize(f: &Function, x0: &[f64], tol: f64, max_iter: u32) -> Result<JsValue, JsValue> {
    if x0.is_empty() || tol.is_nan() || tol <= 0.0 {
        return Err(invalid("x0 must not be empty and tol must be positive"));
    }
    let evaluate =
        |x: &[f64]| number(f.call1(&JsValue::NULL, &vec_f64_to_typed_array(x.to_vec()).into())?);
    let end = nelder_mead(evaluate, x0, tol, max_iter)?;
    json_to_js(&serde_json::json!({
        "x": end.x, "fun": end.fun, "nit": end.iterations, "nfev": end.evaluations,
        "success": end.success,
    }))
}

/// Minimize a function of one variable on the interval `[a, b]` by golden section search
///
/// `f` receives and returns a number. For a function with several minima, one of them is found.
///
/// Returns `{ x, fun, nit, success }`; `success` is `false` if the interval was still wider than
/// `tol` after `max_iter` iterations.
#[wasm_bindgen]
pub fn minimize_scalar(
    f: &Function,
    a: f64,
    b: f64,
    tol: f64,
    max_iter: u32,
) -> Result<JsValue, JsValue> {
    if !(a < b && b - a < f64::INFINITY) || tol.is_nan() || tol <= 0.0 {
        return Err(invalid("a < b must be finite and tol must be positive"));
    }
    let evaluate = |x: f64| number(f.call1(&JsValue::NULL, &x.into())?);
    let end = golden_section(evaluate, a, b, tol, max_iter)?;
    json_to_js(&serde_json::json!({
        "x": end.x[0], "fun": end.fun, "nit": end.iterations, "success": end.success,
    }))
}

/// Find a root of a function of one variable in the interval `[a, b]` with Brent's method
///
/// `f` receives and returns a number; `f(a)` and `f(b)` must have opposite signs. The root is
/// accurate to `tol` plus rounding errors. It is an error if `max_iter` iterations are not enough.
#[wasm_bindgen]
pub fn find_root(f: &Function, a: f64, b: f64, tol: f64, max_iter: u32) -> Result<f64, JsValue> {
    if !(a.is_finite() && b.is_finite()) || tol.is_nan() || tol < 0.0 {
        return Err(invalid(
            "a and b must be finite and tol must not be negative",
        ));
    }
    let evaluate = |x: f64| number(f.call1(&JsValue::NULL, &x.into())?);
    match brent(evaluate, a, b, tol, max_iter)? {
        Root::Found(x) => Ok(x),
        Root::SameSigns => Err(invalid("f(a) and f(b) must have opposite signs")),
        Root::NotConverged => Err(WasmError::ComputationError(format!(
            "No root found to the tolerance within {max_iter} iterations"
        ))
        .into()),
    }
}

/// Solve the initial value problem `dy/dt = f(t, y)`, `y(t0) = y0` with the classical Runge-Kutta
/// method of fourth order
///
/// `f` receives a number and a `Float64Array` and returns the derivatives as an array of the same
/// length. `t_span` is `[t0, t1]`, which is divided into `n_steps` equal steps; `t1 < t0` is
/// allowed.
///
/// Returns `{ t, y }` with `n_steps + 1` times and the states at these times.
#[wasm_bindgen]
pub fn solve_ivp(
    f: &Function,
    y0: &[f64],
    t_span: &[f64],
    n_steps: u32,
) -> Result<JsValue, JsValue> {
    if y0.is_empty() || t_span.len() != 2 || n_steps == 0 {
        return Err(invalid(
            "y0 must not be empty, t_span must be [t0, t1] and n_steps must be positive",
        ));
    }
    let evaluate = |t: f64, y: &[f64]| {
        let state = vec_f64_to_typed_array(y.to_vec());
        let slope = f.call2(&JsValue::NULL, &t.into(), &state.into())?;
        if !slope.is_object() {
            return Err(invalid("The function must return an array of derivatives"));
        }
        let slope = Array::from(&slope)
            .iter()
            .map(number)
            .collect::<Evaluation<Vec<f64>>>()?;
        if slope.len() != y.len() {
            return Err(WasmError::ShapeMismatch {
                expected: vec![y.len()],
                actual: vec![slope.len()],
            }
            .into());
        }
        Ok(slope)
    };
    let (t, y) = runge_kutta(evaluate, y0, t_span[0], t_span[1], n_steps)?;
    json_to_js(&serde_json::json!({ "t": t, "y": y }))
}

struct Minimum {
    x: Vec<f64>,
    fun: f64,
    iterations: u32,
    evaluations: u32,
    success: bool,
}

fn nelder_mead<E>(
    mut f: impl FnMut(&[f64]) -> Result<f64, E>,
    x0: &[f64],
    tol: f64,
    max_iter: u32,
) -> Result<Minimum, E> {
    let n = x0.len();
    let mut evaluations = 0;
    let mut value = |x: &[f64]| {
        evaluations += 1;
        // A value that is not a number is worse than every other value
        f(x).map(|y| if y.is_nan() { f64::INFINITY } else { y })
    };

    // The simplex of SciPy: 5% of each coordinate, or 0.00025 for a coordinate that is zero
    let mut simplex = vec![(x0.to_vec(), value(x0)?)];
    for i in 0..n {
        let mut x = x0.to_vec();
        x[i] = if x[i] == 0.0 { 0.00025 } else { 1.05 * x[i] };
        let y = value(&x)?;
        simplex.push((x, y));
    }

    let mut iterations = 0;
    let success = loop {
        simplex.sort_by(|p, q| p.1.total_cmp(&q.1));
        let (best, best_value) = &simplex[0];
        if simplex.iter().all(|(x, y)| {
            (y - best_value).abs() <= tol && x.iter().zip(best).all(|(x, b)| (x - b).abs() <= tol)
        }) {
            break true;
        }
        if iterations >= max_iter {
            break false;
        }
        iterations += 1;

        let centroid: Vec<f64> = (0..n)
            .map(|j| simplex[..n].iter().map(|(x, _)| x[j]).sum::<f64>() / n as f64)
            .collect();
        let along = |step: f64, worst: &[f64]| -> Vec<f64> {
            centroid
                .iter()
                .zip(worst)
                .map(|(c, w)| c + step * (c - w))
                .collect()
        };
        let worst_value = simplex[n].1;
        let reflected = along(1.0, &simplex[n].0);
        let reflected_value = value(&reflected)?;
        if reflected_value < simplex[0].1 {
            let expanded = along(2.0, &simplex[n].0);
            let expanded_value = value(&expanded)?;
            simplex[n] = if expanded_value < reflected_value {
                (expanded, expanded_value)
            } else {
                (reflected, reflected_value)
            };
            continue;
        }
        if reflected_value < simplex[n - 1].1 {
            simplex[n] = (reflected, reflected_value);
            continue;
        }
        let (step, limit) = if reflected_value < worst_value {
            (0.5, reflected_value)
        } else {
            (-0.5, worst_value)
        };
        let contracted = along(step, &simplex[n].0);
        let contracted_value = value(&contracted)?;
        if contracted_value <= limit && contracted_value < worst_value {
            simplex[n] = (contracted, contracted_value);
            continue;
        }
        let best = simplex[0].0.clone();
        for (x, y) in &mut simplex[1..] {
            for (x, b) in x.iter_mut().zip(&best) {
                *x = b + 0.5 * (*x - b);
            }
            *y = value(x)?;
        }
    };
    let (x, fun) = simplex.swap_remove(0);
    Ok(Minimum {
        x,
        fun,
        iterations,
        evaluations,
        success,
    })
}

fn golden_section<E>(
    mut f: impl FnMut(f64) -> Result<f64, E>,
    mut a: f64,
    mut b: f64,
    tol: f64,
    max_iter: u32,
) -> Result<Minimum, E> {
    let ratio = (5.0_f64.sqrt() - 1.0) / 2.0;
    let (mut left, mut right) = (b - ratio * (b - a), a + ratio * (b - a));
    let (mut at_left, mut at_right) = (f(left)?, f(right)?);
    let mut iterations = 0;
    while b - a > tol && iterations < max_iter {
        iterations += 1;
        if at_left < at_right {
            b = right;
            (right, at_right) = (left, at_left);
            left = b - ratio * (b - a);
            at_left = f(left)?;
        } else {
            a = left;
            (left, at_left) = (right, at_right);
            right = a + ratio * (b - a);
            at_right = f(right)?;
        }
    }
    let (x, fun) = if at_left < at_right {
        (left, at_left)
    } else {
        (right, at_right)
    };
    Ok(Minimum {
        x: vec![x],
        fun,
        iterations,
        evaluations: iterations + 2,
        success: b - a <= tol,
    })
}

#[derive(Debug, PartialEq)]
enum Root {
    Found(f64),
    SameSigns,
    NotConverged,
}

fn brent<E>(
    mut f: impl FnMut(f64) -> Result<f64, E>,
    mut a: f64,
    mut b: f64,
    tol: f64,
    max_iter: u32,
) -> Result<Root, E> {
    let (mut fa, mut fb) = (f(a)?, f(b)?);
    if fa == 0.0 {
        return Ok(Root::Found(a));
    }
    if fb == 0.0 {
        return Ok(Root::Found(b));
    }
    if fa.is_nan() || fb.is_nan() || (fa > 0.0) == (fb > 0.0) {
        return Ok(Root::SameSigns);
    }
    // The root lies between b, the best estimate, and c; a is the estimate before b
    let (mut c, mut fc) = (a, fa);
    let mut step = b - a;
    let mut previous = step;
    for _ in 0..max_iter {
        if (fb > 0.0) == (fc > 0.0) {
            (c, fc) = (a, fa);
            step = b - a;
            previous = step;
        }
        if fc.abs() < fb.abs() {
            (a, fa) = (b, fb);
            (b, fb) = (c, fc);
            (c, fc) = (a, fa);
        }
        let accuracy = 2.0 * f64::EPSILON * b.abs() + 0.5 * tol;
        let half = 0.5 * (c - b);
        if half.abs() <= accuracy || fb == 0.0 {
            return Ok(Root::Found(b));
        }
        if previous.abs() >= accuracy && fa.abs() > fb.abs() {
            let s = fb / fa;
            let (mut p, mut q) = if a == c {
                (2.0 * half * s, 1.0 - s)
            } else {
                let (q, r) = (fa / fc, fb / fc);
                (
                    s * (2.0 * half * q * (q - r) - (b - a) * (r - 1.0)),
                    (q - 1.0) * (r - 1.0) * (s - 1.0),
                )
            };
            if p > 0.0 {
                q = -q;
            } else {
                p = -p;
            }
            if 2.0 * p < (3.0 * half * q - (accuracy * q).abs()).min((previous * q).abs()) {
                previous = step;
                step = p / q;
            } else {
                step = half;
                previous = half;
            }
        } else {
            step = half;
            previous = half;
        }
        (a, fa) = (b, fb);
        b += if step.abs() > accuracy {
            step
        } else {
            accuracy.copysign(half)
        };
        fb = f(b)?;
        if fb.is_nan() {
            return Ok(Root::NotConverged);
        }
    }
    Ok(Root::NotConverged)
}

type Trajectory = (Vec<f64>, Vec<Vec<f64>>);

fn runge_kutta<E>(
    mut f: impl FnMut(f64, &[f64]) -> Result<Vec<f64>, E>,
    y0: &[f64],
    t0: f64,
    t1: f64,
    n_steps: u32,
) -> Result<Trajectory, E> {
    let h = (t1 - t0) / f64::from(n_steps);
    let moved = |y: &[f64], step: f64, slope: &[f64]| -> Vec<f64> {
        y.iter().zip(slope).map(|(y, k)| y + step * k).collect()
    };
    let (mut times, mut states) = (vec![t0], vec![y0.to_vec()]);
    let mut y = y0.to_vec();
    for i in 0..n_steps {
        let t = t0 + f64::from(i) * h;
        let k1 = f(t, &y)?;
        let k2 = f(t + 0.5 * h, &moved(&y, 0.5 * h, &k1))?;
        let k3 = f(t + 0.5 * h, &moved(&y, 0.5 * h, &k2))?;
        let k4 = f(t + h, &moved(&y, h, &k3))?;
        for (j, y) in y.iter_mut().enumerate() {
            *y += h / 6.0 * (k1[j] + 2.0 * (k2[j] + k3[j]) + k4[j]);
        }
        times.push(if i + 1 == n_steps {
            t1
        } else {
            t0 + f64::from(i + 1) * h
        });
        states.push(y.clone());
    }
    Ok((times, states))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::convert::Infallible;

    fn exact<T>(value: T) -> Result<T, Infallible> {
        Ok(value)
    }

    #[test]
    fn minimum_of_rosenbrock() {
        let f = |x: &[f64]| exact((1.0 - x[0]).powi(2) + 100.0 * (x[1] - x[0] * x[0]).powi(2));
        let Ok(end) = nelder_mead(f, &[-1.2, 1.0], 1e-10, 1000);
        assert!(end.success);
        assert!(end.x.iter().all(|x| (x - 1.0).abs() < 1e-8), "{:?}", end.x);
        let Ok(end) = nelder_mead(f, &[-1.2, 1.0], 1e-10, 10);
        assert!(!end.success && end.iterations == 10);
    }

    #[test]
    fn minimum_on_an_interval() {
        let Ok(end) = golden_section(|x: f64| exact((x - 2.0).powi(2) + 1.0), 0.0, 5.0, 1e-7, 99);
        assert!(end.success && (end.x[0] - 2.0).abs() < 1e-7 && (end.fun - 1.0).abs() < 1e-13);
    }

    #[test]
    fn roots() {
        // SciPy: brentq(lambda x: cos(x) - x, 0, 1) = 0.7390851332151607
        let Ok(root) = brent(|x: f64| exact(x.cos() - x), 0.0, 1.0, 1e-15, 100);
        assert!(matches!(root, Root::Found(x) if (x - 0.7390851332151607).abs() < 1e-15));
        let Ok(root) = brent(|x: f64| exact((x - 0.3).powi(9)), 0.0, 1.0, 1e-9, 200);
        assert!(matches!(root, Root::Found(x) if (x - 0.3).abs() < 1e-9));
        let Ok(root) = brent(|x: f64| exact(1.0 + x * x), 0.0, 1.0, 1e-9, 100);
        assert_eq!(root, Root::SameSigns);
        let Ok(root) = brent(|x: f64| exact(x.cos() - x), 0.0, 1.0, 1e-15, 2);
        assert_eq!(root, Root::NotConverged);
    }

    #[test]
    fn oscillator() {
        let f = |_: f64, y: &[f64]| exact(vec![y[1], -y[0]]);
        let end = std::f64::consts::FRAC_PI_2;
        let Ok((t, y)) = runge_kutta(f, &[0.0, 1.0], 0.0, end, 200);
        assert_eq!((t.len(), t[200]), (201, end));
        assert!((y[200][0] - 1.0).abs() < 1e-10 && y[200][1].abs() < 1e-10);
    }
}
