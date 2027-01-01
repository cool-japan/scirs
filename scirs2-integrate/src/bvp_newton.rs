//! Newton's method for boundary value problems with conditions at two or more points
//!
//! Three-stage Lobatto IIIA collocation with control of the residual (Kierzenka & Shampine, ACM
//! Trans. Math. Softw. 27, 2001). The linear systems are condensed interval by interval with
//! orthogonal transformations (Wright, SIAM J. Sci. Stat. Comput. 13, 1992), so that the work
//! grows linearly with the number of mesh points and no growing solution spoils the result.

use crate::bvp::{BVPOptions, BVPResult};
use crate::common::IntegrateFloat;
use crate::error::{IntegrateError, IntegrateResult};
use scirs2_core::ndarray::{Array1, Array2, ArrayView1};

const MAX_NODES: usize = 5000;

fn number<F: IntegrateFloat>(value: f64) -> F {
    F::from_f64(value).unwrap_or_else(F::nan)
}

fn largest<F: IntegrateFloat>(values: impl IntoIterator<Item = F>) -> F {
    values.into_iter().fold(F::zero(), |m, v| {
        if v.is_finite() {
            m.max(v.abs())
        } else {
            F::infinity()
        }
    })
}

/// Derivatives of a function by central differences
fn jacobian<F: IntegrateFloat>(
    f: impl Fn(ArrayView1<F>) -> Array1<F>,
    at: &Array1<F>,
    rows: usize,
) -> Array2<F> {
    let mut result = Array2::zeros((rows, at.len()));
    let mut moved = at.clone();
    for k in 0..at.len() {
        let step = F::epsilon().cbrt() * at[k].abs().max(F::one());
        let (high, low) = (at[k] + step, at[k] - step);
        moved[k] = high;
        let above = f(moved.view());
        moved[k] = low;
        let below = f(moved.view());
        moved[k] = at[k];
        result
            .column_mut(k)
            .assign(&((above - below) / (high - low)));
    }
    result
}

/// Householder transformations that turn the first `columns` columns into a triangle
fn triangulate<F: IntegrateFloat>(a: &mut Array2<F>, columns: usize) {
    let (rows, width) = a.dim();
    let two: F = number(2.0);
    for k in 0..columns.min(rows - 1) {
        let scale = largest((k..rows).map(|i| a[[i, k]]));
        if scale == F::zero() || !scale.is_finite() {
            continue;
        }
        let mut v: Vec<F> = (k..rows).map(|i| a[[i, k]] / scale).collect();
        let norm = v.iter().map(|x| *x * *x).sum::<F>().sqrt();
        let first = v[0];
        v[0] = first + if first < F::zero() { -norm } else { norm };
        let square: F = v.iter().map(|x| *x * *x).sum();
        for j in k..width {
            let dot: F = v.iter().enumerate().map(|(i, x)| *x * a[[k + i, j]]).sum();
            let factor = two * dot / square;
            for (i, x) in v.iter().enumerate() {
                a[[k + i, j]] -= factor * *x;
            }
        }
    }
}

/// Solution of a triangular system for several right-hand sides, which are the columns that follow
fn back_substitute<F: IntegrateFloat>(a: &Array2<F>, n: usize) -> IntegrateResult<Array2<F>> {
    let width = a.ncols() - n;
    let size = largest(a.slice(scirs2_core::ndarray::s![..n, ..n]).iter().copied());
    let mut x = Array2::zeros((n, width));
    for i in (0..n).rev() {
        let pivot = a[[i, i]];
        if !(pivot.abs() > size * F::epsilon() * number(4.0) && pivot.is_finite()) {
            return Err(IntegrateError::LinearSolveError(
                "The linearized boundary value problem has no unique solution".to_string(),
            ));
        }
        for j in 0..width {
            let known: F = (i + 1..n).map(|k| a[[i, k]] * x[[k, j]]).sum();
            x[[i, j]] = (a[[i, n + j]] - known) / pivot;
        }
    }
    Ok(x)
}

/// `left · yᵢ + right · yᵢ₊₁ = value`
struct Link<F: IntegrateFloat> {
    left: Array2<F>,
    right: Array2<F>,
    value: Array1<F>,
}

/// The functions of the problem; the conditions depend on the values at the points `special`,
/// which include the first and the last one.
pub(crate) struct Problem<'a, F: IntegrateFloat> {
    pub fun: &'a dyn Fn(F, ArrayView1<F>) -> Array1<F>,
    pub conditions: &'a dyn Fn(&[Array1<F>]) -> Array1<F>,
    pub special: Vec<F>,
}

impl<F: IntegrateFloat> Problem<'_, F> {
    fn slopes(&self, x: &[F], y: &[Array1<F>]) -> Vec<Array1<F>> {
        x.iter()
            .zip(y)
            .map(|(x, y)| (self.fun)(*x, y.view()))
            .collect()
    }

    fn middle(&self, x: &[F], y: &[Array1<F>], f: &[Array1<F>], i: usize) -> (F, Array1<F>) {
        let h = x[i + 1] - x[i];
        let half: F = number(0.5);
        let y_middle = (&y[i] + &y[i + 1]) * half + (&f[i] - &f[i + 1]) * (h / number(8.0));
        (x[i] + half * h, y_middle)
    }

    /// What the collocation equations leave over, for each interval
    fn defects(&self, x: &[F], y: &[Array1<F>]) -> Vec<Array1<F>> {
        let f = self.slopes(x, y);
        (0..x.len() - 1)
            .map(|i| {
                let (x_middle, y_middle) = self.middle(x, y, &f, i);
                let f_middle = (self.fun)(x_middle, y_middle.view());
                let mean = (&f[i] + &f_middle * number::<F>(4.0) + &f[i + 1]) / number::<F>(6.0);
                &y[i + 1] - &y[i] - mean * (x[i + 1] - x[i])
            })
            .collect()
    }

    fn at_special(&self, special: &[usize], y: &[Array1<F>]) -> Vec<Array1<F>> {
        special.iter().map(|i| y[*i].clone()).collect()
    }

    /// Size of the defects and the conditions, to compare two iterates
    fn size(&self, x: &[F], y: &[Array1<F>], special: &[usize]) -> F {
        let conditions = (self.conditions)(&self.at_special(special, y));
        let defects = self.defects(x, y);
        let all = defects.iter().flatten().chain(conditions.iter());
        let sum: F = all.map(|v| *v * *v).sum();
        if sum.is_finite() {
            sum.sqrt()
        } else {
            F::infinity()
        }
    }

    /// The change of `y` that solves the linearized equations
    fn newton_step(
        &self,
        x: &[F],
        y: &[Array1<F>],
        special: &[usize],
    ) -> IntegrateResult<Vec<Array1<F>>> {
        let n = y[0].len();
        let f = self.slopes(x, y);
        let defects = self.defects(x, y);
        let slopes: Vec<Array2<F>> = x
            .iter()
            .zip(y)
            .map(|(x, y)| jacobian(|y| (self.fun)(*x, y), y, n))
            .collect();
        let unit = Array2::<F>::eye(n);
        let half: F = number(0.5);
        let link = |i: usize| {
            let h = x[i + 1] - x[i];
            let (x_middle, y_middle) = self.middle(x, y, &f, i);
            let middle = jacobian(|y| (self.fun)(x_middle, y), &y_middle, n) * number::<F>(4.0);
            let (sixth, eighth) = (h / number(6.0), h / number(8.0));
            let to_left = &unit * half + &slopes[i] * eighth;
            let to_right = &unit * half - &slopes[i + 1] * eighth;
            Link {
                left: (&slopes[i] + &middle.dot(&to_left)) * -sixth - &unit,
                right: &unit - (&slopes[i + 1] + &middle.dot(&to_right)) * sixth,
                value: defects[i].mapv(|v| -v),
            }
        };

        // Between two special points, the others are eliminated one after the other. What is kept
        // gives each of them from the first special point and the next point.
        let count = special.len();
        let mut dense = Array2::<F>::zeros((count * n, count * n + 1));
        let mut kept = Vec::new();
        for (segment, ends) in special.windows(2).enumerate() {
            let mut sum = link(ends[0]);
            for i in ends[0] + 1..ends[1] {
                let next = link(i);
                let mut both = Array2::<F>::zeros((2 * n, 3 * n + 1));
                for r in 0..n {
                    for c in 0..n {
                        both[[r, c]] = sum.right[[r, c]];
                        both[[n + r, c]] = next.left[[r, c]];
                        both[[r, n + c]] = sum.left[[r, c]];
                        both[[n + r, 2 * n + c]] = next.right[[r, c]];
                    }
                    both[[r, 3 * n]] = sum.value[r];
                    both[[n + r, 3 * n]] = next.value[r];
                }
                triangulate(&mut both, n);
                kept.push(back_substitute(&both, n)?);
                sum = Link {
                    left: Array2::from_shape_fn((n, n), |(r, c)| both[[n + r, n + c]]),
                    right: Array2::from_shape_fn((n, n), |(r, c)| both[[n + r, 2 * n + c]]),
                    value: Array1::from_shape_fn(n, |r| both[[n + r, 3 * n]]),
                };
            }
            for r in 0..n {
                let row = segment * n + r;
                for c in 0..n {
                    dense[[row, segment * n + c]] = sum.left[[r, c]];
                    dense[[row, (segment + 1) * n + c]] = sum.right[[r, c]];
                }
                dense[[row, count * n]] = sum.value[r];
            }
        }
        let values = self.at_special(special, y);
        let conditions = (self.conditions)(&values);
        for (k, value) in values.iter().enumerate() {
            let moved = |v: ArrayView1<F>| {
                let mut all = values.clone();
                all[k] = v.to_owned();
                (self.conditions)(&all)
            };
            let slopes = jacobian(moved, value, n);
            for r in 0..n {
                for c in 0..n {
                    dense[[(count - 1) * n + r, k * n + c]] = slopes[[r, c]];
                }
            }
        }
        for r in 0..n {
            dense[[(count - 1) * n + r, count * n]] = -conditions[r];
        }
        // Rows of very different size, such as conditions in other units, must not look singular.
        for mut row in dense.rows_mut() {
            let size = largest(row.iter().take(count * n).copied());
            if size > F::zero() && size.is_finite() {
                row.mapv_inplace(|v| v / size);
            }
        }
        triangulate(&mut dense, count * n);
        let solution = back_substitute(&dense, count * n)?;

        let mut step = vec![Array1::zeros(n); y.len()];
        for (k, i) in special.iter().enumerate() {
            step[*i] = Array1::from_shape_fn(n, |r| solution[[k * n + r, 0]]);
        }
        let mut kept = kept.into_iter().rev();
        for ends in special.windows(2).rev() {
            for i in (ends[0] + 1..ends[1]).rev() {
                if let Some(rule) = kept.next() {
                    step[i] = Array1::from_shape_fn(n, |r| {
                        let from = |first: usize, other: &Array1<F>| -> F {
                            (0..n).map(|c| rule[[r, first + c]] * other[c]).sum()
                        };
                        rule[[r, 2 * n]] - from(0, &step[ends[0]]) - from(n, &step[i + 1])
                    });
                }
            }
        }
        Ok(step)
    }

    /// Root mean square of `(S' - f(x, S)) / (1 + |f|)` in each interval, where S is the cubic
    /// through the values and slopes at its ends; five-point Lobatto quadrature
    fn residuals(&self, x: &[F], y: &[Array1<F>]) -> Vec<F> {
        let f = self.slopes(x, y);
        let (half, outer) = (number::<F>(0.5), number::<F>((3.0f64 / 7.0).sqrt() / 2.0));
        (0..x.len() - 1)
            .map(|i| {
                let h = x[i + 1] - x[i];
                let square = |s: F| -> F {
                    let (value, slope) = cubic(h, s, [&y[i], &y[i + 1]], [&f[i], &f[i + 1]]);
                    let wanted = (self.fun)(x[i] + s * h, value.view());
                    slope
                        .iter()
                        .zip(&wanted)
                        .map(|(a, b)| ((*a - *b) / (F::one() + b.abs())).powi(2))
                        .sum()
                };
                let sides = square(half - outer) + square(half + outer);
                let sum = square(half) * number(32.0 / 45.0) + sides * number(49.0 / 90.0);
                (sum * half).sqrt()
            })
            .collect()
    }
}

/// Value and slope at `x + s h` of the cubic through two values and slopes
fn cubic<F: IntegrateFloat>(
    h: F,
    s: F,
    y: [&Array1<F>; 2],
    f: [&Array1<F>; 2],
) -> (Array1<F>, Array1<F>) {
    let (one, two, three) = (F::one(), number::<F>(2.0), number::<F>(3.0));
    let rest = one - s;
    let change = (y[1] - y[0]) / h;
    let value = y[0] * (rest * rest * (one + two * s))
        + y[1] * (s * s * (three - two * s))
        + f[0] * (h * s * rest * rest)
        - f[1] * (h * s * s * rest);
    let slope = change * (number::<F>(6.0) * s * rest)
        + f[0] * (rest * (one - three * s))
        + f[1] * (s * (three * s - two));
    (value, slope)
}

/// Solve the problem from the values `y` on the mesh `x`, which contains the special points
pub(crate) fn solve<F: IntegrateFloat>(
    problem: &Problem<F>,
    mut x: Vec<F>,
    mut y: Vec<Array1<F>>,
    options: &BVPOptions<F>,
) -> IntegrateResult<BVPResult<F>> {
    let invalid = |reason: String| Err(IntegrateError::ValueError(reason));
    if x.len() < 2
        || x.windows(2)
            .any(|pair| pair[1].partial_cmp(&pair[0]) != Some(std::cmp::Ordering::Greater))
    {
        return invalid("The mesh needs at least two strictly increasing points".to_string());
    }
    let n = y[0].len();
    let slopes = (problem.fun)(x[0], y[0].view()).len();
    if slopes != n {
        return invalid(format!(
            "The equations give {slopes} derivatives for {n} unknowns"
        ));
    }
    let locate = |x: &[F]| -> Option<Vec<usize>> {
        let place = |p: &F| x.iter().position(|x| x == p);
        problem.special.iter().map(place).collect()
    };
    let missing = || IntegrateError::ValueError("The mesh lacks a point with a condition".into());
    let mut special = locate(&x).ok_or_else(missing)?;
    let conditions = (problem.conditions)(&problem.at_special(&special, &y)).len();
    if conditions != n {
        return invalid(format!("{conditions} boundary conditions for {n} unknowns"));
    }

    let limit = (options.tol * number(0.01)).max(F::epsilon() * number(100.0));
    let mut n_iter = 0;
    let (mut success, mut message) = (false, None);
    loop {
        let mut settled = false;
        let mut size = problem.size(&x, &y, &special);
        while n_iter < options.max_iter && !settled {
            n_iter += 1;
            let step = problem.newton_step(&x, &y, &special)?;
            let change = largest(step.iter().zip(&y).flat_map(|(step, y)| {
                let scale = F::one() + largest(y.iter().copied());
                step.iter().map(move |s| *s / scale)
            }));
            // Shorter steps until the equations are met better than before. Close to the
            // solution, where rounding decides that, the full step is taken.
            let mut part = F::one();
            loop {
                let moved: Vec<_> = y.iter().zip(&step).map(|(y, s)| y + &(s * part)).collect();
                let new_size = problem.size(&x, &moved, &special);
                let better = new_size <= size * (F::one() - part * number(0.1));
                if better || (change <= limit.sqrt() && new_size.is_finite()) {
                    (y, size) = (moved, new_size);
                    settled = part == F::one() && change <= limit;
                    break;
                }
                part *= number(0.5);
                if part < number(1e-6) {
                    message = Some(
                        "Newton's method found no way to meet the equations better; try another \
                         initial guess"
                            .to_string(),
                    );
                    break;
                }
            }
            if message.is_some() {
                break;
            }
        }
        let residuals = problem.residuals(&x, &y);
        let residual_norm = largest(residuals.iter().copied());
        if !settled {
            message.get_or_insert(format!("No convergence within {n_iter} iterations"));
        } else if options.fixed_mesh || residual_norm <= options.tol {
            success = true;
            message = Some("Converged".to_string());
        } else {
            let extra: Vec<usize> = residuals
                .iter()
                .map(|r| match () {
                    _ if *r <= options.tol => 0,
                    _ if *r <= options.tol * number(100.0) => 1,
                    _ => 2,
                })
                .collect();
            if x.len() + extra.iter().sum::<usize>() <= MAX_NODES.max(2 * options.n_nodes) {
                (x, y) = refine(problem, &x, &y, &extra);
                special = locate(&x).ok_or_else(missing)?;
                continue;
            }
            message = Some(format!(
                "The residual {residual_norm} needs more than {} mesh points",
                x.len()
            ));
        }
        return Ok(BVPResult {
            x,
            y,
            n_iter,
            success,
            message,
            residual_norm,
        });
    }
}

/// The mesh with `extra` equidistant points in each interval
fn refine<F: IntegrateFloat>(
    problem: &Problem<F>,
    x: &[F],
    y: &[Array1<F>],
    extra: &[usize],
) -> (Vec<F>, Vec<Array1<F>>) {
    let f = problem.slopes(x, y);
    let (mut new_x, mut new_y) = (vec![x[0]], vec![y[0].clone()]);
    for (i, extra) in extra.iter().enumerate() {
        let h = x[i + 1] - x[i];
        for k in 1..=*extra {
            let s = number::<F>(k as f64 / (extra + 1) as f64);
            new_x.push(x[i] + s * h);
            new_y.push(cubic(h, s, [&y[i], &y[i + 1]], [&f[i], &f[i + 1]]).0);
        }
        new_x.push(x[i + 1]);
        new_y.push(y[i + 1].clone());
    }
    (new_x, new_y)
}

/// `n` equidistant points
pub(crate) fn uniform<F: IntegrateFloat>([a, b]: [F; 2], n: usize) -> Vec<F> {
    (0..n)
        .map(|i| match i + 1 == n {
            true => b,
            false => a + (b - a) * number(i as f64 / (n - 1) as f64),
        })
        .collect()
}
