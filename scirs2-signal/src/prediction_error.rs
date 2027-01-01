//! Estimation of linear models from data by minimizing prediction errors
//!
//! [`fit_polynomial_model`] covers all models of the family `A y = (B / F) u + (C / D) e` (ARX, ARMAX,
//! output error, Box-Jenkins; L. Ljung, System Identification, 2nd edition, sections 4.2, 7.2 and 10.2),
//! [`fit_arma`] the exact Gaussian likelihood of a time series (P. J. Brockwell and R. A. Davis, Time
//! Series: Theory and Methods, 2nd edition, sections 8.7 and 12.2). Polynomials in the delay operator are
//! written with their first coefficient: `[1, a1, a2]` stands for `y[t] + a1 y[t-1] + a2 y[t-2]`.

use crate::error::{SignalError, SignalResult};
use scirs2_core::ndarray::{Array1, Array2};

fn too_short(samples: usize, parameters: usize) -> SignalError {
    SignalError::ValueError(format!(
        "{samples} samples are not enough to estimate {parameters} parameters"
    ))
}

fn sum_of_squares(x: &[f64]) -> f64 {
    x.iter().map(|x| x * x).sum()
}

/// Least squares solution by Householder's method; columns are given one after the other
///
/// A column that depends on the ones before it has the coefficient 0. Returns also the inverse of the
/// matrix of scalar products, with zeros for such columns.
pub(crate) fn least_squares(columns: &[Vec<f64>], y: &[f64]) -> (Vec<f64>, Array2<f64>) {
    let count = columns.len();
    let (mut q, mut rhs) = (columns.to_vec(), y.to_vec());
    let norms: Vec<f64> = columns.iter().map(|c| sum_of_squares(c).sqrt()).collect();
    // Rows of the triangular matrix, in units of the norms of the columns
    let mut used: Vec<usize> = Vec::new();
    for k in 0..count {
        let row = used.len();
        if row >= y.len() {
            break;
        }
        let rest = sum_of_squares(&q[k][row..]).sqrt();
        if !(rest > 1e-13 * (y.len() as f64).sqrt() * norms[k]) {
            continue;
        }
        let alpha = -rest.copysign(q[k][row]);
        let mut v = q[k][row..].to_vec();
        v[0] -= alpha;
        let scale = 2.0 / sum_of_squares(&v);
        let reflect = |target: &mut [f64]| {
            let product: f64 = v.iter().zip(&*target).map(|(a, b)| a * b).sum();
            for (t, v) in target.iter_mut().zip(&v) {
                *t -= scale * product * v;
            }
        };
        q[k][row..].fill(0.0);
        q[k][row] = alpha;
        q[k + 1..].iter_mut().for_each(|c| reflect(&mut c[row..]));
        reflect(&mut rhs[row..]);
        used.push(k);
    }
    let size = used.len();
    let back = |mut x: Vec<f64>| {
        for i in (0..size).rev() {
            let known: f64 = (i + 1..size).map(|j| q[used[j]][i] * x[j]).sum();
            x[i] = (x[i] - known) / q[used[i]][i];
        }
        x
    };
    let mut solution = vec![0.0; count];
    for (i, value) in back(rhs[..size].to_vec()).into_iter().enumerate() {
        solution[used[i]] = value;
    }
    let inverse: Vec<Vec<f64>> = (0..size)
        .map(|i| back((0..size).map(|j| f64::from(u8::from(i == j))).collect()))
        .collect();
    let mut covariance = Array2::zeros((count, count));
    for i in 0..size {
        for j in 0..size {
            covariance[[used[i], used[j]]] = inverse.iter().map(|c| c[i] * c[j]).sum();
        }
    }
    (solution, covariance)
}

/// Whether all roots of `1 + c1 / z + ...` are inside the unit circle (Schur-Cohn, step-down recursion)
pub(crate) fn is_stable(polynomial: &[f64]) -> bool {
    let mut c = polynomial.to_vec();
    while c.len() > 1 {
        let last = c.len() - 1;
        let k = c[last];
        if !(k.abs() < 1.0) {
            return false;
        }
        c = (0..last)
            .map(|i| (c[i] - k * c[last - i]) / (1.0 - k * k))
            .collect();
    }
    true
}

/// Reflects roots outside the unit circle into it, and keeps them at a distance from the circle
pub(crate) fn stabilised(polynomial: Vec<f64>) -> Vec<f64> {
    if is_stable(&polynomial) {
        return polynomial;
    }
    let Ok(mut roots) = crate::poly::roots(&polynomial) else {
        return monic(polynomial.len() - 1);
    };
    for root in &mut roots {
        if root.norm() >= 1.0 {
            *root = 1.0 / root.conj();
        }
        if root.norm() > 0.98 {
            *root *= 0.98 / root.norm();
        }
    }
    let result = crate::poly::from_roots(&roots);
    if result.len() == polynomial.len() && is_stable(&result) {
        result
    } else {
        monic(polynomial.len() - 1)
    }
}

fn monic(order: usize) -> Vec<f64> {
    let mut polynomial = vec![0.0; order + 1];
    polynomial[0] = 1.0;
    polynomial
}

/// `numerator / denominator` applied to `x`, starting at rest; the denominator begins with 1
pub(crate) fn rational(numerator: &[f64], denominator: &[f64], x: &[f64]) -> Vec<f64> {
    let mut y = vec![0.0; x.len()];
    for t in 0..x.len() {
        let forward = numerator.iter().take(t + 1).enumerate();
        let back = denominator.iter().enumerate().take(t + 1).skip(1);
        y[t] = forward.map(|(k, c)| c * x[t - k]).sum::<f64>()
            - back.map(|(k, c)| c * y[t - k]).sum::<f64>();
    }
    y
}

pub(crate) fn delayed(x: &[f64], delay: usize, gain: f64) -> Vec<f64> {
    let mut y = vec![0.0; x.len()];
    for (y, x) in y.iter_mut().skip(delay).zip(x) {
        *y = gain * x;
    }
    y
}

/// Numbers of free coefficients, and the delay of the input in samples
#[derive(Debug, Clone, Copy, Default)]
pub(crate) struct Orders {
    pub na: usize,
    pub nb: usize,
    pub nc: usize,
    pub nd: usize,
    pub nf: usize,
    pub nk: usize,
}

impl Orders {
    pub fn parameters(&self) -> usize {
        self.na + self.nb + self.nc + self.nd + self.nf
    }

    /// First sample whose prediction does not need unknown samples from before the data
    fn first(&self) -> usize {
        if self.nf == 0 && self.nb > 0 {
            self.na.max(self.nb + self.nk - 1)
        } else {
            self.na
        }
    }
}

/// Polynomials of `A y = (B / F) u + (C / D) e`; `b` starts with the coefficient of `u[t - nk]`
#[derive(Debug, Clone)]
pub(crate) struct Polynomials {
    pub a: Vec<f64>,
    pub b: Vec<f64>,
    pub c: Vec<f64>,
    pub d: Vec<f64>,
    pub f: Vec<f64>,
    pub nk: usize,
}

impl Polynomials {
    fn from_parameters(theta: &[f64], orders: &Orders) -> Self {
        let mut rest = theta;
        let mut take = |count: usize| {
            let (part, others) = rest.split_at(count);
            rest = others;
            part.to_vec()
        };
        let (a, b, c, d, f) = (
            take(orders.na),
            take(orders.nb),
            take(orders.nc),
            take(orders.nd),
            take(orders.nf),
        );
        let with_one = |rest: Vec<f64>| [vec![1.0], rest].concat();
        Self {
            a: with_one(a),
            b,
            c: with_one(c),
            d: with_one(d),
            f: with_one(f),
            nk: orders.nk,
        }
    }

    /// Free coefficients in the order `a, b, c, d, f`
    pub fn parameters(&self) -> Vec<f64> {
        let free = [
            &self.a[1..],
            &self.b,
            &self.c[1..],
            &self.d[1..],
            &self.f[1..],
        ];
        free.concat()
    }

    /// Output of the input alone: `B / (A F) u`
    pub fn simulate(&self, u: &[f64]) -> Vec<f64> {
        let w = rational(&self.b, &self.f, &delayed(u, self.nk, 1.0));
        rational(&[1.0], &self.a, &w)
    }

    /// Errors of the predictions one step ahead; 0 before the sample `first`
    fn errors(&self, y: &[f64], u: &[f64], first: usize) -> Signals {
        let w = rational(&self.b, &self.f, &delayed(u, self.nk, 1.0));
        let mut v = rational(&self.a, &[1.0], y);
        v.iter_mut().zip(&w).for_each(|(v, w)| *v -= w);
        v[..first].fill(0.0);
        let e = rational(&self.d, &self.c, &v);
        Signals { w, v, e }
    }

    /// Predictions one step ahead of the output, with the past taken as 0 before the data
    pub fn predict(&self, y: &[f64], u: &[f64]) -> Vec<f64> {
        let e = self.errors(y, u, 0).e;
        y.iter().zip(e).map(|(y, e)| y - e).collect()
    }
}

struct Signals {
    w: Vec<f64>,
    v: Vec<f64>,
    e: Vec<f64>,
}

/// Estimated model
#[derive(Debug, Clone)]
pub(crate) struct Fit {
    pub model: Polynomials,
    /// Prediction errors of the samples from `first` on
    pub errors: Vec<f64>,
    pub first: usize,
    /// Mean square of the prediction errors
    pub loss: f64,
    /// Covariance of the free coefficients in the order `a, b, c, d, f`
    pub covariance: Array2<f64>,
    pub iterations: usize,
    pub converged: bool,
}

/// Minimizes the sum of the squared errors of the predictions one step ahead
///
/// Without `c`, `d` and `f` this is a linear problem. Otherwise several estimates from linear
/// problems are the starting points of a Levenberg-Marquardt iteration with exact derivatives.
pub(crate) fn fit_polynomial_model(
    y: &[f64],
    u: &[f64],
    orders: &Orders,
    max_iterations: usize,
    tolerance: f64,
) -> SignalResult<Fit> {
    if y.len() != u.len() {
        return Err(SignalError::DimensionMismatch(format!(
            "{} samples of the output for {} of the input",
            y.len(),
            u.len()
        )));
    }
    if y.iter().chain(u).any(|value| !value.is_finite()) {
        return Err(SignalError::ValueError(
            "The data have values that are not finite".to_string(),
        ));
    }
    let count = orders.parameters();
    let first = orders.first();
    if y.len() <= first + count {
        return Err(too_short(y.len(), count));
    }
    let mut best: Option<Fit> = None;
    for start in starting_points(y, u, orders) {
        let fit = improve(start, y, u, orders, max_iterations, tolerance);
        if best.as_ref().map_or(true, |b| fit.loss < b.loss) {
            best = Some(fit);
        }
    }
    best.filter(|fit| fit.loss.is_finite())
        .ok_or_else(|| SignalError::ComputationError("No starting point was found".to_string()))
}

/// Coefficients of a regression on past outputs, inputs and a third signal
fn regression(
    y: &[f64],
    terms: &[(&[f64], usize, usize, f64)],
    first: usize,
) -> (Vec<Vec<f64>>, Vec<f64>) {
    let columns: Vec<Vec<f64>> = terms
        .iter()
        .flat_map(|&(x, delay, count, gain)| {
            (delay..delay + count).map(move |k| delayed(x, k, gain)[first..].to_vec())
        })
        .collect();
    let (solution, _) = least_squares(&columns, &y[first..]);
    let mut rest = &solution[..];
    let parts = terms
        .iter()
        .map(|&(_, _, count, _)| {
            let (part, others) = rest.split_at(count);
            rest = others;
            part.to_vec()
        })
        .collect();
    (parts, solution)
}

fn starting_points(y: &[f64], u: &[f64], orders: &Orders) -> Vec<Polynomials> {
    let Orders {
        na,
        nb,
        nc,
        nd,
        nf,
        nk,
    } = *orders;
    let n = y.len();
    let with_one = |rest: &[f64]| [&[1.0], rest].concat();
    let linear = {
        // A and F together as one autoregressive polynomial
        let size = na.max(nf);
        let (parts, _) = regression(
            y,
            &[(y, 1, size, -1.0), (u, nk, nb, 1.0)],
            size.max(orders.first()),
        );
        let mut a = parts[0].clone();
        a.resize(na.max(nf), 0.0);
        Polynomials {
            a: with_one(if na > 0 { &a[..na] } else { &[] }),
            b: parts[1].clone(),
            c: monic(nc),
            d: monic(nd),
            f: stabilised(with_one(if na == 0 { &a[..nf] } else { &[] })),
            nk,
        }
    };
    if nc + nd + nf == 0 {
        return vec![linear];
    }
    let mut linear = linear;
    linear.f.resize(nf + 1, 0.0);

    // A long autoregressive model with input approximates every model of the family. Its errors are
    // close to the innovations, its response to the input is close to the output without noise
    // (Hannan and Rissanen 1982 for time series).
    let longest = na.max(nb).max(nc).max(nd).max(nf);
    let size = (2 * longest + 10).min((n / 5).max(1)).max(1);
    let first = size + nk;
    let input_count = if nb > 0 { size } else { 0 };
    if n <= first + size + input_count + orders.parameters() {
        return vec![linear];
    }
    let (parts, _) = regression(y, &[(y, 1, size, -1.0), (u, nk, input_count, 1.0)], first);
    let long = Polynomials {
        a: with_one(&parts[0]),
        b: parts[1].clone(),
        c: monic(0),
        d: monic(0),
        f: monic(0),
        nk,
    };
    let innovations = long.errors(y, u, first).e;
    let mut starts = Vec::new();

    let (mut a, mut b, mut f) = (monic(na), vec![0.0; nb], monic(nf));
    if nf > 0 {
        let clean = Polynomials {
            a: stabilised(long.a.clone()),
            ..long.clone()
        }
        .simulate(u);
        let (parts, _) = regression(&clean, &[(&clean, 1, nf, -1.0), (u, nk, nb, 1.0)], first);
        f = stabilised(with_one(&parts[0]));
        b = parts[1].clone();
        // Prefiltered least squares (Steiglitz and McBride 1965)
        for _ in 0..10 {
            let (y, u) = (rational(&[1.0], &f, y), rational(&[1.0], &f, u));
            let (parts, _) = regression(
                &y,
                &[(&y, 1, nf, -1.0), (&u, nk, nb, 1.0)],
                orders.first().max(nf),
            );
            f = stabilised(with_one(&parts[0]));
            b = parts[1].clone();
        }
    }
    let noise = |a: &[f64], b: &[f64], f: &[f64]| {
        // v = A y - B / F u is D^-1 C e, so that D and C are a regression on v and e
        let model = Polynomials {
            a: a.to_vec(),
            b: b.to_vec(),
            c: monic(0),
            d: monic(0),
            f: f.to_vec(),
            nk,
        };
        let v = model.errors(y, u, 0).v;
        let (parts, _) = regression(
            &v,
            &[(&v, 1, nd, -1.0), (&innovations, 1, nc, 1.0)],
            first + nc,
        );
        (
            stabilised(with_one(&parts[1])),
            stabilised(with_one(&parts[0])),
        )
    };
    if na > 0 || nf == 0 {
        let terms: [(&[f64], usize, usize, f64); 3] = [
            (y, 1, na, -1.0),
            (u, nk, if nf == 0 { nb } else { 0 }, 1.0),
            (&innovations, 1, nc, 1.0),
        ];
        let (parts, _) = regression(y, &terms, first + nc);
        a = with_one(&parts[0]);
        if nf == 0 {
            b = parts[1].clone();
        }
        let (c, d) = (stabilised(with_one(&parts[2])), monic(nd));
        let (a, b, f) = (a.clone(), b.clone(), f.clone());
        starts.push(Polynomials { a, b, c, d, f, nk });
    }
    let (c, d) = noise(&a, &b, &f);
    starts.push(Polynomials { a, b, c, d, f, nk });
    let (c, d) = noise(&linear.a, &linear.b, &linear.f);
    starts.push(Polynomials { c, d, ..linear });
    starts
}

/// Derivatives of the errors with respect to the free coefficients
///
/// The errors before `first` are 0 by definition, whatever the coefficients are.
fn derivatives(
    model: &Polynomials,
    y: &[f64],
    u: &[f64],
    orders: &Orders,
    first: usize,
) -> Vec<Vec<f64>> {
    let signals = model.errors(y, u, first);
    let whitened = |x: &[f64], delay: usize, gain: f64| {
        let mut x = delayed(x, delay, gain);
        x[..first].fill(0.0);
        rational(&model.d, &model.c, &x)
    };
    let by_f = |x: &[f64]| rational(&[1.0], &model.f, x);
    let by_c = |x: &[f64]| rational(&[1.0], &model.c, x);
    let (u, w) = (by_f(u), by_f(&signals.w));
    let (e, v) = (by_c(&signals.e), by_c(&signals.v));
    (1..=orders.na)
        .map(|k| whitened(y, k, 1.0))
        .chain((0..orders.nb).map(|k| whitened(&u, model.nk + k, -1.0)))
        .chain((1..=orders.nc).map(|k| delayed(&e, k, -1.0)))
        .chain((1..=orders.nd).map(|k| delayed(&v, k, 1.0)))
        .chain((1..=orders.nf).map(|k| whitened(&w, k, 1.0)))
        .map(|column| column[first..].to_vec())
        .collect()
}

fn improve(
    start: Polynomials,
    y: &[f64],
    u: &[f64],
    orders: &Orders,
    max_iterations: usize,
    tolerance: f64,
) -> Fit {
    let first = orders.first();
    let samples = y.len() - first;
    let evaluate = |theta: &[f64]| {
        let model = Polynomials::from_parameters(theta, orders);
        if !(is_stable(&model.c) && is_stable(&model.f)) {
            return None;
        }
        Some(model.errors(y, u, first).e[first..].to_vec())
    };
    let jacobian = |theta: &[f64]| {
        let model = Polynomials::from_parameters(theta, orders);
        derivatives(&model, y, u, orders, first)
    };
    let linear = orders.nc + orders.nd + orders.nf == 0;
    let minimum = minimize(
        start.parameters(),
        evaluate,
        jacobian,
        if linear { 1 } else { max_iterations },
        tolerance,
    );
    let degrees = samples.saturating_sub(orders.parameters()).max(1);
    Fit {
        model: Polynomials::from_parameters(&minimum.theta, orders),
        loss: minimum.cost / samples as f64,
        covariance: minimum.covariance * (minimum.cost / degrees as f64),
        errors: minimum.residuals,
        first,
        iterations: minimum.iterations,
        converged: linear || minimum.converged,
    }
}

struct Minimum {
    theta: Vec<f64>,
    residuals: Vec<f64>,
    cost: f64,
    covariance: Array2<f64>,
    /// Derivatives of half the sum of squares
    gradient: Vec<f64>,
    last_step: f64,
    iterations: usize,
    converged: bool,
}

/// Levenberg-Marquardt iteration for a sum of squares; `evaluate` refuses forbidden parameters
fn minimize(
    mut theta: Vec<f64>,
    evaluate: impl Fn(&[f64]) -> Option<Vec<f64>>,
    jacobian: impl Fn(&[f64]) -> Vec<Vec<f64>>,
    max_iterations: usize,
    tolerance: f64,
) -> Minimum {
    let mut residuals = evaluate(&theta).unwrap_or_else(|| vec![f64::INFINITY]);
    let mut cost = sum_of_squares(&residuals);
    let mut damping = 1e-3;
    let (mut iterations, mut converged, mut last_step) = (0, false, 0.0);
    if cost.is_finite() {
        'outer: while iterations < max_iterations {
            iterations += 1;
            let columns = jacobian(&theta);
            let count = residuals.len();
            loop {
                // Damping as additional rows, in units of the norms of the columns
                let damped: Vec<Vec<f64>> = columns
                    .iter()
                    .enumerate()
                    .map(|(k, column)| {
                        let mut column = column.clone();
                        let norm = sum_of_squares(&column).sqrt();
                        column.resize(count + columns.len(), 0.0);
                        column[count + k] = f64::sqrt(damping) * norm;
                        column
                    })
                    .collect();
                let mut target: Vec<f64> = residuals.iter().map(|r| -r).collect();
                target.resize(count + columns.len(), 0.0);
                let (step, _) = least_squares(&damped, &target);
                let next: Vec<f64> = theta.iter().zip(&step).map(|(t, s)| t + s).collect();
                let size = sum_of_squares(&step).sqrt();
                let small = size <= tolerance * (sum_of_squares(&theta).sqrt() + tolerance);
                let found = evaluate(&next).map(|r| (sum_of_squares(&r), r));
                if let Some((next_cost, next_residuals)) = found.filter(|(c, _)| *c <= cost) {
                    theta = next;
                    last_step = size;
                    residuals = next_residuals;
                    cost = next_cost;
                    damping = f64::max(damping * 0.1, 1e-15);
                    if small || cost == 0.0 {
                        converged = true;
                        break 'outer;
                    }
                    break;
                }
                if small || damping > 1e12 {
                    converged = small;
                    break 'outer;
                }
                damping *= 10.0;
            }
        }
    }
    let columns = if cost.is_finite() {
        jacobian(&theta)
    } else {
        vec![vec![0.0; residuals.len()]; theta.len()]
    };
    let covariance = least_squares(&columns, &residuals).1;
    let gradient = columns
        .iter()
        .map(|c| c.iter().zip(&residuals).map(|(c, r)| c * r).sum())
        .collect();
    Minimum {
        theta,
        residuals,
        cost,
        covariance,
        gradient,
        last_step,
        iterations,
        converged,
    }
}

/// Estimated autoregressive moving average model of a time series
#[derive(Debug, Clone)]
pub(crate) struct ArmaFit {
    pub ar: Vec<f64>,
    pub ma: Vec<f64>,
    /// Variance of the innovations
    pub variance: f64,
    pub log_likelihood: f64,
    /// Innovations
    pub residuals: Vec<f64>,
    /// Covariance of `a1, ..., ap, b1, ..., bq`
    pub covariance: Array2<f64>,
    /// Norm of the gradient of the logarithm of the likelihood
    pub gradient_norm: f64,
    /// Norm of the last change of the coefficients
    pub last_step: f64,
    pub iterations: usize,
    pub converged: bool,
}

/// Innovations of a stationary Gaussian model, their variances in units of that of the noise, and the
/// prediction of the sample after the last one
pub(crate) struct Innovations {
    pub values: Vec<f64>,
    pub variances: Vec<f64>,
    pub next: f64,
}

/// Kalman filter for `A x = B e` in the state space form of Harvey (1989, section 3.3)
///
/// Returns `None` if the model is not stationary.
pub(crate) fn arma_innovations(x: &[f64], ar: &[f64], ma: &[f64]) -> Option<Innovations> {
    if !is_stable(ar) {
        return None;
    }
    let size = (ar.len() - 1).max(ma.len());
    let phi = |i: usize| ar.get(i + 1).map_or(0.0, |a| -a);
    let r: Vec<f64> = (0..size)
        .map(|i| ma.get(i).copied().unwrap_or(0.0))
        .collect();
    let noise = Array2::from_shape_fn((size, size), |(i, j)| r[i] * r[j]);
    let transition = Array2::from_shape_fn((size, size), |(i, j)| {
        let shift = if j == i + 1 { 1.0 } else { 0.0 };
        if j == 0 {
            phi(i) + shift
        } else {
            shift
        }
    });
    // Stationary covariance P = T P T' + R R' by doubling the number of terms of its series
    let (mut p, mut power) = (noise.clone(), transition.clone());
    for _ in 0..60 {
        let more = power.dot(&p).dot(&power.t());
        let size = more.iter().fold(0.0, |m: f64, v| m.max(v.abs()));
        let total = p.iter().fold(0.0, |m: f64, v| m.max(v.abs()));
        p += &more;
        if size <= 1e-17 * total {
            break;
        }
        power = power.dot(&power);
    }
    let mut state = vec![0.0; size];
    let (mut values, mut variances) = (Vec::with_capacity(x.len()), Vec::with_capacity(x.len()));
    let mut steady = false;
    for &x in x {
        let innovation = x - state[0];
        let variance = if steady { 1.0 } else { p[[0, 0]] };
        if !(variance > 0.0 && innovation.is_finite()) {
            return None;
        }
        // State after the observation, and its prediction
        let gain: Vec<f64> = (0..size)
            .map(|i| if steady { r[i] } else { p[[i, 0]] / variance })
            .collect();
        let filtered: Vec<f64> = (0..size).map(|i| state[i] + gain[i] * innovation).collect();
        state = (0..size)
            .map(|i| phi(i) * filtered[0] + filtered.get(i + 1).copied().unwrap_or(0.0))
            .collect();
        if !steady {
            let mut q = p.clone();
            for i in 0..size {
                for j in 0..size {
                    q[[i, j]] -= gain[i] * gain[j] * variance;
                }
            }
            p = transition.dot(&q).dot(&transition.t()) + &noise;
            steady = (p[[0, 0]] - 1.0).abs() < 1e-15
                && p.iter().zip(&noise).all(|(a, b)| (a - b).abs() < 1e-14);
        }
        values.push(innovation);
        variances.push(variance);
    }
    Some(Innovations {
        values,
        variances,
        next: state[0],
    })
}

/// Logarithm of the exact Gaussian likelihood with its best variance of the noise, and that variance
pub(crate) fn arma_likelihood(innovations: &Innovations) -> (f64, f64) {
    let n = innovations.values.len() as f64;
    let pairs = innovations.values.iter().zip(&innovations.variances);
    let variance = pairs.map(|(v, f)| v * v / f).sum::<f64>() / n;
    let logarithms: f64 = innovations.variances.iter().map(|f| f.ln()).sum();
    let constant = (2.0 * std::f64::consts::PI * variance).ln() + 1.0;
    (-0.5 * (n * constant + logarithms), variance)
}

/// Maximizes the exact Gaussian likelihood of `A x = B e` for a stationary and invertible model
///
/// The mean of `x` is taken as 0.
pub(crate) fn fit_arma(
    x: &[f64],
    p: usize,
    q: usize,
    max_iterations: usize,
    tolerance: f64,
) -> SignalResult<ArmaFit> {
    let n = x.len();
    if n <= 2 * (p + q) + 1 {
        return Err(too_short(n, p + q));
    }
    if !(sum_of_squares(x) > 0.0 && sum_of_squares(x).is_finite()) {
        return Err(SignalError::ValueError(
            "The signal must have finite values that are not all 0".to_string(),
        ));
    }
    let split = |theta: &[f64]| {
        let with_one = |rest: &[f64]| [&[1.0], rest].concat();
        (with_one(&theta[..p]), with_one(&theta[p..]))
    };
    // The sum of these squares is a monotonic function of the likelihood
    let evaluate = |theta: &[f64]| {
        let (ar, ma) = split(theta);
        if !is_stable(&ma) {
            return None;
        }
        let found = arma_innovations(x, &ar, &ma)?;
        let logarithms: f64 = found.variances.iter().map(|f| f.ln()).sum();
        let scale = (0.5 * logarithms / n as f64).exp();
        let pairs = found.values.iter().zip(&found.variances);
        Some(
            pairs
                .map(|(v, f)| scale * v / f.sqrt())
                .collect::<Vec<f64>>(),
        )
    };
    let jacobian = |theta: &[f64]| -> Vec<Vec<f64>> {
        (0..theta.len())
            .map(|k| {
                // Smaller steps next to the border of the stable region
                let mut step = 1e-5;
                while step > 1e-12 {
                    let moved = |sign: f64| {
                        let mut theta = theta.to_vec();
                        theta[k] += sign * step;
                        evaluate(&theta)
                    };
                    if let (Some(up), Some(down)) = (moved(1.0), moved(-1.0)) {
                        let pairs = up.iter().zip(&down);
                        return pairs.map(|(u, d)| (u - d) / (2.0 * step)).collect();
                    }
                    step *= 0.1;
                }
                vec![0.0; n]
            })
            .collect()
    };

    let mut starts = vec![vec![0.0; p + q]];
    let orders = Orders {
        na: p,
        nc: q,
        ..Orders::default()
    };
    if let Ok(fit) = fit_polynomial_model(x, &vec![0.0; n], &orders, max_iterations, 1e-4) {
        let ar = stabilised(fit.model.a);
        starts.push([&ar[1..], &fit.model.c[1..]].concat());
    }
    let best = starts
        .into_iter()
        .map(|start| minimize(start, evaluate, jacobian, max_iterations, tolerance))
        .min_by(|a, b| a.cost.total_cmp(&b.cost))
        .filter(|best| best.cost.is_finite())
        .ok_or_else(|| SignalError::ComputationError("The likelihood is not finite".to_string()))?;
    let (ar, ma) = split(&best.theta);
    let innovations = arma_innovations(x, &ar, &ma)
        .ok_or_else(|| SignalError::ComputationError("The model is not stationary".to_string()))?;
    let (log_likelihood, variance) = arma_likelihood(&innovations);
    Ok(ArmaFit {
        ar,
        ma,
        variance,
        log_likelihood,
        covariance: best.covariance * (best.cost / n as f64),
        residuals: innovations.values,
        gradient_norm: n as f64 * sum_of_squares(&best.gradient).sqrt() / best.cost,
        last_step: best.last_step,
        iterations: best.iterations,
        converged: best.converged,
    })
}

/// The same numbers as an array
pub(crate) fn array(values: &[f64]) -> Array1<f64> {
    Array1::from(values.to_vec())
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;

    /// Uniform numbers in [-0.5, 0.5] (xorshift)
    pub(crate) fn noise(n: usize, mut state: u64) -> Vec<f64> {
        let mut next = || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            state as f64 / u64::MAX as f64 - 0.5
        };
        (0..n).map(|_| next()).collect()
    }

    fn close(name: &str, values: &[f64], expected: &[f64], tolerance: f64) {
        assert_eq!(values.len(), expected.len(), "{name}");
        for (v, e) in values.iter().zip(expected) {
            assert!(
                (v - e).abs() < tolerance,
                "{name}: {values:?}, expected {expected:?}"
            );
        }
    }

    // `(name, [na, nb, nc, nd, nf, nk], planted, minimum, mean square error, standard errors)`. The minima of
    // the sum of squares were found with scipy.optimize.least_squares from the planted coefficients, those of
    // the time series from the innovations of statsmodels.tsa.arima.model.ARIMA.
    const CASES: [(&str, [usize; 6], &[f64], &[f64], f64, &[f64]); 5] = [
        (
            "arx",
            [2, 2, 0, 0, 0, 1],
            &[-1.2, 0.5, 0.7, 0.3],
            &[
                -1.2112570470288602,
                0.505868514278848,
                0.7100276739772517,
                0.2988808343678891,
            ],
            0.007560807263865548,
            &[
                0.020051121479133693,
                0.01830338425210444,
                0.015158801253351733,
                0.01988593499091673,
            ],
        ),
        (
            "armax",
            [2, 2, 1, 0, 0, 1],
            &[-1.2, 0.5, 0.7, 0.3, 0.6],
            &[
                -1.2222124974771953,
                0.5137937064293483,
                0.7100466577713599,
                0.30360373627017423,
                0.5317730636287541,
            ],
            0.007502628020007959,
            &[
                0.023731952224322544,
                0.022756103314603825,
                0.015053683499427907,
                0.017841340803953578,
                0.04498036022489268,
            ],
        ),
        (
            "oe",
            [0, 2, 0, 0, 2, 1],
            &[0.7, 0.3, -1.2, 0.5],
            &[
                0.7083201665867125,
                0.29811349670830495,
                -1.2019467517758846,
                0.5018735650593804,
            ],
            0.007582380206649575,
            &[
                0.01478875026039217,
                0.02560762941640505,
                0.013211623526505345,
                0.009645953569620799,
            ],
        ),
        (
            "bj",
            [0, 2, 1, 1, 2, 2],
            &[0.7, 0.3, 0.5, -0.8, -1.2, 0.5],
            &[
                0.7057597234441367,
                0.28759672759195604,
                0.433632257332036,
                -0.8250050354331011,
                -1.2211723591927568,
                0.5168889569932869,
            ],
            0.0075348594864642505,
            &[
                0.01505154996469391,
                0.021161181646825226,
                0.04903705128850347,
                0.03093091373952078,
                0.019961320274209625,
                0.01884807416092749,
            ],
        ),
        (
            "armax2",
            [1, 1, 2, 0, 0, 0],
            &[-0.9, 1.0, -0.5, 0.3],
            &[
                -0.9024338611666268,
                1.0128164734584864,
                -0.513080092848162,
                0.3768246784691697,
            ],
            0.007526985824872267,
            &[
                0.0041508901229828365,
                0.013376885142666462,
                0.04670822655758151,
                0.0467285899925652,
            ],
        ),
    ];

    const ARMA: [(usize, usize, &[f64], &[f64], f64, f64); 4] = [
        (
            2,
            1,
            &[-1.2, 0.5, 0.6],
            &[-1.2514270347097007, 0.5526433534074101, 0.5835010879779081],
            0.08852884221331793,
            -63.76594664004777,
        ),
        (
            0,
            2,
            &[0.8, 0.4],
            &[0.8385466427181728, 0.44832311298400435],
            0.08910009426439319,
            -63.41085918045418,
        ),
        (
            1,
            0,
            &[-0.95],
            &[-0.9268624428711091],
            0.08873106012161203,
            -63.33952802114182,
        ),
        (
            3,
            2,
            &[-0.5, 0.3, -0.4, 0.5, 0.2],
            &[
                -0.31339491459794844,
                0.20881103626129496,
                -0.3913761461745066,
                0.7339947454143178,
                0.36463246375789216,
            ],
            0.08821628694558065,
            -62.184424738109676,
        ),
    ];

    #[test]
    fn polynomial_models_reach_the_minimum() {
        let n = 400;
        let u = noise(n, 12345);
        let e: Vec<f64> = noise(n, 999).iter().map(|e| 0.3 * e).collect();
        for (name, [na, nb, nc, nd, nf, nk], planted, minimum, loss, errors) in CASES {
            let orders = Orders {
                na,
                nb,
                nc,
                nd,
                nf,
                nk,
            };
            let model = Polynomials::from_parameters(planted, &orders);
            let disturbance = rational(&model.c, &model.d, &e);
            let w = rational(&model.b, &model.f, &delayed(&u, nk, 1.0));
            let sum: Vec<f64> = w.iter().zip(&disturbance).map(|(w, d)| w + d).collect();
            let y = rational(&[1.0], &model.a, &sum);
            let fit = fit_polynomial_model(&y, &u, &orders, 100, 1e-10).expect(name);
            assert!(fit.converged, "{name}");
            close(name, &fit.model.parameters(), minimum, 1e-7);
            assert!(
                (fit.loss / loss - 1.0).abs() < 1e-10,
                "{name}: {}",
                fit.loss
            );
            let found: Vec<f64> = fit.covariance.diag().iter().map(|v| v.sqrt()).collect();
            close(name, &found, errors, 1e-6);

            // Without a disturbance, the planted coefficients
            let y = rational(&[1.0], &model.a, &w);
            let clean = Orders {
                nc: 0,
                nd: 0,
                ..orders
            };
            let fit = fit_polynomial_model(&y, &u, &clean, 100, 1e-12).expect(name);
            let model = Polynomials {
                c: monic(0),
                d: monic(0),
                ..model
            };
            close(name, &fit.model.parameters(), &model.parameters(), 1e-9);
            assert!(fit.loss < 1e-20, "{name}: {}", fit.loss);
        }
    }

    #[test]
    fn time_series_models_maximize_the_likelihood() {
        let e = noise(300, 777);
        for (p, q, planted, maximum, variance, likelihood) in ARMA {
            let with_one = |rest: &[f64]| [&[1.0], rest].concat();
            let x = rational(&with_one(&planted[p..]), &with_one(&planted[..p]), &e);
            let fit = fit_arma(&x, p, q, 100, 1e-9).expect("fit");
            close(
                "arma",
                &[&fit.ar[1..], &fit.ma[1..]].concat(),
                maximum,
                1e-5,
            );
            assert!((fit.variance - variance).abs() < 1e-8);
            assert!(
                (fit.log_likelihood - likelihood).abs() < 1e-6,
                "{}",
                fit.log_likelihood
            );
        }
    }

    #[test]
    fn dependent_columns() {
        let a = vec![1.0, 2.0, 3.0, 4.0];
        let twice = vec![2.0, 4.0, 6.0, 8.0];
        let b = vec![1.0, 0.0, 1.0, 0.0];
        let y: Vec<f64> = (0..4).map(|i| 3.0 * a[i] - b[i]).collect();
        let (x, covariance) = least_squares(&[a, twice, b], &y);
        close("solution", &x, &[3.0, 0.0, -1.0], 1e-14);
        // Inverse of [[30, 4], [4, 2]]
        close(
            "covariance",
            &covariance.row(0).to_vec(),
            &[2.0 / 44.0, 0.0, -4.0 / 44.0],
            1e-15,
        );
    }

    #[test]
    fn stability() {
        assert!(is_stable(&[1.0]) && is_stable(&[1.0, -1.2, 0.5]) && is_stable(&[1.0, 0.0, -0.99]));
        assert!(!is_stable(&[1.0, -2.1, 1.1]) && !is_stable(&[1.0, 1.0]));
        let polynomial = stabilised(vec![1.0, -2.5, 1.0]);
        close("reflected", &polynomial, &[1.0, -1.0, 0.25], 1e-12);
    }
}
