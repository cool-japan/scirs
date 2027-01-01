//! Krylov iterations shared by the solvers of [`crate::linalg`] and
//! [`crate::iterative_solvers`].
//!
//! All of them precondition from the right, so that the residual that the
//! recurrence carries is that of the system that was asked for. A solution is
//! reported as converged only after `b - A x` was computed from its definition.
//!
//! Breakdown is judged by the angle between two vectors, never by the size of
//! an inner product: `(r̂, r)` is of the order of `||r||²` and passes every
//! absolute threshold long before a small residual is reached.

use crate::error::{SparseError, SparseResult};
use scirs2_core::numeric::Float;
use std::collections::VecDeque;

/// `y = M x` for a vector `x`.
pub(crate) type Apply<'a, F> = &'a dyn Fn(&[F]) -> SparseResult<Vec<F>>;

/// What an iteration ended with.
pub(crate) struct Outcome<F> {
    pub x: Vec<F>,
    pub iterations: usize,
    /// `||b - A x||`
    pub residual_norm: F,
    pub converged: bool,
    pub message: String,
}

/// How often a restart may fail to halve the residual before the iteration ends.
const MAX_STALLS: usize = 4;

pub(crate) fn dot<F: Float>(x: &[F], y: &[F]) -> F {
    x.iter().zip(y).fold(F::zero(), |sum, (&a, &b)| sum + a * b)
}

pub(crate) fn norm2<F: Float>(x: &[F]) -> F {
    dot(x, x).sqrt()
}

/// `y += a x`
pub(crate) fn axpy<F: Float>(a: F, x: &[F], y: &mut [F]) {
    for (yi, &xi) in y.iter_mut().zip(x) {
        *yi = *yi + a * xi;
    }
}

/// The starting vector: `x0` after a check of its length, or zero.
pub(crate) fn initial_guess<F: Float>(x0: Option<&Vec<F>>, n: usize) -> SparseResult<Vec<F>> {
    match x0 {
        Some(x) if x.len() == n => Ok(x.clone()),
        Some(x) => Err(SparseError::DimensionMismatch {
            expected: n,
            found: x.len(),
        }),
        None => Ok(vec![F::zero(); n]),
    }
}

fn residual<F: Float>(a: Apply<F>, b: &[F], x: &[F]) -> SparseResult<Vec<F>> {
    let ax = a(x)?;
    Ok(b.iter().zip(&ax).map(|(&bi, &axi)| bi - axi).collect())
}

fn precondition<F: Float>(m: Option<Apply<F>>, x: &[F]) -> SparseResult<Vec<F>> {
    match m {
        Some(m) => m(x),
        None => Ok(x.to_vec()),
    }
}

/// `p` is zero, or orthogonal to working accuracy, for two vectors of these norms.
fn vanishes<F: Float>(p: F, norm_x: F, norm_y: F) -> bool {
    !p.is_finite() || p.abs() <= F::epsilon() * norm_x * norm_y
}

/// Why one run of a recurrence ended.
enum Stop {
    /// The residual of the recurrence is below the tolerance.
    Small,
    /// An inner product that the recurrence divides by vanished.
    Breakdown(&'static str),
    /// The iterations are used up.
    Exhausted,
}

/// Runs `cycle` from the true residual until that is small enough, starting
/// over after a breakdown and after a residual that had drifted away.
fn restarted<F, C>(
    a: Apply<F>,
    b: &[F],
    mut x: Vec<F>,
    tolerance: F,
    max_iter: usize,
    mut cycle: C,
) -> SparseResult<Outcome<F>>
where
    F: Float,
    C: FnMut(&mut Vec<F>, Vec<F>, &mut usize) -> SparseResult<Stop>,
{
    let half = F::one() / (F::one() + F::one());
    let mut r = residual(a, b, &x)?;
    let mut rnorm = norm2(&r);
    let mut iterations = 0;
    let mut stalls = 0;
    let mut message = String::from("Maximum iterations reached");

    if rnorm <= tolerance {
        return Ok(Outcome {
            x,
            iterations,
            residual_norm: rnorm,
            converged: true,
            message: "Converged with initial guess".to_string(),
        });
    }

    while iterations < max_iter {
        let before = iterations;
        let mut candidate = x.clone();
        let stop = cycle(&mut candidate, r.clone(), &mut iterations)?;
        let r_new = residual(a, b, &candidate)?;
        let rnorm_new = norm2(&r_new);
        // None of these methods is monotone: a run may leave more than it found.
        let better = rnorm_new < rnorm;
        let halved = rnorm_new <= half * rnorm;
        if better {
            x = candidate;
            r = r_new;
            rnorm = rnorm_new;
        }
        if rnorm <= tolerance {
            message = "Converged".to_string();
            break;
        }
        stalls = if halved { 0 } else { stalls + 1 };
        match stop {
            Stop::Exhausted => break,
            Stop::Breakdown(what) if iterations == before || !better || stalls > MAX_STALLS => {
                message = format!("breakdown: {what}");
                break;
            }
            Stop::Small if !better || stalls > MAX_STALLS => {
                message = "Stagnated: the residual cannot be reduced further in this precision"
                    .to_string();
                break;
            }
            _ => {}
        }
    }

    Ok(Outcome {
        x,
        iterations,
        residual_norm: rnorm,
        converged: rnorm <= tolerance,
        message,
    })
}

/// BiCGSTAB (H. A. van der Vorst, SIAM J. Sci. Stat. Comput. 13, 1992, 631-644).
pub(crate) fn bicgstab<F: Float>(
    a: Apply<F>,
    m: Option<Apply<F>>,
    b: &[F],
    x0: Vec<F>,
    tolerance: F,
    max_iter: usize,
) -> SparseResult<Outcome<F>> {
    restarted(a, b, x0, tolerance, max_iter, |x, mut r, iterations| {
        let shadow = r.clone();
        let shadow_norm = norm2(&shadow);
        let mut p = r.clone();
        let mut rho = dot(&shadow, &r);
        while *iterations < max_iter {
            let p_hat = precondition(m, &p)?;
            let v = a(&p_hat)?;
            let sigma = dot(&shadow, &v);
            if vanishes(sigma, shadow_norm, norm2(&v)) {
                return Ok(Stop::Breakdown("(r_hat, A p) ≈ 0"));
            }
            let alpha = rho / sigma;
            axpy(alpha, &p_hat, x);
            axpy(-alpha, &v, &mut r);
            *iterations += 1;
            let s_norm = norm2(&r);
            if s_norm <= tolerance {
                return Ok(Stop::Small);
            }

            let s_hat = precondition(m, &r)?;
            let t = a(&s_hat)?;
            let t_norm = norm2(&t);
            let ts = dot(&t, &r);
            if vanishes(ts, t_norm, s_norm) {
                return Ok(Stop::Breakdown("(A s, s) ≈ 0"));
            }
            let omega = ts / (t_norm * t_norm);
            axpy(omega, &s_hat, x);
            axpy(-omega, &t, &mut r);
            let r_norm = norm2(&r);
            if r_norm <= tolerance {
                return Ok(Stop::Small);
            }

            let rho_new = dot(&shadow, &r);
            if vanishes(rho_new, shadow_norm, r_norm) {
                return Ok(Stop::Breakdown("rho ≈ 0"));
            }
            let beta = (rho_new / rho) * (alpha / omega);
            rho = rho_new;
            for ((pi, &ri), &vi) in p.iter_mut().zip(&r).zip(&v) {
                *pi = ri + beta * (*pi - omega * vi);
            }
        }
        Ok(Stop::Exhausted)
    })
}

/// CGS (P. Sonneveld, SIAM J. Sci. Stat. Comput. 10, 1989, 36-52).
pub(crate) fn cgs<F: Float>(
    a: Apply<F>,
    m: Option<Apply<F>>,
    b: &[F],
    x0: Vec<F>,
    tolerance: F,
    max_iter: usize,
) -> SparseResult<Outcome<F>> {
    restarted(a, b, x0, tolerance, max_iter, |x, mut r, iterations| {
        let shadow = r.clone();
        let shadow_norm = norm2(&shadow);
        let mut u = r.clone();
        let mut p = r.clone();
        let mut rho = dot(&shadow, &r);
        while *iterations < max_iter {
            let v = a(&precondition(m, &p)?)?;
            let sigma = dot(&shadow, &v);
            if vanishes(sigma, shadow_norm, norm2(&v)) {
                return Ok(Stop::Breakdown("sigma ≈ 0"));
            }
            let alpha = rho / sigma;
            let q: Vec<F> = u.iter().zip(&v).map(|(&ui, &vi)| ui - alpha * vi).collect();
            let uq: Vec<F> = u.iter().zip(&q).map(|(&ui, &qi)| ui + qi).collect();
            let uq_hat = precondition(m, &uq)?;
            axpy(alpha, &uq_hat, x);
            axpy(-alpha, &a(&uq_hat)?, &mut r);
            *iterations += 1;
            let r_norm = norm2(&r);
            if r_norm <= tolerance {
                return Ok(Stop::Small);
            }

            let rho_new = dot(&shadow, &r);
            if vanishes(rho_new, shadow_norm, r_norm) {
                return Ok(Stop::Breakdown("rho ≈ 0"));
            }
            let beta = rho_new / rho;
            rho = rho_new;
            for i in 0..r.len() {
                u[i] = r[i] + beta * q[i];
                p[i] = u[i] + beta * (q[i] + beta * p[i]);
            }
        }
        Ok(Stop::Exhausted)
    })
}

/// BiCG (R. Fletcher, Lecture Notes in Mathematics 506, 1976, 73-89).
///
/// `at` and `mt` apply the transposed matrix and the transposed preconditioner.
#[allow(clippy::too_many_arguments)]
pub(crate) fn bicg<F: Float>(
    a: Apply<F>,
    at: Apply<F>,
    m: Option<Apply<F>>,
    mt: Option<Apply<F>>,
    b: &[F],
    x0: Vec<F>,
    tolerance: F,
    max_iter: usize,
) -> SparseResult<Outcome<F>> {
    restarted(a, b, x0, tolerance, max_iter, |x, mut r, iterations| {
        let mut r_star = r.clone();
        let mut p = precondition(m, &r)?;
        let mut p_star = precondition(mt, &r_star)?;
        let mut rho = dot(&r_star, &p);
        while *iterations < max_iter {
            let q = a(&p)?;
            let q_star = at(&p_star)?;
            let sigma = dot(&p_star, &q);
            if vanishes(sigma, norm2(&p_star), norm2(&q)) {
                return Ok(Stop::Breakdown("(p_star, q) ≈ 0"));
            }
            let alpha = rho / sigma;
            axpy(alpha, &p, x);
            axpy(-alpha, &q, &mut r);
            axpy(-alpha, &q_star, &mut r_star);
            *iterations += 1;
            if norm2(&r) <= tolerance {
                return Ok(Stop::Small);
            }

            let z = precondition(m, &r)?;
            let z_star = precondition(mt, &r_star)?;
            let rho_new = dot(&r_star, &z);
            if vanishes(rho_new, norm2(&r_star), norm2(&z)) {
                return Ok(Stop::Breakdown("rho ≈ 0"));
            }
            let beta = rho_new / rho;
            rho = rho_new;
            for i in 0..r.len() {
                p[i] = z[i] + beta * p[i];
                p_star[i] = z_star[i] + beta * p_star[i];
            }
        }
        Ok(Stop::Exhausted)
    })
}

/// Restarted GMRES (Y. Saad, M. H. Schultz, SIAM J. Sci. Stat. Comput. 7, 1986,
/// 856-869).
///
/// Every cycle searches `restart` directions. Where the method was restarted
/// before, the last of them are the corrections of the cycles before (A. H.
/// Baker, E. R. Jessup, T. Manteuffel, SIAM J. Matrix Anal. Appl. 26, 2005,
/// 962-984): without them the method forgets everything at a restart and
/// all but stands still for matrices such as the discrete Laplacian.
pub(crate) fn gmres<F: Float>(
    a: Apply<F>,
    m: Option<Apply<F>>,
    b: &[F],
    x0: Vec<F>,
    restart: usize,
    tolerance: F,
    max_iter: usize,
) -> SparseResult<Outcome<F>> {
    let restart = restart.clamp(1, b.len().max(1));
    let keep = (restart / 4).min(12);
    let mut corrections: VecDeque<Vec<F>> = VecDeque::with_capacity(keep);
    let zero = F::zero();

    let mut x = x0;
    let mut r = residual(a, b, &x)?;
    let mut rnorm = norm2(&r);
    let mut iterations = 0;
    if rnorm <= tolerance {
        return Ok(Outcome {
            x,
            iterations,
            residual_norm: rnorm,
            converged: true,
            message: "Converged with initial guess".to_string(),
        });
    }

    let mut message = String::from("Maximum iterations reached");
    while iterations < max_iter {
        let mut basis: Vec<Vec<F>> = vec![r.iter().map(|&ri| ri / rnorm).collect()];
        let mut directions: Vec<Vec<F>> = Vec::with_capacity(restart);
        // Columns of the triangular factor of the Hessenberg matrix.
        let mut columns: Vec<Vec<F>> = Vec::with_capacity(restart);
        let mut rotations: Vec<(F, F)> = Vec::with_capacity(restart);
        let mut g = vec![rnorm];
        let krylov = restart - corrections.len();

        while columns.len() < restart && iterations < max_iter {
            let j = columns.len();
            let z = if j < krylov {
                precondition(m, &basis[j])?
            } else {
                corrections[j - krylov].clone()
            };
            let mut w = a(&z)?;
            let w_norm = norm2(&w);
            iterations += 1;

            let mut h = vec![zero; j + 1];
            for _ in 0..2 {
                for (hi, v) in h.iter_mut().zip(&basis) {
                    let c = dot(v, &w);
                    *hi = *hi + c;
                    axpy(-c, v, &mut w);
                }
            }
            let mut below = norm2(&w);
            let exhausted = below <= F::epsilon() * w_norm;
            if exhausted {
                below = zero;
            }
            for (i, &(c, s)) in rotations.iter().enumerate() {
                let t = c * h[i] + s * h[i + 1];
                h[i + 1] = c * h[i + 1] - s * h[i];
                h[i] = t;
            }
            let diagonal = h[j].hypot(below);
            if diagonal <= F::epsilon() * w_norm {
                // `A z` lies in the image of the directions before it.
                if j >= krylov {
                    // A correction that brings nothing new; drop it.
                    corrections.remove(j - krylov);
                    if columns.len() >= krylov + corrections.len() {
                        break;
                    }
                    continue;
                }
                break;
            }
            let (c, s) = (h[j] / diagonal, below / diagonal);
            h[j] = diagonal;
            let gj = g[j];
            g[j] = c * gj;
            g.push(-s * gj);
            rotations.push((c, s));
            columns.push(h);
            directions.push(z);
            if exhausted || g[j + 1].abs() <= tolerance {
                break;
            }
            basis.push(w.iter().map(|&wi| wi / below).collect());
            if columns.len() >= krylov + corrections.len() {
                break;
            }
        }

        let k = columns.len();
        let mut y = vec![zero; k];
        for i in (0..k).rev() {
            let mut sum = g[i];
            for j in i + 1..k {
                sum = sum - columns[j][i] * y[j];
            }
            y[i] = sum / columns[i][i];
        }
        let mut dx = vec![zero; b.len()];
        for (&yi, z) in y.iter().zip(&directions) {
            axpy(yi, z, &mut dx);
        }
        let dx_norm = norm2(&dx);
        let mut candidate = x.clone();
        axpy(F::one(), &dx, &mut candidate);
        let r_new = residual(a, b, &candidate)?;
        let rnorm_new = norm2(&r_new);

        // Each cycle minimises over a space that contains zero, so that a
        // residual that does not shrink will not do so later either.
        let better = rnorm_new < rnorm;
        let progress = rnorm_new <= rnorm * (F::one() - F::epsilon().sqrt());
        if better {
            x = candidate;
            r = r_new;
            rnorm = rnorm_new;
        }
        if rnorm <= tolerance {
            message = "Converged".to_string();
            break;
        }
        if !progress && iterations < max_iter {
            message = "Stagnated: a restart did not reduce the residual".to_string();
            break;
        }
        if keep > 0 && dx_norm > zero {
            if corrections.len() == keep {
                corrections.pop_back();
            }
            corrections.push_front(dx.iter().map(|&d| d / dx_norm).collect());
        }
    }

    Ok(Outcome {
        x,
        iterations,
        residual_norm: rnorm,
        converged: rnorm <= tolerance,
        message,
    })
}

/// QMR with coupled two-term recurrences and without look-ahead (R. W. Freund,
/// N. M. Nachtigal, SIAM J. Sci. Comput. 15, 1994, 313-337).
#[allow(clippy::too_many_arguments)]
pub(crate) fn qmr<F: Float>(
    a: Apply<F>,
    at: Apply<F>,
    m: Option<Apply<F>>,
    mt: Option<Apply<F>>,
    b: &[F],
    x0: Vec<F>,
    tolerance: F,
    max_iter: usize,
) -> SparseResult<Outcome<F>> {
    let zero = F::zero();
    let one = F::one();
    restarted(a, b, x0, tolerance, max_iter, |x, mut r, iterations| {
        let n = r.len();
        // Lanczos vectors for `A M⁻¹` (v) and its transpose (z = M⁻ᵀ w).
        let mut v = r.clone();
        let mut w = r.clone();
        let mut z = precondition(mt, &w)?;
        let mut rho = norm2(&v);
        let mut xi = norm2(&z);
        let mut p: Vec<F> = vec![zero; n];
        let mut q: Vec<F> = vec![zero; n];
        let mut d: Vec<F> = vec![zero; n];
        let mut s: Vec<F> = vec![zero; n];
        let (mut gamma, mut eta, mut theta, mut epsilon) = (one, -one, zero, zero);

        while *iterations < max_iter {
            if rho == zero || xi == zero {
                return Ok(Stop::Breakdown("the Lanczos process ended"));
            }
            for i in 0..n {
                v[i] = v[i] / rho;
                w[i] = w[i] / xi;
                z[i] = z[i] / xi;
            }
            let delta = dot(&z, &v);
            if vanishes(delta, one, one) {
                return Ok(Stop::Breakdown("(z, y) ≈ 0"));
            }
            let y_hat = precondition(m, &v)?;
            if epsilon == zero {
                p.clone_from(&y_hat);
                q.clone_from(&z);
            } else {
                let (cp, cq) = (xi * delta / epsilon, rho * delta / epsilon);
                for i in 0..n {
                    p[i] = y_hat[i] - cp * p[i];
                    q[i] = z[i] - cq * q[i];
                }
            }
            let ap = a(&p)?;
            epsilon = dot(&q, &ap);
            if vanishes(epsilon, norm2(&q), norm2(&ap)) {
                return Ok(Stop::Breakdown("(q, A p) ≈ 0"));
            }
            let beta = epsilon / delta;
            let atq = at(&q)?;
            for i in 0..n {
                v[i] = ap[i] - beta * v[i];
                w[i] = atq[i] - beta * w[i];
            }
            z = precondition(mt, &w)?;
            let rho_old = rho;
            rho = norm2(&v);
            xi = norm2(&z);

            let theta_old = theta;
            let gamma_old = gamma;
            theta = rho / (gamma_old * beta.abs());
            gamma = one / (one + theta * theta).sqrt();
            eta = -eta * rho_old * gamma * gamma / (beta * gamma_old * gamma_old);
            let c = (theta_old * gamma) * (theta_old * gamma);
            for i in 0..n {
                d[i] = eta * p[i] + c * d[i];
                s[i] = eta * ap[i] + c * s[i];
                x[i] = x[i] + d[i];
                r[i] = r[i] - s[i];
            }
            *iterations += 1;
            if norm2(&r) <= tolerance {
                return Ok(Stop::Small);
            }
        }
        Ok(Stop::Exhausted)
    })
}

/// MINRES (C. C. Paige, M. A. Saunders, SIAM J. Numer. Anal. 12, 1975, 617-629)
/// for a symmetric matrix and a symmetric positive definite preconditioner.
pub(crate) fn minres<F: Float>(
    a: Apply<F>,
    m: Option<Apply<F>>,
    b: &[F],
    x0: Vec<F>,
    tolerance: F,
    max_iter: usize,
) -> SparseResult<Outcome<F>> {
    let zero = F::zero();
    let one = F::one();
    let half = one / (one + one);
    restarted(a, b, x0, tolerance, max_iter, |x, r, iterations| {
        let n = r.len();
        // The recurrence knows the residual in the norm of the preconditioner;
        // the reduction that is needed carries over well enough to stop there.
        let reduction = half * tolerance / norm2(&r);
        let mut y = precondition(m, &r)?;
        let lanczos_norm = |r: &[F], y: &[F]| -> SparseResult<F> {
            let square = dot(r, y);
            if square < zero {
                return Err(SparseError::ComputationError(
                    "MINRES needs a positive definite preconditioner".to_string(),
                ));
            }
            Ok(square.sqrt())
        };
        let mut beta = lanczos_norm(&r, &y)?;
        let target = reduction * beta;
        let mut phi_bar = beta;
        let mut beta_old = zero;
        let mut r_old = vec![zero; n];
        let mut r_cur = r;
        let (mut c, mut s) = (-one, zero);
        let (mut delta_bar, mut epsilon) = (zero, zero);
        let mut w_old = vec![zero; n];
        let mut w = vec![zero; n];

        while *iterations < max_iter {
            if beta == zero {
                return Ok(Stop::Breakdown("the Lanczos process ended"));
            }
            let v: Vec<F> = y.iter().map(|&yi| yi / beta).collect();
            let mut next = a(&v)?;
            if beta_old > zero {
                axpy(-beta / beta_old, &r_old, &mut next);
            }
            let alpha = dot(&v, &next);
            axpy(-alpha / beta, &r_cur, &mut next);
            r_old = std::mem::replace(&mut r_cur, next);
            y = precondition(m, &r_cur)?;
            beta_old = beta;
            beta = lanczos_norm(&r_cur, &y)?;

            let epsilon_old = epsilon;
            let delta = c * delta_bar + s * alpha;
            let gamma_bar = s * delta_bar - c * alpha;
            epsilon = s * beta;
            delta_bar = -c * beta;
            let gamma = gamma_bar.hypot(beta);
            if gamma <= F::epsilon() * (alpha.abs() + beta_old) {
                return Ok(Stop::Breakdown("the matrix is singular"));
            }
            c = gamma_bar / gamma;
            s = beta / gamma;
            let phi = c * phi_bar;
            phi_bar = s * phi_bar;
            for i in 0..n {
                let new = (v[i] - epsilon_old * w_old[i] - delta * w[i]) / gamma;
                w_old[i] = w[i];
                w[i] = new;
                x[i] = x[i] + phi * new;
            }
            *iterations += 1;
            if phi_bar.abs() <= target {
                return Ok(Stop::Small);
            }
        }
        Ok(Stop::Exhausted)
    })
}

/// What [`gcro`] returns: the outcome and the norm of the residual before the
/// first and after every outer iteration.
pub(crate) type WithHistory<F> = (Outcome<F>, Vec<F>);

/// GMRES cycles nested in a truncated GCR method (E. de Sturler, SIAM J. Numer.
/// Anal. 36, 1999, 864-889): the inner cycle works orthogonally to the images
/// `C = A U` of the last `keep` corrections, the oldest of which is dropped.
/// Iterations are outer ones.
pub(crate) fn gcro<F: Float>(
    a: Apply<F>,
    b: &[F],
    x0: Vec<F>,
    inner: usize,
    keep: usize,
    tolerance: F,
    max_iter: usize,
) -> SparseResult<WithHistory<F>> {
    let zero = F::zero();
    let inner = inner.clamp(1, b.len().max(1));
    let mut x = x0;
    let mut r = residual(a, b, &x)?;
    let mut rnorm = norm2(&r);
    let mut history = vec![rnorm];
    // Pairs (u, c) with c = A u and orthonormal c.
    let mut outer: VecDeque<(Vec<F>, Vec<F>)> = VecDeque::new();
    let mut iterations = 0;
    let mut message = String::from("Maximum iterations reached");
    if rnorm <= tolerance {
        message = "Converged with initial guess".to_string();
    }

    while rnorm > tolerance && iterations < max_iter {
        iterations += 1;
        let mut basis: Vec<Vec<F>> = vec![r.iter().map(|&ri| ri / rnorm).collect()];
        let mut columns: Vec<Vec<F>> = Vec::new();
        let mut projections: Vec<Vec<F>> = Vec::new();
        let mut rotations: Vec<(F, F)> = Vec::new();
        let mut g = vec![rnorm];
        while columns.len() < inner {
            let j = columns.len();
            let mut w = a(&basis[j])?;
            let w_norm = norm2(&w);
            let mut onto_c = vec![zero; outer.len()];
            let mut h = vec![zero; j + 1];
            for _ in 0..2 {
                for (bi, (_, c)) in onto_c.iter_mut().zip(&outer) {
                    let t = dot(c, &w);
                    *bi = *bi + t;
                    axpy(-t, c, &mut w);
                }
                for (hi, v) in h.iter_mut().zip(&basis) {
                    let t = dot(v, &w);
                    *hi = *hi + t;
                    axpy(-t, v, &mut w);
                }
            }
            let mut below = norm2(&w);
            if below <= F::epsilon() * w_norm {
                below = zero;
            }
            for (i, &(c, s)) in rotations.iter().enumerate() {
                let t = c * h[i] + s * h[i + 1];
                h[i + 1] = c * h[i + 1] - s * h[i];
                h[i] = t;
            }
            let diagonal = h[j].hypot(below);
            if diagonal <= F::epsilon() * w_norm {
                break;
            }
            let (c, s) = (h[j] / diagonal, below / diagonal);
            h[j] = diagonal;
            let gj = g[j];
            g[j] = c * gj;
            g.push(-s * gj);
            rotations.push((c, s));
            columns.push(h);
            projections.push(onto_c);
            if below == zero || g[j + 1].abs() <= tolerance {
                break;
            }
            basis.push(w.iter().map(|&wi| wi / below).collect());
        }

        let k = columns.len();
        let mut y = vec![zero; k];
        for i in (0..k).rev() {
            let mut sum = g[i];
            for j in i + 1..k {
                sum = sum - columns[j][i] * y[j];
            }
            y[i] = sum / columns[i][i];
        }
        let mut u = vec![zero; b.len()];
        for (j, &yj) in y.iter().enumerate() {
            axpy(yj, &basis[j], &mut u);
            for (&t, (uc, _)) in projections[j].iter().zip(&outer) {
                axpy(-t * yj, uc, &mut u);
            }
        }
        let mut c = a(&u)?;
        // `c` is orthogonal to the older images up to rounding; keep it so.
        for (uc, cc) in &outer {
            let t = dot(cc, &c);
            axpy(-t, cc, &mut c);
            axpy(-t, uc, &mut u);
        }
        let c_norm = norm2(&c);
        if c_norm == zero || !c_norm.is_finite() {
            message = "breakdown: the search directions are exhausted".to_string();
            break;
        }
        for (ui, ci) in u.iter_mut().zip(c.iter_mut()) {
            *ui = *ui / c_norm;
            *ci = *ci / c_norm;
        }
        axpy(dot(&c, &r), &u, &mut x);
        r = residual(a, b, &x)?;
        let before = rnorm;
        rnorm = norm2(&r);
        history.push(rnorm);
        if rnorm <= tolerance {
            message = "Converged".to_string();
            break;
        }
        if rnorm > before * (F::one() - F::epsilon().sqrt()) {
            message = "Stagnated: an outer iteration did not reduce the residual".to_string();
            break;
        }
        if outer.len() >= keep {
            outer.pop_front();
        }
        if keep > 0 {
            outer.push_back((u, c));
        }
    }

    Ok((
        Outcome {
            x,
            iterations,
            residual_norm: rnorm,
            converged: rnorm <= tolerance,
            message,
        },
        history,
    ))
}
