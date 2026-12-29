//! Kernels for the analysis and the reduction of state-space systems: Gramians, balancing, the
//! subspaces of Kalman's decomposition and the optimal approximation in the Hankel norm

use crate::error::{SignalError, SignalResult};
use scirs2_core::ndarray::{concatenate, s, Array2, Axis};
use scirs2_core::numeric::matrix_functions::signm;
use scirs2_linalg::matrix_equations::{solve_continuous_lyapunov, solve_discrete_lyapunov};

type Matrix = Array2<f64>;

fn failed(e: impl std::fmt::Display) -> SignalError {
    SignalError::ComputationError(e.to_string())
}

fn largest(a: &Matrix) -> f64 {
    a.iter().fold(0.0, |m, x| m.max(x.abs()))
}

fn solve(a: &Matrix, b: &Matrix) -> SignalResult<Matrix> {
    scirs2_linalg::solve_multiple(&a.view(), &b.view(), None).map_err(failed)
}

/// The Gramian `X` with `A X + X A' + Q = 0`, or `A X A' - X + Q = 0` for discrete time.
///
/// # Errors
///
/// If the system is not stable, because then the integral (or sum) that defines the Gramian
/// diverges.
pub(crate) fn gramian(a: &Matrix, q: &Matrix, discrete: bool) -> SignalResult<Matrix> {
    let poles = scirs2_linalg::eigvals(&a.view(), None).map_err(failed)?;
    let stable = |z: &scirs2_core::numeric::Complex64| match discrete {
        true => z.norm() < 1.0,
        false => z.re < 0.0,
    };
    if !poles.iter().all(stable) {
        return Err(SignalError::ComputationError(
            "Gramians exist for stable systems only".to_string(),
        ));
    }
    let x = match discrete {
        true => solve_discrete_lyapunov(&a.view(), &q.view()),
        false => solve_continuous_lyapunov(&a.view(), &q.mapv(|v| -v).view()),
    }
    .map_err(failed)?;
    Ok((&x + &x.t()) * 0.5)
}

/// A balanced system: `W'A T`, `W'B`, `C T` with `W'T = I`
pub(crate) struct Balanced {
    /// All Hankel singular values
    pub(crate) values: Vec<f64>,
    /// `T`
    pub(crate) right: Matrix,
    /// `W'`
    pub(crate) left: Matrix,
}

/// Square root method, with the `order` largest Hankel singular values.
///
/// # Errors
///
/// If fewer than `order` states are both controllable and observable.
pub(crate) fn balance(wc: &Matrix, wo: &Matrix, order: usize) -> SignalResult<Balanced> {
    // W = L L' also for a singular Gramian, without the roots of its rounding errors
    let root = |w: &Matrix| -> SignalResult<Matrix> {
        let (values, mut vectors) = scirs2_linalg::eigh(&w.view(), None).map_err(failed)?;
        let level = f64::EPSILON * values.len() as f64 * values.iter().fold(0.0, |m, v| v.max(m));
        for (mut column, value) in vectors.columns_mut().into_iter().zip(&values) {
            column *= if *value > level { value.sqrt() } else { 0.0 };
        }
        Ok(vectors)
    };
    let (l, k) = (root(wc)?, root(wo)?);
    let (u, values, vt) = scirs2_linalg::svd(&k.t().dot(&l).view(), true, None).map_err(failed)?;
    let level = 1e2 * f64::EPSILON * values.first().copied().unwrap_or(0.0);
    if order > 0 && values.get(order - 1).map_or(true, |v| *v <= level) {
        return Err(SignalError::ComputationError(format!(
            "fewer than {order} states are both controllable and observable"
        )));
    }
    let mut right = l.dot(&vt.t().slice(s![.., ..order]));
    let mut left = k.dot(&u.slice(s![.., ..order])).reversed_axes();
    for i in 0..order {
        let factor = 1.0 / values[i].sqrt();
        right.column_mut(i).mapv_inplace(|x| x * factor);
        left.row_mut(i).mapv_inplace(|x| x * factor);
    }
    Ok(Balanced {
        values: values.to_vec(),
        right,
        left: left.as_standard_layout().to_owned(),
    })
}

/// Orthonormal basis of the range of `m`, of the singular values above `level`
fn range(m: &Matrix, level: f64) -> SignalResult<Matrix> {
    if m.is_empty() {
        return Ok(Matrix::zeros((m.nrows(), 0)));
    }
    let (u, values, _) = scirs2_linalg::svd(&m.view(), false, None).map_err(failed)?;
    let rank = values.iter().filter(|v| **v > level).count();
    Ok(u.slice(s![.., ..rank]).to_owned())
}

/// Orthonormal basis of the vectors of the range of `within` that are orthogonal to the
/// orthonormal columns of `without`
fn outside(within: &Matrix, without: &Matrix, count: usize) -> SignalResult<Matrix> {
    if count == 0 {
        return Ok(Matrix::zeros((within.nrows(), 0)));
    }
    let rest = within - &without.dot(&without.t().dot(within));
    let (u, _, _) = scirs2_linalg::svd(&rest.view(), false, None).map_err(failed)?;
    Ok(u.slice(s![.., ..count]).to_owned())
}

/// Orthonormal basis of the states that the inputs can reach: the range of `[B, A B, A^2 B, ...]`,
/// built step by step, because the powers lose the small directions
pub(crate) fn reachable(a: &Matrix, b: &Matrix, tolerance: f64) -> SignalResult<Matrix> {
    let mut basis = range(b, tolerance * largest(b))?;
    let mut newest = basis.clone();
    while newest.ncols() > 0 && basis.ncols() < a.nrows() {
        let image = a.dot(&newest);
        let mut rest = &image - &basis.dot(&basis.t().dot(&image));
        // a second time against rounding errors
        rest = &rest - &basis.dot(&basis.t().dot(&rest));
        newest = range(&rest, tolerance * largest(a))?;
        basis = concatenate(Axis(1), &[basis.view(), newest.view()]).map_err(failed)?;
    }
    Ok(basis)
}

/// Bases of the four parts of the state space (Kalman): controllable and observable, controllable
/// only, observable only, and neither. Together they span the space.
pub(crate) struct Parts {
    pub(crate) both: Matrix,
    pub(crate) controllable_only: Matrix,
    pub(crate) observable_only: Matrix,
    pub(crate) neither: Matrix,
}

pub(crate) fn kalman_parts(
    a: &Matrix,
    b: &Matrix,
    c: &Matrix,
    tolerance: f64,
) -> SignalResult<Parts> {
    let n = a.nrows();
    let eye = Matrix::eye(n);
    let reached = reachable(a, b, tolerance)?;
    // the orthogonal complement of the unobservable states
    let seen = reachable(&a.t().to_owned(), &c.t().to_owned(), tolerance)?;
    let hidden = outside(&eye, &seen, n - seen.ncols())?;

    let (both, controllable_only) = if reached.ncols() == 0 || seen.ncols() == 0 {
        (Matrix::zeros((n, 0)), reached)
    } else {
        // which combinations of reachable states can be seen?
        let view = seen.t().dot(&reached);
        let (_, values, vt) = scirs2_linalg::svd(&view.view(), true, None).map_err(failed)?;
        let rank = values.iter().filter(|v| **v > tolerance.max(1e-12)).count();
        let turned = reached.dot(&vt.t());
        (
            turned.slice(s![.., ..rank]).to_owned(),
            turned.slice(s![.., rank..]).to_owned(),
        )
    };
    let neither = outside(
        &hidden,
        &controllable_only,
        hidden.ncols() - controllable_only.ncols().min(hidden.ncols()),
    )?;
    let others = concatenate(
        Axis(1),
        &[both.view(), controllable_only.view(), neither.view()],
    )
    .map_err(failed)?;
    let others_basis = range(&others, 1e-13)?;
    let observable_only = outside(&eye, &others_basis, n - others.ncols())?;
    Ok(Parts {
        both,
        controllable_only,
        observable_only,
        neither,
    })
}

/// State-space matrices
#[derive(Clone)]
pub(crate) struct System {
    pub(crate) a: Matrix,
    pub(crate) b: Matrix,
    pub(crate) c: Matrix,
    pub(crate) d: Matrix,
}

impl System {
    /// The restriction to the states `right z`, where `left right = I`
    pub(crate) fn project(&self, left: &Matrix, right: &Matrix) -> Self {
        Self {
            a: left.dot(&self.a).dot(right),
            b: left.dot(&self.b),
            c: self.c.dot(right),
            d: self.d.clone(),
        }
    }

    /// The system without the states that the inputs do not reach or the outputs do not show.
    /// The poles may lie anywhere.
    pub(crate) fn minimal(&self, tolerance: f64) -> SignalResult<Self> {
        let v = reachable(&self.a, &self.b, tolerance)?;
        let reached = self.project(&v.t().to_owned(), &v);
        let w = reachable(
            &reached.a.t().to_owned(),
            &reached.c.t().to_owned(),
            tolerance,
        )?;
        Ok(reached.project(&w.t().to_owned(), &w))
    }

    /// `(z - 1) / (z + 1)` in place of `z`: discrete to continuous time with the same Gramians
    fn to_continuous(&self) -> SignalResult<Self> {
        let eye = Matrix::eye(self.a.nrows());
        let shifted = &self.a + &eye;
        let b = solve(&shifted, &self.b)?;
        let c = solve(&shifted.t().to_owned(), &self.c.t().to_owned())?.reversed_axes();
        Ok(Self {
            a: solve(&shifted, &(&self.a - &eye))?,
            d: &self.d - &self.c.dot(&b),
            b: b * 2.0_f64.sqrt(),
            c: c.as_standard_layout().to_owned() * 2.0_f64.sqrt(),
        })
    }

    /// The inverse of [`Self::to_continuous`]
    fn to_discrete(&self) -> SignalResult<Self> {
        let eye = Matrix::eye(self.a.nrows());
        let shifted = &eye - &self.a;
        let b = solve(&shifted, &self.b)?;
        let c = solve(&shifted.t().to_owned(), &self.c.t().to_owned())?.reversed_axes();
        Ok(Self {
            a: solve(&shifted, &(&self.a + &eye))?,
            d: &self.d + &self.c.dot(&b),
            b: b * 2.0_f64.sqrt(),
            c: c.as_standard_layout().to_owned() * 2.0_f64.sqrt(),
        })
    }

    pub(crate) fn balance(&self, order: usize, discrete: bool) -> SignalResult<Balanced> {
        let wc = gramian(&self.a, &self.b.dot(&self.b.t()), discrete)?;
        let wo = gramian(&self.a.t().to_owned(), &self.c.t().dot(&self.c), discrete)?;
        balance(&wc, &wo, order)
    }

    /// The system of order `order` (or lower, if singular values coincide) nearest to this one in
    /// the Hankel norm, and all Hankel singular values (Glover, 1984). The distance is the first
    /// value that is left out.
    pub(crate) fn hankel_nearest(
        &self,
        order: usize,
        discrete: bool,
    ) -> SignalResult<(Self, Vec<f64>)> {
        if discrete {
            let (reduced, values) = self.to_continuous()?.hankel_nearest(order, false)?;
            return Ok((reduced.to_discrete()?, values));
        }
        let values = self.balance(0, false)?.values;
        let first = values.first().copied().unwrap_or(0.0);
        let rank = values.iter().filter(|v| **v > 1e-13 * first).count();
        let whole = self.balance(rank, false)?;
        let system = self.project(&whole.left, &whole.right);
        if order >= rank {
            return Ok((system, values));
        }
        let sigma = values[order];
        let same = |i: &usize| (values[*i] - sigma).abs() <= 1e-9 * sigma;
        // the states with the singular value sigma go to the end
        let mut states: Vec<usize> = (0..rank).filter(|i| !same(i)).collect();
        let kept = states.len();
        let wanted = states.iter().filter(|i| **i < order).count();
        states.extend((0..rank).filter(same));

        // as many inputs as outputs, with zeros
        let (p, m) = self.d.dim();
        let q = p.max(m);
        let a = system.a.select(Axis(0), &states).select(Axis(1), &states);
        let mut b = Matrix::zeros((rank, q));
        b.slice_mut(s![.., ..m])
            .assign(&system.b.select(Axis(0), &states));
        let mut c = Matrix::zeros((q, rank));
        c.slice_mut(s![..p, ..])
            .assign(&system.c.select(Axis(1), &states));
        let u = connecting(
            &c.slice(s![.., kept..]).t().to_owned(),
            &b.slice(s![kept.., ..]).to_owned(),
        )?;

        let (a, b, c) = (
            a.slice(s![..kept, ..kept]),
            b.slice(s![..kept, ..]),
            c.slice(s![.., ..kept]),
        );
        let weights: Vec<f64> = states[..kept].iter().map(|i| values[*i]).collect();
        let gamma = |i: usize| weights[i] * weights[i] - sigma * sigma;
        let (cu, ub) = (c.t().dot(&u), u.dot(&b.t()));
        let coupling = cu.dot(&b.t());
        let nearest = Self {
            a: Matrix::from_shape_fn((kept, kept), |(i, j)| {
                (sigma * sigma * a[[j, i]] + weights[i] * a[[i, j]] * weights[j]
                    - sigma * coupling[[i, j]])
                    / gamma(i)
            }),
            b: Matrix::from_shape_fn((kept, m), |(i, j)| {
                (weights[i] * b[[i, j]] + sigma * cu[[i, j]]) / gamma(i)
            }),
            c: Matrix::from_shape_fn((p, kept), |(i, j)| {
                c[[i, j]] * weights[j] + sigma * ub[[i, j]]
            }),
            d: &self.d - &(&u.slice(s![..p, ..m]) * sigma),
        };
        if kept == wanted {
            return Ok((nearest, values));
        }
        // Of its poles, `wanted` are stable; the others belong to the part that Hankel's operator
        // does not see
        let sign = signm(&nearest.a.view()).map_err(failed)?;
        let projector = (Matrix::eye(kept) - sign) * 0.5;
        let (v, _, _) = scirs2_linalg::svd(&projector.view(), false, None).map_err(failed)?;
        let v = v.slice(s![.., ..wanted]).to_owned();
        Ok((nearest.project(&v.t().dot(&projector), &v), values))
    }
}

/// The orthogonal matrix `U` with `b = -c U`, where `b b' = c c'`
fn connecting(c: &Matrix, b: &Matrix) -> SignalResult<Matrix> {
    let q = c.ncols();
    let (w, values, zt) = scirs2_linalg::svd(&c.view(), true, None).map_err(failed)?;
    let first = values.first().copied().unwrap_or(0.0);
    let rank = values.iter().filter(|v| **v > 1e-9 * first).count();
    // the rows of Z'U that b determines
    let mut turned = w.slice(s![.., ..rank]).t().dot(b);
    for (mut row, value) in turned.rows_mut().into_iter().zip(&values) {
        row.mapv_inplace(|x| -x / value);
    }
    // any orthonormal completion
    let (left, _, right) = scirs2_linalg::svd(&turned.view(), true, None).map_err(failed)?;
    let mut rows = Matrix::zeros((q, q));
    rows.slice_mut(s![..rank, ..])
        .assign(&left.dot(&right.slice(s![..rank, ..])));
    rows.slice_mut(s![rank.., ..])
        .assign(&right.slice(s![rank.., ..]));
    Ok(zt.t().dot(&rows))
}
