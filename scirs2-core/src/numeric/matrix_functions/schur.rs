//! The complex Schur form: Householder reduction and the QR iteration with single shifts.

use super::{check, is_upper, MatrixFunctionError};
use ::ndarray::{Array2, ArrayView2};
use num_complex::Complex64;

type C = Complex64;
const ZERO: C = C::new(0.0, 0.0);
const ONE: C = C::new(1.0, 0.0);

/// Complex Schur form `A = Q T Q*` with a unitary `Q` and an upper triangular `T`, as `(Q, T)`.
///
/// # Errors
///
/// If the matrix is not square or not finite, or if the iteration does not converge.
pub fn complex_schur(
    a: &ArrayView2<Complex64>,
) -> Result<(Array2<Complex64>, Array2<Complex64>), MatrixFunctionError> {
    check(a)?;
    let n = a.nrows();
    let mut q = Array2::from_diag_elem(n, ONE);
    let mut h = a.to_owned();
    if is_upper(&h) {
        return Ok((q, h));
    }
    // A power of two that brings the elements near 1, so that squares do not leave the range
    let size = h
        .iter()
        .fold(0.0_f64, |m, x| m.max(x.re.abs()).max(x.im.abs()));
    let exponent = size.log2().round() as i32;
    let rescale = |m: &mut Array2<C>, e: i32| {
        let half = e / 2;
        let (p, r) = (2.0_f64.powi(half), 2.0_f64.powi(e - half));
        m.mapv_inplace(|x| x * p * r);
    };
    rescale(&mut h, -exponent);
    hessenberg(&mut h, &mut q);
    qr_iteration(&mut h, &mut q)?;
    rescale(&mut h, exponent);
    Ok((q, h))
}

fn hessenberg(h: &mut Array2<C>, q: &mut Array2<C>) {
    let n = h.nrows();
    for k in 0..n.saturating_sub(2) {
        let mut v: Vec<C> = (k + 1..n).map(|i| h[[i, k]]).collect();
        let below: f64 = v[1..].iter().map(|x| x.norm_sqr()).sum();
        if below == 0.0 {
            continue;
        }
        let norm = (below + v[0].norm_sqr()).sqrt();
        let phase = if v[0] == ZERO {
            ONE
        } else {
            v[0] / v[0].norm()
        };
        let alpha = -phase * norm;
        v[0] -= alpha;
        let beta = 2.0 / v.iter().map(|x| x.norm_sqr()).sum::<f64>();
        for j in k..n {
            let dot: C = v
                .iter()
                .enumerate()
                .map(|(i, x)| x.conj() * h[[k + 1 + i, j]])
                .sum();
            for (i, x) in v.iter().enumerate() {
                h[[k + 1 + i, j]] -= *x * dot * beta;
            }
        }
        for m in [&mut *h, &mut *q] {
            for i in 0..n {
                let dot: C = v
                    .iter()
                    .enumerate()
                    .map(|(j, x)| m[[i, k + 1 + j]] * x)
                    .sum();
                for (j, x) in v.iter().enumerate() {
                    m[[i, k + 1 + j]] -= dot * x.conj() * beta;
                }
            }
        }
        h[[k + 1, k]] = alpha;
        for i in k + 2..n {
            h[[i, k]] = ZERO;
        }
    }
}

/// `c` (real) and `s` with `[c, s; -s*, c] (x, y)' = (r, 0)'`
fn rotation(x: C, y: C) -> (f64, C) {
    if y == ZERO {
        return (1.0, ZERO);
    }
    let (nx, ny) = (x.norm(), y.norm());
    if nx == 0.0 {
        return (0.0, y.conj() / ny);
    }
    let r = nx.hypot(ny);
    (nx / r, x / nx * y.conj() / r)
}

/// The eigenvalue of `[[a, b], [c, d]]` that lies nearer to `d`
fn wilkinson_shift(a: C, b: C, c: C, d: C) -> C {
    // relative to the size: rounding can leave blocks of 1e-124, whose products underflow
    let size = [a, b, c, d].iter().map(|x| x.norm()).fold(0.0, f64::max);
    if size == 0.0 {
        return d;
    }
    let half = (a / size - d / size) * 0.5;
    let product = (b / size) * (c / size);
    if product == ZERO {
        return d;
    }
    let root = (half * half + product).sqrt();
    let sum = if (half.conj() * root).re >= 0.0 {
        half + root
    } else {
        half - root
    };
    if sum == ZERO {
        d
    } else {
        d - product / sum * size
    }
}

fn qr_iteration(h: &mut Array2<C>, q: &mut Array2<C>) -> Result<(), MatrixFunctionError> {
    let n = h.nrows();
    let one_norm = |x: C| x.re.abs() + x.im.abs();
    let size = h.iter().map(|x| one_norm(*x)).fold(0.0, f64::max);
    let mut high = n - 1;
    let mut iterations = 0;
    while high > 0 {
        let mut low = high;
        while low > 0 {
            let mut s = one_norm(h[[low - 1, low - 1]]) + one_norm(h[[low, low]]);
            if s == 0.0 {
                s = size;
            }
            // The second bound is for what rounding leaves of a matrix of low rank: numbers that
            // get smaller by 1e-17 from row to row, down to the end of the range.
            let below = one_norm(h[[low, low - 1]]);
            if below <= f64::EPSILON * 0.5 * s || below <= 1e-280 * size {
                h[[low, low - 1]] = ZERO;
                break;
            }
            low -= 1;
        }
        if low == high {
            high -= 1;
            iterations = 0;
            continue;
        }
        iterations += 1;
        if iterations > 300 {
            return Err(MatrixFunctionError::NoConvergence);
        }
        let shift = if iterations % 10 == 0 {
            // breaks cycles
            h[[high, high]] + C::from(0.75 * one_norm(h[[high, high - 1]]))
        } else {
            wilkinson_shift(
                h[[high - 1, high - 1]],
                h[[high - 1, high]],
                h[[high, high - 1]],
                h[[high, high]],
            )
        };
        let (mut x, mut y) = (h[[low, low]] - shift, h[[low + 1, low]]);
        for k in low..high {
            let (c, s) = rotation(x, y);
            for j in k.saturating_sub(1).max(low)..n {
                let (u, v) = (h[[k, j]], h[[k + 1, j]]);
                h[[k, j]] = u * c + s * v;
                h[[k + 1, j]] = v * c - s.conj() * u;
            }
            let last = (k + 2).min(high);
            for (m, rows) in [(&mut *h, last + 1), (&mut *q, n)] {
                for i in 0..rows {
                    let (u, v) = (m[[i, k]], m[[i, k + 1]]);
                    m[[i, k]] = u * c + s.conj() * v;
                    m[[i, k + 1]] = v * c - s * u;
                }
            }
            if k + 1 < high {
                x = h[[k + 1, k]];
                y = h[[k + 2, k]];
            }
        }
        // the rotations leave rounding errors below the subdiagonal
        for i in low + 2..=high {
            h[[i, i - 2]] = ZERO;
        }
    }
    for i in 1..n {
        for j in 0..i {
            h[[i, j]] = ZERO;
        }
    }
    Ok(())
}
