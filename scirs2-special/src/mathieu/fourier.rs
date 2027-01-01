//! Characteristic values and Fourier coefficients of the Mathieu functions.
//!
//! In the basis `cos(nx)` or `sin(nx)` the Mathieu equation becomes a symmetric
//! tridiagonal eigenvalue problem (DLMF 28.4.5-8).  The `k`-th characteristic
//! value is its `k`-th eigenvalue for every real `q`, because the eigenvalues
//! of one class never cross.

/// Symmetry class of a Mathieu function of order `m`.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(super) enum Kind {
    /// `ce_m`, characteristic value `a_m`
    Even,
    /// `se_m`, characteristic value `b_m`, `m ≥ 1`
    Odd,
}

/// Frequency of the first basis function and index of the order within its class.
fn class(kind: Kind, m: usize) -> (usize, usize) {
    let first = match (kind, m % 2) {
        (_, 1) => 1,
        (Kind::Even, _) => 0,
        (Kind::Odd, _) => 2,
    };
    (first, (m - first) / 2)
}

/// Frequency of the `k`-th basis function.
pub(super) fn frequency(kind: Kind, m: usize, k: usize) -> f64 {
    (class(kind, m).0 + 2 * k) as f64
}

/// Diagonal and off-diagonal of the truncated matrix.
fn matrix(kind: Kind, m: usize, q: f64) -> (Vec<f64>, Vec<f64>) {
    let (first, _) = class(kind, m);
    // Beyond n² = a + 2|q| the coefficients decay faster than exponentially
    let turn = 0.5 * ((m * m) as f64 + 4.0 * q.abs()).sqrt();
    let size = (turn + 3.0 * turn.cbrt()).ceil() as usize + 25;
    let mut diagonal: Vec<f64> = (0..size)
        .map(|k| {
            let n = (first + 2 * k) as f64;
            n * n
        })
        .collect();
    let mut off = vec![q; size - 1];
    match (kind, first) {
        (Kind::Even, 1) => diagonal[0] += q,
        (Kind::Odd, 1) => diagonal[0] -= q,
        // The constant function has norm √2 relative to the other cosines
        (Kind::Even, _) => off[0] = q * std::f64::consts::SQRT_2,
        _ => {}
    }
    (diagonal, off)
}

/// A pivot of zero stands for one below the rounding error.
fn guard(pivot: f64) -> f64 {
    if pivot.abs() < 1e-200 {
        1e-200_f64.copysign(pivot)
    } else {
        pivot
    }
}

fn eigenvalues_below(diagonal: &[f64], off: &[f64], x: f64) -> usize {
    let mut pivot = guard(diagonal[0] - x);
    let mut count = usize::from(pivot < 0.0);
    for (d, e) in diagonal[1..].iter().zip(off) {
        pivot = guard(d - x - e * (e / pivot));
        count += usize::from(pivot < 0.0);
    }
    count
}

fn eigenvalue(diagonal: &[f64], off: &[f64], index: usize) -> f64 {
    let norm = 2.0 * off.iter().fold(0.0, |m: f64, e| m.max(e.abs()));
    // Weyl: an eigenvalue differs from the sorted diagonal entry by at most the norm of the rest
    let mut sorted = diagonal.to_vec();
    sorted.sort_by(f64::total_cmp);
    let center = sorted[index];
    let (mut low, mut high) = (center - norm - 1.0, center + norm + 1.0);
    for _ in 0..200 {
        let middle = 0.5 * (low + high);
        if middle <= low || middle >= high {
            break;
        }
        if eigenvalues_below(diagonal, off, middle) > index {
            high = middle;
        } else {
            low = middle;
        }
    }
    0.5 * (low + high)
}

/// Eigenvector with norm 1 from a twisted factorisation (Dhillon & Parlett, Linear Algebra
/// Appl. 387, 2004), which keeps the relative accuracy of the small components.
fn eigenvector(diagonal: &[f64], off: &[f64], lambda: f64) -> Vec<f64> {
    let n = diagonal.len();
    let mut down = vec![0.0; n];
    let mut up = vec![0.0; n];
    down[0] = guard(diagonal[0] - lambda);
    for k in 1..n {
        down[k] = guard(diagonal[k] - lambda - off[k - 1] * (off[k - 1] / down[k - 1]));
    }
    up[n - 1] = guard(diagonal[n - 1] - lambda);
    for k in (0..n - 1).rev() {
        up[k] = guard(diagonal[k] - lambda - off[k] * (off[k] / up[k + 1]));
    }
    let residual = |k: usize| (down[k] + up[k] - (diagonal[k] - lambda)).abs();
    let twist = (0..n)
        .min_by(|&i, &j| residual(i).total_cmp(&residual(j)))
        .unwrap_or(0);
    let mut v = vec![0.0; n];
    v[twist] = 1.0;
    for k in (0..twist).rev() {
        v[k] = -off[k] * v[k + 1] / down[k];
    }
    for k in twist + 1..n {
        v[k] = -off[k - 1] * v[k - 1] / up[k];
    }
    let norm = v.iter().map(|t| t * t).sum::<f64>().sqrt();
    v.iter().map(|t| t / norm).collect()
}

/// `a_m(q)` or `b_m(q)`.
pub(super) fn characteristic_value(kind: Kind, m: usize, q: f64) -> f64 {
    if !q.is_finite() {
        return f64::NAN;
    }
    if q == 0.0 {
        return (m * m) as f64;
    }
    let (diagonal, off) = matrix(kind, m, q);
    eigenvalue(&diagonal, &off, class(kind, m).1)
}

/// Fourier coefficients with the normalisation of DLMF 28.4.9-12; the `k`-th belongs to
/// [`frequency`]`(kind, m, k)`.
pub(super) fn coefficients(kind: Kind, m: usize, q: f64) -> Vec<f64> {
    let (diagonal, off) = matrix(kind, m, if q.is_finite() { q } else { 0.0 });
    let index = class(kind, m).1;
    if !q.is_finite() {
        return vec![f64::NAN; diagonal.len()];
    }
    let mut v = if q == 0.0 {
        let mut unit = vec![0.0; diagonal.len()];
        unit[index] = 1.0;
        unit
    } else {
        eigenvector(&diagonal, &off, eigenvalue(&diagonal, &off, index))
    };
    if kind == Kind::Even && m.is_multiple_of(2) {
        v[0] /= std::f64::consts::SQRT_2;
    }
    // The functions are continuous in q with ce_m(x, 0) = cos(mx), se_m(x, 0) = sin(mx).
    // Value or slope, whichever is not zero by symmetry, never vanishes at x = 0 and at
    // x = π/2.  For q > 0 the functions are large at π/2, for q < 0 at 0.
    let mark: f64 = v
        .iter()
        .enumerate()
        .map(|(k, c)| {
            let n = frequency(kind, m, k);
            let slope = match (q >= 0.0, kind) {
                (true, Kind::Even) => m % 2 == 1,
                (true, Kind::Odd) => m.is_multiple_of(2),
                (false, Kind::Even) => false,
                (false, Kind::Odd) => true,
            };
            let weight = if slope { n } else { 1.0 };
            let turn = if q >= 0.0 && (k + index) % 2 == 1 {
                -1.0
            } else {
                1.0
            };
            c * weight * turn
        })
        .sum();
    if mark < 0.0 {
        v.iter_mut().for_each(|c| *c = -*c);
    }
    v
}

/// Value and derivative of the Fourier series at `x`.
pub(super) fn evaluate(kind: Kind, m: usize, coefficients: &[f64], x: f64) -> (f64, f64) {
    let (mut value, mut slope) = (0.0, 0.0);
    // From the small terms to the large ones
    for (k, c) in coefficients.iter().enumerate().rev() {
        let n = frequency(kind, m, k);
        let (s, co) = (n * x).sin_cos();
        match kind {
            Kind::Even => {
                value += c * co;
                slope -= c * n * s;
            }
            Kind::Odd => {
                value += c * s;
                slope += c * n * co;
            }
        }
    }
    (value, slope)
}
