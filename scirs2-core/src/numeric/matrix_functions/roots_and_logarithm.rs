//! Logarithm, square root, real powers and sign: all of them on the complex Schur form.

use super::{
    add_identity, back_substitution, block_derivative, check, complex_schur, is_diagonal, is_lower,
    is_upper, norm1, on_diagonal, solve, to_complex, Element, MatrixFunctionError,
    MatrixFunctionResult,
};
use ::ndarray::{Array2, ArrayView2};
use num_complex::Complex64;
use std::f64::consts::PI;

type C = Complex64;
const ZERO: C = C::new(0.0, 0.0);
const ONE: C = C::new(1.0, 0.0);

/// A function of an upper triangular matrix. The second argument is the level up to which
/// rounding errors can have moved the eigenvalues; it is 0 if they are exact, because the
/// matrix was triangular from the start.
pub(super) type OnTriangle<'a> = &'a dyn Fn(&Array2<C>, f64) -> MatrixFunctionResult<C>;

/// Evaluates a function through the Schur form.
///
/// Triangular matrices are used as they are, and for Hermitian matrices the strictly upper
/// triangle of the Schur form, which contains rounding errors only, is dropped.
pub(super) fn through_schur(
    a: &ArrayView2<C>,
    on_triangle: OnTriangle<'_>,
) -> MatrixFunctionResult<C> {
    check(a)?;
    let transposed = a.t().to_owned();
    if is_upper(&transposed) {
        return Ok(on_triangle(&transposed, 0.0)?.t().to_owned());
    }
    if is_lower(&transposed) {
        return on_triangle(&a.to_owned(), 0.0);
    }
    let hermitian = a
        .indexed_iter()
        .all(|((i, j), x)| j < i || *x == a[[j, i]].conj());
    let (q, mut t) = complex_schur(a)?;
    if hermitian {
        t = Array2::from_diag(&t.diag().mapv(|x| C::from(x.re)));
    }
    let level = 4.0 * t.nrows() as f64 * f64::EPSILON * norm1(&t);
    let f = on_triangle(&t, level)?;
    Ok(q.dot(&f).dot(&q.t().mapv(|x| x.conj())))
}

/// Runs a complex function on a real matrix and returns the real part, after a check that the
/// result is real. `excluded` tells at which eigenvalues the principal function is not real.
pub(super) fn real_result(
    a: &ArrayView2<f64>,
    function: &'static str,
    excluded: &dyn Fn(C, f64) -> bool,
    on_triangle: OnTriangle<'_>,
) -> MatrixFunctionResult<f64> {
    check(a)?;
    let not_real = |z: C| MatrixFunctionError::NoRealResult {
        function,
        re: z.re,
        im: z.im,
    };
    let checked = |t: &Array2<C>, level: f64| {
        if let Some(z) = t.diag().iter().find(|z| excluded(**z, level)) {
            return Err(not_real(*z));
        }
        on_triangle(t, level)
    };
    let x = through_schur(&to_complex(a).view(), &checked)?;
    let (mut re, mut im) = (0.0_f64, 0.0_f64);
    for z in x.iter() {
        re = re.max(z.re.abs());
        im = im.max(z.im.abs());
    }
    // Rounding errors leave a small imaginary part. One that is not small belongs to an
    // eigenvalue whose distance from the negative axis cannot be resolved.
    if im > 1e-3 * re {
        return Err(not_real(C::new(re, im)));
    }
    Ok(x.mapv(|z| z.re))
}

/// Does the eigenvalue lie on the negative real axis, up to rounding errors?
fn on_negative_axis(z: C, level: f64) -> bool {
    z.re < -level && z.im.abs() <= level
}

/// Even exponent `e` such that the elements of `t / 2^e` are not extreme. The functions below
/// divide complex numbers, which squares their moduli and leaves the range of `f64` early.
fn common_exponent(t: &Array2<C>) -> i32 {
    let size = t
        .iter()
        .fold(0.0_f64, |m, z| m.max(z.re.abs()).max(z.im.abs()));
    if size == 0.0 || (1e-60..1e60).contains(&size) {
        0
    } else {
        2 * (size.log2() / 2.0).round() as i32
    }
}

/// `t * 2^e`, in two steps because the factor alone can leave the range
fn times_power_of_two(t: &Array2<C>, e: i32) -> Array2<C> {
    let half = e / 2;
    let (p, q) = (2.0_f64.powi(half), 2.0_f64.powi(e - half));
    t.mapv(|z| z * p * q)
}

/// Is the computed eigenvalue `z` a zero? `limit` is `EPSILON` times the norm. Eigenvalues off
/// the positive axis count as zero up to the larger `level`.
fn counts_as_zero(z: C, limit: f64, level: f64) -> bool {
    let positive = z.re > 0.0 && z.im == 0.0;
    z.norm() <= if positive { limit.min(level) } else { level }
}

/// Square root of an upper triangular matrix; `level` as in [`OnTriangle`]
pub(super) fn sqrt_triangular(t: &Array2<C>, level: f64) -> MatrixFunctionResult<C> {
    let e = common_exponent(t);
    if e != 0 {
        let root = sqrt_triangular(&times_power_of_two(t, -e), level * 2.0_f64.powi(-e))?;
        return Ok(times_power_of_two(&root, e / 2));
    }
    let limit = f64::EPSILON * norm1(t);
    let n = t.nrows();
    let mut r = Array2::from_elem((n, n), ZERO);
    for j in 0..n {
        let d = t[[j, j]];
        r[[j, j]] = if counts_as_zero(d, limit, level) {
            ZERO
        } else {
            d.sqrt()
        };
        for i in (0..j).rev() {
            let mut sum = t[[i, j]];
            for k in i + 1..j {
                sum -= r[[i, k]] * r[[k, j]];
            }
            let denominator = r[[i, i]] + r[[j, j]];
            r[[i, j]] = if denominator != ZERO {
                sum / denominator
            } else if sum.norm() <= level {
                ZERO
            } else {
                return Err(MatrixFunctionError::Undefined {
                    function: "square root",
                    reason: "the eigenvalue 0 is defective",
                });
            };
        }
    }
    Ok(r)
}

/// `a^(1 / 2^s) - 1` without cancellation (A. H. Al-Mohy, *Numer. Algorithms* 59 (2012) 393)
fn root_minus_one(a: C, s: i32) -> C {
    if s == 0 {
        return a - ONE;
    }
    let (mut a, mut left) = (a, s);
    if a.arg().abs() >= PI / 2.0 {
        a = a.sqrt();
        left -= 1;
    }
    let start = a - ONE;
    if left == 0 {
        return start;
    }
    a = a.sqrt();
    let mut product = ONE + a;
    for _ in 1..left {
        a = a.sqrt();
        product *= ONE + a;
    }
    start / product
}

/// `log(b) - log(a)` for `a` and `b` that are not far from each other: twice the inverse
/// hyperbolic tangent of `(b - a) / (b + a)`, and the multiple of `2 pi i` that it lacks.
fn log_difference(a: C, b: C) -> C {
    let z = (b - a) / (b + a);
    // atanh(z) = (log1p(z) - log1p(-z)) / 2, with the accurate form for small arguments
    let twice_atanh = ln_1p(z) - ln_1p(-z);
    let turns = ((b.ln() - a.ln() - twice_atanh).im / (2.0 * PI)).round();
    twice_atanh + C::new(0.0, 2.0 * PI * turns)
}

/// `ln(1 + z)`, accurate for small `z`
fn ln_1p(z: C) -> C {
    // |1 + z|^2 - 1 = 2 re + re^2 + im^2
    let excess = z.re * (2.0 + z.re) + z.im * z.im;
    let re = if excess > -0.5 {
        0.5 * excess.ln_1p()
    } else {
        (ONE + z).norm().ln()
    };
    C::new(re, z.im.atan2(1.0 + z.re))
}

fn far_apart(a: C, b: C) -> bool {
    let (x, y) = (a.norm(), b.norm());
    x < y / 2.0 || y < x / 2.0
}

/// Element `(i, i + 1)` of the power `p` of a triangular matrix with the diagonal elements `a`
/// and `b` there, divided by the element of the matrix (Higham and Lin 2011, section 5).
fn power_difference(a: C, b: C, p: f64) -> C {
    if a == b {
        return (a.ln() * (p - 1.0)).exp() * p;
    }
    if far_apart(a, b) {
        return ((b.ln() * p).exp() - (a.ln() * p).exp()) / (b - a);
    }
    let w = log_difference(a, b) * (0.5 * p);
    let sinh = C::new(w.re.sinh() * w.im.cos(), w.re.cosh() * w.im.sin());
    ((a.ln() + b.ln()) * (0.5 * p)).exp() * sinh * 2.0 / (b - a)
}

/// The same for the logarithm
fn log_quotient(a: C, b: C) -> C {
    if a == b {
        ONE / a
    } else if far_apart(a, b) {
        (b.ln() - a.ln()) / (b - a)
    } else {
        log_difference(a, b) / (b - a)
    }
}

/// Nodes and weights of the Gauss-Legendre rule with `m` points on `[0, 1]`
fn gauss_legendre(m: usize) -> Vec<(f64, f64)> {
    let mf = m as f64;
    (0..m)
        .map(|i| {
            let mut x = (PI * (i as f64 + 0.75) / (mf + 0.5)).cos();
            let mut slope = 1.0;
            for _ in 0..100 {
                let (mut p0, mut p1) = (1.0, x);
                for k in 2..=m {
                    let kf = k as f64;
                    (p0, p1) = (p1, ((2.0 * kf - 1.0) * x * p1 - (kf - 1.0) * p0) / kf);
                }
                slope = mf * (x * p1 - p0) / (x * x - 1.0);
                let step = p1 / slope;
                x -= step;
                if step.abs() < 1e-16 {
                    break;
                }
            }
            (0.5 * (1.0 + x), 1.0 / ((1.0 - x * x) * slope * slope))
        })
        .collect()
}

/// Largest norms for the Padé approximants of degree 1 to 7 to `log(1 + x)` in double
/// precision (Al-Mohy and Higham 2012, table 2.1, rounded down)
const LOG_LIMITS: [f64; 7] = [
    1.58e-5, 2.31e-3, 1.93e-2, 6.20e-2, 1.27e-1, 2.06e-1, 2.87e-1,
];
/// The same for real powers of `1 - x` (Higham and Lin 2011, table 3.1, rounded down)
const POWER_LIMITS: [f64; 7] = [
    1.51e-5, 2.23e-3, 1.88e-2, 6.03e-2, 1.23e-1, 2.00e-1, 2.79e-1,
];

/// Takes square roots of the triangular matrix until a Padé approximant serves it. Returns the
/// degree, the number of roots and `T^(1 / 2^s) - I`, whose diagonal and first superdiagonal
/// are computed from `T` itself.
fn take_roots(
    t: &Array2<C>,
    limits: &[f64; 7],
) -> Result<(usize, i32, Array2<C>), MatrixFunctionError> {
    let n = t.nrows();
    let mut root = t.clone();
    let mut roots = 0;
    let mut diagonal: Vec<C> = t.diag().to_vec();
    while diagonal.iter().any(|z| (z - ONE).norm() > limits[6]) {
        diagonal.iter_mut().for_each(|z| *z = z.sqrt());
        root = sqrt_triangular(&root, 0.0)?;
        roots += 1;
    }
    let mut spare = 0;
    let degree = loop {
        let x = add_identity(root.clone(), -ONE);
        let x2 = x.dot(&x);
        let x3 = x2.dot(&x);
        let size = |y: &Array2<C>, k: f64| norm1(y).powf(1.0 / k);
        let (d2, d3) = (size(&x2, 2.0), size(&x3, 3.0));
        let a2 = d2.max(d3);
        if a2 <= limits[1] {
            break if a2 <= limits[0] { 1 } else { 2 };
        }
        let x4 = x2.dot(&x2);
        let d4 = size(&x4, 4.0);
        let a3 = d3.max(d4);
        if let Some(i) = (2..7).find(|&i| a3 <= limits[i]) {
            if i <= 5 {
                break i + 1;
            }
            if a3 / 2.0 <= limits[4] && spare < 2 {
                spare += 1;
                root = sqrt_triangular(&root, 0.0)?;
                roots += 1;
                continue;
            }
        }
        let d5 = size(&x4.dot(&x), 5.0);
        let bound = a3.min(d4.max(d5));
        if let Some(i) = (5..7).find(|&i| bound <= limits[i]) {
            break i + 1;
        }
        if roots > 1100 || bound.is_nan() {
            return Err(MatrixFunctionError::NoConvergence);
        }
        root = sqrt_triangular(&root, 0.0)?;
        roots += 1;
    };
    let mut x = add_identity(root, -ONE);
    let p = 0.5_f64.powi(roots);
    for i in 0..n {
        x[[i, i]] = root_minus_one(t[[i, i]], roots);
        if i + 1 < n && roots > 0 {
            x[[i, i + 1]] = t[[i, i + 1]] * power_difference(t[[i, i]], t[[i + 1, i + 1]], p);
        }
    }
    Ok((degree, roots, x))
}

/// Refuses eigenvalues that are zero or, if they are computed, cannot be told from zero.
fn refuse_singular(
    t: &Array2<C>,
    level: f64,
    function: &'static str,
) -> Result<(), MatrixFunctionError> {
    let limit = level.min(f64::EPSILON * norm1(t));
    if t.diag().iter().any(|z| z.norm() <= limit) {
        return Err(MatrixFunctionError::Undefined {
            function,
            reason: "the matrix is singular",
        });
    }
    Ok(())
}

/// Logarithm of an upper triangular matrix
pub(super) fn log_triangular(t: &Array2<C>, level: f64) -> MatrixFunctionResult<C> {
    refuse_singular(t, level, "logarithm")?;
    if is_diagonal(t) {
        return Ok(on_diagonal(t, |z| z.ln()));
    }
    let e = common_exponent(t);
    if e != 0 {
        let x = log_triangular(&times_power_of_two(t, -e), level * 2.0_f64.powi(-e))?;
        return Ok(add_identity(
            x,
            C::from(f64::from(e) * std::f64::consts::LN_2),
        ));
    }
    let n = t.nrows();
    let (degree, roots, x) = take_roots(t, &LOG_LIMITS)?;
    let mut sum = Array2::from_elem((n, n), ZERO);
    for (node, weight) in gauss_legendre(degree) {
        let mut term = x.mapv(|z| z * weight);
        back_substitution(&add_identity(x.mapv(|z| z * node), ONE), &mut term);
        sum += &term;
    }
    let factor = 2.0_f64.powi(roots);
    sum.mapv_inplace(|z| z * factor);
    for i in 0..n {
        sum[[i, i]] = t[[i, i]].ln();
        if i + 1 < n {
            sum[[i, i + 1]] = t[[i, i + 1]] * log_quotient(t[[i, i]], t[[i + 1, i + 1]]);
        }
    }
    Ok(sum)
}

/// Logarithm of a matrix near the identity, straight from `A - I`: the Schur form of `A` would
/// lose the digits of a small difference. `None` if the matrix is not near enough.
fn log_near_identity<T: Element>(a: &ArrayView2<T>) -> Option<Array2<T>> {
    let x = add_identity(a.to_owned(), T::zero() - T::one());
    let norm = norm1(&x);
    let degree = LOG_LIMITS.iter().position(|&limit| norm <= limit)? + 1;
    let mut sum = Array2::from_elem(x.raw_dim(), T::zero());
    for (node, weight) in gauss_legendre(degree) {
        let denominator = add_identity(x.mapv(|z| z * T::real(node)), T::one());
        sum = sum + solve(denominator, x.mapv(|z| z * T::real(weight)))?;
    }
    Some(sum)
}

/// Power `p`, `0 < p < 1`, of a nonsingular upper triangular matrix
fn fractional_triangular(t: &Array2<C>, p: f64) -> MatrixFunctionResult<C> {
    let n = t.nrows();
    let (degree, roots, x) = take_roots(t, &POWER_LIMITS)?;
    // (I - Y)^p with Y = -X by its continued fraction, from the bottom
    let y = x.mapv(|z| -z);
    let coefficient = |j: usize| {
        let half = (j / 2) as f64;
        if j == 1 {
            -p
        } else if j % 2 == 0 {
            (p - half) / (2.0 * (2.0 * half - 1.0))
        } else {
            (-p - half) / (2.0 * (2.0 * half + 1.0))
        }
    };
    let mut tail = y.mapv(|z| z * coefficient(2 * degree));
    for j in (1..2 * degree).rev() {
        let mut next = y.mapv(|z| z * coefficient(j));
        back_substitution(&add_identity(tail, ONE), &mut next);
        tail = next;
    }
    let mut f = add_identity(tail, ONE);
    for step in (0..=roots).rev() {
        if step < roots {
            f = f.dot(&f);
        }
        let q = p * 0.5_f64.powi(step);
        for i in 0..n {
            f[[i, i]] = (t[[i, i]].ln() * q).exp();
            if i + 1 < n {
                f[[i, i + 1]] = t[[i, i + 1]] * power_difference(t[[i, i]], t[[i + 1, i + 1]], q);
            }
        }
    }
    Ok(f)
}

/// `a^k` by repeated squaring
fn integer_power(a: &Array2<C>, k: u64) -> Array2<C> {
    let mut result = Array2::from_diag_elem(a.nrows(), ONE);
    let mut base = a.clone();
    let mut k = k;
    while k > 0 {
        if k % 2 == 1 {
            result = result.dot(&base);
        }
        k /= 2;
        if k > 0 {
            base = base.dot(&base);
        }
    }
    result
}

/// Moves the eigenvalues that count as zero to the end of the Schur form by rotations and sets them
/// to zero. Returns the rotations, the new form and the number of eigenvalues that are not zero.
fn zeros_last(t: &Array2<C>, limit: f64, level: f64) -> (Array2<C>, Array2<C>, usize) {
    let n = t.nrows();
    let mut t = t.clone();
    let mut q = Array2::from_diag_elem(n, ONE);
    let mut rank = n;
    for start in (0..n).rev() {
        if !counts_as_zero(t[[start, start]], limit, level) {
            continue;
        }
        for k in start..rank - 1 {
            // exchanges the diagonal elements k and k + 1
            let (x, y) = (t[[k, k + 1]], t[[k + 1, k + 1]] - t[[k, k]]);
            let r = x.norm().hypot(y.norm());
            if r == 0.0 {
                continue;
            }
            let (c, s) = (x / r, y / r);
            for j in k..n {
                let (u, v) = (t[[k, j]], t[[k + 1, j]]);
                t[[k, j]] = c.conj() * u + s.conj() * v;
                t[[k + 1, j]] = c * v - s * u;
            }
            for (m, rows) in [(&mut t, k + 2), (&mut q, n)] {
                for i in 0..rows {
                    let (u, v) = (m[[i, k]], m[[i, k + 1]]);
                    m[[i, k]] = u * c + v * s;
                    m[[i, k + 1]] = v * c.conj() - u * s.conj();
                }
            }
            t[[k + 1, k]] = ZERO;
        }
        rank -= 1;
        t[[rank, rank]] = ZERO;
    }
    (q, t, rank)
}

/// Power `p > 0`, not an integer, of an upper triangular matrix
fn positive_power_triangular(t: &Array2<C>, p: f64, level: f64) -> MatrixFunctionResult<C> {
    use ::ndarray::s;
    let regular = |t: &Array2<C>, p: f64| -> MatrixFunctionResult<C> {
        let whole = p.floor();
        Ok(fractional_triangular(t, p - whole)?.dot(&integer_power(t, whole as u64)))
    };
    let limit = f64::EPSILON * norm1(t);
    if t.diag().iter().all(|z| !counts_as_zero(*z, limit, level)) {
        return regular(t, p);
    }
    // With the zeros last, T = [[R, B], [0, N]] and T^p = [[R^p, R^(p-1) B], [0, 0]] if N = 0
    let n = t.nrows();
    let (q, ordered, rank) = zeros_last(t, limit, level);
    let nilpotent = ordered.slice(s![rank.., rank..]).to_owned();
    if norm1(&nilpotent) > level.max(limit) {
        return Err(MatrixFunctionError::Undefined {
            function: "fractional power",
            reason: "the eigenvalue 0 is defective",
        });
    }
    let mut x = Array2::from_elem((n, n), ZERO);
    if rank > 0 {
        let r = ordered.slice(s![..rank, ..rank]).to_owned();
        let mut b = ordered.slice(s![..rank, rank..]).to_owned();
        let f = regular(&r, p)?;
        back_substitution(&r, &mut b);
        x.slice_mut(s![..rank, rank..]).assign(&f.dot(&b));
        x.slice_mut(s![..rank, ..rank]).assign(&f);
    }
    Ok(q.dot(&x).dot(&q.t().mapv(|z| z.conj())))
}

fn power_triangular(t: &Array2<C>, p: f64, level: f64) -> MatrixFunctionResult<C> {
    if p < 0.0 {
        refuse_singular(t, level, "negative power")?;
    }
    let limit = f64::EPSILON * norm1(t);
    if is_diagonal(t) {
        return Ok(on_diagonal(t, |z| {
            if counts_as_zero(z, limit, level) {
                C::from(0.0)
            } else {
                (z.ln() * p).exp()
            }
        }));
    }
    let e = common_exponent(t);
    if e != 0 {
        let x = power_triangular(&times_power_of_two(t, -e), p, level * 2.0_f64.powi(-e))?;
        let factor = (f64::from(e) * p * 0.5).exp2();
        return Ok(x.mapv(|z| z * factor * factor));
    }
    if p > 0.0 {
        return positive_power_triangular(t, p, level);
    }
    let positive = positive_power_triangular(t, -p, 0.0)?;
    let mut inverse = Array2::from_diag_elem(t.nrows(), ONE);
    back_substitution(&positive, &mut inverse);
    Ok(inverse)
}

/// Sign of an upper triangular matrix
fn sign_triangular(t: &Array2<C>, level: f64) -> MatrixFunctionResult<C> {
    let e = common_exponent(t);
    if e != 0 {
        return sign_triangular(&times_power_of_two(t, -e), level * 2.0_f64.powi(-e));
    }
    let n = t.nrows();
    let mut u = Array2::from_elem((n, n), ZERO);
    for j in 0..n {
        let re = t[[j, j]].re;
        if re.abs() <= level {
            return Err(MatrixFunctionError::Undefined {
                function: "sign",
                reason: "an eigenvalue lies on the imaginary axis",
            });
        }
        u[[j, j]] = C::from(re.signum());
        for i in (0..j).rev() {
            let denominator = u[[i, i]] + u[[j, j]];
            u[[i, j]] = if denominator != ZERO {
                let sum: C = (i + 1..j).map(|k| u[[i, k]] * u[[k, j]]).sum();
                -sum / denominator
            } else {
                let mut sum = t[[i, j]] * (u[[i, i]] - u[[j, j]]);
                for k in i + 1..j {
                    sum += u[[i, k]] * t[[k, j]] - t[[i, k]] * u[[k, j]];
                }
                sum / (t[[i, i]] - t[[j, j]])
            };
        }
    }
    Ok(u)
}

/// Principal logarithm of a real matrix, if it is real.
///
/// # Errors
///
/// [`MatrixFunctionError::NoRealResult`] if the matrix has a negative eigenvalue,
/// [`MatrixFunctionError::Undefined`] if it is singular, and the errors for matrices that are
/// not square or not finite.
pub fn logm(a: &ArrayView2<f64>) -> MatrixFunctionResult<f64> {
    check(a)?;
    if let Some(x) = log_near_identity(a) {
        return Ok(x);
    }
    real_result(a, "logarithm", &on_negative_axis, &log_triangular)
}

/// Principal logarithm of a complex matrix: the imaginary parts of its eigenvalues lie in
/// `(-pi, pi]`.
///
/// # Errors
///
/// If the matrix is singular, not square or not finite.
pub fn logm_complex(a: &ArrayView2<Complex64>) -> MatrixFunctionResult<Complex64> {
    check(a)?;
    if let Some(x) = log_near_identity(a) {
        return Ok(x);
    }
    through_schur(a, &log_triangular)
}

/// Principal logarithm of `a` and its Fréchet derivative in the direction `e`, from the
/// logarithm of the block matrix `[[a, c e], [0, a]]`, where `c` keeps the second block small.
///
/// # Errors
///
/// As [`logm`], and if the two matrices differ in size.
pub fn logm_frechet(
    a: &ArrayView2<f64>,
    e: &ArrayView2<f64>,
) -> Result<(Array2<f64>, Array2<f64>), MatrixFunctionError> {
    block_derivative(a, e, |block| logm(&block.view()))
}

/// Principal square root of a real matrix, if it is real.
///
/// # Errors
///
/// [`MatrixFunctionError::NoRealResult`] if the matrix has a negative eigenvalue,
/// [`MatrixFunctionError::Undefined`] if it has no root at all, and the errors for matrices
/// that are not square or not finite.
pub fn sqrtm(a: &ArrayView2<f64>) -> MatrixFunctionResult<f64> {
    real_result(a, "square root", &on_negative_axis, &sqrt_triangular)
}

/// Principal square root of a complex matrix.
///
/// # Errors
///
/// If the matrix has no root, or is not square or not finite.
pub fn sqrtm_complex(a: &ArrayView2<Complex64>) -> MatrixFunctionResult<Complex64> {
    through_schur(a, &sqrt_triangular)
}

/// Real power of a real matrix; for integers by repeated squaring (of the inverse, if `p` is
/// negative), otherwise the principal power, if it is real.
///
/// # Errors
///
/// [`MatrixFunctionError::NoRealResult`] for a fractional power of a matrix with a negative
/// eigenvalue, [`MatrixFunctionError::Undefined`] for negative powers of singular matrices and
/// for fractional ones with a defective eigenvalue 0, and the errors for matrices that are not
/// square or not finite.
pub fn powm(a: &ArrayView2<f64>, p: f64) -> MatrixFunctionResult<f64> {
    check(a)?;
    if !p.is_finite() {
        return Err(MatrixFunctionError::NotFinite);
    }
    if p == p.round() && p.abs() < 2.0_f64.powi(53) {
        let base = if p < 0.0 {
            solve(a.to_owned(), Array2::eye(a.nrows())).ok_or(MatrixFunctionError::Undefined {
                function: "negative power",
                reason: "the matrix is singular",
            })?
        } else {
            a.to_owned()
        };
        let mut result = Array2::<f64>::eye(a.nrows());
        let (mut base, mut k) = (base, p.abs() as u64);
        while k > 0 {
            if k % 2 == 1 {
                result = result.dot(&base);
            }
            k /= 2;
            if k > 0 {
                base = base.dot(&base);
            }
        }
        return Ok(result);
    }
    real_result(a, "fractional power", &on_negative_axis, &|t, level| {
        power_triangular(t, p, level)
    })
}

/// Principal real power of a complex matrix, see [`powm`].
///
/// # Errors
///
/// As [`powm`], except that the result need not be real.
pub fn powm_complex(a: &ArrayView2<Complex64>, p: f64) -> MatrixFunctionResult<Complex64> {
    check(a)?;
    if !p.is_finite() {
        return Err(MatrixFunctionError::NotFinite);
    }
    if p == p.round() && (0.0..2.0_f64.powi(53)).contains(&p) {
        return Ok(integer_power(&a.to_owned(), p as u64));
    }
    through_schur(a, &|t, level| power_triangular(t, p, level))
}

/// Sign of a real matrix: the function that is 1 at eigenvalues with a positive real part and
/// -1 at those with a negative one.
///
/// # Errors
///
/// [`MatrixFunctionError::Undefined`] if an eigenvalue lies on the imaginary axis, and the
/// errors for matrices that are not square or not finite.
pub fn signm(a: &ArrayView2<f64>) -> MatrixFunctionResult<f64> {
    real_result(a, "sign", &|_, _| false, &sign_triangular)
}

/// Sign of a complex matrix, see [`signm`].
///
/// # Errors
///
/// As [`signm`].
pub fn signm_complex(a: &ArrayView2<Complex64>) -> MatrixFunctionResult<Complex64> {
    through_schur(a, &sign_triangular)
}
