//! `‖A⁻¹‖₁` from a factorization: the one routine behind every condition number of this crate
//!
//! The 1-norm of an inverse is the largest 1-norm of its columns, `max_j ‖A⁻¹ e_j‖₁`.  With a
//! factorization of `A` one column costs `O(n²)`, all of them `O(n³)` — a few times the cost of
//! the factorization itself.
//!
//! * **Up to [`EXACT_DIMENSION_LIMIT`] unknowns every column is computed**, so the value is
//!   the norm itself (of the inverse the factors represent, to the rounding of the solves).
//!   These are the systems where a few badly placed points decide everything.  The price is
//!   `n` solves, `2 n³` operations: about six times a Cholesky factorization and three times
//!   an LU factorization.  The search of the next item typically spends 21 to 25 solves, so
//!   the exact path is the cheaper one below about 22 unknowns and costs 5.8 times as many
//!   solves at 128 (about 2 million multiply-adds per norm).  A caller that solves very many
//!   systems close to the limit pays for it: a local-kriging query with 128 neighbours was
//!   measured at 3.4 times the cost of one with 129.
//! * **Above that, a lower bound is searched** by looking at a handful of columns chosen so
//!   that the largest one is likely among them:
//!
//!   * **Hager's iteration** (the algorithm of LAPACK's `xLACON`): `f(x) = ‖A⁻¹ x‖₁` is convex,
//!     so its maximum over the unit 1-ball is attained at a vertex `±e_j`.  From a point `x`,
//!     one solve gives `y = A⁻¹ x`, a second one the subgradient `z = A⁻ᵀ sign(y)`, and the
//!     vertex to try next is the unit vector of the largest `|z_j|`.  The iteration stops at a
//!     point that satisfies the local optimality condition `‖z‖∞ ≤ zᵀx`, after five steps at
//!     most.
//!   * **Several starting points.**  A single start can stop at a poor local maximum, and the
//!     classical start, the uniform vector `(1/n, …, 1/n)`, does so systematically for the
//!     matrices of this crate: when two data points nearly coincide, the inverse of a kernel
//!     matrix is dominated by `c (e_i − e_j)(e_i − e_j)ᵀ`, and the uniform vector is exactly
//!     orthogonal to `e_i − e_j` — the iteration never sees the direction that makes the
//!     matrix ill-conditioned (measured: an estimate of 0.14 of the true norm for 15 points,
//!     and the fraction falls like `1/n`).  The iteration is therefore started from
//!     1. the uniform vector,
//!     2. Higham's graded alternating vector `b_i = (−1)^i (1 + i/(n−1))`, scaled to unit
//!        1-norm, which is orthogonal to no difference `e_i − e_j`,
//!     3. for every row index the caller names (the factorizations name the row of their
//!        smallest pivot, which is where a nearly dependent column shows), the unit vector of
//!        the largest entry of that row of `A⁻¹`, and
//!     4. the vector that three steps of the power iteration `v ← A⁻ᵀ A⁻¹ v` (normalised
//!        after every solve) produce from the graded vector: a rough approximation of the
//!        dominant right singular vector of `A⁻¹`.  Hager's subgradient only sees a larger
//!        column whose sign pattern resembles the column it stands on; the singular vector
//!        does not depend on sign patterns.  In the limit of many power steps this start
//!        alone would give `‖A⁻¹ v‖₁ / ‖v‖₁ ≥ ‖A⁻¹‖₂ / √n ≥ ‖A⁻¹‖₁ / n` (`≥ ‖A⁻¹‖₁ / √n` for
//!        a symmetric matrix); three steps are not that limit, and nothing is guaranteed.
//!
//!     The largest value found is returned.
//!
//! Every value looked at is `‖A⁻¹ x‖₁` for some `x` of unit 1-norm, so the result is always a
//! **lower bound** of `‖A⁻¹‖₁` (of the inverse the factorization represents) — never above it
//! by more than the rounding of the solves — and above the limit it is **not a guaranteed
//! fraction** of the norm: no `O(n²)` method is.  What was measured:
//!
//! * on the families of the unit tests below (kernel matrices with a nearly coincident pair
//!   up to 151 points, Hilbert and Kahan matrices, Gaussian lattices; condition numbers from 1
//!   to 1e15) the search finds between 0.99 and 1.0 of the exact norm;
//! * a search for bad cases (point sets of kernel systems, and entries of general matrices,
//!   moved by hill climbing so as to minimise the ratio) drove starts 1–3 alone down to 0.011
//!   of the exact norm on systems of 14 and 24 points — which is why small systems are
//!   computed exactly and start 4 was added.  On those matrices the four starts find at least
//!   0.82 of the norm, and the same hill climb run against the four starts ended at 0.21 (a
//!   squared-exponential kernel system of 6 points).  `tests/condition_search_reference.rs`
//!   keeps 47 of those matrices, with their norms computed to 60 digits;
//! * matrices *constructed* against the search at the sizes where it is used (an inverse of
//!   the form `c I + σ e_k vᵀ + β s tᵀ + b e_jᵀ`: one heavy column whose signs no visited
//!   column resembles) bring it lower, all four starts ending at the same local maximum:
//!   0.044 (130 unknowns) to 0.012 (500) for nonsymmetric matrices, 0.11 to 0.05 for
//!   symmetric indefinite ones and 0.21 to 0.07 for symmetric positive definite ones, at
//!   condition numbers between 1e2 and 1e6.  With such a matrix the refusal rule `κ > 1/ε`
//!   accepted a nonsymmetric system of 130 unknowns at 19/ε; no symmetric system beyond `1/ε`
//!   was found accepted.  Where that matters, [`inverse_one_norm_exact`] is the answer.
//!
//! A solve that returns a non-finite vector (a zero pivot) makes the result `+∞`: such a
//! factorization represents no inverse.  The scale of the matrix has no influence on any
//! decision: [`one_norm_condition`] forms the condition number without forming `‖A⁻¹‖₁` at
//! the scale of the data, and [`one_norm_condition_scaled`] without forming `‖A‖₁` there
//! either (a matrix of entries near the largest number of the type has a 1-norm beyond it).

use scirs2_core::numeric::Float;

use crate::error::{InterpolateError, InterpolateResult};

/// Largest number of steps (a solve and a transposed solve each) spent on one starting vector.
const MAX_STEPS: usize = 5;

/// Steps of the power iteration `v ← A⁻ᵀ A⁻¹ v` behind the fourth starting vector.
const POWER_STEPS: usize = 3;

/// Systems with at most this many unknowns get the exact norm (all `n` columns of the
/// inverse) from [`inverse_one_norm_estimate`]; larger ones the lower bound of
/// [`inverse_one_norm_lower_bound`].
pub const EXACT_DIMENSION_LIMIT: usize = 128;

/// The 1-norm condition number `‖A‖₁ ‖A⁻¹‖₁` of an `n × n` matrix given by its 1-norm and its
/// solves: exact up to [`EXACT_DIMENSION_LIMIT`] unknowns, a lower bound above (see
/// [`inverse_one_norm_estimate`], whose arguments these are).
///
/// The product is formed for the matrix scaled by a power of two to a 1-norm in `[1, 2)`
/// (see [`one_norm_condition_scaled`]), so neither `‖A⁻¹‖₁` nor an intermediate vector over-
/// or underflows because of the unit the data are in: `2^k A` has the condition number of
/// `A`, bit for bit, as long as the entries of the matrix are normal numbers.
///
/// A matrix of 1-norm zero has no inverse: `+∞`.  A 1-norm that is NaN or infinite is
/// returned as it is — a caller whose matrix has finite entries but a 1-norm beyond the range
/// of the type (entries within a factor `n` of the largest number) passes the norm as a
/// [`ScaledNorm`] to [`one_norm_condition_scaled`] instead.
///
/// # Errors
///
/// Only the errors of the two closures, and a failed conversion of `n` to the scalar type.
pub fn one_norm_condition<F, S, T>(
    n: usize,
    norm1: F,
    solve: S,
    solve_transposed: T,
    seed_rows: &[usize],
) -> InterpolateResult<F>
where
    F: Float,
    S: FnMut(&[F]) -> InterpolateResult<Vec<F>>,
    T: FnMut(&[F]) -> InterpolateResult<Vec<F>>,
{
    one_norm_condition_scaled(
        n,
        ScaledNorm::from_value(norm1),
        solve,
        solve_transposed,
        seed_rows,
    )
}

/// A 1-norm written as `mantissa · unit` with `unit` a power of two, so that the norm of a
/// matrix of finite entries is representable whatever their size: for entries near the
/// largest number of the type the column sums themselves overflow.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ScaledNorm<F> {
    /// The norm in units of `unit`: in `[1, 2n)` for a matrix of `n` rows scaled by
    /// [`of_matrix`](Self::of_matrix), NaN or `+∞` when an entry is not finite, 0 for the
    /// zero matrix.
    pub mantissa: F,
    /// A power of two (1 when the norm is zero or not finite).
    pub unit: F,
}

impl<F: Float> ScaledNorm<F> {
    /// The 1-norm (largest absolute column sum) of the `rows × columns` matrix with the
    /// entries `entry(i, j)`, in units of the largest power of two that does not exceed its
    /// largest absolute entry.  The scaling is exact (also for subnormal entries), so the
    /// mantissa of `2^k A` is that of `A`.
    pub fn of_matrix(rows: usize, columns: usize, entry: impl Fn(usize, usize) -> F) -> Self {
        let mut largest = F::zero();
        for j in 0..columns {
            for i in 0..rows {
                let v = entry(i, j).abs();
                if v.is_nan() {
                    return Self {
                        mantissa: v,
                        unit: F::one(),
                    };
                }
                largest = largest.max(v);
            }
        }
        if largest.is_infinite() {
            return Self {
                mantissa: largest,
                unit: F::one(),
            };
        }
        if largest <= F::zero() {
            return Self {
                mantissa: F::zero(),
                unit: F::one(),
            };
        }
        let unit = power_of_two_at_most(largest);
        let mut mantissa = F::zero();
        for j in 0..columns {
            let mut sum = F::zero();
            for i in 0..rows {
                sum = sum + entry(i, j).abs() / unit;
            }
            mantissa = mantissa.max(sum);
        }
        Self { mantissa, unit }
    }

    /// A norm that is known as a number: `norm1 = mantissa · unit` with the mantissa in
    /// `[1, 2)` (a norm that is zero, NaN or infinite is kept as the mantissa).
    pub fn from_value(norm1: F) -> Self {
        if norm1.is_finite() && norm1 > F::zero() {
            let unit = power_of_two_at_most(norm1);
            Self {
                mantissa: norm1 / unit,
                unit,
            }
        } else {
            Self {
                mantissa: norm1,
                unit: F::one(),
            }
        }
    }

    /// The norm as a number: `+∞` when it exceeds the range of the type.
    pub fn value(&self) -> F {
        self.mantissa * self.unit
    }
}

/// [`one_norm_condition`] for a 1-norm given as a [`ScaledNorm`]: the condition number is
/// `mantissa · ‖(A / unit)⁻¹‖₁`, and `(A / unit)⁻¹ x = 2^b A⁻¹ (2^a x)` with `2^a 2^b = unit`
/// and `a` half the exponent of `unit`.  The right-hand side of every solve is therefore of
/// the size `sqrt(unit)` and its solution of the size `1 / sqrt(unit)` times the condition
/// number: both are hundreds of binades away from the ends of the range for every matrix of
/// finite entries, from subnormal ones (where `A⁻¹` is not representable) to entries next to
/// the largest number of the type (where `‖A‖₁` is not).
///
/// # Errors
///
/// Only the errors of the two closures, and a failed conversion of `n` to the scalar type.
pub fn one_norm_condition_scaled<F, S, T>(
    n: usize,
    norm: ScaledNorm<F>,
    mut solve: S,
    mut solve_transposed: T,
    seed_rows: &[usize],
) -> InterpolateResult<F>
where
    F: Float,
    S: FnMut(&[F]) -> InterpolateResult<Vec<F>>,
    T: FnMut(&[F]) -> InterpolateResult<Vec<F>>,
{
    if n == 0 {
        return Ok(F::zero());
    }
    if norm.mantissa.is_nan() || norm.mantissa.is_infinite() {
        return Ok(norm.mantissa.abs());
    }
    if norm.mantissa <= F::zero() {
        return Ok(F::infinity());
    }
    // unit = 2^k: the right-hand sides are multiplied by 2^floor(k / 2), the solutions by the
    // rest (the square root of an even power of two is exact; of an odd one it lies between
    // two powers, and the lower one is taken)
    let into = power_of_two_at_most(norm.unit.sqrt());
    let back = norm.unit / into;
    let scaled = |x: &[F], by: F| -> Vec<F> { x.iter().map(|&v| v * by).collect() };
    let inverse_norm = inverse_one_norm_estimate(
        n,
        |x: &[F]| solve(&scaled(x, into)).map(|z| scaled(&z, back)),
        |x: &[F]| solve_transposed(&scaled(x, into)).map(|z| scaled(&z, back)),
        seed_rows,
    )?;
    Ok(norm.mantissa * inverse_norm)
}

/// The largest power of two that does not exceed the positive finite `x` (exact; for a
/// subnormal `x` a subnormal power).
pub(crate) fn power_of_two_at_most<F: Float>(x: F) -> F {
    let two = F::one() + F::one();
    let mut p = F::one();
    while p > x {
        let half = p / two;
        // below the smallest subnormal there is nothing: `x` is positive, so this ends
        if half <= F::zero() {
            break;
        }
        p = half;
    }
    loop {
        let double = p * two;
        if double.is_finite() && double <= x {
            p = double;
        } else {
            break;
        }
    }
    p
}

/// `‖A⁻¹‖₁` for an `n × n` matrix given by its solves: exact up to
/// [`EXACT_DIMENSION_LIMIT`] unknowns, a lower bound above.
///
/// * `solve` — `x ↦ A⁻¹ x`
/// * `solve_transposed` — `x ↦ A⁻ᵀ x` (the same closure for a symmetric matrix)
/// * `seed_rows` — indices of rows of `A⁻¹` that are expected to be large (typically the index
///   of the smallest pivot of the factorization); indices `≥ n` are ignored, and the slice may
///   be empty.  Only the lower-bound search uses them.
///
/// See the [module documentation](self) for the algorithm and for what the value means.
/// The exact path performs `n` solves, the search at most
/// `(3 + seed_rows.len()) · 2 · 5 + seed_rows.len() + 2 · 3`.
///
/// The value is at the scale of the data: for a matrix of tiny entries it can exceed the
/// floating-point range (`+∞`) although the condition number is moderate.  A condition
/// number is formed with [`one_norm_condition`], which has no such limit.
///
/// # Errors
///
/// Only the errors of the two closures, and a failed conversion of `n` to the scalar type.
pub fn inverse_one_norm_estimate<F, S, T>(
    n: usize,
    mut solve: S,
    solve_transposed: T,
    seed_rows: &[usize],
) -> InterpolateResult<F>
where
    F: Float,
    S: FnMut(&[F]) -> InterpolateResult<Vec<F>>,
    T: FnMut(&[F]) -> InterpolateResult<Vec<F>>,
{
    if n <= EXACT_DIMENSION_LIMIT {
        inverse_one_norm_exact(n, &mut solve)
    } else {
        inverse_one_norm_lower_bound(n, solve, solve_transposed, seed_rows)
    }
}

/// `‖A⁻¹‖₁ = max_j ‖A⁻¹ e_j‖₁` from `n` solves (`+∞` when a solve returns a non-finite
/// vector).  The value is that of the inverse the solves represent: it carries their rounding
/// error, a relative `O(κ ε)`.
///
/// # Errors
///
/// Only the errors of the closure.
pub fn inverse_one_norm_exact<F, S>(n: usize, mut solve: S) -> InterpolateResult<F>
where
    F: Float,
    S: FnMut(&[F]) -> InterpolateResult<Vec<F>>,
{
    let mut best = F::zero();
    for j in 0..n {
        let column = solve(&unit(n, j))?;
        let sum = column.iter().fold(F::zero(), |sum, &v| sum + v.abs());
        if !sum.is_finite() {
            return Ok(F::infinity());
        }
        best = larger(best, sum);
    }
    Ok(best)
}

/// Lower bound of `‖A⁻¹‖₁` from a few dozen solves, for any `n` (the search described in the
/// [module documentation](self); arguments as for [`inverse_one_norm_estimate`]).
///
/// # Errors
///
/// Only the errors of the two closures, and a failed conversion of `n` to the scalar type.
pub fn inverse_one_norm_lower_bound<F, S, T>(
    n: usize,
    mut solve: S,
    mut solve_transposed: T,
    seed_rows: &[usize],
) -> InterpolateResult<F>
where
    F: Float,
    S: FnMut(&[F]) -> InterpolateResult<Vec<F>>,
    T: FnMut(&[F]) -> InterpolateResult<Vec<F>>,
{
    if n == 0 {
        return Ok(F::zero());
    }
    let float_of = |value: usize| {
        F::from(value).ok_or_else(|| {
            InterpolateError::ComputationError(
                "matrix dimension is not representable in the floating-point type".to_string(),
            )
        })
    };
    let count = float_of(n)?;

    // 1. the uniform vector
    let uniform = vec![F::one() / count; n];
    let mut best = climb(uniform, &mut solve, &mut solve_transposed)?;

    if n > 1 {
        // 2. Higham's graded alternating vector, scaled to unit 1-norm
        let span = float_of(n - 1)?;
        let mut graded = Vec::with_capacity(n);
        for i in 0..n {
            let magnitude = F::one() + float_of(i)? / span;
            graded.push(if i % 2 == 0 { magnitude } else { -magnitude });
        }
        if unit_one_norm(&mut graded) != Normalised::Done {
            return Ok(F::infinity());
        }
        best = larger(
            best,
            climb(graded.clone(), &mut solve, &mut solve_transposed)?,
        );

        // 4. (computed here, from the graded vector) towards the dominant right singular
        // vector.  Every solve is followed by a normalisation: without it the entries are of
        // the order `‖A⁻¹‖²` and leave the floating-point range for a matrix in small or
        // large units.
        let mut direction = Some(graded);
        'power: for _ in 0..POWER_STEPS {
            let Some(current) = direction.take() else {
                break;
            };
            let mut image = solve(&current)?;
            match unit_one_norm(&mut image) {
                Normalised::Done => {}
                Normalised::Zero => break 'power,
                Normalised::NotFinite => return Ok(F::infinity()),
            }
            let mut next = solve_transposed(&image)?;
            match unit_one_norm(&mut next) {
                Normalised::Done => direction = Some(next),
                Normalised::Zero => break 'power,
                Normalised::NotFinite => return Ok(F::infinity()),
            }
        }
        if let Some(start) = direction {
            best = larger(best, climb(start, &mut solve, &mut solve_transposed)?);
        }
    }

    // 3. the largest entry of every row the factorization points at
    let mut tried: Vec<usize> = Vec::with_capacity(seed_rows.len());
    for &row in seed_rows {
        if row >= n {
            continue;
        }
        let entries = solve_transposed(&unit(n, row))?;
        let (column, largest) = arg_max_abs(&entries);
        if !largest.is_finite() {
            return Ok(F::infinity());
        }
        if tried.contains(&column) {
            continue;
        }
        tried.push(column);
        best = larger(
            best,
            climb(unit(n, column), &mut solve, &mut solve_transposed)?,
        );
    }
    Ok(best)
}

/// Outcome of [`unit_one_norm`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Normalised {
    /// the vector now has unit 1-norm
    Done,
    /// the vector is zero (an underflow): it cannot be normalised and is left as it is
    Zero,
    /// the vector has a NaN or infinite entry, or its 1-norm overflows
    NotFinite,
}

/// Divide `v` by its 1-norm.
fn unit_one_norm<F: Float>(v: &mut [F]) -> Normalised {
    let norm = v.iter().fold(F::zero(), |sum, &x| sum + x.abs());
    if !norm.is_finite() {
        return Normalised::NotFinite;
    }
    if norm <= F::zero() {
        return Normalised::Zero;
    }
    for x in v.iter_mut() {
        *x = *x / norm;
    }
    Normalised::Done
}

/// Hager's iteration from `start` (unit 1-norm): the largest `‖A⁻¹ x‖₁` over the points
/// visited, `+∞` when a solve returns a non-finite vector.
fn climb<F, S, T>(start: Vec<F>, solve: &mut S, solve_transposed: &mut T) -> InterpolateResult<F>
where
    F: Float,
    S: FnMut(&[F]) -> InterpolateResult<Vec<F>>,
    T: FnMut(&[F]) -> InterpolateResult<Vec<F>>,
{
    let n = start.len();
    // 2^-k with 2^k >= n: the sign vector is scaled by it, so that `A⁻ᵀ sign(y)` (entries up
    // to `‖A⁻¹‖₁` times the number of rows) stays representable whenever `‖A⁻¹‖₁` is.  A power
    // of two leaves every comparison below exactly as it would be without the scaling.
    let two = F::one() + F::one();
    let mut sign_scale = F::one();
    let mut covered = 1usize;
    while covered < n {
        covered = covered.saturating_mul(2);
        sign_scale = sign_scale / two;
    }
    let mut x = start;
    let mut best = F::zero();
    let mut vertex: Option<usize> = None;
    for _ in 0..MAX_STEPS {
        let y = solve(&x)?;
        let reached = y.iter().fold(F::zero(), |sum, &v| sum + v.abs());
        if !reached.is_finite() {
            return Ok(F::infinity());
        }
        if reached <= best {
            break;
        }
        best = reached;
        let signs: Vec<F> = y
            .iter()
            .map(|&v| {
                if v < F::zero() {
                    -sign_scale
                } else {
                    sign_scale
                }
            })
            .collect();
        let z = solve_transposed(&signs)?;
        let (index, largest) = arg_max_abs(&z);
        if !largest.is_finite() {
            return Ok(F::infinity());
        }
        let z_dot_x = z
            .iter()
            .zip(x.iter())
            .fold(F::zero(), |sum, (&a, &b)| sum + a * b);
        // local optimality (Hager), or the vertex the iteration is standing on
        if largest <= z_dot_x || vertex == Some(index) {
            break;
        }
        x = unit(n, index);
        vertex = Some(index);
    }
    Ok(best)
}

/// `e_index` of length `n`.
fn unit<F: Float>(n: usize, index: usize) -> Vec<F> {
    let mut e = vec![F::zero(); n];
    e[index] = F::one();
    e
}

/// Index and magnitude of the entry of largest magnitude; a NaN or infinite entry wins, so the
/// caller sees it.
fn arg_max_abs<F: Float>(values: &[F]) -> (usize, F) {
    let mut best = (0, F::zero());
    for (i, &v) in values.iter().enumerate() {
        let magnitude = v.abs();
        if !magnitude.is_finite() {
            return (i, magnitude);
        }
        if magnitude > best.1 {
            best = (i, magnitude);
        }
    }
    best
}

/// The larger of two estimates; `+∞` dominates.
fn larger<F: Float>(a: F, b: F) -> F {
    if b > a {
        b
    } else {
        a
    }
}

/// Index of the entry of smallest magnitude of `pivots` (`None` for an empty sequence): the
/// row a factorization names as seed.
pub fn smallest_pivot_index<F: Float>(pivots: impl Iterator<Item = F>) -> Option<usize> {
    let mut best: Option<(usize, F)> = None;
    for (i, pivot) in pivots.enumerate() {
        let magnitude = pivot.abs();
        // a NaN pivot is "smallest": the factorization is broken there
        if magnitude.is_nan() {
            return Some(i);
        }
        match best {
            Some((_, smallest)) if magnitude >= smallest => {}
            _ => best = Some((i, magnitude)),
        }
    }
    best.map(|(i, _)| i)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// LU factorization with partial pivoting of a dense matrix, for the tests only: factored
    /// once, then `O(n²)` per solve with the matrix or with its transpose.
    struct TestLu {
        /// `L` (unit diagonal, below) and `U` (on and above the diagonal) of `P A`
        factors: Vec<Vec<f64>>,
        /// row `permutation[i]` of `A` is row `i` of `P A`
        permutation: Vec<usize>,
    }

    impl TestLu {
        fn new(a: &[Vec<f64>]) -> Self {
            let n = a.len();
            let mut m: Vec<Vec<f64>> = a.to_vec();
            let mut permutation: Vec<usize> = (0..n).collect();
            for k in 0..n {
                let pivot = (k..n)
                    .max_by(|&i, &j| m[i][k].abs().total_cmp(&m[j][k].abs()))
                    .unwrap_or(k);
                m.swap(k, pivot);
                permutation.swap(k, pivot);
                let (upper, lower) = m.split_at_mut(k + 1);
                let pivot_row = &upper[k];
                for row in lower.iter_mut() {
                    let factor = row[k] / pivot_row[k];
                    row[k] = factor;
                    for j in k + 1..n {
                        row[j] -= factor * pivot_row[j];
                    }
                }
            }
            Self {
                factors: m,
                permutation,
            }
        }

        /// `A x = b`: `L U x = P b`.
        fn solve(&self, b: &[f64]) -> Vec<f64> {
            let n = b.len();
            let lu = &self.factors;
            let mut x: Vec<f64> = self.permutation.iter().map(|&row| b[row]).collect();
            for i in 0..n {
                let sum: f64 = (0..i).map(|j| lu[i][j] * x[j]).sum();
                x[i] -= sum;
            }
            for i in (0..n).rev() {
                let sum: f64 = (i + 1..n).map(|j| lu[i][j] * x[j]).sum();
                x[i] = (x[i] - sum) / lu[i][i];
            }
            x
        }

        /// `Aᵀ x = b`: `Uᵀ Lᵀ P x = b`.
        fn solve_transposed(&self, b: &[f64]) -> Vec<f64> {
            let n = b.len();
            let lu = &self.factors;
            let mut z = b.to_vec();
            for i in 0..n {
                let sum: f64 = (0..i).map(|j| lu[j][i] * z[j]).sum();
                z[i] = (z[i] - sum) / lu[i][i];
            }
            for i in (0..n).rev() {
                let sum: f64 = (i + 1..n).map(|j| lu[j][i] * z[j]).sum();
                z[i] -= sum;
            }
            let mut x = vec![0.0; n];
            for (i, &row) in self.permutation.iter().enumerate() {
                x[row] = z[i];
            }
            x
        }

        /// The largest column sum of `A⁻¹`, from all `n` columns.
        fn inverse_one_norm(&self) -> f64 {
            let n = self.factors.len();
            (0..n)
                .map(|j| {
                    self.solve(&unit::<f64>(n, j))
                        .iter()
                        .map(|v| v.abs())
                        .sum::<f64>()
                })
                .fold(0.0, f64::max)
        }
    }

    fn transpose(a: &[Vec<f64>]) -> Vec<Vec<f64>> {
        let n = a.len();
        (0..n).map(|j| (0..n).map(|i| a[i][j]).collect()).collect()
    }

    fn exact_inverse_one_norm(a: &[Vec<f64>]) -> f64 {
        TestLu::new(a).inverse_one_norm()
    }

    /// The lower-bound search (the path of systems above [`EXACT_DIMENSION_LIMIT`]), which the
    /// tests below exercise at every size.
    fn estimate(a: &[Vec<f64>], seeds: &[usize]) -> f64 {
        let lu = TestLu::new(a);
        inverse_one_norm_lower_bound(
            a.len(),
            |x: &[f64]| Ok(lu.solve(x)),
            |x: &[f64]| Ok(lu.solve_transposed(x)),
            seeds,
        )
        .expect("the closures do not fail")
    }

    /// The transposed solve of the test factorization against a factorization of the
    /// transposed matrix (the helper everything below leans on).
    #[test]
    fn the_test_factorization_solves_with_the_matrix_and_with_its_transpose() {
        let n = 9;
        // a nonsymmetric matrix that needs row exchanges
        let a: Vec<Vec<f64>> = (0..n)
            .map(|i| {
                (0..n)
                    .map(|j| ((i * 7 + j * 3) % 11) as f64 - 4.5 + if i == j { 0.25 } else { 0.0 })
                    .collect()
            })
            .collect();
        let b: Vec<f64> = (0..n).map(|i| 1.0 + i as f64 * 0.5).collect();
        let lu = TestLu::new(&a);
        let x = lu.solve(&b);
        let y = lu.solve_transposed(&b);
        let via_transpose = TestLu::new(&transpose(&a)).solve(&b);
        for i in 0..n {
            let residual: f64 = (0..n).map(|j| a[i][j] * x[j]).sum::<f64>() - b[i];
            assert!(residual.abs() < 1e-11, "row {i}: residual {residual:e}");
            let residual: f64 = (0..n).map(|j| a[j][i] * y[j]).sum::<f64>() - b[i];
            assert!(residual.abs() < 1e-11, "column {i}: residual {residual:e}");
            assert!(
                (y[i] - via_transpose[i]).abs() < 1e-11,
                "component {i}: {} against {}",
                y[i],
                via_transpose[i]
            );
        }
    }

    /// Up to the limit every column is looked at (`n` solves, no transposed solve, the exact
    /// largest column); one unknown more and the search takes over (a bounded number of
    /// solves, far below `n`).
    #[test]
    fn small_systems_are_exact_and_large_ones_are_searched() {
        use std::cell::Cell;
        // A = I + c (e_0 − e_1)(e_0 − e_1)ᵀ inverted, as in the test below
        let matrix = |n: usize| -> Vec<Vec<f64>> {
            let shrink = 1.0e6 / (1.0 + 2.0e6);
            let mut a: Vec<Vec<f64>> = (0..n).map(|k| unit::<f64>(n, k)).collect();
            a[0][0] -= shrink;
            a[1][1] -= shrink;
            a[0][1] += shrink;
            a[1][0] += shrink;
            a
        };
        for (n, exact_path) in [
            (1usize, true),
            (2, true),
            (17, true),
            (EXACT_DIMENSION_LIMIT, true),
            (EXACT_DIMENSION_LIMIT + 1, false),
        ] {
            let a = if n == 1 { vec![vec![0.25]] } else { matrix(n) };
            let lu = TestLu::new(&a);
            let (solves, transposed) = (Cell::new(0usize), Cell::new(0usize));
            let found: f64 = inverse_one_norm_estimate(
                n,
                |x: &[f64]| {
                    solves.set(solves.get() + 1);
                    Ok(lu.solve(x))
                },
                |x: &[f64]| {
                    transposed.set(transposed.get() + 1);
                    Ok(lu.solve_transposed(x))
                },
                &[0],
            )
            .expect("the closures do not fail");
            let exact = lu.inverse_one_norm();
            if exact_path {
                assert_eq!(found, exact, "n = {n}");
                assert_eq!((solves.get(), transposed.get()), (n, 0), "n = {n}");
            } else {
                assert!(
                    found <= exact * (1.0 + 1e-9) && found >= exact * (1.0 - 1e-6),
                    "n = {n}: {found:e} against {exact:e}"
                );
                // (3 + 1) starts of at most 5 solve pairs, 1 solve for the seed, 3 power steps
                assert!(transposed.get() > 0, "n = {n}: no transposed solve");
                assert!(
                    solves.get() + transposed.get() <= 4 * 2 * MAX_STEPS + 1 + 2 * POWER_STEPS,
                    "n = {n}: {} + {} solves",
                    solves.get(),
                    transposed.get()
                );
            }
        }
        // the empty system
        let none: f64 = inverse_one_norm_estimate(
            0,
            |_: &[f64]| Ok(Vec::new()),
            |_: &[f64]| Ok(Vec::new()),
            &[],
        )
        .expect("the closures do not fail");
        assert_eq!(none, 0.0);
    }

    #[test]
    fn identity_and_diagonal_are_exact() {
        let n = 7;
        let identity: Vec<Vec<f64>> = (0..n).map(|i| unit::<f64>(n, i)).collect();
        assert_eq!(estimate(&identity, &[]), 1.0);
        // inverse diag(1, 1/2, ..., 1/64): norm 1, attained at the first column only
        let diagonal: Vec<Vec<f64>> = (0..n)
            .map(|i| {
                let mut row = vec![0.0; n];
                row[i] = f64::from(1u32 << i);
                row
            })
            .collect();
        assert_eq!(estimate(&diagonal, &[]), 1.0);
        // inverse diag(1, 2, ..., 64): norm 64, attained at the last column only
        let inverse: Vec<Vec<f64>> = (0..n)
            .map(|i| {
                let mut row = vec![0.0; n];
                row[i] = 1.0 / f64::from(1u32 << i);
                row
            })
            .collect();
        assert_eq!(estimate(&inverse, &[]), 64.0);
    }

    /// The structure that defeats the uniform start: `A = I + c (e_i − e_j)(e_i − e_j)ᵀ`
    /// inverted, i.e. a matrix whose inverse is dominated by a difference of two unit vectors.
    #[test]
    fn a_dominant_difference_direction_is_found_from_every_position() {
        for n in [2usize, 3, 15, 16, 61] {
            for (i, j) in [(0, 1), (0, n - 1), (n / 2, n - 1), (n - 2, n - 1)] {
                if i == j {
                    continue;
                }
                // B = I + c v vᵀ with v = e_i − e_j;  A = B⁻¹ = I − c/(1 + 2c) v vᵀ
                // c = 1e6: condition number 2e6, so the reference solve is good to 1e-9
                let c = 1.0e6_f64;
                let shrink = c / (1.0 + 2.0 * c);
                let mut a: Vec<Vec<f64>> = (0..n).map(|k| unit::<f64>(n, k)).collect();
                a[i][i] -= shrink;
                a[j][j] -= shrink;
                a[i][j] += shrink;
                a[j][i] += shrink;
                let exact = exact_inverse_one_norm(&a);
                let found = estimate(&a, &[]);
                assert!(
                    found <= exact * (1.0 + 1e-6) && found >= exact * (1.0 - 1e-6),
                    "n = {n}, pair ({i}, {j}): estimate {found:e}, exact {exact:e}"
                );
            }
        }
    }

    #[test]
    fn the_estimate_never_exceeds_the_exact_norm() {
        // deterministic nonsymmetric matrices from a multiplicative congruence
        let mut state = 0x2545_F491_4F6C_DD1D_u64;
        let mut next = || {
            state = state
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            ((state >> 11) as f64) / ((1u64 << 53) as f64) - 0.5
        };
        for n in [1usize, 2, 5, 12, 30] {
            for _ in 0..8 {
                let a: Vec<Vec<f64>> = (0..n).map(|_| (0..n).map(|_| next()).collect()).collect();
                let exact = exact_inverse_one_norm(&a);
                let found = estimate(&a, &[n / 2]);
                assert!(
                    found <= exact * (1.0 + 1e-9),
                    "n = {n}: estimate {found:e} above exact {exact:e}"
                );
                assert!(
                    found >= exact / 3.0,
                    "n = {n}: estimate {found:e} below a third of exact {exact:e}"
                );
            }
        }
    }

    /// The van der Corput sequence in base `base`: deterministic, well spread points.
    fn van_der_corput(mut index: usize, base: usize) -> f64 {
        let mut value = 0.0;
        let mut scale = 1.0 / base as f64;
        while index > 0 {
            value += (index % base) as f64 * scale;
            index /= base;
            scale /= base as f64;
        }
        value
    }

    /// `n` Halton points in the unit square, then a copy of point `twin_of` moved by
    /// `(gap, gap)`, inserted at position `insert_at`.
    fn points_with_a_twin(n: usize, twin_of: usize, gap: f64, insert_at: usize) -> Vec<[f64; 2]> {
        let mut points: Vec<[f64; 2]> = (1..=n)
            .map(|i| [van_der_corput(i, 2), van_der_corput(i, 3)])
            .collect();
        let twin = [points[twin_of][0] + gap, points[twin_of][1] + gap];
        points.insert(insert_at, twin);
        points
    }

    fn kernel_matrix(points: &[[f64; 2]], kernel: impl Fn(f64) -> f64) -> Vec<Vec<f64>> {
        points
            .iter()
            .map(|p| {
                points
                    .iter()
                    .map(|q| kernel(((p[0] - q[0]).powi(2) + (p[1] - q[1]).powi(2)).sqrt()))
                    .collect()
            })
            .collect()
    }

    /// The estimator this module replaced, kept here as the yardstick of the family tests: ONE
    /// Hager iteration from the uniform vector, then a single evaluation at Higham's graded
    /// alternating vector (`2 ‖A⁻¹ b‖₁ / 3n`, the textbook form of LAPACK's `xLACON`).
    fn single_start_estimate(
        n: usize,
        mut solve: impl FnMut(&[f64]) -> InterpolateResult<Vec<f64>>,
        mut solve_transposed: impl FnMut(&[f64]) -> InterpolateResult<Vec<f64>>,
    ) -> Option<f64> {
        let uniform = vec![1.0 / n as f64; n];
        let iterated = climb(uniform, &mut solve, &mut solve_transposed).ok()?;
        let graded: Vec<f64> = (0..n)
            .map(|i| {
                let magnitude = 1.0 + i as f64 / (n.max(2) - 1) as f64;
                if i % 2 == 0 {
                    magnitude
                } else {
                    -magnitude
                }
            })
            .collect();
        let safeguard =
            2.0 * solve(&graded).ok()?.iter().map(|v| v.abs()).sum::<f64>() / (3.0 * n as f64);
        Some(iterated.max(safeguard))
    }

    /// `(search with the factorization's own seed, search without a seed, the replaced
    /// single-start estimate, largest column norm of the inverse by brute force)`, all from
    /// ONE LU factorization, so that the comparison measures the choice of columns and nothing
    /// else.  `None` when the pivot test of the factorization refuses the matrix.
    fn estimates_and_exact(a: &[Vec<f64>]) -> Option<(f64, f64, f64, f64)> {
        use crate::numerical_stability_modules::dense::LuFactorization;
        use scirs2_core::ndarray::{Array2, ArrayView1};
        let n = a.len();
        let matrix = Array2::from_shape_fn((n, n), |(i, j)| a[i][j]);
        let lu = LuFactorization::factor(&matrix.view()).ok()?;
        let column_norm = |j: usize| -> f64 {
            lu.solve(&ArrayView1::from(&unit::<f64>(n, j)))
                .map(|column| column.iter().map(|v| v.abs()).sum())
                .unwrap_or(f64::NAN)
        };
        let exact = (0..n).map(column_norm).fold(0.0, f64::max);
        let seeded = lu.inverse_norm1_lower_bound().ok()?;
        let unseeded = inverse_one_norm_lower_bound(
            n,
            |x: &[f64]| lu.solve(&ArrayView1::from(x)).map(|y| y.to_vec()),
            |x: &[f64]| {
                lu.solve_transposed(&ArrayView1::from(x))
                    .map(|y| y.to_vec())
            },
            &[],
        )
        .ok()?;
        let single = single_start_estimate(
            n,
            |x: &[f64]| lu.solve(&ArrayView1::from(x)).map(|y| y.to_vec()),
            |x: &[f64]| {
                lu.solve_transposed(&ArrayView1::from(x))
                    .map(|y| y.to_vec())
            },
        )?;
        Some((seeded, unseeded, single, exact))
    }

    /// The five places of the nearly coincident pair in the twin family: `(twin_of, insert_at)`
    /// for `n` points — the pair at both ends, in the middle and next to each other.
    fn twin_positions(n: usize) -> [(usize, usize); 5] {
        [(0, n), (2, n), (n / 2, 0), (n - 1, n / 2), (3, 4)]
    }

    /// What the searches found on the twin family at one size.
    struct TwinFamily {
        /// matrices that were factorized
        cases: usize,
        /// matrices that the pivot test of the factorization refused
        refused: usize,
        /// smallest `search / exact` over the seeded and the unseeded search
        worst: f64,
        /// number of matrices where the replaced single-start estimator is below a third
        single_start_misses: usize,
        /// smallest `single-start estimate / exact`
        worst_single: f64,
    }

    /// The family that exposed the weakness of the single uniform start: kernel matrices of
    /// `n` scattered points and one more that nearly coincides with one of them (four
    /// kernels, three gaps, and the places `positions` of [`twin_positions`]: 12 matrices of
    /// order `n + 1` per place).  The bounds on the present search are asserted here; the
    /// figures are returned.
    fn twin_family(n: usize, positions: std::ops::Range<usize>) -> TwinFamily {
        let kernels: [(&str, fn(f64) -> f64); 4] = [
            ("exponential", |r| (-r / 0.3).exp()),
            ("matern 3/2", |r| {
                let t = 3.0_f64.sqrt() * r / 0.3;
                (1.0 + t) * (-t).exp()
            }),
            ("inverse quadratic", |r| 1.0 / (1.0 + (r / 0.3).powi(2))),
            ("multiquadric", |r| (r * r + 0.01).sqrt()),
        ];
        let mut family = TwinFamily {
            cases: 0,
            refused: 0,
            worst: f64::INFINITY,
            single_start_misses: 0,
            worst_single: f64::INFINITY,
        };
        let (mut worst_at, mut worst_single_at) = (String::new(), String::new());
        let places = positions.len();
        for gap in [1e-3, 1e-6, 1e-9] {
            for (twin_of, insert_at) in twin_positions(n)[positions.clone()].iter().copied() {
                let points = points_with_a_twin(n, twin_of, gap, insert_at);
                for (name, kernel) in kernels {
                    let a = kernel_matrix(&points, kernel);
                    let Some((found, without_seed, single, exact)) = estimates_and_exact(&a) else {
                        family.refused += 1;
                        continue;
                    };
                    family.cases += 1;
                    if single / exact < family.worst_single {
                        family.worst_single = single / exact;
                        worst_single_at =
                            format!("{name}, gap = {gap:e}, twin of {twin_of} at {insert_at}");
                    }
                    if single / exact < 1.0 / 3.0 {
                        family.single_start_misses += 1;
                    }
                    for (label, value) in [("seeded", found), ("unseeded", without_seed)] {
                        let ratio = value / exact;
                        if ratio < family.worst {
                            family.worst = ratio;
                            worst_at = format!(
                                "{label} {name}, gap = {gap:e}, twin of {twin_of} at {insert_at}"
                            );
                        }
                        assert!(
                            ratio <= 1.0 + 1e-9,
                            "{label} {name}, n = {n}, gap = {gap:e}: estimate {value:e} above the largest column {exact:e}"
                        );
                        assert!(
                            ratio >= 1.0 / 3.0,
                            "{label} {name}, n = {n}, gap = {gap:e}, twin of {twin_of} at {insert_at}: \
                             estimate {value:e} is {ratio:.3} of the largest column {exact:e}"
                        );
                    }
                }
            }
        }
        println!(
            "n = {n}: {} kernel matrices with a twin ({} refused by the pivot test): smallest \
             estimate / exact = {:.4} ({worst_at})",
            family.cases, family.refused, family.worst
        );
        println!(
            "n = {n}: the replaced single-start estimator on the same matrices: below a third of \
             the exact norm in {} of {}, smallest estimate / exact = {:.2e} ({worst_single_at})",
            family.single_start_misses, family.cases, family.worst_single
        );
        assert_eq!(family.cases + family.refused, 12 * places, "n = {n}");
        // the present search is within 1 % of the exact norm on every matrix of the family
        assert!(
            family.worst >= 0.99,
            "n = {n}: smallest ratio {}",
            family.worst
        );
        family
    }

    // One test per size, five at the largest (the cost grows with the cube of the size).
    // Together: 202 matrices factorized and 38 refused by the pivot test (51 + 9 at each of 15,
    // 42 and 91 unknowns, 49 + 11 at 151); the present search is within 0.2 % of the exact norm
    // on all of them; the replaced estimator is below a third of it in 12, 3, 3 and 6 of them
    // and falls to 0.038, 0.048, 0.0073 and 0.0022 of the norm (its safeguard vector recovers a
    // fraction of the order 1/n).

    #[test]
    fn kernel_matrices_with_nearly_coincident_points_are_estimated_at_15_unknowns() {
        let family = twin_family(14, 0..5);
        assert!(family.cases >= 48, "{} factorized", family.cases);
        assert!(
            family.single_start_misses > 0 && family.worst_single < 0.1,
            "single start: {} misses, smallest ratio {}",
            family.single_start_misses,
            family.worst_single
        );
    }

    #[test]
    fn kernel_matrices_with_nearly_coincident_points_are_estimated_at_42_unknowns() {
        let family = twin_family(41, 0..5);
        assert!(family.cases >= 48, "{} factorized", family.cases);
        assert!(
            family.single_start_misses > 0 && family.worst_single < 0.1,
            "single start: {} misses, smallest ratio {}",
            family.single_start_misses,
            family.worst_single
        );
    }

    #[test]
    fn kernel_matrices_with_nearly_coincident_points_are_estimated_at_91_unknowns() {
        let family = twin_family(90, 0..5);
        assert!(family.cases >= 48, "{} factorized", family.cases);
        assert!(
            family.single_start_misses > 0 && family.worst_single < 0.02,
            "single start: {} misses, smallest ratio {}",
            family.single_start_misses,
            family.worst_single
        );
    }

    // Above [`EXACT_DIMENSION_LIMIT`], the size at which the crate uses the search: one test
    // per place of the pair (12 matrices of order 151 each; 8 + 9 + 12 + 8 + 12 are factorized,
    // 4 + 3 + 0 + 4 + 0 refused by the pivot test).  With the pair at the end of the point list
    // or its two points next to each other the single start finds the norm as well; with one
    // point of the pair in the middle of the list and the other at an end it misses 3 + 3 of
    // the matrices — there the family must tell the two estimators apart, or it guards nothing.

    #[test]
    fn kernel_matrices_at_151_unknowns_pair_of_the_first_point_at_the_end() {
        let family = twin_family(150, 0..1);
        assert!(family.cases >= 6, "{} factorized", family.cases);
    }

    #[test]
    fn kernel_matrices_at_151_unknowns_pair_of_the_third_point_at_the_end() {
        let family = twin_family(150, 1..2);
        assert!(family.cases >= 7, "{} factorized", family.cases);
    }

    #[test]
    fn kernel_matrices_at_151_unknowns_pair_of_the_middle_point_at_the_start() {
        let family = twin_family(150, 2..3);
        assert!(family.cases >= 10, "{} factorized", family.cases);
        assert!(
            family.single_start_misses > 0 && family.worst_single < 0.01,
            "single start: {} misses, smallest ratio {}",
            family.single_start_misses,
            family.worst_single
        );
    }

    #[test]
    fn kernel_matrices_at_151_unknowns_pair_of_the_last_point_in_the_middle() {
        let family = twin_family(150, 3..4);
        assert!(family.cases >= 6, "{} factorized", family.cases);
        assert!(
            family.single_start_misses > 0 && family.worst_single < 0.05,
            "single start: {} misses, smallest ratio {}",
            family.single_start_misses,
            family.worst_single
        );
    }

    #[test]
    fn kernel_matrices_at_151_unknowns_pair_of_neighbours_in_the_list() {
        let family = twin_family(150, 4..5);
        assert!(family.cases >= 10, "{} factorized", family.cases);
    }

    /// Matrices whose ill-conditioning does not come from a single pair: Hilbert matrices,
    /// Kahan's triangular matrix (pivots of ordinary size at a huge condition number) and a
    /// Gaussian kernel on a lattice.
    #[test]
    fn classical_ill_conditioned_matrices_are_estimated_within_a_factor_of_three() {
        let mut matrices: Vec<(String, Vec<Vec<f64>>)> = Vec::new();
        for n in 2usize..=9 {
            matrices.push((
                format!("Hilbert {n}"),
                (0..n)
                    .map(|i| (0..n).map(|j| 1.0 / (i + j + 1) as f64).collect())
                    .collect(),
            ));
        }
        for n in [10usize, 30] {
            let (s, c) = 1.2_f64.sin_cos();
            matrices.push((
                format!("Kahan {n}"),
                (0..n)
                    .map(|i| {
                        (0..n)
                            .map(|j| match j.cmp(&i) {
                                std::cmp::Ordering::Less => 0.0,
                                std::cmp::Ordering::Equal => s.powi(i as i32),
                                std::cmp::Ordering::Greater => -c * s.powi(i as i32),
                            })
                            .collect()
                    })
                    .collect(),
            ));
        }
        for width in [0.5_f64, 1.0, 1.5] {
            let lattice: Vec<[f64; 2]> = (0..6)
                .flat_map(|i| (0..6).map(move |j| [f64::from(i) * 0.2, f64::from(j) * 0.2]))
                .collect();
            matrices.push((
                format!("Gaussian lattice, width {width}"),
                kernel_matrix(&lattice, |r| (-(r / width).powi(2)).exp()),
            ));
        }
        let mut factorized = 0;
        for (name, a) in &matrices {
            let Some((found, without_seed, _, exact)) = estimates_and_exact(a) else {
                println!("{name}: refused by the pivot test");
                continue;
            };
            factorized += 1;
            println!(
                "{name}: estimate / exact = {:.4} seeded, {:.4} unseeded (exact {exact:.3e})",
                found / exact,
                without_seed / exact
            );
            for value in [found, without_seed] {
                let ratio = value / exact;
                assert!(
                    ratio <= 1.0 + 1e-9 && ratio >= 1.0 / 3.0,
                    "{name}: estimate {value:e}, largest column {exact:e}"
                );
            }
        }
        assert!(
            factorized >= 10,
            "only {factorized} matrices were factorized"
        );
    }

    #[test]
    fn a_zero_pivot_gives_infinity() {
        let broken = |x: &[f64]| -> InterpolateResult<Vec<f64>> {
            let mut y = x.to_vec();
            y[0] = x[0] / 0.0;
            Ok(y)
        };
        // the exact path, the search, and the dispatcher on both sides of the limit
        let exact: f64 = inverse_one_norm_exact(2, broken).expect("the closure does not fail");
        assert!(exact.is_infinite() && exact > 0.0);
        for n in [2usize, EXACT_DIMENSION_LIMIT + 1] {
            let searched: f64 = inverse_one_norm_lower_bound(n, broken, broken, &[0])
                .expect("the closures do not fail");
            assert!(searched.is_infinite() && searched > 0.0, "n = {n}");
            let found: f64 = inverse_one_norm_estimate(n, broken, broken, &[0])
                .expect("the closures do not fail");
            assert!(found.is_infinite() && found > 0.0, "n = {n}");
        }
    }

    #[test]
    fn smallest_pivot_index_picks_the_smallest_magnitude() {
        assert_eq!(
            smallest_pivot_index([3.0_f64, -0.5, 2.0].into_iter()),
            Some(1)
        );
        assert_eq!(
            smallest_pivot_index([1.0_f64, f64::NAN].into_iter()),
            Some(1)
        );
        assert_eq!(smallest_pivot_index(std::iter::empty::<f64>()), None);
    }
}
