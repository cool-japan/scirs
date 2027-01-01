//! Restarted Lanczos and Arnoldi methods for a few eigenvalues of an operator.

use super::dense::{symmetric_eigen, Schur};
use crate::error::{SparseError, SparseResult};
use crate::linalg::krylov_core::{axpy, dot, norm2, Apply};
use scirs2_core::ndarray::Array2;
use scirs2_core::numeric::{Complex, Float};
use std::cmp::Ordering;

/// Which eigenvalues are wanted.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Target {
    LargestMagnitude,
    SmallestMagnitude,
    LargestReal,
    SmallestReal,
    LargestImaginary,
    SmallestImaginary,
}

impl Target {
    /// The names of ARPACK. `LA` and `SA` belong to symmetric matrices, `LR`
    /// and `SR` to general ones; both are understood for both.
    pub(crate) fn parse(which: &str) -> SparseResult<Self> {
        match which.to_uppercase().as_str() {
            "LM" => Ok(Self::LargestMagnitude),
            "SM" => Ok(Self::SmallestMagnitude),
            "LA" | "LR" => Ok(Self::LargestReal),
            "SA" | "SR" => Ok(Self::SmallestReal),
            "LI" => Ok(Self::LargestImaginary),
            "SI" => Ok(Self::SmallestImaginary),
            _ => Err(SparseError::ValueError(format!(
                "Unknown value '{which}' for `which`; expected LM, SM, LA, SA, LR, SR, LI or SI"
            ))),
        }
    }

    /// Orders by preference, the eigenvalue that is wanted most first.
    fn compare<T: Float>(self, a: Complex<T>, b: Complex<T>) -> Ordering {
        let key = |z: Complex<T>| match self {
            Self::LargestMagnitude => -z.norm(),
            Self::SmallestMagnitude => z.norm(),
            Self::LargestReal => -z.re,
            Self::SmallestReal => z.re,
            Self::LargestImaginary => -z.im.abs(),
            Self::SmallestImaginary => z.im.abs(),
        };
        key(a).partial_cmp(&key(b)).unwrap_or(Ordering::Equal)
    }

    /// The positions of the values, the one that is wanted most first. Values
    /// whose keys agree to rounding are ordered by their imaginary parts, so
    /// that conjugate pairs stay together, the positive one first.
    pub(crate) fn order<T: Float>(self, values: &[Complex<T>]) -> Vec<usize> {
        let mut order: Vec<usize> = (0..values.len()).collect();
        order.sort_by(|&i, &j| self.compare(values[i], values[j]));
        let largest = values.iter().fold(T::zero(), |m, z| m.max(z.norm()));
        let close = T::epsilon().powf(T::from(0.75).unwrap_or_else(T::one)) * largest;
        for k in 1..order.len() {
            let (a, b) = (values[order[k - 1]], values[order[k]]);
            if b.im > a.im && (a - b.conj()).norm() <= close {
                order.swap(k - 1, k);
            }
        }
        order
    }
}

/// Whether two numbers are a conjugate pair up to rounding.
pub(crate) fn are_conjugate<T: Float>(a: Complex<T>, b: Complex<T>) -> bool {
    a.im * b.im < T::zero() && (a - b.conj()).norm() <= T::epsilon().sqrt() * a.norm()
}

/// What to compute and how much work may go into it.
#[derive(Debug, Clone, Copy)]
pub(crate) struct Request<T> {
    /// Number of eigenvalues.
    pub count: usize,
    pub target: Target,
    /// Dimension of the subspace.
    pub subspace: usize,
    /// Whether the subspace may become larger when the iteration is slow.
    pub grow: bool,
    pub max_restarts: usize,
    /// Norm of the residual of an eigenpair, relative to its eigenvalue.
    pub tolerance: T,
}

impl<T: Float> Request<T> {
    /// The residual that an eigenvalue may have. Rounding errors are relative
    /// to the largest eigenvalue, whichever is looked at.
    fn allowed(&self, modulus: T, largest: T) -> T {
        let rounding = T::from(10.0).unwrap_or_else(T::one) * T::epsilon();
        (self.tolerance * modulus).max(rounding * largest)
    }

    /// The dimension after `restarts` cycles.
    fn dimension(&self, n: usize, restarts: usize) -> usize {
        let least = self.subspace.max(self.count + 2);
        let growth = if self.grow { restarts / 8 } else { 0 };
        (0..growth.min(12))
            .fold(least, |m, _| m + m / 2)
            .min(n.min(least.max(400)))
    }
}

pub(crate) struct Eigenpairs<V> {
    pub values: Vec<V>,
    /// One vector for each value.
    pub vectors: Vec<Vec<V>>,
    /// How many of them have converged.
    pub accepted: usize,
    /// How often the operator was applied.
    pub applications: usize,
    pub restarts: usize,
    pub converged: bool,
}

impl<V: Clone> Eigenpairs<V> {
    /// Keeps the pairs at the given places, in that order.
    pub(crate) fn select(mut self, order: &[usize]) -> Self {
        self.values = order.iter().map(|&i| self.values[i].clone()).collect();
        self.vectors = order.iter().map(|&i| self.vectors[i].clone()).collect();
        self.accepted = self.accepted.min(order.len());
        self
    }
}

/// A vector without any structure that an operator could share.
pub(crate) fn scattered<T: Float>(n: usize, seed: u64) -> Vec<T> {
    // Steele, Lea & Flood, "Fast splittable pseudorandom number generators", 2014.
    let mut state = seed;
    (0..n)
        .map(|_| {
            state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
            let mut z = state;
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            z ^= z >> 31;
            T::from((z >> 11) as f64 / (1u64 << 52) as f64 - 1.0).unwrap_or_else(T::one)
        })
        .collect()
}

fn check<T>(n: usize, start: Option<&[T]>) -> SparseResult<()> {
    match start {
        Some(v) if v.len() != n => Err(SparseError::DimensionMismatch {
            expected: n,
            found: v.len(),
        }),
        _ => Ok(()),
    }
}

/// An orthonormal basis for the inner product `(x, M y)`.
struct Basis<'a, T> {
    vectors: Vec<Vec<T>>,
    /// `M v` for every vector, if there is a metric.
    images: Vec<Vec<T>>,
    metric: Option<Apply<'a, T>>,
}

impl<'a, T: Float> Basis<'a, T> {
    fn dual(&self, i: usize) -> &[T] {
        if self.metric.is_some() {
            &self.images[i]
        } else {
            &self.vectors[i]
        }
    }

    /// Removes from `w` what lies in the basis; returns the coefficients.
    fn project_out(&self, w: &mut [T]) -> Vec<T> {
        let mut h = vec![T::zero(); self.vectors.len()];
        for _ in 0..2 {
            for (i, hi) in h.iter_mut().enumerate() {
                let c = dot(self.dual(i), w);
                *hi = *hi + c;
                axpy(-c, &self.vectors[i], w);
            }
        }
        h
    }

    fn norm(&self, w: &[T]) -> SparseResult<(T, Vec<T>)> {
        match self.metric {
            None => Ok((norm2(w), Vec::new())),
            Some(m) => {
                let image = m(w)?;
                Ok((dot(w, &image).max(T::zero()).sqrt(), image))
            }
        }
    }

    /// Adds `w / norm`; `image` is `M w`.
    fn push(&mut self, w: Vec<T>, norm: T, image: Vec<T>) {
        self.vectors.push(w.into_iter().map(|x| x / norm).collect());
        if self.metric.is_some() {
            self.images
                .push(image.into_iter().map(|x| x / norm).collect());
        }
    }

    /// Adds a direction that has nothing to do with those that are there.
    fn push_fresh(&mut self, n: usize, seed: &mut u64) -> SparseResult<bool> {
        for _ in 0..3 {
            *seed += 1;
            let mut w = scattered(n, *seed);
            let (before, _) = self.norm(&w)?;
            self.project_out(&mut w);
            let (norm, image) = self.norm(&w)?;
            if norm > T::epsilon().sqrt() * before {
                self.push(w, norm, image);
                return Ok(true);
            }
        }
        Ok(false)
    }

    /// Replaces the first vectors by the combinations `coefficients[[.., j]]`.
    fn combine(&self, coefficients: &[Vec<T>]) -> Vec<Vec<T>> {
        let n = self.vectors.first().map_or(0, Vec::len);
        coefficients
            .iter()
            .map(|c| {
                let mut y = vec![T::zero(); n];
                for (&ci, v) in c.iter().zip(&self.vectors) {
                    axpy(ci, v, &mut y);
                }
                y
            })
            .collect()
    }
}

/// Thick-restart Lanczos method (K. Wu, H. Simon, SIAM J. Matrix Anal. Appl. 22,
/// 2000, 602-616) with full orthogonalisation.
///
/// The operator has to be self-adjoint for `(x, M y)` with the symmetric
/// positive definite `metric` M, or for the usual inner product. The vectors
/// are normalised accordingly.
///
/// A Krylov space contains one vector of the eigenspace of a multiple
/// eigenvalue only. What converged is therefore checked against a second space
/// that starts from an unrelated vector.
pub(crate) fn lanczos<T: Float>(
    n: usize,
    apply: Apply<T>,
    metric: Option<Apply<T>>,
    start: Option<&[T]>,
    request: &Request<T>,
) -> SparseResult<Eigenpairs<T>> {
    check(n, start)?;
    let count = request.count.min(n);
    let zero = T::zero();
    let mut seed = 1;
    let mut basis = Basis {
        vectors: Vec::new(),
        images: Vec::new(),
        metric,
    };
    let first = start.map_or_else(|| scattered(n, 0), <[T]>::to_vec);
    let (norm, image) = basis.norm(&first)?;
    if norm > zero && norm.is_finite() {
        basis.push(first, norm, image);
    } else if n > 0 {
        basis.push_fresh(n, &mut seed)?;
    }

    let mut applications = 0;
    let mut projected = Array2::from_elem((0, 0), zero);
    let mut done = 0;
    let mut largest = zero;
    let mut checking = false;
    let mut check_started = 0;
    let mut restarts = 0;
    loop {
        let m = request.dimension(n, restarts);
        let mut grown = Array2::from_elem((m, m), zero);
        for ((i, j), &v) in projected.indexed_iter() {
            grown[[i, j]] = v;
        }
        projected = grown;
        let mut beta = zero;
        let mut size = done;
        while size < m && size < basis.vectors.len() {
            let j = size;
            let mut w = apply(&basis.vectors[j])?;
            applications += 1;
            let before = norm2(&w);
            if !before.is_finite() {
                return Err(SparseError::ComputationError(
                    "The operator returned a value that is not finite".to_string(),
                ));
            }
            let h = basis.project_out(&mut w);
            for (i, &hi) in h.iter().enumerate().take(j + 1) {
                projected[[i, j]] = hi;
                projected[[j, i]] = hi;
            }
            size += 1;
            let (norm, image) = basis.norm(&w)?;
            if norm2(&w) <= T::epsilon() * before.max(largest) * T::from(4.0).unwrap_or(T::one())
                || norm == zero
            {
                beta = zero;
                if basis.vectors.len() < n && !basis.push_fresh(n, &mut seed)? {
                    break;
                }
            } else {
                beta = norm;
                basis.push(w, norm, image);
            }
        }
        // A basis of the whole space leaves no remainder.
        if size >= n {
            beta = zero;
        }

        let block = projected
            .slice(scirs2_core::ndarray::s![..size, ..size])
            .to_owned();
        let (theta, s) = symmetric_eigen(&block)?;
        largest = theta.iter().fold(largest, |a, &t| a.max(t.abs()));
        let as_complex: Vec<Complex<T>> = theta.iter().map(|&t| Complex::new(t, zero)).collect();
        let order = request.target.order(&as_complex);
        let error = |i: usize| beta * s[[size - 1, i]].abs();
        let wanted = &order[..count.min(size)];
        let allowed = |i: usize| request.allowed(theta[i].abs(), largest);
        let accepted = wanted.iter().filter(|&&i| error(i) <= allowed(i)).count();
        let converged = accepted == wanted.len();

        // The best candidate that was not chosen must not reach into the chosen.
        let settled = size >= n
            || order.get(count).is_none_or(|&next| {
                let last = wanted.last().map_or(zero, |&i| theta[i]);
                let reach = match request.target {
                    Target::LargestReal => theta[next] + error(next) - last,
                    Target::SmallestReal => last - theta[next] + error(next),
                    Target::SmallestMagnitude => last.abs() - theta[next].abs() + error(next),
                    _ => theta[next].abs() + error(next) - last.abs(),
                };
                reach <= allowed(next) || error(next) <= allowed(next)
            });
        restarts += 1;
        let give_up = restarts >= request.max_restarts;
        let since = restarts - check_started;
        let checked = checking && ((settled && since > 2) || since >= 40);
        if size >= n || give_up || (converged && checked) {
            let coefficients: Vec<Vec<T>> = wanted.iter().map(|&i| s.column(i).to_vec()).collect();
            return Ok(Eigenpairs {
                values: wanted.iter().map(|&i| theta[i]).collect(),
                vectors: basis.combine(&coefficients),
                accepted,
                applications,
                restarts,
                converged: converged && wanted.len() == count,
            });
        }

        let start_check = converged && !checking;
        let keep = if start_check {
            count
        } else {
            (count + (size - count) / 2).min(size - 1)
        };
        let coefficients: Vec<Vec<T>> = order[..keep]
            .iter()
            .map(|&i| s.column(i).to_vec())
            .collect();
        let next = basis.vectors.get(size).cloned();
        let next_image = basis.images.get(size).cloned();
        let kept = basis.combine(&coefficients);
        let images: Vec<Vec<T>> = match metric {
            Some(m) => kept.iter().map(|v| m(v)).collect::<SparseResult<_>>()?,
            None => Vec::new(),
        };
        basis.vectors = kept;
        basis.images = images;
        projected = Array2::from_elem((keep, keep), zero);
        for (k, &i) in order[..keep].iter().enumerate() {
            projected[[k, k]] = theta[i];
        }
        done = keep;
        if start_check {
            checking = true;
            check_started = restarts;
            basis.push_fresh(n, &mut seed)?;
        } else if let Some(v) = next {
            basis.vectors.push(v);
            basis.images.extend(next_image);
        }
    }
}

type ComplexVector<T> = Vec<Complex<T>>;

fn complex_apply<T: Float>(apply: Apply<T>, v: &[Complex<T>]) -> SparseResult<ComplexVector<T>> {
    let re: Vec<T> = v.iter().map(|z| z.re).collect();
    let re = apply(&re)?;
    if v.iter().all(|z| z.im == T::zero()) {
        return Ok(re.iter().map(|&x| Complex::new(x, T::zero())).collect());
    }
    let im: Vec<T> = v.iter().map(|z| z.im).collect();
    let im = apply(&im)?;
    Ok(re
        .iter()
        .zip(&im)
        .map(|(&x, &y)| Complex::new(x, y))
        .collect())
}

fn complex_norm<T: Float>(v: &[Complex<T>]) -> T {
    v.iter().fold(T::zero(), |s, z| s + z.norm_sqr()).sqrt()
}

fn complex_axpy<T: Float>(a: Complex<T>, x: &[Complex<T>], y: &mut [Complex<T>]) {
    for (yi, &xi) in y.iter_mut().zip(x) {
        *yi = *yi + a * xi;
    }
}

fn complex_project_out<T: Float>(
    basis: &[ComplexVector<T>],
    w: &mut [Complex<T>],
) -> ComplexVector<T> {
    let zero = Complex::new(T::zero(), T::zero());
    let mut h = vec![zero; basis.len()];
    for _ in 0..2 {
        for (hi, v) in h.iter_mut().zip(basis) {
            let c = v
                .iter()
                .zip(w.iter())
                .fold(zero, |s, (p, &q)| s + p.conj() * q);
            *hi = *hi + c;
            complex_axpy(-c, v, w);
        }
    }
    h
}

fn complex_combine<T: Float>(
    basis: &[ComplexVector<T>],
    coefficients: &[ComplexVector<T>],
) -> Vec<ComplexVector<T>> {
    let n = basis.first().map_or(0, Vec::len);
    coefficients
        .iter()
        .map(|c| {
            let mut y = vec![Complex::new(T::zero(), T::zero()); n];
            for (&ci, v) in c.iter().zip(basis) {
                complex_axpy(ci, v, &mut y);
            }
            y
        })
        .collect()
}

/// Krylov-Schur method (G. W. Stewart, SIAM J. Matrix Anal. Appl. 23, 2001,
/// 601-614) for a real operator, in complex arithmetic.
///
/// What converged is checked against a second space, see [`lanczos`].
pub(crate) fn krylov_schur<T: Float>(
    n: usize,
    apply: Apply<T>,
    start: Option<&[T]>,
    request: &Request<T>,
) -> SparseResult<Eigenpairs<Complex<T>>> {
    check(n, start)?;
    let count = request.count.min(n);
    let real_zero = T::zero();
    let zero = Complex::new(real_zero, real_zero);
    let mut seed = 1;
    let mut basis: Vec<ComplexVector<T>> = Vec::new();

    let fresh = |basis: &mut Vec<ComplexVector<T>>, seed: &mut u64| -> bool {
        for _ in 0..3 {
            *seed += 1;
            let mut w: ComplexVector<T> = scattered::<T>(n, *seed)
                .into_iter()
                .map(|x| Complex::new(x, real_zero))
                .collect();
            let before = complex_norm(&w);
            complex_project_out(basis, &mut w);
            let norm = complex_norm(&w);
            if norm > T::epsilon().sqrt() * before {
                basis.push(w.into_iter().map(|z| z / norm).collect());
                return true;
            }
        }
        false
    };
    match start {
        Some(v) if norm2(v) > real_zero => {
            let norm = norm2(v);
            basis.push(
                v.iter()
                    .map(|&x| Complex::new(x / norm, real_zero))
                    .collect(),
            );
        }
        _ => {
            fresh(&mut basis, &mut seed);
        }
    }

    let mut applications = 0;
    let mut projected = Array2::from_elem((0, 0), zero);
    let mut done = 0;
    let mut largest = real_zero;
    let mut checking = false;
    let mut check_started = 0;
    let mut restarts = 0;
    loop {
        let m = request.dimension(n, restarts);
        let mut grown = Array2::from_elem((m, m), zero);
        for ((i, j), &v) in projected.indexed_iter() {
            if i < m {
                grown[[i, j]] = v;
            }
        }
        projected = grown;
        let mut beta = real_zero;
        let mut size = done;
        while size < m && size < basis.len() {
            let j = size;
            let mut w = complex_apply(apply, &basis[j])?;
            applications += 1;
            let before = complex_norm(&w);
            if !before.is_finite() {
                return Err(SparseError::ComputationError(
                    "The operator returned a value that is not finite".to_string(),
                ));
            }
            let h = complex_project_out(&basis[..=j], &mut w);
            for (i, &hi) in h.iter().enumerate() {
                projected[[i, j]] = hi;
            }
            size += 1;
            let norm = complex_norm(&w);
            if norm <= T::epsilon() * before.max(largest) * T::from(4.0).unwrap_or(T::one()) {
                beta = real_zero;
                if basis.len() < n && !fresh(&mut basis, &mut seed) {
                    break;
                }
            } else {
                beta = norm;
                if size < m {
                    projected[[size, j]] = Complex::new(norm, real_zero);
                }
                basis.push(w.into_iter().map(|z| z / norm).collect());
            }
        }
        if size >= n {
            beta = real_zero;
        }

        let block = projected
            .slice(scirs2_core::ndarray::s![..size, ..size])
            .to_owned();
        let mut schur = Schur::new(&block)?;
        let values = schur.eigenvalues();
        largest = values.iter().fold(largest, |a, t| a.max(t.norm()));
        schur.reorder(&request.target.order(&values));
        let values = schur.eigenvalues();
        let ritz = |i: usize| -> ComplexVector<T> {
            let y = schur.triangular_eigenvector(i);
            (0..size)
                .map(|r| (0..=i).fold(zero, |s, k| s + schur.q[[r, k]] * y[k]))
                .collect()
        };
        let wanted: Vec<ComplexVector<T>> = (0..count.min(size)).map(ritz).collect();
        let error = |y: &ComplexVector<T>| y.last().map_or(real_zero, |z| beta * z.norm());
        let allowed = |i: usize| request.allowed(values[i].norm(), largest);
        let accepted = wanted
            .iter()
            .enumerate()
            .filter(|(i, y)| error(y) <= allowed(*i))
            .count();
        let converged = accepted == wanted.len();
        let settled = size >= n || size <= count || {
            let e = error(&ritz(count));
            let (next, last) = (values[count], values[count - 1]);
            let reach = match request.target {
                Target::LargestReal => next.re - last.re,
                Target::SmallestReal => last.re - next.re,
                Target::SmallestMagnitude => last.norm() - next.norm(),
                Target::LargestMagnitude => next.norm() - last.norm(),
                Target::LargestImaginary => next.im.abs() - last.im.abs(),
                Target::SmallestImaginary => last.im.abs() - next.im.abs(),
            };
            reach + e <= allowed(count) || e <= allowed(count)
        };
        restarts += 1;
        let give_up = restarts >= request.max_restarts;
        let since = restarts - check_started;
        let checked = checking && ((settled && since > 2) || since >= 40);
        if size >= n || give_up || (converged && checked) {
            return Ok(Eigenpairs {
                values: values[..wanted.len()].to_vec(),
                vectors: complex_combine(&basis, &wanted),
                accepted,
                applications,
                restarts,
                converged: converged && wanted.len() == count,
            });
        }

        let start_check = converged && !checking;
        let mut keep = if start_check {
            count
        } else {
            (count + (size - count) / 2).min(size - 1)
        };
        // A space that holds one of two conjugate vectors would lose the other.
        if are_conjugate(values[keep - 1], values[keep]) {
            keep = if keep + 1 < size { keep + 1 } else { keep - 1 };
        }
        let coefficients: Vec<ComplexVector<T>> =
            (0..keep).map(|j| schur.q.column(j).to_vec()).collect();
        let next = basis.get(size).cloned();
        basis = complex_combine(&basis, &coefficients);
        projected = Array2::from_elem((keep + 1, keep), zero);
        for j in 0..keep {
            for i in 0..=j {
                projected[[i, j]] = schur.t[[i, j]];
            }
        }
        done = keep;
        if start_check {
            checking = true;
            check_started = restarts;
            fresh(&mut basis, &mut seed);
        } else if let Some(v) = next {
            // The row that couples the new vector to the kept ones.
            for j in 0..keep {
                projected[[keep, j]] = schur.q[[size - 1, j]] * beta;
            }
            basis.push(v);
        }
    }
}
