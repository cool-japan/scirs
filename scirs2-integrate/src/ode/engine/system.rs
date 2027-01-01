//! The equations `G(t, y, y') = 0` and the linear algebra of Newton's method

use super::{real, rms, Rhs, Settings};
use crate::error::{IntegrateError, IntegrateResult};
use crate::ode::types::{MassMatrix, MassMatrixType};
use crate::IntegrateFloat;
use scirs2_core::ndarray::{Array1, Array2};

/// The equations `G(t, y, y') = 0`
pub(crate) trait ImplicitSystem<F: IntegrateFloat> {
    fn residual(&mut self, t: F, y: &Array1<F>, yp: &Array1<F>) -> IntegrateResult<Array1<F>>;

    /// `∂G/∂y` and `∂G/∂y'`
    ///
    /// `step` and `settings` tell which changes of `y` are small.
    fn jacobians(
        &mut self,
        t: F,
        y: &Array1<F>,
        yp: &Array1<F>,
        step: F,
        settings: &Settings<F>,
    ) -> IntegrateResult<(Array2<F>, Array2<F>)>;

    /// `y'` where the equations can simply be solved for it
    fn slope(&mut self, _t: F, _y: &Array1<F>) -> Option<Array1<F>> {
        None
    }

    /// How often a component has to be differentiated before its equation is an ODE
    ///
    /// Errors of components above one are as large as those of the others divided by the step
    /// size (Hairer & Wanner, "Solving Ordinary Differential Equations II", section VII.3).
    fn index(&self, _component: usize) -> usize {
        1
    }

    /// Number of evaluations so far
    fn evaluations(&self) -> usize;
}

/// Lower and upper bandwidth of a Jacobian matrix
pub(crate) type Band = Option<(usize, usize)>;

/// `y' = f(t, y)`, or `M(t, y) y' = f(t, y)`
pub(crate) struct OdeSystem<'a, F: IntegrateFloat> {
    f: Rhs<'a, F>,
    mass: Option<&'a MassMatrix<F>>,
    band: Band,
    evaluations: usize,
}

impl<'a, F: IntegrateFloat> OdeSystem<'a, F> {
    pub fn new(f: Rhs<'a, F>, mass: Option<&'a MassMatrix<F>>, band: Band) -> Self {
        let mass = mass.filter(|m| m.matrix_type != MassMatrixType::Identity);
        OdeSystem {
            f,
            mass,
            band,
            evaluations: 0,
        }
    }

    pub fn rhs(&mut self, t: F, y: &Array1<F>) -> Array1<F> {
        self.evaluations += 1;
        (self.f)(t, y.view())
    }

    fn mass_at(&self, t: F, y: &Array1<F>) -> IntegrateResult<Option<Array2<F>>> {
        self.mass
            .map(|mass| {
                mass.evaluate(t, y.view()).ok_or_else(|| {
                    IntegrateError::ComputationError(
                        "The mass matrix cannot be evaluated".to_string(),
                    )
                })
            })
            .transpose()
    }
}

impl<F: IntegrateFloat> ImplicitSystem<F> for OdeSystem<'_, F> {
    fn residual(&mut self, t: F, y: &Array1<F>, yp: &Array1<F>) -> IntegrateResult<Array1<F>> {
        let f = self.rhs(t, y);
        if f.len() != y.len() {
            return Err(IntegrateError::DimensionMismatch(format!(
                "The right-hand side has {} components for {} variables",
                f.len(),
                y.len()
            )));
        }
        Ok(match self.mass_at(t, y)? {
            Some(mass) => mass.dot(yp) - f,
            None => yp - &f,
        })
    }

    fn jacobians(
        &mut self,
        t: F,
        y: &Array1<F>,
        yp: &Array1<F>,
        step: F,
        settings: &Settings<F>,
    ) -> IntegrateResult<(Array2<F>, Array2<F>)> {
        let depends = self
            .mass
            .is_some_and(|m| m.matrix_type == MassMatrixType::StateDependent);
        let mass = self.mass_at(t, y)?.unwrap_or_else(|| Array2::eye(y.len()));
        let band = if self.mass.is_none() { self.band } else { None };
        // Only what depends on `y` is varied: the differences of `M y'` would have the rounding
        // errors of the largest derivative.
        let mut part = |y: &Array1<F>| -> IntegrateResult<Array1<F>> {
            let f = self.rhs(t, y);
            Ok(if depends {
                match self.mass_at(t, y)? {
                    Some(mass) => mass.dot(yp) - f,
                    None => -f,
                }
            } else {
                -f
            })
        };
        let gy = differences(&mut part, y, yp, step, settings, band)?;
        Ok((gy, mass))
    }

    fn slope(&mut self, t: F, y: &Array1<F>) -> Option<Array1<F>> {
        let f = self.rhs(t, y);
        match self.mass_at(t, y).ok()? {
            None => Some(f),
            Some(mass) => Lu::new(mass)
                .filter(|lu| lu.is_regular())
                .map(|lu| lu.solve(&f)),
        }
    }

    fn evaluations(&self) -> usize {
        self.evaluations
    }
}

/// The matrix of the derivatives of `part` with respect to `y`
pub(crate) fn differences<F: IntegrateFloat>(
    part: &mut dyn FnMut(&Array1<F>) -> IntegrateResult<Array1<F>>,
    y: &Array1<F>,
    yp: &Array1<F>,
    step: F,
    settings: &Settings<F>,
    band: Band,
) -> IntegrateResult<Array2<F>> {
    let n = y.len();
    let base = part(y)?;
    let m = base.len();
    let scale = settings.scale(y, y);
    let root = F::epsilon().sqrt();
    // The differences have to exceed the rounding errors of the values, as far as they matter
    // for a step of this size (Hindmarsh et al., ACM Trans. Math. Softw. 31, 2005).
    let size = if m == n {
        rms(&base, &scale)
    } else {
        F::zero()
    };
    let noise = real::<F>(1e3) * step.abs() * F::epsilon() * real(n as f64) * size;
    let increments: Vec<F> = (0..n)
        .map(|j| {
            let size = y[j].abs().max((step * yp[j]).abs()).max(scale[j]);
            let wanted = (root * size).max(noise * scale[j]);
            let side = if yp[j] < F::zero() { -wanted } else { wanted };
            // The increment that is really added
            (y[j] + side) - y[j]
        })
        .collect();

    let (lower, upper) = band.unwrap_or((n, n));
    let width = (lower + upper + 1).min(n).max(1);
    let mut matrix = Array2::zeros((m, n));
    // Columns that are `width` apart have no row in common.
    for group in 0..width {
        let mut probe = y.clone();
        for j in (group..n).step_by(width) {
            probe[j] += increments[j];
        }
        let mut changed = part(&probe)?;
        let mut sign = F::one();
        if changed.iter().any(|v| !v.is_finite()) {
            sign = -F::one();
            for j in (group..n).step_by(width) {
                probe[j] = y[j] - increments[j];
            }
            changed = part(&probe)?;
        }
        for j in (group..n).step_by(width) {
            for i in j.saturating_sub(upper)..(j + lower + 1).min(m) {
                matrix[[i, j]] = (changed[i] - base[i]) / (sign * increments[j]);
            }
        }
    }
    if matrix.iter().any(|v| !v.is_finite()) {
        return Err(IntegrateError::ComputationError(
            "The derivatives of the equations are not finite".to_string(),
        ));
    }
    Ok(matrix)
}

/// Difference quotients where the size of a variable that is zero is not known
///
/// For such variables, [`differences`] takes increments of the size of the absolute tolerance,
/// which can vanish in the rounding errors of the function. Here they increase until two
/// quotients agree. This matters for constraints, whose derivatives decide on the index.
pub(crate) fn careful_differences<F: IntegrateFloat>(
    part: &mut dyn FnMut(&Array1<F>) -> IntegrateResult<Array1<F>>,
    y: &Array1<F>,
    yp: &Array1<F>,
    step: F,
    settings: &Settings<F>,
) -> IntegrateResult<Array2<F>> {
    let mut matrix = differences(part, y, yp, step, settings, None)?;
    let base = part(y)?;
    let root = F::epsilon().sqrt();
    let scale = settings.scale(y, y);
    let largest = y.iter().fold(F::one(), |m, v| m.max(v.abs())) * real(10.0);
    for j in 0..y.len() {
        if y[j].abs() > scale[j] {
            continue;
        }
        let mut open: Vec<usize> = (0..base.len()).collect();
        let mut size = scale[j].max((step * yp[j]).abs());
        while !open.is_empty() && size <= largest {
            let mut quotient = |size: F| -> IntegrateResult<Array1<F>> {
                let mut probe = y.clone();
                probe[j] += root * size;
                let increment = probe[j] - y[j];
                Ok((part(&probe)? - &base) / increment)
            };
            let (near, far) = (quotient(size)?, quotient(size * real(10.0))?);
            open.retain(|&i| {
                let agree = far[i] != F::zero()
                    && (near[i] - far[i]).abs() <= real::<F>(0.1) * far[i].abs();
                if agree {
                    matrix[[i, j]] = far[i];
                }
                !agree
            });
            size *= real(1e3);
        }
    }
    Ok(matrix)
}

/// Triangular factors of a matrix whose rows have been scaled and exchanged
pub(crate) struct Lu<F: IntegrateFloat> {
    factors: Array2<F>,
    scales: Vec<F>,
    order: Vec<usize>,
}

impl<F: IntegrateFloat> Lu<F> {
    /// Nothing if the matrix is singular
    pub fn new(mut a: Array2<F>) -> Option<Self> {
        let n = a.nrows();
        let mut scales = Vec::with_capacity(n);
        for mut row in a.rows_mut() {
            let largest = row.iter().fold(F::zero(), |m, v| m.max(v.abs()));
            if largest <= F::zero() || row.iter().any(|v| !v.is_finite()) {
                return None;
            }
            scales.push(F::one() / largest);
            row.mapv_inplace(|v| v / largest);
        }
        let mut order: Vec<usize> = (0..n).collect();
        for k in 0..n {
            let mut pivot = k;
            for i in k + 1..n {
                if a[[i, k]].abs() > a[[pivot, k]].abs() {
                    pivot = i;
                }
            }
            if a[[pivot, k]] == F::zero() {
                return None;
            }
            if pivot != k {
                for j in 0..n {
                    a.swap([k, j], [pivot, j]);
                }
                order.swap(k, pivot);
            }
            for i in k + 1..n {
                let factor = a[[i, k]] / a[[k, k]];
                a[[i, k]] = factor;
                if factor != F::zero() {
                    for j in k + 1..n {
                        let change = factor * a[[k, j]];
                        a[[i, j]] -= change;
                    }
                }
            }
        }
        Some(Lu {
            factors: a,
            scales,
            order,
        })
    }

    /// The matrix is not singular up to rounding errors
    pub fn is_regular(&self) -> bool {
        let diagonal = self.factors.diag();
        let largest = diagonal.iter().fold(F::zero(), |m, v| m.max(v.abs()));
        let smallest = diagonal.iter().fold(largest, |m, v| m.min(v.abs()));
        smallest > largest * F::epsilon() * real(10.0 * self.order.len() as f64)
    }

    pub fn solve(&self, b: &Array1<F>) -> Array1<F> {
        let n = self.order.len();
        let a = &self.factors;
        let mut x: Array1<F> = self.order.iter().map(|&i| b[i] * self.scales[i]).collect();
        for i in 0..n {
            for j in 0..i {
                let change = a[[i, j]] * x[j];
                x[i] -= change;
            }
        }
        for i in (0..n).rev() {
            for j in i + 1..n {
                let change = a[[i, j]] * x[j];
                x[i] -= change;
            }
            x[i] /= a[[i, i]];
        }
        x
    }
}

/// `y'` at a consistent point, from a tiny implicit Euler step if it is not given explicitly
pub(crate) fn initial_slope<F: IntegrateFloat>(
    system: &mut dyn ImplicitSystem<F>,
    t: F,
    y: &Array1<F>,
    length: F,
    settings: &Settings<F>,
) -> IntegrateResult<Array1<F>> {
    if let Some(slope) = system.slope(t, y) {
        if slope.iter().any(|v| !v.is_finite()) {
            return Err(IntegrateError::ComputationError(
                "The equations are not finite at the initial state".to_string(),
            ));
        }
        return Ok(slope);
    }
    let step = length * F::epsilon().cbrt();
    let scale = settings.scale(y, y);
    let mut slope = Array1::zeros(y.len());
    for _ in 0..20 {
        let mut at = y.clone();
        at.scaled_add(step, &slope);
        let residual = system.residual(t + step, &at, &slope)?;
        let (gy, gyp) = system.jacobians(t + step, &at, &slope, step, settings)?;
        let lu = Lu::new(gyp + gy * step).ok_or_else(|| {
            IntegrateError::ComputationError(
                "The equations do not determine the derivatives at the initial state".to_string(),
            )
        })?;
        let change = lu.solve(&residual);
        slope = slope - &change;
        let size = rms(&change, &scale) * step;
        if !size.is_finite() {
            break;
        }
        if size <= real(1e-4) {
            return Ok(slope);
        }
    }
    Err(IntegrateError::ConvergenceError(
        "No derivatives satisfy the equations at the initial state; is it consistent?".to_string(),
    ))
}

/// How an iteration of Newton's method ended
pub(crate) enum Newton<F> {
    Converged(F),
    Failed,
}

/// Decides from the sizes of the corrections when an iteration is done
///
/// Hairer & Wanner, "Solving Ordinary Differential Equations II", section IV.8
pub(crate) struct Contraction<F: IntegrateFloat> {
    tolerance: F,
    limit: usize,
    last: Option<F>,
    rate: Option<F>,
    count: usize,
}

impl<F: IntegrateFloat> Contraction<F> {
    pub fn new(settings: &Settings<F>, limit: usize) -> Self {
        let floor = real::<F>(10.0) * F::epsilon() / settings.rtol.max(F::epsilon());
        Contraction {
            tolerance: floor.max(real::<F>(0.03).min(settings.rtol.sqrt())),
            limit,
            last: None,
            rate: None,
            count: 0,
        }
    }

    /// Take note of a correction; gives the end of the iteration if it is reached
    pub fn note(&mut self, size: F) -> Option<Newton<F>> {
        self.count += 1;
        if !size.is_finite() {
            return Some(Newton::Failed);
        }
        if size <= F::min_positive_value() {
            return Some(Newton::Converged(self.rate.unwrap_or_else(F::zero)));
        }
        if let Some(last) = self.last {
            let rate = size / last;
            self.rate = Some(rate);
            if rate >= F::one() {
                // Rounding errors do not get smaller.
                return Some(if size <= self.tolerance {
                    Newton::Converged(real(0.5))
                } else {
                    Newton::Failed
                });
            }
            let rest = rate / (F::one() - rate) * size;
            if rest <= self.tolerance {
                return Some(Newton::Converged(rate));
            }
            let left = self.limit.saturating_sub(self.count) as i32;
            if left == 0 || rest * rate.powi(left) > self.tolerance {
                return Some(Newton::Failed);
            }
        } else if size <= self.tolerance * real(1e-2) {
            return Some(Newton::Converged(F::zero()));
        }
        self.last = Some(size);
        None
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use scirs2_core::ndarray::array;

    #[test]
    fn factors_solve_a_badly_scaled_system() {
        let a = array![[0.0, 2e-9, 1e-9], [3e8, 1e8, 0.0], [1.0, 1.0, 1.0]];
        let x: Array1<f64> = array![1.0, -2.0, 3.0];
        let lu = Lu::new(a.clone()).expect("regular");
        assert!(lu.is_regular());
        for (found, wanted) in lu.solve(&a.dot(&x)).iter().zip(&x) {
            assert!((found - wanted).abs() < 1e-13);
        }
        assert!(Lu::new(array![[1.0, 2.0], [0.0, 0.0]]).is_none());
    }

    #[test]
    fn banded_differences_need_few_evaluations() {
        let n = 30;
        let mut count = 0;
        let mut part = |y: &Array1<f64>| {
            count += 1;
            Ok(Array1::from_shape_fn(n, |i| {
                let left = if i > 0 { y[i - 1] } else { 0.0 };
                let right = if i + 1 < n { y[i + 1] } else { 0.0 };
                left * left - 2.0 * y[i] + 3.0 * right
            }))
        };
        let settings = Settings {
            rtol: 1e-6,
            atol: 1e-9,
            first_step: None,
            max_step: None,
            min_step: None,
            max_steps: 1,
            max_order: None,
        };
        let y = Array1::from_shape_fn(n, |i| 1.0 + i as f64);
        let yp = Array1::zeros(n);
        let matrix = differences(&mut part, &y, &yp, 0.1, &settings, Some((1, 1))).expect("finite");
        for i in 0..n {
            for j in 0..n {
                let wanted = match j as i64 - i as i64 {
                    -1 => 2.0 * y[j],
                    0 => -2.0,
                    1 => 3.0,
                    _ => 0.0,
                };
                assert!((matrix[[i, j]] - wanted).abs() < 1e-5, "{i} {j}");
            }
        }
        assert_eq!(count, 4);
    }
}
