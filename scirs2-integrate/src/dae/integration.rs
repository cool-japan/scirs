//! All DAE solvers of this module, on top of the methods for `G(t, y, y') = 0`

use crate::common::IntegrateFloat;
use crate::dae::methods::radau::ImplicitDAESystem;
use crate::dae::types::{DAEIndex, DAEOptions, DAEResult, DAEType};
use crate::error::{IntegrateError, IntegrateResult};
use crate::ode::engine::multistep::{self, Family};
use crate::ode::engine::system::{careful_differences, initial_slope, ImplicitSystem, Lu};
use crate::ode::engine::{radau, real, Settings, Trajectory};
use crate::ode::ODEMethod;
use scirs2_core::ndarray::{s, Array1, Array2, ArrayView1};

/// `f(t, x, y)`, `g(t, x, y)` or `F(t, y, y')`
pub(crate) type Equations<'a, F> = &'a dyn Fn(F, ArrayView1<F>, ArrayView1<F>) -> Array1<F>;

/// The methods that the solvers choose from
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Integrator {
    Bdf,
    Radau,
}

impl From<ODEMethod> for Integrator {
    fn from(method: ODEMethod) -> Self {
        match method {
            ODEMethod::Bdf
            | ODEMethod::EnhancedBDF
            | ODEMethod::LSODA
            | ODEMethod::EnhancedLSODA => Integrator::Bdf,
            _ => Integrator::Radau,
        }
    }
}

/// `x' = f(t, x, y)`, `0 = g(t, x, y)`, where time is `direction` times that of the methods
struct SemiExplicit<'a, F: IntegrateFloat> {
    f: Equations<'a, F>,
    g: Equations<'a, F>,
    n_x: usize,
    direction: F,
    index: Vec<usize>,
    f_evaluations: usize,
    g_evaluations: usize,
}

impl<F: IntegrateFloat> SemiExplicit<'_, F> {
    fn slope_of_x(&mut self, t: F, z: &Array1<F>) -> IntegrateResult<Array1<F>> {
        self.f_evaluations += 1;
        let (x, y) = z.view().split_at(scirs2_core::ndarray::Axis(0), self.n_x);
        let slope = (self.f)(t * self.direction, x, y);
        same_length("The differential equations", slope.len(), self.n_x)?;
        Ok(slope * self.direction)
    }

    fn constraint(&mut self, t: F, z: &Array1<F>) -> IntegrateResult<Array1<F>> {
        self.g_evaluations += 1;
        let (x, y) = z.view().split_at(scirs2_core::ndarray::Axis(0), self.n_x);
        let value = (self.g)(t * self.direction, x, y);
        same_length("The constraints", value.len(), z.len() - self.n_x)?;
        Ok(value)
    }

    /// The derivative of the constraint along the solution through `z`, without that of `y`
    fn hidden_constraint(&mut self, t: F, z: &Array1<F>, step: F) -> IntegrateResult<Array1<F>> {
        let slope = self.slope_of_x(t, z)?;
        let mut sides = Vec::with_capacity(2);
        for side in [step, -step] {
            let mut at = z.clone();
            at.slice_mut(s![..self.n_x]).scaled_add(side, &slope);
            sides.push(self.constraint(t + side, &at)?);
        }
        Ok((&sides[0] - &sides[1]) / (step + step))
    }
}

fn same_length(what: &str, found: usize, expected: usize) -> IntegrateResult<()> {
    if found == expected {
        return Ok(());
    }
    Err(IntegrateError::DimensionMismatch(format!(
        "{what} give {found} values instead of {expected}"
    )))
}

impl<F: IntegrateFloat> ImplicitSystem<F> for SemiExplicit<'_, F> {
    fn residual(&mut self, t: F, z: &Array1<F>, zp: &Array1<F>) -> IntegrateResult<Array1<F>> {
        let slope = self.slope_of_x(t, z)?;
        let constraint = self.constraint(t, z)?;
        let mut residual = zp.clone();
        residual
            .slice_mut(s![..self.n_x])
            .scaled_add(-F::one(), &slope);
        residual.slice_mut(s![self.n_x..]).assign(&constraint);
        Ok(residual)
    }

    fn jacobians(
        &mut self,
        t: F,
        z: &Array1<F>,
        zp: &Array1<F>,
        step: F,
        settings: &Settings<F>,
    ) -> IntegrateResult<(Array2<F>, Array2<F>)> {
        // Separately, as the rounding errors of one part may hide the other.
        let mut part = |z: &Array1<F>| self.slope_of_x(t, z);
        let by_f = careful_differences(&mut part, z, zp, step, settings)?;
        let mut part = |z: &Array1<F>| self.constraint(t, z);
        let by_g = careful_differences(&mut part, z, zp, step, settings)?;
        let mut by_z = Array2::zeros((z.len(), z.len()));
        by_z.slice_mut(s![..self.n_x, ..])
            .scaled_add(-F::one(), &by_f);
        by_z.slice_mut(s![self.n_x.., ..]).assign(&by_g);
        let by_slope = Array2::from_diag(&Array1::from_shape_fn(z.len(), |i| {
            if i < self.n_x {
                F::one()
            } else {
                F::zero()
            }
        }));
        Ok((by_z, by_slope))
    }

    fn index(&self, component: usize) -> usize {
        self.index[component]
    }

    fn evaluations(&self) -> usize {
        self.f_evaluations
    }
}

/// `F(t, y, y') = 0`, where time is `direction` times that of the methods
struct Implicit<'a, F: IntegrateFloat> {
    system: &'a dyn ImplicitDAESystem<F>,
    direction: F,
    index: Vec<usize>,
    evaluations: usize,
}

impl<F: IntegrateFloat> ImplicitSystem<F> for Implicit<'_, F> {
    fn residual(&mut self, t: F, y: &Array1<F>, yp: &Array1<F>) -> IntegrateResult<Array1<F>> {
        self.evaluations += 1;
        let t = t * self.direction;
        let residual = self.system.residual(t, y, &(yp * self.direction))?;
        same_length("The equations", residual.len(), y.len())?;
        Ok(residual)
    }

    fn jacobians(
        &mut self,
        t: F,
        y: &Array1<F>,
        yp: &Array1<F>,
        step: F,
        settings: &Settings<F>,
    ) -> IntegrateResult<(Array2<F>, Array2<F>)> {
        let (time, slope) = (t * self.direction, yp * self.direction);
        let by_y = match self.system.jacobian_y(time, y, &slope) {
            Some(matrix) => matrix,
            None => {
                let mut part = |y: &Array1<F>| self.residual(t, y, yp);
                careful_differences(&mut part, y, yp, step, settings)?
            }
        };
        let by_slope = match self.system.jacobian_yp(time, y, &slope) {
            Some(matrix) => matrix * self.direction,
            None => {
                let still = Array1::zeros(y.len());
                let mut part = |yp: &Array1<F>| self.residual(t, y, yp);
                careful_differences(&mut part, yp, &still, F::zero(), settings)?
            }
        };
        Ok((by_y, by_slope))
    }

    fn index(&self, component: usize) -> usize {
        self.index[component]
    }

    fn evaluations(&self) -> usize {
        self.evaluations
    }
}

/// A function as an implicit system
struct Residual<'a, F> {
    equations: Equations<'a, F>,
    n: usize,
}

impl<F: IntegrateFloat> ImplicitDAESystem<F> for Residual<'_, F> {
    fn ndim(&self) -> usize {
        self.n
    }

    fn residual(&self, t: F, y: &Array1<F>, yp: &Array1<F>) -> IntegrateResult<Array1<F>> {
        Ok((self.equations)(t, y.view(), yp.view()))
    }
}

/// The index of each variable
///
/// A perturbation of the equations changes a variable of the index `i` by up to `h^(1-i)` times
/// as much in a step of the size `h` (Hairer, Lubich & Roche, "The Numerical Solution of
/// Differential-Algebraic Systems by Runge-Kutta Methods", 1989). So its row in the inverse of
/// `∂G/∂y + ∂G/∂y' / h` grows with the power `i - 1` of `1/h`.
fn indices<F: IntegrateFloat>(
    system: &mut dyn ImplicitSystem<F>,
    t: F,
    y: &Array1<F>,
    yp: &Array1<F>,
    length: F,
    settings: &Settings<F>,
) -> IntegrateResult<Vec<usize>> {
    let n = y.len();
    let (by_y, by_slope) = system.jacobians(t, y, yp, length * real(1e-3), settings)?;
    let rows = |h: F| -> Option<Vec<F>> {
        let lu = Lu::new(&by_y + &(&by_slope / h))?;
        let mut sizes = vec![F::zero(); n];
        for j in 0..n {
            let mut unit = Array1::zeros(n);
            unit[j] = F::one();
            for (size, value) in sizes.iter_mut().zip(lu.solve(&unit)) {
                *size += value.abs();
            }
        }
        sizes.iter().all(|size| size.is_finite()).then_some(sizes)
    };
    let ratio = real::<F>(8.0);
    let long = length * real(1e-3);
    let (Some(a), Some(b)) = (rows(long), rows(long / ratio)) else {
        // Singular here, which need not be so elsewhere
        return Ok(vec![1; n]);
    };
    Ok(a.iter()
        .zip(&b)
        .map(|(a, b)| {
            let growth = (*b / *a).ln() / ratio.ln();
            let power = growth.round().to_usize().unwrap_or(0);
            power + 1
        })
        .collect())
}

fn classify(index: &[usize]) -> DAEIndex {
    match index.iter().max() {
        None | Some(0 | 1) => DAEIndex::Index1,
        Some(2) => DAEIndex::Index2,
        Some(3) => DAEIndex::Index3,
        Some(_) => DAEIndex::HigherIndex,
    }
}

fn settings<F: IntegrateFloat>(options: &DAEOptions<F>) -> Settings<F> {
    Settings {
        rtol: options.rtol,
        atol: options.atol,
        first_step: options.h0.map(|h| h.abs()),
        max_step: options.max_step.map(|h| h.abs()),
        min_step: options.min_step,
        max_steps: options.max_steps,
        max_order: options.max_order,
    }
}

fn run<F: IntegrateFloat>(
    system: &mut dyn ImplicitSystem<F>,
    span: [F; 2],
    y0: Array1<F>,
    slope: Array1<F>,
    settings: &Settings<F>,
    index: DAEIndex,
    integrator: Integrator,
) -> IntegrateResult<(Trajectory<F>, ODEMethod)> {
    match index {
        DAEIndex::HigherIndex => Err(IntegrateError::NotImplementedError(
            "The system has an index above 3; differentiate its constraints first".to_string(),
        )),
        // BDF methods with variable steps do not converge for all problems of index 3 (Gear,
        // Hsu & Petzold, 1981), the Radau IIA method does.
        DAEIndex::Index1 | DAEIndex::Index2 if integrator == Integrator::Bdf => {
            let family = Family::Bdf;
            multistep::integrate(system, span, y0, Some(slope), settings, family)
                .map(|trajectory| (trajectory, ODEMethod::Bdf))
        }
        _ => radau::integrate(system, span, y0, Some(slope), settings)
            .map(|trajectory| (trajectory, ODEMethod::Radau)),
    }
}

/// Solve `x' = f(t, x, y)`, `0 = g(t, x, y)` of index 1, 2 or 3
pub(crate) fn solve_semi_explicit<F: IntegrateFloat>(
    f: Equations<'_, F>,
    g: Equations<'_, F>,
    t_span: [F; 2],
    x0: Array1<F>,
    y0: Array1<F>,
    options: &DAEOptions<F>,
    integrator: Integrator,
) -> IntegrateResult<DAEResult<F>> {
    let direction = if t_span[0] <= t_span[1] {
        F::one()
    } else {
        -F::one()
    };
    let span = t_span.map(|t| t * direction);
    let n_x = x0.len();
    let mut z: Array1<F> = x0.iter().chain(&y0).copied().collect();
    let mut system = SemiExplicit {
        f,
        g,
        n_x,
        direction,
        index: vec![1; z.len()],
        f_evaluations: 0,
        g_evaluations: 0,
    };
    let settings = settings(options);
    let length = span[1] - span[0];
    let mut slope = Array1::zeros(z.len());
    slope
        .slice_mut(s![..n_x])
        .assign(&system.slope_of_x(span[0], &z)?);
    if length > F::zero() && y0.is_empty() {
        system.index = vec![1; n_x];
    } else if length > F::zero() {
        system.index = indices(&mut system, span[0], &z, &slope, length, &settings)?;
    }
    let index = classify(&system.index);
    make_consistent(&mut system, index, span[0], &mut z, length, &settings)?;
    slope
        .slice_mut(s![..n_x])
        .assign(&system.slope_of_x(span[0], &z)?);
    if index == DAEIndex::Index1 && length > F::zero() {
        let slope_of_y = slope_of_algebraic(&mut system, span[0], &z, length, &settings)?;
        slope.slice_mut(s![n_x..]).assign(&slope_of_y);
    }

    let (trajectory, method) = run(&mut system, span, z, slope, &settings, index, integrator)?;
    let n_constraint_eval = system.g_evaluations;
    let result = trajectory.into_result(method, options.max_steps);
    Ok(DAEResult {
        t: result.t.iter().map(|t| *t * direction).collect(),
        x: result
            .y
            .iter()
            .map(|z| z.slice(s![..n_x]).to_owned())
            .collect(),
        y: result
            .y
            .iter()
            .map(|z| z.slice(s![n_x..]).to_owned())
            .collect(),
        success: result.success,
        message: result.message,
        n_eval: system.f_evaluations,
        n_constraint_eval,
        n_steps: result.n_steps,
        n_accepted: result.n_accepted,
        n_rejected: result.n_rejected,
        n_lu: result.n_lu,
        n_jac: result.n_jac,
        method,
        dae_type: DAEType::SemiExplicit,
        index,
    })
}

fn largest<F: IntegrateFloat>(v: &Array1<F>) -> F {
    let size = v.iter().fold(F::zero(), |m, v| m.max(v.abs()));
    if v.iter().any(|v| v.is_nan()) {
        F::nan()
    } else {
        size
    }
}

/// Correct the algebraic variables so that the constraint holds (index 1), or its first
/// derivative (index 2)
fn make_consistent<F: IntegrateFloat>(
    system: &mut SemiExplicit<'_, F>,
    index: DAEIndex,
    t: F,
    z: &mut Array1<F>,
    length: F,
    settings: &Settings<F>,
) -> IntegrateResult<()> {
    let n_x = system.n_x;
    let tolerance = settings.atol.max(real(1e-8));
    let violation = largest(&system.constraint(t, z)?);
    let inconsistent = |what: &str, size: F| {
        Err(IntegrateError::ValueError(format!(
            "Initial condition does not satisfy constraints. Error: {size} {what}"
        )))
    };
    if length == F::zero() || z.len() == n_x {
        return Ok(());
    }
    // Of the order of the rounding error in time, and large enough for that of the values
    let step = length * F::epsilon().cbrt();
    match index {
        DAEIndex::Index1 => {
            if violation <= F::epsilon() * real(16.0) {
                return Ok(());
            }
            let mut part = |z: &Array1<F>| system.constraint(t, z);
            match solve_for_algebraic(&mut part, z, n_x, settings)? {
                Some(solution) => *z = solution,
                None if violation <= tolerance => {}
                None => return inconsistent("with any algebraic variables nearby", violation),
            }
        }
        _ if violation.is_nan() || violation > tolerance => {
            return inconsistent("in the constraint itself", violation);
        }
        DAEIndex::Index2 => {
            // Only if no constraint holds without a derivative
            if system.index[n_x..].iter().all(|index| *index == 2) {
                let mut part = |z: &Array1<F>| system.hidden_constraint(t, z, step);
                if let Some(solution) = solve_for_algebraic(&mut part, z, n_x, settings)? {
                    *z = solution;
                }
            }
        }
        _ => {
            if system.index[n_x..].iter().all(|index| *index == 3) {
                let hidden = largest(&system.hidden_constraint(t, z, step)?);
                let size = largest(&system.slope_of_x(t, z)?).max(F::one());
                if hidden.is_nan() || hidden > size * tolerance.max(F::epsilon().sqrt()) {
                    return inconsistent("in the derivative of the constraint", hidden);
                }
            }
        }
    }
    Ok(())
}

/// Newton's method for the algebraic variables alone; `None` if it does not converge
fn solve_for_algebraic<F: IntegrateFloat>(
    part: &mut dyn FnMut(&Array1<F>) -> IntegrateResult<Array1<F>>,
    z: &Array1<F>,
    n_x: usize,
    settings: &Settings<F>,
) -> IntegrateResult<Option<Array1<F>>> {
    let mut z = z.clone();
    let still = Array1::zeros(z.len() - n_x);
    let mut last = F::infinity();
    for _ in 0..50 {
        let value = part(&z)?;
        let y = z.slice(s![n_x..]).to_owned();
        let mut of_y = |y: &Array1<F>| {
            let mut at = z.clone();
            at.slice_mut(s![n_x..]).assign(y);
            part(&at)
        };
        let Ok(matrix) = careful_differences(&mut of_y, &y, &still, F::zero(), settings) else {
            return Ok(None);
        };
        let Some(lu) = Lu::new(matrix) else {
            return Ok(None);
        };
        let change = lu.solve(&value);
        let size = largest(&change);
        if !size.is_finite() {
            return Ok(None);
        }
        z.slice_mut(s![n_x..]).scaled_add(-F::one(), &change);
        let small = settings.atol.max(settings.rtol * largest(&y)) * real(1e-3);
        if size <= small && size >= last * real(0.1) || size == F::zero() {
            return Ok(Some(z));
        }
        last = size;
    }
    Ok(None)
}

/// `y' = -(∂g/∂y)⁻¹ (∂g/∂t + ∂g/∂x f)`
fn slope_of_algebraic<F: IntegrateFloat>(
    system: &mut SemiExplicit<'_, F>,
    t: F,
    z: &Array1<F>,
    length: F,
    settings: &Settings<F>,
) -> IntegrateResult<Array1<F>> {
    let n_x = system.n_x;
    let change = system.hidden_constraint(t, z, length * F::epsilon().cbrt())?;
    let y = z.slice(s![n_x..]).to_owned();
    let mut of_y = |y: &Array1<F>| {
        let mut at = z.clone();
        at.slice_mut(s![n_x..]).assign(y);
        system.constraint(t, &at)
    };
    let still = Array1::zeros(y.len());
    let matrix = careful_differences(&mut of_y, &y, &still, F::zero(), settings)?;
    let slope = Lu::new(matrix).map(|lu| -lu.solve(&change));
    Ok(slope
        .filter(|slope| slope.iter().all(|v| v.is_finite()))
        .unwrap_or(still))
}

/// The nearest state with `g(t, x, y) = 0`, or the nearest algebraic variables where they suffice
///
/// Newton's method with corrections of the smallest Euclidean norm
pub(crate) fn project<F: IntegrateFloat>(
    g: Equations<'_, F>,
    t: F,
    x: &Array1<F>,
    y: &Array1<F>,
    tolerance: F,
) -> IntegrateResult<(Array1<F>, Array1<F>)> {
    let n_x = x.len();
    let settings = Settings {
        rtol: real(1e-6),
        atol: real(1e-9),
        first_step: None,
        max_step: None,
        min_step: None,
        max_steps: 0,
        max_order: None,
    };
    let mut part = |z: &Array1<F>| {
        let (x, y) = z.view().split_at(scirs2_core::ndarray::Axis(0), n_x);
        Ok(g(t, x, y))
    };
    let mut z: Array1<F> = x.iter().chain(y).copied().collect();
    let still = Array1::zeros(z.len());
    let norm = |v: &Array1<F>| v.iter().map(|v| *v * *v).sum::<F>().sqrt();
    let mut value = part(&z)?;
    for _ in 0..50 {
        if norm(&value) <= tolerance {
            return Ok((z.slice(s![..n_x]).to_owned(), z.slice(s![n_x..]).to_owned()));
        }
        let matrix = careful_differences(&mut part, &z, &still, F::zero(), &settings)?;
        let of_y = matrix.slice(s![.., n_x..]);
        let regular = (of_y.nrows() == of_y.ncols())
            .then(|| Lu::new(of_y.to_owned()))
            .flatten()
            .filter(Lu::is_regular);
        let mut change = Array1::zeros(z.len());
        match regular {
            Some(lu) => change.slice_mut(s![n_x..]).assign(&lu.solve(&value)),
            None => {
                let Some(lu) = Lu::new(matrix.dot(&matrix.t())).filter(Lu::is_regular) else {
                    break;
                };
                change.assign(&matrix.t().dot(&lu.solve(&value)));
            }
        }
        // Shorter steps where the full one does not help
        let mut length = F::one();
        loop {
            let mut next = z.clone();
            next.scaled_add(-length, &change);
            let next_value = part(&next)?;
            if norm(&next_value) < norm(&value) {
                z = next;
                value = next_value;
                break;
            }
            length *= real(0.5);
            if length < real(1e-6) {
                return Err(not_projected(norm(&value)));
            }
        }
    }
    Err(not_projected(norm(&value)))
}

fn not_projected<F: IntegrateFloat>(size: F) -> IntegrateError {
    IntegrateError::ComputationError(format!(
        "Failed to project the state onto the constraints. Residual: {size}"
    ))
}

/// Change the variables whose derivatives do not occur in the equations so that these hold
fn consistent_algebraic<F: IntegrateFloat>(
    system: &mut Implicit<'_, F>,
    t: F,
    y0: Array1<F>,
    slope: &Array1<F>,
    settings: &Settings<F>,
) -> IntegrateResult<Array1<F>> {
    let (mut y, mut yp) = (y0.clone(), slope.clone());
    let tolerance = settings.scale(&y, &y) * real::<F>(1e-3);
    for _ in 0..50 {
        let value = system.residual(t, &y, &yp)?;
        let (by_y, mut matrix) = system.jacobians(t, &y, &yp, F::zero(), settings)?;
        let algebraic: Vec<usize> = (0..y.len())
            .filter(|j| matrix.column(*j).iter().all(|v| *v == F::zero()))
            .collect();
        if algebraic.is_empty() {
            return Ok(y0);
        }
        for &j in &algebraic {
            matrix.column_mut(j).assign(&by_y.column(j));
        }
        let Some(lu) = Lu::new(matrix).filter(Lu::is_regular) else {
            return Ok(y0);
        };
        let change = lu.solve(&value);
        if change.iter().any(|v| !v.is_finite()) {
            return Ok(y0);
        }
        yp = yp - &change;
        for &j in &algebraic {
            y[j] -= change[j];
            yp[j] = slope[j];
        }
        if algebraic.iter().all(|j| change[*j].abs() <= tolerance[*j]) {
            return Ok(y);
        }
    }
    Ok(y0)
}

/// Solve `F(t, y, y') = 0`; also gives `y'` at the times of the result
pub(crate) fn solve_implicit_system<F: IntegrateFloat>(
    system: &dyn ImplicitDAESystem<F>,
    t_span: [F; 2],
    mut y0: Array1<F>,
    yp0: Array1<F>,
    options: &DAEOptions<F>,
    integrator: Integrator,
) -> IntegrateResult<(DAEResult<F>, Vec<Array1<F>>)> {
    same_length("The initial derivatives", yp0.len(), y0.len())?;
    let direction = if t_span[0] <= t_span[1] {
        F::one()
    } else {
        -F::one()
    };
    let span = t_span.map(|t| t * direction);
    let length = span[1] - span[0];
    let settings = settings(options);
    let mut system = Implicit {
        system,
        direction,
        index: vec![1; y0.len()],
        evaluations: 0,
    };
    let mut slope = yp0 * direction;
    if length > F::zero() {
        system.index = indices(&mut system, span[0], &y0, &slope, length, &settings)?;
        if classify(&system.index) == DAEIndex::Index1 {
            y0 = consistent_algebraic(&mut system, span[0], y0, &slope, &settings)?;
            // The derivatives of algebraic variables are not in the equations, so the given ones
            // may be anything.
            slope = initial_slope(&mut system, span[0], &y0, length, &settings)?;
        }
    }
    let index = classify(&system.index);
    let (mut trajectory, method) = run(&mut system, span, y0, slope, &settings, index, integrator)?;
    let slopes = std::mem::take(&mut trajectory.yp)
        .into_iter()
        .map(|slope| slope * direction)
        .collect();
    let result = trajectory.into_result(method, options.max_steps);
    let result = DAEResult {
        t: result.t.iter().map(|t| *t * direction).collect(),
        y: vec![Array1::zeros(0); result.y.len()],
        x: result.y,
        success: result.success,
        message: result.message,
        n_eval: system.evaluations,
        n_constraint_eval: 0,
        n_steps: result.n_steps,
        n_accepted: result.n_accepted,
        n_rejected: result.n_rejected,
        n_lu: result.n_lu,
        n_jac: result.n_jac,
        method,
        dae_type: DAEType::FullyImplicit,
        index,
    };
    Ok((result, slopes))
}

pub(crate) fn solve_implicit<F: IntegrateFloat>(
    equations: Equations<'_, F>,
    t_span: [F; 2],
    y0: Array1<F>,
    yp0: Array1<F>,
    options: &DAEOptions<F>,
    integrator: Integrator,
) -> IntegrateResult<DAEResult<F>> {
    let system = Residual {
        equations,
        n: y0.len(),
    };
    solve_implicit_system(&system, t_span, y0, yp0, options, integrator).map(|(result, _)| result)
}
