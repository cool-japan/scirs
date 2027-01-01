//! ODE solver interface
//!
//! This module provides the main interface for solving ODEs.

use crate::common::IntegrateFloat;
use crate::error::{IntegrateError, IntegrateResult};
use crate::ode::engine::real;
use crate::ode::methods::{
    bdf_method, dop853_method, enhanced_bdf_method, enhanced_lsoda_method, euler_method,
    lsoda_method, radau_method, rk23_method, rk45_method, rk4_method,
};
use crate::ode::types::{MassMatrix, MassMatrixType, ODEMethod, ODEOptions, ODEResult};
use crate::ode::utils::dense_output::DenseSolution;
use crate::ode::utils::events::{
    EventAction, EventHandler, ODEOptionsWithEvents, ODEResultWithEvents,
};
use crate::ode::utils::interpolation::ContinuousOutputMethod;
use crate::ode::utils::mass_matrix;
use scirs2_core::ndarray::{Array1, ArrayView1};

/// Solve an initial value problem (IVP) for a system of ODEs.
///
/// This function solves a system of first-order ODEs of the form dy/dt = f(t, y),
/// given initial conditions y(t0) = y0.
///
/// # Arguments
///
/// * `f` - Function that computes the derivative dy/dt = f(t, y)
/// * `t_span` - The interval of integration [t0, tf]
/// * `y0` - Initial state
/// * `options` - Solver options (optional)
///
/// # Returns
///
/// Result containing the solution at different time points or an error
///
/// # Examples
///
/// ```
/// use scirs2_core::ndarray::{array, ArrayView1};
/// use scirs2_integrate::ode::{solve_ivp, ODEMethod, ODEOptions};
///
/// // Define ODE system: dy/dt = -y
/// let f = |_t: f64, y: ArrayView1<f64>| array![-y[0]];
///
/// // Solve the ODE
/// let result = solve_ivp(
///     f,
///     [0.0, 2.0],    // time span [t_start, t_end]
///     array![1.0],   // initial condition
///     Some(ODEOptions {
///         method: ODEMethod::RK45,
///         rtol: 1e-6,
///         atol: 1e-8,
///         ..Default::default()
///     }),
/// ).expect("Operation failed");
///
/// // Access the solution
/// let final_time = result.t.last().expect("Operation failed");
/// let final_value = result.y.last().expect("Operation failed")[0];
/// println!("y({}) = {}", final_time, final_value);
/// ```
///
/// # Mass Matrices
///
/// This function can also handle ODEs with mass matrices by specifying a mass matrix
/// in the options. For example:
///
/// ```
/// use scirs2_core::ndarray::{array, Array2, ArrayView1};
/// use scirs2_integrate::ode::{solve_ivp, ODEMethod, ODEOptions, MassMatrix};
///
/// // Define a constant mass matrix for the ODE system
/// let mut mass_matrix = Array2::<f64>::eye(2);
/// mass_matrix[[0, 1]] = 1.0; // Non-identity mass matrix
///
/// // Create the mass matrix specification
/// let mass = MassMatrix::constant(mass_matrix);
///
/// // Solve the ODE with mass matrix
/// let result = solve_ivp(
///     |_t: f64, y: ArrayView1<f64>| array![y[1], -y[0]],
///     [0.0, 10.0],    // time span [t_start, t_end]
///     array![1.0, 0.0],   // initial condition
///     Some(ODEOptions {
///         method: ODEMethod::Radau, // Use an implicit method for mass matrices
///         rtol: 1e-6,
///         atol: 1e-8,
///         mass_matrix: Some(mass),
///         ..Default::default()
///     }),
/// ).expect("Operation failed");
/// ```
#[allow(dead_code)]
pub fn solve_ivp<F, Func>(
    f: Func,
    t_span: [F; 2],
    y0: Array1<F>,
    options: Option<ODEOptions<F>>,
) -> IntegrateResult<ODEResult<F>>
where
    F: IntegrateFloat + std::iter::Sum + std::default::Default,
    Func: Fn(F, ArrayView1<F>) -> Array1<F> + Clone,
{
    let opts = options.unwrap_or_default();
    let Some(mass) = &opts.mass_matrix else {
        return dispatch(f, t_span, y0, opts);
    };
    mass_matrix::check_mass_compatibility(mass, t_span[0], y0.view())?;
    if mass.matrix_type == MassMatrixType::Identity {
        let opts = ODEOptions {
            mass_matrix: None,
            ..opts
        };
        return dispatch(f, t_span, y0, opts);
    }
    if matches!(
        opts.method,
        ODEMethod::Radau | ODEMethod::Bdf | ODEMethod::EnhancedBDF
    ) {
        return dispatch(f, t_span, y0, opts);
    }

    // The other methods need y' = M⁻¹ f(t, y).
    let mass = mass.clone();
    if let Some(matrix) = mass.evaluate(t_span[0], y0.view()) {
        if mass_matrix::is_singular(matrix.view(), None) {
            return Err(IntegrateError::ValueError(format!(
                "The mass matrix is singular. {:?} cannot solve such a problem; use Radau or Bdf",
                opts.method
            )));
        }
    }
    let solved_for_slope = move |t: F, y: ArrayView1<F>| -> Array1<F> {
        mass_matrix::solve_mass_system(&mass, t, y, f(t, y).view())
            .unwrap_or_else(|_| Array1::from_elem(y.len(), F::nan()))
    };
    let opts = ODEOptions {
        mass_matrix: None,
        ..opts
    };
    dispatch(solved_for_slope, t_span, y0, opts)
}

fn dispatch<F, Func>(
    f: Func,
    t_span: [F; 2],
    y0: Array1<F>,
    opts: ODEOptions<F>,
) -> IntegrateResult<ODEResult<F>>
where
    F: IntegrateFloat + std::iter::Sum + std::default::Default,
    Func: Fn(F, ArrayView1<F>) -> Array1<F>,
{
    // 1% of the interval
    let h0 = opts
        .h0
        .unwrap_or((t_span[1] - t_span[0]).abs() / F::from_f64(100.0).unwrap_or_else(F::one));
    // The former limit of the automatic methods was that much higher than that of the others.
    let more_steps = |opts: ODEOptions<F>| ODEOptions {
        max_steps: if opts.max_steps == 500 {
            1000
        } else {
            opts.max_steps
        },
        ..opts
    };
    match opts.method {
        ODEMethod::Euler => euler_method(f, t_span, y0, h0, opts),
        ODEMethod::RK4 => rk4_method(f, t_span, y0, h0, opts),
        ODEMethod::RK45 => rk45_method(f, t_span, y0, opts),
        ODEMethod::RK23 => rk23_method(f, t_span, y0, opts),
        ODEMethod::Bdf => bdf_method(f, t_span, y0, opts),
        ODEMethod::DOP853 => dop853_method(f, t_span, y0, opts),
        ODEMethod::Radau => radau_method(f, t_span, y0, opts),
        ODEMethod::LSODA => lsoda_method(f, t_span, y0, opts),
        ODEMethod::EnhancedLSODA => enhanced_lsoda_method(f, t_span, y0, more_steps(opts)),
        ODEMethod::EnhancedBDF => enhanced_bdf_method(f, t_span, y0, more_steps(opts)),
    }
}

/// Solve an initial value problem (IVP) for a system of ODEs with event detection.
///
/// This function solves a system of first-order ODEs of the form dy/dt = f(t, y)
/// with event detection capabilities. Events allow detecting when specific conditions
/// are met during integration (e.g., when a function crosses zero) and taking appropriate
/// actions (such as stopping the integration or recording the event).
///
/// # Arguments
///
/// * `f` - Function that computes the derivative dy/dt = f(t, y)
/// * `t_span` - The interval of integration [t0, tf]
/// * `y0` - Initial state
/// * `event_funcs` - Vector of functions that compute event conditions g(t, y)
///   An event occurs when g(t, y) crosses zero.
/// * `options` - Solver options with event specifications
///
/// # Returns
///
/// Result containing the solution at different time points, event information, and diagnostics
///
/// # Examples
///
/// ```
/// use scirs2_core::ndarray::{array, ArrayView1};
/// use scirs2_integrate::ode::{
///     solve_ivp_with_events, ODEMethod, ODEOptions
/// };
/// use scirs2_integrate::ode::utils::events::{
///     EventSpec, EventDirection, EventAction, ODEOptionsWithEvents
/// };
///
/// // Define ODE system: simple harmonic oscillator
/// // dy1/dt = y2
/// // dy2/dt = -y1
/// let f = |_t: f64, y: ArrayView1<f64>| array![y[1], -y[0]];
///
/// // Define event function: detect when y1 = 0 (crossing point)
/// let event_funcs = vec![
///     |_t: f64, y: ArrayView1<f64>| y[0]  // Event when y1 crosses zero
/// ];
///
/// // Define event specification
/// let event_specs = vec![
///     EventSpec {
///         id: "zero_crossing".to_string(),
///         direction: EventDirection::Both,
///         action: EventAction::Continue,
///         threshold: 1e-6,
///         max_count: None,
///         precise_time: true,
///     }
/// ];
///
/// // Create ODE options with events
/// let options = ODEOptionsWithEvents::new(
///     ODEOptions {
///         method: ODEMethod::RK45,
///         rtol: 1e-6,
///         atol: 1e-8,
///         dense_output: true,  // Enable dense output for precise event detection
///         ..Default::default()
///     },
///     event_specs,
/// );
///
/// // Solve the ODE with event detection
/// let result = solve_ivp_with_events(
///     f,
///     [0.0, 10.0],    // time span [t_start, t_end]
///     array![1.0, 0.0],   // initial condition
///     event_funcs,
///     options,
/// ).expect("Operation failed");
///
/// // Access the detected events
/// for event in result.events.events {
///     println!("Event at t = {}: y = {:?}", event.time, event.state);
/// }
/// ```
#[allow(dead_code)]
pub fn solve_ivp_with_events<F, Func, EventFunc>(
    f: Func,
    t_span: [F; 2],
    y0: Array1<F>,
    event_funcs: Vec<EventFunc>,
    options: ODEOptionsWithEvents<F>,
) -> IntegrateResult<ODEResultWithEvents<F>>
where
    F: IntegrateFloat + std::default::Default,
    Func: Fn(F, ArrayView1<F>) -> Array1<F> + Clone + 'static,
    EventFunc: Fn(F, ArrayView1<F>) -> F,
{
    if t_span[0] <= t_span[1] {
        return solve_forward_with_events(
            std::sync::Arc::new(f),
            t_span,
            y0,
            &event_funcs,
            options,
        );
    }

    // Backward in time: solve for s = -t.
    let mirrored = {
        let f = f.clone();
        std::sync::Arc::new(move |s: F, y: ArrayView1<F>| -f(-s, y))
    };
    let mut options = options;
    options.base_options.h0 = options.base_options.h0.map(|h| h.abs());
    let mass = options.base_options.mass_matrix.take();
    options.base_options.mass_matrix = mass.as_ref().map(MassMatrix::mirrored);
    let mirrored_events: Vec<_> = event_funcs
        .iter()
        .map(|g| move |s: F, y: ArrayView1<F>| g(-s, y))
        .collect();
    let span = [-t_span[0], -t_span[1]];
    let mut result = solve_forward_with_events(mirrored, span, y0, &mirrored_events, options)?;
    for t in &mut result.base_result.t {
        *t = -*t;
    }
    for event in &mut result.events.events {
        event.time = -event.time;
    }
    // The dense output needs increasing times.
    result.dense_output = result.dense_output.map(|dense| {
        DenseSolution::new(
            dense.t.iter().rev().map(|t| -*t).collect(),
            dense.y.into_iter().rev().collect(),
            dense
                .dydt
                .map(|slopes| slopes.into_iter().rev().map(|slope| -slope).collect()),
            Some(dense.method),
            None,
        )
    });
    Ok(result)
}

type Slope<F> = dyn Fn(F, ArrayView1<F>) -> Array1<F>;

fn solve_forward_with_events<F, EventFunc>(
    f: std::sync::Arc<Slope<F>>,
    t_span: [F; 2],
    y0: Array1<F>,
    event_funcs: &[EventFunc],
    options: ODEOptionsWithEvents<F>,
) -> IntegrateResult<ODEResultWithEvents<F>>
where
    F: IntegrateFloat + std::default::Default,
    EventFunc: Fn(F, ArrayView1<F>) -> F,
{
    let mut base_options = options.base_options;
    base_options.dense_output = true;
    let mass = base_options
        .mass_matrix
        .clone()
        .filter(|mass| mass.matrix_type != MassMatrixType::Identity);
    if mass.is_some() && base_options.max_step.is_none() {
        // Events are searched between the steps, so these must not be too long.
        base_options.max_step = Some((t_span[1] - t_span[0]) / real(100.0));
        base_options.max_steps = base_options.max_steps.saturating_add(100);
    }
    let mut result = solve_ivp(|t, y| f(t, y), t_span, y0, Some(base_options))?;

    let slopes = match &mass {
        None => result
            .t
            .iter()
            .zip(&result.y)
            .map(|(t, y)| f(*t, y.view()))
            .collect(),
        Some(mass) => result
            .t
            .iter()
            .zip(&result.y)
            .map(|(t, y)| mass_matrix::solve_mass_system(mass, *t, y.view(), f(*t, y.view()).view()))
            .collect::<IntegrateResult<Vec<_>>>()
            .ok()
            .filter(|slopes| slopes.iter().flatten().all(|v| v.is_finite()))
            // A singular mass matrix
            .unwrap_or_else(|| slopes_of_parabolas(&result.t, &result.y)),
    };
    let dense = DenseSolution::new(
        result.t.clone(),
        result.y.clone(),
        Some(slopes),
        Some(ContinuousOutputMethod::CubicHermite),
        None,
    );

    let mut event_handler = EventHandler::new(options.event_specs);
    event_handler.initialize(result.t[0], &result.y[0], event_funcs)?;
    for i in 1..result.t.len() {
        let action =
            event_handler.check_events(result.t[i], &result.y[i], Some(&dense), event_funcs)?;
        if action != EventAction::Stop {
            continue;
        }
        let last_event = event_handler.record.events.last().ok_or_else(|| {
            IntegrateError::ValueError("No event found for termination".to_string())
        })?;
        // The event lies between the points i - 1 and i.
        let close = real::<F>(1e-10);
        let reached = (result.t[i] - last_event.time).abs() < close;
        let kept = if reached { i + 1 } else { i };
        result.t.truncate(kept);
        result.y.truncate(kept);
        if !reached && (last_event.time - result.t[i - 1]).abs() > close {
            result.t.push(last_event.time);
            result.y.push(last_event.state.clone());
        }
        // Whatever happened after the event does not matter.
        result.success = true;
        result.message = Some("Integration stopped due to event".to_string());
        return Ok(ODEResultWithEvents::new(
            result,
            event_handler.record,
            Some(dense),
            true,
        ));
    }
    Ok(ODEResultWithEvents::new(
        result,
        event_handler.record,
        Some(dense),
        false,
    ))
}

/// The slope at each point of the parabola through it and its neighbours
fn slopes_of_parabolas<F: IntegrateFloat>(t: &[F], y: &[Array1<F>]) -> Vec<Array1<F>> {
    let n = t.len();
    let secant = |i: usize| (&y[i + 1] - &y[i]) / (t[i + 1] - t[i]);
    (0..n)
        .map(|i| match n {
            0 | 1 => Array1::zeros(y[i].len()),
            2 => secant(0),
            _ => {
                let j = i.clamp(1, n - 2);
                let (before, after) = (secant(j - 1), secant(j));
                let bend = (&after - &before) / (t[j + 1] - t[j - 1]);
                before + &(bend * (t[i] - t[j - 1] + t[i] - t[j]))
            }
        })
        .collect()
}
