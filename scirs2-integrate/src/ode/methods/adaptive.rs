//! Adaptive ODE solver methods
//!
//! This module implements adaptive methods for solving ODEs,
//! including Dormand-Prince (RK45), Bogacki-Shampine (RK23),
//! and Dormand-Prince 8th order (DOP853) methods.

use crate::common::IntegrateFloat;
use crate::error::IntegrateResult;
use crate::ode::engine::explicit::{adapt, Control};
use crate::ode::engine::{in_forward_time, real, Interval};
use crate::ode::types::{ODEMethod, ODEOptions, ODEResult};
use scirs2_core::ndarray::{Array1, ArrayView1};

/// Dormand & Prince, "A family of embedded Runge-Kutta formulae", J. Comput. Appl. Math. 6, 1980
const RK45_C: [f64; 7] = [0.0, 0.2, 0.3, 0.8, 8.0 / 9.0, 1.0, 1.0];

/// The last row gives the solution of order 5, at which the last stage is evaluated.
const RK45_A: [[f64; 7]; 7] = [
    [0.0; 7],
    [0.2, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
    [3.0 / 40.0, 9.0 / 40.0, 0.0, 0.0, 0.0, 0.0, 0.0],
    [44.0 / 45.0, -56.0 / 15.0, 32.0 / 9.0, 0.0, 0.0, 0.0, 0.0],
    [
        19372.0 / 6561.0,
        -25360.0 / 2187.0,
        64448.0 / 6561.0,
        -212.0 / 729.0,
        0.0,
        0.0,
        0.0,
    ],
    [
        9017.0 / 3168.0,
        -355.0 / 33.0,
        46732.0 / 5247.0,
        49.0 / 176.0,
        -5103.0 / 18656.0,
        0.0,
        0.0,
    ],
    [
        35.0 / 384.0,
        0.0,
        500.0 / 1113.0,
        125.0 / 192.0,
        -2187.0 / 6784.0,
        11.0 / 84.0,
        0.0,
    ],
];

/// Solution of order 5 minus that of order 4
const RK45_E: [f64; 7] = [
    35.0 / 384.0 - 5179.0 / 57600.0,
    0.0,
    500.0 / 1113.0 - 7571.0 / 16695.0,
    125.0 / 192.0 - 393.0 / 640.0,
    -2187.0 / 6784.0 + 92097.0 / 339200.0,
    11.0 / 84.0 - 187.0 / 2100.0,
    -1.0 / 40.0,
];

const RK23_C: [f64; 4] = [0.0, 0.5, 0.75, 1.0];

const RK23_A: [[f64; 4]; 4] = [
    [0.0; 4],
    [0.5, 0.0, 0.0, 0.0],
    [0.0, 0.75, 0.0, 0.0],
    [2.0 / 9.0, 1.0 / 3.0, 4.0 / 9.0, 0.0],
];

/// Solution of order 2 minus that of order 3
const RK23_E: [f64; 4] = [5.0 / 72.0, -1.0 / 12.0, -1.0 / 9.0, 0.125];

/// The slopes at all stages of an explicit method
fn stages<F: IntegrateFloat, const N: usize>(
    f: &impl Fn(F, ArrayView1<F>) -> Array1<F>,
    t: F,
    y: &Array1<F>,
    h: F,
    c: &[f64; N],
    a: &[[f64; N]; N],
) -> Vec<Array1<F>> {
    let mut k = Vec::with_capacity(N);
    for (c, row) in c.iter().zip(a) {
        let at = advance(y, h, row, &k);
        k.push(f(t + real::<F>(*c) * h, at.view()));
    }
    k
}

/// `y + h Σ weightᵢ kᵢ`
fn advance<F: IntegrateFloat>(y: &Array1<F>, h: F, weights: &[f64], k: &[Array1<F>]) -> Array1<F> {
    let mut sum = y.clone();
    for (weight, k) in weights.iter().zip(k) {
        if *weight != 0.0 {
            sum.scaled_add(h * real(*weight), k);
        }
    }
    sum
}

/// The largest error relative to the tolerances; not a number if any is none
pub(super) fn largest_error<F: IntegrateFloat>(
    error: &Array1<F>,
    y: &Array1<F>,
    y_new: &Array1<F>,
    opts: &ODEOptions<F>,
) -> F {
    let mut largest = F::zero();
    for ((error, a), b) in error.iter().zip(y).zip(y_new) {
        let scale = opts.atol + opts.rtol * a.abs().max(b.abs());
        // Zero errors are fine even without a tolerance.
        let size = if *error == F::zero() {
            F::zero()
        } else {
            (*error / scale).abs()
        };
        if size.is_nan() {
            return size;
        }
        largest = largest.max(size);
    }
    largest
}

/// Solve ODE using the Dormand-Prince method (RK45)
///
/// This is an adaptive step size method based on embedded Runge-Kutta formulas.
/// It uses a 5th-order method with a 4th-order error estimate.
///
/// # Arguments
///
/// * `f` - ODE function dy/dt = f(t, y)
/// * `t_span` - Time span [t_start, t_end], which may run backward
/// * `y0` - Initial condition
/// * `opts` - Solver options
///
/// # Returns
///
/// The solution as an ODEResult or an error
#[allow(dead_code)]
pub fn rk45_method<F, Func>(
    f: Func,
    t_span: [F; 2],
    y0: Array1<F>,
    opts: ODEOptions<F>,
) -> IntegrateResult<ODEResult<F>>
where
    F: IntegrateFloat,
    Func: Fn(F, ArrayView1<F>) -> Array1<F>,
{
    if t_span[0] > t_span[1] {
        return in_forward_time(&f, t_span, |f, t_span| rk45_method(f, t_span, y0, opts));
    }
    let interval = Interval::new(t_span, opts.min_step, opts.max_step)?;
    let h0 = opts.h0.unwrap_or((t_span[1] - t_span[0]) / real(100.0));
    let control = Control {
        alpha: real::<F>(0.2),
        beta: F::zero(),
        safety: real(0.9),
        smallest: real(0.2),
        largest: real(5.0),
    };
    let mut trajectory = adapt(&interval, y0, h0, opts.max_steps, &control, |t, y, h| {
        let k = stages(&f, t, y, h, &RK45_C, &RK45_A);
        let y_new = advance(y, h, &RK45_A[6], &k);
        let error = advance(&Array1::zeros(y.len()), h, &RK45_E, &k);
        let error = largest_error(&error, y, &y_new, &opts);
        Ok((y_new, error))
    })?;
    trajectory.n_eval = 7 * (trajectory.accepted + trajectory.rejected);
    Ok(trajectory.into_result(ODEMethod::RK45, opts.max_steps))
}

/// Solve ODE using the Bogacki-Shampine method (RK23)
///
/// This is an adaptive step size method based on embedded Runge-Kutta
/// formulas. It uses the Bogacki & Shampine (1989) 3(2) pair: a 3rd-order
/// solution is advanced at every step, with a 2nd-order embedded solution
/// used purely for error estimation (local extrapolation). The method has
/// the "first same as last" (FSAL) property: the 4th stage is evaluated at
/// the accepted 3rd-order solution, so the embedded error estimate comes at
/// the cost of only one extra function evaluation per step. Step sizes are
/// chosen with a PI (proportional-integral) controller.
///
/// # Arguments
///
/// * `f` - ODE function dy/dt = f(t, y)
/// * `t_span` - Time span [t_start, t_end], which may run backward
/// * `y0` - Initial condition
/// * `opts` - Solver options
///
/// # Returns
///
/// The solution as an ODEResult or an error
///
/// # References
///
/// P. Bogacki, L.F. Shampine, "A 3(2) Pair of Runge-Kutta Formulas",
/// Appl. Math. Lett. Vol. 2, No. 4, pp. 321-325, 1989.
#[allow(dead_code)]
pub fn rk23_method<F, Func>(
    f: Func,
    t_span: [F; 2],
    y0: Array1<F>,
    opts: ODEOptions<F>,
) -> IntegrateResult<ODEResult<F>>
where
    F: IntegrateFloat,
    Func: Fn(F, ArrayView1<F>) -> Array1<F>,
{
    if t_span[0] > t_span[1] {
        return in_forward_time(&f, t_span, |f, t_span| rk23_method(f, t_span, y0, opts));
    }
    let interval = Interval::new(t_span, opts.min_step, opts.max_step)?;
    let h0 = opts.h0.unwrap_or((t_span[1] - t_span[0]) / real(100.0));
    let control = Control {
        alpha: real::<F>(1.0 / 3.0),
        beta: real(0.08),
        safety: real(0.9),
        smallest: real(0.2),
        largest: real(10.0),
    };
    let mut trajectory = adapt(&interval, y0, h0, opts.max_steps, &control, |t, y, h| {
        let k = stages(&f, t, y, h, &RK23_C, &RK23_A);
        let y_new = advance(y, h, &RK23_A[3], &k);
        let error = advance(&Array1::zeros(y.len()), h, &RK23_E, &k);
        let error = largest_error(&error, y, &y_new, &opts);
        Ok((y_new, error))
    })?;
    trajectory.n_eval = 4 * (trajectory.accepted + trajectory.rejected);
    Ok(trajectory.into_result(ODEMethod::RK23, opts.max_steps))
}

/// Number of stages used to advance the DOP853 solution.
///
/// The reference `dop853.f`/`dop853_coefficients.py` tableau has 16 rows:
/// 12 stages for the main 8th/5th/3rd order solution and error estimate,
/// a 13th "first same as last" (FSAL) stage, and 3 more stages used only to
/// build a dense-output (continuous extension) interpolant. Neither error
/// estimator weight vector (`DOP853_E5`, the `E3` derived from
/// `DOP853_B`) has a nonzero coefficient on the FSAL stage, and this
/// crate's ODE solver contract reconstructs dense/continuous output
/// externally (see `ode::utils::dense_output::DenseSolution`, built via
/// cubic Hermite interpolation over the returned samples) rather than
/// through a per-step interpolant -- exactly the same contract already
/// used by `rk45_method` in this file. The FSAL and dense-output-only
/// stages are therefore omitted here as genuinely unneeded evaluations.
const DOP853_STAGES: usize = 12;

/// c_i: stage time fractions for the DOP853 tableau (Hairer, Nørsett &
/// Wanner, "Solving Ordinary Differential Equations I", 2nd ed.).
const DOP853_C: [f64; 12] = [
    0.0,
    0.05260015195876773,
    0.0789002279381516,
    0.1183503419072274,
    0.2816496580927726,
    0.3333333333333333,
    0.25,
    0.3076923076923077,
    0.6512820512820513,
    0.6,
    0.8571428571428571,
    1.0,
];

/// a_{i,j} strictly-lower-triangular stage coefficients. Row `i` (0-indexed)
/// holds the weights on stages `1..=i` used to build stage `i+1`'s
/// argument; row 0 (stage 1, always `f(t, y)`) needs no combination.
const DOP853_A: [[f64; 12]; 12] = [
    [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
    [
        0.05260015195876773,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
    ],
    [
        0.0197250569845379,
        0.0591751709536137,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
    ],
    [
        0.02958758547680685,
        0.0,
        0.08876275643042054,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
    ],
    [
        0.2413651341592667,
        0.0,
        -0.8845494793282861,
        0.924834003261792,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
    ],
    [
        0.037037037037037035,
        0.0,
        0.0,
        0.17082860872947386,
        0.12546768756682242,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
    ],
    [
        0.037109375,
        0.0,
        0.0,
        0.17025221101954405,
        0.06021653898045596,
        -0.017578125,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
    ],
    [
        0.03709200011850479,
        0.0,
        0.0,
        0.17038392571223998,
        0.10726203044637328,
        -0.015319437748624402,
        0.008273789163814023,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
    ],
    [
        0.6241109587160757,
        0.0,
        0.0,
        -3.3608926294469414,
        -0.868219346841726,
        27.59209969944671,
        20.154067550477894,
        -43.48988418106996,
        0.0,
        0.0,
        0.0,
        0.0,
    ],
    [
        0.47766253643826434,
        0.0,
        0.0,
        -2.4881146199716677,
        -0.590290826836843,
        21.230051448181193,
        15.279233632882423,
        -33.28821096898486,
        -0.020331201708508627,
        0.0,
        0.0,
        0.0,
    ],
    [
        -0.9371424300859873,
        0.0,
        0.0,
        5.186372428844064,
        1.0914373489967295,
        -8.149787010746927,
        -18.52006565999696,
        22.739487099350505,
        2.4936055526796523,
        -3.0467644718982196,
        0.0,
        0.0,
    ],
    [
        2.273310147516538,
        0.0,
        0.0,
        -10.53449546673725,
        -2.0008720582248625,
        -17.9589318631188,
        27.94888452941996,
        -2.8589982771350235,
        -8.87285693353063,
        12.360567175794303,
        0.6433927460157636,
        0.0,
    ],
];

/// b_i: 8th-order solution weights.
const DOP853_B: [f64; 12] = [
    0.054293734116568765,
    0.0,
    0.0,
    0.0,
    0.0,
    4.450312892752409,
    1.8915178993145003,
    -5.801203960010585,
    0.3111643669578199,
    -0.1521609496625161,
    0.20136540080403034,
    0.04471061572777259,
];

/// 5th-order error-estimator weights (`err5 = dot(K, E5)`).
const DOP853_E5: [f64; 12] = [
    0.01312004499419488,
    0.0,
    0.0,
    0.0,
    0.0,
    -1.2251564463762044,
    -0.4957589496572502,
    1.6643771824549864,
    -0.35032884874997366,
    0.3341791187130175,
    0.08192320648511571,
    -0.022355307863886294,
];

/// Tabulated adjustments turning the 8th-order weight vector `B` into the
/// secondary 3rd-order error-check weight vector `E3`: only 3 of the 12
/// stage weights differ between the two (Hairer, Nørsett & Wanner).
const DOP853_E3_ADJUST: [(usize, f64); 3] = [
    (0, 0.2440944881889764),
    (8, 0.7338466882816118),
    (11, 0.022058823529411766),
];

/// Solve ODE using the Dormand-Prince 8th order method (DOP853)
///
/// This is a high-accuracy adaptive step size method based on embedded
/// Runge-Kutta formulas: the full Hairer-Nørsett-Wanner 12-stage 8th-order
/// method, with a blended 5th/3rd-order embedded error estimate. The
/// blend combines a primary 5th-order error estimator with a secondary
/// 3rd-order check so that the estimate stays reliable even in the rare
/// case where the 5th-order estimator alone would (spuriously) nearly
/// vanish. Step sizes are chosen with the same PI-capable controller used
/// by [`rk23_method`], with the PI (history) term disabled by default to
/// match the reference implementation's own default (no Lund
/// stabilization for DOP853 unless explicitly requested).
///
/// # Arguments
///
/// * `f` - ODE function dy/dt = f(t, y)
/// * `t_span` - Time span [t_start, t_end], which may run backward
/// * `y0` - Initial condition
/// * `opts` - Solver options
///
/// # Returns
///
/// The solution as an ODEResult or an error
///
/// # References
///
/// E. Hairer, S.P. Nørsett, G. Wanner, "Solving Ordinary Differential
/// Equations I: Nonstiff Problems", 2nd ed., Springer, 1993, Section II.10.
#[allow(dead_code)]
pub fn dop853_method<F, Func>(
    f: Func,
    t_span: [F; 2],
    y0: Array1<F>,
    opts: ODEOptions<F>,
) -> IntegrateResult<ODEResult<F>>
where
    F: IntegrateFloat,
    Func: Fn(F, ArrayView1<F>) -> Array1<F>,
{
    if t_span[0] > t_span[1] {
        return in_forward_time(&f, t_span, |f, t_span| dop853_method(f, t_span, y0, opts));
    }
    let interval = Interval::new(t_span, opts.min_step, opts.max_step)?;
    let h0 = opts.h0.unwrap_or((t_span[1] - t_span[0]) / real(100.0));
    let control = Control {
        alpha: real::<F>(0.125),
        beta: F::zero(),
        safety: real(0.9),
        smallest: real(1.0 / 3.0),
        largest: real(6.0),
    };

    // Secondary 3rd-order check weight vector: E3 = B with 3 tabulated
    // adjustments (Hairer, Nørsett & Wanner).
    let mut e3 = DOP853_B;
    for &(idx, adjust) in DOP853_E3_ADJUST.iter() {
        e3[idx] -= adjust;
    }

    let mut trajectory = adapt(&interval, y0, h0, opts.max_steps, &control, |t, y, h| {
        let k = stages(&f, t, y, h, &DOP853_C, &DOP853_A);
        let y_new = advance(y, h, &DOP853_B, &k);

        // Blended 5th/3rd-order error estimate.
        let (mut err5, mut err3) = (F::zero(), F::zero());
        for i in 0..y.len() {
            let scale = opts.atol + opts.rtol * y[i].abs().max(y_new[i].abs());
            let weighted = |weights: &[f64]| {
                weights
                    .iter()
                    .zip(&k)
                    .filter(|(weight, _)| **weight != 0.0)
                    .map(|(weight, k)| real::<F>(*weight) * k[i])
                    .sum::<F>()
                    / scale
            };
            err5 += weighted(&DOP853_E5).powi(2);
            err3 += weighted(&e3).powi(2);
        }
        let denominator = err5 + real::<F>(0.01) * err3;
        let error = if denominator == F::zero() {
            F::zero()
        } else {
            h * err5 / (denominator * real(y.len() as f64)).sqrt()
        };
        Ok((y_new, error))
    })?;
    trajectory.n_eval = DOP853_STAGES * (trajectory.accepted + trajectory.rejected);
    Ok(trajectory.into_result(ODEMethod::DOP853, opts.max_steps))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Classical fixed-step convergence-order check: setting
    /// `min_step == max_step == h` pins every attempted step to exactly
    /// `h`, since these limits
    /// win regardless of what the adaptive controller's
    /// accept/reject decision would otherwise have chosen. A very loose
    /// tolerance guarantees every fixed-size step is accepted, so this
    /// isolates the raw Butcher tableau's truncation-error order: halving
    /// `h` should shrink the global error by ~2^order.
    #[test]
    fn rk23_empirical_convergence_order_is_three() {
        let k = 3.0_f64;
        let f =
            move |_t: f64, y: ArrayView1<f64>| -> Array1<f64> { Array1::from_vec(vec![-k * y[0]]) };
        let t_end = 1.0_f64;
        let y0 = 2.0_f64;
        let y_exact = y0 * (-k * t_end).exp();

        let mut prev_err: Option<f64> = None;
        let mut min_ratio = f64::INFINITY;
        let mut h = t_end / 8.0;
        for _ in 0..3 {
            let opts = ODEOptions {
                method: ODEMethod::RK23,
                rtol: 1.0,
                atol: 1.0,
                h0: Some(h),
                min_step: Some(h),
                max_step: Some(h),
                max_steps: 1_000_000,
                ..Default::default()
            };
            let result = rk23_method(f, [0.0, t_end], Array1::from_vec(vec![y0]), opts)
                .expect("RK23 fixed-step solve failed");
            assert!(
                result.success,
                "RK23 fixed-step integration did not complete"
            );
            let y_final = result.y.last().expect("empty result")[0];
            let err = (y_final - y_exact).abs();

            if let Some(prev) = prev_err {
                min_ratio = min_ratio.min(prev / err);
            }
            prev_err = Some(err);
            h /= 2.0;
        }

        // A genuine 3rd-order method shrinks the error by ~2^3=8x each
        // time h halves. Use a generous lower bound (5x) that a
        // mislabeled 1st-order Euler stand-in (ratio ~2x) cannot meet.
        assert!(
            min_ratio > 5.0,
            "RK23 empirical convergence order too low: min ratio={min_ratio} (expected ~8)"
        );
    }

    #[test]
    fn dop853_empirical_convergence_order_is_eight() {
        let k = 3.0_f64;
        let f =
            move |_t: f64, y: ArrayView1<f64>| -> Array1<f64> { Array1::from_vec(vec![-k * y[0]]) };
        let t_end = 1.0_f64;
        let y0 = 2.0_f64;
        let y_exact = y0 * (-k * t_end).exp();

        let mut prev_err: Option<f64> = None;
        let mut min_ratio = f64::INFINITY;
        let mut h = t_end / 2.0;
        for _ in 0..3 {
            let opts = ODEOptions {
                method: ODEMethod::DOP853,
                rtol: 1.0,
                atol: 1.0,
                h0: Some(h),
                min_step: Some(h),
                max_step: Some(h),
                max_steps: 1_000_000,
                ..Default::default()
            };
            let result = dop853_method(f, [0.0, t_end], Array1::from_vec(vec![y0]), opts)
                .expect("DOP853 fixed-step solve failed");
            assert!(
                result.success,
                "DOP853 fixed-step integration did not complete"
            );
            let y_final = result.y.last().expect("empty result")[0];
            let err = (y_final - y_exact).abs();

            if let Some(prev) = prev_err {
                min_ratio = min_ratio.min(prev / err);
            }
            prev_err = Some(err);
            h /= 2.0;
        }

        // A genuine 8th-order method shrinks the error by ~2^8=256x each
        // time h halves. Use a generous lower bound (50x).
        assert!(
            min_ratio > 50.0,
            "DOP853 empirical convergence order too low: min ratio={min_ratio} (expected ~256)"
        );
    }

    /// Cross-method agreement + sanity check directly at the method-function
    /// level (bypassing the public `solve_ivp` dispatcher): RK23 and DOP853
    /// must agree closely with the crate's existing RK45 on a nonlinear,
    /// non-constant-trajectory problem (Van der Pol oscillator).
    #[test]
    fn rk23_dop853_agree_with_rk45_van_der_pol() {
        let mu = 1.0_f64;
        let f = move |_t: f64, y: ArrayView1<f64>| -> Array1<f64> {
            Array1::from_vec(vec![y[1], mu * (1.0 - y[0] * y[0]) * y[1] - y[0]])
        };
        let y0 = Array1::from_vec(vec![0.5_f64, 0.0]);
        let t_span = [0.0_f64, 3.0];

        let opts_of = |method: ODEMethod| ODEOptions {
            method,
            rtol: 1e-10,
            atol: 1e-12,
            max_steps: 500_000,
            ..Default::default()
        };

        let rk45 = rk45_method(f, t_span, y0.clone(), opts_of(ODEMethod::RK45))
            .expect("RK45 Van der Pol solve failed");
        let rk23 = rk23_method(f, t_span, y0.clone(), opts_of(ODEMethod::RK23))
            .expect("RK23 Van der Pol solve failed");
        let dop853 = dop853_method(f, t_span, y0, opts_of(ODEMethod::DOP853))
            .expect("DOP853 Van der Pol solve failed");

        assert!(rk45.success && rk23.success && dop853.success);

        let y_rk45 = rk45.y.last().expect("empty result");
        let y_rk23 = rk23.y.last().expect("empty result");
        let y_dop853 = dop853.y.last().expect("empty result");

        for i in 0..2 {
            assert!(
                (y_rk23[i] - y_rk45[i]).abs() < 1e-5,
                "RK23 vs RK45 disagreement at index {i}: {} vs {}",
                y_rk23[i],
                y_rk45[i]
            );
            assert!(
                (y_dop853[i] - y_rk45[i]).abs() < 1e-5,
                "DOP853 vs RK45 disagreement at index {i}: {} vs {}",
                y_dop853[i],
                y_rk45[i]
            );
        }
    }
}
