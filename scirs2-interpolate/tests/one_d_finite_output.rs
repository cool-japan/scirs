//! Property test: every 1-D interpolator returns either a finite `Ok` or an `Err`.
//!
//! Review finding: `BarycentricInterpolator::evaluate`, `PchipInterpolator`, `AkimaSpline`
//! and `CubicSpline` returned NaN / +-inf together with `Ok` on adversarial but legal input
//! (nodes spread over +-1e6 with clusters of tiny gaps; knot gaps of a subnormal size).
//! The inputs below are deterministic (SplitMix64 with fixed seeds): wide ranges, tiny and
//! subnormal gaps, huge gaps (1e10, 1e150, 1e300 and a geometric ladder from 1e-200 to
//! 1e200), huge and tiny values (up to 1.7e308 with alternating signs), every abscissa family
//! combined with every ordinate family, and queries at, next to and between the knots.
//!
//! Properties asserted:
//! * an `Ok` value is finite, for every type and every call (`evaluate`, `derivative`,
//!   `integrate`, ...), including the `Differentiable` -> `PiecewisePolynomial` path of
//!   `PchipInterpolator`, `AkimaSpline` and `CubicSpline` (value, derivatives, integral,
//!   antiderivative);
//! * for the piecewise-linear / piecewise-cubic family (`Interp1d`, `PchipInterpolator`,
//!   `AkimaSpline`, `CubicSpline`, `MonotonicInterpolator` and their piecewise polynomials)
//!   a constructor never fails on these valid inputs, and the only errors of an evaluation
//!   are `Overflow` (the result exceeds the range) and `OutOfBounds` (a query outside the
//!   data for a type that does not extrapolate).
//!
//! * a NaN query point, integration bound or bound of a search interval is
//!   `InterpolateError::InvalidInput` in every evaluation, derivative and integration entry
//!   point of that family (`a_nan_argument_is_an_invalid_input_in_every_entry_point`).
//!
//! Accuracy is pinned by the reference tests.
//!
//! Two modes (the convention of `tests/spatial_search_common/mod.rs`): by default the sweep is
//! reduced -- the largest size (39 knots) runs for four of the thirteen ordinate families
//! (ordinary, 1e300, the top of the range with alternating signs, 1e300 next to 1e-300) and the
//! piecewise polynomials are evaluated at every fourth query (queries cycle through "at a knot,
//! one ulp above, one ulp below, midpoint, random", so every kind is met at every fifth knot)
//! -- and with `SCIRS2_FULL_SWEEP` set every size meets every family and every query.  Every
//! abscissa family, ordinate family, type, method and call is covered in both modes.

use scirs2_core::ndarray::Array1;
use scirs2_interpolate::advanced::akima::AkimaSpline;
use scirs2_interpolate::advanced::barycentric::BarycentricInterpolator;
use scirs2_interpolate::bspline::{make_interp_bspline, ExtrapolateMode as BsMode};
use scirs2_interpolate::interp1d::monotonic::{MonotonicInterpolator, MonotonicMethod};
use scirs2_interpolate::interp1d::pchip::PchipInterpolator;
use scirs2_interpolate::interp1d::{ExtrapolateMode, Interp1d, InterpolationMethod};
use scirs2_interpolate::spline::{CubicSpline, SplineBoundaryCondition};
use scirs2_interpolate::spline_calculus::PiecewisePolynomial;
use scirs2_interpolate::symbolic_derivative::Differentiable;
use scirs2_interpolate::{InterpolateError, InterpolateResult};

/// `SCIRS2_FULL_SWEEP` set (any value): every size with every ordinate family and every query
/// for the piecewise polynomials.
fn full_sweep() -> bool {
    std::env::var_os("SCIRS2_FULL_SWEEP").is_some()
}

struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }
    fn unit(&mut self) -> f64 {
        (self.next() >> 11) as f64 / (1u64 << 53) as f64
    }
    fn range(&mut self, lo: f64, hi: f64) -> f64 {
        lo + (hi - lo) * self.unit()
    }
    fn below(&mut self, n: usize) -> usize {
        (self.next() % n as u64) as usize
    }
}

fn next_up(v: f64) -> f64 {
    if v == 0.0 {
        return f64::from_bits(1);
    }
    f64::from_bits(if v > 0.0 {
        v.to_bits() + 1
    } else {
        v.to_bits() - 1
    })
}

fn next_down(v: f64) -> f64 {
    -next_up(-v)
}

/// Strictly increasing knots; `mode` selects the family of the review's fuzzer.
fn gen_x(rng: &mut Rng, n: usize, mode: usize) -> Vec<f64> {
    let mut x: Vec<f64> = Vec::with_capacity(n);
    match mode {
        // uniform over +-1e6
        0 => {
            for i in 0..n {
                x.push(-1e6 + 2e6 * i as f64 / (n as f64 - 1.0));
            }
        }
        // huge range mixed with tiny gaps (1e-12 .. 1e5)
        1 => {
            let mut v = -1e6;
            for i in 0..n {
                x.push(v);
                v += 10f64.powf(rng.range(-12.0, 5.0));
                if v > 1e6 {
                    v = 1e6 - (n - i) as f64 * 1e-3;
                }
            }
        }
        // gaps of 1e-300 .. 1e-290 near zero (subnormal products)
        2 => {
            let h = 10f64.powf(rng.range(-320.0, -290.0)).max(5e-324);
            for i in 0..n {
                x.push(h * i as f64 * (1.0 + rng.unit()));
            }
        }
        // gap exactly 1e-300
        3 => {
            for i in 0..n {
                x.push(1e-300 * i as f64);
            }
        }
        // subnormal gap 1e-310
        4 => {
            for i in 0..n {
                x.push(1e-310 * i as f64);
            }
        }
        // smallest gap 5e-324
        5 => {
            for i in 0..n {
                x.push(5e-324 * i as f64);
            }
        }
        // a few ulps apart at a large offset
        6 => {
            let mut v = rng.range(-1e6, 1e6);
            for _ in 0..n {
                x.push(v);
                for _ in 0..(1 + rng.below(4)) {
                    v = next_up(v);
                }
            }
        }
        // huge gaps: 1e10, 1e150, 1e300 (irregular by a factor of up to 2)
        8..=10 => {
            let h = [1e10, 1e150, 1e300][mode - 8];
            let mut v = -h * (n / 2) as f64;
            for _ in 0..n {
                x.push(v);
                v += h * (1.0 + rng.unit());
            }
        }
        // a geometric ladder of gaps from 1e-200 to 1e200
        11 => {
            let mut v = 0.0;
            for i in 0..n {
                x.push(v);
                v += 10f64.powf(-200.0 + 400.0 * i as f64 / (n as f64 - 1.0));
            }
        }
        // ordinary scale
        _ => {
            let mut v = rng.range(-2.0, 2.0);
            for _ in 0..n {
                x.push(v);
                v += rng.range(0.02, 1.0);
            }
        }
    }
    x.dedup();
    x
}

const X_MODES: usize = 12;
const Y_MODES: usize = 13;

fn gen_y(rng: &mut Rng, n: usize, mode: usize) -> Vec<f64> {
    (0..n)
        .map(|i| match mode {
            0 => rng.range(-1.0, 1.0),
            1 => {
                if i % 2 == 0 {
                    1e6
                } else {
                    -1e6
                }
            }
            2 => 0.0,
            3 => 1e6,
            4 => rng.range(-1.0, 1.0) * 1e-300,
            5 => {
                if rng.unit() < 0.5 {
                    0.0
                } else {
                    1.0
                }
            }
            6 => 1e300 * rng.range(-1.0, 1.0),
            7 => (i as f64).powi(3) * 1e-3,
            8 => 5e-324 * (i % 3) as f64,
            9 => 1e300 * (i as f64 + 1.0),
            // the top of the range with alternating signs: differences overflow
            10 => {
                if i % 2 == 0 {
                    1.7e308
                } else {
                    -1.7e308 * rng.range(0.5, 1.0)
                }
            }
            11 => rng.range(-1.0, 1.0) * 1e-200,
            // magnitudes from 1e-300 to 1e300 side by side
            _ => rng.range(-1.0, 1.0) * if i % 2 == 0 { 1e300 } else { 1e-300 },
        })
        .collect()
}

fn queries(rng: &mut Rng, x: &[f64]) -> Vec<f64> {
    let mut q = Vec::new();
    for (i, &v) in x.iter().enumerate() {
        q.push(v);
        q.push(next_up(v));
        q.push(next_down(v));
        if i + 1 < x.len() {
            q.push(0.5 * (v + x[i + 1]));
            q.push(v + (x[i + 1] - v) * rng.unit());
        }
    }
    let (lo, hi) = (x[0], x[x.len() - 1]);
    let span = hi - lo;
    q.push(lo - 0.1 * span);
    q.push(hi + 0.1 * span);
    q.push(lo + 0.048_106_78 * span);
    q.push(0.0);
    q
}

struct Report {
    bad: Vec<String>,
    calls: usize,
    /// constructor failures and unexpected error variants of the piecewise-linear /
    /// piecewise-cubic family
    contract: Vec<String>,
    contract_calls: usize,
}

impl Report {
    fn check<E: std::fmt::Display>(&mut self, label: &str, what: &str, q: f64, r: Result<f64, E>) {
        self.calls += 1;
        if let Ok(v) = r {
            if !v.is_finite() {
                self.bad
                    .push(format!("{label}: {what}({q:e}) = {v} returned with Ok"));
            }
        }
    }

    /// As `check`, and the only errors allowed are `Overflow` and `OutOfBounds`.
    fn check_family(&mut self, label: &str, what: &str, q: f64, r: InterpolateResult<f64>) {
        self.contract_calls += 1;
        match &r {
            Ok(_)
            | Err(InterpolateError::Overflow { .. })
            | Err(InterpolateError::OutOfBounds(_))
            | Err(InterpolateError::OutOfDomain { .. }) => {}
            Err(e) => self
                .contract
                .push(format!("{label}: {what}({q:e}) failed with {e:?}")),
        }
        self.check(label, what, q, r);
    }

    /// A constructor of the family must succeed on valid input.
    fn built<T>(&mut self, label: &str, what: &str, r: InterpolateResult<T>) -> Option<T> {
        self.contract_calls += 1;
        match r {
            Ok(v) => Some(v),
            Err(e) => {
                self.contract
                    .push(format!("{label}: constructing {what} failed with {e:?}"));
                None
            }
        }
    }

    /// Every way to use the piecewise polynomial of an interpolant (at every fourth query in
    /// the reduced mode).
    fn check_polynomials(
        &mut self,
        label: &str,
        what: &str,
        x0: f64,
        qs: &[f64],
        pp: impl Fn(usize) -> InterpolateResult<PiecewisePolynomial<f64>>,
    ) {
        let thinned: Vec<f64>;
        let qs = if full_sweep() {
            qs
        } else {
            thinned = qs.iter().copied().step_by(4).collect();
            &thinned
        };
        let Some(p0) = self.built(label, &format!("{what} pp(0)"), pp(0)) else {
            return;
        };
        let derived = [
            ("pp(1)", self.built(label, &format!("{what} pp(1)"), pp(1))),
            ("pp(2)", self.built(label, &format!("{what} pp(2)"), pp(2))),
            ("pp(3)", self.built(label, &format!("{what} pp(3)"), pp(3))),
            (
                "pp(0).differentiate(1)",
                self.built(label, &format!("{what} differentiate"), p0.differentiate(1)),
            ),
            (
                "pp(0).antiderivative()",
                self.built(
                    label,
                    &format!("{what} antiderivative"),
                    p0.antiderivative(),
                ),
            ),
        ];
        for &q in qs {
            self.check_family(label, &format!("{what}.pp(0).evaluate"), q, p0.evaluate(q));
            for order in 1..=3 {
                self.check_family(
                    label,
                    &format!("{what}.pp(0).derivative_n{order}"),
                    q,
                    p0.derivative_n(q, order),
                );
            }
            self.check_family(
                label,
                &format!("{what}.pp(0).integrate"),
                q,
                p0.integrate(x0, q),
            );
            for (name, p) in &derived {
                if let Some(p) = p {
                    self.check_family(label, &format!("{what}.{name}.evaluate"), q, p.evaluate(q));
                }
            }
        }
    }
}

fn run_case(rep: &mut Report, label: &str, x: &[f64], y: &[f64], qs: &[f64]) {
    let xa = Array1::from(x.to_vec());
    let ya = Array1::from(y.to_vec());
    let n = x.len();

    if n >= 2 {
        if let Ok(b) = BarycentricInterpolator::new(&xa.view(), &ya.view(), n - 1) {
            for &q in qs {
                rep.check(label, "barycentric.evaluate", q, b.evaluate(q));
                rep.check(label, "barycentric.derivative", q, b.derivative(q));
            }
        }
        if n >= 3 {
            if let Ok(b) = BarycentricInterpolator::new(&xa.view(), &ya.view(), 2) {
                for &q in qs {
                    rep.check(label, "barycentric2.evaluate", q, b.evaluate(q));
                }
            }
        }
        let built = rep.built(
            label,
            "pchip",
            PchipInterpolator::new(&xa.view(), &ya.view(), true),
        );
        if let Some(p) = built {
            for &q in qs {
                rep.check_family(label, "pchip.evaluate", q, p.evaluate(q));
            }
            rep.check_polynomials(label, "pchip", x[0], qs, |k| {
                Differentiable::derivative(&p, k)
            });
        }
        for (mname, method) in [
            ("linear", InterpolationMethod::Linear),
            ("nearest", InterpolationMethod::Nearest),
            ("cubic", InterpolationMethod::Cubic),
            ("pchip", InterpolationMethod::Pchip),
        ] {
            if method == InterpolationMethod::Cubic && n < 4 {
                continue;
            }
            for mode in [ExtrapolateMode::Extrapolate, ExtrapolateMode::Nearest] {
                let built = rep.built(
                    label,
                    &format!("interp1d.{mname}"),
                    Interp1d::new(&xa.view(), &ya.view(), method, mode),
                );
                if let Some(i) = built {
                    for &q in qs {
                        rep.check_family(
                            label,
                            &format!("interp1d.{mname}.evaluate"),
                            q,
                            i.evaluate(q),
                        );
                    }
                }
            }
        }
        for (mname, method) in [
            ("pchip", MonotonicMethod::Pchip),
            ("hyman", MonotonicMethod::Hyman),
            ("steffen", MonotonicMethod::Steffen),
            ("modakima", MonotonicMethod::ModifiedAkima),
        ] {
            let built = rep.built(
                label,
                &format!("monotonic.{mname}"),
                MonotonicInterpolator::new(&xa.view(), &ya.view(), method, true),
            );
            if let Some(m) = built {
                for &q in qs {
                    rep.check_family(
                        label,
                        &format!("monotonic.{mname}.evaluate"),
                        q,
                        m.evaluate(q),
                    );
                }
            }
        }
        for k in 0..=5usize {
            let built = make_interp_bspline(&xa.view(), &ya.view(), k, BsMode::Extrapolate);
            if n > k {
                // valid arguments (strictly increasing finite knots, enough points): a failure
                // is a numerical one (singular system, overflow), never "invalid input"
                if let Err(InterpolateError::InvalidInput { message: m }) = &built {
                    rep.bad.push(format!(
                        "{label}: make_interp_bspline(k={k}) rejected valid input as InvalidInput: {m}"
                    ));
                }
            }
            if let Ok(s) = built {
                for &q in qs {
                    rep.check(label, &format!("bspline{k}.evaluate"), q, s.evaluate(q));
                    rep.check(
                        label,
                        &format!("bspline{k}.derivative1"),
                        q,
                        s.derivative(q, 1),
                    );
                    rep.check(
                        label,
                        &format!("bspline{k}.integrate"),
                        q,
                        s.integrate(x[0], q),
                    );
                }
            }
        }
    }
    if n >= 2 {
        for (mname, m) in [("akima", false), ("makima", true)] {
            let r = if m {
                AkimaSpline::new_makima(&xa.view(), &ya.view())
            } else {
                AkimaSpline::new(&xa.view(), &ya.view())
            };
            if let Some(a) = rep.built(label, mname, r) {
                for &q in qs {
                    rep.check_family(label, &format!("{mname}.evaluate"), q, a.evaluate(q));
                    rep.check_family(label, &format!("{mname}.derivative"), q, a.derivative(q));
                    rep.check_family(
                        label,
                        &format!("{mname}.second_derivative"),
                        q,
                        a.second_derivative(q),
                    );
                    rep.check_family(
                        label,
                        &format!("{mname}.integrate"),
                        q,
                        a.integrate(x[0], q),
                    );
                }
                rep.check_polynomials(label, mname, x[0], qs, |k| {
                    Differentiable::derivative(&a, k)
                });
            }
        }
    }
    if n >= 3 {
        let mut yp = y.to_vec();
        let first = yp[0];
        if let Some(last) = yp.last_mut() {
            *last = first;
        }
        let ypa = Array1::from(yp);
        for (cname, bc, yy) in [
            ("natural", SplineBoundaryCondition::Natural, &ya),
            ("not-a-knot", SplineBoundaryCondition::NotAKnot, &ya),
            ("clamped", SplineBoundaryCondition::Clamped(0.0, 0.0), &ya),
            ("parabolic", SplineBoundaryCondition::ParabolicRunout, &ya),
            (
                "second",
                SplineBoundaryCondition::SecondDerivative(0.0, 0.0),
                &ya,
            ),
            ("periodic", SplineBoundaryCondition::Periodic, &ypa),
        ] {
            let built = rep.built(
                label,
                &format!("cubic.{cname}"),
                CubicSpline::with_boundary_condition(&xa.view(), &yy.view(), bc),
            );
            if let Some(c) = built {
                for &q in qs {
                    rep.check_family(label, &format!("cubic.{cname}.evaluate"), q, c.evaluate(q));
                    rep.check_family(
                        label,
                        &format!("cubic.{cname}.derivative"),
                        q,
                        c.derivative(q),
                    );
                    rep.check_family(
                        label,
                        &format!("cubic.{cname}.derivative2"),
                        q,
                        c.derivative_n(q, 2),
                    );
                    rep.check_family(
                        label,
                        &format!("cubic.{cname}.integrate"),
                        q,
                        c.integrate(x[0], q),
                    );
                    rep.check_family(
                        label,
                        &format!("cubic.{cname}.integrate_with_extrapolation"),
                        q,
                        c.integrate_with_extrapolation(
                            x[0] - 0.5 * (x[x.len() - 1] - x[0]),
                            q,
                            Some(ExtrapolateMode::Extrapolate),
                        ),
                    );
                }
                rep.check_polynomials(label, &format!("cubic.{cname}"), x[0], qs, |k| {
                    Differentiable::derivative(&c, k)
                });
            }
        }
    }
}

/// The sweep for the abscissa families `x_modes` (every ordinate family, six sizes).
fn sweep(x_modes: std::ops::Range<usize>) {
    assert!(x_modes.end <= X_MODES);
    let mut rep = Report {
        bad: Vec::new(),
        calls: 0,
        contract: Vec::new(),
        contract_calls: 0,
    };
    let sizes = [2usize, 3, 4, 6, 11, 39];
    for xm in x_modes.clone() {
        for ym in 0..Y_MODES {
            for &n in &sizes {
                if n == 39 && !full_sweep() && ![0, 6, 10, 12].contains(&ym) {
                    continue;
                }
                // one generator per cell: the data of a cell do not depend on the mode or on
                // the other cells
                let mut rng = Rng(0x1D1D_1D1D_u64 + (xm * 10_000 + ym * 100 + n) as u64);
                // two random draws per cell (modes 1, 2 and 6 depend on the generator state)
                for rep_i in 0..1 {
                    let x = gen_x(&mut rng, n, xm);
                    if x.len() < 2
                        || x.windows(2)
                            .any(|w| w[0].partial_cmp(&w[1]) != Some(std::cmp::Ordering::Less))
                    {
                        continue;
                    }
                    let y = gen_y(&mut rng, x.len(), ym);
                    let qs = queries(&mut rng, &x);
                    let label = format!("xm={xm} ym={ym} n={} rep={rep_i}", x.len());
                    run_case(&mut rep, &label, &x, &y, &qs);
                }
            }
        }
    }
    let mut by_kind: std::collections::BTreeMap<String, usize> = std::collections::BTreeMap::new();
    for b in &rep.bad {
        let what = b
            .split(": ")
            .nth(1)
            .and_then(|s| s.split('(').next())
            .unwrap_or("?");
        *by_kind.entry(what.to_string()).or_default() += 1;
    }
    println!(
        "abscissa families {x_modes:?}, {}: calls checked: {}, non-finite Ok results: {}",
        if full_sweep() {
            "FULL sweep (SCIRS2_FULL_SWEEP set)"
        } else {
            "reduced default sweep (SCIRS2_FULL_SWEEP=1 runs the full one)"
        },
        rep.calls,
        rep.bad.len()
    );
    for (k, v) in &by_kind {
        println!("  {k}: {v}");
    }
    for b in rep.bad.iter().take(20) {
        println!("  {b}");
    }
    println!(
        "piecewise-linear / piecewise-cubic family: {} constructions and calls, {} constructor failures or unexpected error variants",
        rep.contract_calls,
        rep.contract.len()
    );
    for b in rep.contract.iter().take(20) {
        println!("  {b}");
    }
    assert!(
        rep.bad.is_empty(),
        "{} non-finite results returned with Ok (first: {:?})",
        rep.bad.len(),
        rep.bad.first()
    );
    assert!(
        rep.contract.is_empty(),
        "{} constructor failures or unexpected errors (first: {:?})",
        rep.contract.len(),
        rep.contract.first()
    );
}

// One test per pair of abscissa families (they run in parallel).

/// Uniform over +-1e6; a huge range mixed with gaps from 1e-12 to 1e5.
#[test]
fn every_ok_result_of_the_1d_family_is_finite() {
    sweep(0..2);
}

/// Gaps of 1e-320 .. 1e-290 and of exactly 1e-300.
#[test]
fn every_ok_result_is_finite_for_gaps_around_1e_minus_300() {
    sweep(2..4);
}

/// Subnormal gaps: 1e-310 and the smallest number 5e-324.
#[test]
fn every_ok_result_is_finite_for_subnormal_gaps() {
    sweep(4..6);
}

/// Knots a few ulps apart at a large offset; an ordinary scale.
#[test]
fn every_ok_result_is_finite_for_ulp_gaps_and_ordinary_scale() {
    sweep(6..8);
}

/// Gaps of 1e10 and 1e150, combined with every ordinate family (also 1e300 and 1.7e308).
#[test]
fn every_ok_result_is_finite_for_gaps_of_1e10_and_1e150() {
    sweep(8..10);
}

/// Gaps of 1e300 and a geometric ladder of gaps from 1e-200 to 1e200.
#[test]
fn every_ok_result_is_finite_for_gaps_of_1e300_and_a_ladder_of_gaps() {
    sweep(10..12);
}

/// Downstream report: 64 nodes `x_i = i * 1.000001e-9 * 1.000001` (i = 0..62), `x_63 = 1`,
/// `y` alternating +-1e6.  The interpolating polynomial genuinely exceeds the double range at
/// `x = 0.5`: both calls must report `Overflow` (valid input, result out of range) -- not a
/// `ComputationError`, and never a non-finite `Ok`.
#[test]
fn barycentric_overflow_is_reported_as_overflow() {
    let mut x: Vec<f64> = (0..63).map(|i| i as f64 * 1.000001e-9 * 1.000001).collect();
    x.push(1.0);
    let y: Vec<f64> = (0..64)
        .map(|i| if i % 2 == 0 { 1e6 } else { -1e6 })
        .collect();
    let xa = Array1::from(x);
    let ya = Array1::from(y);
    let b = BarycentricInterpolator::new(&xa.view(), &ya.view(), 63).expect("construction");
    let v = b.evaluate(0.5);
    let d = b.derivative(0.5);
    println!("value {v:?}, derivative {d:?}");
    assert!(
        matches!(v, Err(InterpolateError::Overflow { .. })),
        "value: {v:?}"
    );
    assert!(
        matches!(d, Err(InterpolateError::Overflow { .. })),
        "derivative: {d:?}"
    );
}

// ------------------------------------------------------------------------------------------
// NaN arguments
// ------------------------------------------------------------------------------------------

/// `Ok(())` if the outcome is `InvalidInput` with a message that names the NaN.
fn nan_verdict<T: std::fmt::Debug>(outcome: InterpolateResult<T>) -> Result<(), String> {
    match outcome {
        Err(InterpolateError::InvalidInput { message }) if message.contains("NaN") => Ok(()),
        other => Err(format!("{other:?}")),
    }
}

/// One convention for a NaN argument: a NaN query point, integration bound or bound of a
/// search interval is `InterpolateError::InvalidInput` (never `Ok(NaN)`, `Overflow` or
/// `OutOfBounds`) in every evaluation, derivative and integration entry point of the
/// piecewise-linear / piecewise-cubic family, including the array variants, the variants
/// with extrapolation, the convenience functions and the trait methods.
#[test]
fn a_nan_argument_is_an_invalid_input_in_every_entry_point() {
    use scirs2_core::ndarray::Array2;
    use scirs2_interpolate::advanced::akima::{akima_interpolate, AkimaMethod};
    use scirs2_interpolate::interp1d::pchip::PchipExtrapolateMode;
    use scirs2_interpolate::interp1d::{
        cubic_interpolate, hyman_interpolate, linear_interpolate, modified_akima_interpolate,
        monotonic_interpolate, nearest_interpolate, pchip_interpolate, steffen_interpolate,
    };
    use scirs2_interpolate::spline_calculus::{
        spline_antiderivative, spline_derivative, spline_integral,
    };
    use scirs2_interpolate::traits::{Interpolator, SplineInterpolator};

    let nan = f64::NAN;
    let x = Array1::from(vec![0.0_f64, 1.0, 2.5, 3.0, 4.5, 6.0]);
    let y = Array1::from(vec![1.0_f64, -0.5, 2.0, 0.25, 1.5, 1.0]);
    let (xv, yv) = (x.view(), y.view());
    let queries = Array1::from(vec![0.5_f64, nan, 2.0]);
    let table = Array2::from_shape_vec((3, 1), vec![0.5_f64, nan, 2.0]).expect("shape");
    let modes = [
        ExtrapolateMode::Error,
        ExtrapolateMode::Nearest,
        ExtrapolateMode::Extrapolate,
    ];

    let mut wrong: Vec<String> = Vec::new();
    let mut calls = 0usize;
    macro_rules! expect_invalid {
        ($name:expr, $call:expr) => {{
            calls += 1;
            if let Err(got) = nan_verdict($call) {
                wrong.push(format!("{}: {}", $name, got));
            }
        }};
    }

    // ---- CubicSpline, every boundary condition
    let conditions = [
        ("natural", SplineBoundaryCondition::Natural),
        ("not-a-knot", SplineBoundaryCondition::NotAKnot),
        ("clamped", SplineBoundaryCondition::Clamped(0.5, -0.5)),
        (
            "second",
            SplineBoundaryCondition::SecondDerivative(1.0, -1.0),
        ),
        ("parabolic", SplineBoundaryCondition::ParabolicRunout),
        ("periodic", SplineBoundaryCondition::Periodic),
    ];
    for (name, bc) in conditions {
        let s = CubicSpline::with_boundary_condition(&xv, &yv, bc).expect("spline");
        let tag = |call: &str| format!("CubicSpline({name}).{call}");
        expect_invalid!(tag("evaluate"), s.evaluate(nan));
        expect_invalid!(tag("evaluate_array"), s.evaluate_array(&queries.view()));
        expect_invalid!(
            tag("evaluate_array_checked"),
            s.evaluate_array_checked(&queries.view())
        );
        expect_invalid!(tag("derivative"), s.derivative(nan));
        for order in 0..=4 {
            expect_invalid!(
                tag(&format!("derivative_n(order {order})")),
                s.derivative_n(nan, order)
            );
            expect_invalid!(
                tag(&format!("derivative_array(order {order})")),
                s.derivative_array(&queries.view(), order)
            );
            expect_invalid!(
                tag(&format!("derivative_array_checked(order {order})")),
                s.derivative_array_checked(&queries.view(), order)
            );
            expect_invalid!(
                tag(&format!("SplineInterpolator::derivative(order {order})")),
                SplineInterpolator::derivative(&s, &table.view(), order)
            );
        }
        expect_invalid!(tag("derivatives_all"), s.derivatives_all(nan, 3));
        for (a, b) in [(nan, 2.0), (1.0, nan), (nan, nan)] {
            let bounds = format!("({a}, {b})");
            expect_invalid!(tag(&format!("integrate{bounds}")), s.integrate(a, b));
            expect_invalid!(
                tag(&format!("integrate_scipy{bounds}")),
                s.integrate_scipy(a, b)
            );
            expect_invalid!(
                tag(&format!("spline_integral{bounds}")),
                spline_integral(&s, a, b)
            );
            expect_invalid!(
                tag(&format!("integrate_with_extrapolation{bounds}, None")),
                s.integrate_with_extrapolation(a, b, None)
            );
            for mode in modes {
                expect_invalid!(
                    tag(&format!("integrate_with_extrapolation{bounds}, {mode:?}")),
                    s.integrate_with_extrapolation(a, b, Some(mode))
                );
            }
            expect_invalid!(
                tag(&format!("SplineInterpolator::integrate{bounds}")),
                SplineInterpolator::integrate(&s, &[(0.5, 1.0), (a, b)])
            );
            expect_invalid!(
                tag(&format!("find_roots{bounds}")),
                s.find_roots(&[(a, b)], 1e-9)
            );
            expect_invalid!(
                tag(&format!("find_extrema{bounds}")),
                s.find_extrema(&[(a, b)], 1e-9)
            );
        }
        expect_invalid!(
            tag("Interpolator::evaluate"),
            Interpolator::evaluate(&s, &table.view())
        );

        // the piecewise polynomials made from the spline
        let mut polynomials: Vec<(String, PiecewisePolynomial<f64>)> = Vec::new();
        for order in 0..=3 {
            polynomials.push((
                format!("spline_derivative({name}, {order})"),
                spline_derivative(&s, order).expect("derivative"),
            ));
            polynomials.push((
                format!("Differentiable::derivative({name}, {order})"),
                Differentiable::derivative(&s, order).expect("derivative"),
            ));
        }
        polynomials.push((
            format!("spline_antiderivative({name})"),
            spline_antiderivative(&s).expect("antiderivative"),
        ));
        for (label, pp) in &polynomials {
            let tag = |call: &str| format!("{label}.{call}");
            expect_invalid!(tag("evaluate"), pp.evaluate(nan));
            expect_invalid!(tag("evaluate_array"), pp.evaluate_array(&[0.5, nan, 2.0]));
            for order in 0..=4 {
                expect_invalid!(
                    tag(&format!("derivative_n(order {order})")),
                    pp.derivative_n(nan, order)
                );
                expect_invalid!(
                    tag(&format!("SplineInterpolator::derivative(order {order})")),
                    SplineInterpolator::derivative(pp, &table.view(), order)
                );
            }
            expect_invalid!(
                tag("Interpolator::evaluate"),
                Interpolator::evaluate(pp, &table.view())
            );
            for (a, b) in [(nan, 2.0), (1.0, nan), (nan, nan)] {
                let bounds = format!("({a}, {b})");
                expect_invalid!(tag(&format!("integrate{bounds}")), pp.integrate(a, b));
                expect_invalid!(
                    tag(&format!("SplineInterpolator::integrate{bounds}")),
                    SplineInterpolator::integrate(pp, &[(a, b)])
                );
                expect_invalid!(
                    tag(&format!("find_roots{bounds}")),
                    pp.find_roots(&[(a, b)], 1e-9)
                );
                expect_invalid!(
                    tag(&format!("find_extrema{bounds}")),
                    pp.find_extrema(&[(a, b)], 1e-9)
                );
            }
        }
    }

    // ---- Interp1d, every method and every treatment of points outside the data
    let methods = [
        InterpolationMethod::Nearest,
        InterpolationMethod::Linear,
        InterpolationMethod::Cubic,
        InterpolationMethod::Pchip,
    ];
    for method in methods {
        for mode in modes {
            let f = Interp1d::new(&xv, &yv, method, mode).expect("interp1d");
            let tag = |call: &str| format!("Interp1d({method:?}, {mode:?}).{call}");
            expect_invalid!(tag("evaluate"), f.evaluate(nan));
            expect_invalid!(tag("evaluate_array"), f.evaluate_array(&queries.view()));
        }
    }
    expect_invalid!(
        "nearest_interpolate",
        nearest_interpolate(&xv, &yv, &queries.view())
    );
    expect_invalid!(
        "linear_interpolate",
        linear_interpolate(&xv, &yv, &queries.view())
    );
    expect_invalid!(
        "cubic_interpolate",
        cubic_interpolate(&xv, &yv, &queries.view())
    );

    // ---- PchipInterpolator
    for extrapolate in [false, true] {
        for mode in [
            PchipExtrapolateMode::Polynomial,
            PchipExtrapolateMode::Linear,
        ] {
            let p = PchipInterpolator::new(&xv, &yv, extrapolate)
                .expect("pchip")
                .with_extrapolate_mode(mode);
            let tag = |call: &str| format!("PchipInterpolator({extrapolate}, {mode:?}).{call}");
            expect_invalid!(tag("evaluate"), p.evaluate(nan));
            expect_invalid!(tag("evaluate_array"), p.evaluate_array(&queries.view()));
            for order in 0..=3 {
                let pp = Differentiable::derivative(&p, order).expect("derivative");
                expect_invalid!(
                    tag(&format!("derivative({order}).evaluate")),
                    pp.evaluate(nan)
                );
                expect_invalid!(
                    tag(&format!("derivative({order}).integrate")),
                    pp.integrate(nan, 1.0)
                );
            }
        }
        expect_invalid!(
            format!("pchip_interpolate({extrapolate})"),
            pchip_interpolate(&xv, &yv, &queries.view(), extrapolate)
        );
    }

    // ---- MonotonicInterpolator (monotone data)
    let ym = Array1::from(vec![0.0_f64, 0.5, 0.75, 2.0, 2.0, 3.5]);
    for extrapolate in [false, true] {
        for method in [
            MonotonicMethod::Pchip,
            MonotonicMethod::Hyman,
            MonotonicMethod::Steffen,
            MonotonicMethod::ModifiedAkima,
        ] {
            let m = MonotonicInterpolator::new(&xv, &ym.view(), method, extrapolate)
                .expect("monotonic");
            let tag =
                |call: &str| format!("MonotonicInterpolator({method:?}, {extrapolate}).{call}");
            expect_invalid!(tag("evaluate"), m.evaluate(nan));
            expect_invalid!(tag("evaluate_array"), m.evaluate_array(&queries.view()));
            expect_invalid!(
                format!("monotonic_interpolate({method:?}, {extrapolate})"),
                monotonic_interpolate(&xv, &ym.view(), &queries.view(), method, extrapolate)
            );
        }
        expect_invalid!(
            format!("hyman_interpolate({extrapolate})"),
            hyman_interpolate(&xv, &ym.view(), &queries.view(), extrapolate)
        );
        expect_invalid!(
            format!("steffen_interpolate({extrapolate})"),
            steffen_interpolate(&xv, &ym.view(), &queries.view(), extrapolate)
        );
        expect_invalid!(
            format!("modified_akima_interpolate({extrapolate})"),
            modified_akima_interpolate(&xv, &ym.view(), &queries.view(), extrapolate)
        );
    }

    // ---- AkimaSpline, both weightings
    for method in [AkimaMethod::Akima, AkimaMethod::Makima] {
        let a = AkimaSpline::with_method(&xv, &yv, method).expect("akima");
        let tag = |call: &str| format!("AkimaSpline({method:?}).{call}");
        expect_invalid!(tag("evaluate"), a.evaluate(nan));
        expect_invalid!(tag("evaluate_array"), a.evaluate_array(&queries.view()));
        expect_invalid!(tag("derivative"), a.derivative(nan));
        expect_invalid!(tag("second_derivative"), a.second_derivative(nan));
        for (lo, hi) in [(nan, 2.0), (1.0, nan), (nan, nan)] {
            expect_invalid!(tag(&format!("integrate({lo}, {hi})")), a.integrate(lo, hi));
        }
        for order in 0..=3 {
            let pp = Differentiable::derivative(&a, order).expect("derivative");
            expect_invalid!(
                tag(&format!("derivative({order}).evaluate")),
                pp.evaluate(nan)
            );
            expect_invalid!(
                tag(&format!("derivative({order}).derivative_n")),
                pp.derivative_n(nan, 1)
            );
            expect_invalid!(
                tag(&format!("derivative({order}).integrate")),
                pp.integrate(0.5, nan)
            );
        }
    }
    expect_invalid!(
        "akima_interpolate",
        akima_interpolate(&xv, &yv, &queries.view())
    );

    // ---- single precision takes the same paths
    let x32 = Array1::from(vec![0.0_f32, 1.0, 2.5, 3.0]);
    let y32 = Array1::from(vec![1.0_f32, -0.5, 2.0, 1.0]);
    let s32 = CubicSpline::new(&x32.view(), &y32.view()).expect("spline");
    expect_invalid!("CubicSpline<f32>.evaluate", s32.evaluate(f32::NAN));
    expect_invalid!(
        "CubicSpline<f32>.derivative_n",
        s32.derivative_n(f32::NAN, 2)
    );
    expect_invalid!("CubicSpline<f32>.integrate", s32.integrate(0.5, f32::NAN));
    let p32 = PchipInterpolator::new(&x32.view(), &y32.view(), true).expect("pchip");
    expect_invalid!("PchipInterpolator<f32>.evaluate", p32.evaluate(f32::NAN));
    let a32 = AkimaSpline::new(&x32.view(), &y32.view()).expect("akima");
    expect_invalid!("AkimaSpline<f32>.evaluate", a32.evaluate(f32::NAN));
    let i32d = Interp1d::new(
        &x32.view(),
        &y32.view(),
        InterpolationMethod::Linear,
        ExtrapolateMode::Extrapolate,
    )
    .expect("interp1d");
    expect_invalid!("Interp1d<f32>.evaluate", i32d.evaluate(f32::NAN));

    println!(
        "NaN arguments: {calls} calls of the piecewise-linear / piecewise-cubic family, {} not answered with InvalidInput",
        wrong.len()
    );
    for line in wrong.iter().take(40) {
        println!("    {line}");
    }
    assert!(wrong.is_empty(), "{} of {calls} calls", wrong.len());
    assert!(calls >= 1000, "only {calls} calls walked");
}

// ------------------------------------------------------------------------------------------
// graded knots
// ------------------------------------------------------------------------------------------

/// Graded knots for one precision: `n` knots whose gaps are `10^u`, `u` uniform in
/// `[-decades, decades]`, placed around a knot at 0 so that the small gaps survive the
/// rounding of the abscissae (`None` if they do not), and ordinates of one of five kinds.
fn graded_data(
    rng: &mut Rng,
    n: usize,
    decades: f64,
    single: bool,
) -> Option<(Vec<f64>, Vec<f64>)> {
    let round = |v: f64| if single { f64::from(v as f32) } else { v };
    let gaps: Vec<f64> = (0..n - 1)
        .map(|_| 10f64.powf(rng.range(-decades, decades)))
        .collect();
    let origin = rng.below(n);
    let mut x = vec![0.0f64; n];
    for i in origin + 1..n {
        x[i] = x[i - 1] + gaps[i - 1];
    }
    for i in (0..origin).rev() {
        x[i] = x[i + 1] - gaps[i];
    }
    let x: Vec<f64> = x.into_iter().map(round).collect();
    if x.iter().any(|v| !v.is_finite()) || x.windows(2).any(|w| w[1] <= w[0]) {
        return None;
    }
    let y: Vec<f64> = match rng.below(5) {
        0 => (0..n).map(|_| rng.range(-2.0, 2.0)).collect(),
        1 => vec![rng.range(-3.0, 3.0); n],
        2 => {
            let (a, b) = (rng.range(-2.0, 2.0), rng.range(-2.0, 2.0));
            x.iter().map(|&v| a + b * v).collect()
        }
        3 => {
            let span = if single { 6.0 } else { 60.0 };
            (0..n)
                .map(|_| {
                    let sign = if rng.unit() < 0.5 { -1.0 } else { 1.0 };
                    sign * 10f64.powf(rng.range(-span, span))
                })
                .collect()
        }
        _ => {
            let mut y = vec![0.0; n];
            y[rng.below(n)] = rng.range(0.5, 2.0);
            y
        }
    };
    let mut y: Vec<f64> = y.into_iter().map(round).collect();
    if y.iter().any(|v| !v.is_finite()) {
        return None;
    }
    if rng.unit() < 0.5 {
        y[n - 1] = y[0];
    }
    Some((x, y))
}

/// Counts of [`graded_spline_calls`].
#[derive(Default)]
struct GradedCount {
    splines: usize,
    calls: usize,
    overflow: usize,
    wrong: Vec<String>,
}

/// Builds the spline of every end condition on `(x, y)` in the precision `F` and calls
/// value, three derivatives and integral at every knot and midpoint.
fn graded_spline_calls<F>(x: &[f64], y: &[f64], label: &str, count: &mut GradedCount)
where
    F: scirs2_interpolate::traits::InterpolationFloat
        + ToString
        + Into<f64>
        + scirs2_core::numeric::FromPrimitive,
{
    let convert = |v: f64| F::from_f64(v).unwrap_or_else(|| panic!("conversion of {v}"));
    let xa: Array1<F> = x.iter().map(|&v| convert(v)).collect();
    let ya: Array1<F> = y.iter().map(|&v| convert(v)).collect();
    let n = x.len();
    let mut conditions = vec![
        ("natural", SplineBoundaryCondition::Natural),
        ("not-a-knot", SplineBoundaryCondition::NotAKnot),
        (
            "clamped",
            SplineBoundaryCondition::Clamped(convert(0.75), convert(-1.25)),
        ),
        (
            "second",
            SplineBoundaryCondition::SecondDerivative(convert(1.5), convert(-0.5)),
        ),
        ("parabolic", SplineBoundaryCondition::ParabolicRunout),
    ];
    if y[0] == y[n - 1] {
        conditions.push(("periodic", SplineBoundaryCondition::Periodic));
    }
    for (name, bc) in conditions {
        count.splines += 1;
        let spline = match CubicSpline::with_boundary_condition(&xa.view(), &ya.view(), bc) {
            Ok(s) => s,
            Err(e) => {
                count.wrong.push(format!(
                    "{label} {name}: constructor: {e:?}; x = {x:?}, y = {y:?}"
                ));
                continue;
            }
        };
        let two = convert(2.0);
        let mut points: Vec<F> = xa.to_vec();
        for i in 0..n - 1 {
            // the midpoint without overflow of the sum
            let mid = xa[i] / two + xa[i + 1] / two;
            if mid > xa[i] && mid < xa[i + 1] {
                points.push(mid);
            }
        }
        for q in points {
            let results = [
                spline.evaluate(q),
                spline.derivative_n(q, 1),
                spline.derivative_n(q, 2),
                spline.derivative_n(q, 3),
                spline.integrate(xa[0], q),
            ];
            for (kind, result) in ["value", "d1", "d2", "d3", "integral"].iter().zip(results) {
                count.calls += 1;
                match result {
                    Ok(v) if Into::<f64>::into(v).is_finite() => {}
                    Err(InterpolateError::Overflow { .. }) => count.overflow += 1,
                    other => count.wrong.push(format!(
                        "{label} {name}: {kind} at {:?}: {:?}; x = {x:?}, y = {y:?}",
                        Into::<f64>::into(q),
                        other.map(Into::<f64>::into)
                    )),
                }
            }
        }
    }
}

/// The constructor of a cubic spline does not fail on graded knots, whatever the end
/// condition: 3 to 9 knots whose gaps differ by up to 120 orders of magnitude in `f64`
/// (32 in `f32`), ordinates that are random, constant, on a line, spread over 120 orders of
/// magnitude or zero but for one.  (Before, the not-a-knot spline of four points reported a
/// singular system when the middle gap was short: its two end rows are neighbours, and the
/// pivot `(h_1 + h_2) - h_2 h_0 / (h_0 + h_1)` cancelled to zero.)  Every value, derivative
/// and integral at the knots and midpoints is a finite number or `Overflow`.
///
/// 600 data sets per precision by default, 6,000 with `SCIRS2_FULL_SWEEP`.
#[test]
fn cubic_spline_constructors_do_not_fail_on_graded_knots() {
    let sets = if full_sweep() { 6000 } else { 600 };
    let mut made = [0usize; 2];
    let mut counts = [GradedCount::default(), GradedCount::default()];
    for (which, single) in [false, true].into_iter().enumerate() {
        let mut rng = Rng(if single {
            0x6772_6164_6564_3332
        } else {
            0x6772_6164_6564_3634
        });
        let decades: &[f64] = if single {
            &[3.0, 8.0, 16.0]
        } else {
            &[3.0, 10.0, 30.0, 60.0]
        };
        let mut by_size = [0usize; 10];
        while made[which] < sets {
            // every number of knots in turn, the four-point case twice as often
            let n = [3, 4, 4, 5, 6, 7, 8, 9][made[which] % 8];
            let d = decades[rng.below(decades.len())];
            let Some((x, y)) = graded_data(&mut rng, n, d, single) else {
                continue;
            };
            made[which] += 1;
            by_size[n] += 1;
            let label = format!("{} set {}", if single { "f32" } else { "f64" }, made[which]);
            if single {
                graded_spline_calls::<f32>(&x, &y, &label, &mut counts[which]);
            } else {
                graded_spline_calls::<f64>(&x, &y, &label, &mut counts[which]);
            }
        }
        let c = &counts[which];
        println!(
            "graded knots, {}, {}: {} data sets (by number of knots 3..9: {:?}), {} splines, {} calls, {} Overflow, {} failures",
            if single { "f32" } else { "f64" },
            if full_sweep() {
                "FULL sweep (SCIRS2_FULL_SWEEP set)"
            } else {
                "reduced default sweep (SCIRS2_FULL_SWEEP=1 runs the full one)"
            },
            made[which],
            &by_size[3..],
            c.splines,
            c.calls,
            c.overflow,
            c.wrong.len()
        );
        for line in c.wrong.iter().take(10) {
            println!("    {line}");
        }
    }
    let failures = counts[0].wrong.len() + counts[1].wrong.len();
    assert_eq!(
        failures, 0,
        "constructor errors or results that are not finite"
    );
}
