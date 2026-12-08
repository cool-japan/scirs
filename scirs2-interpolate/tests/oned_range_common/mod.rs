//! Shared helpers of the `oned_range_*_reference` tests: the mapping from the method names of
//! the reference tables (`scripts/reference_values/gen_interpolate_oned_range.py`) to the public
//! API of the crate, exact power-of-two scaling, and the outcome tally.
//!
//! A "view" is one public way to obtain a quantity: e.g. the first derivative of a cubic spline
//! is `CubicSpline::derivative_n(q, 1)`, `spline_derivative(&s, 1)?.evaluate(q)`,
//! `Differentiable::derivative(&s, 1)?.evaluate(q)` and
//! `Differentiable::derivative(&s, 0)?.derivative_n(q, 1)`.  Every view of a quantity is held to
//! the same reference number.

#![allow(dead_code)]

use scirs2_core::ndarray::{Array1, ArrayView1};
use scirs2_interpolate::advanced::akima::AkimaSpline;
use scirs2_interpolate::interp1d::monotonic::{
    monotonic_interpolate, MonotonicInterpolator, MonotonicMethod,
};
use scirs2_interpolate::interp1d::pchip::{PchipExtrapolateMode, PchipInterpolator};
use scirs2_interpolate::interp1d::{
    cubic_interpolate, linear_interpolate, nearest_interpolate, pchip_interpolate, ExtrapolateMode,
    Interp1d, InterpolationMethod,
};
use scirs2_interpolate::spline::{CubicSpline, SplineBoundaryCondition};
use scirs2_interpolate::spline_calculus::{
    spline_antiderivative, spline_derivative, spline_integral, PiecewisePolynomial,
};
use scirs2_interpolate::symbolic_derivative::Differentiable;
use scirs2_interpolate::{InterpolateError, InterpolateResult};
use serde_json::Value;
use std::collections::BTreeMap;

pub type Eval = Box<dyn Fn(f64) -> InterpolateResult<f64>>;

/// A convenience function of the crate: `(x, y, x_new) -> values`.
type Convenience =
    fn(&ArrayView1<f64>, &ArrayView1<f64>, &ArrayView1<f64>) -> InterpolateResult<Array1<f64>>;

/// One public way to evaluate a quantity; `eval` is the construction error when the object
/// could not be built.
pub struct View {
    pub name: &'static str,
    pub eval: InterpolateResult<Eval>,
}

fn view<T: 'static>(
    name: &'static str,
    built: InterpolateResult<T>,
    f: impl Fn(&T, f64) -> InterpolateResult<f64> + 'static,
) -> View {
    View {
        name,
        eval: built.map(|obj| Box::new(move |q: f64| f(&obj, q)) as Eval),
    }
}

fn arr(v: &[f64]) -> Array1<f64> {
    Array1::from(v.to_vec())
}

fn interp1d(
    x: &[f64],
    y: &[f64],
    method: InterpolationMethod,
    mode: ExtrapolateMode,
) -> InterpolateResult<Interp1d<f64>> {
    Interp1d::new(&ArrayView1::from(x), &ArrayView1::from(y), method, mode)
}

fn cubic(
    method: &str,
    x: &[f64],
    y: &[f64],
    params: Option<(f64, f64)>,
) -> InterpolateResult<CubicSpline<f64>> {
    let (p0, p1) = params.unwrap_or((0.0, 0.0));
    let bc = match method {
        "natural" => SplineBoundaryCondition::Natural,
        "not-a-knot" => SplineBoundaryCondition::NotAKnot,
        "clamped" => SplineBoundaryCondition::Clamped(p0, p1),
        "clamped0" => SplineBoundaryCondition::Clamped(0.0, 0.0),
        "second" => SplineBoundaryCondition::SecondDerivative(p0, p1),
        "parabolic" => SplineBoundaryCondition::ParabolicRunout,
        "periodic" => SplineBoundaryCondition::Periodic,
        other => panic!("not a cubic spline method: {other}"),
    };
    CubicSpline::with_boundary_condition(&ArrayView1::from(x), &ArrayView1::from(y), bc)
}

fn akima(method: &str, x: &[f64], y: &[f64]) -> InterpolateResult<AkimaSpline<f64>> {
    if method == "makima" {
        AkimaSpline::new_makima(&ArrayView1::from(x), &ArrayView1::from(y))
    } else {
        AkimaSpline::new(&ArrayView1::from(x), &ArrayView1::from(y))
    }
}

fn pchip(x: &[f64], y: &[f64], extrapolate: bool) -> InterpolateResult<PchipInterpolator<f64>> {
    PchipInterpolator::new(&ArrayView1::from(x), &ArrayView1::from(y), extrapolate)
}

fn monotone_method(method: &str) -> MonotonicMethod {
    match method {
        "mono_pchip" => MonotonicMethod::Pchip,
        "hyman" => MonotonicMethod::Hyman,
        "steffen" => MonotonicMethod::Steffen,
        "modakima" => MonotonicMethod::ModifiedAkima,
        other => panic!("not a monotone method: {other}"),
    }
}

/// The piecewise polynomial of order `order` obtained through `Differentiable`.
fn pp_of<T: Differentiable<Derivative = PiecewisePolynomial<f64>>>(
    built: InterpolateResult<T>,
    order: usize,
) -> InterpolateResult<PiecewisePolynomial<f64>> {
    built.and_then(|obj| Differentiable::derivative(&obj, order))
}

/// Views of the piecewise polynomial `pp0` (the interpolant itself) for `quantity`.
fn pp_views(
    quantity: &str,
    x0: f64,
    pp0: impl Fn() -> InterpolateResult<PiecewisePolynomial<f64>>,
    out: &mut Vec<View>,
) {
    match quantity {
        "value" => out.push(view("pp(0).evaluate", pp0(), |p, q| p.evaluate(q))),
        "d1" => {
            out.push(view("pp(0).derivative_n(1)", pp0(), |p, q| {
                p.derivative_n(q, 1)
            }));
            out.push(view(
                "pp(0).differentiate(1).evaluate",
                pp0().and_then(|p| p.differentiate(1)),
                |p, q| p.evaluate(q),
            ));
        }
        "d2" => out.push(view("pp(0).derivative_n(2)", pp0(), |p, q| {
            p.derivative_n(q, 2)
        })),
        "d3" => out.push(view("pp(0).derivative_n(3)", pp0(), |p, q| {
            p.derivative_n(q, 3)
        })),
        "integral" => {
            out.push(view("pp(0).integrate", pp0(), move |p, q| {
                p.integrate(x0, q)
            }));
            out.push(view(
                "pp(0).antiderivative().evaluate",
                pp0().and_then(|p| p.antiderivative()),
                |p, q| p.evaluate(q),
            ));
        }
        other => panic!("unknown quantity {other}"),
    }
}

fn order_of(quantity: &str) -> usize {
    match quantity {
        "d1" => 1,
        "d2" => 2,
        "d3" => 3,
        _ => 0,
    }
}

/// Every public view of `quantity` for `method` on the data `(x, y)`.
pub fn views(
    method: &str,
    quantity: &str,
    x: &[f64],
    y: &[f64],
    params: Option<(f64, f64)>,
) -> Vec<View> {
    let x0 = x[0];
    let (xa, ya) = (arr(x), arr(y));
    let mut out = Vec::new();
    let convenience = |f: Convenience, name: &'static str| {
        let (xa, ya) = (xa.clone(), ya.clone());
        View {
            name,
            eval: Ok(Box::new(move |q: f64| {
                f(&xa.view(), &ya.view(), &ArrayView1::from(&[q][..])).map(|r| r[0])
            }) as Eval),
        }
    };
    match method {
        "linear" => {
            assert_eq!(quantity, "value");
            for (name, mode) in [
                ("Interp1d(Linear, Error)", ExtrapolateMode::Error),
                ("Interp1d(Linear, Nearest)", ExtrapolateMode::Nearest),
                (
                    "Interp1d(Linear, Extrapolate)",
                    ExtrapolateMode::Extrapolate,
                ),
            ] {
                out.push(view(
                    name,
                    interp1d(x, y, InterpolationMethod::Linear, mode),
                    |s, q| s.evaluate(q),
                ));
            }
            out.push(convenience(linear_interpolate, "linear_interpolate"));
        }
        "linear_extrapolate" => {
            assert_eq!(quantity, "value");
            out.push(view(
                "Interp1d(Linear, Extrapolate)",
                interp1d(
                    x,
                    y,
                    InterpolationMethod::Linear,
                    ExtrapolateMode::Extrapolate,
                ),
                |s, q| s.evaluate(q),
            ));
            out.push(convenience(linear_interpolate, "linear_interpolate"));
        }
        "nearest" => {
            assert_eq!(quantity, "value");
            out.push(view(
                "Interp1d(Nearest, Error)",
                interp1d(x, y, InterpolationMethod::Nearest, ExtrapolateMode::Error),
                |s, q| s.evaluate(q),
            ));
            out.push(convenience(nearest_interpolate, "nearest_interpolate"));
        }
        "catmull" => {
            assert_eq!(quantity, "value");
            out.push(view(
                "Interp1d(Cubic, Error)",
                interp1d(x, y, InterpolationMethod::Cubic, ExtrapolateMode::Error),
                |s, q| s.evaluate(q),
            ));
            out.push(convenience(cubic_interpolate, "cubic_interpolate"));
        }
        "pchip" => {
            if quantity == "value" {
                out.push(view(
                    "PchipInterpolator.evaluate",
                    pchip(x, y, false),
                    |s, q| s.evaluate(q),
                ));
                out.push(view(
                    "Interp1d(Pchip, Error)",
                    interp1d(x, y, InterpolationMethod::Pchip, ExtrapolateMode::Error),
                    |s, q| s.evaluate(q),
                ));
                let (xb, yb) = (xa.clone(), ya.clone());
                out.push(View {
                    name: "pchip_interpolate",
                    eval: Ok(Box::new(move |q: f64| {
                        pchip_interpolate(
                            &xb.view(),
                            &yb.view(),
                            &ArrayView1::from(&[q][..]),
                            false,
                        )
                        .map(|r| r[0])
                    }) as Eval),
                });
            } else if quantity != "integral" {
                let order = order_of(quantity);
                out.push(view(
                    "Differentiable::derivative(k).evaluate",
                    pp_of(pchip(x, y, false), order),
                    |p, q| p.evaluate(q),
                ));
            }
            pp_views(quantity, x0, || pp_of(pchip(x, y, false), 0), &mut out);
        }
        "pchip_linear" => {
            assert_eq!(quantity, "value");
            out.push(view(
                "PchipInterpolator(extrapolate).evaluate",
                pchip(x, y, true),
                |s, q| s.evaluate(q),
            ));
        }
        "pchip_poly" => {
            assert_eq!(quantity, "value");
            out.push(view(
                "PchipInterpolator(Polynomial).evaluate",
                pchip(x, y, true)
                    .map(|p| p.with_extrapolate_mode(PchipExtrapolateMode::Polynomial)),
                |s, q| s.evaluate(q),
            ));
            out.push(view(
                "Interp1d(Pchip, Extrapolate)",
                interp1d(
                    x,
                    y,
                    InterpolationMethod::Pchip,
                    ExtrapolateMode::Extrapolate,
                ),
                |s, q| s.evaluate(q),
            ));
        }
        "akima" | "makima" => {
            let native = akima(method, x, y);
            match quantity {
                "value" => out.push(view("AkimaSpline.evaluate", native, |s, q| s.evaluate(q))),
                "d1" => out.push(view("AkimaSpline.derivative", native, |s, q| {
                    s.derivative(q)
                })),
                "d2" => out.push(view("AkimaSpline.second_derivative", native, |s, q| {
                    s.second_derivative(q)
                })),
                "integral" => out.push(view("AkimaSpline.integrate", native, move |s, q| {
                    s.integrate(x0, q)
                })),
                other => panic!("unknown quantity {other}"),
            }
            if quantity != "value" && quantity != "integral" {
                out.push(view(
                    "Differentiable::derivative(k).evaluate",
                    pp_of(akima(method, x, y), order_of(quantity)),
                    |p, q| p.evaluate(q),
                ));
            }
            pp_views(quantity, x0, || pp_of(akima(method, x, y), 0), &mut out);
        }
        "natural" | "not-a-knot" | "clamped" | "clamped0" | "second" | "parabolic" | "periodic" => {
            let native = cubic(method, x, y, params);
            match quantity {
                "value" => out.push(view("CubicSpline.evaluate", native, |s, q| s.evaluate(q))),
                "d1" | "d2" | "d3" => {
                    let order = order_of(quantity);
                    out.push(view("CubicSpline.derivative_n", native, move |s, q| {
                        s.derivative_n(q, order)
                    }));
                    out.push(view(
                        "spline_derivative(k).evaluate",
                        cubic(method, x, y, params).and_then(|s| spline_derivative(&s, order)),
                        |p, q| p.evaluate(q),
                    ));
                    out.push(view(
                        "Differentiable::derivative(k).evaluate",
                        pp_of(cubic(method, x, y, params), order),
                        |p, q| p.evaluate(q),
                    ));
                }
                "integral" => {
                    out.push(view("CubicSpline.integrate", native, move |s, q| {
                        s.integrate(x0, q)
                    }));
                    out.push(view(
                        "spline_integral",
                        cubic(method, x, y, params),
                        move |s, q| spline_integral(s, x0, q),
                    ));
                    out.push(view(
                        "CubicSpline.antiderivative().evaluate",
                        cubic(method, x, y, params).and_then(|s| s.antiderivative()),
                        |p, q| p.evaluate(q),
                    ));
                    out.push(view(
                        "spline_antiderivative.evaluate",
                        cubic(method, x, y, params).and_then(|s| spline_antiderivative(&s)),
                        |p, q| p.evaluate(q),
                    ));
                }
                other => panic!("unknown quantity {other}"),
            }
            // the last knot of a periodic spline belongs to its first piece for the native
            // derivatives; the piecewise polynomial takes the last piece.  Both are the same
            // number for S, S', S'' (periodicity); S''' is not compared there.
            pp_views(
                quantity,
                x0,
                || pp_of(cubic(method, x, y, params), 0),
                &mut out,
            );
            if quantity == "value" {
                out.push(view(
                    "spline_derivative(0).evaluate",
                    cubic(method, x, y, params).and_then(|s| spline_derivative(&s, 0)),
                    |p, q| p.evaluate(q),
                ));
            }
        }
        "mono_pchip" | "hyman" | "steffen" | "modakima" => {
            assert_eq!(quantity, "value");
            let m = monotone_method(method);
            out.push(view(
                "MonotonicInterpolator.evaluate",
                MonotonicInterpolator::new(&ArrayView1::from(x), &ArrayView1::from(y), m, true),
                |s, q| s.evaluate(q),
            ));
            let (xb, yb) = (xa.clone(), ya.clone());
            out.push(View {
                name: "monotonic_interpolate",
                eval: Ok(Box::new(move |q: f64| {
                    monotonic_interpolate(
                        &xb.view(),
                        &yb.view(),
                        &ArrayView1::from(&[q][..]),
                        m,
                        true,
                    )
                    .map(|r| r[0])
                }) as Eval),
            });
        }
        other => panic!("unknown method {other}"),
    }
    out
}

/// `true` for the views that only accept queries inside the data range.
pub fn inside_only(view_name: &str) -> bool {
    matches!(
        view_name,
        "Interp1d(Linear, Error)" | "Interp1d(Linear, Nearest)"
    )
}

/// `SCIRS2_FULL_SWEEP` set (any value): run the tests that have a reduced default mode with
/// their full sizes (the convention of `tests/spatial_search_common/mod.rs`).
pub fn full_sweep() -> bool {
    std::env::var_os("SCIRS2_FULL_SWEEP").is_some()
}

/// The line every test with two modes prints.
pub fn mode_name() -> &'static str {
    if full_sweep() {
        "FULL sweep (SCIRS2_FULL_SWEEP set)"
    } else {
        "reduced default sweep (SCIRS2_FULL_SWEEP=1 runs the full one)"
    }
}

// ------------------------------------------------------------------------------------------
// JSON access
// ------------------------------------------------------------------------------------------

pub fn load(text: &str) -> Value {
    serde_json::from_str(text).unwrap_or_else(|e| panic!("bad JSON: {e}"))
}

pub fn text<'a>(v: &'a Value, key: &str) -> &'a str {
    v.get(key)
        .and_then(Value::as_str)
        .unwrap_or_else(|| panic!("missing string {key}"))
}

pub fn strings<'a>(v: &'a Value, key: &str) -> Vec<&'a str> {
    v.get(key)
        .and_then(Value::as_array)
        .unwrap_or_else(|| panic!("missing array {key}"))
        .iter()
        .map(|e| e.as_str().unwrap_or_else(|| panic!("{key}: not a string")))
        .collect()
}

pub fn number(s: &str) -> f64 {
    s.parse::<f64>()
        .unwrap_or_else(|e| panic!("bad number {s}: {e}"))
}

pub fn floats(v: &Value, key: &str) -> Vec<f64> {
    strings(v, key).into_iter().map(number).collect()
}

pub fn params(v: &Value) -> Option<(f64, f64)> {
    v.get("params").map(|_| {
        let p = floats(v, "params");
        (p[0], p[1])
    })
}

// ------------------------------------------------------------------------------------------
// exact powers of two
// ------------------------------------------------------------------------------------------

/// `2^k` for `k` in `[-1074, 1023]`.
pub fn pow2(k: i32) -> f64 {
    assert!((-1074..=1023).contains(&k), "2^{k} is not a double");
    if k >= -1022 {
        f64::from_bits(((k + 1023) as u64) << 52)
    } else {
        f64::from_bits(1u64 << (k + 1074))
    }
}

/// `v * 2^k` with one rounding (the correctly rounded product; infinite when it overflows).
pub fn scale(v: f64, k: i32) -> f64 {
    if v == 0.0 || !v.is_finite() || k == 0 {
        return v;
    }
    // v = m * 2^e with |m| in [1, 2)
    let (m, e) = split(v);
    let t = i64::from(e) + i64::from(k);
    if t > 1023 {
        return if v > 0.0 {
            f64::INFINITY
        } else {
            f64::NEG_INFINITY
        };
    }
    if t >= -1022 {
        return m * pow2(t as i32);
    }
    if t < -1080 {
        return if v > 0.0 { 0.0 } else { -0.0 };
    }
    // subnormal result: one rounding in the last multiplication
    (m * pow2(-1022)) * pow2((t + 1022) as i32)
}

/// `(m, e)` with `v = m * 2^e`, `|m|` in `[1, 2)`, for finite non-zero `v`.
pub fn split(v: f64) -> (f64, i32) {
    let bits = v.to_bits();
    let raw = ((bits >> 52) & 0x7ff) as i32;
    if raw != 0 {
        let e = raw - 1023;
        let m = f64::from_bits((bits & !(0x7ffu64 << 52)) | (1023u64 << 52));
        (m, e)
    } else {
        // subnormal: normalise through an exact multiplication by 2^64
        let (m, e) = split(v * pow2(64));
        (m, e - 64)
    }
}

/// `Some(v * 2^k)` when the product is exact (representable without rounding).
pub fn scale_exact(v: f64, k: i32) -> Option<f64> {
    let r = scale(v, k);
    if r.is_finite() && scale(r, -k) == v && (v == 0.0 || r != 0.0) {
        Some(r)
    } else {
        None
    }
}

pub const QUANTUM: f64 = 5e-324;

/// What the contract demands for a result whose exact value is `truth * 2^k` (tolerance
/// `tol * 2^k`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Expect {
    /// A finite result within `tol` of `value`.
    Finite { value: f64, tol: f64 },
    /// `InterpolateError::Overflow`.
    Overflow,
    /// The overflow threshold lies within the tolerance of the exact result: `Overflow` or a
    /// finite value above `floor` in magnitude.
    Edge { floor: f64 },
}

pub fn expectation(truth: f64, tol: f64, k: i32) -> Expect {
    if tol.is_infinite() {
        return Expect::Edge { floor: 0.0 };
    }
    let lo = scale((truth.abs() - tol).max(0.0), k);
    let hi = scale(truth.abs() + tol, k);
    if hi.is_finite() {
        let value = scale(truth, k);
        let mut t = scale(tol, k);
        if truth != 0.0 || tol != 0.0 {
            // a result in or next to the subnormal range is rounded to a multiple of 2^-1074
            t += QUANTUM;
        }
        Expect::Finite { value, tol: t }
    } else if lo.is_infinite() {
        Expect::Overflow
    } else {
        Expect::Edge { floor: lo }
    }
}

pub fn expectation_from_table(expect: &str, tol: &str) -> Expect {
    match expect {
        "overflow" => Expect::Overflow,
        "edge" => Expect::Edge {
            floor: f64::MAX / 2.0,
        },
        s => {
            let value = number(s);
            let tol = number(tol);
            Expect::Finite {
                value,
                tol: if value != 0.0 || tol != 0.0 {
                    tol + QUANTUM
                } else {
                    tol
                },
            }
        }
    }
}

pub fn is_overflow(e: &InterpolateError) -> bool {
    matches!(e, InterpolateError::Overflow { .. })
}

pub fn variant(e: &InterpolateError) -> String {
    let text = format!("{e:?}");
    text.split(|c: char| !c.is_alphanumeric())
        .next()
        .unwrap_or("")
        .to_string()
}

/// Outcome of one call against its expectation: `Ok(class)` or `Err(failure class)`, plus the
/// error measured in units of the tolerance for finite results.
pub fn judge(
    got: &InterpolateResult<f64>,
    want: Expect,
) -> (Result<&'static str, &'static str>, Option<f64>) {
    match (got, want) {
        (Ok(v), _) if !v.is_finite() => (Err("NON-FINITE Ok"), None),
        (Ok(v), Expect::Finite { value, tol }) => {
            let err = (v - value).abs();
            let ratio = if tol > 0.0 {
                err / tol
            } else if err == 0.0 {
                0.0
            } else {
                f64::INFINITY
            };
            if err <= tol {
                (Ok("finite, within tolerance"), Some(ratio))
            } else {
                (Err("FINITE WRONG"), Some(ratio))
            }
        }
        (Ok(_), Expect::Overflow) => (Err("FINITE where the result overflows"), None),
        (Ok(v), Expect::Edge { floor }) => {
            if v.abs() >= floor {
                (Ok("edge of the range"), None)
            } else {
                (Err("FINITE WRONG"), None)
            }
        }
        (Err(e), Expect::Overflow) if is_overflow(e) => (Ok("Overflow, as expected"), None),
        (Err(e), Expect::Edge { .. }) if is_overflow(e) => (Ok("edge of the range"), None),
        (Err(e), Expect::Finite { .. }) if is_overflow(e) => {
            (Err("OVERFLOW although representable"), None)
        }
        (Err(_), _) => (Err("OTHER ERROR"), None),
    }
}

/// Counts per (group, outcome) with a few examples of every failing outcome.
#[derive(Default)]
pub struct Tally {
    pub cells: BTreeMap<(String, String), (usize, Vec<String>)>,
    pub worst: BTreeMap<String, f64>,
    pub checks: usize,
    pub failures: usize,
}

impl Tally {
    pub fn note(
        &mut self,
        group: &str,
        outcome: Result<&str, &str>,
        example: impl FnOnce() -> String,
    ) {
        self.checks += 1;
        let (label, failed) = match outcome {
            Ok(s) => (s.to_string(), false),
            Err(s) => (s.to_string(), true),
        };
        let cell = self
            .cells
            .entry((group.to_string(), label))
            .or_insert_with(|| (0, Vec::new()));
        cell.0 += 1;
        if failed {
            self.failures += 1;
            if cell.1.len() < 2 {
                cell.1.push(example());
            }
        }
    }

    pub fn ratio(&mut self, group: &str, ratio: f64) {
        let w = self.worst.entry(group.to_string()).or_insert(0.0);
        if ratio.is_finite() && ratio > *w {
            *w = ratio;
        }
    }

    pub fn print(&self, title: &str) {
        println!(
            "{title}: {} checks, {} failures",
            self.checks, self.failures
        );
        let mut group = String::new();
        for ((g, outcome), (count, examples)) in &self.cells {
            if *g != group {
                group = g.clone();
                match self.worst.get(g) {
                    Some(w) => println!("  {g}   (worst error / tolerance {w:.3})"),
                    None => println!("  {g}"),
                }
            }
            println!("      {outcome}: {count}");
            for e in examples {
                let cut = e.char_indices().nth(700).map_or(e.len(), |(i, _)| i);
                println!("            {}", &e[..cut]);
            }
        }
    }
}
