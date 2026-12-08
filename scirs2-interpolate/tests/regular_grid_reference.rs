//! Reference test of N-D interpolation on rectilinear grids against SciPy 1.17.0
//! (`scipy.interpolate.RegularGridInterpolator`, which `interpn` wraps).
//!
//! The data file is produced by `scripts/reference_values/gen_interpolate_regular_grid.py`.
//!
//! Mapping of the Rust API (`scirs2_interpolate::interpnd`) onto SciPy:
//!
//! | Rust                                         | SciPy                                              |
//! |----------------------------------------------|----------------------------------------------------|
//! | `InterpolationMethod::Linear` / `Nearest`    | `method="linear"` / `"nearest"`                    |
//! | `InterpolationMethod::Slinear` / `Cubic` / `Quintic` | `method="slinear"` / `"cubic"` / `"quintic"` (exact direct solve, see below) |
//! | `InterpolationMethod::Pchip`                 | `method="pchip"`                                   |
//! | `ExtrapolateMode::Extrapolate`               | `bounds_error=False, fill_value=None`              |
//! | `ExtrapolateMode::Nan`                       | `bounds_error=False, fill_value=nan`               |
//! | `ExtrapolateMode::Nan` + `with_fill_value(v)`| `bounds_error=False, fill_value=v`                 |
//! | `ExtrapolateMode::Error`                     | `bounds_error=True` (an `Err` instead of `ValueError`) |
//! | `ExtrapolateMode::Nearest`                   | no SciPy mode: the query is clipped to the grid box; reference = SciPy (`fill_value=None`) at the clipped query |
//! | `make_interp_nd` / `RegularGridInterpolator::new` + `__call__` | `interpn` / `RegularGridInterpolator` |
//!
//! The references of the spline methods are SciPy's `solver=scipy.sparse.linalg.spsolve`
//! (exact interpolant, equal to the `*_legacy` recursive `make_interp_spline` evaluation to
//! 1e-11, asserted by the generator).  SciPy's *default* `solver=gcrotmk` (`atol=1e-6`)
//! reproduces the interpolant only to about 1e-4 inside the grid and 1e-2 in extrapolation
//! (the generator records the deviation in `meta.solver_deviation`).
//!
//! Tolerances (stated, not fitted): values 1e-12 * max(max|data|, |SciPy value|); for the spline
//! methods (linear in the data) additionally `4 u * A * max|data|` with the unit roundoff
//! `u = 2^-53` and the amplification `A = sum_i |lambda_i|` of the interpolation weights at the
//! query (`value = sum_i lambda_i data_i`, computed by the generator from SciPy's design
//! matrices; 1-3 inside the grid, up to 3e5 for a quintic spline continued far outside a 4-D
//! grid, where even SciPy's own direct solve differs from the exact value by 7e-12 and the
//! recursive `*_legacy` evaluation by 7e-13 while this code is within 1e-13: mpmath, 50 digits).

use scirs2_core::ndarray::{Array1, Array2, ArrayD, Axis, IxDyn};
use scirs2_interpolate::grid::{
    calculate_grid_spacing, create_meshgrid, create_regular_grid, map_grid_to_points,
    resample_grid_to_grid, resample_to_grid, GridTransformMethod,
};
use scirs2_interpolate::interp2d::{interp2d, Interp2d, Interp2dKind};
use scirs2_interpolate::interpnd::{
    make_interp_nd, ExtrapolateMode, InterpolationMethod, RegularGridInterpolator,
};
use serde_json::Value;
use std::collections::BTreeMap;
use std::time::Instant;

const REFERENCE: &str = include_str!("data/regular_grid_reference.json");

const TOL: f64 = 1e-12;
/// Unit roundoff of f64 and the multiple of `u * A * max|data|` allowed for spline methods
/// (first-order rounding analysis: d per-axis banded solves and the contraction each add a few u).
const UNIT_ROUNDOFF: f64 = 1.110_223_024_625_156_5e-16;
const AMPLIFICATION_FACTOR: f64 = 4.0;
const MIN_CASES: usize = 11;
const MIN_ERRORS: usize = 17;
/// Tolerance for `Interp2d` values relative to the data scale (stated in the test).
const TOL_2D: f64 = 1e-12;

type Interp = RegularGridInterpolator<f64>;

// ---------------------------------------------------------------------------
// adapter between the reference file and the Rust API
// ---------------------------------------------------------------------------

fn method_of(name: &str) -> Option<InterpolationMethod> {
    match name {
        "linear" => Some(InterpolationMethod::Linear),
        "nearest" => Some(InterpolationMethod::Nearest),
        "slinear" => Some(InterpolationMethod::Slinear),
        "cubic" => Some(InterpolationMethod::Cubic),
        "quintic" => Some(InterpolationMethod::Quintic),
        "pchip" => Some(InterpolationMethod::Pchip),
        _ => None,
    }
}

fn with_fill(interp: Interp, value: f64) -> Result<Interp, String> {
    interp.with_fill_value(value).map_err(|e| e.to_string())
}

// ---------------------------------------------------------------------------

struct CaseData {
    name: String,
    /// ascending axes, as stored
    points: Vec<Array1<f64>>,
    descending: Vec<usize>,
    values: ArrayD<f64>,
    queries: Array2<f64>,
    n_inside: usize,
}

impl CaseData {
    fn load(case: &Value) -> Self {
        let name = case["name"].as_str().unwrap_or("?").to_string();
        let points: Vec<Array1<f64>> = case["points"]
            .as_array()
            .unwrap_or_else(|| panic!("{name}: points"))
            .iter()
            .map(|p| Array1::from_vec(floats_of(p)))
            .collect();
        let shape: Vec<usize> = case["shape"]
            .as_array()
            .unwrap_or_else(|| panic!("{name}: shape"))
            .iter()
            .map(|v| v.as_u64().unwrap_or_else(|| panic!("{name}: shape entry")) as usize)
            .collect();
        let values = ArrayD::from_shape_vec(IxDyn(&shape), floats(case, "values"))
            .unwrap_or_else(|e| panic!("{name}: values shape: {e}"));
        let q_rows = case["queries"]
            .as_array()
            .unwrap_or_else(|| panic!("{name}: queries"));
        let d = points.len();
        let mut flat = Vec::with_capacity(q_rows.len() * d);
        for row in q_rows {
            flat.extend(floats_of(row));
        }
        let queries = Array2::from_shape_vec((q_rows.len(), d), flat)
            .unwrap_or_else(|e| panic!("{name}: queries shape: {e}"));
        let descending = case
            .get("descending_axes")
            .and_then(Value::as_array)
            .map(|a| {
                a.iter()
                    .filter_map(Value::as_u64)
                    .map(|v| v as usize)
                    .collect()
            })
            .unwrap_or_default();
        let n_inside = case
            .get("n_inside")
            .and_then(Value::as_u64)
            .map_or(q_rows.len(), |v| v as usize);
        Self {
            name,
            points,
            descending,
            values,
            queries,
            n_inside,
        }
    }

    /// Points / values as handed to the Rust constructor (descending axes reversed, the values
    /// flipped along them).
    fn constructor_inputs(&self) -> (Vec<Array1<f64>>, ArrayD<f64>) {
        let mut points = self.points.clone();
        let mut values = self.values.clone();
        for &a in &self.descending {
            points[a] = points[a].iter().rev().copied().collect();
            values.invert_axis(Axis(a));
        }
        (points, values.as_standard_layout().to_owned())
    }

    fn scale(&self) -> f64 {
        max_abs(self.values.iter().copied()).max(1e-300)
    }

    fn out_of_bounds(&self, row: usize) -> bool {
        self.points.iter().enumerate().any(|(a, p)| {
            let x = self.queries[[row, a]];
            x < p[0] || x > p[p.len() - 1]
        })
    }
}

fn build(
    case: &CaseData,
    method: InterpolationMethod,
    mode: ExtrapolateMode,
) -> Result<Interp, String> {
    let (points, values) = case.constructor_inputs();
    RegularGridInterpolator::new(points, values, method, mode).map_err(|e| e.to_string())
}

fn call(interp: &Interp, xi: &Array2<f64>) -> Result<Array1<f64>, String> {
    interp.__call__(&xi.view()).map_err(|e| e.to_string())
}

#[test]
fn regular_grid_matches_scipy_reference() {
    let data: Value = serde_json::from_str(REFERENCE).unwrap_or_else(|e| panic!("bad JSON: {e}"));
    assert_eq!(data["meta"]["scipy"].as_str(), Some("1.17.0"));
    let mut rep = Report::default();

    for case_json in section(&data, "cases", MIN_CASES) {
        let case = CaseData::load(case_json);
        let name = case.name.clone();
        let scale = case.scale();
        let n_q = case.queries.nrows();
        let results = case_json["results"]
            .as_object()
            .unwrap_or_else(|| panic!("{name}: results"));
        let oob: Vec<bool> = (0..n_q).map(|i| case.out_of_bounds(i)).collect();
        let oob_rows: Vec<usize> = (0..n_q).filter(|&i| oob[i]).collect();
        let inside_rows: Vec<usize> = (0..n_q).filter(|&i| !oob[i]).collect();
        assert!(!inside_rows.is_empty() && !oob_rows.is_empty(), "{name}");
        let _ = case.n_inside;

        for (mname, res) in results {
            let Some(method) = method_of(mname) else {
                rep.fail(format!("{name}: Rust has no method named {mname}"));
                continue;
            };
            let extrap = floats(res, "extrap");
            let clamp = floats(res, "clamp");
            let amp = case_json["amplification"]
                .get(mname.as_str())
                .map(floats_of_numbers);
            let clamp_amp = res.get("clamp_amplification").map(floats_of_numbers);
            assert_eq!(extrap.len(), n_q, "{name} {mname}");
            assert_eq!(clamp.len(), oob_rows.len(), "{name} {mname}");
            let tol_for = |w: f64| TOL * scale.max(w.abs());
            // tolerance of query `i` (index into all queries) for the methods with weights
            let tol_i = |i: usize, w: f64| match &amp {
                Some(a) => tol_for(w).max(AMPLIFICATION_FACTOR * UNIT_ROUNDOFF * a[i] * scale),
                None => tol_for(w),
            };
            let route = |mode: &str| format!("{mname} | {mode}");

            // --- Extrapolate: every query -------------------------------------------------
            match build(&case, method, ExtrapolateMode::Extrapolate)
                .and_then(|it| call(&it, &case.queries))
            {
                Ok(got) => {
                    for i in 0..n_q {
                        let kind = if oob[i] {
                            "extrapolate (outside)"
                        } else {
                            "extrapolate (inside)"
                        };
                        rep.check(&route(kind), got[i], extrap[i], tol_i(i, extrap[i]), || {
                            format!("{name} q={:?}", row_of(&case.queries, i))
                        });
                    }
                }
                Err(e) => rep.fail(format!("{name} {mname} Extrapolate: {e}")),
            }

            // --- Nan (fill_value=nan) ------------------------------------------------------
            match build(&case, method, ExtrapolateMode::Nan).and_then(|it| call(&it, &case.queries))
            {
                Ok(got) => {
                    for i in 0..n_q {
                        if oob[i] {
                            rep.check_nan(&route("fill nan (outside)"), got[i], || {
                                format!("{name} q={:?}", row_of(&case.queries, i))
                            });
                        } else {
                            rep.check(
                                &route("fill nan (inside)"),
                                got[i],
                                extrap[i],
                                tol_i(i, extrap[i]),
                                || format!("{name} q={:?}", row_of(&case.queries, i)),
                            );
                        }
                    }
                }
                Err(e) => rep.fail(format!("{name} {mname} Nan: {e}")),
            }

            // --- fill_value=5.5 -------------------------------------------------------------
            match build(&case, method, ExtrapolateMode::Nan)
                .and_then(|it| with_fill(it, 5.5))
                .and_then(|it| call(&it, &case.queries))
            {
                Ok(got) => {
                    for i in 0..n_q {
                        if oob[i] {
                            rep.check(&route("fill 5.5 (outside)"), got[i], 5.5, 0.0, || {
                                format!("{name} q={:?}", row_of(&case.queries, i))
                            });
                        } else {
                            rep.check(
                                &route("fill 5.5 (inside)"),
                                got[i],
                                extrap[i],
                                tol_i(i, extrap[i]),
                                || format!("{name} q={:?}", row_of(&case.queries, i)),
                            );
                        }
                    }
                }
                Err(e) => rep.fail(format!("{name} {mname} fill_value=5.5: {e}")),
            }

            // --- Error (bounds_error=True) --------------------------------------------------
            match build(&case, method, ExtrapolateMode::Error) {
                Ok(it) => {
                    let inside = select_rows(&case.queries, &inside_rows);
                    match call(&it, &inside) {
                        Ok(got) => {
                            for (k, &i) in inside_rows.iter().enumerate() {
                                rep.check(
                                    &route("bounds_error=True (inside)"),
                                    got[k],
                                    extrap[i],
                                    tol_i(i, extrap[i]),
                                    || format!("{name} q={:?}", row_of(&case.queries, i)),
                                );
                            }
                        }
                        Err(e) => {
                            rep.fail(format!("{name} {mname} Error mode, inside queries: {e}"))
                        }
                    }
                    // one outside query must raise, alone and inside a batch
                    for &i in &oob_rows {
                        let one = select_rows(&case.queries, &[i]);
                        if call(&it, &one).is_ok() {
                            rep.fail(format!(
                                "{name} {mname} Error mode accepted the outside query {:?}",
                                row_of(&case.queries, i)
                            ));
                        }
                    }
                    if call(&it, &case.queries).is_ok() {
                        rep.fail(format!(
                            "{name} {mname} Error mode accepted a batch with outside points"
                        ));
                    }
                }
                Err(e) => rep.fail(format!("{name} {mname} Error mode construction: {e}")),
            }

            // --- Nearest (clip to the grid box; reference SciPy at the clipped query) -------
            match build(&case, method, ExtrapolateMode::Nearest)
                .and_then(|it| call(&it, &case.queries))
            {
                Ok(got) => {
                    for &i in &inside_rows {
                        rep.check(
                            &route("clamp (inside)"),
                            got[i],
                            extrap[i],
                            tol_i(i, extrap[i]),
                            || format!("{name} q={:?}", row_of(&case.queries, i)),
                        );
                    }
                    for (k, &i) in oob_rows.iter().enumerate() {
                        let tol = match &clamp_amp {
                            Some(a) => tol_for(clamp[k])
                                .max(AMPLIFICATION_FACTOR * UNIT_ROUNDOFF * a[k] * scale),
                            None => tol_for(clamp[k]),
                        };
                        rep.check(&route("clamp (outside)"), got[i], clamp[k], tol, || {
                            format!("{name} q={:?}", row_of(&case.queries, i))
                        });
                    }
                }
                Err(e) => rep.fail(format!("{name} {mname} Nearest(clamp): {e}")),
            }

            // --- make_interp_nd gives the same object as `new` --------------------------------
            let (points, values) = case.constructor_inputs();
            match make_interp_nd(points, values, method, ExtrapolateMode::Extrapolate)
                .map_err(|e| e.to_string())
                .and_then(|it| call(&it, &case.queries))
            {
                Ok(got) => {
                    for i in (0..n_q).step_by(7) {
                        rep.check(
                            &route("make_interp_nd"),
                            got[i],
                            extrap[i],
                            tol_i(i, extrap[i]),
                            || format!("{name} q={:?}", row_of(&case.queries, i)),
                        );
                    }
                }
                Err(e) => rep.fail(format!("{name} {mname} make_interp_nd: {e}")),
            }
        }
    }
    rep.print_and_assert("RegularGridInterpolator vs SciPy");
}

#[test]
fn nan_in_the_data_follows_scipy() {
    let data: Value = serde_json::from_str(REFERENCE).unwrap_or_else(|e| panic!("bad JSON: {e}"));
    let case_json = data
        .get("nan_values")
        .unwrap_or_else(|| panic!("missing nan_values"));
    let case = CaseData::load(case_json);
    let results = case_json["results"]
        .as_object()
        .unwrap_or_else(|| panic!("nan results"));
    let mut rep = Report::default();
    for (mname, res) in results {
        let method = method_of(mname).unwrap_or_else(|| panic!("method {mname}"));
        let want = floats(res, "extrap_or_nan");
        let it = build(&case, method, ExtrapolateMode::Extrapolate)
            .unwrap_or_else(|e| panic!("{mname}: construction with NaN data failed: {e}"));
        let got = call(&it, &case.queries).unwrap_or_else(|e| panic!("{mname}: {e}"));
        for i in 0..want.len() {
            let loc = || format!("q={:?}", row_of(&case.queries, i));
            if want[i].is_nan() {
                rep.check_nan(&format!("{mname} | NaN data"), got[i], loc);
            } else {
                rep.check(
                    &format!("{mname} | NaN data"),
                    got[i],
                    want[i],
                    TOL * case.scale().max(want[i].abs()),
                    loc,
                );
            }
        }
    }
    rep.print_and_assert("NaN in the data (linear, nearest)");
    // spline methods and PCHIP refuse NaN data (SciPy raises ValueError)
    for mname in ["slinear", "cubic", "quintic", "pchip"] {
        let method = method_of(mname).unwrap_or_else(|| panic!("method {mname}"));
        assert!(
            build(&case, method, ExtrapolateMode::Extrapolate).is_err(),
            "{mname} accepted NaN data"
        );
    }
}

/// Every situation in which SciPy raises must be an `Err` here.  The scenarios are built in
/// code; the reference file lists the names, so both lists must coincide.
#[test]
fn invalid_input_is_an_error_like_in_scipy() {
    let data: Value = serde_json::from_str(REFERENCE).unwrap_or_else(|e| panic!("bad JSON: {e}"));
    let rows = section(&data, "errors", MIN_ERRORS);
    let x = Array1::from_vec(geometric(0.0, 3.0, 7, 1.2));
    let y = Array1::from_vec(geometric(0.0, 2.0, 7, 1.1));
    let v = ArrayD::from_shape_fn(IxDyn(&[7, 7]), |ix| {
        (ix[0] as f64).sin() + (ix[1] as f64).cos()
    });
    let pts = || vec![x.clone(), y.clone()];
    let q = |r: [f64; 2]| Array2::from_shape_vec((1, 2), r.to_vec()).expect("shape");
    let mk = |p: Vec<Array1<f64>>, vals: ArrayD<f64>, m: InterpolationMethod| {
        RegularGridInterpolator::new(p, vals, m, ExtrapolateMode::Error)
    };
    let lin = InterpolationMethod::Linear;
    let nan_values = {
        let mut a = v.clone();
        a[[2, 2].as_slice()] = f64::NAN;
        a
    };

    let mut scenarios: BTreeMap<&str, Box<dyn Fn() -> bool>> = BTreeMap::new();
    let errs = |b: bool| b;
    {
        let (p, vv) = (pts(), v.clone());
        scenarios.insert(
            "bounds_error_below",
            Box::new(move || {
                mk(p.clone(), vv.clone(), lin)
                    .and_then(|i| i.__call__(&q([-0.1, 1.0]).view()))
                    .is_err()
            }),
        );
    }
    {
        let (p, vv) = (pts(), v.clone());
        scenarios.insert(
            "bounds_error_above",
            Box::new(move || {
                mk(p.clone(), vv.clone(), lin)
                    .and_then(|i| i.__call__(&q([1.0, 2.1]).view()))
                    .is_err()
            }),
        );
    }
    {
        let (p, vv) = (pts(), v.clone());
        scenarios.insert(
            "bounds_error_nan_query",
            Box::new(move || {
                mk(p.clone(), vv.clone(), lin)
                    .and_then(|i| i.__call__(&q([f64::NAN, 1.0]).view()))
                    .is_err()
            }),
        );
    }
    {
        let (p, vv) = (pts(), v.clone());
        scenarios.insert(
            "bounds_error_inf_query",
            Box::new(move || {
                mk(p.clone(), vv.clone(), lin)
                    .and_then(|i| i.__call__(&q([f64::INFINITY, 1.0]).view()))
                    .is_err()
            }),
        );
    }
    {
        let (p, vv) = (pts(), v.clone());
        scenarios.insert(
            "wrong_query_dimension",
            Box::new(move || {
                let xi = Array2::from_shape_vec((1, 3), vec![1.0, 1.0, 1.0]).expect("shape");
                mk(p.clone(), vv.clone(), lin)
                    .and_then(|i| i.__call__(&xi.view()))
                    .is_err()
            }),
        );
    }
    {
        let (yy, vv) = (
            y.clone(),
            v.clone().slice_axis(Axis(0), (0..4).into()).to_owned(),
        );
        scenarios.insert(
            "unsorted_axis",
            Box::new(move || {
                mk(
                    vec![Array1::from_vec(vec![0.0, 2.0, 1.0, 3.0]), yy.clone()],
                    vv.clone(),
                    lin,
                )
                .is_err()
            }),
        );
    }
    {
        let (yy, vv) = (
            y.clone(),
            v.clone().slice_axis(Axis(0), (0..4).into()).to_owned(),
        );
        scenarios.insert(
            "duplicate_axis",
            Box::new(move || {
                mk(
                    vec![Array1::from_vec(vec![0.0, 1.0, 1.0, 3.0]), yy.clone()],
                    vv.clone(),
                    lin,
                )
                .is_err()
            }),
        );
    }
    {
        let (yy, vv) = (
            y.clone(),
            v.clone().slice_axis(Axis(0), (0..4).into()).to_owned(),
        );
        scenarios.insert(
            "nan_axis",
            Box::new(move || {
                mk(
                    vec![Array1::from_vec(vec![0.0, f64::NAN, 2.0, 3.0]), yy.clone()],
                    vv.clone(),
                    lin,
                )
                .is_err()
            }),
        );
    }
    {
        let (p, vv) = (
            pts(),
            v.clone().slice_axis(Axis(0), (0..6).into()).to_owned(),
        );
        scenarios.insert(
            "values_shape_mismatch",
            Box::new(move || mk(p.clone(), vv.clone(), lin).is_err()),
        );
    }
    {
        let (p, vv) = (pts(), v.clone());
        // SciPy: 3 axes for 2-D values -> error
        scenarios.insert(
            "more_axes_than_values_dims",
            Box::new(move || {
                let mut three = p.clone();
                three.push(p[1].clone());
                mk(three, vv.clone(), lin).is_err()
            }),
        );
    }
    for (name, m, n_pts) in [
        ("slinear_one_point", InterpolationMethod::Slinear, 1usize),
        ("cubic_three_points", InterpolationMethod::Cubic, 3),
        ("quintic_five_points", InterpolationMethod::Quintic, 5),
        ("pchip_three_points", InterpolationMethod::Pchip, 3),
    ] {
        let (p, vv) = (pts(), v.clone());
        scenarios.insert(
            name,
            Box::new(move || {
                let sub = vv.slice_axis(Axis(0), (0..n_pts).into()).to_owned();
                mk(
                    vec![
                        p[0].slice(scirs2_core::ndarray::s![0..n_pts]).to_owned(),
                        p[1].clone(),
                    ],
                    sub,
                    m,
                )
                .is_err()
            }),
        );
    }
    for (name, m) in [
        ("nan_values_cubic", InterpolationMethod::Cubic),
        ("nan_values_slinear", InterpolationMethod::Slinear),
        ("nan_values_pchip", InterpolationMethod::Pchip),
    ] {
        let (p, nv) = (pts(), nan_values.clone());
        scenarios.insert(
            name,
            Box::new(move || mk(p.clone(), nv.clone(), m).is_err()),
        );
    }
    let _ = errs;

    let listed: Vec<&str> = rows.iter().filter_map(|r| r["name"].as_str()).collect();
    let mut failures = Vec::new();
    for name in &listed {
        match scenarios.get(name) {
            Some(f) => {
                if !f() {
                    failures.push(format!(
                        "{name}: SciPy raises, the Rust type accepted the input"
                    ));
                }
            }
            None => failures.push(format!("{name}: no Rust scenario for this SciPy error row")),
        }
    }
    for name in scenarios.keys() {
        if !listed.contains(name) {
            failures.push(format!("{name}: Rust scenario without a SciPy row"));
        }
    }
    for f in failures.iter().take(20) {
        println!("FAILURE: {f}");
    }
    println!(
        "SUMMARY (errors): {} scenarios, {} failures",
        listed.len(),
        failures.len()
    );
    assert!(
        failures.is_empty(),
        "{} error scenarios deviate; the first 20 are printed above",
        failures.len()
    );
}

#[test]
fn nan_query_gives_nan_and_empty_query_gives_empty() {
    let data: Value = serde_json::from_str(REFERENCE).unwrap_or_else(|e| panic!("bad JSON: {e}"));
    let misc = &data["misc"];
    assert_eq!(misc["empty_query_shape"].as_array().map(Vec::len), Some(1));
    assert_eq!(misc["empty_query_shape"][0].as_u64(), Some(0));
    assert_eq!(
        misc["scipy_pchip_raises_for_nan_in_last_coordinate"].as_bool(),
        Some(true)
    );
    let x = Array1::from_vec(geometric(0.0, 3.0, 7, 1.2));
    let y = Array1::from_vec(geometric(0.0, 2.0, 7, 1.1));
    let v = ArrayD::from_shape_fn(IxDyn(&[7, 7]), |ix| {
        (ix[0] as f64).sin() + (ix[1] as f64).cos()
    });
    let nan_rows = Array2::from_shape_vec(
        (4, 2),
        vec![f64::NAN, 1.0, 1.0, f64::NAN, f64::NAN, f64::NAN, 0.5, 0.5],
    )
    .expect("shape");
    let empty = Array2::<f64>::zeros((0, 2));
    for mname in ["linear", "nearest", "slinear", "cubic", "quintic", "pchip"] {
        let method = method_of(mname).unwrap_or_else(|| panic!("method {mname}"));
        for mode in [
            ExtrapolateMode::Nan,
            ExtrapolateMode::Extrapolate,
            ExtrapolateMode::Nearest,
        ] {
            let it =
                RegularGridInterpolator::new(vec![x.clone(), y.clone()], v.clone(), method, mode)
                    .unwrap_or_else(|e| panic!("{mname} {mode:?}: {e}"));
            let got = it
                .__call__(&nan_rows.view())
                .unwrap_or_else(|e| panic!("{mname} {mode:?}: {e}"));
            // SciPy: NaN in a query gives NaN (for pchip SciPy raises when the LAST coordinate
            // is NaN; the Rust type deliberately returns NaN like for every other method)
            assert!(
                got[0].is_nan() && got[1].is_nan() && got[2].is_nan(),
                "{mname} {mode:?}: {got:?}"
            );
            assert!(got[3].is_finite(), "{mname} {mode:?}");
            if mode == ExtrapolateMode::Nan {
                // a NaN coordinate stays NaN whatever the fill value
                let filled = with_fill(it, 7.0).unwrap_or_else(|e| panic!("{mname} {mode:?}: {e}"));
                let got = filled
                    .__call__(&nan_rows.view())
                    .unwrap_or_else(|e| panic!("{mname}: {e}"));
                assert!(
                    got[0].is_nan() && got[1].is_nan() && got[2].is_nan(),
                    "{mname} fill 7: {got:?}"
                );
                assert!(got[3].is_finite(), "{mname} fill 7");
            }
            let got0 =
                RegularGridInterpolator::new(vec![x.clone(), y.clone()], v.clone(), method, mode)
                    .and_then(|i| i.__call__(&empty.view()))
                    .unwrap_or_else(|e| panic!("{mname} {mode:?} empty: {e}"));
            assert_eq!(got0.len(), 0);
        }
    }
}

/// `with_fill_value` only means something with `ExtrapolateMode::Nan`; for every other mode
/// it must be refused instead of silently doing nothing.
#[test]
fn fill_value_is_refused_where_it_would_do_nothing() {
    let x = Array1::from_vec(vec![0.0, 1.0, 2.0]);
    let v = ArrayD::from_shape_vec(IxDyn(&[3]), vec![0.0, 1.0, 4.0]).expect("shape");
    for mode in [
        ExtrapolateMode::Error,
        ExtrapolateMode::Nearest,
        ExtrapolateMode::Extrapolate,
    ] {
        let it = RegularGridInterpolator::new(
            vec![x.clone()],
            v.clone(),
            InterpolationMethod::Linear,
            mode,
        )
        .expect("construction");
        assert!(
            it.with_fill_value(1.0).is_err(),
            "{mode:?} accepted a fill value"
        );
    }
    let it = RegularGridInterpolator::new(
        vec![x],
        v,
        InterpolationMethod::Linear,
        ExtrapolateMode::Nan,
    )
    .expect("construction")
    .with_fill_value(-3.0)
    .expect("fill value with Nan mode");
    let xi = Array2::from_shape_vec((3, 1), vec![-1.0, 0.5, 3.0]).expect("shape");
    let got = it.__call__(&xi.view()).expect("call");
    assert_eq!(got[0], -3.0);
    assert_eq!(got[1], 0.5);
    assert_eq!(got[2], -3.0);
}

/// SciPy accepts an infinite grid coordinate; here it is an error (the notes of the
/// compatibility table say so).
#[test]
fn infinite_grid_coordinates_are_rejected() {
    let v = ArrayD::from_shape_vec(IxDyn(&[3]), vec![0.0, 1.0, 4.0]).expect("shape");
    for pts in [
        vec![0.0, 1.0, f64::INFINITY],
        vec![f64::NEG_INFINITY, 1.0, 2.0],
    ] {
        assert!(RegularGridInterpolator::new(
            vec![Array1::from_vec(pts)],
            v.clone(),
            InterpolationMethod::Linear,
            ExtrapolateMode::Extrapolate
        )
        .is_err());
    }
}

/// A spline of degree k reproduces every tensor-product polynomial of degree <= k per axis
/// exactly (not-a-knot interpolation and the polynomial continuation outside the grid), on
/// non-uniform grids in 1-4 dimensions.  No SciPy number involved.
#[test]
fn splines_reproduce_tensor_polynomials_exactly() {
    for (mname, k) in [("slinear", 1usize), ("cubic", 3), ("quintic", 5)] {
        let method = method_of(mname).unwrap_or_else(|| panic!("method {mname}"));
        for d in 1..=4usize {
            let n = 7;
            let pts: Vec<Array1<f64>> = (0..d)
                .map(|a| {
                    Array1::from_vec(geometric(
                        -0.5 + 0.1 * a as f64,
                        1.0 + 0.2 * a as f64,
                        n,
                        1.12 + 0.03 * a as f64,
                    ))
                })
                .collect();
            let poly = |c: &[f64]| -> f64 {
                // product over axes of a degree-k polynomial, plus a lower-degree cross term
                let mut p = 1.0;
                for (a, &x) in c.iter().enumerate() {
                    let mut s = 0.0;
                    for j in 0..=k {
                        s += (0.3 + 0.2 * j as f64 + 0.05 * a as f64) * x.powi(j as i32);
                    }
                    p *= s;
                }
                p
            };
            let values = ArrayD::from_shape_fn(IxDyn(&vec![n; d]), |ix| {
                let c: Vec<f64> = (0..d).map(|a| pts[a][ix[a]]).collect();
                poly(&c)
            });
            let it = RegularGridInterpolator::new(
                pts.clone(),
                values.clone(),
                method,
                ExtrapolateMode::Extrapolate,
            )
            .unwrap_or_else(|e| panic!("{mname} {d}-D: {e}"));
            let n_q = 60;
            let mut xi = Array2::zeros((n_q, d));
            for i in 0..n_q {
                for a in 0..d {
                    let lo = pts[a][0];
                    let hi = pts[a][n - 1];
                    // from 0.4 span below to 0.4 span above the grid
                    xi[[i, a]] = lo + (hi - lo) * (-0.4 + 1.8 * halton(i + 1, [2, 3, 5, 7][a]));
                }
            }
            let got = it
                .__call__(&xi.view())
                .unwrap_or_else(|e| panic!("{mname} {d}-D: {e}"));
            let mut worst = 0.0_f64;
            for i in 0..n_q {
                let c: Vec<f64> = (0..d).map(|a| xi[[i, a]]).collect();
                let want = poly(&c);
                let scale = max_abs(values.iter().copied()).max(want.abs());
                worst = worst.max((got[i] - want).abs() / scale);
            }
            println!("polynomial exactness {mname} {d}-D: worst relative error {worst:.3e}");
            // 1e-10: the coefficient solve (condition number < 1e3) and the cancellation of the
            // polynomial continuation (distance 0.4 span, degree <= 5) leave a few 1e-13
            assert!(
                worst < 1e-10,
                "{mname} {d}-D: worst relative error {worst:e}"
            );
        }
    }
}

/// Multiplying the coordinates and the values by powers of two scales the result exactly (all
/// operations are homogeneous), for every method.  The unscaled outputs of the same code are
/// the reference.
#[test]
fn results_are_exactly_invariant_under_power_of_two_scaling() {
    let data: Value = serde_json::from_str(REFERENCE).unwrap_or_else(|e| panic!("bad JSON: {e}"));
    let scales: [(f64, f64); 4] = [
        (1.0, 2.0_f64.powi(-60)),
        (2.0_f64.powi(30), 1.0),
        (2.0_f64.powi(-25), 2.0_f64.powi(40)),
        (2.0_f64.powi(20), 2.0_f64.powi(-20)),
    ];
    let mut checked = 0usize;
    for case_json in section(&data, "cases", MIN_CASES) {
        let case = CaseData::load(case_json);
        if !case.descending.is_empty() {
            continue;
        }
        for mname in case_json["results"]
            .as_object()
            .map(|o| o.keys().cloned().collect::<Vec<_>>())
            .unwrap_or_default()
        {
            let method = method_of(&mname).unwrap_or_else(|| panic!("method {mname}"));
            let base = build(&case, method, ExtrapolateMode::Extrapolate)
                .unwrap_or_else(|e| panic!("{e}"));
            let base_out = call(&base, &case.queries).unwrap_or_else(|e| panic!("{e}"));
            for &(sx, sy) in &scales {
                let (points, values) = case.constructor_inputs();
                let points: Vec<Array1<f64>> = points.iter().map(|p| p.mapv(|v| v * sx)).collect();
                let values = values.mapv(|v| v * sy);
                let it = RegularGridInterpolator::new(
                    points,
                    values,
                    method,
                    ExtrapolateMode::Extrapolate,
                )
                .unwrap_or_else(|e| panic!("{} {mname} scaled: {e}", case.name));
                let xi = case.queries.mapv(|v| v * sx);
                let out = call(&it, &xi).unwrap_or_else(|e| panic!("{e}"));
                for i in 0..out.len() {
                    let want = base_out[i] * sy;
                    assert_eq!(
                        out[i].to_bits(),
                        want.to_bits(),
                        "{} {mname} q={i} sx={sx:e} sy={sy:e}: got {:e}, want {:e}",
                        case.name,
                        out[i],
                        want
                    );
                    checked += 1;
                }
            }
        }
    }
    assert!(checked > 10_000, "only {checked} scaled comparisons ran");
}

/// Tensor-product interpolants commute with a permutation of the axes (linear, slinear,
/// cubic, quintic), to rounding.  PCHIP is nonlinear in the data and is *not* required to
/// commute (SciPy folds the last axis first).
#[test]
fn linear_and_spline_methods_commute_with_an_axis_permutation() {
    let data: Value = serde_json::from_str(REFERENCE).unwrap_or_else(|e| panic!("bad JSON: {e}"));
    let case_json = section(&data, "cases", MIN_CASES)
        .iter()
        .find(|c| c["name"].as_str() == Some("grid_3d"))
        .unwrap_or_else(|| panic!("grid_3d missing"));
    let case = CaseData::load(case_json);
    let perm = [2usize, 0, 1];
    let (points, values) = case.constructor_inputs();
    let pp: Vec<Array1<f64>> = perm.iter().map(|&a| points[a].clone()).collect();
    let pv = values
        .clone()
        .permuted_axes(IxDyn(&perm))
        .as_standard_layout()
        .to_owned();
    let mut pq = Array2::zeros(case.queries.raw_dim());
    for (j, &a) in perm.iter().enumerate() {
        pq.column_mut(j).assign(&case.queries.column(a));
    }
    for mname in ["linear", "slinear", "cubic", "quintic"] {
        let method = method_of(mname).unwrap_or_else(|| panic!("method {mname}"));
        let a =
            build(&case, method, ExtrapolateMode::Extrapolate).unwrap_or_else(|e| panic!("{e}"));
        let b = RegularGridInterpolator::new(
            pp.clone(),
            pv.clone(),
            method,
            ExtrapolateMode::Extrapolate,
        )
        .unwrap_or_else(|e| panic!("{e}"));
        let ra = call(&a, &case.queries).unwrap_or_else(|e| panic!("{e}"));
        let rb = call(&b, &pq).unwrap_or_else(|e| panic!("{e}"));
        let mut worst = 0.0_f64;
        for i in 0..ra.len() {
            let scale = case.scale().max(ra[i].abs());
            worst = worst.max((ra[i] - rb[i]).abs() / scale);
        }
        println!("axis permutation {mname}: worst relative difference {worst:.3e}");
        assert!(worst < 1e-12, "{mname}: {worst:e}");
    }
}

/// Continuity across the cell boundaries: the values 1e-9 h either side of every interior node
/// differ by at most 2 * 1e-9 h * |gradient|; with the gradients of the test function (< 10)
/// and h < 1 this is below 1e-7 * scale.  Every method except `nearest`.
#[test]
fn interpolants_are_continuous_across_cell_boundaries() {
    let data: Value = serde_json::from_str(REFERENCE).unwrap_or_else(|e| panic!("bad JSON: {e}"));
    let case_json = section(&data, "cases", MIN_CASES)
        .iter()
        .find(|c| c["name"].as_str() == Some("grid_2d"))
        .unwrap_or_else(|| panic!("grid_2d missing"));
    let case = CaseData::load(case_json);
    for mname in ["linear", "slinear", "cubic", "quintic", "pchip"] {
        let method = method_of(mname).unwrap_or_else(|| panic!("method {mname}"));
        let it = build(&case, method, ExtrapolateMode::Error).unwrap_or_else(|e| panic!("{e}"));
        let mut worst = 0.0_f64;
        for axis in 0..2 {
            let g = &case.points[axis];
            for i in 1..g.len() - 1 {
                let h = g[i + 1] - g[i];
                let other = 1 - axis;
                let o =
                    case.points[other][2] + 0.37 * (case.points[other][3] - case.points[other][2]);
                let mut xi = Array2::zeros((2, 2));
                xi[[0, axis]] = g[i] - 1e-9 * h;
                xi[[1, axis]] = g[i] + 1e-9 * h;
                xi[[0, other]] = o;
                xi[[1, other]] = o;
                let r = call(&it, &xi).unwrap_or_else(|e| panic!("{e}"));
                worst = worst.max((r[0] - r[1]).abs());
            }
        }
        println!("continuity {mname}: worst jump {worst:.3e}");
        assert!(worst < 1e-7 * case.scale(), "{mname}: jump {worst:e}");
    }
}

/// Performance sanity: a 60^3 grid and 10 000 queries per method.  The timings are always
/// printed; they are asserted only when the environment variable `SCIRS2_TIMING_TESTS` is
/// set (a wall-clock bound depends on the machine and its load, so it must not decide the
/// result of an ordinary test run).  With the variable set the bound is 30 s for
/// construction plus evaluation of one method in a debug build; it catches algorithmic
/// blow-ups such as copying the value array per query or dense matrices of the size of the
/// grid squared.  Without it the test still checks that every result is finite.
#[test]
fn large_3d_grid_with_many_queries_is_fast() {
    let n = 60usize;
    let pts: Vec<Array1<f64>> = (0..3)
        .map(|a| Array1::from_vec(geometric(0.0, 1.0 + a as f64, n, 1.01 + 0.005 * a as f64)))
        .collect();
    let values = ArrayD::from_shape_fn(IxDyn(&[n, n, n]), |ix| {
        (1.3 * pts[0][ix[0]]).sin() * (0.7 * pts[1][ix[1]]).cos() + pts[2][ix[2]]
    });
    let n_q = 10_000usize;
    let mut xi = Array2::zeros((n_q, 3));
    for i in 0..n_q {
        for a in 0..3 {
            let lo = pts[a][0];
            let hi = pts[a][n - 1];
            xi[[i, a]] = lo + (hi - lo) * halton(i + 1, [2, 3, 5][a]);
        }
    }
    for mname in ["linear", "nearest", "slinear", "cubic", "quintic", "pchip"] {
        let method = method_of(mname).unwrap_or_else(|| panic!("method {mname}"));
        let t0 = Instant::now();
        let it = RegularGridInterpolator::new(
            pts.clone(),
            values.clone(),
            method,
            ExtrapolateMode::Error,
        )
        .unwrap_or_else(|e| panic!("{mname}: {e}"));
        let t_build = t0.elapsed();
        let t1 = Instant::now();
        let got = it
            .__call__(&xi.view())
            .unwrap_or_else(|e| panic!("{mname}: {e}"));
        let t_eval = t1.elapsed();
        println!(
            "TIMING 60^3 grid, 10000 queries, {mname:<8}: construction {:.3} s, evaluation {:.3} s",
            t_build.as_secs_f64(),
            t_eval.as_secs_f64()
        );
        assert!(
            got.iter().all(|v| v.is_finite()),
            "{mname}: non-finite result"
        );
        if std::env::var_os("SCIRS2_TIMING_TESTS").is_some() {
            assert!(
                (t_build + t_eval).as_secs_f64() < 30.0,
                "{mname}: {:.1} s",
                (t_build + t_eval).as_secs_f64()
            );
        }
    }
}

// ---------------------------------------------------------------------------
// src/interp2d.rs
// ---------------------------------------------------------------------------

/// `Interp2d` against the references: `Linear` = SciPy `RegularGridInterpolator` (linear),
/// `Cubic` = SciPy `CubicSpline(bc_type="natural")` along x then y, `Quintic` = dense mpmath
/// solution of the documented natural quintic conditions along x then y; every query is
/// clamped to the grid box first (the reference is evaluated at the clamped point).
///
/// Tolerance: 1e-12 * max|z| for the linear and cubic kinds.  The quintic kind solves a dense
/// `2n x 2n` system for the first / second derivatives (n = 6 or 7 here) whose condition number
/// on these grids is of the order 1e2-1e3, so a factor of 1e3 on the stated bound is allowed
/// (1e-9 * max|z|); the measured worst error is printed.
#[test]
fn interp2d_matches_references() {
    let data: Value = serde_json::from_str(REFERENCE).unwrap_or_else(|e| panic!("bad JSON: {e}"));
    let mut rep = Report::default();
    for case in section(&data, "interp2d", 1) {
        let name = case["name"].as_str().unwrap_or("?").to_string();
        let x = Array1::from_vec(floats(case, "x"));
        let y = Array1::from_vec(floats(case, "y"));
        let z = Array2::from_shape_vec((y.len(), x.len()), floats(case, "z")).expect("z shape");
        let qx = Array1::from_vec(floats(case, "qx"));
        let qy = Array1::from_vec(floats(case, "qy"));
        let scale = max_abs(z.iter().copied());
        let results = case["results"]
            .as_object()
            .unwrap_or_else(|| panic!("results"));
        for (kname, want_json) in results {
            let kind = match kname.as_str() {
                "linear" => Interp2dKind::Linear,
                "cubic" => Interp2dKind::Cubic,
                "quintic" => Interp2dKind::Quintic,
                other => panic!("unknown kind {other}"),
            };
            let want = floats_of(want_json);
            let tol = match kind {
                Interp2dKind::Quintic => 1e3 * TOL_2D * scale,
                _ => TOL_2D * scale,
            };
            let it = match Interp2d::new(&x.view(), &y.view(), &z.view(), kind) {
                Ok(it) => it,
                Err(e) => {
                    rep.fail(format!("{name} {kname}: Interp2d::new: {e}"));
                    continue;
                }
            };
            let via_fn = interp2d(&x.view(), &y.view(), &z.view(), kind).expect("interp2d()");
            let arr = it.evaluate_array(&qx.view(), &qy.view());
            for i in 0..qx.len() {
                let loc = || format!("{name} (x,y)=({:e},{:e})", qx[i], qy[i]);
                match it.evaluate(qx[i], qy[i]) {
                    Ok(v) => {
                        rep.check(&format!("Interp2d::evaluate {kname}"), v, want[i], tol, loc)
                    }
                    Err(e) => rep.fail(format!("{} evaluate: {e}", loc())),
                }
                match via_fn.evaluate(qx[i], qy[i]) {
                    Ok(v) => rep.check(&format!("interp2d() {kname}"), v, want[i], tol, loc),
                    Err(e) => rep.fail(format!("{} interp2d(): {e}", loc())),
                }
                match &arr {
                    Ok(a) => rep.check(
                        &format!("Interp2d::evaluate_array {kname}"),
                        a[i],
                        want[i],
                        tol,
                        loc,
                    ),
                    Err(e) => rep.fail(format!("{} evaluate_array: {e}", loc())),
                }
            }
            // evaluate_grid = the pointwise values on the Cartesian product
            let gx = qx.slice(scirs2_core::ndarray::s![..12]).to_owned();
            let gy = qy.slice(scirs2_core::ndarray::s![12..23]).to_owned();
            match it.evaluate_grid(&gx.view(), &gy.view()) {
                Ok(g) => {
                    for (i, &yv) in gy.iter().enumerate() {
                        for (j, &xv) in gx.iter().enumerate() {
                            let point = it.evaluate(xv, yv).expect("evaluate");
                            rep.check(
                                &format!("Interp2d::evaluate_grid {kname}"),
                                g[[i, j]],
                                point,
                                1e-13 * scale,
                                || format!("{name} grid ({i},{j})"),
                            );
                        }
                    }
                }
                Err(e) => rep.fail(format!("{name} {kname} evaluate_grid: {e}")),
            }
        }
    }
    rep.print_and_assert("Interp2d vs SciPy / mpmath references");
}

/// Linear reproduces `a + b x + c y + d x y`; the natural cubic spline reproduces the same
/// (rows are straight lines, so are the natural splines); the natural quintic spline reproduces
/// every `p(x) q(y)` with polynomials of degree <= 2; also outside the grid, where the query is
/// clamped (so the reference is the polynomial at the clamped point).  NaN gives NaN.
#[test]
fn interp2d_reproduces_polynomials_and_clamps() {
    let x = Array1::from_vec(geometric(-1.0, 2.0, 7, 1.2));
    let y = Array1::from_vec(geometric(0.5, 3.0, 6, 1.3));
    for (kind, name) in [
        (Interp2dKind::Linear, "linear"),
        (Interp2dKind::Cubic, "cubic"),
        (Interp2dKind::Quintic, "quintic"),
    ] {
        let f = |xv: f64, yv: f64| 1.5 + 0.7 * xv - 0.3 * yv + 0.2 * xv * yv;
        let g = |xv: f64, yv: f64| (1.0 + 0.5 * xv + 0.25 * xv * xv) * (2.0 - yv + 0.3 * yv * yv);
        let target: &dyn Fn(f64, f64) -> f64 = if kind == Interp2dKind::Quintic {
            &g
        } else {
            &f
        };
        let z = Array2::from_shape_fn((y.len(), x.len()), |(i, j)| target(x[j], y[i]));
        let it = Interp2d::new(&x.view(), &y.view(), &z.view(), kind).expect("construction");
        let scale = max_abs(z.iter().copied());
        let mut worst = 0.0_f64;
        for &(qx, qy) in &[
            (0.1, 1.0),
            (1.7, 2.9),
            (-0.8, 0.7),
            (-3.0, 1.2),
            (5.0, 1.2),
            (0.3, -2.0),
            (0.3, 9.0),
            (-4.0, 8.0),
        ] {
            let got = it.evaluate(qx, qy).expect("evaluate");
            let cx = f64::clamp(qx, x[0], x[x.len() - 1]);
            let cy = f64::clamp(qy, y[0], y[y.len() - 1]);
            worst = worst.max((got - target(cx, cy)).abs() / scale);
        }
        println!("Interp2d polynomial exactness / clamp {name}: worst relative error {worst:.3e}");
        assert!(worst < 1e-10, "{name}: {worst:e}");
        assert!(it.evaluate(f64::NAN, 1.0).expect("nan").is_nan(), "{name}");
        assert!(it.evaluate(1.0, f64::NAN).expect("nan").is_nan(), "{name}");
        let gnan = it
            .evaluate_grid(
                &Array1::from_vec(vec![0.0, f64::NAN]).view(),
                &Array1::from_vec(vec![1.0, f64::NAN, 2.0]).view(),
            )
            .expect("grid");
        assert!(
            gnan[[0, 0]].is_finite()
                && gnan[[1, 0]].is_nan()
                && gnan[[0, 1]].is_nan()
                && gnan[[2, 1]].is_nan(),
            "{name}: {gnan:?}"
        );
    }
}

#[test]
fn interp2d_rejects_invalid_grids() {
    let ok = Array1::from_vec(vec![0.0, 1.0, 2.0]);
    let z = Array2::<f64>::zeros((3, 3));
    for (label, xs) in [
        ("unsorted", vec![0.0, 2.0, 1.0]),
        ("duplicate", vec![0.0, 1.0, 1.0]),
        ("nan", vec![0.0, f64::NAN, 2.0]),
        ("infinite", vec![0.0, 1.0, f64::INFINITY]),
        ("descending", vec![2.0, 1.0, 0.0]),
    ] {
        let bad = Array1::from_vec(xs);
        for kind in [
            Interp2dKind::Linear,
            Interp2dKind::Cubic,
            Interp2dKind::Quintic,
        ] {
            assert!(
                Interp2d::new(&bad.view(), &ok.view(), &z.view(), kind).is_err(),
                "x {label} {kind:?}"
            );
            assert!(
                Interp2d::new(&ok.view(), &bad.view(), &z.view(), kind).is_err(),
                "y {label} {kind:?}"
            );
        }
    }
    let wrong = Array2::<f64>::zeros((2, 3));
    assert!(Interp2d::new(&ok.view(), &ok.view(), &wrong.view(), Interp2dKind::Linear).is_err());
    let two = Array1::from_vec(vec![0.0, 1.0]);
    let z2 = Array2::<f64>::zeros((2, 2));
    assert!(Interp2d::new(&two.view(), &two.view(), &z2.view(), Interp2dKind::Quintic).is_err());
    assert!(Interp2d::new(&two.view(), &two.view(), &z2.view(), Interp2dKind::Cubic).is_ok());
    let one = Array1::from_vec(vec![0.0]);
    let z1 = Array2::<f64>::zeros((1, 1));
    assert!(Interp2d::new(&one.view(), &one.view(), &z1.view(), Interp2dKind::Linear).is_err());
}

/// Power-of-two scaling of x, y and z scales `Interp2d` exactly.
#[test]
fn interp2d_is_exactly_invariant_under_power_of_two_scaling() {
    let data: Value = serde_json::from_str(REFERENCE).unwrap_or_else(|e| panic!("bad JSON: {e}"));
    let case = &section(&data, "interp2d", 1)[0];
    let x = Array1::from_vec(floats(case, "x"));
    let y = Array1::from_vec(floats(case, "y"));
    let z = Array2::from_shape_vec((y.len(), x.len()), floats(case, "z")).expect("z shape");
    let qx = floats(case, "qx");
    let qy = floats(case, "qy");
    for kind in [
        Interp2dKind::Linear,
        Interp2dKind::Cubic,
        Interp2dKind::Quintic,
    ] {
        let base = Interp2d::new(&x.view(), &y.view(), &z.view(), kind).expect("base");
        for &(sx, sy, sz) in &[
            (2.0_f64.powi(20), 2.0_f64.powi(-15), 2.0_f64.powi(30)),
            (2.0_f64.powi(-30), 2.0_f64.powi(25), 2.0_f64.powi(-40)),
        ] {
            let xs = x.mapv(|v| v * sx);
            let ys = y.mapv(|v| v * sy);
            let zs = z.mapv(|v| v * sz);
            let it = Interp2d::new(&xs.view(), &ys.view(), &zs.view(), kind).expect("scaled");
            for i in 0..qx.len() {
                let want = base.evaluate(qx[i], qy[i]).expect("base eval") * sz;
                let got = it.evaluate(qx[i] * sx, qy[i] * sy).expect("scaled eval");
                assert_eq!(
                    got.to_bits(),
                    want.to_bits(),
                    "{kind:?} q={i}: got {got:e} want {want:e}"
                );
            }
        }
    }
}

// ---------------------------------------------------------------------------
// src/grid.rs
// ---------------------------------------------------------------------------

#[test]
fn grid_helpers_match_numpy() {
    let data: Value = serde_json::from_str(REFERENCE).unwrap_or_else(|e| panic!("bad JSON: {e}"));
    let grid = &data["grid"];
    let mut failures = Vec::new();
    // create_regular_grid == numpy.linspace, bit for bit
    for row in section(grid, "linspace", 7) {
        let lo = num(&row["lo"]);
        let hi = num(&row["hi"]);
        let n = row["n"].as_u64().unwrap_or(0) as usize;
        let want = floats(row, "coords");
        let got = create_regular_grid(&[(lo, hi)], &[n]).expect("create_regular_grid");
        for i in 0..n {
            if got[0][i].to_bits() != want[i].to_bits() {
                failures.push(format!(
                    "linspace({lo:e}, {hi:e}, {n})[{i}]: got {:e}, numpy {:e}",
                    got[0][i], want[i]
                ));
            }
        }
    }
    // create_meshgrid == stacked meshgrid(indexing="ij")
    for row in section(grid, "meshgrid", 3) {
        let axes: Vec<Array1<f64>> = row["axes"]
            .as_array()
            .expect("axes")
            .iter()
            .map(|a| Array1::from_vec(floats_of(a)))
            .collect();
        let want: Vec<Vec<f64>> = row["points"]
            .as_array()
            .expect("points")
            .iter()
            .map(floats_of)
            .collect();
        let got = create_meshgrid(&axes).expect("meshgrid");
        if got.nrows() != want.len() {
            failures.push(format!("meshgrid rows {} != {}", got.nrows(), want.len()));
            continue;
        }
        for (r, w) in want.iter().enumerate() {
            for (c, &wv) in w.iter().enumerate() {
                if got[[r, c]].to_bits() != wv.to_bits() {
                    failures.push(format!(
                        "meshgrid [{r},{c}]: got {:e}, numpy {wv:e}",
                        got[[r, c]]
                    ));
                }
            }
        }
    }
    // calculate_grid_spacing = (c[-1] - c[0]) / (n - 1)
    for row in section(grid, "spacing", 2) {
        let axes: Vec<Array1<f64>> = row["axes"]
            .as_array()
            .expect("axes")
            .iter()
            .map(|a| Array1::from_vec(floats_of(a)))
            .collect();
        let want = floats(row, "spacing");
        let got = calculate_grid_spacing(&axes).expect("spacing");
        for (g, w) in got.iter().zip(&want) {
            // one correctly rounded subtraction and division: within 1 ulp of the exact value
            if (g - w).abs() > 2.0 * f64::EPSILON * w.abs() {
                failures.push(format!("spacing: got {g:e}, mpmath {w:e}"));
            }
        }
    }
    for f in failures.iter().take(20) {
        println!("FAILURE: {f}");
    }
    println!("SUMMARY (grid helpers): {} failures", failures.len());
    assert!(
        failures.is_empty(),
        "{} grid helper checks deviate",
        failures.len()
    );
}

fn transform_method(name: &str) -> GridTransformMethod {
    match name {
        "nearest" => GridTransformMethod::Nearest,
        "linear" => GridTransformMethod::Linear,
        "cubic" => GridTransformMethod::Cubic,
        other => panic!("unknown method {other}"),
    }
}

/// `map_grid_to_points` and `resample_grid_to_grid` against
/// `RegularGridInterpolator(bounds_error=False, fill_value=7.5)` (the spline reference is
/// SciPy's exact direct solve), same tolerances as the main test.
#[test]
fn grid_to_points_and_grid_to_grid_match_scipy() {
    let data: Value = serde_json::from_str(REFERENCE).unwrap_or_else(|e| panic!("bad JSON: {e}"));
    let mut rep = Report::default();
    for case in section(&data["grid"], "grid_to_points", 2) {
        let name = case["name"].as_str().unwrap_or("?").to_string();
        let points: Vec<Array1<f64>> = case["points"]
            .as_array()
            .expect("points")
            .iter()
            .map(|p| Array1::from_vec(floats_of(p)))
            .collect();
        let shape: Vec<usize> = points.iter().map(Array1::len).collect();
        let values = ArrayD::from_shape_vec(IxDyn(&shape), floats(case, "values")).expect("values");
        let d = points.len();
        let q_rows = case["queries"].as_array().expect("queries");
        let mut xi = Array2::zeros((q_rows.len(), d));
        for (i, r) in q_rows.iter().enumerate() {
            for (j, v) in floats_of(r).into_iter().enumerate() {
                xi[[i, j]] = v;
            }
        }
        let dst: Vec<Array1<f64>> = case["dst"]
            .as_array()
            .expect("dst")
            .iter()
            .map(|p| Array1::from_vec(floats_of(p)))
            .collect();
        let fill = num(&case["fill"]);
        let scale = max_abs(values.iter().copied()).max(fill.abs());
        for (mname, want_json) in case["to_points"].as_object().expect("to_points") {
            let method = transform_method(mname);
            let want = floats_of(want_json);
            let want_grid = floats_of(&case["to_grid"][mname.as_str()]);
            // spline kinds: the amplification of the weights is small inside / near the grid;
            // outside the grid the value is the fill value, so the plain 1e-12 bound applies
            let tol = |w: f64| TOL * scale.max(w.abs());
            match map_grid_to_points(&points, &values.view(), &xi.view(), method, fill) {
                Ok(got) => {
                    for i in 0..want.len() {
                        rep.check(
                            &format!("map_grid_to_points {mname}"),
                            got[i],
                            want[i],
                            tol(want[i]),
                            || format!("{name} q={:?}", row_of(&xi, i)),
                        );
                    }
                }
                Err(e) => rep.fail(format!("{name} {mname} map_grid_to_points: {e}")),
            }
            match resample_grid_to_grid(&points, &values.view(), &dst, method, fill) {
                Ok(got) => {
                    let want_shape: Vec<usize> = dst.iter().map(Array1::len).collect();
                    if got.shape() != want_shape.as_slice() {
                        rep.fail(format!(
                            "{name} {mname} grid shape {:?} != {want_shape:?}",
                            got.shape()
                        ));
                        continue;
                    }
                    for (i, g) in got.iter().enumerate() {
                        rep.check(
                            &format!("resample_grid_to_grid {mname}"),
                            *g,
                            want_grid[i],
                            tol(want_grid[i]),
                            || format!("{name} flat={i}"),
                        );
                    }
                }
                Err(e) => rep.fail(format!("{name} {mname} resample_grid_to_grid: {e}")),
            }
        }
        // Cubic needs 4 points per source axis: an error, not a silent fallback to linear
        let short: Vec<Array1<f64>> = points
            .iter()
            .map(|p| p.slice(scirs2_core::ndarray::s![..3]).to_owned())
            .collect();
        let mut v = values.clone();
        for a in 0..d {
            v = v.slice_axis(Axis(a), (0..3).into()).to_owned();
        }
        if map_grid_to_points(
            &short,
            &v.view(),
            &xi.view(),
            GridTransformMethod::Cubic,
            fill,
        )
        .is_ok()
        {
            rep.fail(format!("{name}: Cubic with 3 points per axis did not fail"));
        }
    }
    rep.print_and_assert("grid.rs grid-to-points / grid-to-grid vs SciPy");
}

/// `resample_to_grid` against `scipy.interpolate.griddata(points, values, mesh, method,
/// fill_value=-9.5)`.  `resample_to_grid` delegates to `griddata::griddata`, so its `Linear` /
/// `Cubic` results are exactly as good as that function's.  Tolerance 1e-9 * max|values| (the
/// Delaunay-based barycentric weights are well conditioned, but the triangulation of nearly
/// degenerate configurations may differ by an ulp-level choice; the Halton points here are in
/// general position).
fn scattered_to_grid_check(methods: &[&str]) {
    let data: Value = serde_json::from_str(REFERENCE).unwrap_or_else(|e| panic!("bad JSON: {e}"));
    let mut rep = Report::default();
    for case in section(&data["grid"], "scattered_to_grid", 2) {
        let name = case["name"].as_str().unwrap_or("?").to_string();
        let p_rows = case["points"].as_array().expect("points");
        let d = floats_of(&p_rows[0]).len();
        let mut points = Array2::zeros((p_rows.len(), d));
        for (i, r) in p_rows.iter().enumerate() {
            for (j, v) in floats_of(r).into_iter().enumerate() {
                points[[i, j]] = v;
            }
        }
        let values = Array1::from_vec(floats(case, "values"));
        let shape: Vec<usize> = case["shape"]
            .as_array()
            .expect("shape")
            .iter()
            .map(|v| v.as_u64().unwrap_or(0) as usize)
            .collect();
        let bounds: Vec<(f64, f64)> = case["bounds"]
            .as_array()
            .expect("bounds")
            .iter()
            .map(|b| {
                let v = floats_of(b);
                (v[0], v[1])
            })
            .collect();
        let fill = num(&case["fill"]);
        let scale = max_abs(values.iter().copied()).max(fill.abs());
        for (mname, want_json) in case["results"].as_object().expect("results") {
            if !methods.contains(&mname.as_str()) {
                continue;
            }
            let want = floats_of(want_json);
            match resample_to_grid(
                &points.view(),
                &values.view(),
                &shape,
                &bounds,
                transform_method(mname),
                fill,
            ) {
                Ok((coords, grid)) => {
                    if coords.len() != d || grid.shape() != shape.as_slice() {
                        rep.fail(format!(
                            "{name} {mname}: wrong output shape {:?}",
                            grid.shape()
                        ));
                        continue;
                    }
                    for (i, g) in grid.iter().enumerate() {
                        rep.check(
                            &format!("resample_to_grid {mname} {name}"),
                            *g,
                            want[i],
                            1e-9 * scale,
                            || format!("{name} flat={i}"),
                        );
                    }
                }
                Err(e) => rep.fail(format!("{name} {mname}: resample_to_grid: {e}")),
            }
        }
    }
    rep.print_and_assert("grid.rs resample_to_grid vs scipy.interpolate.griddata");
}

#[test]
fn scattered_to_grid_nearest_matches_scipy_griddata() {
    scattered_to_grid_check(&["nearest"]);
}

#[test]
fn scattered_to_grid_linear_and_cubic_match_scipy_griddata() {
    scattered_to_grid_check(&["linear", "cubic"]);
}

#[test]
fn grid_functions_reject_inconsistent_input() {
    let x = Array1::from_vec(vec![0.0, 1.0, 2.0, 3.0]);
    let v = ArrayD::from_shape_vec(IxDyn(&[4]), vec![0.0, 1.0, 4.0, 9.0]).expect("shape");
    let q = Array2::from_shape_vec((1, 2), vec![0.5, 0.5]).expect("shape");
    // two query columns for a 1-D grid
    assert!(map_grid_to_points(
        std::slice::from_ref(&x),
        &v.view(),
        &q.view(),
        GridTransformMethod::Linear,
        0.0
    )
    .is_err());
    // coordinates / values length mismatch
    assert!(map_grid_to_points(
        &[Array1::from_vec(vec![0.0, 1.0])],
        &v.view(),
        &Array2::zeros((1, 1)).view(),
        GridTransformMethod::Linear,
        0.0
    )
    .is_err());
    assert!(resample_grid_to_grid(
        std::slice::from_ref(&x),
        &v.view(),
        &[x.clone(), x.clone()],
        GridTransformMethod::Linear,
        0.0
    )
    .is_err());
    assert!(create_regular_grid(&[(1.0, 0.0)], &[4]).is_err());
    assert!(create_regular_grid(&[(0.0, 1.0)], &[1]).is_err());
    assert!(create_meshgrid::<f64>(&[]).is_err());
    assert!(calculate_grid_spacing(&[Array1::from_vec(vec![1.0])]).is_err());
}

#[test]
#[should_panic(expected = "lacks the section")]
fn missing_section_is_a_failure() {
    let data: Value = serde_json::json!({ "cases": [] });
    let _ = section(&data, "errors", MIN_ERRORS);
}

#[test]
fn reference_file_has_every_section() {
    let data: Value = serde_json::from_str(REFERENCE).unwrap_or_else(|e| panic!("bad JSON: {e}"));
    let _ = section(&data, "cases", MIN_CASES);
    let _ = section(&data, "errors", MIN_ERRORS);
    assert!(data.get("nan_values").is_some() && data.get("misc").is_some());
}

// ---------------------------------------------------------------------------
// helpers shared (by copy) with the other `*_reference.rs` files of this crate
// ---------------------------------------------------------------------------

fn section<'a>(data: &'a Value, key: &str, min_rows: usize) -> &'a Vec<Value> {
    let rows = data
        .get(key)
        .and_then(Value::as_array)
        .unwrap_or_else(|| panic!("reference data lacks the section \"{key}\""));
    assert!(
        rows.len() >= min_rows,
        "reference section \"{key}\" has {} rows, expected at least {min_rows}",
        rows.len()
    );
    rows
}

fn num(v: &Value) -> f64 {
    v.as_str()
        .unwrap_or_else(|| panic!("number is not a string: {v}"))
        .parse::<f64>()
        .unwrap_or_else(|e| panic!("bad number {v}: {e}"))
}

fn floats_of(v: &Value) -> Vec<f64> {
    v.as_array()
        .unwrap_or_else(|| panic!("not an array: {v}"))
        .iter()
        .map(num)
        .collect()
}

fn floats_of_numbers(v: &Value) -> Vec<f64> {
    floats_of(v)
}

fn floats(v: &Value, key: &str) -> Vec<f64> {
    floats_of(v.get(key).unwrap_or_else(|| panic!("missing array {key}")))
}

fn max_abs(values: impl Iterator<Item = f64>) -> f64 {
    values.fold(0.0_f64, |m, v| if v.is_nan() { m } else { m.max(v.abs()) })
}

fn row_of(xi: &Array2<f64>, i: usize) -> Vec<f64> {
    xi.row(i).to_vec()
}

fn select_rows(xi: &Array2<f64>, rows: &[usize]) -> Array2<f64> {
    let mut out = Array2::zeros((rows.len(), xi.ncols()));
    for (k, &i) in rows.iter().enumerate() {
        out.row_mut(k).assign(&xi.row(i));
    }
    out
}

fn geometric(lo: f64, hi: f64, n: usize, ratio: f64) -> Vec<f64> {
    (0..n)
        .map(|i| lo + (hi - lo) * (ratio.powi(i as i32) - 1.0) / (ratio.powi(n as i32 - 1) - 1.0))
        .collect()
}

fn halton(mut index: usize, base: usize) -> f64 {
    let (mut f, mut r) = (1.0, 0.0);
    while index > 0 {
        f /= base as f64;
        r += f * (index % base) as f64;
        index /= base;
    }
    r
}

#[derive(Default)]
struct Worst {
    checked: usize,
    failed: usize,
    worst_abs: f64,
    worst_ratio: f64,
    worst_where: String,
}

#[derive(Default)]
struct Report {
    buckets: BTreeMap<String, Worst>,
    failures: Vec<String>,
}

impl Report {
    /// Compare with an absolute tolerance `tol`.
    fn check(&mut self, bucket: &str, got: f64, want: f64, tol: f64, loc: impl FnOnce() -> String) {
        let w = self.buckets.entry(bucket.to_string()).or_default();
        w.checked += 1;
        let abs = if got.is_finite() {
            (got - want).abs()
        } else {
            f64::INFINITY
        };
        let ratio = if tol > 0.0 {
            abs / tol
        } else if abs == 0.0 {
            0.0
        } else {
            f64::INFINITY
        };
        let bad = abs.is_nan() || abs > tol;
        let improves = ratio > w.worst_ratio || w.worst_where.is_empty();
        if !bad && !improves {
            return;
        }
        let place = loc();
        if bad {
            w.failed += 1;
            if self.failures.len() < 2000 {
                self.failures.push(format!(
                    "{bucket} {place}: got={got:e} want={want:e} err={abs:.3e} tol={tol:.3e}"
                ));
            }
        }
        if improves {
            w.worst_ratio = ratio;
            w.worst_abs = abs;
            w.worst_where = format!("{place} got={got:e} want={want:e}");
        }
    }

    /// Require NaN.
    fn check_nan(&mut self, bucket: &str, got: f64, loc: impl FnOnce() -> String) {
        let w = self.buckets.entry(bucket.to_string()).or_default();
        w.checked += 1;
        if !got.is_nan() {
            w.failed += 1;
            let line = format!("{bucket} {}: got={got:e}, expected NaN", loc());
            if w.worst_where.is_empty() {
                w.worst_where = line.clone();
            }
            self.failures.push(line);
        }
    }

    fn fail(&mut self, line: String) {
        self.failures.push(line);
    }

    fn print_and_assert(&self, what: &str) {
        println!(
            "{:<40} {:>7} {:>7} {:>11} {:>11}  worst at",
            "method | mode", "checked", "failed", "worst_abs", "worst/tol"
        );
        for (k, w) in &self.buckets {
            println!(
                "{:<40} {:>7} {:>7} {:>11.3e} {:>11.3e}  {}",
                k, w.checked, w.failed, w.worst_abs, w.worst_ratio, w.worst_where
            );
        }
        let total: usize = self.buckets.values().map(|w| w.failed).sum();
        for f in self.failures.iter().take(20) {
            println!("FAILURE: {f}");
        }
        println!(
            "SUMMARY ({what}): {total} mismatching comparisons, {} failure lines",
            self.failures.len()
        );
        assert!(
            self.failures.is_empty(),
            "{what}: {} checks deviate from the SciPy reference; the first 20 are printed above",
            self.failures.len()
        );
    }
}
