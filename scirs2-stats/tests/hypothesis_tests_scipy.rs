//! Hypothesis tests against a table of SciPy 1.18 results on random samples
//! with and without ties (`tests/data/hypothesis_tests_scipy.json`).
//!
//! `SCIRS2_HYPOTHESIS_TABLE` may name another table in the same format, e.g. a
//! larger one.

use scirs2_core::ndarray::{Array1, Array2, ArrayView1};
use scirs2_stats::contingency::chi2_contingency;
use scirs2_stats::*;
use serde_json::Value;

fn floats(v: &Value) -> Array1<f64> {
    v.as_array()
        .expect("array")
        .iter()
        .map(|v| v.as_f64().expect("number"))
        .collect()
}

fn matrix(v: &Value) -> Array2<f64> {
    let rows: Vec<Array1<f64>> = v.as_array().expect("rows").iter().map(floats).collect();
    let flat = rows.iter().flat_map(|r| r.to_vec()).collect();
    Array2::from_shape_vec((rows.len(), rows[0].len()), flat).expect("rectangular")
}

/// Relative agreement; `floor` is the absolute error SciPy's own reference has.
fn close(got: f64, want: f64, tolerance: f64, floor: f64) -> bool {
    got == want || (got - want).abs() <= tolerance * want.abs().max(got.abs()) + floor
}

/// Results of the function(s) under test that must reproduce one table entry
fn evaluate(case: &Value) -> Vec<(f64, f64)> {
    let x = floats_or_empty(case, "x");
    let y = floats_or_empty(case, "y");
    let (xv, yv) = (x.view(), y.view());
    let text = |key: &str| case[key].as_str().unwrap_or_default();
    let alternative = text("alternative");
    let correction = case["correction"].as_bool().unwrap_or_default();
    let structured = |r: error::StatsResult<nonparametric::NonparametricTestResult<f64>>| {
        let r = r.expect("test");
        (r.statistic, r.pvalue)
    };
    match text("test") {
        "ks_2samp" => vec![
            ks_2samp(&xv, &yv, alternative).expect("ks"),
            structured(nonparametric::ks_2samp(&xv, &yv, alternative)),
        ],
        "mann_whitney" => vec![
            mann_whitney(&xv, &yv, alternative, correction).expect("mwu"),
            structured(mann_whitney_u(&xv, &yv, alternative, correction)),
        ],
        "mann_whitney_exact" => vec![structured(mann_whitney_u_exact(&xv, &yv, alternative))],
        "wilcoxon" => {
            let mut results = Vec::new();
            let zero_method = text("zero_method");
            if alternative == "two-sided" {
                results.push(wilcoxon(&xv, &yv, zero_method, correction).expect("wilcoxon"));
            }
            if zero_method == "wilcox" {
                results.push(structured(wilcoxon_signed_rank(
                    &xv,
                    &yv,
                    alternative,
                    correction,
                )));
            }
            results
        }
        "sign" => vec![structured(sign_test(&xv, &yv, alternative))],
        "pearson" => vec![pearsonr(&xv, &yv, alternative).expect("pearson")],
        "spearman" => vec![spearmanr(&xv, &yv, alternative).expect("spearman")],
        "point_biserial" => vec![point_biserialr(&xv, &yv, alternative).expect("pb")],
        "kendall" => vec![kendalltau(&xv, &yv, text("method"), alternative).expect("kendall")],
        "friedman" => {
            let rows = matrix(&case["rows"]);
            vec![
                friedman(&rows.view()).expect("friedman"),
                structured(friedman_test(&rows.view())),
            ]
        }
        "normaltest" => vec![dagostino_k2(&xv).expect("normaltest")],
        "anderson" => vec![
            anderson_darling(&xv).expect("anderson"),
            structured(anderson_darling_test(&xv)),
        ],
        "chi2_contingency" => {
            let rows = matrix(&case["rows"]);
            let (statistic, p, _, _) =
                chi2_contingency(&rows.view(), correction, case["lambda_"].as_str())
                    .expect("chi2_contingency");
            let mut results = vec![(statistic, p)];
            if case["lambda_"].is_null() {
                let counts = rows.mapv(|v| v as i64);
                let result = if rows.dim() == (2, 2) && correction {
                    chi2_yates::<f64, i64>(&counts.view())
                } else {
                    chi2_independence::<f64, i64>(&counts.view())
                }
                .expect("chi2");
                results.push((result.statistic, result.p_value));
            }
            results
        }
        "chi2_gof" => {
            let counts = floats(&case["counts"]).mapv(|v| v as i64);
            let result = chi2_gof::<f64, i64>(&counts.view(), None).expect("gof");
            vec![(result.statistic, result.p_value)]
        }
        other => panic!("unknown test {other}"),
    }
}

fn floats_or_empty(case: &Value, key: &str) -> Array1<f64> {
    case.get(key)
        .map_or_else(|| Array1::zeros(0), |v| floats(v))
}

fn table() -> Vec<Value> {
    let path = std::env::var("SCIRS2_HYPOTHESIS_TABLE").unwrap_or_else(|_| {
        concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/tests/data/hypothesis_tests_scipy.json"
        )
        .to_string()
    });
    let text = std::fs::read_to_string(path).expect("reference table");
    let table: Value = serde_json::from_str(&text).expect("JSON");
    table["cases"].as_array().expect("cases").clone()
}

fn report(failures: Vec<String>, checked: usize) {
    assert!(checked > 0);
    assert!(
        failures.is_empty(),
        "{} of {checked} comparisons failed:\n{}",
        failures.len(),
        failures
            .iter()
            .take(12)
            .cloned()
            .collect::<Vec<_>>()
            .join("\n")
    );
}

#[test]
fn statistics_and_p_values() {
    let mut failures = Vec::new();
    let mut checked = 0;
    for case in table() {
        let (Some(statistic), Some(p)) = (case["statistic"].as_f64(), case["p"].as_f64()) else {
            continue;
        };
        for (got_statistic, got_p) in evaluate(&case) {
            checked += 1;
            // SciPy forms some p-values as 1 - cdf
            if !close(got_statistic, statistic, 1e-11, 1e-13) || !close(got_p, p, 1e-9, 2e-14) {
                failures.push(format!("got ({got_statistic:e}, {got_p:e}) for {case}"));
            }
        }
    }
    report(failures, checked);
}

#[test]
fn regressions_and_multiple_comparisons() {
    let mut failures = Vec::new();
    let mut checked = 0;
    for case in table() {
        match case["test"].as_str().unwrap_or_default() {
            "linregress" => {
                let (x, y) = (floats(&case["x"]), floats(&case["y"]));
                let want = floats(&case["want"]);
                let got = linregress(&x.view(), &y.view()).expect("linregress");
                let got = [got.0, got.1, got.2, got.3, got.4];
                checked += 1;
                // The intercept is a difference of terms of the size of y.
                if !got
                    .iter()
                    .zip(&want)
                    .all(|(&g, &w)| close(g, w, 1e-10, 1e-13))
                {
                    failures.push(format!("got {got:?} for {case}"));
                }
            }
            "theil" => {
                let (x, y) = (floats(&case["x"]), floats(&case["y"]));
                let want = floats(&case["want"]);
                let r = theilslopes(&x.view(), &y.view(), case["level"].as_f64(), None)
                    .expect("theilslopes");
                let got = [r.slope, r.intercept, r.slope_low, r.slope_high];
                checked += 1;
                if !got
                    .iter()
                    .zip(&want)
                    .all(|(&g, &w)| close(g, w, 1e-12, 1e-13))
                {
                    failures.push(format!("got {got:?} for {case}"));
                }
            }
            "tukey" => {
                let groups: Vec<Array1<f64>> = case["rows"]
                    .as_array()
                    .expect("groups")
                    .iter()
                    .map(floats)
                    .collect();
                let views: Vec<ArrayView1<f64>> = groups.iter().map(|g| g.view()).collect();
                let refs: Vec<&ArrayView1<f64>> = views.iter().collect();
                let got = tukey_hsd(&refs, 0.05).expect("tukey");
                let want = case["pairs"].as_array().expect("pairs");
                assert_eq!(got.len(), want.len());
                for ((i, j, difference, p, significant), want) in got.into_iter().zip(want) {
                    let want = floats(want);
                    checked += 1;
                    if (i as f64, j as f64) != (want[0], want[1])
                        || !close(difference, want[2], 1e-11, 1e-13)
                        // accuracy of scipy.stats.studentized_range
                        || !close(p, want[3], 1e-7, 1e-10)
                        || significant != (want[3] <= 0.05)
                    {
                        failures.push(format!("got {difference} {p} for {i} {j} of {case}"));
                    }
                }
            }
            _ => {}
        }
    }
    report(failures, checked);
}
