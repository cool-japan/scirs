//! Regression tests with values from SciPy 1.18 or closed forms. Random samples
//! are covered by `hypothesis_tests_scipy.rs`.

use scirs2_core::ndarray::{array, Array1, Array2, Axis};
use scirs2_stats::contingency::chi2_contingency;
use scirs2_stats::mstats::{masked_corrcoef, masked_kurtosis, masked_skew, MaskedArray};
use scirs2_stats::multiple_testing::sidak;
use scirs2_stats::{
    chi2_gof, kendall_tau, kendalltau, linregress, partial_corrr, pearsonr, point_biserialr,
    shapiro_wilk, shapiro_wilk_with_scores, spearmanr, theilslopes, tukey_hsd, NormalScores,
};

#[track_caller]
fn close(got: f64, want: f64, tolerance: f64) {
    assert!(
        got == want || (got - want).abs() <= tolerance * want.abs(),
        "got {got:e}, want {want:e}"
    );
}

#[test]
fn kendall_tau_variants() {
    let x = array![1.0, 2.0, 3.0, 4.0, 5.0];
    let reversed = array![5.0, 4.0, 3.0, 2.0, 1.0];
    for method in ["b", "c"] {
        close(
            kendall_tau(&x, &reversed, method).expect("tau"),
            -1.0,
            1e-15,
        );
        let constant = Array1::from_elem(5, 0.1);
        assert!(kendall_tau(&x, &constant, method).is_err(), "{method}");
        assert!(kendall_tau(&constant, &x, method).is_err(), "{method}");
    }
    // Exact p-values of small samples without ties, 2/20! included
    let x: Array1<f64> = (0..20).map(f64::from).collect();
    let (tau, p) = kendalltau(&x, &(-&x), "b", "two-sided").expect("tau");
    assert_eq!(tau, -1.0);
    close(p, 8.22063524662433e-19, 1e-12);
    let x = array![1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0];
    let y = array![1.0, 3.0, 2.0, 4.0, 6.0, 5.0, 7.0];
    let (tau, p) = kendalltau(&x, &y, "b", "two-sided").expect("tau");
    close(tau, 17.0 / 21.0, 1e-15);
    close(p, 0.010714285714285714, 1e-13);
}

#[test]
fn one_sided_correlation_p_values() {
    let x = array![1.0, 2.0, 3.0, 4.0];
    let y = array![1.0, 3.0, 2.0, 4.0];
    for (alternative, want) in [("less", 0.9), ("greater", 0.1), ("two-sided", 0.2)] {
        let (r, p) = pearsonr(&x, &y, alternative).expect("pearsonr");
        close(r, 0.8, 1e-14);
        close(p, want, 1e-13);
        let (_, p) = spearmanr(&x, &y, alternative).expect("spearmanr");
        close(p, want, 1e-13);
    }
    let binary = array![0.0, 0.0, 1.0, 1.0];
    let p = |alternative| point_biserialr(&binary, &x, alternative).expect("rpb").1;
    close(p("less") + p("greater"), 1.0, 1e-14);
    close(p("two-sided"), 2.0 * p("greater"), 1e-13);

    // Correlation of least-squares residuals, n - 3 degrees of freedom
    let x = array![10.0, 8.0, 13.0, 9.0, 11.0, 14.0, 6.0, 4.0, 12.0, 7.0, 5.0];
    let y = array![8.04, 6.95, 7.58, 8.81, 8.33, 9.96, 7.24, 4.26, 10.84, 4.82, 5.68];
    let z = array![7.0, 5.0, 8.0, 7.0, 8.0, 7.0, 5.0, 3.0, 9.0, 4.0, 6.0];
    let z: Array2<f64> = z.insert_axis(Axis(1));
    for (alternative, want) in [
        ("two-sided", 0.2518802666557852),
        ("less", 0.8740598666721073),
        ("greater", 0.1259401333278926),
    ] {
        let (r, p) = partial_corrr(&x, &y, &z, alternative).expect("partial");
        close(r, 0.40014791203339545, 1e-11);
        close(p, want, 1e-11);
    }
}

#[test]
fn contingency_tables() {
    let table = array![[0.0, 4.0], [3.0, 6.0]];
    let (g, p, dof, _) = chi2_contingency(&table.view(), true, Some("log-likelihood")).expect("g");
    close(g, 0.395985979098403, 1e-13);
    close(p, 0.5291695796440201, 1e-12);
    assert_eq!(dof, 1);
    let table = array![[8.0f64, 2.0], [3.0, 9.0]];
    let (_, p, _, _) = chi2_contingency(&table.view(), true, None).expect("chi2");
    assert!((p - 0.0323).abs() < 5e-5, "{p}");
    let table = array![[200.0, 10.0], [10.0, 200.0]];
    let (_, p, _, _) = chi2_contingency(&table.view(), false, None).expect("chi2");
    close(p, 9.44577235126201e-77, 1e-11);

    let gof = chi2_gof::<f64, i32>(&array![8, 2, 5, 9].view(), None).expect("gof");
    assert!((gof.p_value - 0.172).abs() < 5e-4, "{}", gof.p_value);
}

#[test]
fn line_fits() {
    let (x, y) = (array![0.0, 1e-10, 2e-10], array![1.0, 2.0, 4.0]);
    let (slope, intercept, r, p, stderr) = linregress(&x.view(), &y.view()).expect("fit");
    close(slope, 1.5e10, 1e-14);
    close(intercept, 0.8333333333333335, 1e-13);
    close(r, 0.9819805060619657, 1e-14);
    close(p, 0.12103771832367666, 1e-10);
    close(stderr, 2886751345.948128, 1e-10);
    // The mean of three 0.1 is not 0.1, which must not pass for variation.
    for c in [0.0, 0.1, 1e10] {
        let constant = Array1::from_elem(3, c);
        assert!(linregress(&constant.view(), &y.view()).is_err());
    }

    let x: Array1<f64> = (0..10).map(f64::from).collect();
    let y = array![0.0, 1.2, 1.9, 3.3, 3.8, 5.1, 9.0, 7.2, 7.7, 9.1];
    for method in [None, Some("approximate"), Some("exact")] {
        let fit = theilslopes(&x.view(), &y.view(), None, method).expect("theil");
        close(fit.slope, 1.0, 1e-14);
        assert!((fit.intercept + 0.05).abs() < 1e-13);
        close(fit.slope_low, 0.95, 1e-13);
        close(fit.slope_high, 1.1, 1e-13);
    }
    assert!(theilslopes(&x.view(), &y.view(), None, Some("other")).is_err());
}

#[test]
fn sidak_keeps_small_p_values() {
    let adjusted = sidak(&[1e-20, 0.5], 0.05).expect("sidak").pvalues_corrected;
    close(adjusted[0], 2e-20, 1e-14);
    close(adjusted[1], 0.75, 1e-14);
}

#[test]
fn masked_moments_and_correlations() {
    let masked = |v: &[f64]| MaskedArray::fromdata(Array1::from(v.to_vec()));
    for (data, skew, skew_g, kurtosis, kurtosis_g) in [
        (
            vec![0.0, 0.0, 0.0, 1.0],
            1.1547005383792515,
            2.0,
            -0.6666666666666665,
            4.0,
        ),
        (
            vec![1.0, 2.0, 2.0, 5.0, 9.0, 4.0],
            0.9126161709862984,
            1.2496511579829683,
            -0.37890051325531093,
            1.3948735030053436,
        ),
    ] {
        let x = masked(&data);
        close(masked_skew(&x, true).expect("skew"), skew, 1e-13);
        close(masked_skew(&x, false).expect("skew"), skew_g, 1e-13);
        let k = |fisher, bias| masked_kurtosis(&x, fisher, bias).expect("kurtosis");
        close(k(true, true), kurtosis, 1e-12);
        close(k(true, false), kurtosis_g, 1e-12);
        close(k(false, true), kurtosis + 3.0, 1e-12);
    }

    // The last pair is masked in y only and must leave both samples.
    let x = [1.0, 2.0, 2.0, 3.0, 4.0, 4.0, -50.0];
    let y = [2.0, 1.0, 3.0, 3.0, 5.0, 4.0, 99.0];
    let mut mask = Array1::from_elem(7, true);
    mask[6] = false;
    for (method, want) in [
        ("pearson", 0.8174238913695991),
        ("spearman", 0.8508410434878082),
        ("kendall", 0.7412493166611013),
    ] {
        for unit in [1.0, 1e100, 1e-100] {
            let y = MaskedArray::new(Array1::from(y.to_vec()) * unit, mask.clone()).expect("y");
            let x = MaskedArray::fromdata(Array1::from(x.to_vec()) * unit);
            close(
                masked_corrcoef(&x, &y, method).expect("corrcoef"),
                want,
                1e-13,
            );
        }
    }
    let x = masked(&x);
    assert!(scirs2_stats::mstats::masked_mean(&x, Some(1)).is_err());
    assert!(scirs2_stats::mstats::masked_var(&x, 1, Some(1)).is_err());
    assert!(scirs2_stats::mstats::masked_std(&x, 1, Some(1)).is_err());
    assert!(scirs2_stats::mstats::masked_mean(&x, Some(0)).is_ok());
}

#[test]
fn shapiro_wilk_scores() {
    let x = array![0.0f64, 1.0, 2.0, 4.0, 8.0];
    let (w, p) = shapiro_wilk_with_scores(&x.view(), NormalScores::Exact).expect("swilk");
    close(w, 0.912400656158813, 1e-14);
    close(p, 0.482150530173392, 1e-12);
    let default = shapiro_wilk(&x.view()).expect("swilk");
    let as111 = shapiro_wilk_with_scores(&x.view(), NormalScores::default()).expect("swilk");
    assert_eq!(default, as111);
    // The AS 111 quantiles move W by about 2e-11 on this sample.
    close(default.0, w, 1e-10);
    assert!((default.0 - w).abs() > 1e-12);
}

/// Two groups are the two-sided t test.
#[test]
fn tukey_with_two_groups() {
    let (a, b) = (array![1.0f64, 2.0, 3.0], array![3.0, 5.0, 4.0]);
    let pairs = tukey_hsd(&[&a.view(), &b.view()], 0.05).expect("tukey");
    let (i, j, difference, p, significant) = pairs[0];
    assert_eq!((i, j, pairs.len()), (0, 1, 1));
    close(difference.abs(), 2.0, 1e-14);
    // t = sqrt(6), 4 degrees of freedom
    close(p, 0.07048399691021993, 1e-9);
    assert!(!significant);
    let pairs = tukey_hsd(&[&a.view(), &b.view()], 0.08).expect("tukey");
    assert!(pairs[0].4);
}
