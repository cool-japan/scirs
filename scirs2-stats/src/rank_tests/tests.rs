//! Reference values from SciPy 1.18 or, for tails SciPy cannot resolve, from
//! exact counting with mpmath. Random samples are compared in
//! `tests/hypothesis_tests_scipy.rs`.

use super::{assert_rel, sign::binomial_half_cdf};
use crate::nonparametric as np;
use crate::tests::{self as tuple, dagostino_k2};
use scirs2_core::ndarray::{array, s, Array1};

/// `1 / C(60, 30)`
const SEPARATED_30_30: f64 = 8.455616946072367778845e-18;

fn range(from: u32, to: u32) -> Array1<f64> {
    (from..=to).map(|v| v as f64).collect()
}

#[test]
fn sign_test_both_tails() {
    let (x, y) = (array![1.0, 2.0, 3.0, 4.0], array![2.0, 3.0, 4.0, 4.0]);
    let p = |alternative| {
        np::sign_test(&x.view(), &y.view(), alternative)
            .expect("sign test")
            .pvalue
    };
    assert_eq!(p("greater"), 1.0);
    assert_eq!(p("less"), 0.125);
    assert_eq!(p("two-sided"), 0.25);

    let (ones, zeros) = (Array1::<f64>::ones(60), Array1::<f64>::zeros(60));
    let r = np::sign_test(&ones.view(), &zeros.view(), "greater").expect("sign test");
    assert_rel(r.pvalue, (-60.0f64).exp2(), 1e-15, "60 of 60");
}

#[test]
fn symmetric_binomial_distribution() {
    for (n, k, want) in [
        (100, 20, 5.579544528625976e-10),
        (1000, 400, 1.3642320780330092e-10),
        (1001, 500, 0.5),
        (5000, 2000, 6.501155002601886e-46),
    ] {
        assert_rel(binomial_half_cdf(k, n), want, 1e-13, "cdf");
        assert_rel(binomial_half_cdf(n - k - 1, n), 1.0 - want, 1e-15, "sf");
    }
}

#[test]
fn mann_whitney_reports_u_of_the_first_sample() {
    let (x, y) = (array![2.0, 2.0, 3.0], array![1.0, 2.0, 2.0]);
    let (u, p) = tuple::mann_whitney(&x.view(), &y.view(), "two-sided", true).expect("mwu");
    assert_eq!(u, 7.0);
    assert_rel(p, 0.301699582478348, 1e-13, "mann_whitney");
    let r = np::mann_whitney_u(&x.view(), &y.view(), "two-sided", true).expect("mwu");
    assert_eq!((r.statistic, r.pvalue), (u, p));

    let same = array![1.0, 1.0];
    let (_, p) = tuple::mann_whitney(&same.view(), &same.view(), "less", false).expect("mwu");
    assert_eq!(p, 1.0);
    let nan = array![1.0, f64::NAN];
    assert!(tuple::mann_whitney(&x.view(), &nan.view(), "less", false).is_err());
    // Ties are equal values, not values closer than some absolute distance.
    let tiny = (&x * 1e-200, &y * 1e-200);
    let r = np::mann_whitney_u(&tiny.0.view(), &tiny.1.view(), "two-sided", true).expect("mwu");
    assert_eq!(r.pvalue, {
        let r = np::mann_whitney_u(&x.view(), &y.view(), "two-sided", true).expect("mwu");
        r.pvalue
    });
}

#[test]
fn exact_mann_whitney() {
    let exact = |x: &Array1<f64>, y: &Array1<f64>, alternative: &str| {
        np::mann_whitney_u_exact(&x.view(), &y.view(), alternative)
    };
    let p = |x: &Array1<f64>, y: &Array1<f64>, alternative: &str| {
        exact(x, y, alternative).expect("exact").pvalue
    };
    let (x, y) = (range(1, 3), range(4, 24));
    assert_rel(p(&x, &y, "two-sided"), 1.0 / 1012.0, 1e-14, "two-sided");
    assert_rel(p(&x, &y, "less"), 1.0 / 2024.0, 1e-14, "less");
    assert_eq!(p(&x, &y, "greater"), 1.0);
    assert_rel(p(&y, &x, "greater"), 1.0 / 2024.0, 1e-14, "swapped");

    let (x, y) = (range(1, 30), range(31, 60));
    assert_rel(p(&x, &y, "less"), SEPARATED_30_30, 1e-12, "far tail");

    // ties within and between the samples
    assert!(exact(&array![1.0, 1.0], &array![2.0], "less").is_err());
    assert!(exact(&array![1.0, 2.0], &array![2.0], "less").is_err());
    // bounded work, and no overflow in estimating it
    let (x, y) = (
        Array1::from_iter((0..4000).map(|i| i as f64)),
        Array1::from_iter((0..4000).map(|i| i as f64 + 0.5)),
    );
    assert!(exact(&x, &y, "two-sided").is_err());
    // separated samples need only P(U = 0), whatever their size
    assert!(exact(&x, &(&y + 1e6), "two-sided").is_ok());
}

#[test]
fn wilcoxon_zero_methods() {
    let (x, y) = (array![0.0, 0.0, 1.0, -2.0, 3.0], Array1::zeros(5));
    let (w, p) = tuple::wilcoxon(&x.view(), &y.view(), "pratt", false).expect("wilcoxon");
    assert_eq!(w, 4.0);
    assert_rel(p, 0.571607644953332, 1e-13, "pratt");
    // All of Pratt's ranks belong to zeros: nothing to test
    for method in ["wilcox", "pratt", "zsplit"] {
        assert!(tuple::wilcoxon(&y.view(), &y.view(), method, false).is_err());
    }
}

#[test]
fn friedman_corrects_for_ties() {
    let data = array![[1.0, 1.0, 3.0], [1.0, 2.0, 3.0], [2.0, 3.0, 3.0]];
    let (chi2, p) = tuple::friedman(&data.view()).expect("friedman");
    assert_rel(chi2, 5.0, 1e-15, "statistic");
    assert_rel(p, 0.0820849986238988, 1e-14, "p");
    let r = np::friedman_test(&data.view()).expect("friedman");
    assert_eq!((r.statistic, r.pvalue), (chi2, p));
    let constant = array![[1.0, 1.0], [2.0, 2.0]];
    let r = np::friedman_test(&constant.view()).expect("friedman");
    assert_eq!((r.statistic, r.pvalue), (0.0, 1.0));
}

#[test]
fn two_sample_ks_small_and_far_tail() {
    let (x, y) = (array![1.0, 2.0, 3.0], array![4.0, 5.0]);
    for (alternative, d, p) in [
        ("greater", 1.0, 0.1),
        ("less", 0.0, 1.0),
        ("two-sided", 1.0, 0.2),
    ] {
        let got = tuple::ks_2samp(&x.view(), &y.view(), alternative).expect("ks");
        assert_eq!(got.0, d);
        assert_rel(got.1, p, 1e-15, alternative);
        let r = np::ks_2samp(&x.view(), &y.view(), alternative).expect("ks");
        assert_eq!((r.statistic, r.pvalue), got);
    }
    let (x, y) = (range(1, 30), range(31, 60));
    let (_, p) = tuple::ks_2samp(&x.view(), &y.view(), "two-sided").expect("ks");
    assert_rel(p, 2.0 * SEPARATED_30_30, 1e-13, "30 + 30");
}

/// Same convention as the two-sample test; scipy.stats.kstest
#[test]
fn one_sample_ks_directions() {
    let x = array![0.1, 0.2, 0.3];
    let d = |alternative| {
        np::ks_1samp(&x.view(), |v| v, alternative)
            .expect("ks")
            .statistic
    };
    assert_rel(d("greater"), 0.7, 1e-15, "D+");
    assert_rel(d("less"), 0.1, 1e-15, "D-");

    let data = array![0.2, 0.5, -0.3, 0.1, -0.4, 0.3, -0.2, 0.0, 0.1, -0.1];
    let cdf = scirs2_core::numeric::erf::norm_cdf;
    for (alternative, want) in [
        ("two-sided", 0.14540714641197172),
        ("less", 0.07271322125430855),
        ("greater", 0.12114696990441763),
    ] {
        let r = np::ks_1samp(&data.view(), cdf, alternative).expect("ks");
        assert_rel(r.pvalue, want, 1e-11, alternative);
    }
    let (d, p) = tuple::kstest(&data.view(), cdf).expect("kstest");
    assert_rel(d, 0.3445782583896758, 1e-13, "D");
    assert_rel(p, 0.14540714641197172, 1e-11, "kstest");
    assert!(tuple::kstest(&array![0.5, f64::NAN].view(), cdf).is_err());
}

#[test]
fn dagostino_pearson() {
    let x = range(0, 19);
    let (k2, p) = dagostino_k2(&x.view()).expect("k2");
    assert_rel(k2, 3.9921161901757, 1e-12, "K2");
    assert_rel(p, 0.135869814898726, 1e-12, "p");
    // Units do not matter, even where the variance is below machine epsilon.
    for unit in [1e-120, 1e120] {
        let (scaled, _) = dagostino_k2(&(&x * unit).view()).expect("k2");
        assert!((scaled - k2).abs() < 1.1, "{scaled}");
    }
    let mut outlier = Array1::<f64>::zeros(201);
    outlier[200] = 1000.0;
    let (k2, p) = dagostino_k2(&outlier.view()).expect("k2");
    assert_rel(k2, 446.1988023466194, 1e-12, "K2 with outlier");
    assert_rel(p, 1.2857636823041284e-97, 1e-10, "p with outlier");
    assert!(dagostino_k2(&Array1::<f64>::from_elem(20, 0.1).view()).is_err());
}

#[test]
fn anderson_darling_far_tail() {
    let mut x = range(0, 30);
    x[30] = 1e4;
    let (a2, p) = tuple::anderson_darling(&x.view()).expect("ad");
    assert_rel(a2, 11.652140085498834, 1e-11, "A*2");
    assert_rel(p, 5.8672199064246605e-28, 1e-9, "p");
    // p decreases with the size of the sample of an obviously non-normal shape
    let n = 2000;
    let mut spike = Array1::<f64>::zeros(n);
    spike.slice_mut(s![..3]).assign(&array![1.0, 2.0, 1e6]);
    let (a2, p) = tuple::anderson_darling(&spike.view()).expect("ad");
    assert!(a2.is_finite() && p < 1e-100, "{a2} {p}");
}

#[test]
fn t_tests_honour_alternative_and_nan_policy() {
    use crate::tests::ttest::{self, Alternative};
    let x = array![5.1, 4.9, 6.2, 5.7, 5.5];
    let y = array![4.8, 5.2, 5.1, 4.7, 4.9];
    for (alternative, student, welch, paired) in [
        (
            Alternative::TwoSided,
            0.060258615265009405,
            0.07759558001591325,
            0.10081841761484225,
        ),
        (
            Alternative::Less,
            0.9698706923674953,
            0.9612022099920434,
            0.9495907911925788,
        ),
        (
            Alternative::Greater,
            0.030129307632504702,
            0.03879779000795663,
            0.05040920880742113,
        ),
    ] {
        let (a, b) = (x.view(), y.view());
        let r = tuple::ttest_ind(&a, &b, true, alternative, "propagate").expect("t");
        assert_rel(r.statistic, 2.18639609148307, 1e-12, "t");
        assert_rel(r.pvalue, student, 1e-11, "Student");
        assert_eq!(r.alternative, alternative);
        let r = tuple::ttest_ind(&a, &b, false, alternative, "propagate").expect("t");
        assert_rel(r.pvalue, welch, 1e-11, "Welch");
        let r = tuple::ttest_rel(&a, &b, alternative, "propagate").expect("t");
        assert_rel(r.pvalue, paired, 1e-11, "paired");

        let with_nan = array![5.1, 4.9, 6.2, 5.7, 5.5, f64::NAN];
        let longer = array![4.8, 5.2, 5.1, 4.7, 4.9, 1.0];
        let (a, b) = (with_nan.view(), longer.view());
        let r = tuple::ttest_rel(&a, &b, alternative, "omit").expect("t");
        assert_rel(r.pvalue, paired, 1e-11, "omitted pair");
        let r = tuple::ttest_rel(&a, &b, alternative, "propagate").expect("t");
        assert!(r.statistic.is_nan() && r.pvalue.is_nan());
        assert!(tuple::ttest_rel(&a, &b, alternative, "raise").is_err());
        let r = tuple::ttest_ind(&a, &b, true, alternative, "propagate").expect("t");
        assert!(r.pvalue.is_nan());
        assert!(tuple::ttest_ind(&a, &b, true, alternative, "raise").is_err());
    }

    let low: Array1<f64> = (0..40).map(f64::from).collect();
    let high = &low + 100.0;
    let (a, b) = (low.view(), high.view());
    let p = |alternative| {
        let r = ttest::ttest_ind(&a, &b, true, alternative, "raise").expect("t");
        r.pvalue
    };
    assert_rel(
        p(Alternative::TwoSided),
        2.6811299088643622e-52,
        1e-9,
        "tail",
    );
    let r = ttest::ttest_1samp(&a, -1000.0, Alternative::Greater, "raise").expect("t");
    assert_rel(r.pvalue, 8.043475487023531e-78, 1e-9, "upper tail");
}
