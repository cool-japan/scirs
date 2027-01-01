//! Far-tail regression tests for public functions whose probabilities flow
//! through the crate's standard-normal helpers.
//!
//! The helpers used to be private copies of Abramowitz & Stegun 7.1.26 /
//! 26.2.17 (absolute error ~1e-7, `1 - Phi` by subtraction, hard clamps at
//! |z| > 8).  In every case below the old code returned 0, an error, or a value
//! with no correct digits.  They now go through `scirs2_core::numeric::erf`.
//!
//! Reference values: mpmath 1.3.0 (`mp.mp.dps = 50`), cross-checked against
//! SciPy 1.17.0 where SciPy has the same function (SciPy itself agrees only to
//! ~1e-14 relative there).  Where a statistic `z` is a closed-form function of
//! the input, `z` is evaluated with the crate's own formula in mpmath.

use scirs2_core::ndarray::{array, Array1};
use scirs2_stats::distributions::stable::StableDistribution;
use scirs2_stats::distributions::truncated::TruncatedNormal;
use scirs2_stats::kde::{Kernel, KernelDensityEstimate};

const REL_TOL: f64 = 1e-12;

fn assert_rel(actual: f64, expected: f64, what: &str) {
    let rel = ((actual - expected) / expected).abs();
    assert!(
        rel <= REL_TOL,
        "{what}: got {actual:e}, expected {expected:e} (relative error {rel:e})"
    );
}

#[test]
fn simd_normal_cdf_batch_lower_tail() {
    // mp.ncdf(-10)
    const EXPECTED: f64 = 7.619_853_024_160_525e-24;
    let x = array![-10.0_f64];
    let cdf = scirs2_stats::normal_cdf_batch(&x.view(), 0.0, 1.0).expect("valid input");
    assert_rel(cdf[0], EXPECTED, "normal_cdf_batch(-10)");
}

#[test]
fn gaussian_kde_cdf_far_left() {
    // Single point at 0 with bandwidth 1 => KDE cdf is Phi(x).  mp.ncdf(-9)
    const EXPECTED: f64 = 1.128_588_405_953_840_6e-19;
    let kde = KernelDensityEstimate::with_bandwidth(&[0.0], 1.0, Kernel::Gaussian);
    assert_rel(kde.cdf(-9.0), EXPECTED, "KDE Gaussian cdf(-9)");
}

#[test]
fn stable_alpha_two_cdf_lower_tail() {
    // alpha = 2 is N(delta, 2 gamma^2).  mp.ncdf(-15 / mp.sqrt(2));
    // scipy.stats.levy_stable.cdf(-15, 2, 0) = 1.3883246930153042e-26
    const EXPECTED: f64 = 1.388_324_693_015_284_6e-26;
    let dist = StableDistribution::new(2.0_f64, 0.0, 1.0, 0.0).expect("valid parameters");
    assert_rel(dist.cdf(-15.0), EXPECTED, "Stable(2,0,1,0).cdf(-15)");
}

#[test]
fn truncated_normal_far_upper_tail() {
    // a, b, x = mp.mpf(10), mp.mpf(12), mp.mpf(10.1)
    // Z = mp.ncdf(-a) - mp.ncdf(-b)
    // cdf = (mp.ncdf(-a) - mp.ncdf(-x)) / Z ; pdf = mp.npdf(x) / Z
    // scipy.stats.truncnorm(10, 12): cdf(10.1) = 0.6375114504342683,
    //                                 pdf(10.1) = 3.696352850904495
    const EXPECTED_CDF: f64 = 0.637_511_450_434_270_2;
    const EXPECTED_PDF: f64 = 3.696_352_850_904_482;
    let tn = TruncatedNormal::new(0.0_f64, 1.0, 10.0, 12.0).expect("normaliser is ~7.6e-24 > 0");
    assert_rel(
        tn.cdf(10.1),
        EXPECTED_CDF,
        "TruncatedNormal(10,12).cdf(10.1)",
    );
    assert_rel(
        tn.pdf(10.1),
        EXPECTED_PDF,
        "TruncatedNormal(10,12).pdf(10.1)",
    );
}

#[test]
fn runs_test_alternating_sequence() {
    // N = 160 alternating values: runs = N, n+ = n- = 80.
    // z = (N - (2 m m / N + 1)) / sqrt(2 m m (2 m m - N) / (N^2 (N - 1)))
    //   = 12.530462880516426 ;  p = 2 * mp.ncdf(-z)
    const EXPECTED: f64 = 5.086_493_657_329_373e-36;
    let x: Array1<f64> = (0..160).map(|i| (i % 2) as f64).collect();
    let res = scirs2_stats::nonparametric::runs_test(&x.view()).expect("valid input");
    assert_rel(res.pvalue, EXPECTED, "runs_test p-value");
}

#[test]
fn kendalltau_perfect_concordance() {
    // Without ties the p-value is exact here: 2 / 50! (as scipy.stats.kendalltau)
    const EXACT: f64 = 6.575_898_833_266_317e-65;
    let x: Array1<f64> = (0..50).map(|i| i as f64).collect();
    let (tau, p) =
        scirs2_stats::kendalltau(&x.view(), &x.view(), "b", "two-sided").expect("valid input");
    assert!((tau - 1.0).abs() < 1e-15);
    assert_rel(p, EXACT, "kendalltau exact p-value");

    // A tie selects the normal approximation.
    // scipy.stats.kendalltau(arange(50), y).pvalue = 1.326763704741265e-24
    const ASYMPTOTIC: f64 = 1.326_763_704_741_265e-24;
    let mut y = x.clone();
    y[0] = y[1];
    let (_, p) =
        scirs2_stats::kendalltau(&x.view(), &y.view(), "b", "two-sided").expect("valid input");
    assert_rel(p, ASYMPTOTIC, "kendalltau two-sided p-value");
}

#[test]
fn wilcoxon_signed_rank_greater() {
    // Differences 1..=100 all positive, no correction:
    // z = (n(n+1)/2 - n(n+1)/4) / sqrt(n(n+1)(2n+1)/24) = 8.681770230106197
    // p = mp.ncdf(-z) ; scipy.stats.wilcoxon(arange(1, 101), alternative='greater',
    //   method='asymptotic', correction=False).pvalue = 1.948279922547955e-18
    const EXPECTED: f64 = 1.948_279_922_547_937e-18;
    let x: Array1<f64> = (1..=100).map(|i| i as f64).collect();
    let y = Array1::<f64>::zeros(100);
    let res =
        scirs2_stats::nonparametric::wilcoxon_signed_rank(&x.view(), &y.view(), "greater", false)
            .expect("valid input");
    assert_rel(res.pvalue, EXPECTED, "wilcoxon_signed_rank greater p-value");
}

#[test]
fn mann_whitney_fully_separated() {
    // n1 = n2 = 50, fully separated, no continuity correction:
    // z = -(n1 n2 / 2) / sqrt(n1 n2 (n1 + n2 + 1) / 12) = -8.617274844321391
    // p = 2 * mp.ncdf(z) ; scipy.stats.mannwhitneyu(arange(50), arange(50) + 100,
    //   method='asymptotic', use_continuity=False).pvalue = 6.856641447475645e-18
    const EXPECTED: f64 = 6.856_641_447_475_736_6e-18;
    let x: Array1<f64> = (0..50).map(|i| i as f64).collect();
    let y: Array1<f64> = (0..50).map(|i| (i + 100) as f64).collect();
    let (_u, p) =
        scirs2_stats::mann_whitney(&x.view(), &y.view(), "two-sided", false).expect("valid input");
    assert_rel(p, EXPECTED, "mann_whitney two-sided p-value");
}
