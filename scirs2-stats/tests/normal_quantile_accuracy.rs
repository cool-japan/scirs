//! Accuracy tests for public functions whose results are built on the
//! standard-normal quantile `Phi^{-1}`.
//!
//! These functions used to carry private copies of Acklam's rational
//! approximation (~1e-9 relative), the Hastings / A&S 26.2.23 formula
//! (~4.5e-4 absolute), AS111 (~1e-7), or worse, often behind clamps such as
//! `p.clamp(1e-15, 1 - 1e-15)` or `0.0001..0.9999`.  They now call
//! `scirs2_core::numeric::erf::{norm_ppf, norm_isf}` (AS241 + Newton).
//!
//! Reference values: mpmath 1.3.0 (`mp.mp.dps = 50`), evaluated at the exact
//! double the test passes (`mp.mpf(0.975)`, not `mp.mpf('0.975')`), and
//! cross-checked against SciPy 1.17.0 (which agrees to ~1e-15 relative).
//! `ppf(p)` / `isf(q)` below mean
//! `mp.findroot(lambda x: mp.ncdf(x) - p, ...)` /
//! `mp.findroot(lambda x: mp.ncdf(-x) - q, ...)` to 1e-45.  Where a result
//! is a closed-form function of a normal quantile, the crate's own formula is
//! evaluated in mpmath around the exact quantile.

use scirs2_core::ndarray::{Array1, Array2};
use scirs2_stats::copulas::{Copula, GaussianCopula};
use scirs2_stats::distributions::lognormal::Lognormal;
use scirs2_stats::distributions::normal::Normal;
use scirs2_stats::distributions::truncated::TruncatedNormal;
use scirs2_stats::effect_size::{cohens_d_ci, correlation_ci};
use scirs2_stats::extreme_value::{return_level_confidence, GeneralizedExtremeValue};
use scirs2_stats::survival::nelson_aalen::NelsonAalenEstimator;
use scirs2_stats::survival_api::KMCurve;

const REL_TOL: f64 = 1e-12;

fn assert_rel_tol(actual: f64, expected: f64, tol: f64, what: &str) {
    let rel = ((actual - expected) / expected).abs();
    assert!(
        rel <= tol,
        "{what}: got {actual:e}, expected {expected:e} (relative error {rel:e})"
    );
}

fn assert_rel(actual: f64, expected: f64, what: &str) {
    assert_rel_tol(actual, expected, REL_TOL, what);
}

#[test]
fn normal_ppf_standard_grid() {
    // for p in P: ppf(p)  (scipy.stats.norm.ppf agrees to <= 2 ulp)
    const CASES: [(f64, f64); 13] = [
        (1e-300, -37.047_096_299_361_2),
        (1e-100, -21.273_453_560_965_326),
        (1e-20, -9.262_340_089_798_407),
        (1e-10, -6.361_340_902_404_057),
        (1e-5, -4.264_890_793_922_825),
        (0.025, -1.959_963_984_540_054_3),
        (0.3, -0.524_400_512_708_040_8),
        (0.5 + 1e-6, 2.506_628_274_705_705_2e-6),
        (0.5 - 1e-6, -2.506_628_274_566_559_3e-6),
        (0.975, 1.959_963_984_540_053_8),
        (0.9, 1.281_551_565_544_600_6),
        (1.0 - 1e-10, 6.361_340_889_697_422),
        (1.0 - 1e-16, 8.209_536_151_601_387),
    ];
    let norm = Normal::new(0.0_f64, 1.0).expect("valid parameters");
    for (p, expected) in CASES {
        let x = norm.ppf(p).expect("p in [0, 1]");
        assert_rel_tol(x, expected, 1e-15, &format!("Normal(0,1).ppf({p:e})"));
    }
}

#[test]
fn normal_isf_upper_tail() {
    // for q in Q: isf(q)  (scipy.stats.norm.isf)
    const CASES: [(f64, f64); 5] = [
        (1e-300, 37.047_096_299_361_2),
        (1e-20, 9.262_340_089_798_407),
        (1e-10, 6.361_340_902_404_057),
        (0.025, 1.959_963_984_540_054_3),
        (0.5 + 1e-6, -2.506_628_274_705_705_2e-6),
    ];
    let norm = Normal::new(0.0_f64, 1.0).expect("valid parameters");
    for (q, expected) in CASES {
        let x = norm.isf(q).expect("q in [0, 1]");
        assert_rel_tol(x, expected, 1e-15, &format!("Normal(0,1).isf({q:e})"));
    }
}

#[test]
fn normal_ppf_loc_scale_and_contract() {
    // 3 + 2 * ppf(p)  (scipy.stats.norm.ppf(p, 3, 2))
    let norm = Normal::new(3.0_f64, 2.0).expect("valid parameters");
    assert_rel(
        norm.ppf(0.975).expect("valid p"),
        6.919_927_969_080_108,
        "Normal(3,2).ppf(0.975)",
    );
    assert_rel(
        norm.ppf(1e-10).expect("valid p"),
        -9.722_681_804_808_113,
        "Normal(3,2).ppf(1e-10)",
    );
    // Contract for the edges and invalid input is unchanged.
    assert_eq!(norm.ppf(0.0).expect("p = 0 is valid"), f64::NEG_INFINITY);
    assert_eq!(norm.ppf(1.0).expect("p = 1 is valid"), f64::INFINITY);
    assert!(norm.ppf(-0.1).is_err());
    assert!(norm.ppf(1.1).is_err());
    assert!(norm.isf(1.1).is_err());
    assert_eq!(norm.isf(0.0).expect("q = 0 is valid"), f64::INFINITY);
}

#[test]
fn lognormal_ppf() {
    // exp(ppf(p))  (scipy.stats.lognorm.ppf(p, 1))
    const CASES: [(f64, f64); 3] = [
        (0.975, 7.099_071_384_231_333),
        (1e-10, 1.727_049_353_898_382_4e-3),
        (1.0 - 1e-10, 579.022_241_047_203_2),
    ];
    let dist = Lognormal::new(0.0_f64, 1.0, 0.0).expect("valid parameters");
    for (p, expected) in CASES {
        let x = dist.ppf(p).expect("p in [0, 1]");
        assert_rel(x, expected, &format!("Lognormal(0,1,0).ppf({p:e})"));
    }
}

#[test]
fn truncated_normal_ppf() {
    // a, b = -1, 2: ppf(mp.ncdf(a) + p * (mp.ncdf(b) - mp.ncdf(a)))
    // scipy.stats.truncnorm.ppf(p, -1, 2)
    let tn = TruncatedNormal::new(0.0_f64, 1.0, -1.0, 2.0).expect("valid parameters");
    assert_rel(
        tn.ppf(0.9).expect("valid p"),
        1.255_715_364_150_215_2,
        "TruncatedNormal(-1,2).ppf(0.9)",
    );
    assert_rel(
        tn.ppf(1e-10).expect("valid p"),
        -0.999_999_999_661_696_8,
        "TruncatedNormal(-1,2).ppf(1e-10)",
    );
    // a, b = 10, 12 (upper-tail branch):
    // isf(mp.ncdf(-a) - p * (mp.ncdf(-a) - mp.ncdf(-b)))
    // scipy.stats.truncnorm.ppf(p, 10, 12)
    let tn = TruncatedNormal::new(0.0_f64, 1.0, 10.0, 12.0).expect("valid parameters");
    assert_rel(
        tn.ppf(0.5).expect("valid p"),
        10.068_411_836_058_496,
        "TruncatedNormal(10,12).ppf(0.5)",
    );
    assert_rel(
        tn.ppf(0.999).expect("valid p"),
        10.662_528_379_133_462,
        "TruncatedNormal(10,12).ppf(0.999)",
    );
    assert_eq!(tn.ppf(0.0).expect("p = 0 is valid"), 10.0);
    assert_eq!(tn.ppf(1.0).expect("p = 1 is valid"), 12.0);
    assert!(tn.ppf(1.5).is_err());
}

#[test]
fn kaplan_meier_curve_confidence_interval() {
    // times 1..=10, all events; at t = 3: S = 7/10,
    // gw = 1/(10*9) + 1/(9*8) + 1/(8*7), z = isf(alpha/2),
    // se = sqrt(gw / ln(S)^2), ll = ln(-ln S),
    // lower = exp(-exp(ll + z se)), upper = exp(-exp(ll - z se))
    const CASES: [(f64, f64, f64); 2] = [
        (0.05, 0.328_716_593_279_734_6, 0.891_949_041_224_844_3),
        (1e-10, 2.455_749_600_877_867_5e-7, 0.991_676_109_859_090_4),
    ];
    let times: Vec<f64> = (1..=10).map(f64::from).collect();
    let events = vec![true; 10];
    let km = KMCurve::fit(&times, &events).expect("valid data");
    for (alpha, lo, hi) in CASES {
        let (lower, upper) = km.confidence_interval(3.0, alpha).expect("valid alpha");
        assert_rel(lower, lo, &format!("KMCurve CI lower (alpha = {alpha:e})"));
        assert_rel(upper, hi, &format!("KMCurve CI upper (alpha = {alpha:e})"));
    }
}

#[test]
fn nelson_aalen_confidence_interval() {
    // times 1..=10, all events; at t = 3: H = 1/10 + 1/9 + 1/8,
    // var = 1/100 + 1/81 + 1/64, w = isf(alpha/2) sqrt(var) / H,
    // (H exp(-w), H exp(w))
    const CASES: [(f64, f64, f64); 2] = [
        (0.05, 0.107_894_211_213_425_23, 1.047_050_418_570_452_3),
        (1e-10, 7.910_746_171_342_844e-3, 14.280_660_327_794_207),
    ];
    let times: Vec<f64> = (1..=10).map(f64::from).collect();
    let events = vec![true; 10];
    let na = NelsonAalenEstimator::fit(&times, &events).expect("valid data");
    for (alpha, lo, hi) in CASES {
        let (lower, upper) = na.confidence_interval(3.0, alpha);
        assert_rel(
            lower,
            lo,
            &format!("Nelson-Aalen CI lower (alpha = {alpha:e})"),
        );
        assert_rel(
            upper,
            hi,
            &format!("Nelson-Aalen CI upper (alpha = {alpha:e})"),
        );
    }
}

#[test]
fn correlation_ci_fisher_z() {
    // r = 0.3, n = 103 (se = 1/10); alpha = 1.0 - cl (as a double),
    // zc = isf(alpha/2); (tanh(atanh(r) - zc/10), tanh(atanh(r) + zc/10))
    const CASES: [(f64, f64, f64); 2] = [
        (0.95, 0.113_038_029_222_520_18, 0.466_444_131_532_044_34),
        (
            1.0 - 1e-10,
            -0.324_953_473_375_376_1,
            0.742_583_669_981_446_6,
        ),
    ];
    for (cl, lo, hi) in CASES {
        let res = correlation_ci(0.3_f64, 103, cl).expect("valid input");
        let lower = res.ci_lower.expect("CI computed");
        let upper = res.ci_upper.expect("CI computed");
        assert_rel(lower, lo, &format!("correlation_ci lower (cl = {cl})"));
        assert_rel(upper, hi, &format!("correlation_ci upper (cl = {cl})"));
    }
}

#[test]
fn cohens_d_confidence_interval() {
    // x = 1..=5, y = 2..=6: d = -1/sqrt(5/2), se = sqrt(1/5 + 1/5 + d^2/20),
    // alpha = 1.0 - cl, zc = isf(alpha/2); (d - zc se, d + zc se)
    const CASES: [(f64, f64, f64); 2] = [
        (0.95, -1.902_657_368_235_912, 0.637_746_304_168_560_3),
        (0.999_999, -3.802_599_587_165_773, 2.537_688_523_098_421),
    ];
    let x = Array1::from(vec![1.0_f64, 2.0, 3.0, 4.0, 5.0]);
    let y = Array1::from(vec![2.0_f64, 3.0, 4.0, 5.0, 6.0]);
    for (cl, lo, hi) in CASES {
        let res = cohens_d_ci(&x.view(), &y.view(), cl).expect("valid input");
        let lower = res.ci_lower.expect("CI computed");
        let upper = res.ci_upper.expect("CI computed");
        assert_rel(lower, lo, &format!("cohens_d_ci lower (cl = {cl})"));
        assert_rel(upper, hi, &format!("cohens_d_ci upper (cl = {cl})"));
    }
}

#[test]
fn gaussian_copula_conditional() {
    // rho = 0.5: mp.ncdf((ppf(v) - rho ppf(u)) / mp.sqrt(1 - rho^2))
    const CASES: [(f64, f64, f64); 2] = [
        (0.975, 0.5 + 1e-6, 0.128_904_928_985_858_04),
        (1e-8, 0.3, 0.995_787_739_850_710_2),
    ];
    let copula = GaussianCopula::new(0.5).expect("valid rho");
    for (u, v, expected) in CASES {
        assert_rel(
            copula.conditional_v_given_u(u, v),
            expected,
            &format!("GaussianCopula(0.5) C(v = {v} | u = {u:e})"),
        );
    }
}

#[test]
fn gev_return_level_ci_half_width_ratio() {
    // The delta-method half-width is z_{alpha/2} * sqrt(var), with the same
    // variance for every alpha, so the ratio of half-widths is
    // isf(5e-11) / isf(0.025).
    const EXPECTED_RATIO: f64 = 3.299_525_469_983_633;
    let params = GeneralizedExtremeValue::new(10.0, 2.0, 0.1).expect("valid parameters");
    let (_, est_a, hi_a) = return_level_confidence(&params, 100.0, 50, 1e-10).expect("valid");
    let (_, est_b, hi_b) = return_level_confidence(&params, 100.0, 50, 0.05).expect("valid");
    assert_rel(
        (hi_a - est_a) / (hi_b - est_b),
        EXPECTED_RATIO,
        "return_level_confidence half-width ratio",
    );
}

#[test]
fn linear_regression_confidence_interval_width() {
    // margin = std_error * z with z = Phi^{-1}((1 + cl) / 2) = isf((1 - cl) / 2),
    // q = (1.0 - cl) * 0.5 evaluated as a double:
    // cl = 0.95     -> q = 0.025000000000000022 -> isf(q) = 1.9599639845400539
    // cl = 0.999999 -> q = 5.000000000143778e-7 -> isf(q) = 4.891638475692932
    const CASES: [(f64, f64); 2] = [
        (0.95, 1.959_963_984_540_053_8),
        (0.999_999, 4.891_638_475_692_932),
    ];
    let n = 20;
    let mut x = Array2::<f64>::zeros((n, 2));
    let mut y = Array1::<f64>::zeros(n);
    for i in 0..n {
        let xi = i as f64;
        x[[i, 0]] = 1.0;
        x[[i, 1]] = xi;
        y[i] = 1.0 + 0.5 * xi + (((i * 7) % 5) as f64 - 2.0);
    }
    for (cl, z) in CASES {
        let res = scirs2_stats::linear_regression(&x.view(), &y.view(), Some(cl))
            .expect("full-rank design");
        let se = res.std_errors[1];
        let width = res.conf_intervals[[1, 1]] - res.conf_intervals[[1, 0]];
        assert_rel(
            width / (2.0 * se),
            z,
            &format!("linear_regression CI half-width / se (cl = {cl})"),
        );
    }
}
