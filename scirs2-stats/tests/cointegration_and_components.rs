//! Johansen's test, LIML and principal components of a stream, compared with statsmodels,
//! linearmodels and NumPy

use scirs2_core::ndarray::{s, Array1, Array2};
use scirs2_stats::causal::LIML;
use scirs2_stats::cointegration::{
    determine_rank, estimate_vecm, johansen_test, JohansenDeterministic,
};
use scirs2_stats::{
    pca_memory_efficient, streaming_pca_enhanced, AdvancedMemoryManager, MemoryConstraints,
    PCAResult,
};

fn close(found: f64, expected: f64, tolerance: f64) -> bool {
    (found - expected).abs() <= tolerance * expected.abs().max(1e-3)
}

fn rows() -> Array2<f64> {
    let mut a = [0.0; 3];
    let mut rows = Array2::<f64>::zeros((150, 3));
    for i in 0..150 {
        let square = (i * i) as f64;
        a[0] += (1.7 * square + 0.3).sin();
        a[1] = 0.5 * a[1] + (2.9 * square + 1.1).sin();
        a[2] += 0.3 * (0.7 * square + 2.0).sin();
        rows[[i, 0]] = a[0];
        rows[[i, 1]] = 2.0 * a[0] + a[1];
        rows[[i, 2]] = 3.0 * a[2] + a[0];
    }
    rows
}

/// The five cases of deterministic terms with two lags. The vectors are those of
/// `VECM(rows, 1, coint_rank=1, deterministic=d).fit().beta` in statsmodels for `d` = "n", "ci",
/// "co", "coli" and "colo", the statistics come from `scipy.linalg.eigh`.
#[test]
fn johansen_agrees_with_statsmodels() {
    use JohansenDeterministic::*;
    let cases = [
        (
            None,
            [43.910170363392425, 4.009941253441715, 1.6505486095793143],
            [-0.4593668610238562, -0.0736946655511202],
            1,
        ),
        (
            RestrictedConstant,
            [58.93483414988095, 18.20351735814349, 2.358890449632961],
            [-0.4855083040596157, -0.03121422346740181],
            1,
        ),
        (
            UnrestrictedConstant,
            [58.7157560551193, 17.984527810241396, 2.1708731520783733],
            [-0.4855152462402141, -0.031205234360412396],
            2,
        ),
        (
            RestrictedTrend,
            [66.08138079257931, 25.25121986246639, 9.359764697413024],
            [-0.49002424398300976, -0.02962154391574823],
            1,
        ),
        (
            UnrestrictedConstantRestrictedTrend,
            [65.01563873234971, 24.186272335599696, 8.715217851514259],
            [-0.49008273569245386, -0.029494278271334582],
            3,
        ),
    ];
    for (case, traces, vector, rank) in cases {
        let result = johansen_test(&rows().view(), 2, case).expect("valid");
        assert_eq!(result.trace_stats.len(), 3);
        for (found, expected) in result.trace_stats.iter().zip(traces) {
            assert!(
                close(*found, expected, 1e-8),
                "{case:?}: {:?}",
                result.trace_stats
            );
        }
        assert_eq!(result.eigenvectors.dim(), (3, 3));
        let first = result.eigenvectors.column(0);
        for k in 0..2 {
            assert!(
                close(first[k + 1] / first[0], vector[k], 1e-7),
                "{case:?}: {first}"
            );
        }
        assert_eq!(result.cointegrating_rank, rank, "{case:?}");
    }
}

/// 5 % critical values with an unrestricted constant: 15.4943 and 3.8415 (`c_sjt` of statsmodels)
#[test]
fn rank_with_the_right_critical_values() {
    let mut result = johansen_test(
        &rows().view(),
        2,
        JohansenDeterministic::UnrestrictedConstant,
    )
    .expect("valid");
    result.n_vars = 2;
    result.trace_stats = vec![16.0, 3.0];
    assert_eq!(
        determine_rank(&result, 0.05, "trace").expect("two values"),
        1
    );
    result.trace_stats = vec![15.4, 3.0];
    assert_eq!(
        determine_rank(&result, 0.05, "trace").expect("two values"),
        0
    );
    result.det_order = JohansenDeterministic::None;
    result.trace_stats = vec![12.4, 4.0];
    assert_eq!(
        determine_rank(&result, 0.05, "trace").expect("two values"),
        1
    );
}

/// `VECM(rows, 1, coint_rank=1, deterministic="co").fit()`
#[test]
fn vecm_agrees_with_statsmodels() {
    let fit = estimate_vecm(&rows().view(), 1, 2).expect("a fit");
    assert!(
        close(fit.log_likelihood, -462.4477982217748, 1e-9),
        "{}",
        fit.log_likelihood
    );
    let alpha = [
        -0.12314833256331739,
        0.9584951897675519,
        0.02210412471205576,
    ];
    let gamma = [
        -0.11417792067469276,
        0.07451680342033412,
        -0.03486839615748587,
        -0.133052950371222,
        0.1393940232503994,
        -0.04082909455499369,
        -0.02059456326685594,
        0.035066917293125555,
        -0.035638806503824005,
    ];
    let constant = [
        -0.006574295628092523,
        -0.2003688012045161,
        -0.03978450488852253,
    ];
    let unit = fit.beta[[0, 0]];
    let terms = fit.deterministic.expect("a constant");
    for k in 0..3 {
        assert!(
            close(fit.alpha[[k, 0]] * unit, alpha[k], 1e-7),
            "{}",
            fit.alpha
        );
        assert!(close(terms[[k, 0]], constant[k], 1e-6), "{terms}");
    }
    for (found, expected) in fit.gamma[0].iter().zip(gamma) {
        assert!(close(*found, expected, 1e-7), "{}", fit.gamma[0]);
    }
}

/// `IVLIML(y, exog, endog, instruments).fit(cov_type="unadjusted", debiased=True)`
#[test]
fn liml_agrees_with_linearmodels() {
    let n = 60;
    let wave = |f: f64, i: usize| (f * i as f64).sin();
    let square = |f: f64, i: usize| (f * (i * i) as f64).sin();
    let z = Array2::from_shape_fn((n, 3), |(i, j)| match j {
        0 => wave(1.1, i),
        1 => (2.3 * i as f64).cos(),
        _ => square(0.4, i),
    });
    let exog = Array2::from_shape_fn((n, 2), |(i, j)| [1.0, (0.9 * i as f64).cos()][j]);
    let endog = Array2::from_shape_fn((n, 1), |(i, _)| {
        let other = 0.3 * (5.1 * (i * i) as f64).cos();
        0.8 * z[[i, 0]] - 0.5 * z[[i, 1]] + 0.2 * z[[i, 2]] + 0.6 * square(3.7, i) + other
    });
    let y = Array1::from_shape_fn(n, |i| {
        1.5 * endog[[i, 0]] + 0.7 - 0.4 * exog[[i, 1]] + square(3.7, i)
    });
    let fit = LIML::fit(&y.view(), &endog.view(), &exog.view(), &z.view()).expect("a fit");
    // The endogenous variable comes first here.
    let coefficients = [1.3006989826609352, 0.7083366983782282, -0.6367209983148845];
    let errors = [
        0.17790492379989303,
        0.10964417928356948,
        0.15500574220983457,
    ];
    for k in 0..3 {
        assert!(
            close(fit.coefficients[k], coefficients[k], 1e-9),
            "{}",
            fit.coefficients
        );
        assert!(
            close(fit.std_errors[k], errors[k], 1e-9),
            "{}",
            fit.std_errors
        );
    }
}

fn data() -> Array2<f64> {
    Array2::from_shape_fn((12, 5), |(i, j)| {
        (1.3 * i as f64 + 0.7 * (j * j) as f64).sin() * (j + 1) as f64
            + 0.1 * ((7 * i + 3 * j) % 11) as f64
    })
}

fn manager(bytes: usize) -> AdvancedMemoryManager {
    AdvancedMemoryManager::new(MemoryConstraints {
        max_memory_bytes: bytes,
        ..Default::default()
    })
}

/// `PCA(3, svd_solver="full")` of scikit-learn
fn check(result: &PCAResult<f64>) {
    let variance = [18.021501965519683, 10.883924495171922, 0.17527348243219976];
    for (found, expected) in result.explained_variance.iter().zip(variance) {
        assert!(
            close(*found, expected, 1e-9),
            "{}",
            result.explained_variance
        );
    }
    let first = [
        0.13250081433657154,
        0.059619382009402734,
        -0.48483709726387997,
        0.5032947497090371,
        0.7003687939371765,
    ];
    let component = result.components.column(0);
    let sign = component[4].signum();
    for (found, expected) in component.iter().zip(first) {
        assert!(close(sign * found, expected, 1e-8), "{component}");
    }
}

#[test]
fn components_of_a_stream() {
    let x = data();
    let chunks = [s![..1, ..], s![1..7, ..], s![7.., ..]].map(|part| x.slice(part));
    let result = streaming_pca_enhanced(chunks.into_iter(), 3, &mut manager(1 << 30));
    check(&result.expect("a result"));
}

#[test]
fn components_with_little_memory() {
    let x = data();
    for bytes in [1 << 30, 64] {
        let result = pca_memory_efficient(&x.view(), Some(3), &mut manager(bytes)).expect("valid");
        check(&result);
        let scores = (&x - &result.mean).dot(&result.components);
        assert!((&scores - &result.transformeddata)
            .iter()
            .all(|d| d.abs() < 1e-12));
    }
}

/// `e' Z pinv(Z'Z) Z' e / (e'e / n)` from NumPy, with an instrument that depends on two others:
/// the degrees of freedom are those of the independent ones.
#[test]
fn sargan_test_with_a_dependent_instrument() {
    let e = Array1::from_shape_fn(30, |i| (1.7 * (i * i) as f64).sin());
    let z = Array2::from_shape_fn((30, 4), |(i, j)| {
        let (a, b) = ((0.3 * i as f64).cos(), (1.1 * i as f64).sin());
        [a, b, a + 2.0 * b, 1.0][j]
    });
    let result = scirs2_stats::panel::SarganTest::test(&e.view(), &z.view(), 1).expect("valid");
    assert_eq!(result.df, 2);
    assert!(
        close(result.j_stat, 2.866951320028883, 1e-10),
        "{}",
        result.j_stat
    );
}
