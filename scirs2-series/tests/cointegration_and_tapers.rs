//! The Johansen test on a window and the Slepian tapers, compared with other programs

use scirs2_series::spectral_methods::dpss_tapers;
use scirs2_series::streaming::cointegration::{
    StreamingCointegrationConfig, StreamingCointegrationTester,
};

/// Three series with one relation between them
fn rows(n: usize) -> Vec<[f64; 3]> {
    let mut a = [0.0; 3];
    (0..n)
        .map(|i| {
            let square = (i * i) as f64;
            let noise = |f: f64, p: f64| (f * square + p).sin();
            a[0] += noise(1.7, 0.3);
            a[1] = 0.5 * a[1] + noise(2.9, 1.1);
            a[2] += 0.3 * noise(0.7, 2.0);
            [a[0], 2.0 * a[0] + a[1], 3.0 * a[2] + a[0]]
        })
        .collect()
}

/// `VECM(rows, k_ar_diff=lag - 1, coint_rank=1, deterministic="ci")` of statsmodels has the same
/// vector; the statistic below rank one is `-T sum(log(1 - eigenvalue))` from `scipy.linalg.eigh`.
#[test]
fn johansen_agrees_with_statsmodels() {
    let cases = [
        (
            1,
            16.348735278968586,
            [-0.48431669311280906, -0.029492215887788584],
        ),
        (
            2,
            18.203517358155022,
            [-0.48550830405954665, -0.031214223467455587],
        ),
    ];
    for (lag, statistic, vector) in cases {
        let mut config = StreamingCointegrationConfig::default();
        (config.window_size, config.test_frequency, config.lag_order) = (150, 150, lag);
        let mut tester = StreamingCointegrationTester::new(3, config).expect("valid");
        let mut last = None;
        for row in rows(150) {
            last = tester.update(&row).expect("three values").or(last);
        }
        let result = last.expect("the window is full");
        assert_eq!(result.n_cointegrating_vectors, 1);
        let difference = result.test_statistic - statistic;
        assert!(
            difference.abs() < 1e-8,
            "lag {lag}: {}",
            result.test_statistic
        );
        assert!((result.critical_value - 20.26184).abs() < 1e-12);
        let found = &result.cointegrating_vectors[0];
        assert_eq!(found.len(), 3);
        for (value, expected) in found[1..].iter().zip(vector) {
            assert!((value / found[0] - expected).abs() < 1e-9, "{found:?}");
        }
    }
}

/// Values of MacKinnon, Haug and Michelis, checked with a simulation of the limit distribution
#[test]
fn critical_values_of_many_variables() {
    let value = StreamingCointegrationTester::critical_value;
    assert!((value(4, 0) - 54.08).abs() < 0.01 && (value(5, 0) - 76.97).abs() < 0.01);
    assert!((value(8, 0) - 169.6).abs() < 0.1 && (value(8, 7) - 9.16).abs() < 0.01);
    assert!(value(12, 0) > value(11, 0) + 45.0);
}

/// `scipy.signal.windows.dpss(200, 4, 7)`; its signs are those of the taper's first half
#[test]
fn tapers_agree_with_scipy() {
    let expected = [
        [
            8.606914803896575e-06,
            0.001452385935884691,
            0.1402479815634176,
        ],
        [
            7.692843338115001e-05,
            0.00700788598629745,
            -0.0033997844286582086,
        ],
        [
            0.0004687774113341377,
            0.022140654575728856,
            -0.09554983524602388,
        ],
        [
            0.0022340468897503337,
            0.05190493014601325,
            0.003893361319154465,
        ],
        [
            0.00873748612741364,
            0.09284931784140986,
            0.07843660797157774,
        ],
        [
            0.02833619935758068,
            0.12326460542255008,
            -0.003939400129798617,
        ],
        [
            0.07391806988603183,
            0.10695894208206794,
            -0.06484830335578458,
        ],
    ];
    let tapers = dpss_tapers(200, 4.0, 7).expect("valid parameters");
    for (k, row) in expected.iter().enumerate() {
        let sign = tapers[[k, 20]].signum();
        for (i, value) in [0, 20, 100].into_iter().zip(row) {
            let found = sign * tapers[[k, i]];
            assert!(
                (found - value).abs() < 1e-10,
                "taper {k}, {i}: {found} {value}"
            );
        }
    }
}
