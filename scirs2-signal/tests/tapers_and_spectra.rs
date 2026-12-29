//! Slepian sequences and multitaper spectra against `scipy.signal.windows.dpss` and Thomson's
//! formulas written with NumPy.

use scirs2_signal::multitaper::enhanced::{enhanced_pmtm, MultitaperConfig};
use scirs2_signal::multitaper::{adaptive_psd, pmtm};
use scirs2_signal::spectral::multitaper::{adaptive_multitaper_psd, dpss_windows, multitaper_psd};
use scirs2_signal::window::get_window;

const FS: f64 = 50.0;
const BINS: [usize; 5] = [0, 1, 18, 40, 64];

fn signal() -> Vec<f64> {
    let value =
        |i: f64| (0.9 * i).sin() + 0.3 * (0.05 * i * i).cos() + 0.4 * (i.powi(3) * 0.013).sin();
    (0..128).map(|i| value(i as f64)).collect()
}

fn assert_bins(name: &str, psd: &[f64], expected: [f64; 5]) {
    for (bin, expected) in BINS.into_iter().zip(expected) {
        let error = (psd[bin] - expected).abs() / expected;
        assert!(
            error < 1e-6,
            "{name}, bin {bin}: {} for {expected}",
            psd[bin]
        );
    }
}

#[test]
fn windows() {
    // `dpss(8, 2.5)` and `dpss(7, 3.0, sym=False)`
    let even = [
        0.05240436085399438,
        0.2631860434811116,
        0.639750596958442,
        0.9624060150375939,
    ];
    let periodic = [
        0.03631428877052942,
        0.2199598612663154,
        0.600469625260937,
        0.9552238805970149,
        0.9552238805970149,
        0.6004696252609371,
        0.2199598612663154,
    ];
    let window = scirs2_signal::window::families::specialized::dpss_approximation(8, 2.5, true);
    for (x, y) in window.expect("window").iter().zip(even) {
        assert!((x - y).abs() < 1e-12, "{x} {y}");
    }
    let window = get_window("dpss", 7, true).expect("window");
    for (x, y) in window.iter().zip(periodic) {
        assert!((x - y).abs() < 1e-12, "{x} {y}");
    }
    // `dpss(16, 5, 4)` and `dpss(12, 5, 3)`: the band is wider than a quarter of the frequencies.
    let tapers = dpss_windows(16, 5.0, 4).expect("tapers");
    let expected = [
        (
            1,
            [
                0.0015950748550048403,
                0.014171822275176996,
                0.06117552871985394,
            ],
        ),
        (
            3,
            [0.01751044493431615, 0.10341661886681054, 0.2782461549783543],
        ),
    ];
    for (taper, start) in expected {
        for (x, y) in tapers[taper].iter().zip(start) {
            assert!((x - y).abs() < 1e-11, "taper {taper}: {x} {y}");
        }
    }
    let tapers = dpss_windows(12, 5.0, 3).expect("tapers");
    for (x, y) in tapers[2]
        .iter()
        .zip([0.02076262248925539, 0.13727467456267975])
    {
        assert!((x - y).abs() < 1e-11, "{x} {y}");
    }
}

#[test]
fn spectra() {
    let mean = [
        0.001012124567093509,
        0.0013214159908261519,
        0.1939033008442276,
        0.006515277090866245,
        0.002176902534031136,
    ];
    let by_ratio = [
        0.0010167136266770631,
        0.0013288900754350977,
        0.19538852217352887,
        0.006576109038850886,
        0.002166324059704583,
    ];
    let adaptive = [
        0.0010118578441927833,
        0.001414375610477646,
        0.19280179752687554,
        0.006850259043531799,
        0.002058314106126748,
    ];
    let x = signal();
    let (freqs, psd) = multitaper_psd(&x, FS, 4.0, 7).expect("mean");
    assert_eq!((freqs.len(), freqs[64]), (65, 25.0));
    assert_bins("multitaper_psd", &psd, mean);
    let (_, psd) = adaptive_multitaper_psd(&x, FS, 4.0, 7, 200).expect("adaptive");
    assert_bins("adaptive_multitaper_psd", &psd, adaptive);
    let (_, psd, _, _) = pmtm(&x, Some(FS), None, None, None, None, None).expect("pmtm");
    assert_bins("pmtm", &psd, by_ratio);
    let (_, psd) = adaptive_psd(&x, Some(FS), None, None, None, None, None).expect("adaptive");
    assert_bins("adaptive_psd", &psd, adaptive);
    let (_, psd) = adaptive_psd(&x, Some(FS), None, None, None, Some(false), None).expect("fixed");
    assert_bins("adaptive_psd, fixed", &psd, by_ratio);
    let mut config = MultitaperConfig {
        fs: FS,
        confidence: Some(0.95),
        ..Default::default()
    };
    let result = enhanced_pmtm(&x, &config).expect("enhanced");
    assert_bins("enhanced_pmtm", &result.psd, adaptive);
    // `scipy.stats.chi2` with 13.99 degrees of freedom
    let (lower, upper) = result.confidence_intervals.expect("interval");
    assert!((lower[18] / result.psd[18] - 0.5359412986708064).abs() < 1e-5);
    assert!((upper[18] / result.psd[18] - 2.487914525835823).abs() < 1e-4);
    config.adaptive = false;
    let result = enhanced_pmtm(&x, &config).expect("enhanced");
    assert_bins("enhanced_pmtm, fixed", &result.psd, by_ratio);
}
