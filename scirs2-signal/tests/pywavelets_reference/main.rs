//! Wavelet transforms against PyWavelets, and reconstruction as the exact property
#[rustfmt::skip]
mod data;

use scirs2_core::ndarray::Array2;
use scirs2_signal::dwt::{self, Wavelet};
use scirs2_signal::{swt, wpt};

fn samples(n: usize) -> Vec<f64> {
    let x = |i: f64| (0.7 * i * i + 0.3).sin() + 0.1 * i;
    (0..n).map(|i| x(i as f64)).collect()
}

fn distance(a: &[f64], b: &[f64]) -> f64 {
    let far = a.iter().zip(b).map(|(a, b)| (a - b).abs());
    far.fold(0.0, f64::max)
}

const WAVELETS: [Wavelet; 9] = [
    Wavelet::Haar,
    Wavelet::DB(2),
    Wavelet::DB(3),
    Wavelet::DB(4),
    Wavelet::DB(8),
    Wavelet::Sym(4),
    Wavelet::Coif(1),
    Wavelet::BiorNrNd { nr: 2, nd: 2 },
    Wavelet::RBioNrNd { nr: 2, nd: 2 },
];
const MODES: [&str; 5] = ["symmetric", "reflect", "periodic", "constant", "zero"];

#[test]
fn single_level() {
    let mut wrong = vec![];
    for (wavelet, mode, n, approx, detail) in data::DWT {
        let (a, d) = dwt::dwt_decompose(&samples(*n), *wavelet, Some(mode)).expect("transform");
        assert_eq!((a.len(), d.len()), (approx.len(), detail.len()));
        let far = distance(&a, approx).max(distance(&d, detail));
        if far > 1e-10 {
            wrong.push(format!("{wavelet:?} {mode} {n}: {far:.1e}"));
        }
    }
    assert!(wrong.is_empty(), "{wrong:#?}");
}

#[test]
fn single_level_is_inverted() {
    let mut wrong = vec![];
    for wavelet in WAVELETS {
        for mode in MODES {
            for n in [1, 2, 3, 4, 5, 8, 9, 16, 33] {
                let x = samples(n);
                let (a, d) = dwt::dwt_decompose(&x, wavelet, Some(mode)).expect("transform");
                let y = dwt::dwt_reconstruct(&a, &d, wavelet).expect("inverse");
                let far = distance(&x, &y);
                if y.len() < n || far > 1e-9 {
                    wrong.push(format!("{wavelet:?} {mode} {n}: {} {far:.1e}", y.len()));
                }
            }
        }
    }
    assert!(wrong.is_empty(), "{wrong:#?}");
}

#[test]
fn several_levels_are_inverted() {
    let mut wrong = vec![];
    for wavelet in WAVELETS {
        for mode in MODES {
            for n in [32, 45, 64] {
                let x = samples(n);
                let c = dwt::wavedec(&x, wavelet, Some(3), Some(mode)).expect("transform");
                let y = dwt::waverec(&c, wavelet).expect("inverse");
                let far = distance(&x, &y);
                if y.len() < n || far > 1e-8 {
                    wrong.push(format!("{wavelet:?} {mode} {n}: {} {far:.1e}", y.len()));
                }
            }
        }
    }
    assert!(wrong.is_empty(), "{wrong:#?}");
}

#[test]
fn stationary_transform() {
    let mut wrong = vec![];
    for (wavelet, n, approx, detail) in data::SWT {
        let x = samples(*n);
        let (a, d) = swt::swt_decompose(&x, *wavelet, 1, Some("periodic")).expect("transform");
        let far = distance(&a, approx).max(distance(&d, detail));
        if far > 1e-10 {
            wrong.push(format!("{wavelet:?} {n}: {far:.1e} {a:?} {approx:?}"));
        }
    }
    // Exact for the periodic extension, which is the default; the other ones only inside
    for wavelet in WAVELETS {
        for mode in [None, Some("periodic"), Some("symmetric"), Some("zero")] {
            for (level, n) in [(1, 7), (1, 64), (2, 45), (3, 5), (3, 512)] {
                let periodic = mode.is_none_or(|m| m == "periodic");
                if !periodic && n < 512 {
                    continue;
                }
                let x = samples(n);
                let (d, a) = swt::swt(&x, wavelet, level, mode).expect("transform");
                let y = swt::iswt(&d, &a, wavelet).expect("inverse");
                let inside = if periodic { 0..n } else { 200..312 };
                let far = distance(&x[inside.clone()], &y[inside]);
                if far > 1e-9 {
                    wrong.push(format!("{wavelet:?} {mode:?} {level} {n}: {far:.1e}"));
                }
            }
        }
        // Every second coefficient is that of the decimated transform
        let x = samples(64);
        let (a, d) = swt::swt_decompose(&x, wavelet, 1, Some("zero")).expect("transform");
        let (b, e) = dwt::dwt_decompose(&x, wavelet, Some("zero")).expect("transform");
        let half = wavelet.filters().expect("filters").dec_lo.len() / 2;
        for i in half..28 {
            // b[i] is centred at 2 i + 1, a[m] at m + half
            let m = 2 * i + 1 - half;
            if (a[m] - b[i]).abs().max((d[m] - e[i]).abs()) > 1e-12 {
                wrong.push(format!("{wavelet:?}: coefficient {i}"));
            }
        }
        // Single precision
        let y: Vec<f32> = samples(300).iter().map(|x| *x as f32).collect();
        for mode in [None, Some("symmetric"), Some("zero")] {
            let (a, d) = swt::swt_decompose(&y, wavelet, 3, mode).expect("transform");
            let (b, e) = swt::swt_decompose_simd_pipelined(&y, wavelet, 3, mode).expect("f32");
            let wide = |v: Vec<f32>| v.into_iter().map(f64::from).collect::<Vec<_>>();
            let far = distance(&a, &wide(b)).max(distance(&d, &wide(e)));
            if far > 1e-4 {
                wrong.push(format!("{wavelet:?} {mode:?} f32: {far:.1e}"));
            }
        }
    }
    assert!(wrong.is_empty(), "{wrong:#?}");
}

#[test]
fn packets_are_inverted() {
    let mut wrong = vec![];
    for wavelet in WAVELETS {
        for mode in MODES {
            let x = samples(64);
            let result = wpt::wp_decompose(&x, wavelet, 2, Some(mode))
                .and_then(|t| wpt::reconstruct_from_nodes(&t, &[(2, 0), (2, 1), (2, 2), (2, 3)]));
            match result {
                Ok(y) if y.len() >= 64 && distance(&x, &y) < 1e-8 => {}
                Ok(y) => wrong.push(format!(
                    "{wavelet:?} {mode}: {} {:.1e}",
                    y.len(),
                    distance(&x, &y)
                )),
                Err(e) => wrong.push(format!("{wavelet:?} {mode}: {e}")),
            }
        }
    }
    assert!(wrong.is_empty(), "{wrong:#?}");
}

#[test]
fn images_are_inverted() {
    use scirs2_signal::dwt2d_advanced::{self, EdgeMode2D};
    use scirs2_signal::dwt2d_enhanced::{self, BoundaryMode, Dwt2dConfig};
    use scirs2_signal::swt2d;
    let mut wrong = vec![];
    let far = |x: &Array2<f64>, y: &Array2<f64>| {
        assert_eq!(x.dim(), y.dim());
        let pairs = x.iter().zip(y).map(|(x, y)| (x - y).abs());
        pairs.fold(0.0, f64::max)
    };
    let image =
        |rows, cols| Array2::from_shape_vec((rows, cols), samples(rows * cols)).expect("shape");
    let mut check = |name: String, x: &Array2<f64>, y: Array2<f64>| {
        if far(x, &y) > 1e-8 {
            wrong.push(format!("{name}: {:.1e}", far(x, &y)));
        }
    };

    for wavelet in WAVELETS {
        for (rows, cols) in [(16, 12), (17, 13), (5, 32)] {
            let x = image(rows, cols);
            for mode in [
                EdgeMode2D::Symmetric,
                EdgeMode2D::Reflect,
                EdgeMode2D::Periodic,
                EdgeMode2D::Zero,
                EdgeMode2D::Replicate,
                EdgeMode2D::AntiSymmetric,
                EdgeMode2D::GradientPreserving,
                EdgeMode2D::SmoothPoly,
            ] {
                let name = format!("dwt2d_advanced {wavelet:?} {mode:?} {rows}x{cols}");
                let c = dwt2d_advanced::dwt2d_decompose(&x, wavelet, mode).expect("transform");
                let y = dwt2d_advanced::dwt2d_reconstruct(&c).expect("inverse");
                check(name.clone(), &x, y);
                let c = dwt2d_advanced::wavedec2(&x, wavelet, 2, mode).expect("transform");
                let y = dwt2d_advanced::waverec2(&c).expect("inverse");
                check(name + " 2 levels", &x, y);
            }
            for level in 1..=3 {
                let c = swt2d::swt2d(&x, wavelet, level, None).expect("transform");
                let y = swt2d::iswt2d(&c, wavelet, None).expect("inverse");
                check(format!("swt2d {wavelet:?} {level} {rows}x{cols}"), &x, y);
            }
        }

        let x = image(65, 70);
        for boundary_mode in [
            BoundaryMode::Symmetric,
            BoundaryMode::Periodic,
            BoundaryMode::Zero,
            BoundaryMode::Constant(3.0),
            BoundaryMode::AntiSymmetric,
            BoundaryMode::Smooth,
            BoundaryMode::Adaptive,
            BoundaryMode::Extrapolate,
        ] {
            let mut coefficients = vec![];
            for (use_parallel, memory_optimized) in [(true, false), (false, false), (true, true)] {
                let config = Dwt2dConfig {
                    boundary_mode,
                    use_parallel,
                    memory_optimized,
                    block_size: 32,
                    ..Default::default()
                };
                let name = format!("dwt2d_enhanced {wavelet:?} {boundary_mode:?} {config:?}");
                let c = dwt2d_enhanced::enhanced_dwt2d_decompose(&x, wavelet, &config)
                    .expect("transform");
                let y = dwt2d_enhanced::enhanced_dwt2d_reconstruct(&c, wavelet, &config)
                    .expect("inverse");
                check(name.clone(), &x, y);
                let d =
                    dwt2d_enhanced::wavedec2_enhanced(&x, wavelet, 2, &config).expect("transform");
                let y = dwt2d_enhanced::waverec2_enhanced(&d).expect("inverse");
                check(name + " 2 levels", &x, y);
                coefficients.push(c.approx);
            }
            assert_eq!(coefficients[0], coefficients[1]);
            assert_eq!(coefficients[0], coefficients[2]);
        }
    }
    assert!(wrong.is_empty(), "{wrong:#?}");
}

/// Largest deviation of the low passes from the conditions of exact reconstruction
fn reconstruction_error(filters: &dwt::WaveletFilters) -> f64 {
    let (h, g) = (&filters.dec_lo, &filters.rec_lo);
    let product = |lag: usize| -> f64 {
        let terms = h.iter().enumerate().filter(|(i, _)| *i <= lag);
        terms
            .filter_map(|(i, x)| g.get(lag - i).map(|y| x * y))
            .sum()
    };
    let centre = h.len() - 1;
    let lags = (0..2 * h.len() - 1).filter(|lag| lag % 2 == centre % 2);
    lags.map(|lag| (product(lag) - if lag == centre { 1.0 } else { 0.0 }).abs())
        .fold(0.0, f64::max)
}

#[test]
fn every_filter() {
    let mut wavelets = vec![(Wavelet::Haar, 1e-15)];
    wavelets.extend((1..=20).map(|n| (Wavelet::DB(n), 1e-14)));
    wavelets.extend((2..=20).map(|n| (Wavelet::Sym(n), 1e-14)));
    wavelets.extend((1..=5).map(|n| (Wavelet::Coif(n), 1e-14)));
    let orders = [
        (1, 1),
        (1, 3),
        (1, 5),
        (2, 2),
        (2, 4),
        (2, 6),
        (2, 8),
        (3, 1),
        (3, 3),
        (3, 5),
        (3, 7),
        (3, 9),
        (4, 4),
        (5, 5),
        (6, 8),
    ];
    for (nr, nd) in orders {
        wavelets.push((Wavelet::BiorNrNd { nr, nd }, 1e-13));
        wavelets.push((Wavelet::RBioNrNd { nr, nd }, 1e-13));
    }
    // The transform of the Meyer wavelet is exact with infinitely many coefficients only: 7.7e-6 with
    // 61 of them. PyWavelets' "dmey", whose coefficients these are, deviates by 2.2e-3
    wavelets.extend([(Wavelet::Meyer, 1e-5), (Wavelet::DMeyer, 3e-3)]);
    for (wavelet, limit) in wavelets {
        let filters = wavelet.filters().expect("filters");
        let error = reconstruction_error(&filters);
        assert!(error < limit, "{wavelet:?}: {error:.1e}");
        let sum = |filter: &[f64]| filter.iter().sum::<f64>();
        assert!(
            (sum(&filters.dec_lo) - 2f64.sqrt()).abs() < limit.max(1e-9),
            "{wavelet:?}"
        );
        assert!(sum(&filters.dec_hi).abs() < 5.0 * limit, "{wavelet:?}");
        // Signal and inverse
        let x = samples(101);
        let (a, d) = dwt::dwt_decompose(&x, wavelet, None).expect("transform");
        let y = dwt::dwt_reconstruct(&a, &d, wavelet).expect("inverse");
        assert!(
            distance(&x, &y) < 40.0 * limit,
            "{wavelet:?}: {:.1e}",
            distance(&x, &y)
        );
    }
    // Vanishing moments of the Meyer high pass, about its centre
    let high = Wavelet::Meyer.filters().expect("filters").dec_hi;
    let centre = high.len() as f64 / 2.0;
    for power in 0..4 {
        let terms = high.iter().enumerate();
        let moment: f64 = terms
            .map(|(i, h)| h * ((i as f64 - centre) / centre).powi(power))
            .sum();
        assert!(moment.abs() < 1e-4, "moment {power}: {moment:.1e}");
    }
}
