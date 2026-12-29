//! Every wavelet transform with an inverse gives the signal back
use scirs2_core::ndarray::{Array1, Array2};
use scirs2_signal::dwt::Wavelet;
use std::panic::{catch_unwind, AssertUnwindSafe};

fn samples(n: usize) -> Vec<f64> {
    let x = |i: f64| (0.7 * i * i + 0.3).sin() + 0.1 * i;
    (0..n).map(|i| x(i as f64)).collect()
}

fn image(rows: usize, cols: usize) -> Array2<f64> {
    Array2::from_shape_vec((rows, cols), samples(rows * cols)).expect("shape")
}

/// Failures by name; a longer result has to begin with the signal
#[derive(Default)]
struct Report(Vec<String>);

impl Report {
    fn check<F, E>(&mut self, name: String, x: &[f64], inverse: F)
    where
        F: FnOnce() -> Result<Vec<f64>, E>,
        E: std::fmt::Display,
    {
        let far = |y: &[f64]| {
            x.iter()
                .zip(y)
                .map(|(x, y)| (x - y).abs())
                .fold(0.0, f64::max)
        };
        match catch_unwind(AssertUnwindSafe(inverse)) {
            Ok(Ok(y)) if y.len() >= x.len() && y.len() <= x.len() + 1 && far(&y) < 1e-8 => {}
            Ok(Ok(y)) => self.0.push(format!("{name}: {} {:.1e}", y.len(), far(&y))),
            Ok(Err(e)) => self.0.push(format!("{name}: {e}")),
            Err(_) => self.0.push(format!("{name}: panic")),
        }
    }
    fn end(self) {
        assert!(self.0.is_empty(), "{:#?}", self.0);
    }
}

const WAVELETS: [Wavelet; 8] = [
    Wavelet::Haar,
    Wavelet::DB(2),
    Wavelet::DB(4),
    Wavelet::DB(13),
    Wavelet::Sym(8),
    Wavelet::Coif(2),
    Wavelet::BiorNrNd { nr: 4, nd: 4 },
    Wavelet::RBioNrNd { nr: 1, nd: 3 },
];

#[test]
fn packets() {
    use scirs2_signal::spectral::wavelet_packet::{decompose, reconstruct, WaveletType};
    use scirs2_signal::{wpt, wpt2d, wpt_enhanced};
    let mut report = Report::default();
    for wavelet in WAVELETS {
        for mode in ["symmetric", "periodic", "zero"] {
            for n in [5, 6, 32, 45] {
                let x = samples(n);
                for nodes in [
                    &[(2, 0), (2, 1), (2, 2), (2, 3)][..],
                    &[(1, 0), (2, 2), (2, 3)],
                ] {
                    report.check(format!("wpt {wavelet:?} {mode} {n} {nodes:?}"), &x, || {
                        let tree = wpt::wp_decompose(&x, wavelet, 2, Some(mode))?;
                        let y = wpt::reconstruct_from_nodes(&tree, nodes)?;
                        assert_eq!(y.len(), n);
                        Ok::<_, scirs2_signal::SignalError>(y)
                    });
                }
                if n < 32 {
                    continue;
                }
                report.check(format!("wpt_enhanced {wavelet:?} {mode} {n}"), &x, || {
                    let tree = wpt_enhanced::WaveletPacketTree::new(&x, wavelet, 2, mode)?;
                    tree.reconstruct(&[(2, 0), (2, 1), (2, 2), (2, 3)])
                });
                report.check(
                    format!("wpt_enhanced mixed {wavelet:?} {mode} {n}"),
                    &x,
                    || {
                        let tree = wpt_enhanced::WaveletPacketTree::new(&x, wavelet, 2, mode)?;
                        tree.reconstruct(&[(1, 0), (2, 2), (2, 3)])
                    },
                );
            }
            for (rows, cols) in [(4, 5), (16, 32), (17, 21)] {
                let x = image(rows, cols);
                let flat = x.clone().into_raw_vec_and_offset().0;
                report.check(
                    format!("wpt2d {wavelet:?} {mode} {rows}x{cols}"),
                    &flat,
                    || {
                        let tree = wpt2d::wpt2d_full(&x, wavelet, 2, Some(mode))?;
                        let y = tree.reconstruct()?;
                        assert_eq!(y.dim(), x.dim());
                        Ok::<_, scirs2_signal::SignalError>(y.into_raw_vec_and_offset().0)
                    },
                );
            }
        }
    }
    for wavelet in [
        WaveletType::Haar,
        WaveletType::Db4,
        WaveletType::Sym8,
        WaveletType::Coif2,
    ] {
        for n in [1, 5, 64, 100, 101] {
            let x = samples(n);
            let tree = decompose(&x, wavelet, 2).expect("transform").tree;
            assert_eq!(tree[1].len(), n.div_ceil(2), "periodised");
            assert_eq!(tree[3].len(), n.div_ceil(4), "periodised");
            report.check(format!("spectral {wavelet:?} {n}"), &x, || {
                reconstruct(&decompose(&x, wavelet, 2)?)
            });
        }
    }
    report.end();
}

#[test]
fn dual_tree() {
    use scirs2_signal::wavelets::{BoundaryMode, DtcwtConfig, DtcwtProcessor, FilterSet};
    let mut report = Report::default();
    for filter_set in [
        FilterSet::Kingsbury,
        FilterSet::LeGall,
        FilterSet::Daubechies97,
    ] {
        for boundary_mode in [
            BoundaryMode::Symmetric,
            BoundaryMode::Periodic,
            BoundaryMode::Zero,
        ] {
            for num_levels in [1, 3] {
                let config = DtcwtConfig {
                    num_levels,
                    filter_set,
                    boundary_mode,
                    check_perfect_reconstruction: false,
                };
                let name = format!("{filter_set:?} {boundary_mode:?} {num_levels}");
                let x = Array1::from(samples(64));
                report.check(format!("1-D {name}"), &samples(64), || {
                    let transform = DtcwtProcessor::new(config.clone())?;
                    let y = transform.dtcwt_1d_inverse(&transform.dtcwt_1d_forward(&x)?)?;
                    Ok::<_, scirs2_signal::SignalError>(y.to_vec())
                });
                let x = image(32, 32);
                report.check(format!("2-D {name}"), &samples(1024), || {
                    let transform = DtcwtProcessor::new(config)?;
                    let y = transform.dtcwt_2d_inverse(&transform.dtcwt_2d_forward(&x)?)?;
                    Ok::<_, scirs2_signal::SignalError>(y.iter().copied().collect())
                });
            }
        }
    }
    report.end();
}

#[test]
fn filter_banks() {
    use scirs2_signal::filter_banks::WaveletFilterBank;
    use scirs2_signal::gpu::fast_wavelet::{fast_dwt, fast_idwt, FastDwtConfig, FastWaveletType};
    let mut report = Report::default();
    for name in ["haar", "db2", "db4", "db10", "coif3", "sym5", "sym6"] {
        for n in [5, 6, 64, 101] {
            let x = samples(n);
            report.check(format!("WaveletFilterBank {name} {n}"), &x, || {
                let bank = WaveletFilterBank::new(name, 3)?;
                let y = bank.reconstruct(&bank.decompose(&Array1::from(x.clone()))?)?;
                Ok::<_, scirs2_signal::SignalError>(y.to_vec())
            });
        }
    }
    for wavelet in [
        FastWaveletType::Haar,
        FastWaveletType::Db4,
        FastWaveletType::Db8,
    ] {
        for n in [5, 6, 64, 100, 101] {
            let x = samples(n);
            let config = FastDwtConfig { wavelet, levels: 2 };
            report.check(format!("fast_dwt {wavelet:?} {n}"), &x, || {
                let y = fast_idwt(&fast_dwt(&Array1::from(x.clone()), &config)?, &config)?;
                Ok::<_, scirs2_signal::SignalError>(y.to_vec())
            });
        }
    }
    report.end();
}

#[test]
fn extended_images() {
    use scirs2_signal::dwt2d_boundary_enhanced::BoundaryMode2D as Mode;
    use scirs2_signal::dwt2d_boundary_enhanced::{self as extended, BoundaryConfig2D};
    let mut report = Report::default();
    for wavelet in WAVELETS {
        for mode in [
            Mode::Zero,
            Mode::Constant,
            Mode::Symmetric,
            Mode::Periodic,
            Mode::Smooth,
        ] {
            for levels in [1, 2] {
                let x = image(33, 40);
                let config = BoundaryConfig2D {
                    mode,
                    ..Default::default()
                };
                let name = format!("{wavelet:?} {mode:?} {levels}");
                report.check(name, &samples(33 * 40), || {
                    let c = extended::wavedec2_enhanced(&x, wavelet, levels, &config)?;
                    let y = extended::waverec2_enhanced(&c, wavelet)?;
                    assert_eq!(y.dim(), x.dim());
                    Ok::<_, scirs2_signal::SignalError>(y.into_raw_vec_and_offset().0)
                });
            }
        }
    }
    report.end();
}

#[test]
fn refined_packets() {
    use scirs2_signal::dwt2d_super_refined::{
        advanced_refined_wavelet_packet_2d, advanced_refined_wavelet_packet_inverse_2d,
        AdvancedRefinedConfig,
    };
    let mut report = Report::default();
    for (rows, cols) in [(64, 64), (33, 40), (7, 5)] {
        let x = image(rows, cols);
        for wavelet in [
            Wavelet::Haar,
            Wavelet::DB(4),
            Wavelet::Sym(8),
            Wavelet::BiorNrNd { nr: 4, nd: 4 },
        ] {
            // The configuration as it is, and with tiles
            for tile_size in [(256, 256), (8, 8)] {
                let name = format!("{wavelet:?} {rows}x{cols} {tile_size:?}");
                report.check(name, &samples(rows * cols), || {
                    let config = AdvancedRefinedConfig {
                        tile_size,
                        tile_overlap: 2,
                        ..Default::default()
                    };
                    let c = advanced_refined_wavelet_packet_2d(&x, &wavelet, &config)?;
                    assert!((c.quality_metrics.perceptual_quality - 1.0).abs() < 1e-9);
                    let y = advanced_refined_wavelet_packet_inverse_2d(&c, &wavelet, &config)?;
                    Ok::<_, scirs2_signal::SignalError>(y.image.iter().copied().collect())
                });
            }
        }
    }
    report.end();
}

/// Noise becomes less, and the mean of the image stays
#[test]
fn refined_denoising() {
    use scirs2_signal::dwt2d_super_refined as refined;
    let clean = Array2::from_shape_fn((64, 64), |(i, j)| {
        5.0 + (i as f64 / 8.0).sin() * (j as f64 / 8.0).cos()
    });
    // Reproducible noise with a standard deviation of 0.2
    let mut state = 1_u64;
    let mut uniform = || {
        state = state
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        (state >> 11) as f64 / (1_u64 << 53) as f64
    };
    let noisy = clean.mapv(|x| x + 0.2 * ((0..12).map(|_| uniform()).sum::<f64>() - 6.0));
    let mse = |x: &Array2<f64>| (x - &clean).iter().map(|e| e * e).sum::<f64>() / 4096.0;
    let config = refined::AdvancedRefinedDenoisingConfig {
        noise_variance: Some(0.04),
        threshold_method: refined::ThresholdMethod::Soft,
        edge_preservation: 0.8,
        perceptual_weighting: true,
    };
    let result = refined::advanced_refined_denoise_2d(&noisy, &Wavelet::Sym(4), &config);
    let denoised = result.expect("denoising").denoised_image;
    assert!(
        mse(&denoised) < 0.4 * mse(&noisy),
        "{} {}",
        mse(&denoised),
        mse(&noisy)
    );
}
