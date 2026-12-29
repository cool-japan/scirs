//! Every wavelet denoiser must bring a noisy signal nearer to the clean one, whose size and mean it keeps
use scirs2_core::ndarray::{Array1, Array2};
use scirs2_signal::dwt::Wavelet;
use scirs2_signal::SignalError;
use std::panic::{catch_unwind, AssertUnwindSafe};

const SIGMA: f64 = 0.3;

/// Reproducible normal noise (sum of 12 uniform values)
fn noise(n: usize) -> Vec<f64> {
    let mut state = 7_u64;
    let mut uniform = || {
        state = state
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        (state >> 11) as f64 / (1_u64 << 53) as f64
    };
    (0..n)
        .map(|_| SIGMA * ((0..12).map(|_| uniform()).sum::<f64>() - 6.0))
        .collect()
}

/// Remaining part of the noise energy must be below 0.6
fn check(
    report: &mut Vec<String>,
    name: &str,
    clean: &[f64],
    run: impl FnOnce() -> Result<Vec<f64>, SignalError>,
) {
    let noise: f64 = noise(clean.len()).iter().map(|x| x * x).sum();
    match catch_unwind(AssertUnwindSafe(run)) {
        Err(_) => report.push(format!("{name}: panic")),
        Ok(Err(error)) => report.push(format!("{name}: {error}")),
        Ok(Ok(y)) if y.len() != clean.len() => {
            report.push(format!("{name}: {} values, not {}", y.len(), clean.len()))
        }
        Ok(Ok(y)) => {
            let error: f64 = y.iter().zip(clean).map(|(a, b)| (a - b).powi(2)).sum();
            println!("{name}: {:.3}", error / noise);
            let denoised = error < 0.6 * noise;
            if !denoised {
                report.push(format!("{name}: {:.3} of the noise", error / noise));
            }
        }
    }
}

#[test]
fn signals() {
    use scirs2_signal::{denoise, denoise_advanced, denoise_enhanced, wavelet_advanced};
    let mut report = Vec::new();
    for n in [512, 401] {
        let clean: Vec<f64> = (0..n)
            .map(|i| 4.0 + 2.0 * (i as f64 * 0.04).sin() + (i as f64 * 0.011).cos())
            .collect();
        let noisy: Vec<f64> = clean.iter().zip(noise(n)).map(|(a, b)| a + b).collect();
        let wavelet = Wavelet::DB(4);
        let mut check = |name: &str, run: &dyn Fn() -> Result<Vec<f64>, SignalError>| {
            check(&mut report, &format!("{name} {n}"), &clean, run)
        };
        for select in [
            denoise::ThresholdSelect::Universal,
            denoise::ThresholdSelect::Sure,
            denoise::ThresholdSelect::Minimax,
        ] {
            let method = denoise::ThresholdMethod::Soft;
            check(&format!("denoise_wavelet {select:?}"), &|| {
                denoise::denoise_wavelet(&noisy, wavelet, Some(4), method, select, None)
            });
        }
        for invariant in [true, false] {
            let config = denoise_advanced::AdvancedDenoiseConfig {
                translation_invariant: invariant,
                ..Default::default()
            };
            check(&format!("advanced_denoise {invariant}"), &|| {
                Ok(denoise_advanced::advanced_denoise(&noisy, &config)?.signal)
            });
            let config = denoise_enhanced::DenoiseConfig {
                translation_invariant: invariant,
                ..Default::default()
            };
            check(&format!("denoise_wavelet_1d {invariant}"), &|| {
                let noisy = Array1::from(noisy.clone());
                Ok(denoise_enhanced::denoise_wavelet_1d(&noisy, &config)?
                    .signal
                    .to_vec())
            });
        }
        check("wavelet_packet_denoise", &|| {
            denoise_advanced::wavelet_packet_denoise(&noisy, &Default::default())
        });
        for overlap in [true, false] {
            check(&format!("block_denoise_1d {overlap}"), &|| {
                wavelet_advanced::block_denoise_1d(&noisy, wavelet, None, None, overlap, None)
            });
        }
        check("advanced_denoise_1d", &|| {
            wavelet_advanced::advanced_denoise_1d(&noisy, &Default::default())
        });
        let rule = wavelet_advanced::ThresholdRule::VisuShrink;
        check("denoise_level_dependent", &|| {
            wavelet_advanced::denoise_level_dependent(&noisy, wavelet, &[rule; 4], None)
        });
        check("denoise_wavelet_packet", &|| {
            wavelet_advanced::denoise_wavelet_packet(&noisy, wavelet, 4, rule)
        });
    }
    assert!(report.is_empty(), "{report:#?}");
}

#[test]
fn images() {
    use scirs2_signal::{denoise_enhanced, dwt2d_advanced, dwt2d_advanced_applications};
    use scirs2_signal::{
        dwt2d_advanced_denoising as advanced, dwt2d_advanced_features, dwt2d_enhanced,
    };
    let mut report = Vec::new();
    for (rows, cols) in [(64, 64), (75, 66)] {
        let clean = Array2::from_shape_fn((rows, cols), |(i, j)| {
            4.0 + 2.0 * (i as f64 * 0.09).sin() * (j as f64 * 0.07).cos()
        });
        let noise = Array2::from_shape_vec((rows, cols), noise(rows * cols)).expect("shape");
        let noisy = &clean + &noise;
        let wavelet = Wavelet::DB(4);
        let clean: Vec<f64> = clean.iter().copied().collect();
        let mut check = |name: &str, run: &dyn Fn() -> Result<Array2<f64>, SignalError>| {
            let run = || run().map(|y| y.iter().copied().collect());
            check(&mut report, &format!("{name} {rows}x{cols}"), &clean, run)
        };
        for simd in [true, false] {
            for noise_estimation in [
                advanced::NoiseEstimationMethod::RobustMAD,
                advanced::NoiseEstimationMethod::WaveletBased,
                advanced::NoiseEstimationMethod::LocalVariance,
            ] {
                let config = advanced::AdvancedDenoisingConfig {
                    enable_simd: simd,
                    levels: 3,
                    noise_estimation,
                    ..Default::default()
                };
                check(
                    &format!("advanced_wavelet_denoise_2d {simd} {noise_estimation:?}"),
                    &|| {
                        Ok(
                            advanced::advanced_wavelet_denoise_2d(&noisy.view(), &config)?
                                .denoised_image,
                        )
                    },
                );
            }
        }
        let config = advanced::AdvancedDenoisingConfig::default();
        check("multiscale_edge_preserving_denoise", &|| {
            let scales = [0.5, 0.5];
            let view = noisy.view();
            Ok(
                advanced::multiscale_edge_preserving_denoise(&view, &scales, &config)?
                    .denoised_image,
            )
        });
        check("context_adaptive_denoise", &|| {
            let mask = Array2::from_elem((rows, cols), true);
            Ok(
                advanced::context_adaptive_denoise(&noisy.view(), &mask.view(), &config)?
                    .denoised_image,
            )
        });
        check("denoise_wavelet_2d", &|| {
            Ok(denoise_enhanced::denoise_wavelet_2d(&noisy, &Default::default())?.image)
        });
        check("denoise_2d", &|| {
            let mode = dwt2d_advanced::EdgeMode2D::Symmetric;
            dwt2d_advanced::denoise_2d(&noisy, wavelet, 3, mode, 1.0)
        });
        for method in [
            dwt2d_enhanced::DenoisingMethod::Soft,
            dwt2d_enhanced::DenoisingMethod::BayesShrink,
        ] {
            check(
                &format!("enhanced::adaptive_wavelet_denoising {method:?}"),
                &|| {
                    let variance = Some(SIGMA * SIGMA);
                    dwt2d_enhanced::adaptive_wavelet_denoising(
                        &noisy,
                        wavelet,
                        variance,
                        method.clone(),
                    )
                },
            );
        }
        check("features::advanced_wavelet_denoising", &|| {
            let config = Default::default();
            let result =
                dwt2d_advanced_features::advanced_wavelet_denoising(&noisy, wavelet, &config);
            Ok(result?.processed_image)
        });
        check("applications::adaptive_wavelet_denoising", &|| {
            use dwt2d_advanced_applications as applications;
            let config = applications::AdaptiveDenoisingConfig {
                threshold_method: applications::ThresholdMethod::Soft,
                threshold_selection: applications::ThresholdSelection::Automatic,
                adaptation: applications::AdaptationStrategy::None,
                preservetexture: false,
                edge_preservation: 0.0,
                noise_variance: Some(SIGMA * SIGMA),
            };
            let dwt_config = dwt2d_enhanced::Dwt2dConfig::default();
            applications::adaptive_wavelet_denoising(&noisy, wavelet, &config, &dwt_config)
        });
    }
    assert!(report.is_empty(), "{report:#?}");
}
