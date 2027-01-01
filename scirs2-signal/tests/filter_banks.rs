//! Filter banks give the signal back, and their analysis agrees with what they do

use scirs2_core::ndarray::{Array1, Array2};
use scirs2_signal::dwt::Wavelet;
use scirs2_signal::filter_banks::{
    CosineModulatedFilterBank, FilterBankType, FilterBankWindow, QmfBank,
};
use scirs2_signal::resampling::{
    PerfectReconstructionConfig, PerfectReconstructionFilterBank, PrFilterDesign,
};

fn signal(n: usize) -> Array1<f64> {
    Array1::from_shape_fn(n, |i| {
        (i as f64 * 0.7).sin() + ((i * i + 3) % 13) as f64 / 13.0
    })
}

fn largest_difference(x: &Array1<f64>, y: &Array1<f64>) -> f64 {
    assert!(y.len() >= x.len());
    let expected = |i| x.get(i).copied().unwrap_or(0.0);
    y.iter()
        .enumerate()
        .fold(0.0, |max, (i, y)| f64::max(max, (y - expected(i)).abs()))
}

fn check_bank(name: &str, bank: &QmfBank, orthogonal: bool) {
    assert_eq!(bank.filter_length, bank.analysis_filters.ncols());
    for n in [1, 7, 64, 101] {
        let x = signal(n);
        let subbands = bank.analysis(&x).expect(name);
        let error = largest_difference(&x, &bank.synthesis(&subbands).expect(name));
        assert!(error < 1e-12, "{name}, {n} samples: {error}");
        let energy: f64 = subbands.iter().flatten().map(|v| v * v).sum();
        if orthogonal {
            assert!(
                (energy - x.dot(&x)).abs() < 1e-12 * energy,
                "{name}: energy"
            );
        }
    }
    let analysis = bank.analyze_properties().expect(name);
    assert!(analysis.perfect_reconstruction, "{name}: {analysis:?}");
    assert!(analysis.stopband_attenuation > 3.0, "{name}: {analysis:?}");
    // A disturbed bank is found out
    let mut disturbed = bank.clone();
    disturbed.synthesis_filters[[0, 0]] += 0.01;
    let analysis = disturbed.analyze_properties().expect(name);
    assert!(!analysis.perfect_reconstruction, "{name}");
    assert!(analysis.aliasing_distortion > 1e-4, "{name}");
}

#[test]
fn qmf_banks() {
    use FilterBankType::*;
    for bank_type in [
        PerfectReconstruction,
        Orthogonal,
        Biorthogonal,
        CosineModulated,
    ] {
        for channels in [2, 3, 4, 5, 8] {
            let bank = QmfBank::new(channels, bank_type).expect("bank");
            let name = format!("{bank_type:?} {channels}");
            check_bank(&name, &bank, bank_type != Biorthogonal);
        }
    }
    for channels in [2, 4, 8] {
        let bank = QmfBank::new(channels, TreeStructured).expect("bank");
        check_bank(&format!("tree {channels}"), &bank, true);
    }
    assert!(QmfBank::new(6, TreeStructured).is_err());
    assert!(QmfBank::with_prototype(&Array1::ones(4), 2, TreeStructured).is_err());
}

/// Channel k of a tree and of a modulated bank has its energy between k and k + 1 channel widths
#[test]
fn channels_are_in_the_order_of_their_frequencies() {
    use FilterBankType::*;
    for bank_type in [PerfectReconstruction, CosineModulated, TreeStructured] {
        let bank = QmfBank::new(4, bank_type).expect("bank");
        for band in 0..4 {
            let omega = std::f64::consts::PI * (band as f64 + 0.5) / 4.0;
            let tone = Array1::from_shape_fn(400, |i| (omega * i as f64).cos());
            let subbands = bank.analysis(&tone).expect("analysis");
            let energy: Vec<f64> = subbands.iter().map(|s| s.dot(s)).collect();
            assert!(
                energy[band] > 0.7 * energy.iter().sum::<f64>(),
                "{bank_type:?} {band}: {energy:?}"
            );
        }
    }
}

#[test]
fn two_channel_tree_is_the_wavelet() {
    let filters = Wavelet::DB(2).filters().expect("filters");
    let lowpass = Array1::from(filters.dec_lo.clone());
    let bank = QmfBank::with_prototype(&lowpass, 2, FilterBankType::TreeStructured).expect("bank");
    for (a, b) in bank.analysis_filters.row(0).iter().zip(&filters.dec_lo) {
        assert!((a - b).abs() < 1e-15);
    }
    let sign = (bank.analysis_filters[[1, 0]] / filters.dec_hi[0]).signum();
    for (a, b) in bank.analysis_filters.row(1).iter().zip(&filters.dec_hi) {
        assert!((a - sign * b).abs() < 1e-15);
    }
}

#[test]
fn cosine_modulated_banks() {
    use FilterBankWindow::*;
    for window in [Kaiser(5.0), Hamming, Hann, Blackman, Rectangular] {
        for (channels, overlap) in [(2, 2), (4, 1), (4, 2), (4, 4), (5, 4), (4, 3)] {
            let bank = CosineModulatedFilterBank::new(channels, overlap, window).expect("bank");
            check_bank(
                &format!("{window:?} {channels} {overlap}"),
                &bank.qmf_bank,
                true,
            );
        }
    }
    // The sine window already has the property: nothing is changed but its scale
    use std::f64::consts::PI;
    let sine = Array1::from_shape_fn(8, |n| (PI * (n as f64 + 0.5) / 8.0).sin());
    let bank = QmfBank::with_prototype(&(&sine * 3.0), 4, FilterBankType::CosineModulated);
    let filters = bank.expect("bank").analysis_filters;
    for ((k, n), value) in filters.indexed_iter() {
        let angle = PI / 4.0 * (n as f64 + 0.5 + 2.0) * (k as f64 + 0.5);
        assert!((value - 0.5f64.sqrt() * sine[n] * angle.cos()).abs() < 1e-14);
    }
}

#[test]
fn banks_with_periodic_continuation() {
    let designs = [
        PrFilterDesign::Orthogonal,
        PrFilterDesign::Biorthogonal,
        PrFilterDesign::LinearPhase,
        PrFilterDesign::ModulatedDft,
        PrFilterDesign::CustomPrototype(Array1::from_shape_fn(24, |n| 1.0 + (n * n % 7) as f64)),
    ];
    for design in designs {
        for (channels, decimation) in [(2, 2), (4, 4), (6, 6), (6, 3), (4, 1), (3, 3)] {
            let config = PerfectReconstructionConfig {
                num_channels: channels,
                filter_length: 24,
                decimation_factor: decimation,
                reconstruction_delay: 0,
                pr_tolerance: 1e-13,
            };
            let name = format!("{design:?} {channels} {decimation}");
            let bank = PerfectReconstructionFilterBank::new(config, design.clone()).expect(&name);
            for n in [1, 12, 50] {
                let x = signal(n);
                let subbands = bank.analysis(&x).expect(&name);
                assert_eq!(subbands[0].len(), n.div_ceil(decimation));
                let error = largest_difference(&x, &bank.synthesis(&subbands).expect(&name));
                assert!(error < 1e-12, "{name}, {n} samples: {error}");
                assert!(bank.verify_perfect_reconstruction(&x).expect(&name).1);
            }
            let found = bank.analyze_properties().expect(&name);
            assert!(found.perfect_reconstruction_satisfied && found.aliasing_level < 1e-12);

            let mut delayed = bank.clone();
            delayed.config.reconstruction_delay = 5;
            assert!(
                delayed
                    .verify_perfect_reconstruction(&signal(50))
                    .expect(&name)
                    .1
            );
        }
    }
}

#[test]
fn linear_phase() {
    let symmetric = |filters: &Array2<f64>, length: usize| {
        for row in filters.outer_iter() {
            let sign = (row[0] * row[length - 1]).signum();
            for n in 0..length {
                assert!((row[n] - sign * row[length - 1 - n]).abs() < 1e-14);
            }
        }
    };
    let config = PerfectReconstructionConfig::default();
    let bank = PerfectReconstructionFilterBank::new(config, PrFilterDesign::LinearPhase);
    symmetric(&bank.expect("bank").analysis_filters, 8);
    let bank = QmfBank::new(4, FilterBankType::Biorthogonal).expect("bank");
    symmetric(&bank.analysis_filters, 4);
    symmetric(&bank.synthesis_filters, 4);
}
