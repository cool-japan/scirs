//! Parallel filters and 2-D convolution against SciPy; the result must not depend on the blocks
//!
//! The values in `data.rs` were computed with SciPy.

mod data;

use scirs2_core::ndarray::{array, Array1, Array2};
use scirs2_signal::convolve::convolve2d;
use scirs2_signal::convolve_parallel::parallel_convolve2d_ndarray;
use scirs2_signal::filter::parallel::{self as par, MorphologicalOperation};
use scirs2_signal::filter::{
    butter, enhanced_parallel_filtfilt, EnhancedParallelFilterConfig, LockFreeStreamingFilter,
    ParallelSpectralFilter,
};
use scirs2_signal::median::{median_filter_1d, median_filter_2d, EdgeMode, MedianConfig};
use scirs2_signal::parallel_filtering_v2 as v2;

const BLOCKS: [Option<usize>; 4] = [None, Some(1), Some(7), Some(1000)];

fn check<'a>(name: &str, values: impl IntoIterator<Item = &'a f64>) {
    let (_, expected) = data::REFERENCE
        .iter()
        .find(|(n, _)| *n == name)
        .unwrap_or_else(|| panic!("no reference values for {name}"));
    close(name, values, expected, 1e-12);
}

fn close<'a>(
    name: &str,
    values: impl IntoIterator<Item = &'a f64>,
    expected: &[f64],
    tolerance: f64,
) {
    let values: Vec<f64> = values.into_iter().copied().collect();
    assert_eq!(values.len(), expected.len(), "{name}");
    for (i, (v, e)) in values.iter().zip(expected).enumerate() {
        assert!((v - e).abs() < tolerance, "{name}[{i}]: {v}, expected {e}");
    }
}

fn samples(n: usize) -> Vec<f64> {
    (0..n)
        .map(|i| (i as f64 * 0.37).sin() + 0.5 * ((i * i % 17) as f64 - 8.0) / 8.0)
        .collect()
}

const FIR: [f64; 4] = [0.1, 0.4, -0.2, 0.3];

#[test]
fn convolution_of_images() {
    let image = Array2::from_shape_fn((4, 5), |(i, j)| ((i * 7 + j * j) % 11) as f64);
    for (rows, columns) in [(2, 3), (3, 2), (5, 2), (6, 3)] {
        let kernel =
            Array2::from_shape_fn((rows, columns), |(i, j)| ((3 * i + j * j) % 5) as f64 - 1.0);
        for mode in ["full", "same", "valid"] {
            let name = format!("{rows}x{columns} {mode} zero");
            if rows > 4 && mode == "valid" {
                continue;
            }
            check(&name, &convolve2d(&image, &kernel, mode).expect(&name));
            let y = parallel_convolve2d_ndarray(image.view(), kernel.view(), mode).expect(&name);
            check(&name, &y);
        }
        for boundary in ["zero", "reflect", "wrap"] {
            let name = format!("{rows}x{columns} same {boundary}");
            let y = par::parallel_convolve2d(&image, &kernel, "same", boundary).expect(&name);
            check(&name, &y);
        }
    }
}

#[test]
fn linear_filters() {
    let (x, fir) = (samples(40), FIR.to_vec());
    let signal = Array1::from(x.clone());
    let (b, a) = butter(4, 0.2, "lowpass").expect("design");
    for block in BLOCKS {
        check(
            "lfilter",
            &par::parallel_lfilter(&b, &a, &x, block).expect("lfilter"),
        );
        // All coefficients times the same number are the same filter
        let (b3, a3): (Vec<_>, Vec<_>) = b.iter().zip(&a).map(|(b, a)| (3.0 * b, 3.0 * a)).unzip();
        check(
            "lfilter",
            &par::parallel_lfilter(&b3, &a3, &x, block).expect("lfilter"),
        );
        let y = par::parallel_filter_overlap_save(&b, &a, &signal, block).expect("lfilter");
        check("lfilter", &y);
        let two = Array2::from_shape_fn((2, 40), |(_, j)| x[j]);
        let y = par::parallel_batch_filter(&b, &a, &two, block).expect("batch");
        check("lfilter", y.row(0));
        check("lfilter", y.row(1));
        check(
            "filtfilt",
            &par::parallel_filtfilt(&b, &a, &x, block).expect("filtfilt"),
        );
        let y = par::parallel_filtfilt(&fir, &[1.0], &x, block).expect("filtfilt");
        check("filtfilt fir", &y);
        let config = EnhancedParallelFilterConfig {
            chunk_size: block,
            ..Default::default()
        };
        let y = enhanced_parallel_filtfilt(&b, &a, &x, &config).expect("filtfilt");
        check("filtfilt", &y);
        let y = par::parallel_decimate_filter(&x, &b, &a, 3, block).expect("decimation");
        let every_third: Vec<f64> = data::REFERENCE
            .iter()
            .find(|(name, _)| *name == "filtfilt")
            .map(|(_, y)| y.iter().step_by(3).copied().collect())
            .expect("reference");
        close("decimation", &y, &every_third, 1e-12);
        check(
            "cic",
            &par::parallel_cic_filter(&x, 4, 3, block).expect("cic"),
        );
        let phases = [vec![0.1, 0.3], vec![0.4, 0.0], vec![-0.2, 0.0]];
        let y = par::parallel_polyphase_filter(&x, &phases, 3, block).expect("polyphase");
        check("decimated", &y);
    }
    let config = v2::ParallelIIRConfig::default();
    check(
        "lfilter",
        &v2::parallel_iir_filter(&signal, &b, &a, &config).expect("lfilter"),
    );
    let y = LockFreeStreamingFilter::new(b, a, Default::default())
        .and_then(|filter| filter.process_block(&x))
        .expect("stream");
    check("lfilter", &y);
}

#[test]
fn convolution_with_transforms() {
    let x = samples(40);
    for fft_size in [4, 5, 16, 64] {
        let y = par::parallel_overlap_add_convolution(&x, &FIR, fft_size).expect("overlap-add");
        check("convolve", &y);
        let y = par::parallel_overlap_save_convolution(&x, &FIR, fft_size).expect("overlap-save");
        check("fir", &y);
    }
    check(
        "fir",
        &par::parallel_fft_filter(&x, &FIR, None).expect("filter"),
    );
    let y = par::cross_correlation(&x, &FIR, "full").expect("correlation");
    check("correlate", &y);
    let y = par::cross_correlation(&x, &FIR, "same").expect("correlation");
    check("correlate same", &y);
}

#[test]
fn a_gain_of_one_gives_the_signal_back() {
    let x = samples(200);
    let ones = vec![scirs2_core::numeric::Complex64::new(1.0, 0.0); 33];
    for overlap in [0.3, 0.5, 0.75] {
        let filter = ParallelSpectralFilter::new(ones.clone(), 64, overlap).expect("filter");
        let y = filter
            .apply_parallel(&x, &Default::default())
            .expect("apply");
        close("spectral filter", &y, &x, 1e-12);
    }
}

#[test]
fn order_statistics() {
    use MorphologicalOperation::{Closing, Dilation, Erosion, Opening};
    let x = samples(40);
    let signal = Array1::from(x.clone());
    for block in BLOCKS {
        check(
            "median 5",
            &par::parallel_median_filter(&x, 5, block).expect("median"),
        );
        let y = par::parallel_rank_order_filter(&x, 5, 1, block).expect("rank");
        check("rank 5 1", &y);
        let y = par::parallel_percentile_filter(&x, 5, 25.0, block).expect("percentile");
        check("rank 5 1", &y);
        for (operation, name) in [
            (Erosion, "erosion"),
            (Dilation, "dilation"),
            (Opening, "opening"),
            (Closing, "closing"),
        ] {
            let y = par::parallel_morphological_filter(&x, &[1.0; 5], operation, block);
            check(name, &y.expect(name));
        }
    }
    check(
        "median 5",
        &v2::parallel_median_filter(&signal, 5).expect("median"),
    );
    let y = median_filter_1d(&signal, 5, &MedianConfig::default()).expect("median");
    check("median 5", &y);
}

#[test]
fn frequency_domain_lms_is_block_lms() {
    let x = samples(150);
    let desired: Vec<f64> = (0..150)
        .map(|i| (0..4).filter(|j| *j <= i).map(|j| FIR[j] * x[i - j]).sum())
        .collect();
    // Transforms of 16 values hold 8 new ones; the last block is short, and there the mean over the
    // block of the one differs from the constant gain of the other only after the last output
    let (y, _, e) = par::parallel_fda_lms_filter(&x, &desired, 4, 0.1, 16).expect("fda");
    let (z, _, f) = par::parallel_block_lms_filter(&x, &desired, 4, 0.05, 8).expect("block");
    close("output", &y, &z, 1e-12);
    close("error", &e, &f, 1e-12);
    // Shorter than a block
    let short = par::parallel_fda_lms_filter(&x[..3], &desired[..3], 4, 0.1, 16);
    close("short", &short.expect("short").0, &[0.0; 3], 1e-12);
}

#[test]
fn adaptive_median_windows_grow() {
    let config = MedianConfig {
        adaptive: true,
        max_kernel_size: 7,
        edge_mode: EdgeMode::Nearest,
        ..Default::default()
    };
    // Three impulses side by side: windows of 3 and 5 around the middle one have the median 9, which
    // is their maximum. The window of 7 has the values 0.1, 0.2, 0.3, 0.4, 9, 9, 9.
    let x = array![0.0, 0.1, 0.2, 9.0, 9.0, 9.0, 0.3, 0.4, 0.5];
    let y = median_filter_1d(&x, 3, &config).expect("median");
    assert_eq!(y[4], 0.4);
    // No impulse, no change
    assert_eq!(y[7], 0.4);
    // A sample at the edge is its own median here, after growing up to the largest window
    assert!(y.iter().all(|v| v.is_finite()) && y[0] <= 0.1);

    let mut image = Array2::from_shape_fn((9, 9), |(i, j)| 1.0 + (i * 9 + j) as f64 / 100.0);
    let clean = image.clone();
    for (i, j) in [(3, 3), (3, 4), (3, 5), (4, 3), (4, 4), (4, 5), (0, 0)] {
        image[[i, j]] = 50.0;
    }
    let y = median_filter_2d(&image, 3, &config).expect("median");
    for (index, value) in y.indexed_iter() {
        assert!((value - clean[index]).abs() < 0.3, "{index:?}: {value}");
        if image[index] < 50.0 && (1..8).contains(&index.0) && (1..8).contains(&index.1) {
            assert_eq!(*value, clean[index], "{index:?} is not an impulse");
        }
    }
}
