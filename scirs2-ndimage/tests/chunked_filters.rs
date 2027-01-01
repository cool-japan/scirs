//! Filters that work in chunks give what the same filters give for the whole array

use scirs2_core::ndarray::{Array2, Axis};
use scirs2_ndimage::chunked::ChunkConfig;
use scirs2_ndimage::chunked_processing::{
    ChunkedImageProcessor, ChunkingConfig, GaussianFilterOperation, OutOfCorePipeline,
    UniformFilterOperation,
};
use scirs2_ndimage::filters::{
    gaussian_filter, gaussian_filter_chunked, median_filter, median_filter_chunked, uniform_filter,
    uniform_filter_chunked, BorderMode,
};

const MODES: [BorderMode; 5] = [
    BorderMode::Reflect,
    BorderMode::Mirror,
    BorderMode::Wrap,
    BorderMode::Nearest,
    BorderMode::Constant,
];

fn image(rows: usize, cols: usize) -> Array2<f64> {
    Array2::from_shape_fn((rows, cols), |(i, j)| {
        ((i * i * 37 + i * j * 11 + j * 29) % 101) as f64
    })
}

fn assert_close(found: &Array2<f64>, expected: &Array2<f64>, what: &str) {
    assert_eq!(found.dim(), expected.dim(), "{what}");
    let error = (found - expected)
        .iter()
        .fold(0.0f64, |m, x| m.max(x.abs()));
    assert!(error < 1e-10, "{what}: {error}");
}

fn chunks_of(elements: usize) -> ChunkingConfig {
    ChunkingConfig {
        max_chunk_bytes: elements * 8,
        ..Default::default()
    }
}

#[test]
fn chunked_filters_equal_the_direct_ones() {
    let a = image(90, 75);
    let config = || {
        Some(ChunkConfig {
            chunk_size_bytes: 1500 * 8,
            ..Default::default()
        })
    };
    for mode in MODES {
        let gaussian = gaussian_filter(&a, 1.5, Some(mode), None).expect("direct");
        let uniform = uniform_filter(&a, &[5, 3], Some(mode), None).expect("direct");
        let median = median_filter(&a, &[5, 3], Some(mode)).expect("direct");

        let found = gaussian_filter_chunked(&a, &[1.5], None, mode, config()).expect("chunked");
        assert_close(&found, &gaussian, &format!("gaussian {mode:?}"));
        let found = uniform_filter_chunked(&a, &[5, 3], mode, config()).expect("chunked");
        assert_close(&found, &uniform, &format!("uniform {mode:?}"));
        let found = median_filter_chunked(&a, &[5, 3], mode, config()).expect("chunked");
        assert_close(&found, &median, &format!("median {mode:?}"));

        let processor = ChunkedImageProcessor::new(chunks_of(1600));
        let found = processor
            .gaussian_filter(&a.view(), 1.5, Some(mode))
            .expect("chunked");
        assert_close(&found, &gaussian, &format!("processor {mode:?}"));
    }
}

/// One sigma for each axis: smoothing with (1.5, 0) leaves the columns independent
#[test]
fn chunked_gaussian_takes_one_sigma_for_each_axis() {
    let a = image(90, 75);
    let found =
        gaussian_filter_chunked(&a, &[1.5, 0.0], None, BorderMode::Reflect, None).expect("chunked");
    for (column, smoothed) in a.axis_iter(Axis(1)).zip(found.axis_iter(Axis(1))) {
        let expected = gaussian_filter(&column.to_owned(), 1.5, Some(BorderMode::Reflect), None)
            .expect("direct");
        let error = (&smoothed - &expected).mapv(f64::abs).sum();
        assert!(error < 1e-10);
    }
    assert!(
        gaussian_filter_chunked(&a, &[1.0, 1.0, 1.0], None, BorderMode::Reflect, None).is_err()
    );
}

/// A radius of 80 samples, more than `max_overlap_pixels`
#[test]
fn wide_kernels_leave_no_seams() {
    let a = image(210, 190);
    let processor = ChunkedImageProcessor::new(chunks_of(100 * 100));
    let found = processor
        .gaussian_filter(&a.view(), 20.0, None)
        .expect("chunked");
    let expected = gaussian_filter(&a, 20.0, None, None).expect("direct");
    assert_close(&found, &expected, "sigma 20");
}

/// The overlap of a pipeline is that of all operations together
#[test]
fn pipelines_on_files_leave_no_seams() {
    let a = image(120, 110);
    let directory = tempfile::tempdir().expect("temporary directory");
    let (input, output) = (directory.path().join("in"), directory.path().join("out"));
    let bytes: Vec<u8> = a.iter().flat_map(|x| x.to_le_bytes()).collect();
    std::fs::write(&input, bytes).expect("input file");
    let pipeline = OutOfCorePipeline::<f64>::new(chunks_of(40 * 40))
        .add_operation(Box::new(GaussianFilterOperation::new(
            2.0,
            BorderMode::Reflect,
        )))
        .add_operation(Box::new(UniformFilterOperation::new(
            7,
            BorderMode::Reflect,
        )));
    pipeline
        .process_file(&input, &output, a.dim())
        .expect("pipeline");
    assert!(pipeline.process_file(&input, &input, a.dim()).is_err());
    let bytes = std::fs::read(&output).expect("output file");
    let values: Vec<f64> = bytes
        .as_chunks::<8>()
        .0
        .iter()
        .map(|b| f64::from_le_bytes(*b))
        .collect();
    let found = Array2::from_shape_vec(a.dim(), values).expect("shape");
    let smoothed = gaussian_filter(&a, 2.0, None, None).expect("direct");
    let expected = uniform_filter(&smoothed, &[7, 7], None, None).expect("direct");
    assert_close(&found, &expected, "pipeline");
}
