//! Without a shape or a length, every family of transforms keeps the shape of its input

use scirs2_core::ndarray::{Array2, Array3, ArrayD, Axis};
use scirs2_core::numeric::Complex64;
use scirs2_fft::memory_efficient::{fft_inplace, fft_streaming, FftMode};
use scirs2_fft::*;
use std::f64::consts::PI;

const SIZES: [(usize, usize); 6] = [(1, 7), (3, 5), (5, 8), (7, 13), (11, 6), (17, 9)];

fn value(i: usize, j: usize) -> Complex64 {
    let t = (3 * i + 7 * j) as f64;
    Complex64::new((1.3 * t).sin() + 0.2, (0.7 * t * t).cos())
}

fn turn(k: usize, n: usize, sign: f64) -> Complex64 {
    Complex64::from_polar(1.0, sign * 2.0 * PI * (k % n) as f64 / n as f64)
}

/// The definition along one axis; `sign` is -1 for the forward transform
fn dft_axis(x: &ArrayD<Complex64>, axis: usize, sign: f64) -> ArrayD<Complex64> {
    let mut y = x.clone();
    for mut lane in y.lanes_mut(Axis(axis)) {
        let old = lane.to_vec();
        let n = old.len();
        for (k, v) in lane.iter_mut().enumerate() {
            let terms = old
                .iter()
                .enumerate()
                .map(|(j, a)| a * turn(j * k, n, sign));
            *v = terms.sum();
        }
    }
    y
}

fn dft(x: &ArrayD<Complex64>, sign: f64) -> ArrayD<Complex64> {
    (0..x.ndim()).fold(x.clone(), |y, axis| dft_axis(&y, axis, sign))
}

fn close(found: ArrayD<Complex64>, expected: &ArrayD<Complex64>, what: &str) {
    assert_eq!(found.shape(), expected.shape(), "shape of {what}");
    let size = expected.iter().fold(0.0_f64, |m, v| m.max(v.norm()));
    for (f, e) in found.iter().zip(expected) {
        assert!((f - e).norm() <= 1e-11 * size, "{what}: {f}, expected {e}");
    }
}

fn image(rows: usize, cols: usize) -> Array2<Complex64> {
    Array2::from_shape_fn((rows, cols), |(i, j)| value(i, j))
}

#[test]
fn two_dimensions() {
    for (rows, cols) in SIZES {
        let x = image(rows, cols);
        let dynamic = x.clone().into_dyn();
        let (forward, count) = (dft(&dynamic, -1.0), (rows * cols) as f64);
        let backward = dft(&dynamic, 1.0) / Complex64::new(count, 0.0);
        let what = |name: &str| format!("{name} of {rows} x {cols}");

        let y = fft2(&x, None, None, None).expect("fft2");
        close(y.into_dyn(), &forward, &what("fft2"));
        let y = ifft2(&x, None, None, None).expect("ifft2");
        close(y.into_dyn(), &backward, &what("ifft2"));
        let y = fft2_parallel(&x, None, None, None, Some(2)).expect("fft2_parallel");
        close(y.into_dyn(), &forward, &what("fft2_parallel"));
        let y = ifft2_parallel(&x, None, None, None, Some(2)).expect("ifft2_parallel");
        close(y.into_dyn(), &backward, &what("ifft2_parallel"));
        let y = fftn(&dynamic, None, None, None, None, None).expect("fftn");
        close(y, &forward, &what("fftn"));
        let y = ifftn(&dynamic, None, None, None, None, None).expect("ifftn");
        close(y, &backward, &what("ifftn"));
        for axis in 0..2 {
            let y = fft_strided_complex(&x, axis).expect("fft_strided_complex");
            let expected = dft_axis(&dynamic, axis, -1.0);
            close(y.into_dyn(), &expected, &what("fft_strided_complex"));
            let y = ifft_strided(&x, axis).expect("ifft_strided");
            let length = dynamic.shape()[axis] as f64;
            let expected = dft_axis(&dynamic, axis, 1.0) / Complex64::new(length, 0.0);
            close(y.into_dyn(), &expected, &what("ifft_strided"));
        }
    }
}

#[test]
fn real_input_in_two_dimensions() {
    for (rows, cols) in SIZES {
        let x = image(rows, cols).mapv(|v| v.re);
        let whole = dft(&x.mapv(|v| Complex64::new(v, 0.0)).into_dyn(), -1.0);
        let half = whole
            .slice_axis(Axis(1), (0..cols / 2 + 1).into())
            .to_owned();
        let what = format!("{rows} x {cols}");
        let y = rfft2(&x.view(), None, None, None).expect("rfft2");
        close(y.into_dyn(), &half, &format!("rfft2 of {what}"));
        let y = rfftn(&x.view().into_dyn(), None, None, None, None, None).expect("rfftn");
        close(y.clone(), &half, &format!("rfftn of {what}"));
        let shape = Some(vec![rows, cols]);
        let back = irfftn(&y.view(), shape, None, None, None, None).expect("irfftn");
        let original = x.mapv(|v| Complex64::new(v, 0.0)).into_dyn();
        let back = back.mapv(|v| Complex64::new(v, 0.0));
        close(back, &original, &format!("irfftn of {what}"));
    }
}

#[test]
fn three_dimensions() {
    let x = Array3::from_shape_fn((3, 5, 7), |(i, j, k)| value(i + 2 * k, j)).into_dyn();
    let y = fftn(&x, None, None, None, None, None).expect("fftn");
    close(y.clone(), &dft(&x, -1.0), "fftn");
    let back = ifftn(&y, None, None, None, None, None).expect("ifftn");
    close(back, &x, "ifftn");
}

#[test]
fn other_one_dimensional_transforms() {
    for n in [1, 3, 5, 6, 7, 12, 13, 45, 63, 101] {
        let x: Vec<_> = (0..n).map(|i| value(i, 2 * i)).collect();
        let wrap = |v: Vec<Complex64>| ArrayD::from_shape_vec(vec![v.len()], v).expect("shape");
        let forward = dft(&wrap(x.clone()), -1.0);
        let backward = dft(&wrap(x.clone()), 1.0) / Complex64::new(n as f64, 0.0);
        let name = |f: &str| format!("{f} of {n}");
        close(
            wrap(fft_simd(&x, None).expect("fft_simd")),
            &forward,
            &name("fft_simd"),
        );
        close(
            wrap(ifft_simd(&x, None).expect("ifft_simd")),
            &backward,
            &name("ifft_simd"),
        );
        close(
            wrap(fft_adaptive(&x, None).expect("fft_adaptive")),
            &forward,
            &name("fft_adaptive"),
        );
        close(
            wrap(ifft_adaptive(&x, None).expect("ifft_adaptive")),
            &backward,
            &name("ifft_adaptive"),
        );
        let (mut a, mut b) = (x.clone(), x.clone());
        fft_inplace(&mut a, &mut b, FftMode::Forward, false).expect("fft_inplace");
        close(wrap(a), &forward, &name("fft_inplace"));
        let y = fft_streaming(&x, None, FftMode::Forward, None).expect("fft_streaming");
        close(wrap(y), &forward, &name("fft_streaming"));

        // ihfft returns the whole sequence, not only its first half
        let real: Vec<f64> = x.iter().map(|v| v.re).collect();
        let whole = dft(
            &wrap(real.iter().map(|v| Complex64::new(*v, 0.0)).collect()),
            1.0,
        );
        let found = ihfft(&real, None, None).expect("ihfft");
        assert_eq!(found.len(), n, "{}", name("ihfft"));
        for (f, e) in found.iter().zip(&whole) {
            assert!((f - e / n as f64).norm() < 1e-12, "{}", name("ihfft"));
        }
        let half = rfft(&real, None).expect("rfft");
        let back = irfft(&half, Some(n)).expect("irfft");
        assert_eq!(back.len(), n);
        for (f, e) in back.iter().zip(&real) {
            assert!((f - e).abs() < 1e-12, "{}", name("irfft"));
        }
    }
}
