//! Tests of the deconvolution methods

use super::*;
use crate::prediction_error::tests::noise;

fn peaks(n: usize) -> Array1<f64> {
    let mut x = Array1::zeros(n);
    for (place, size) in [(20, 3.0), (35, 1.0), (36, 2.0), (70, 4.0), (n - 15, 2.5)] {
        x[place] = size;
    }
    x
}

/// Not symmetric, so that a wrong direction or origin is seen
fn skew(length: usize) -> Array1<f64> {
    let h = Array1::from_shape_fn(length, |k| {
        let x = k as f64 - (length - 1) as f64 / 2.0;
        (-x * x / 3.0).exp() * (1.0 + 0.15 * x)
    });
    let sum = h.sum();
    h / sum
}

fn same(x: &Array1<f64>, h: &Array1<f64>) -> Array1<f64> {
    Array1::from(convolve::convolve(&x.to_vec(), &h.to_vec(), "same").expect("convolution"))
}

fn distance(a: &Array1<f64>, b: &Array1<f64>) -> f64 {
    (a - b).iter().fold(0.0, |m: f64, d| m.max(d.abs()))
}

fn squares<D: scirs2_core::ndarray::Dimension>(x: &scirs2_core::ndarray::Array<f64, D>) -> f64 {
    x.iter().map(|x| x * x).sum()
}

fn plain(iterations: usize) -> DeconvolutionConfig {
    DeconvolutionConfig {
        max_iterations: iterations,
        convergence_threshold: 0.0,
        positivity_constraint: false,
        ..DeconvolutionConfig::default()
    }
}

#[test]
fn blur_is_the_convolution_and_its_transpose() {
    let image = Array2::from_shape_vec((13, 11), noise(143, 5)).expect("shape");
    let other = Array2::from_shape_vec((13, 11), noise(143, 6)).expect("shape");
    for size in [(3, 4), (1, 5), (2, 1), (13, 11)] {
        let psf = Array2::from_shape_vec(size, noise(size.0 * size.1, 7)).expect("shape");
        for pad in [true, false] {
            let blur = Blur::new(&psf, (13, 11), pad).expect("blur");
            let blurred = blur.apply(&image).expect("apply");
            if pad {
                let expected = convolve::convolve2d(&image, &psf, "same").expect("convolution");
                for (a, b) in blurred.iter().zip(&expected) {
                    assert!((a - b).abs() < 1e-13, "{size:?}");
                }
            }
            let back = blur.adjoint(&other).expect("adjoint");
            assert!(((&blurred * &other).sum() - (&back * &image).sum()).abs() < 1e-12);
        }
    }
}

#[test]
fn filters_return_the_signal_at_its_place() {
    for length in [1, 4, 7, 12] {
        let (x, h) = (peaks(100), skew(length));
        let y = same(&x, &h);
        for pad_signal in [true, false] {
            let config = DeconvolutionConfig {
                pad_signal,
                ..plain(1)
            };
            let wiener = wiener_deconvolution_1d(&y, &h, 1e-14, &config).expect("Wiener");
            assert!(
                distance(&wiener, &x) < 1e-3,
                "{length} {}",
                distance(&wiener, &x)
            );
            let tikhonov =
                tikhonov_deconvolution_1d(&y, &h, Some(1e-16), &config).expect("Tikhonov");
            assert!(distance(&tikhonov, &x) < 1e-3, "{length}");
        }
    }
}

/// The regularized solutions of a periodic signal solve the normal equations with the circulant matrix
#[test]
fn filters_solve_the_normal_equations() {
    let (x, h) = (peaks(100), skew(7));
    let y = same(&x, &h) + Array1::from(noise(100, 3)) * 0.1;
    let config = DeconvolutionConfig {
        pad_signal: false,
        ..plain(1)
    };
    let blur = Blur::new(&row(&h), (1, 100), false).expect("blur");
    let normal = |x: &Array1<f64>| {
        let rest = &y - &from_row(blur.apply(&row(x)).expect("apply"));
        from_row(blur.adjoint(&row(&rest)).expect("adjoint"))
    };
    let wiener = wiener_deconvolution_1d(&y, &h, 0.03, &config).expect("Wiener");
    assert!(distance(&normal(&wiener), &(&wiener * 0.03)) < 1e-13);
    let second = |x: &Array1<f64>| {
        Array1::from_shape_fn(100, |i| x[(i + 99) % 100] - 2.0 * x[i] + x[(i + 1) % 100])
    };
    let tikhonov = tikhonov_deconvolution_1d(&y, &h, Some(0.03), &config).expect("Tikhonov");
    let penalty = second(&second(&tikhonov)) * 0.03;
    assert!(distance(&normal(&tikhonov), &penalty) < 1e-13);
}

#[test]
fn richardson_lucy_finds_the_signal() {
    for length in [4, 7, 12] {
        for pad_signal in [true, false] {
            let config = DeconvolutionConfig {
                pad_signal,
                ..plain(50)
            };
            // The sum of the PSF need not be 1
            let (x, h) = (peaks(100), skew(length) * 2.5);
            let y = same(&x, &h);
            let run =
                |n| richardson_lucy_deconvolution_1d(&y, &h, Some(n), &config).expect("estimate");
            let blurred = &y / 2.5;
            let before = squares(&(&blurred - &x));
            let (few, many) = (squares(&(run(50) - &x)), squares(&(run(20000) - &x)));
            assert!(
                few < 0.6 * before && many < 0.05 * before,
                "{length} {before} {few} {many}"
            );
            // The flux is kept
            assert!((run(50).sum() - x.sum()).abs() < 1e-10);
        }
    }
    // An object at the border, whose image is cut off
    let mut x = Array1::zeros(60);
    x[1] = 2.0;
    let h = skew(7);
    let y = same(&x, &h);
    let found = richardson_lucy_deconvolution_1d(&y, &h, Some(5000), &plain(1)).expect("estimate");
    assert!(distance(&found, &x) < 0.1, "{found}");
}

#[test]
fn clean_finds_isolated_peaks() {
    let (x, h) = (peaks(100), skew(9));
    let y = same(&x, &h);
    let beam = create_gaussian_kernel(5);
    let expected = same(&x, &beam);
    for pad_signal in [true, false] {
        let config = DeconvolutionConfig {
            pad_signal,
            ..plain(5000)
        };
        let found = clean_deconvolution_1d(&y, &h, 0.2, 1e-4, &config).expect("CLEAN");
        for (t, (f, e)) in found.iter().zip(&expected).enumerate() {
            // The two neighbours are not separated exactly
            let limit = if (30..42).contains(&t) { 0.25 } else { 0.01 };
            assert!((f - e).abs() < limit, "{t} {f} {e}");
        }
        // A rectangle has no single brightest place
        let box_psf = Array1::from_elem(6, 1.0 / 6.0);
        let y = same(&x, &box_psf);
        let found = clean_deconvolution_1d(&y, &box_psf, 0.1, 1e-3, &config).expect("CLEAN");
        assert!(squares(&found) < 2.0 * squares(&x));
    }
}

/// Conditions of the maximum: `ln(x / m)` is a multiple of `A^T (y - A x)`, and the deviation is the one of the noise
#[test]
fn maximum_entropy() {
    let (x, h) = (peaks(100) + 0.1, skew(7));
    let sigma = 0.05;
    let y = same(&x, &h) + Array1::from(noise(100, 3)) * (sigma * 12f64.sqrt());
    for pad_signal in [true, false] {
        let config = DeconvolutionConfig {
            pad_signal,
            ..plain(50)
        };
        let found = mem_deconvolution_1d(&y, &h, sigma, &config).expect("MEM");
        assert!(found.iter().all(|x| *x > 0.0));
        let blur = Blur::new(&row(&h), (1, 100), pad_signal).expect("blur");
        let rest = &y - &from_row(blur.apply(&row(&found)).expect("apply"));
        assert!((squares(&rest) / (100.0 * sigma * sigma) - 1.0).abs() < 1e-5);
        let gradient = from_row(blur.adjoint(&row(&rest)).expect("adjoint"));
        let flat = y.sum() / 100.0;
        let logarithm = found.mapv(|x| (x / flat).ln());
        let weight = (&logarithm * &gradient).sum() / squares(&gradient);
        assert!(weight > 0.0);
        assert!(distance(&logarithm, &(&gradient * weight)) < 1e-5 * weight * sigma + 1e-5);
        let before = squares(&(&y - &x));
        assert!(
            squares(&(&found - &x)) < 0.5 * before,
            "{}",
            squares(&(&found - &x)) / before
        );
    }
}

#[test]
fn blind_deconvolution_explains_the_data() {
    let x = peaks(100);
    for h in [
        [0.05, 0.15, 0.2, 0.2, 0.2, 0.15, 0.05],
        [0.1, 0.1, 0.15, 0.3, 0.15, 0.1, 0.1],
        [0.3, 0.1, 0.05, 0.1, 0.05, 0.1, 0.3],
        [0.35, 0.25, 0.15, 0.1, 0.07, 0.05, 0.03],
    ] {
        let h = Array1::from(h.to_vec());
        let y = same(&x, &h);
        for pad_signal in [true, false] {
            let config = DeconvolutionConfig {
                pad_signal,
                ..plain(100)
            };
            let (found, psf) = blind_deconvolution_1d(&y, 7, &config).expect("blind");
            assert!((psf.sum() - 1.0).abs() < 1e-12);
            assert!(distance(&psf, &(&h / h.sum())) < 0.01, "{psf}");
            assert!(distance(&found, &(&x * h.sum())) < 0.1, "{found}");
        }
    }
    let image = Array2::from_shape_fn((24, 20), |(i, j)| match (i, j) {
        (6, 7) => 5.0,
        (15, 12) => 3.0,
        _ => 0.0,
    });
    let h = Array2::from_elem((3, 4), 1.0 / 12.0);
    let y = convolve::convolve2d(&image, &h, "same").expect("convolution");
    let (found, psf) = blind_deconvolution_2d(&y, 3, 4, &plain(100)).expect("blind");
    assert!(squares(&(&psf - &h)) < 1e-3, "{psf}");
    assert!(squares(&(&found - &image)) < 0.1 * squares(&(&y - &image)));
}

fn rectangles() -> (Array2<f64>, Array2<f64>, Array2<f64>) {
    let image = Array2::from_shape_fn((32, 28), |(i, j)| {
        let big = (8..20).contains(&i) && (6..18).contains(&j);
        let small = (14..26).contains(&i) && (12..24).contains(&j);
        0.2 + f64::from(big) + 0.5 * f64::from(small)
    });
    let psf = Array2::from_shape_fn((5, 4), |(i, j)| {
        (-((i as f64 - 2.0).powi(2) + (j as f64 - 1.2).powi(2)) / 3.0).exp()
    });
    let psf = &psf / psf.sum();
    let blurred = convolve::convolve2d(&image, &psf, "same").expect("convolution");
    let disturbance = Array2::from_shape_vec((32, 28), noise(32 * 28, 8)).expect("shape") * 0.1;
    (image, psf, blurred + disturbance)
}

#[test]
fn images_are_found() {
    let (image, psf, y) = rectangles();
    let before = squares(&(&y - &image));
    let exact = convolve::convolve2d(&image, &psf, "same").expect("convolution");
    let found = richardson_lucy_deconvolution_2d(&exact, &psf, Some(300), &plain(1)).expect("RL");
    assert!(squares(&(&found - &image)) < 0.25 * squares(&(&exact - &image)));
    // Away from the border, where the image is cut off
    let mut inner = image.mapv(|x| x - 0.2);
    let blurred = convolve::convolve2d(&inner, &psf, "same").expect("convolution");
    let found = wiener_deconvolution_2d(&blurred, &psf, 1e-10, &plain(1)).expect("Wiener");
    let error = squares(&(&found - &inner));
    // What the regularization alone leaves with transforms of 64 x 32 places (NumPy)
    let expected = 2.71485e-6;
    assert!((error / expected - 1.0).abs() < 1e-4, "{error}");
    inner *= 2.0;
    let color = scirs2_core::ndarray::stack![Axis(2), blurred, &blurred * 2.0];
    let found = wiener_deconvolution_color(&color, &psf, 1e-10, &plain(1)).expect("color");
    // The filter is linear: twice the signal has four times the squared error
    let error = squares(&(&found.index_axis(Axis(2), 1) - &inner));
    assert!((error / (4.0 * expected) - 1.0).abs() < 1e-4, "{error}");
    let found = tv_deconvolution_2d(&y, &psf, 0.01, &DeconvolutionConfig::default()).expect("TV");
    let after = squares(&(&found - &image));
    assert!(after < 0.35 * before, "{after} {before}");
}

/// The minimum is the one of a primal-dual method in NumPy with 200000 steps (Condat, J. Optim. Theory Appl. 158, 460,
/// 2013)
#[test]
fn total_variation_minimum() {
    let (_, psf, y) = rectangles();
    for (pad_signal, minimum) in [(true, TV_MINIMA[0]), (false, TV_MINIMA[1])] {
        let config = DeconvolutionConfig {
            pad_signal,
            ..plain(1000)
        };
        let found = tv_deconvolution_2d(&y, &psf, 0.02, &config).expect("TV");
        let blur = Blur::new(&psf, y.dim(), pad_signal).expect("blur");
        let rest = blur.apply(&found).expect("apply") - &y;
        let (rows, columns) = y.dim();
        let mut variation = 0.0;
        for i in 0..rows {
            for j in 0..columns {
                let next = |k: usize, n: usize| match k + 1 < n {
                    true => k + 1,
                    false if pad_signal => k,
                    false => 0,
                };
                let down = found[[next(i, rows), j]] - found[[i, j]];
                let right = found[[i, next(j, columns)]] - found[[i, j]];
                variation += f64::hypot(down, right);
            }
        }
        let value = 0.5 * squares(&rest) + 0.02 * variation;
        assert!(
            (value / minimum - 1.0).abs() < 5e-5,
            "{pad_signal} {value} {minimum}"
        );
    }
}

const TV_MINIMA: [f64; 2] = [1.7011505581543573, 1.8663125636184528];

#[test]
fn automatic_regularization_is_near_the_best_one() {
    let (x, h) = (
        Array1::from_shape_fn(200, |i| (-((i as f64 - 90.0) / 12.0).powi(2)).exp()),
        skew(9),
    );
    let y = same(&x, &h) + Array1::from(noise(200, 31)) * 0.1;
    let config = DeconvolutionConfig {
        auto_regularization: true,
        ..plain(50)
    };
    // NumPy: for the penalty of the Wiener filter the error is 1.3 to 5.7 times the best one in 12 random cases
    for (method, factor) in [
        (DeconvolutionMethod::Wiener, 6.0),
        (DeconvolutionMethod::Tikhonov, 2.2),
    ] {
        let found = optimal_deconvolution_1d(&y, &h, method, &config).expect("estimate");
        let error = squares(&(&found - &x));
        let best = (-32..8)
            .map(|k| {
                let fixed = DeconvolutionConfig {
                    reg_param: 10f64.powf(f64::from(k) / 4.0),
                    ..plain(50)
                };
                let found = optimal_deconvolution_1d(&y, &h, method, &fixed).expect("estimate");
                squares(&(&found - &x))
            })
            .fold(f64::INFINITY, f64::min);
        assert!(error < factor * best, "{method:?} {error} {best}");
    }
    for method in [
        DeconvolutionMethod::RichardsonLucy,
        DeconvolutionMethod::CLEAN,
        DeconvolutionMethod::MaximumEntropy,
        DeconvolutionMethod::Blind,
    ] {
        let found = optimal_deconvolution_1d(&y, &h, method, &config).expect("estimate");
        assert_eq!(found.len(), 200);
        let center = |x: &Array1<f64>| {
            let places = Array1::from_shape_fn(200, |i| i as f64);
            (x * x * &places).sum() / squares(x)
        };
        assert!(
            (center(&found) - 90.0).abs() < 2.0,
            "{method:?} {}",
            center(&found)
        );
    }
}

#[test]
fn invalid_arguments() {
    let (x, h) = (peaks(100), skew(7));
    let config = DeconvolutionConfig::default();
    assert!(wiener_deconvolution_1d(&h, &x, 0.1, &config).is_err());
    assert!(wiener_deconvolution_1d(&x, &h, -0.1, &config).is_err());
    assert!(richardson_lucy_deconvolution_1d(&x, &(&h * -1.0), None, &config).is_err());
    assert!(mem_deconvolution_1d(&x, &h, 0.0, &config).is_err());
    assert!(blind_deconvolution_1d(&x, 100, &config).is_err());
    assert!(blind_deconvolution_1d(&x, 0, &config).is_err());
    assert!(estimate_regularization_param(&x, &h, 0.0, 1.0, 5).is_err());
}
