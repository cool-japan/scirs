//! Deconvolution: Wiener and Tikhonov filters, Richardson-Lucy, CLEAN, maximum entropy, total variation and
//! blind deconvolution
//!
//! All functions suppose that the observed signal is `convolve(x, psf, "same")`, so that the element
//! `(len - 1) / 2` of the point spread function (PSF) is its origin, in each dimension. The result is an
//! estimate of `x` at the same places. With `config.pad_signal`, the signal `x` is 0 outside of the observed range;
//! without it, `x` is periodic and the observed signal is a circular convolution.

use crate::convolve;
use crate::error::{SignalError, SignalResult};
use scirs2_core::ndarray::{s, Array1, Array2, Array3, Axis};
use scirs2_core::numeric::Complex64;

/// Deconvolution configuration
#[derive(Debug, Clone)]
pub struct DeconvolutionConfig {
    /// Regularization parameter for Wiener and Tikhonov deconvolution
    pub reg_param: f64,
    /// Maximum number of iterations for iterative methods
    pub max_iterations: usize,
    /// Convergence threshold for iterative methods
    pub convergence_threshold: f64,
    /// Whether to apply positivity constraint
    pub positivity_constraint: bool,
    /// Not used: the same convolutions are computed by either method
    pub use_fft: bool,
    /// Whether the signal is 0 outside of the observed range (true) or periodic (false)
    pub pad_signal: bool,
    /// Whether to optimize the regularization parameter automatically
    pub auto_regularization: bool,
    /// Whether to apply Gaussian smoothing before deconvolution
    pub prefilter: bool,
    /// Sigma parameter for Gaussian prefilter
    pub prefilter_sigma: f64,
    /// Not used: `pad_signal` chooses the boundary condition
    pub enforce_boundary: bool,
}

impl Default for DeconvolutionConfig {
    fn default() -> Self {
        Self {
            reg_param: 0.1,
            max_iterations: 50,
            convergence_threshold: 1e-6,
            positivity_constraint: true,
            use_fft: true,
            pad_signal: true,
            auto_regularization: false,
            prefilter: false,
            prefilter_sigma: 0.5,
            enforce_boundary: true,
        }
    }
}

/// Two-dimensional discrete Fourier transform in place, without a factor
fn transform(grid: &mut Array2<Complex64>, inverse: bool) -> SignalResult<()> {
    for axis in [1, 0] {
        if grid.len_of(Axis(axis)) == 1 {
            continue;
        }
        for mut lane in grid.lanes_mut(Axis(axis)) {
            let values = lane.to_vec();
            let result = if inverse {
                scirs2_fft::ifft(&values, None)
            } else {
                scirs2_fft::fft(&values, None)
            }
            .map_err(|e| SignalError::ComputationError(format!("FFT failed: {e}")))?;
            for (old, new) in lane.iter_mut().zip(result) {
                *old = new;
            }
        }
    }
    Ok(())
}

/// Convolution with a PSF, computed with Fourier transforms on a grid without wrap-around or on the periodic one
struct Blur {
    /// Fourier transform of the PSF with its origin at the index 0
    spectrum: Array2<Complex64>,
    /// Shape of the signal
    shape: (usize, usize),
}

impl Blur {
    fn new(psf: &Array2<f64>, shape: (usize, usize), pad: bool) -> SignalResult<Self> {
        let (rows, columns) = psf.dim();
        if rows == 0 || columns == 0 || rows > shape.0 || columns > shape.1 {
            return Err(SignalError::ValueError(format!(
                "A PSF of the shape {:?} does not fit to a signal of the shape {shape:?}",
                psf.dim()
            )));
        }
        let size = |n: usize, m: usize| {
            if pad && m > 1 {
                (n + m - 1).next_power_of_two()
            } else {
                n
            }
        };
        let grid = (size(shape.0, rows), size(shape.1, columns));
        let mut spectrum = Array2::zeros(grid);
        let origin = ((rows - 1) / 2, (columns - 1) / 2);
        for ((i, j), value) in psf.indexed_iter() {
            let place = (
                (i + grid.0 - origin.0) % grid.0,
                (j + grid.1 - origin.1) % grid.1,
            );
            spectrum[place] = Complex64::new(*value, 0.0);
        }
        transform(&mut spectrum, false)?;
        Ok(Self { spectrum, shape })
    }

    /// Fourier transform of the signal, which is continued with zeros
    fn forward(&self, x: &Array2<f64>) -> SignalResult<Array2<Complex64>> {
        let mut grid = Array2::zeros(self.spectrum.dim());
        for (place, value) in x.indexed_iter() {
            grid[place] = Complex64::new(*value, 0.0);
        }
        transform(&mut grid, false)?;
        Ok(grid)
    }

    /// Real part of the signal with a Fourier transform, within the observed range
    fn backward(&self, mut grid: Array2<Complex64>) -> SignalResult<Array2<f64>> {
        transform(&mut grid, true)?;
        let range = s![..self.shape.0, ..self.shape.1];
        Ok(grid.slice(range).mapv(|z| z.re))
    }

    /// `convolve(x, psf, "same")`
    fn apply(&self, x: &Array2<f64>) -> SignalResult<Array2<f64>> {
        self.backward(self.forward(x)? * &self.spectrum)
    }

    /// The transposed operator
    fn adjoint(&self, y: &Array2<f64>) -> SignalResult<Array2<f64>> {
        self.backward(self.forward(y)? * &self.spectrum.mapv(|h| h.conj()))
    }

    /// Estimate with the spectrum `Y H* / (|H|^2 + penalty)` for a penalty that depends on the place in the grid
    fn filter(
        &self,
        y: &Array2<f64>,
        penalty: impl Fn(usize, usize) -> f64,
    ) -> SignalResult<Array2<f64>> {
        let mut grid = self.forward(y)?;
        let largest = self
            .spectrum
            .iter()
            .fold(0.0, |m: f64, h| m.max(h.norm_sqr()));
        for ((i, j), value) in grid.indexed_iter_mut() {
            let h = self.spectrum[[i, j]];
            let denominator = h.norm_sqr() + penalty(i, j);
            *value = if denominator > 1e-24 * largest {
                *value * h.conj() / denominator
            } else {
                Complex64::new(0.0, 0.0)
            };
        }
        self.backward(grid)
    }
}

fn row(x: &Array1<f64>) -> Array2<f64> {
    x.clone().insert_axis(Axis(0))
}

fn from_row(x: Array2<f64>) -> Array1<f64> {
    x.index_axis_move(Axis(0), 0)
}

fn check(signal: &Array2<f64>, psf: &Array2<f64>) -> SignalResult<()> {
    if signal.is_empty() || signal.iter().chain(psf).any(|x| !x.is_finite()) {
        return Err(SignalError::ValueError(
            "The signal must not be empty, and all values must be finite".to_string(),
        ));
    }
    Ok(())
}

/// Regularization parameters and noise levels
fn check_level(name: &str, value: f64) -> SignalResult<()> {
    if value >= 0.0 && value.is_finite() {
        Ok(())
    } else {
        Err(SignalError::ValueError(format!(
            "{name} must not be negative, got {value}"
        )))
    }
}

fn constrained(x: Array2<f64>, config: &DeconvolutionConfig) -> Array2<f64> {
    if config.positivity_constraint {
        x.mapv_into(|x| x.max(0.0))
    } else {
        x
    }
}

/// Apply Wiener deconvolution to a 1D signal
///
/// Wiener deconvolution is a frequency-domain approach that incorporates
/// prior knowledge about the noise level: the spectrum of the result is `Y H* / (|H|^2 + noise_level)`.
///
/// # Arguments
///
/// * `signal` - The observed signal
/// * `psf` - The point spread function (impulse response), with the origin in its middle
/// * `noise_level` - The noise-to-signal power ratio
/// * `config` - Deconvolution configuration
///
/// # Returns
///
/// * The deconvolved signal
pub fn wiener_deconvolution_1d(
    signal: &Array1<f64>,
    psf: &Array1<f64>,
    noise_level: f64,
    config: &DeconvolutionConfig,
) -> SignalResult<Array1<f64>> {
    wiener_deconvolution_2d(&row(signal), &row(psf), noise_level, config).map(from_row)
}

/// Apply Tikhonov regularized deconvolution to a 1D signal
///
/// Tikhonov regularization adds a smoothness constraint to stabilize
/// the deconvolution process: `alpha` times the sum of squares of the second differences.
///
/// # Arguments
///
/// * `signal` - The observed signal
/// * `psf` - The point spread function (impulse response), with the origin in its middle
/// * `alpha` - Regularization parameter (0 for no regularization)
/// * `config` - Deconvolution configuration
///
/// # Returns
///
/// * The deconvolved signal
pub fn tikhonov_deconvolution_1d(
    signal: &Array1<f64>,
    psf: &Array1<f64>,
    alpha: Option<f64>,
    config: &DeconvolutionConfig,
) -> SignalResult<Array1<f64>> {
    let alpha = alpha.unwrap_or(config.reg_param);
    check_level("The regularization parameter", alpha)?;
    let (signal, psf) = (row(signal), row(psf));
    check(&signal, &psf)?;
    let blur = Blur::new(&psf, signal.dim(), config.pad_signal)?;
    let length = blur.spectrum.ncols();
    let filtered = prefiltered(&signal, config);
    let result = blur.filter(&filtered, |_, j| alpha * second_difference(j, length))?;
    Ok(from_row(constrained(result, config)))
}

/// Squared magnitude of the Fourier transform of `1, -2, 1`
fn second_difference(index: usize, length: usize) -> f64 {
    let angle = 2.0 * std::f64::consts::PI * index as f64 / length as f64;
    (2.0 - 2.0 * angle.cos()).powi(2)
}

/// Apply Richardson-Lucy deconvolution to a 1D signal
///
/// Richardson-Lucy deconvolution is an iterative method derived from
/// Bayesian probability theory. It enforces positivity and is well-suited
/// for Poisson noise. Signal and PSF must not be negative; negative values of the signal count as 0.
///
/// # Arguments
///
/// * `signal` - The observed signal
/// * `psf` - The point spread function (impulse response), with the origin in its middle
/// * `iterations` - Number of iterations (or None to use config default)
/// * `config` - Deconvolution configuration
///
/// # Returns
///
/// * The deconvolved signal
pub fn richardson_lucy_deconvolution_1d(
    signal: &Array1<f64>,
    psf: &Array1<f64>,
    iterations: Option<usize>,
    config: &DeconvolutionConfig,
) -> SignalResult<Array1<f64>> {
    richardson_lucy_deconvolution_2d(&row(signal), &row(psf), iterations, config).map(from_row)
}

/// Apply CLEAN deconvolution to a 1D signal
///
/// CLEAN is an iterative deconvolution algorithm commonly used in radio astronomy.
/// It works by successively subtracting the PSF from the brightest components. Here, the brightest component
/// is the one that explains most of the rest (Schwarz, Astron. Astrophys. 65, 345, 1978), so that the rest becomes
/// smaller with each step for every PSF. The components are smoothed with a Gaussian of unit sum, and the rest
/// is added, divided by the sum of the PSF. `config.max_iterations` limits the number of components.
///
/// # Arguments
///
/// * `signal` - The observed signal
/// * `psf` - The point spread function (impulse response), with the origin in its middle
/// * `gain` - Loop gain factor (0 < gain ≤ 1)
/// * `threshold` - Stopping threshold (fraction of peak)
/// * `config` - Deconvolution configuration
///
/// # Returns
///
/// * The deconvolved signal
pub fn clean_deconvolution_1d(
    signal: &Array1<f64>,
    psf: &Array1<f64>,
    gain: f64,
    threshold: f64,
    config: &DeconvolutionConfig,
) -> SignalResult<Array1<f64>> {
    if !(gain > 0.0 && gain <= 1.0) {
        return Err(SignalError::ValueError(
            "Gain must be between 0 and 1".to_string(),
        ));
    }
    if !(threshold > 0.0 && threshold < 1.0) {
        return Err(SignalError::ValueError(
            "Threshold must be between 0 and 1".to_string(),
        ));
    }
    check(&row(signal), &row(psf))?;
    let blur = Blur::new(&row(psf), (1, signal.len()), config.pad_signal)?;
    let (n, length) = (signal.len(), psf.len());
    let origin = (length - 1) / 2;
    // Places and values of the observed PSF around a component
    let around = |place: usize| {
        psf.iter().enumerate().filter_map(move |(k, h)| {
            if config.pad_signal {
                let target = (place + k).checked_sub(origin)?;
                (target < n).then_some((target, *h))
            } else {
                Some(((place + k + n - origin) % n, *h))
            }
        })
    };
    let powers: Vec<f64> = (0..n)
        .map(|place| around(place).map(|(_, h)| h * h).sum())
        .collect();
    let mut model = Array1::<f64>::zeros(n);
    let mut residual = signal.clone();
    let peak = |x: &Array1<f64>| x.iter().fold(0.0, |m: f64, x| m.max(x.abs()));
    let stop = threshold * peak(signal);
    let mut products = from_row(blur.adjoint(&row(&residual))?);
    for _ in 0..config.max_iterations {
        if peak(&residual) <= stop {
            break;
        }
        let explained = |place: usize| {
            let power = powers[place];
            if power > 0.0 {
                products[place].powi(2) / power
            } else {
                0.0
            }
        };
        let Some(place) = (0..n).max_by(|&i, &j| explained(i).total_cmp(&explained(j))) else {
            break;
        };
        if explained(place) <= 0.0 {
            break;
        }
        let size = gain * products[place] / powers[place];
        model[place] += size;
        for (target, h) in around(place) {
            residual[target] -= size * h;
            // Each changed element of the rest changes the products of the places that see it
            for (k, h_other) in psf.iter().enumerate() {
                let source = if config.pad_signal {
                    (target + origin).checked_sub(k).filter(|s| *s < n)
                } else {
                    Some((target + origin + n - k) % n)
                };
                if let Some(source) = source {
                    products[source] -= size * h * h_other;
                }
            }
        }
    }
    let beam = create_gaussian_kernel((length / 2).max(3) | 1);
    let restored = convolve::convolve(&model.to_vec(), &beam.to_vec(), "same")?;
    let total = psf.sum();
    let scale = if total.abs() > 1e-12 * psf.mapv(f64::abs).sum() {
        1.0 / total
    } else {
        0.0
    };
    Ok(Array1::from(restored) + residual * scale)
}

/// Apply Maximum Entropy Method (MEM) deconvolution to a 1D signal
///
/// MEM is a Bayesian approach that selects the most probable solution
/// consistent with the data while maximizing entropy: of all positive `x` whose squared deviations from the data have
/// the sum `n noise_level^2`, the one with the largest entropy `sum(x - m - x ln(x / m))` relative to a constant
/// `m` with the flux of the data (Skilling and Bryan, MNRAS 211, 111, 1984). If no `x` comes so near to the data,
/// the result is close to the best fit.
///
/// # Arguments
///
/// * `signal` - The observed signal
/// * `psf` - The point spread function (impulse response), with the origin in its middle
/// * `noise_level` - Standard deviation of the noise in the signal
/// * `config` - Deconvolution configuration
///
/// # Returns
///
/// * The deconvolved signal
pub fn mem_deconvolution_1d(
    signal: &Array1<f64>,
    psf: &Array1<f64>,
    noise_level: f64,
    config: &DeconvolutionConfig,
) -> SignalResult<Array1<f64>> {
    let (y, psf) = (row(signal), row(psf));
    check(&y, &psf)?;
    if !(noise_level > 0.0 && noise_level.is_finite()) {
        return Err(SignalError::ValueError(
            "The noise level must be positive".to_string(),
        ));
    }
    let blur = Blur::new(&psf, y.dim(), config.pad_signal)?;
    let n = y.len() as f64;
    let flat = y.sum() / (n * psf.sum());
    if !(flat > 0.0 && flat.is_finite()) {
        return Err(SignalError::ValueError(
            "The maximum entropy method needs a signal and a PSF with positive sums".to_string(),
        ));
    }
    let variance = noise_level * noise_level;
    let dot = |a: &Array2<f64>, b: &Array2<f64>| (a * b).sum();
    // For the weight `w` of the data, `x = m exp(A^T q)` with the maximum `q` of the concave function
    // `q y - variance / (2 w) q^2 - sum(x)`; then `q = w (y - A x) / variance`
    let model = |q: &Array2<f64>| -> SignalResult<Array2<f64>> {
        Ok(blur.adjoint(q)?.mapv(|e| flat * e.min(700.0).exp()))
    };
    let solve = |q: &mut Array2<f64>, weight: f64| -> SignalResult<f64> {
        let ridge = variance / weight;
        let value =
            |q: &Array2<f64>, x: &Array2<f64>| dot(q, &y) - 0.5 * ridge * dot(q, q) - x.sum();
        let mut x = model(q)?;
        let mut current = value(q, &x);
        for _ in 0..config.max_iterations.max(1) {
            let gradient = &y - &blur.apply(&x)? - &(&*q * ridge);
            let norm = dot(&gradient, &gradient).sqrt();
            if norm <= 1e-10 * dot(&y, &y).sqrt() {
                break;
            }
            // Newton step by conjugate gradients
            let mut step = Array2::<f64>::zeros(y.dim());
            let mut rest = gradient.clone();
            let mut direction = rest.clone();
            let mut power = norm * norm;
            for _ in 0..500 {
                let image = blur.apply(&(&x * &blur.adjoint(&direction)?))? + &(&direction * ridge);
                let length = power / dot(&direction, &image);
                step.scaled_add(length, &direction);
                rest.scaled_add(-length, &image);
                let next = dot(&rest, &rest);
                if next.sqrt() <= 1e-3 * norm * norm.min(1.0) {
                    break;
                }
                direction = &rest + &(direction * (next / power));
                power = next;
            }
            let slope = dot(&gradient, &step);
            let mut length = 1.0;
            loop {
                let trial = &*q + &(&step * length);
                let x_trial = model(&trial)?;
                let next = value(&trial, &x_trial);
                if next >= current + 1e-4 * length * slope || length < 1e-12 {
                    (*q, x, current) = (trial, x_trial, next);
                    break;
                }
                length *= 0.5;
            }
            if length < 1e-12 {
                break;
            }
        }
        let rest = &y - &blur.apply(&x)?;
        Ok(dot(&rest, &rest) / variance)
    };
    let mut q = Array2::<f64>::zeros(y.dim());
    let rest = &y - &blur.apply(&model(&q)?)?;
    if dot(&rest, &rest) / variance > n {
        // The deviation decreases with the weight
        let mut low = 1e-6 * variance / (flat * y.iter().fold(0.0, |m: f64, y| m.max(y.abs())));
        let mut high = low;
        for _ in 0..40 {
            high *= 10.0;
            if solve(&mut q, high)? <= n {
                break;
            }
            low = high;
        }
        if high > low {
            for _ in 0..60 {
                let middle = (low * high).sqrt();
                let deviation = solve(&mut q, middle)?;
                if deviation > n {
                    low = middle;
                } else {
                    high = middle;
                }
                if (deviation / n - 1.0).abs() < 1e-6 {
                    break;
                }
            }
        }
    }
    Ok(from_row(model(&q)?))
}

/// Apply blind deconvolution to a 1D signal
///
/// Blind deconvolution attempts to recover both the original signal and the PSF
/// from the observed signal. Steps of the Richardson-Lucy method for the signal and for the PSF alternate (Fish et
/// al., J. Opt. Soc. Am. A 12, 58, 1995). They start with a constant PSF and many steps for the signal: a
/// narrow PSF at the start would stay narrow, and leave the blur in the signal. Signal and PSF are not determined by the
/// data alone. Signals of isolated peaks are found, smooth ones are not: then the result only explains the
/// data. The PSF has the sum 1.
///
/// # Arguments
///
/// * `signal` - The observed signal
/// * `psf_size` - Estimated size of the PSF
/// * `config` - Deconvolution configuration
///
/// # Returns
///
/// * A tuple containing (deconvolved_signal, estimated_psf)
pub fn blind_deconvolution_1d(
    signal: &Array1<f64>,
    psf_size: usize,
    config: &DeconvolutionConfig,
) -> SignalResult<(Array1<f64>, Array1<f64>)> {
    let (x, psf) = blind_deconvolution(&row(signal), (1, psf_size), config)?;
    Ok((from_row(x), from_row(psf)))
}

/// Apply Wiener deconvolution to a 2D image
///
/// # Arguments
///
/// * `image` - The observed image
/// * `psf` - The point spread function, with the origin in its middle
/// * `noise_level` - The noise-to-signal power ratio
/// * `config` - Deconvolution configuration
///
/// # Returns
///
/// * The deconvolved image
pub fn wiener_deconvolution_2d(
    image: &Array2<f64>,
    psf: &Array2<f64>,
    noise_level: f64,
    config: &DeconvolutionConfig,
) -> SignalResult<Array2<f64>> {
    check_level("The noise level", noise_level)?;
    check(image, psf)?;
    let blur = Blur::new(psf, image.dim(), config.pad_signal)?;
    let result = blur.filter(&prefiltered(image, config), |_, _| noise_level)?;
    Ok(constrained(result, config))
}

/// Divides by the values, with 0 for a denominator that is 0 but for rounding errors
fn ratio(numerator: &Array2<f64>, denominator: &Array2<f64>) -> Array2<f64> {
    let largest = denominator.iter().fold(0.0, |m: f64, d| m.max(*d));
    let mut result = numerator.clone();
    result.zip_mut_with(denominator, |n, d| {
        *n = if *d > 1e-13 * largest {
            (*n / d).max(0.0)
        } else {
            0.0
        };
    });
    result
}

fn relative_change(new: &Array2<f64>, old: &Array2<f64>) -> f64 {
    let size = old.iter().map(|x| x.abs()).sum::<f64>();
    (new - old).iter().map(|x| x.abs()).sum::<f64>() / size.max(f64::MIN_POSITIVE)
}

fn check_positive_psf(psf: &Array2<f64>) -> SignalResult<()> {
    if psf.iter().any(|h| *h < 0.0) || psf.sum() <= 0.0 {
        return Err(SignalError::ValueError(
            "The Richardson-Lucy method needs a PSF without negative values and with a positive sum".to_string(),
        ));
    }
    Ok(())
}

/// Apply Richardson-Lucy deconvolution to a 2D image
///
/// Signal and PSF must not be negative; negative values of the image count as 0.
///
/// # Arguments
///
/// * `image` - The observed image
/// * `psf` - The point spread function, with the origin in its middle
/// * `iterations` - Number of iterations (or None to use config default)
/// * `config` - Deconvolution configuration
///
/// # Returns
///
/// * The deconvolved image
pub fn richardson_lucy_deconvolution_2d(
    image: &Array2<f64>,
    psf: &Array2<f64>,
    iterations: Option<usize>,
    config: &DeconvolutionConfig,
) -> SignalResult<Array2<f64>> {
    check(image, psf)?;
    check_positive_psf(psf)?;
    let y = image.mapv(|y| y.max(0.0));
    let blur = Blur::new(psf, y.dim(), config.pad_signal)?;
    let mut x = Array2::from_elem(y.dim(), y.sum() / (y.len() as f64 * psf.sum()));
    // Part of the PSF within the observed range
    let seen = blur.adjoint(&Array2::ones(y.dim()))?;
    for _ in 0..iterations.unwrap_or(config.max_iterations) {
        let next = richardson_lucy_step(&blur, &y, &x, &seen)?;
        let change = relative_change(&next, &x);
        x = next;
        if change < config.convergence_threshold {
            break;
        }
    }
    Ok(x)
}

/// `x A^T(y / A x) / A^T 1`, which increases the likelihood of Poisson data (Shepp and Vardi, 1982)
fn richardson_lucy_step(
    blur: &Blur,
    y: &Array2<f64>,
    x: &Array2<f64>,
    seen: &Array2<f64>,
) -> SignalResult<Array2<f64>> {
    let correction = blur.adjoint(&ratio(y, &blur.apply(x)?))?;
    Ok(x * &ratio(&correction, seen))
}

/// Apply Total Variation (TV) deconvolution to a 2D image
///
/// The result minimizes `sum((A x - y)^2) / 2 + reg_param TV(x)` with the isotropic total variation, for
/// `x >= 0` with `config.positivity_constraint`, by the alternating direction method of multipliers
/// (Afonso, Bioucas-Dias and Figueiredo, IEEE Trans. Image Process. 20, 681, 2011).
///
/// # Arguments
///
/// * `image` - The observed image
/// * `psf` - The point spread function, with the origin in its middle
/// * `reg_param` - Regularization parameter for TV
/// * `config` - Deconvolution configuration
///
/// # Returns
///
/// * The deconvolved image
pub fn tv_deconvolution_2d(
    image: &Array2<f64>,
    psf: &Array2<f64>,
    reg_param: f64,
    config: &DeconvolutionConfig,
) -> SignalResult<Array2<f64>> {
    check_level("The regularization parameter", reg_param)?;
    check(image, psf)?;
    let shape = image.dim();
    let inner = Blur::new(psf, shape, config.pad_signal)?;
    let grid = inner.spectrum.dim();
    // The whole grid takes part, so that the quadratic problem is solved by Fourier transforms
    let blur = Blur {
        spectrum: inner.spectrum,
        shape: grid,
    };
    let inside = |i: usize, j: usize| i < shape.0 && j < shape.1;
    let largest = image.iter().fold(0.0, |m: f64, y| m.max(y.abs()));
    if largest == 0.0 {
        return Ok(Array2::zeros(shape));
    }
    let gain = blur
        .spectrum
        .iter()
        .fold(0.0, |m: f64, h| m.max(h.norm_sqr()));
    // Penalties of the constraints: blurred signal, differences, signal
    let data = 1.0;
    let differences = (10.0 * reg_param / largest).clamp(1e-3 * gain, 10.0 * gain);
    let signal = differences;
    let angle = |k: usize, n: usize| (2.0 * std::f64::consts::PI * k as f64 / n as f64).cos();
    let inverse = Array2::from_shape_fn(grid, |(i, j)| {
        let laplacian = 4.0 - 2.0 * angle(i, grid.0) - 2.0 * angle(j, grid.1);
        1.0 / (data * blur.spectrum[[i, j]].norm_sqr() + differences * laplacian + signal)
    });
    let next_row = |i: usize| (i + 1) % grid.0;
    let next_column = |j: usize| (j + 1) % grid.1;
    let down =
        |x: &Array2<f64>| Array2::from_shape_fn(grid, |(i, j)| x[[next_row(i), j]] - x[[i, j]]);
    let right =
        |x: &Array2<f64>| Array2::from_shape_fn(grid, |(i, j)| x[[i, next_column(j)]] - x[[i, j]]);
    let transposed = |p: &Array2<f64>, q: &Array2<f64>| {
        Array2::from_shape_fn(grid, |(i, j)| {
            let (up, left) = ((i + grid.0 - 1) % grid.0, (j + grid.1 - 1) % grid.1);
            p[[up, j]] - p[[i, j]] + q[[i, left]] - q[[i, j]]
        })
    };
    let zeros = || Array2::<f64>::zeros(grid);
    let start = Array2::from_shape_fn(
        grid,
        |(i, j)| if inside(i, j) { image[[i, j]] } else { 0.0 },
    );
    let scale = 1.0 / psf.sum();
    let mut z = if scale.is_finite() {
        start.mapv(|y| y * scale)
    } else {
        zeros()
    };
    let mut a = blur.apply(&z)?;
    let (mut p, mut q) = (down(&z), right(&z));
    let (mut za, mut zz, mut zp, mut zq) = (zeros(), zeros(), zeros(), zeros());
    let periodic = (
        !config.pad_signal || psf.nrows() == 1,
        !config.pad_signal || psf.ncols() == 1,
    );
    for _ in 0..config.max_iterations {
        let previous = z.clone();
        let right_side = blur.adjoint(&(&a - &za))? * data
            + transposed(&(&p - &zp), &(&q - &zq)) * differences
            + (&z - &zz) * signal;
        let mut spectrum = blur.forward(&right_side)?;
        spectrum.zip_mut_with(&inverse, |s, i| *s *= *i);
        let x = blur.backward(spectrum)?;

        let (blurred, x_down, x_right) = (blur.apply(&x)?, down(&x), right(&x));
        for i in 0..grid.0 {
            for j in 0..grid.1 {
                let at = [i, j];
                let value = blurred[at] + za[at];
                a[at] = if inside(i, j) {
                    (image[at] + data * value) / (1.0 + data)
                } else {
                    value
                };
                za[at] = value - a[at];

                let value = x[at] + zz[at];
                z[at] = match inside(i, j) {
                    true if config.positivity_constraint => value.max(0.0),
                    true => value,
                    false => 0.0,
                };
                zz[at] = value - z[at];

                // Differences at the border of the image are free, unless the image is periodic
                let value = (x_down[at] + zp[at], x_right[at] + zq[at]);
                let has_down =
                    inside(i, j) && (i + 1 < shape.0 || (periodic.0 && grid.0 == shape.0));
                let has_right =
                    inside(i, j) && (j + 1 < shape.1 || (periodic.1 && grid.1 == shape.1));
                let size = (if has_down { value.0.powi(2) } else { 0.0 }
                    + if has_right { value.1.powi(2) } else { 0.0 })
                .sqrt();
                let limit = reg_param / differences;
                let factor = if size > limit {
                    1.0 - limit / size
                } else {
                    0.0
                };
                p[at] = if has_down { factor * value.0 } else { value.0 };
                q[at] = if has_right { factor * value.1 } else { value.1 };
                zp[at] = value.0 - p[at];
                zq[at] = value.1 - q[at];
            }
        }
        // The constraints hold at the end, but not after the first step, which does not move the start
        let violation = relative_change(&blurred, &a).max(relative_change(&x, &z));
        if relative_change(&z, &previous).max(violation) < config.convergence_threshold {
            break;
        }
    }
    Ok(z.slice(s![..shape.0, ..shape.1]).to_owned())
}

/// Apply blind deconvolution to a 2D image
///
/// See [`blind_deconvolution_1d`] for the method.
///
/// # Arguments
///
/// * `image` - The observed image
/// * `psf_size_h` - Estimated height of the PSF
/// * `psf_size_w` - Estimated width of the PSF
/// * `config` - Deconvolution configuration
///
/// # Returns
///
/// * A tuple containing (deconvolved_image, estimated_psf)
pub fn blind_deconvolution_2d(
    image: &Array2<f64>,
    psf_size_h: usize,
    psf_size_w: usize,
    config: &DeconvolutionConfig,
) -> SignalResult<(Array2<f64>, Array2<f64>)> {
    blind_deconvolution(image, (psf_size_h, psf_size_w), config)
}

fn blind_deconvolution(
    image: &Array2<f64>,
    size: (usize, usize),
    config: &DeconvolutionConfig,
) -> SignalResult<(Array2<f64>, Array2<f64>)> {
    let shape = image.dim();
    if size.0 == 0 || size.1 == 0 || size.0 > shape.0 || size.1 > shape.1 || size == shape {
        return Err(SignalError::ValueError(
            "PSF dimensions must be smaller than image dimensions".to_string(),
        ));
    }
    let mut psf = Array2::from_elem(size, 1.0 / (size.0 * size.1) as f64);
    check(image, &psf)?;
    let y = image.mapv(|y| y.max(0.0));
    let mut x = Array2::from_elem(shape, y.sum() / y.len() as f64);
    let origin = [(size.0 - 1) / 2, (size.1 - 1) / 2];
    let ones = Array2::ones(shape);
    for iteration in 0..config.max_iterations {
        let (old_x, old_psf) = (x.clone(), psf.clone());
        let blur = Blur::new(&psf, shape, config.pad_signal)?;
        let seen = blur.adjoint(&ones)?;
        for _ in 0..if iteration == 0 { 200 } else { 5 } {
            x = richardson_lucy_step(&blur, &y, &x, &seen)?;
        }
        // Correlation with the signal, for the places of the PSF
        let correlate = |z: &Array2<f64>| {
            Array2::from_shape_fn(size, |(k, l)| {
                let source = |i: usize, k: usize, origin: usize, n: usize| {
                    if config.pad_signal {
                        (i + origin).checked_sub(k).filter(|s| *s < n)
                    } else {
                        Some((i + origin + n - k) % n)
                    }
                };
                let mut sum = 0.0;
                for i in 0..shape.0 {
                    let Some(row) = source(i, k, origin[0], shape.0) else {
                        continue;
                    };
                    for j in 0..shape.1 {
                        if let Some(column) = source(j, l, origin[1], shape.1) {
                            sum += z[[i, j]] * x[[row, column]];
                        }
                    }
                }
                sum
            })
        };
        let seen = correlate(&ones);
        for _ in 0..5 {
            let predicted = Blur::new(&psf, shape, config.pad_signal)?.apply(&x)?;
            psf = &psf * &ratio(&correlate(&ratio(&y, &predicted)), &seen);
        }
        let total = psf.sum();
        if !(total > 0.0) {
            return Err(SignalError::ComputationError(
                "The estimate of the PSF is 0".to_string(),
            ));
        }
        psf /= total;
        x *= total;
        if relative_change(&x, &old_x).max(relative_change(&psf, &old_psf))
            < config.convergence_threshold
        {
            break;
        }
    }
    Ok((x, psf))
}

/// Gaussian kernel with the sum 1 and the standard deviation `size / 6`
fn create_gaussian_kernel(size: usize) -> Array1<f64> {
    from_row(create_gaussian_kernel_2d(1, size))
}

fn create_gaussian_kernel_2d(height: usize, width: usize) -> Array2<f64> {
    let profile = |i: usize, size: usize| {
        let x = i as f64 - (size - 1) as f64 / 2.0;
        (-18.0 * (x / size as f64).powi(2)).exp()
    };
    let kernel = Array2::from_shape_fn((height, width), |(i, j)| {
        profile(i, height) * profile(j, width)
    });
    let sum = kernel.sum();
    kernel / sum
}

/// The signal after the Gaussian filter of the configuration, if it is used
fn prefiltered(signal: &Array2<f64>, config: &DeconvolutionConfig) -> Array2<f64> {
    if !config.prefilter || !(config.prefilter_sigma > 0.0) {
        return signal.clone();
    }
    let sigma = config.prefilter_sigma;
    let mut result = signal.clone();
    let radius = (4.0 * sigma).ceil() as isize;
    for axis in [0, 1] {
        let n = result.len_of(Axis(axis)) as isize;
        if n == 1 {
            continue;
        }
        let weights: Vec<f64> = (-radius..=radius)
            .map(|k| (-0.5 * (k as f64 / sigma).powi(2)).exp())
            .collect();
        let total: f64 = weights.iter().sum();
        for mut lane in result.lanes_mut(Axis(axis)) {
            let old = lane.to_vec();
            for (i, value) in lane.iter_mut().enumerate() {
                let sum = |(k, w): (isize, &f64)| {
                    let place = i as isize + k - radius;
                    match config.pad_signal {
                        true if place < 0 || place >= n => 0.0,
                        true => w * old[place as usize],
                        false => w * old[place.rem_euclid(n) as usize],
                    }
                };
                *value = (0..).zip(&weights).map(sum).sum::<f64>() / total;
            }
        }
    }
    result
}

/// Each channel of a color image by itself
fn by_channel(
    image: &Array3<f64>,
    method: impl Fn(&Array2<f64>) -> SignalResult<Array2<f64>>,
) -> SignalResult<Array3<f64>> {
    let mut result = Array3::zeros(image.dim());
    for (channel, mut target) in image.axis_iter(Axis(2)).zip(result.axis_iter_mut(Axis(2))) {
        target.assign(&method(&channel.to_owned())?);
    }
    Ok(result)
}

/// Apply Wiener deconvolution to a color image
///
/// # Arguments
///
/// * `image` - The observed color image (height x width x channels)
/// * `psf` - The point spread function, with the origin in its middle
/// * `noise_level` - The noise-to-signal power ratio
/// * `config` - Deconvolution configuration
///
/// # Returns
///
/// * The deconvolved color image
pub fn wiener_deconvolution_color(
    image: &Array3<f64>,
    psf: &Array2<f64>,
    noise_level: f64,
    config: &DeconvolutionConfig,
) -> SignalResult<Array3<f64>> {
    by_channel(image, |channel| {
        wiener_deconvolution_2d(channel, psf, noise_level, config)
    })
}

/// Apply Richardson-Lucy deconvolution to a color image
///
/// # Arguments
///
/// * `image` - The observed color image (height x width x channels)
/// * `psf` - The point spread function, with the origin in its middle
/// * `iterations` - Number of iterations (or None to use config default)
/// * `config` - Deconvolution configuration
///
/// # Returns
///
/// * The deconvolved color image
pub fn richardson_lucy_deconvolution_color(
    image: &Array3<f64>,
    psf: &Array2<f64>,
    iterations: Option<usize>,
    config: &DeconvolutionConfig,
) -> SignalResult<Array3<f64>> {
    by_channel(image, |channel| {
        richardson_lucy_deconvolution_2d(channel, psf, iterations, config)
    })
}

/// Estimate the regularization parameter of the Wiener filter by generalized cross-validation (GCV)
///
/// This is the value of `noise_level` for [`wiener_deconvolution_1d`] with `pad_signal`.
///
/// # Arguments
///
/// * `signal` - The observed signal
/// * `psf` - The point spread function (impulse response)
/// * `min_param` - Minimum regularization parameter to consider
/// * `max_param` - Maximum regularization parameter to consider
/// * `num_values` - Number of parameter values to try
///
/// # Returns
///
/// * The optimal regularization parameter
pub fn estimate_regularization_param(
    signal: &Array1<f64>,
    psf: &Array1<f64>,
    min_param: f64,
    max_param: f64,
    num_values: usize,
) -> SignalResult<f64> {
    cross_validated(
        signal,
        psf,
        (min_param, max_param),
        num_values,
        true,
        |_, _| 1.0,
    )
}

/// Minimum of `|y - A x|^2 / (1 - mean(f))^2` with `f = |H|^2 / (|H|^2 + parameter * penalty)`
fn cross_validated(
    signal: &Array1<f64>,
    psf: &Array1<f64>,
    (low, high): (f64, f64),
    count: usize,
    pad: bool,
    penalty: impl Fn(usize, usize) -> f64,
) -> SignalResult<f64> {
    if !(low > 0.0 && high >= low && high.is_finite()) || count == 0 {
        return Err(SignalError::ValueError(
            "The parameters must be positive, and at least one is needed".to_string(),
        ));
    }
    let (signal, psf) = (row(signal), row(psf));
    check(&signal, &psf)?;
    let blur = Blur::new(&psf, signal.dim(), pad)?;
    let spectrum = blur.forward(&signal)?;
    let n = spectrum.len();
    let score = |parameter: f64| {
        let (mut rest, mut free) = (0.0, 0.0);
        for (j, (y, h)) in spectrum.iter().zip(&blur.spectrum).enumerate() {
            let added = parameter * penalty(j, n);
            let total = h.norm_sqr() + added;
            let removed = if total > 0.0 { added / total } else { 1.0 };
            rest += y.norm_sqr() * removed * removed;
            free += removed;
        }
        rest / (free * free)
    };
    let step = (high / low).ln() / (count.max(2) - 1) as f64;
    let values = (0..count).map(|i| low * (i as f64 * step).exp());
    let best = values
        .map(|v| (score(v), v))
        .min_by(|a, b| a.0.total_cmp(&b.0));
    Ok(best.map_or(low, |best| best.1))
}

/// Automatic deconvolution with the selected method
///
/// With `config.auto_regularization`, the regularization parameter minimizes the generalized cross-validation of
/// the filter; otherwise it is `config.reg_param`. For the maximum entropy method, its square root times the
/// root mean square of the signal is the standard deviation of the noise.
///
/// # Arguments
///
/// * `signal` - The observed signal
/// * `psf` - The point spread function (impulse response), with the origin in its middle
/// * `method` - Deconvolution method to use
/// * `config` - Deconvolution configuration
///
/// # Returns
///
/// * The deconvolved signal
pub fn optimal_deconvolution_1d(
    signal: &Array1<f64>,
    psf: &Array1<f64>,
    method: DeconvolutionMethod,
    config: &DeconvolutionConfig,
) -> SignalResult<Array1<f64>> {
    let parameter = || match (config.auto_regularization, method) {
        (false, _) => Ok(config.reg_param),
        (true, DeconvolutionMethod::Tikhonov) => cross_validated(
            signal,
            psf,
            (1e-8, 1e2),
            41,
            config.pad_signal,
            second_difference,
        ),
        (true, _) => cross_validated(signal, psf, (1e-8, 1e2), 41, config.pad_signal, |_, _| 1.0),
    };
    match method {
        DeconvolutionMethod::Wiener => wiener_deconvolution_1d(signal, psf, parameter()?, config),
        DeconvolutionMethod::Tikhonov => {
            tikhonov_deconvolution_1d(signal, psf, Some(parameter()?), config)
        }
        DeconvolutionMethod::RichardsonLucy => {
            richardson_lucy_deconvolution_1d(signal, psf, None, config)
        }
        DeconvolutionMethod::CLEAN => clean_deconvolution_1d(signal, psf, 0.1, 0.01, config),
        DeconvolutionMethod::MaximumEntropy => {
            let power = signal.iter().map(|y| y * y).sum::<f64>() / signal.len().max(1) as f64;
            mem_deconvolution_1d(signal, psf, (parameter()? * power).sqrt(), config)
        }
        DeconvolutionMethod::Blind => {
            let (deconvolved, _) = blind_deconvolution_1d(signal, psf.len(), config)?;
            Ok(deconvolved)
        }
    }
}

/// Deconvolution method enum
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum DeconvolutionMethod {
    /// Wiener deconvolution
    Wiener,
    /// Tikhonov regularization
    Tikhonov,
    /// Richardson-Lucy algorithm
    RichardsonLucy,
    /// CLEAN algorithm
    CLEAN,
    /// Maximum Entropy Method
    MaximumEntropy,
    /// Blind deconvolution
    Blind,
}

#[cfg(test)]
#[path = "deconvolution_tests.rs"]
mod tests;
