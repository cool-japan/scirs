// Dual-Tree Complex Wavelet Transform (DTCWT)
//
// The Dual-Tree Complex Wavelet Transform provides:
// - Shift invariance (unlike standard DWT)
// - Directional selectivity for 2D signals
// - Perfect reconstruction
// - Complex coefficients with magnitude and phase information
// - 2x redundancy for signals and 4x redundancy for images

use crate::dwt::{
    analyse, extend_signal, orthogonal, synthesise, Wavelet, WaveletFilters, HALF_SAMPLE_PAIR,
};
use crate::error::{SignalError, SignalResult};
use scirs2_core::ndarray::{s, Array1, Array2, Array3};
use scirs2_core::numeric::Complex64;

#[allow(unused_imports)]
/// Configuration for Dual-Tree Complex Wavelet Transform
#[derive(Debug, Clone)]
pub struct DtcwtConfig {
    /// Number of decomposition levels
    pub num_levels: usize,
    /// Filter set to use (Kingsbury Q-shift filters)
    pub filter_set: FilterSet,
    /// Boundary extension mode
    pub boundary_mode: BoundaryMode,
    /// Enable perfect reconstruction checking
    pub check_perfect_reconstruction: bool,
}

impl Default for DtcwtConfig {
    fn default() -> Self {
        Self {
            num_levels: 4,
            filter_set: FilterSet::Kingsbury,
            boundary_mode: BoundaryMode::Symmetric,
            check_perfect_reconstruction: false,
        }
    }
}

/// Filter sets for DTCWT
#[derive(Debug, Clone, Copy)]
pub enum FilterSet {
    /// Orthogonal filters of length 10 at all levels. From the second level on, the delays of the two
    /// trees differ by half a sample, as those of Kingsbury's Q-shift filters (default)
    Kingsbury,
    /// LeGall 5/3 filters at the first level, those of `Kingsbury` at the others
    LeGall,
    /// Daubechies 9/7 filters at the first level, those of `Kingsbury` at the others
    Daubechies97,
    /// Custom filters (user-provided)
    Custom,
}

/// Boundary extension modes
#[derive(Debug, Clone, Copy)]
pub enum BoundaryMode {
    /// Symmetric extension
    Symmetric,
    /// Periodic extension
    Periodic,
    /// Zero padding
    Zero,
}

/// Dual-Tree Complex Wavelet Transform filters
#[derive(Debug, Clone)]
pub struct DtcwtFilters {
    /// Tree A analysis lowpass filter
    pub h0a: Array1<f64>,
    /// Tree A analysis highpass filter
    pub h1a: Array1<f64>,
    /// Tree B analysis lowpass filter
    pub h0b: Array1<f64>,
    /// Tree B analysis highpass filter
    pub h1b: Array1<f64>,
    /// Tree A synthesis lowpass filter
    pub g0a: Array1<f64>,
    /// Tree A synthesis highpass filter
    pub g1a: Array1<f64>,
    /// Tree B synthesis lowpass filter
    pub g0b: Array1<f64>,
    /// Tree B synthesis highpass filter
    pub g1b: Array1<f64>,
}

/// Result of 1D Dual-Tree Complex Wavelet Transform
#[derive(Debug, Clone)]
pub struct Dtcwt1dResult {
    /// Complex wavelet coefficients at each level (level, coefficients)
    pub coefficients: Vec<Array1<Complex64>>,
    /// Lowpass residual (approximation coefficients)
    pub lowpass: Array1<Complex64>,
    /// Transform levels
    pub levels: usize,
}

/// Result of 2D Dual-Tree Complex Wavelet Transform
#[derive(Debug, Clone)]
pub struct Dtcwt2dResult {
    /// Complex wavelet coefficients at each level and orientation
    /// (level, orientation, coefficients)
    pub coefficients: Vec<Array3<Complex64>>,
    /// Lowpass residual (approximation coefficients)
    pub lowpass: Array2<Complex64>,
    /// Transform levels
    pub levels: usize,
    /// Number of orientations (typically 6 for 2D)
    pub orientations: usize,
}

/// Dual-Tree Complex Wavelet Transform processor
pub struct DtcwtProcessor {
    config: DtcwtConfig,
    /// Filters of the trees A and B at the first level
    first: [WaveletFilters; 2],
    /// Filters of the trees A and B at the other levels
    later: [WaveletFilters; 2],
}

impl DtcwtProcessor {
    /// Create a new DTCWT processor
    pub fn new(config: DtcwtConfig) -> SignalResult<Self> {
        let later = HALF_SAMPLE_PAIR.map(|low| orthogonal(low, "half-sample pair", 3));
        let first = match config.filter_set {
            FilterSet::Kingsbury => later[0].clone(),
            FilterSet::LeGall => Wavelet::BiorNrNd { nr: 2, nd: 2 }.filters()?,
            FilterSet::Daubechies97 => Wavelet::BiorNrNd { nr: 4, nd: 4 }.filters()?,
            FilterSet::Custom => {
                return Err(SignalError::ValueError(
                    "Custom filter sets require user-provided coefficients".to_string(),
                ))
            }
        };
        // At the first level, tree B takes the samples that tree A leaves out
        let first = [delayed(&first, 0), delayed(&first, 1)];
        Ok(Self {
            config,
            first,
            later,
        })
    }

    /// Forward 1D Dual-Tree Complex Wavelet Transform
    ///
    /// # Arguments
    ///
    /// * `signal` - Input signal
    ///
    /// # Returns
    ///
    /// * Complex wavelet coefficients and lowpass residual
    pub fn dtcwt_1d_forward(&self, signal: &Array1<f64>) -> SignalResult<Dtcwt1dResult> {
        let n = signal.len();
        if n < 8 {
            return Err(SignalError::ValueError(
                "Signal length must be at least 8".to_string(),
            ));
        }

        let mut trees = [signal.to_vec(), signal.to_vec()];
        let mut coefficients = Vec::new();

        for level in 0..self.config.num_levels {
            let filters = self.filters(level);
            let (low_a, high_a) = self.analysis(&trees[0], &filters[0])?;
            let (low_b, high_b) = self.analysis(&trees[1], &filters[1])?;
            coefficients.push(complex(&high_a, &high_b));
            trees = [low_a, low_b];

            // Check if we have enough samples for next level
            if trees[0].len() < 4 {
                break;
            }
        }

        Ok(Dtcwt1dResult {
            levels: coefficients.len(),
            coefficients,
            lowpass: complex(&trees[0], &trees[1]),
        })
    }

    /// Inverse 1D Dual-Tree Complex Wavelet Transform
    ///
    /// # Arguments
    ///
    /// * `dtcwtresult` - DTCWT coefficients from forward transform
    ///
    /// # Returns
    ///
    /// * Reconstructed signal. The result does not contain the length of the signal: for an odd number
    ///   of samples there is one more value at the end
    pub fn dtcwt_1d_inverse(&self, dtcwtresult: &Dtcwt1dResult) -> SignalResult<Array1<f64>> {
        if dtcwtresult.coefficients.is_empty() {
            return Err(SignalError::ValueError(
                "No coefficients provided for reconstruction".to_string(),
            ));
        }

        let mut trees = [
            dtcwtresult.lowpass.iter().map(|c| c.re).collect::<Vec<_>>(),
            dtcwtresult.lowpass.iter().map(|c| c.im).collect::<Vec<_>>(),
        ];

        // Reconstruct level by level (in reverse order)
        for level in (0..dtcwtresult.levels).rev() {
            let details = dtcwtresult
                .coefficients
                .get(level)
                .ok_or_else(missing_level)?;
            let details = [
                details.iter().map(|c| c.re).collect::<Vec<_>>(),
                details.iter().map(|c| c.im).collect::<Vec<_>>(),
            ];
            let finer = level
                .checked_sub(1)
                .map(|l| dtcwtresult.coefficients[l].len());
            for ((tree, detail), filters) in trees.iter_mut().zip(&details).zip(self.filters(level))
            {
                *tree = synthesis(tree, detail, filters, finer)?;
            }
        }

        // Each tree gives the signal back
        let mean = trees[0].iter().zip(&trees[1]).map(|(a, b)| 0.5 * (a + b));
        Ok(mean.collect())
    }

    /// Forward 2D Dual-Tree Complex Wavelet Transform
    ///
    /// # Arguments
    ///
    /// * `image` - Input 2D signal/image
    ///
    /// # Returns
    ///
    /// * Complex wavelet coefficients with directional selectivity. The six orientations are the
    ///   directions of the edges or stripes they answer to: +15, -15, +45, -45, +75 and -75 degrees
    ///   against the horizontal (approximately), counted counterclockwise in an image whose rows go
    ///   down.
    ///
    /// Rows and columns are filtered with both trees, which gives four real transforms. The lowpass
    /// residual holds them side by side: `AA + i BB` in the left half and `AB + i BA` in the right
    /// half, where the first letter is the tree of the columns.
    pub fn dtcwt_2d_forward(&self, image: &Array2<f64>) -> SignalResult<Dtcwt2dResult> {
        let (rows, cols) = image.dim();
        if rows < 8 || cols < 8 {
            return Err(SignalError::ValueError(
                "Image dimensions must be at least 8x8".to_string(),
            ));
        }

        // Approximations by the tree of the columns and the tree of the rows: AA, AB, BA, BB
        let mut trees = [image.clone(), image.clone(), image.clone(), image.clone()];
        let mut coefficients = Vec::new();

        for level in 0..self.config.num_levels {
            let filters = self.filters(level);
            let mut bands = Vec::with_capacity(4);
            for (index, tree) in trees.iter().enumerate() {
                bands.push(self.analysis_2d(tree, &filters[index / 2], &filters[index % 2])?);
            }

            let (rows, cols) = bands[0][0].dim();
            let mut oriented = Array3::zeros((rows, cols, 6));
            // Along the rows, along the diagonals, along the columns: 15, 45 and 75 degrees
            for (band, source) in [1, 3, 2].into_iter().enumerate() {
                for i in 0..rows {
                    for j in 0..cols {
                        let value = |tree: usize| bands[tree][source][[i, j]];
                        let [plus, minus] =
                            to_orientations([value(0), value(1), value(2), value(3)]);
                        oriented[[i, j, 2 * band]] = plus;
                        oriented[[i, j, 2 * band + 1]] = minus;
                    }
                }
            }
            coefficients.push(oriented);

            for (tree, mut band) in trees.iter_mut().zip(bands) {
                *tree = band.swap_remove(0);
            }
            if rows < 4 || cols < 4 {
                break;
            }
        }

        let (rows, cols) = trees[0].dim();
        let lowpass = Array2::from_shape_fn((rows, 2 * cols), |(i, j)| {
            let (re, im) = if j < cols { (0, 3) } else { (1, 2) };
            Complex64::new(trees[re][[i, j % cols]], trees[im][[i, j % cols]])
        });

        Ok(Dtcwt2dResult {
            levels: coefficients.len(),
            coefficients,
            lowpass,
            orientations: 6,
        })
    }

    /// Inverse 2D Dual-Tree Complex Wavelet Transform
    ///
    /// # Arguments
    ///
    /// * `dtcwtresult` - DTCWT coefficients from forward transform
    ///
    /// # Returns
    ///
    /// * Reconstructed 2D signal/image, with one more row or column if their number was odd
    pub fn dtcwt_2d_inverse(&self, dtcwtresult: &Dtcwt2dResult) -> SignalResult<Array2<f64>> {
        if dtcwtresult.coefficients.is_empty() {
            return Err(SignalError::ValueError(
                "No coefficients provided for reconstruction".to_string(),
            ));
        }

        let low = &dtcwtresult.lowpass;
        let cols = low.ncols() / 2;
        let (left, right) = (low.slice(s![.., ..cols]), low.slice(s![.., cols..]));
        let mut trees = [
            left.mapv(|c| c.re),
            right.mapv(|c| c.re),
            right.mapv(|c| c.im),
            left.mapv(|c| c.im),
        ];

        // Reconstruct level by level (in reverse order)
        for level in (0..dtcwtresult.levels).rev() {
            let oriented = dtcwtresult
                .coefficients
                .get(level)
                .ok_or_else(missing_level)?;
            let (rows, cols, orientations) = oriented.dim();
            if orientations != 6 || trees.iter().any(|tree| tree.dim() != (rows, cols)) {
                return Err(SignalError::ValueError(format!(
                    "The coefficients of level {level} do not fit to those of the next level"
                )));
            }
            let finer = level
                .checked_sub(1)
                .map(|l| dtcwtresult.coefficients[l].dim());
            let finer = finer.map(|(rows, cols, _)| (rows, cols));
            let filters = self.filters(level);
            for (index, tree) in trees.iter_mut().enumerate() {
                let band = |band: usize| {
                    Array2::from_shape_fn((rows, cols), |(i, j)| {
                        let pair = [oriented[[i, j, 2 * band]], oriented[[i, j, 2 * band + 1]]];
                        from_orientations(pair)[index]
                    })
                };
                let bands = [tree.clone(), band(0), band(2), band(1)];
                *tree = synthesis_2d(&bands, &filters[index / 2], &filters[index % 2], finer)?;
            }
        }

        // Each of the four transforms gives the image back
        let [aa, ab, ba, bb] = trees;
        Ok((aa + ab + ba + bb) * 0.25)
    }

    // Private helper methods

    fn filters(&self, level: usize) -> &[WaveletFilters; 2] {
        if level == 0 {
            &self.first
        } else {
            &self.later
        }
    }

    /// Low pass and high pass, every second value
    fn analysis(
        &self,
        signal: &[f64],
        filters: &WaveletFilters,
    ) -> SignalResult<(Vec<f64>, Vec<f64>)> {
        let mode = match self.config.boundary_mode {
            BoundaryMode::Symmetric => "symmetric",
            BoundaryMode::Periodic => "periodic",
            BoundaryMode::Zero => "zero",
        };
        let extended = extend_signal(signal, filters.dec_lo.len(), mode)?;
        Ok(analyse(&extended, filters))
    }

    /// The bands low-low, high-low, low-high and high-high, named by the filter along the columns first
    fn analysis_2d(
        &self,
        image: &Array2<f64>,
        columns: &WaveletFilters,
        rows: &WaveletFilters,
    ) -> SignalResult<Vec<Array2<f64>>> {
        let (low, high) = self.analysis_rows(image, rows)?;
        let (low_low, high_low) = self.analysis_rows(&low.reversed_axes(), columns)?;
        let (low_high, high_high) = self.analysis_rows(&high.reversed_axes(), columns)?;
        let bands = [low_low, high_low, low_high, high_high];
        Ok(bands.into_iter().map(|band| band.reversed_axes()).collect())
    }

    fn analysis_rows(
        &self,
        image: &Array2<f64>,
        filters: &WaveletFilters,
    ) -> SignalResult<(Array2<f64>, Array2<f64>)> {
        let mut lines = Vec::with_capacity(image.nrows());
        for row in image.rows() {
            lines.push(self.analysis(&row.to_vec(), filters)?);
        }
        let shape = (lines.len(), lines.first().map_or(0, |line| line.0.len()));
        Ok((
            Array2::from_shape_fn(shape, |(i, j)| lines[i].0[j]),
            Array2::from_shape_fn(shape, |(i, j)| lines[i].1[j]),
        ))
    }
}

fn missing_level() -> SignalError {
    SignalError::ValueError("The coefficients of a level are missing".to_string())
}

fn complex(re: &[f64], im: &[f64]) -> Array1<Complex64> {
    re.iter()
        .zip(im)
        .map(|(re, im)| Complex64::new(*re, *im))
        .collect()
}

/// The filters with two more coefficients, of which `delay` stand in front of the decomposition
///
/// The centre of the product of the low passes is at the odd position `length - 1`, whatever the delay is.
fn delayed(filters: &WaveletFilters, delay: usize) -> WaveletFilters {
    let pad = |filter: &[f64], front: usize| {
        let mut result = vec![0.0; filter.len() + 2];
        result[front..front + filter.len()].copy_from_slice(filter);
        result
    };
    WaveletFilters::new(
        pad(&filters.dec_lo, delay),
        pad(&filters.dec_hi, delay),
        pad(&filters.rec_lo, 2 - delay),
        pad(&filters.rec_hi, 2 - delay),
        &filters.family,
        filters.vanishing_moments,
    )
}

/// Inverse of the analysis; `length` values, or all that the coefficients determine
fn synthesis(
    low: &[f64],
    high: &[f64],
    filters: &WaveletFilters,
    length: Option<usize>,
) -> SignalResult<Vec<f64>> {
    let most = crate::dwt::sample_count(low.len(), filters.rec_lo.len());
    let length = length.unwrap_or(most);
    if low.len() != high.len() || length > most {
        return Err(SignalError::ValueError(format!(
            "{} and {} coefficients do not determine {length} values",
            low.len(),
            high.len()
        )));
    }
    let mut result = synthesise(low, high, filters);
    result.truncate(length);
    Ok(result)
}

/// Inverse of `analysis_2d`
fn synthesis_2d(
    bands: &[Array2<f64>; 4],
    columns: &WaveletFilters,
    rows: &WaveletFilters,
    shape: Option<(usize, usize)>,
) -> SignalResult<Array2<f64>> {
    let merge = |low: &Array2<f64>, high: &Array2<f64>, filters: &WaveletFilters, length| {
        let mut lines = Vec::with_capacity(low.nrows());
        for (low, high) in low.rows().into_iter().zip(high.rows()) {
            lines.push(synthesis(&low.to_vec(), &high.to_vec(), filters, length)?);
        }
        let shape = (lines.len(), lines.first().map_or(0, Vec::len));
        Ok::<_, SignalError>(Array2::from_shape_fn(shape, |(i, j)| lines[i][j]))
    };
    let upright = |band: &Array2<f64>| band.t().to_owned();
    let height = shape.map(|s| s.0);
    let low = merge(&upright(&bands[0]), &upright(&bands[1]), columns, height)?;
    let high = merge(&upright(&bands[2]), &upright(&bands[3]), columns, height)?;
    merge(&upright(&low), &upright(&high), rows, shape.map(|s| s.1))
}

/// Two complex wavelets of opposite inclination from the values of the trees AA, AB, BA and BB
///
/// `(a + i b)(y) (a + i b)(x)` has its spectrum in one quadrant, `(a + i b)(y) (a - i b)(x)` in the next.
fn to_orientations([aa, ab, ba, bb]: [f64; 4]) -> [Complex64; 2] {
    let scale = std::f64::consts::FRAC_1_SQRT_2;
    [
        Complex64::new(scale * (aa - bb), scale * (ba + ab)),
        Complex64::new(scale * (aa + bb), scale * (ba - ab)),
    ]
}

/// Inverse of `to_orientations`
fn from_orientations([plus, minus]: [Complex64; 2]) -> [f64; 4] {
    let scale = std::f64::consts::FRAC_1_SQRT_2;
    [
        scale * (minus.re + plus.re),
        scale * (plus.im - minus.im),
        scale * (plus.im + minus.im),
        scale * (minus.re - plus.re),
    ]
}

#[cfg(test)]
mod tests {
    use super::*;
    use approx::assert_relative_eq;
    use scirs2_core::ndarray::{Array1, Array2};
    use std::f64::consts::PI;
    #[test]
    fn test_dtcwt_processor_creation() {
        let config = DtcwtConfig::default();
        let processor = DtcwtProcessor::new(config);
        assert!(processor.is_ok());
    }

    #[test]
    fn test_dtcwt_1d_forward_inverse() {
        let config = DtcwtConfig {
            num_levels: 3,
            ..Default::default()
        };
        let processor = DtcwtProcessor::new(config).expect("Operation failed");

        // Create test signal
        let n = 64;
        let signal: Array1<f64> = (0..n)
            .map(|i| (2.0 * PI * i as f64 / 16.0).sin() + 0.5 * (2.0 * PI * i as f64 / 8.0).cos())
            .collect();

        // Forward transform
        let dtcwtresult = processor
            .dtcwt_1d_forward(&signal)
            .expect("Operation failed");
        assert_eq!(dtcwtresult.levels, 3);
        assert_eq!(dtcwtresult.coefficients.len(), 3);

        // Inverse transform
        let reconstructed = processor
            .dtcwt_1d_inverse(&dtcwtresult)
            .expect("Operation failed");

        // Check reconstruction quality
        let mse: f64 = signal
            .iter()
            .zip(reconstructed.iter())
            .map(|(&orig, &recon)| (orig - recon).powi(2))
            .sum::<f64>()
            / n as f64;

        assert!(mse < 1e-20, "Reconstruction error too large: {}", mse);
    }

    #[test]
    fn test_dtcwt_2d_forward() {
        let config = DtcwtConfig {
            num_levels: 2,
            ..Default::default()
        };
        let processor = DtcwtProcessor::new(config).expect("Operation failed");

        // Create test image
        let (rows, cols) = (32, 32);
        let image: Array2<f64> =
            Array2::from_shape_fn((rows, cols), |(i, j)| ((i as f64 + j as f64) / 8.0).sin());

        // Forward transform
        let dtcwtresult = processor
            .dtcwt_2d_forward(&image)
            .expect("Operation failed");
        assert_eq!(dtcwtresult.levels, 2);
        assert_eq!(dtcwtresult.orientations, 6);
        assert_eq!(dtcwtresult.coefficients.len(), 2);

        // Check coefficient dimensions
        for level_coeffs in &dtcwtresult.coefficients {
            assert_eq!(level_coeffs.shape()[2], 6); // 6 orientations
        }
    }

    #[test]
    fn test_dtcwt_shift_invariance() {
        let config = DtcwtConfig {
            num_levels: 3,
            ..Default::default()
        };
        let processor = DtcwtProcessor::new(config).expect("Operation failed");

        // Create test signal
        let n = 64;
        let signal: Array1<f64> = (0..n).map(|i| (2.0 * PI * i as f64 / 8.0).sin()).collect();

        // Shifted signal
        let mut shifted_signal = Array1::zeros(n);
        for i in 2..n {
            shifted_signal[i] = signal[i - 2];
        }

        // Transform both signals
        let dtcwt1 = processor
            .dtcwt_1d_forward(&signal)
            .expect("Operation failed");
        let dtcwt2 = processor
            .dtcwt_1d_forward(&shifted_signal)
            .expect("Operation failed");

        // Compare magnitudes (should be similar due to shift invariance)
        for level in 0..dtcwt1.levels {
            let mag1: Array1<f64> = dtcwt1.coefficients[level]
                .iter()
                .map(|c| c.norm())
                .collect();
            let mag2: Array1<f64> = dtcwt2.coefficients[level]
                .iter()
                .map(|c| c.norm())
                .collect();

            // Compute correlation between magnitudes
            let correlation = mag1
                .iter()
                .zip(mag2.iter())
                .map(|(&a, &b)| a * b)
                .sum::<f64>()
                / (mag1.iter().map(|x| x * x).sum::<f64>().sqrt()
                    * mag2.iter().map(|x| x * x).sum::<f64>().sqrt());

            assert!(
                correlation > 0.8,
                "Shift invariance not maintained at level {}: correlation = {}",
                level,
                correlation
            );
        }
    }

    /// The low passes sum to sqrt(2) and the high passes to 0, for both trees
    #[test]
    fn test_dtcwt_filters() {
        for filter_set in [
            FilterSet::Kingsbury,
            FilterSet::LeGall,
            FilterSet::Daubechies97,
        ] {
            let config = DtcwtConfig {
                filter_set,
                ..Default::default()
            };
            let processor = DtcwtProcessor::new(config).expect("processor");
            for filters in processor.first.iter().chain(&processor.later) {
                let sum = |filter: &[f64]| filter.iter().sum::<f64>();
                assert_relative_eq!(sum(&filters.dec_lo), 2.0_f64.sqrt(), epsilon = 1e-12);
                assert_relative_eq!(sum(&filters.rec_lo), 2.0_f64.sqrt(), epsilon = 1e-12);
                assert!(sum(&filters.dec_hi).abs() < 1e-12);
                assert!(sum(&filters.rec_hi).abs() < 1e-12);
            }
        }
    }

    /// Waves of one direction appear in the orientation of that name: energy of the six orientations
    #[test]
    fn test_orientations() {
        let config = DtcwtConfig {
            num_levels: 3,
            ..Default::default()
        };
        let processor = DtcwtProcessor::new(config).expect("processor");
        for (expected, angle) in [18.0, -18.0, 45.0, -45.0, 72.0, -72.0_f64]
            .iter()
            .enumerate()
        {
            // Crests along (cos, -sin) in x and y, as rows go down; the wave runs across them
            let (sin, cos) = angle.to_radians().sin_cos();
            // The larger frequency is in the middle of the high band of the second level
            let step = 1.1 / f64::max(sin.abs(), cos.abs());
            let wave = |(i, j): (usize, usize)| (step * (sin * j as f64 + cos * i as f64)).cos();
            let result = processor
                .dtcwt_2d_forward(&Array2::from_shape_fn((128, 128), wave))
                .expect("transform");
            let level = &result.coefficients[1];
            let inside = s![12..level.shape()[0] - 12, 12..level.shape()[1] - 12, ..];
            let level = level.slice(inside);
            let energy: Vec<f64> = (0..6)
                .map(|k| {
                    level
                        .slice(s![.., .., k])
                        .iter()
                        .map(|c| c.norm_sqr())
                        .sum()
                })
                .collect();
            for (k, other) in energy.iter().enumerate() {
                assert!(
                    k == expected || 2.0 * other < energy[expected],
                    "{angle}: {energy:?}"
                );
            }
            // The magnitude does not follow the phase of the wave, as that of a real wavelet does
            let own: Vec<f64> = level
                .slice(s![.., .., expected])
                .iter()
                .map(|c| c.norm())
                .collect();
            let (low, high) = own
                .iter()
                .fold((f64::MAX, 0.0_f64), |(l, h), x| (l.min(*x), h.max(*x)));
            assert!(low > 0.7 * high, "{angle}: {low} {high}");
        }
    }

    /// The complex coefficients see positive or negative frequencies only, from the second level on
    #[test]
    fn test_wavelets_are_one_sided() {
        let config = DtcwtConfig {
            num_levels: 4,
            ..Default::default()
        };
        let processor = DtcwtProcessor::new(config).expect("processor");
        for level in 1..4 {
            // Energy for exp(i w n) and exp(-i w n), from the results for cos and sin
            let w = 2.2 / (1 << level) as f64;
            let wave = |f: fn(f64) -> f64| (0..512).map(|n| f(w * n as f64)).collect();
            let cos = processor
                .dtcwt_1d_forward(&wave(f64::cos))
                .expect("transform");
            let sin = processor
                .dtcwt_1d_forward(&wave(f64::sin))
                .expect("transform");
            let pairs = cos.coefficients[level].iter().zip(&sin.coefficients[level]);
            let (mut up, mut down) = (0.0, 0.0);
            for (c, s) in pairs.skip(12).take((512 >> (level + 1)) - 12) {
                up += (c + Complex64::i() * s).norm_sqr();
                down += (c - Complex64::i() * s).norm_sqr();
            }
            assert!(
                up.min(down) < 0.005 * up.max(down),
                "level {level}: {up} {down}"
            );
        }
    }
}
