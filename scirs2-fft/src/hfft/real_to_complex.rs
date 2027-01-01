//! Real-to-Complex transforms for HFFT
//!
//! This module contains functions for transforming real arrays to complex arrays
//! using the Inverse Hermitian Fast Fourier Transform (IHFFT).

use crate::error::{FFTError, FFTResult};
use crate::hermitian_core::{to_real, Plan, Sign};
use scirs2_core::ndarray::{Array, Array2, ArrayView, ArrayView1, ArrayView2, Ix2, IxDyn};
use scirs2_core::numeric::Complex64;
use scirs2_core::numeric::NumCast;
use std::fmt::Debug;

/// Compute the 1-dimensional inverse Hermitian FFT.
///
/// This function computes the inverse FFT of real-valued input, producing
/// a Hermitian-symmetric complex output (where `a[i] = conj(a[-i])`).
///
/// The result has all `n` values; SciPy's `ihfft` returns the first `n/2 + 1` of them.
///
/// # Arguments
///
/// * `x` - Input real-valued array
/// * `n` - Length of the transformed axis (optional)
/// * `norm` - Normalization mode (optional, default is "backward"):
///   * "backward": No normalization on forward transforms, 1/n on inverse
///   * "forward": 1/n on forward transforms, no normalization on inverse
///   * "ortho": 1/sqrt(n) on both forward and inverse transforms
///
/// # Returns
///
/// * The Hermitian-symmetric complex FFT of the real input array
///
/// # Examples
///
/// ```
/// use scirs2_fft::hfft::ihfft;
///
/// // Create a real-valued array
/// let x = vec![5.0, -1.0, 2.0];
///
/// // Compute the IHFFT (resulting in a complex array with Hermitian symmetry)
/// let result = ihfft(&x, None, None).expect("valid input");
///
/// // Verify Hermitian symmetry properties
/// assert_eq!(result.len(), 3);
/// assert!(result[0].im.abs() < 1e-10); // DC component should be real
/// ```
#[allow(dead_code)]
pub fn ihfft<T>(x: &[T], n: Option<usize>, norm: Option<&str>) -> FFTResult<Vec<Complex64>>
where
    T: NumCast + Copy + Debug + 'static,
{
    if std::any::TypeId::of::<T>() == std::any::TypeId::of::<Complex64>() {
        return Err(FFTError::ValueError(
            "ihfft expects real-valued input, got complex".to_string(),
        ));
    }

    let plan = Plan::new(
        &[x.len()],
        n.as_ref().map(std::slice::from_ref),
        None,
        |n| n,
    )?;
    let y = to_real(&ArrayView1::from(x).into_dyn())?;
    Ok(plan
        .full(y, Sign::Plus, plan.inverse_scale(norm)?)?
        .into_raw_vec_and_offset()
        .0)
}

/// Compute the 2-dimensional inverse Hermitian FFT.
///
/// This function computes the inverse FFT of real-valued input, producing
/// a Hermitian-symmetric complex output.
///
/// # Arguments
///
/// * `x` - Input real-valued 2D array
/// * `shape` - The shape of the result (optional)
/// * `axes` - The axes along which to compute the FFT (optional)
/// * `norm` - Normalization mode (optional, default is "backward")
///
/// # Returns
///
/// * The Hermitian-symmetric complex 2D FFT of the real input array
#[allow(dead_code)]
pub fn ihfft2<T>(
    x: &ArrayView2<T>,
    shape: Option<(usize, usize)>,
    axes: Option<(usize, usize)>,
    norm: Option<&str>,
) -> FFTResult<Array2<Complex64>>
where
    T: NumCast + Copy + Debug + 'static,
{
    let shape = shape.map(|(r, c)| [r, c]);
    let axes = axes.map(|(a, b)| [a, b]);
    let plan = Plan::new(
        x.shape(),
        shape.as_ref().map(|s| &s[..]),
        axes.as_ref().map(|a| &a[..]),
        |n| n,
    )?;
    let y = to_real(&x.view().into_dyn())?;
    plan.full(y, Sign::Plus, plan.inverse_scale(norm)?)?
        .into_dimensionality::<Ix2>()
        .map_err(|e| FFTError::DimensionError(e.to_string()))
}

/// Compute the N-dimensional inverse Hermitian FFT.
///
/// This function computes the inverse FFT of real-valued input, producing
/// a Hermitian-symmetric complex output.
///
/// # Arguments
///
/// * `x` - Input real-valued N-dimensional array
/// * `shape` - The shape of the result (optional)
/// * `axes` - The axes along which to compute the FFT (optional)
/// * `norm` - Normalization mode (optional, default is "backward")
/// * `overwrite_x` - Whether to overwrite the input array (optional)
/// * `workers` - Number of workers to use for parallel computation (optional)
///
/// # Returns
///
/// * The Hermitian-symmetric complex N-dimensional FFT of the real input array
#[allow(dead_code)]
pub fn ihfftn<T>(
    x: &ArrayView<T, IxDyn>,
    shape: Option<Vec<usize>>,
    axes: Option<Vec<usize>>,
    norm: Option<&str>,
    _overwrite_x: Option<bool>,
    _workers: Option<usize>,
) -> FFTResult<Array<Complex64, IxDyn>>
where
    T: NumCast + Copy + Debug + 'static,
{
    let plan = Plan::new(x.shape(), shape.as_deref(), axes.as_deref(), |n| n)?;
    plan.full(to_real(x)?, Sign::Plus, plan.inverse_scale(norm)?)
}

#[cfg(test)]
mod tests {
    use super::*;
    use approx::assert_abs_diff_eq;

    const EPS: f64 = 1e-8;

    fn assert_complex_slices_close(actual: &[Complex64], expected: &[(f64, f64)], eps: f64) {
        assert_eq!(actual.len(), expected.len());
        for (a, (re, im)) in actual.iter().zip(expected.iter()) {
            assert_abs_diff_eq!(a.re, re, epsilon = eps);
            assert_abs_diff_eq!(a.im, im, epsilon = eps);
        }
    }

    // Reference values below were computed with `numpy.fft.ifft(x,
    // norm=mode)` for the exact non-constant real `x` in each test.
    // `numpy.fft.ifft`'s `norm` convention *is* the inverse-type convention
    // `ihfft` documents ("backward": 1/n; "forward": no scaling; "ortho":
    // 1/sqrt(n)), and `ihfft`'s core computation is precisely an inverse
    // FFT of the real input reflected into a Hermitian-symmetric complex
    // sequence, so this is an exact ground truth for the scaling being
    // checked (not derived from the implementation under test).

    #[test]
    fn test_ihfft_norm_backward_matches_numpy_n5() {
        let y = [1.0_f64, -2.0, 3.5, 0.25, -1.25];
        let expected = [
            (0.300_000_000_000_000_04, 0.0),
            (-0.607_623_792_124_926_5, 0.239_401_936_545_834_53),
            (0.957_623_792_124_926_4, -0.706_354_523_435_720_8),
            (0.957_623_792_124_926_4, 0.706_354_523_435_720_8),
            (-0.607_623_792_124_926_5, -0.239_401_936_545_834_53),
        ];
        let result = ihfft(&y, None, Some("backward")).expect("ihfft failed");
        assert_complex_slices_close(&result, &expected, EPS);

        // Default (`None`) must behave exactly like "backward".
        let result_default = ihfft(&y, None, None).expect("ihfft failed");
        assert_complex_slices_close(&result_default, &expected, EPS);
    }

    #[test]
    fn test_ihfft_norm_forward_matches_numpy_n5() {
        let y = [1.0_f64, -2.0, 3.5, 0.25, -1.25];
        let expected = [
            (1.5, 0.0),
            (-3.038_118_960_624_632, 1.197_009_682_729_172_5),
            (4.788_118_960_624_632, -3.531_772_617_178_604),
            (4.788_118_960_624_632, 3.531_772_617_178_604),
            (-3.038_118_960_624_632, -1.197_009_682_729_172_5),
        ];
        let result = ihfft(&y, None, Some("forward")).expect("ihfft failed");
        assert_complex_slices_close(&result, &expected, EPS);
    }

    #[test]
    fn test_ihfft_norm_ortho_matches_numpy_n5() {
        let y = [1.0_f64, -2.0, 3.5, 0.25, -1.25];
        let expected = [
            (0.670_820_393_249_936_9, 0.0),
            (-1.358_688_103_937_537, 0.535_319_004_061_577_2),
            (2.141_311_896_062_463_3, -1.579_456_730_616_74),
            (2.141_311_896_062_463_3, 1.579_456_730_616_74),
            (-1.358_688_103_937_537, -0.535_319_004_061_577_2),
        ];
        let result = ihfft(&y, None, Some("ortho")).expect("ihfft failed");
        assert_complex_slices_close(&result, &expected, EPS);
    }

    #[test]
    fn test_ihfft_norm_modes_match_numpy_n6() {
        let y = [2.0_f64, -1.0, 0.5, 3.0, -2.5, 1.25];
        let backward = [
            (0.541_666_666_666_666_6, 0.0),
            (0.020_833_333_333_333_294, 0.108_253_175_473_054_82),
            (0.979_166_666_666_666_6, -0.757_772_228_311_383_8),
            (-0.541_666_666_666_666_6, 0.0),
            (0.979_166_666_666_666_6, 0.757_772_228_311_383_8),
            (0.020_833_333_333_333_332, -0.108_253_175_473_054_82),
        ];
        let forward = [
            (3.25, 0.0),
            (0.124_999_999_999_999_78, 0.649_519_052_838_329),
            (5.875, -4.546_633_369_868_303),
            (-3.25, 0.0),
            (5.875, 4.546_633_369_868_303),
            (0.125, -0.649_519_052_838_329),
        ];
        let ortho = [
            (1.326_806_944_007_555, 0.0),
            (0.051_031_036_307_982_79, 0.265_165_042_944_955_35),
            (2.398_458_706_475_195_4, -1.856_155_300_614_687_6),
            (-1.326_806_944_007_555, 0.0),
            (2.398_458_706_475_195_4, 1.856_155_300_614_687_6),
            (0.051_031_036_307_982_88, -0.265_165_042_944_955_35),
        ];

        for (mode, expected) in [
            ("backward", backward),
            ("forward", forward),
            ("ortho", ortho),
        ] {
            let result = ihfft(&y, None, Some(mode)).expect("ihfft failed");
            // The Nyquist component (index 3) is exactly real mathematically;
            // the crate reconstructs it via conjugate reflection, so allow a
            // slightly looser tolerance there for the FFT backend's rounding.
            assert_complex_slices_close(&result, &expected, 1e-6);
        }

        // Regression guard for the original bug (norm accepted but silently
        // ignored): forward and ortho scaling must actually change the result.
        let backward_result = ihfft(&y, None, Some("backward")).expect("ihfft failed");
        let forward_result = ihfft(&y, None, Some("forward")).expect("ihfft failed");
        let ortho_result = ihfft(&y, None, Some("ortho")).expect("ihfft failed");
        assert!((backward_result[0].re - forward_result[0].re).abs() > 1.0);
        assert!((backward_result[0].re - ortho_result[0].re).abs() > 0.5);
    }

    #[test]
    fn test_ihfft_invalid_norm_is_an_error() {
        let y = [1.0_f64, -2.0, 3.5, 0.25, -1.25];
        let err = ihfft(&y, None, Some("bogus")).unwrap_err();
        assert!(matches!(err, FFTError::ValueError(_)));
    }

    /// Reference values computed with `numpy.fft.ifft2(x, norm=mode)` for
    /// this exact non-constant real 3x4 array.
    fn ihfft2_input() -> Array2<f64> {
        #[rustfmt::skip]
        let data = vec![
            2.0, -1.0, 0.5, 3.0,
            0.25, -2.5, 1.75, -0.75,
            1.0, 0.0, -1.25, 2.25,
        ];
        Array2::from_shape_vec((3, 4), data).expect("valid shape")
    }

    fn ihfft2_expected_backward() -> Vec<(f64, f64)> {
        vec![
            (0.4375, 0.0),
            (0.1875, -0.666_666_666_666_666_6),
            (0.270_833_333_333_333_3, 0.0),
            (0.1875, 0.666_666_666_666_666_6),
            (0.343_75, -0.234_548_546_858_285_44),
            (0.057_665_608_175_648_39, -0.437_299_605_349_303_73),
            (-0.072_916_666_666_666_66, 0.559_308_073_277_449_9),
            (0.129_834_391_824_351_58, -0.103_966_272_015_970_38),
            (0.343_75, 0.234_548_546_858_285_44),
            (0.129_834_391_824_351_58, 0.103_966_272_015_970_38),
            (-0.072_916_666_666_666_66, -0.559_308_073_277_449_9),
            (0.057_665_608_175_648_39, 0.437_299_605_349_303_73),
        ]
    }

    fn ihfft2_expected_forward() -> Vec<(f64, f64)> {
        vec![
            (5.25, 0.0),
            (2.25, -8.0),
            (3.25, 0.0),
            (2.25, 8.0),
            (4.125, -2.814_582_562_299_425_4),
            (0.691_987_298_107_780_7, -5.247_595_264_191_645),
            (-0.875, 6.711_696_879_329_399),
            (1.558_012_701_892_219_2, -1.247_595_264_191_644_6),
            (4.125, 2.814_582_562_299_425_4),
            (1.558_012_701_892_219_2, 1.247_595_264_191_644_6),
            (-0.875, -6.711_696_879_329_399),
            (0.691_987_298_107_780_7, 5.247_595_264_191_645),
        ]
    }

    fn ihfft2_expected_ortho() -> Vec<(f64, f64)> {
        vec![
            (1.515_544_456_622_767_8, 0.0),
            (0.649_519_052_838_329_1, -2.309_401_076_758_503_4),
            (0.938_194_187_433_142, 0.0),
            (0.649_519_052_838_329_1, 2.309_401_076_758_503_4),
            (1.190_784_930_203_603_3, -0.812_5),
            (0.199_759_526_419_164_53, -1.514_850_269_189_626),
            (-0.252_590_742_770_461_3, 1.937_500_000_000_000_2),
            (0.449_759_526_419_164_5, -0.360_149_730_810_374_16),
            (1.190_784_930_203_603_3, 0.812_5),
            (0.449_759_526_419_164_5, 0.360_149_730_810_374_16),
            (-0.252_590_742_770_461_3, -1.937_500_000_000_000_2),
            (0.199_759_526_419_164_53, 1.514_850_269_189_626),
        ]
    }

    #[test]
    fn test_ihfft2_norm_modes_match_numpy() {
        let x = ihfft2_input();

        let backward = ihfft2(&x.view(), None, None, Some("backward")).expect("ihfft2 failed");
        assert_complex_slices_close(
            backward.as_slice().expect("contiguous"),
            &ihfft2_expected_backward(),
            1e-6,
        );

        let forward = ihfft2(&x.view(), None, None, Some("forward")).expect("ihfft2 failed");
        assert_complex_slices_close(
            forward.as_slice().expect("contiguous"),
            &ihfft2_expected_forward(),
            1e-6,
        );

        let ortho = ihfft2(&x.view(), None, None, Some("ortho")).expect("ihfft2 failed");
        assert_complex_slices_close(
            ortho.as_slice().expect("contiguous"),
            &ihfft2_expected_ortho(),
            1e-6,
        );
    }

    #[test]
    fn test_ihfftn_full_transform_matches_ihfft2() {
        // ihfftn transforming every axis of the same 2D input must agree
        // with the dedicated ihfft2 implementation, exercising the generic
        // N-D per-axis code path rather than ihfft2's own hand-written one.
        let x = ihfft2_input().into_dyn();

        for (mode, expected) in [
            ("backward", ihfft2_expected_backward()),
            ("forward", ihfft2_expected_forward()),
            ("ortho", ihfft2_expected_ortho()),
        ] {
            let result =
                ihfftn(&x.view(), None, None, Some(mode), None, None).expect("ihfftn failed");
            assert_complex_slices_close(result.as_slice().expect("contiguous"), &expected, 1e-6);
        }
    }

    #[test]
    fn test_ihfftn_partial_axes_scale_uses_only_transformed_axis_size() {
        // Two independent real rows of length 4. When `axes` restricts the
        // transform to axis 1 only, the norm scale must be based on the
        // size of *that* axis (4), not the total element count (8) -- and
        // every row must actually be transformed, not just the row at the
        // origin (regression guard for a fiber-walk bug where only the
        // all-zero-index fiber was ever processed).
        #[rustfmt::skip]
        let data = vec![
            1.0, -2.0, 0.5, 3.0,
            -1.0, 2.5, 0.25, -0.75,
        ];
        let x = Array2::from_shape_vec((2, 4), data)
            .expect("valid shape")
            .into_dyn();

        let row0_backward = [(0.625, 0.0), (0.125, -1.25), (0.125, 0.0), (0.125, 1.25)];
        let row1_backward = [
            (0.25, 0.0),
            (-0.3125, 0.8125),
            (-0.625, 0.0),
            (-0.3125, -0.8125),
        ];
        let row0_forward = [(2.5, 0.0), (0.5, -5.0), (0.5, 0.0), (0.5, 5.0)];
        let row1_forward = [(1.0, 0.0), (-1.25, 3.25), (-2.5, 0.0), (-1.25, -3.25)];
        let row0_ortho = [(1.25, 0.0), (0.25, -2.5), (0.25, 0.0), (0.25, 2.5)];
        let row1_ortho = [(0.5, 0.0), (-0.625, 1.625), (-1.25, 0.0), (-0.625, -1.625)];

        let cases = [
            ("backward", row0_backward, row1_backward),
            ("forward", row0_forward, row1_forward),
            ("ortho", row0_ortho, row1_ortho),
        ];

        for (mode, expected_row0, expected_row1) in cases {
            let result = ihfftn(&x.view(), None, Some(vec![1]), Some(mode), None, None)
                .expect("ihfftn failed");
            let row0 = result.index_axis(scirs2_core::ndarray::Axis(0), 0);
            let row1 = result.index_axis(scirs2_core::ndarray::Axis(0), 1);
            let row0_vec: Vec<Complex64> = row0.iter().copied().collect();
            let row1_vec: Vec<Complex64> = row1.iter().copied().collect();
            assert_complex_slices_close(&row0_vec, &expected_row0, EPS);
            assert_complex_slices_close(&row1_vec, &expected_row1, EPS);
            // Row 1 must not be left as all-zero (the fiber-walk bug this
            // guards against always left every non-origin fiber at zero).
            assert!(row1_vec
                .iter()
                .any(|v| v.re.abs() > 1e-6 || v.im.abs() > 1e-6));
        }
    }
}

// This function has been moved to the symmetric.rs module
