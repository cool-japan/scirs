//! Discrete Sine Transform (DST) module
//!
//! This module provides functions for computing the Discrete Sine Transform (DST)
//! and its inverse (IDST).

use crate::dct_dst_enhanced::{fast_dst1, fast_dst3};
use crate::error::{FFTError, FFTResult};
use scirs2_core::ndarray::{Array, Array2, ArrayView, ArrayView2, Axis, IxDyn};
use scirs2_core::numeric::NumCast;
use std::f64::consts::PI;
use std::fmt::Debug;

/// Type of DST to perform
#[derive(Debug, Copy, Clone, PartialEq)]
pub enum DSTType {
    /// Type-I DST
    Type1,
    /// Type-II DST (the "standard" DST)
    Type2,
    /// Type-III DST (the "standard" IDST)
    Type3,
    /// Type-IV DST
    Type4,
}

/// Compute the 1-dimensional discrete sine transform.
///
/// # Arguments
///
/// * `x` - Input array
/// * `dst_type` - Type of DST to perform (default: Type2)
/// * `norm` - Normalization mode (None, "ortho")
///
/// With "ortho" the transform is orthogonal and equals that of SciPy. With `None` the types 1 and 2
/// are half of what SciPy returns, types 3 and 4 equal it. [`idst`] with the same arguments undoes
/// the transform in every case.
///
/// # Returns
///
/// * The DST of the input array
///
/// # Examples
///
/// ```
/// use scirs2_fft::{dst, DSTType};
///
/// // Generate a simple signal
/// let signal = vec![1.0, 2.0, 3.0, 4.0];
///
/// // Compute DST-II of the signal
/// let dst_coeffs = dst(&signal, Some(DSTType::Type2), Some("ortho")).expect("Operation failed");
/// ```
#[allow(dead_code)]
pub fn dst<T>(x: &[T], dsttype: Option<DSTType>, norm: Option<&str>) -> FFTResult<Vec<f64>>
where
    T: NumCast + Copy + Debug,
{
    // Convert input to float vector
    let input: Vec<f64> = x
        .iter()
        .map(|&val| {
            NumCast::from(val)
                .ok_or_else(|| FFTError::ValueError(format!("Could not convert {val:?} to f64")))
        })
        .collect::<FFTResult<Vec<_>>>()?;

    let _n = input.len();
    let type_val = dsttype.unwrap_or(DSTType::Type2);

    match type_val {
        DSTType::Type1 => dst1(&input, norm),
        DSTType::Type2 => dst2_impl(&input, norm),
        DSTType::Type3 => dst3(&input, norm),
        DSTType::Type4 => dst4(&input, norm),
    }
}

/// Compute the 1-dimensional inverse discrete sine transform.
///
/// # Arguments
///
/// * `x` - Input array
/// * `dst_type` - Type of IDST to perform (default: Type2)
/// * `norm` - Normalization mode (None, "ortho")
///
/// # Returns
///
/// * The IDST of the input array
///
/// # Examples
///
/// ```
/// use scirs2_fft::{dst, idst, DSTType};
///
/// // Generate a simple signal
/// let signal = vec![1.0, 2.0, 3.0, 4.0];
///
/// // Compute DST-II of the signal with orthogonal normalization
/// let dst_coeffs = dst(&signal, Some(DSTType::Type2), Some("ortho")).expect("Operation failed");
///
/// // Inverse DST-II should recover the original signal
/// let recovered = idst(&dst_coeffs, Some(DSTType::Type2), Some("ortho")).expect("Operation failed");
///
/// // Check that the recovered signal matches the original
/// for (i, &val) in signal.iter().enumerate() {
///     assert!((val - recovered[i]).abs() < 1e-10);
/// }
/// ```
#[allow(dead_code)]
pub fn idst<T>(x: &[T], dsttype: Option<DSTType>, norm: Option<&str>) -> FFTResult<Vec<f64>>
where
    T: NumCast + Copy + Debug,
{
    // Convert input to float vector
    let input: Vec<f64> = x
        .iter()
        .map(|&val| {
            NumCast::from(val)
                .ok_or_else(|| FFTError::ValueError(format!("Could not convert {val:?} to f64")))
        })
        .collect::<FFTResult<Vec<_>>>()?;

    let _n = input.len();
    let type_val = dsttype.unwrap_or(DSTType::Type2);

    // Inverse DST is computed by using a different DST _type
    match type_val {
        DSTType::Type1 => idst1(&input, norm),
        DSTType::Type2 => idst2_impl(&input, norm),
        DSTType::Type3 => idst3(&input, norm),
        DSTType::Type4 => idst4(&input, norm),
    }
}

/// Compute the 2-dimensional discrete sine transform.
///
/// # Arguments
///
/// * `x` - Input 2D array
/// * `dst_type` - Type of DST to perform (default: Type2)
/// * `norm` - Normalization mode (None, "ortho")
///
/// # Returns
///
/// * The 2D DST of the input array
///
/// # Examples
///
/// ```
/// use scirs2_fft::{dst2, DSTType};
/// use scirs2_core::ndarray::Array2;
///
/// // Create a 2x2 array
/// let signal = Array2::from_shape_vec((2, 2), vec![1.0, 2.0, 3.0, 4.0]).expect("Operation failed");
///
/// // Compute 2D DST-II
/// let dst_coeffs = dst2(&signal.view(), Some(DSTType::Type2), Some("ortho")).expect("Operation failed");
/// ```
#[allow(dead_code)]
pub fn dst2<T>(
    x: &ArrayView2<T>,
    dst_type: Option<DSTType>,
    norm: Option<&str>,
) -> FFTResult<Array2<f64>>
where
    T: NumCast + Copy + Debug,
{
    let (n_rows, n_cols) = x.dim();
    let type_val = dst_type.unwrap_or(DSTType::Type2);

    // First, perform DST along rows
    let mut result = Array2::zeros((n_rows, n_cols));
    for r in 0..n_rows {
        let row_slice = x.slice(scirs2_core::ndarray::s![r, ..]);
        let row_vec: Vec<T> = row_slice.iter().cloned().collect();
        let row_dst = dst(&row_vec, Some(type_val), norm)?;

        for (c, val) in row_dst.iter().enumerate() {
            result[[r, c]] = *val;
        }
    }

    // Next, perform DST along columns
    let mut final_result = Array2::zeros((n_rows, n_cols));
    for c in 0..n_cols {
        let col_slice = result.slice(scirs2_core::ndarray::s![.., c]);
        let col_vec: Vec<f64> = col_slice.iter().cloned().collect();
        let col_dst = dst(&col_vec, Some(type_val), norm)?;

        for (r, val) in col_dst.iter().enumerate() {
            final_result[[r, c]] = *val;
        }
    }

    Ok(final_result)
}

/// Compute the 2-dimensional inverse discrete sine transform.
///
/// # Arguments
///
/// * `x` - Input 2D array
/// * `dst_type` - Type of IDST to perform (default: Type2)
/// * `norm` - Normalization mode (None, "ortho")
///
/// # Returns
///
/// * The 2D IDST of the input array
///
/// # Examples
///
/// ```
/// use scirs2_fft::{dst2, idst2, DSTType};
/// use scirs2_core::ndarray::Array2;
///
/// // Create a 2x2 array
/// let signal = Array2::from_shape_vec((2, 2), vec![1.0, 2.0, 3.0, 4.0]).expect("Operation failed");
///
/// // Compute 2D DST-II and its inverse
/// let dst_coeffs = dst2(&signal.view(), Some(DSTType::Type2), Some("ortho")).expect("Operation failed");
/// let recovered = idst2(&dst_coeffs.view(), Some(DSTType::Type2), Some("ortho")).expect("Operation failed");
///
/// // Check that the recovered signal matches the original
/// for i in 0..2 {
///     for j in 0..2 {
///         assert!((signal[[i, j]] - recovered[[i, j]]).abs() < 1e-10);
///     }
/// }
/// ```
#[allow(dead_code)]
pub fn idst2<T>(
    x: &ArrayView2<T>,
    dst_type: Option<DSTType>,
    norm: Option<&str>,
) -> FFTResult<Array2<f64>>
where
    T: NumCast + Copy + Debug,
{
    let (n_rows, n_cols) = x.dim();
    let type_val = dst_type.unwrap_or(DSTType::Type2);

    // First, perform IDST along rows
    let mut result = Array2::zeros((n_rows, n_cols));
    for r in 0..n_rows {
        let row_slice = x.slice(scirs2_core::ndarray::s![r, ..]);
        let row_vec: Vec<T> = row_slice.iter().cloned().collect();
        let row_idst = idst(&row_vec, Some(type_val), norm)?;

        for (c, val) in row_idst.iter().enumerate() {
            result[[r, c]] = *val;
        }
    }

    // Next, perform IDST along columns
    let mut final_result = Array2::zeros((n_rows, n_cols));
    for c in 0..n_cols {
        let col_slice = result.slice(scirs2_core::ndarray::s![.., c]);
        let col_vec: Vec<f64> = col_slice.iter().cloned().collect();
        let col_idst = idst(&col_vec, Some(type_val), norm)?;

        for (r, val) in col_idst.iter().enumerate() {
            final_result[[r, c]] = *val;
        }
    }

    Ok(final_result)
}

/// Quotient of SciPy's transform of one axis and that of [`dst`]
fn scipy_factor(kind: DSTType, norm: Option<&str>) -> f64 {
    match kind {
        DSTType::Type1 | DSTType::Type2 if norm != Some("ortho") => 2.0,
        _ => 1.0,
    }
}

/// Compute the N-dimensional discrete sine transform.
///
/// The result is that of SciPy with both norms. Without "ortho" this is, for each axis, twice what
/// [`dst`] returns for the types 1 and 2.
///
/// # Arguments
///
/// * `x` - Input array
/// * `dst_type` - Type of DST to perform (default: Type2)
/// * `norm` - Normalization mode (None, "ortho")
/// * `axes` - Axes over which to compute the DST (optional, defaults to all axes)
///
/// # Returns
///
/// * The N-dimensional DST of the input array
///
/// # Examples
///
/// ```text
/// // Example will be expanded when the function is fully implemented
/// ```
#[allow(dead_code)]
pub fn dstn<T>(
    x: &ArrayView<T, IxDyn>,
    dst_type: Option<DSTType>,
    norm: Option<&str>,
    axes: Option<Vec<usize>>,
) -> FFTResult<Array<f64, IxDyn>>
where
    T: NumCast + Copy + Debug,
{
    let xshape = x.shape().to_vec();
    let n_dims = xshape.len();

    // Determine which axes to transform
    let axes_to_transform = match axes {
        Some(ax) => ax,
        None => (0..n_dims).collect(),
    };
    if let Some(axis) = axes_to_transform.iter().find(|&&a| a >= n_dims) {
        return Err(FFTError::DimensionError(format!(
            "Axis {axis} is out of bounds for array of dimension {n_dims}"
        )));
    }

    // Create an initial copy of the input array as float, with proper error handling
    let mut conversion_error: Option<FFTError> = None;
    let result_init = Array::from_shape_fn(IxDyn(&xshape), |idx| {
        let val = x[idx];
        match NumCast::from(val) {
            Some(v) => v,
            None => {
                if conversion_error.is_none() {
                    conversion_error = Some(FFTError::ValueError(
                        "Could not convert input value to f64".to_string(),
                    ));
                }
                0.0
            }
        }
    });
    if let Some(err) = conversion_error {
        return Err(err);
    }
    let mut result = result_init;

    // Transform along each axis
    let type_val = dst_type.unwrap_or(DSTType::Type2);

    for &axis in &axes_to_transform {
        let mut temp = result.clone();

        // For each slice along the axis, perform 1D DST
        for mut slice in temp.lanes_mut(Axis(axis)).into_iter() {
            // Extract the slice data
            let slice_data: Vec<f64> = slice.iter().cloned().collect();

            // Perform 1D DST
            let factor = scipy_factor(type_val, norm);
            let transformed = dst(&slice_data, Some(type_val), norm)?;

            // Update the slice with the transformed data
            for (j, val) in transformed.into_iter().enumerate() {
                if j < slice.len() {
                    slice[j] = val * factor;
                }
            }
        }

        result = temp;
    }

    Ok(result)
}

/// Compute the N-dimensional inverse discrete sine transform.
///
/// The inverse of [`dstn`] with the same arguments, like SciPy's.
///
/// # Arguments
///
/// * `x` - Input array
/// * `dst_type` - Type of IDST to perform (default: Type2)
/// * `norm` - Normalization mode (None, "ortho")
/// * `axes` - Axes over which to compute the IDST (optional, defaults to all axes)
///
/// # Returns
///
/// * The N-dimensional IDST of the input array
///
/// # Examples
///
/// ```text
/// // Example will be expanded when the function is fully implemented
/// ```
#[allow(dead_code)]
pub fn idstn<T>(
    x: &ArrayView<T, IxDyn>,
    dst_type: Option<DSTType>,
    norm: Option<&str>,
    axes: Option<Vec<usize>>,
) -> FFTResult<Array<f64, IxDyn>>
where
    T: NumCast + Copy + Debug,
{
    let xshape = x.shape().to_vec();
    let n_dims = xshape.len();

    // Determine which axes to transform
    let axes_to_transform = match axes {
        Some(ax) => ax,
        None => (0..n_dims).collect(),
    };
    if let Some(axis) = axes_to_transform.iter().find(|&&a| a >= n_dims) {
        return Err(FFTError::DimensionError(format!(
            "Axis {axis} is out of bounds for array of dimension {n_dims}"
        )));
    }

    // Create an initial copy of the input array as float, with proper error handling
    let mut conversion_error: Option<FFTError> = None;
    let result_init = Array::from_shape_fn(IxDyn(&xshape), |idx| {
        let val = x[idx];
        match NumCast::from(val) {
            Some(v) => v,
            None => {
                if conversion_error.is_none() {
                    conversion_error = Some(FFTError::ValueError(
                        "Could not convert input value to f64".to_string(),
                    ));
                }
                0.0
            }
        }
    });
    if let Some(err) = conversion_error {
        return Err(err);
    }
    let mut result = result_init;

    // Transform along each axis
    let type_val = dst_type.unwrap_or(DSTType::Type2);

    for &axis in &axes_to_transform {
        let mut temp = result.clone();

        // For each slice along the axis, perform 1D IDST
        for mut slice in temp.lanes_mut(Axis(axis)).into_iter() {
            // Extract the slice data
            let slice_data: Vec<f64> = slice.iter().cloned().collect();

            // Perform 1D IDST
            let factor = scipy_factor(type_val, norm);
            let transformed = idst(&slice_data, Some(type_val), norm)?;

            // Update the slice with the transformed data
            for (j, val) in transformed.into_iter().enumerate() {
                if j < slice.len() {
                    slice[j] = val / factor;
                }
            }
        }

        result = temp;
    }

    Ok(result)
}

// ---------------------- Implementation Functions ----------------------

/// Compute the Type-I discrete sine transform (DST-I).
///
/// DST-I formula:
///   `Y[k] = sum_{n=0}^{N-1} x[n] * sin(pi*(k+1)*(n+1)/(N+1))` (unnormalized)
///   With ortho: multiply by `sqrt(2/(N+1))` for orthonormal basis
///
/// DST-I is its own inverse: `IDST-I = DST-I * 2/(N+1)` (unnormalized)
#[allow(dead_code)]
fn dst1(x: &[f64], norm: Option<&str>) -> FFTResult<Vec<f64>> {
    let n = x.len();

    if n == 0 {
        return Err(FFTError::ValueError(
            "Input array cannot be empty".to_string(),
        ));
    }

    let mut result = Vec::with_capacity(n);

    for k in 0..n {
        let mut sum = 0.0;
        let k_f = (k + 1) as f64;

        for (m, val) in x.iter().enumerate() {
            let m_f = (m + 1) as f64;
            let angle = PI * k_f * m_f / (n as f64 + 1.0);
            sum += val * angle.sin();
        }

        result.push(sum);
    }

    // Apply normalization
    if norm == Some("ortho") {
        let norm_factor = (2.0 / (n as f64 + 1.0)).sqrt();
        for val in result.iter_mut() {
            *val *= norm_factor;
        }
    }

    Ok(result)
}

/// Inverse of Type-I DST
///
/// DST-I is its own inverse up to a scale factor of `2/(N+1)`.
/// With ortho normalization, DST-I is an orthogonal transform so it's its own inverse.
#[allow(dead_code)]
fn idst1(x: &[f64], norm: Option<&str>) -> FFTResult<Vec<f64>> {
    let n = x.len();

    if n == 0 {
        return Err(FFTError::ValueError(
            "Input array cannot be empty".to_string(),
        ));
    }

    if norm == Some("ortho") {
        // With ortho normalization, DST-I is an orthogonal transform,
        // so it's its own inverse.
        return dst1(x, Some("ortho"));
    }

    // Without ortho normalization:
    // Y = dst1(x, None) = raw DST-I of x (just the sum, no extra factor now)
    // Inverse: x[n] = (2/(N+1)) * sum_k Y[k]*sin(pi*(k+1)*(n+1)/(N+1))
    //                = (2/(N+1)) * dst1(Y, None)[n]
    let forward = dst1(x, None)?;
    let scale = 2.0 / (n as f64 + 1.0);
    let result: Vec<f64> = forward.iter().map(|&v| v * scale).collect();

    Ok(result)
}

/// Compute the Type-II discrete sine transform (DST-II).
#[allow(dead_code)]
fn dst2_impl(x: &[f64], norm: Option<&str>) -> FFTResult<Vec<f64>> {
    let n = x.len();

    if n == 0 {
        return Err(FFTError::ValueError(
            "Input array cannot be empty".to_string(),
        ));
    }

    let mut result = Vec::with_capacity(n);

    for k in 0..n {
        let mut sum = 0.0;
        let k_f = (k + 1) as f64; // DST-II uses k+1

        for (m, val) in x.iter().enumerate().take(n) {
            let m_f = m as f64;
            let angle = PI * k_f * (m_f + 0.5) / n as f64;
            sum += val * angle.sin();
        }

        result.push(sum);
    }

    // Apply normalization
    if norm == Some("ortho") {
        let norm_factor = (2.0 / n as f64).sqrt();
        let last_factor = 1.0 / 2.0_f64.sqrt();
        // All coefficients get sqrt(2/N), except the last one which gets sqrt(1/N)
        // because the last basis function sin(pi*N*(n+0.5)/N) has norm N instead of N/2
        for val in result.iter_mut().take(n - 1) {
            *val *= norm_factor;
        }
        result[n - 1] *= norm_factor * last_factor;
    }

    Ok(result)
}

/// Inverse of Type-II DST
///
/// Uses the direct formula for the inverse of DST-II.
/// If `Y = DST-II(x)` (unnormalized), then:
///   `x[n] = (2/N) * [(-1)^n * Y[N-1] / 2 + sum_{k=0}^{N-2} Y[k] * sin(pi*(k+1)*(n+0.5)/N)]`
///
/// With ortho normalization, the forward transform multiplies by `sqrt(2/N)`,
/// so the inverse must undo that first, then apply the raw inverse formula.
#[allow(dead_code)]
fn idst2_impl(x: &[f64], norm: Option<&str>) -> FFTResult<Vec<f64>> {
    let n = x.len();

    if n == 0 {
        return Err(FFTError::ValueError(
            "Input array cannot be empty".to_string(),
        ));
    }

    if n == 1 {
        return Ok(vec![x[0]]);
    }

    let mut input = x.to_vec();

    // Undo ortho normalization if present
    if norm == Some("ortho") {
        let inv_norm = (n as f64 / 2.0).sqrt();
        let last_inv = 2.0_f64.sqrt();
        // Undo the different normalization for the last coefficient
        for val in input.iter_mut().take(n - 1) {
            *val *= inv_norm;
        }
        input[n - 1] *= inv_norm * last_inv;
    }

    // Apply direct inverse formula:
    // x[m] = (2/N) * [(-1)^m * Y[N-1] / 2 + sum_{k=0}^{N-2} Y[k] * sin(pi*(k+1)*(m+0.5)/N)]
    let mut result = Vec::with_capacity(n);
    let n_f = n as f64;

    for m in 0..n {
        let m_f = m as f64;
        let sign = if m % 2 == 0 { 1.0 } else { -1.0 };
        let mut sum = sign * input[n - 1] / 2.0;

        for k in 0..(n - 1) {
            let k_f = k as f64;
            let angle = PI * (k_f + 1.0) * (m_f + 0.5) / n_f;
            sum += input[k] * angle.sin();
        }

        result.push(sum * 2.0 / n_f);
    }

    Ok(result)
}

/// Compute the Type-III discrete sine transform (DST-III).
///
/// DST-III formula (unnormalized):
///   `Y[k] = (-1)^k * x[N-1] + 2 * sum_{m=0}^{N-2} x[m] * sin(pi*(m+1)*(k+0.5)/N)`
///
/// Note: DST-III is the inverse of DST-II (up to a scale factor of 2N).
#[allow(dead_code)]
fn dst3(x: &[f64], norm: Option<&str>) -> FFTResult<Vec<f64>> {
    let n = x.len();

    if n == 0 {
        return Err(FFTError::ValueError(
            "Input array cannot be empty".to_string(),
        ));
    }

    // The transpose of the orthogonal type 2, whose last row is smaller
    let last = if norm == Some("ortho") {
        x[n - 1] * 2.0_f64.sqrt()
    } else {
        x[n - 1]
    };

    let mut result = Vec::with_capacity(n);

    for k in 0..n {
        let mut sum = 0.0;
        let k_f = k as f64;

        // Special term: (-1)^k * x[N-1]
        sum += last * (if k % 2 == 0 { 1.0 } else { -1.0 });

        // Regular sum with factor 2: 2 * sum_{m=0}^{N-2} x[m]*sin(pi*(m+1)*(k+0.5)/N)
        for (m, val) in x.iter().enumerate().take(n - 1) {
            let m_f = (m + 1) as f64;
            let angle = PI * m_f * (k_f + 0.5) / n as f64;
            sum += 2.0 * val * angle.sin();
        }

        result.push(sum);
    }

    // Apply normalization
    if norm == Some("ortho") {
        let norm_factor = (0.5 / n as f64).sqrt();
        for val in result.iter_mut() {
            *val *= norm_factor;
        }
    }

    Ok(result)
}

/// Inverse of Type-III DST (which is DST-II with scaling)
///
/// The relationship: `DST-II(DST-III(x)) = N*x` (unnormalized)
/// So `IDST-III(Y) = DST-II(Y) / N`.
/// With ortho normalization, the inverse undoes the ortho factor first.
#[allow(dead_code)]
fn idst3(x: &[f64], norm: Option<&str>) -> FFTResult<Vec<f64>> {
    let n = x.len();

    if n == 0 {
        return Err(FFTError::ValueError(
            "Input array cannot be empty".to_string(),
        ));
    }

    if norm == Some("ortho") {
        return dst2_impl(x, norm);
    }

    let dst2_result = dst2_impl(x, None)?;

    // Scale by 1/N to get the inverse (since DST-II(DST-III(x)) = N*x)
    let scale = 1.0 / n as f64;
    let result: Vec<f64> = dst2_result.iter().map(|&v| v * scale).collect();

    Ok(result)
}

/// Compute the Type-IV discrete sine transform (DST-IV).
#[allow(dead_code)]
fn dst4(x: &[f64], norm: Option<&str>) -> FFTResult<Vec<f64>> {
    let n = x.len();

    if n == 0 {
        return Err(FFTError::ValueError(
            "Input array cannot be empty".to_string(),
        ));
    }

    let mut result = Vec::with_capacity(n);

    for k in 0..n {
        let mut sum = 0.0;
        let k_f = k as f64;

        for (m, val) in x.iter().enumerate().take(n) {
            let m_f = m as f64;
            let angle = PI * (m_f + 0.5) * (k_f + 0.5) / n as f64;
            sum += val * angle.sin();
        }

        result.push(sum);
    }

    // Apply normalization
    if let Some("ortho") = norm {
        let norm_factor = (2.0 / n as f64).sqrt();
        for val in result.iter_mut().take(n) {
            *val *= norm_factor;
        }
    } else {
        // Standard normalization
        for val in result.iter_mut().take(n) {
            *val *= 2.0;
        }
    }

    Ok(result)
}

/// Inverse of Type-IV DST (Type-IV is its own inverse with proper scaling)
///
/// DST-IV with ortho normalization is an orthogonal transform, so it's its own inverse.
/// Without ortho, need to undo the normalization factor of 2 applied in dst4.
#[allow(dead_code)]
fn idst4(x: &[f64], norm: Option<&str>) -> FFTResult<Vec<f64>> {
    let n = x.len();

    if n == 0 {
        return Err(FFTError::ValueError(
            "Input array cannot be empty".to_string(),
        ));
    }

    if norm == Some("ortho") {
        // With ortho normalization, DST-IV is its own inverse
        return dst4(x, Some("ortho"));
    }

    // Without ortho normalization:
    // dst4(x, None) applies factor 2, so Y = 2 * raw_dst4(x)
    // raw_dst4 is orthogonal with norm N/2, so raw_dst4^{-1}(Y) = (2/N) * raw_dst4(Y)
    // x = (2/N) * raw_dst4(raw_Y) where raw_Y = Y/2
    // = (2/N) * raw_dst4(Y/2) = (1/N) * raw_dst4(Y)
    // = (1/N) * dst4(Y, None) / 2 = dst4(Y, None) / (2N)

    let forward = dst4(x, None)?;
    let scale = 1.0 / (2.0 * n as f64);
    let result: Vec<f64> = forward.iter().map(|&v| v * scale).collect();

    Ok(result)
}

// ============================================================================
// FFT-BASED DST IMPLEMENTATIONS (O(n log n) via FFT)
// ============================================================================

/// Compute DST-II via FFT for O(n log n) complexity.
///
/// The algorithm exploits the relationship between DST and DFT by constructing
/// an extended anti-symmetric signal and computing its FFT.
///
/// # Arguments
///
/// * `x` - Input real-valued signal
/// * `norm` - Normalization mode (None, "ortho")
///
/// # Returns
///
/// The DST-II of the input array, computed via FFT
///
/// # Errors
///
/// Returns an error if the FFT computation fails
#[allow(dead_code)]
pub fn dst2_fft(x: &[f64], norm: Option<&str>) -> FFTResult<Vec<f64>> {
    use scirs2_core::numeric::Complex64;

    let n = x.len();
    if n == 0 {
        return Err(FFTError::ValueError(
            "Input array cannot be empty".to_string(),
        ));
    }

    if n == 1 {
        return Ok(vec![x[0]]);
    }

    // Construct an extended sequence of length 4n
    // The DST-II can be computed from a DFT of an extended odd-symmetric sequence
    let mut extended = vec![0.0; 4 * n];
    for i in 0..n {
        extended[2 * i + 1] = x[i];
        extended[4 * n - 2 * i - 1] = -x[i];
    }

    // Compute FFT of the extended sequence
    let ext_complex: Vec<Complex64> = extended.iter().map(|&v| Complex64::new(v, 0.0)).collect();
    let ext_fft = crate::fft::fft(&ext_complex, None)?;

    // Extract DST-II coefficients from the imaginary parts
    let mut result = Vec::with_capacity(n);
    for k in 0..n {
        // The DST-II coefficients are in the imaginary parts of specific FFT bins
        let val = -ext_fft[k + 1].im / 2.0;
        result.push(val);
    }

    // Apply normalization
    if norm == Some("ortho") {
        let norm_factor = (2.0 / n as f64).sqrt();
        let last_factor = 1.0 / 2.0_f64.sqrt();
        for val in result.iter_mut().take(n - 1) {
            *val *= norm_factor;
        }
        result[n - 1] *= norm_factor * last_factor;
    }

    Ok(result)
}

/// Compute IDST-II (which is DST-III) via FFT for O(n log n) complexity.
///
/// # Arguments
///
/// * `x` - Input DST-II coefficients
/// * `norm` - Normalization mode (None, "ortho")
///
/// # Returns
///
/// The inverse DST-II of the input array, computed via FFT
///
/// # Errors
///
/// Returns an error if the FFT computation fails
#[allow(dead_code)]
pub fn idst2_fft(x: &[f64], norm: Option<&str>) -> FFTResult<Vec<f64>> {
    let n = x.len();
    if n == 0 {
        return Err(FFTError::ValueError(
            "Input array cannot be empty".to_string(),
        ));
    }

    if n == 1 {
        return Ok(vec![x[0]]);
    }

    let mut input = x.to_vec();

    // Undo orthonormal normalization if needed
    if norm == Some("ortho") {
        let norm_factor = (n as f64 / 2.0).sqrt();
        let last_factor = 2.0_f64.sqrt();
        for val in input.iter_mut().take(n - 1) {
            *val *= norm_factor;
        }
        input[n - 1] *= norm_factor * last_factor;
    }

    // Use the direct DST-III formula (inverse of DST-II)
    let mut result = Vec::with_capacity(n);

    for i in 0..n {
        let i_f = i as f64;
        let mut sum = input[n - 1] * if i % 2 == 0 { 0.5 } else { -0.5 };

        for (k, &val) in input.iter().enumerate().take(n - 1) {
            let k_f = (k + 1) as f64;
            let angle = PI * k_f * (i_f + 0.5) / n as f64;
            sum += val * angle.sin();
        }

        sum *= 2.0 / n as f64;
        result.push(sum);
    }

    Ok(result)
}

/// Discrete sine transform through the FFT, with the results of [`dst`]
pub fn dst_bandwidth_saturated_simd<T>(
    x: &[T],
    dsttype: Option<DSTType>,
    norm: Option<&str>,
) -> FFTResult<Vec<f64>>
where
    T: NumCast + Copy + Debug,
{
    // Convert input to f64 vector
    let input: Vec<f64> = x
        .iter()
        .map(|&val| {
            NumCast::from(val)
                .ok_or_else(|| FFTError::ValueError(format!("Could not convert {val:?} to f64")))
        })
        .collect::<FFTResult<Vec<_>>>()?;

    let n = input.len();

    match dsttype.unwrap_or(DSTType::Type2) {
        DSTType::Type1 if n >= 2 => fast_dst1(&input, norm),
        DSTType::Type1 => dst1(&input, norm),
        DSTType::Type2 => dst2_fft(&input, norm),
        DSTType::Type3 => {
            let mut result = fast_dst3(&input, norm)?;
            if norm != Some("ortho") {
                result.iter_mut().for_each(|v| *v *= n as f64);
            }
            Ok(result)
        }
        DSTType::Type4 => dst4(&input, norm),
    }
}

/// Two-dimensional discrete sine transform through the FFT, with the results of [`dst2`]
pub fn dst2_bandwidth_saturated_simd<T>(
    x: &ArrayView2<T>,
    dst_type: Option<DSTType>,
    norm: Option<&str>,
) -> FFTResult<Array2<f64>>
where
    T: NumCast + Copy + Debug,
{
    let type_val = dst_type.unwrap_or(DSTType::Type2);
    let mut rows = Array2::zeros(x.dim());
    for (from, mut to) in x.rows().into_iter().zip(rows.rows_mut()) {
        let transformed = dst_bandwidth_saturated_simd(&from.to_vec(), Some(type_val), norm)?;
        to.iter_mut().zip(transformed).for_each(|(t, v)| *t = v);
    }
    for mut column in rows.columns_mut() {
        let transformed = dst_bandwidth_saturated_simd(&column.to_vec(), Some(type_val), norm)?;
        column.iter_mut().zip(transformed).for_each(|(t, v)| *t = v);
    }
    Ok(rows)
}

#[cfg(test)]
mod tests {
    use super::*;
    use approx::assert_relative_eq;
    use scirs2_core::ndarray::arr2; // 2次元配列リテラル用

    #[test]
    fn test_dst_and_idst() {
        // Simple test case
        let signal = vec![1.0, 2.0, 3.0, 4.0];

        // DST-II with orthogonal normalization
        let dst_coeffs =
            dst(&signal, Some(DSTType::Type2), Some("ortho")).expect("Operation failed");

        // IDST-II should recover the original signal
        let recovered =
            idst(&dst_coeffs, Some(DSTType::Type2), Some("ortho")).expect("Operation failed");

        // Check recovered signal
        for i in 0..signal.len() {
            assert_relative_eq!(recovered[i], signal[i], epsilon = 1e-10);
        }
    }

    #[test]
    fn test_dst_types() {
        // Test different DST types
        let signal = vec![1.0, 2.0, 3.0, 4.0];

        // Test DST-I / IDST-I
        let dst1_coeffs =
            dst(&signal, Some(DSTType::Type1), Some("ortho")).expect("Operation failed");
        let recovered =
            idst(&dst1_coeffs, Some(DSTType::Type1), Some("ortho")).expect("Operation failed");
        for i in 0..signal.len() {
            assert_relative_eq!(recovered[i], signal[i], epsilon = 1e-10);
        }

        // Test DST-II / IDST-II
        let dst2_coeffs =
            dst(&signal, Some(DSTType::Type2), Some("ortho")).expect("Operation failed");
        let recovered =
            idst(&dst2_coeffs, Some(DSTType::Type2), Some("ortho")).expect("Operation failed");
        for i in 0..signal.len() {
            assert_relative_eq!(recovered[i], signal[i], epsilon = 1e-10);
        }

        // Test DST-III / IDST-III
        let dst3_coeffs =
            dst(&signal, Some(DSTType::Type3), Some("ortho")).expect("Operation failed");
        let recovered =
            idst(&dst3_coeffs, Some(DSTType::Type3), Some("ortho")).expect("Operation failed");
        for i in 0..signal.len() {
            assert_relative_eq!(recovered[i], signal[i], epsilon = 1e-10);
        }

        // Test DST-IV / IDST-IV
        let dst4_coeffs =
            dst(&signal, Some(DSTType::Type4), Some("ortho")).expect("Operation failed");
        let recovered =
            idst(&dst4_coeffs, Some(DSTType::Type4), Some("ortho")).expect("Operation failed");
        for i in 0..signal.len() {
            assert_relative_eq!(recovered[i], signal[i], epsilon = 1e-10);
        }
    }

    #[test]
    fn test_dst2_and_idst2() {
        // Create a 2x2 test array
        let arr = arr2(&[[1.0, 2.0], [3.0, 4.0]]);

        // Compute 2D DST-II with orthogonal normalization
        let dst2_coeffs =
            dst2(&arr.view(), Some(DSTType::Type2), Some("ortho")).expect("Operation failed");

        // Inverse DST-II should recover the original array
        let recovered = idst2(&dst2_coeffs.view(), Some(DSTType::Type2), Some("ortho"))
            .expect("Operation failed");

        // Check recovered array
        for i in 0..2 {
            for j in 0..2 {
                assert_relative_eq!(recovered[[i, j]], arr[[i, j]], epsilon = 1e-10);
            }
        }
    }

    #[test]
    fn test_linear_signal() {
        // A linear signal should transform and then recover properly
        let signal = vec![1.0, 2.0, 3.0, 4.0];

        // DST-II
        let dst2_coeffs =
            dst(&signal, Some(DSTType::Type2), Some("ortho")).expect("Operation failed");

        // Test that we can recover the signal
        let recovered =
            idst(&dst2_coeffs, Some(DSTType::Type2), Some("ortho")).expect("Operation failed");
        for i in 0..signal.len() {
            assert_relative_eq!(recovered[i], signal[i], epsilon = 1e-10);
        }
    }

    #[test]
    fn test_dst_linearity() {
        // Test DST linearity: DST(a*x + b*y) = a*DST(x) + b*DST(y)
        let x = vec![1.0, 2.0, 3.0, 4.0];
        let y = vec![5.0, 6.0, 7.0, 8.0];
        let a = 2.0;
        let b = -0.5;

        let dst_x = dst(&x, Some(DSTType::Type2), None).expect("DST(x) failed");
        let dst_y = dst(&y, Some(DSTType::Type2), None).expect("DST(y) failed");

        let combined: Vec<f64> = x
            .iter()
            .zip(y.iter())
            .map(|(&xi, &yi)| a * xi + b * yi)
            .collect();
        let dst_combined =
            dst(&combined, Some(DSTType::Type2), None).expect("DST(combined) failed");

        for i in 0..x.len() {
            let expected = a * dst_x[i] + b * dst_y[i];
            assert_relative_eq!(dst_combined[i], expected, epsilon = 1e-10);
        }
    }

    #[test]
    fn test_dst_energy_preservation() {
        // With ortho normalization, Parseval's theorem: sum(x^2) = sum(DST(x)^2)
        let signal = vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0];

        let coeffs =
            dst(&signal, Some(DSTType::Type2), Some("ortho")).expect("DST-II ortho failed");

        let time_energy: f64 = signal.iter().map(|x| x * x).sum();
        let freq_energy: f64 = coeffs.iter().map(|c| c * c).sum();

        assert_relative_eq!(time_energy, freq_energy, epsilon = 1e-8);
    }

    #[test]
    fn test_dst_large_signal() {
        // Test DST on a larger signal
        let n = 32;
        let signal: Vec<f64> = (0..n)
            .map(|i| (PI * 3.0 * (i as f64 + 0.5) / n as f64).sin())
            .collect();

        // Forward and inverse should round-trip
        let coeffs =
            dst(&signal, Some(DSTType::Type2), Some("ortho")).expect("DST-II large failed");
        let recovered =
            idst(&coeffs, Some(DSTType::Type2), Some("ortho")).expect("IDST-II large failed");

        for i in 0..n {
            assert_relative_eq!(recovered[i], signal[i], epsilon = 1e-8);
        }
    }

    #[test]
    fn test_dst_odd_length() {
        // Test DST with odd-length signals
        let signal = vec![1.0, 3.0, 5.0, 7.0, 9.0];

        for dst_type in &[
            DSTType::Type1,
            DSTType::Type2,
            DSTType::Type3,
            DSTType::Type4,
        ] {
            let coeffs = dst(&signal, Some(*dst_type), Some("ortho"))
                .expect("DST odd length forward failed");
            let recovered = idst(&coeffs, Some(*dst_type), Some("ortho"))
                .expect("DST odd length inverse failed");

            for i in 0..signal.len() {
                assert_relative_eq!(recovered[i], signal[i], epsilon = 1e-8);
            }
        }
    }

    #[test]
    fn test_dst2_4x4() {
        // Test 2D DST on a 4x4 matrix
        let arr = Array2::from_shape_vec(
            (4, 4),
            vec![
                1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0, 11.0, 12.0, 13.0, 14.0, 15.0,
                16.0,
            ],
        )
        .expect("Array creation failed");

        let coeffs =
            dst2(&arr.view(), Some(DSTType::Type2), Some("ortho")).expect("2D DST-II failed");
        let recovered =
            idst2(&coeffs.view(), Some(DSTType::Type2), Some("ortho")).expect("2D IDST-II failed");

        for i in 0..4 {
            for j in 0..4 {
                assert_relative_eq!(recovered[[i, j]], arr[[i, j]], epsilon = 1e-8);
            }
        }
    }

    #[test]
    fn test_dst_type4_self_inverse() {
        // DST-IV is its own inverse (up to scaling) with ortho normalization
        let signal = vec![1.0, 2.0, 3.0, 4.0];

        let coeffs = dst(&signal, Some(DSTType::Type4), Some("ortho")).expect("DST-IV failed");
        let recovered =
            dst(&coeffs, Some(DSTType::Type4), Some("ortho")).expect("DST-IV self-inv failed");

        for i in 0..signal.len() {
            assert_relative_eq!(recovered[i], signal[i], epsilon = 1e-8);
        }
    }
}
