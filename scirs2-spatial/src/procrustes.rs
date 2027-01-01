//! Procrustes analysis
//!
//! This module provides functions to perform Procrustes analysis, which is a form of
//! statistical shape analysis used to determine the optimal transformation
//! (translation, rotation, scaling) between two sets of points.
//!
//! The Procrustes analysis determines the best match between two sets of points by
//! minimizing the sum of squared differences between the corresponding points.

use crate::error::{SpatialError, SpatialResult};
use scirs2_core::linalg::svd_ndarray;
use scirs2_core::ndarray::{Array1, Array2, ArrayView2, Axis};

/// Check if all values in an array are finite
#[allow(dead_code)]
fn check_array_finite(array: &ArrayView2<'_, f64>, name: &str) -> SpatialResult<()> {
    for value in array.iter() {
        if !value.is_finite() {
            return Err(SpatialError::ValueError(format!(
                "Array '{name}' contains non-finite values"
            )));
        }
    }
    Ok(())
}

/// Parameters for a Procrustes transformation.
#[derive(Debug, Clone)]
pub struct ProcrustesParams {
    /// Scale factor
    pub scale: f64,
    /// Rotation matrix
    pub rotation: Array2<f64>,
    /// Translation vector
    pub translation: Array1<f64>,
}

impl ProcrustesParams {
    /// Apply the transformation to a new set of points.
    ///
    /// # Arguments
    ///
    /// * `points` - The points to transform.
    ///
    /// # Returns
    ///
    /// The transformed points.
    pub fn transform(&self, points: &ArrayView2<'_, f64>) -> Array2<f64> {
        // Apply scale and rotation
        let mut result = points.to_owned() * self.scale;
        result = result.dot(&self.rotation.t());

        // Apply translation
        for mut row in result.rows_mut() {
            for (i, val) in row.iter_mut().enumerate() {
                *val += self.translation[i];
            }
        }

        result
    }
}

/// Checks two point sets and returns their number of points and of dimensions
fn check_pair(
    data1: &ArrayView2<'_, f64>,
    data2: &ArrayView2<'_, f64>,
) -> SpatialResult<(usize, usize)> {
    check_array_finite(data1, "data1")?;
    check_array_finite(data2, "data2")?;
    if data1.shape() != data2.shape() {
        return Err(SpatialError::DimensionError(format!(
            "Input arrays must have the same shape. Got {:?} and {:?}",
            data1.shape(),
            data2.shape()
        )));
    }
    if data1.is_empty() {
        return Err(SpatialError::DimensionError(
            "Input arrays cannot be empty".to_string(),
        ));
    }
    Ok(data1.dim())
}

/// Moves the mean of the points to the origin; returns it as well
fn center(data: &ArrayView2<'_, f64>) -> (Array2<f64>, Array1<f64>) {
    let mean = data.sum_axis(Axis(0)) / data.nrows() as f64;
    (data - &mean, mean)
}

fn sum_of_squares(data: &Array2<f64>) -> f64 {
    data.iter().map(|x| x * x).sum()
}

/// The orthogonal matrix R for which the sum of squares of `source` R^T - `target` is smallest,
/// and the sum of the products of R `source`^T and `target`^T
///
/// Solution by the singular value decomposition: P. H. Schönemann, Psychometrika 31 (1966);
/// for proper rotations: S. Umeyama, IEEE TPAMI 13 (1991).
fn best_rotation(
    source: &Array2<f64>,
    target: &Array2<f64>,
    reflection: bool,
) -> SpatialResult<(Array2<f64>, f64)> {
    let svd = svd_ndarray(&target.t().dot(source))
        .map_err(|e| SpatialError::ComputationError(format!("SVD failed: {e:?}")))?;
    let (mut u, mut singular) = (svd.u, svd.s);
    let mut rotation = u.dot(&svd.vt);
    if !reflection && determinant(rotation.clone()) < 0.0 {
        // The direction of the smallest singular value costs least
        let last = singular.len() - 1;
        singular[last] = -singular[last];
        u.column_mut(last).mapv_inplace(|x| -x);
        rotation = u.dot(&svd.vt);
    }
    Ok((rotation, singular.sum()))
}

fn determinant(mut matrix: Array2<f64>) -> f64 {
    let n = matrix.nrows();
    let mut determinant = 1.0;
    for k in 0..n {
        let pivot = (k..n).fold(k, |best, row| {
            if matrix[[row, k]].abs() > matrix[[best, k]].abs() {
                row
            } else {
                best
            }
        });
        if matrix[[pivot, k]] == 0.0 {
            return 0.0;
        }
        if pivot != k {
            determinant = -determinant;
            for column in k..n {
                matrix.swap([pivot, column], [k, column]);
            }
        }
        determinant *= matrix[[k, k]];
        for row in k + 1..n {
            let factor = matrix[[row, k]] / matrix[[k, k]];
            for column in k..n {
                let change = factor * matrix[[k, column]];
                matrix[[row, column]] -= change;
            }
        }
    }
    determinant
}

/// Performs Procrustes analysis: how similar are two shapes?
///
/// Both point sets are moved to the origin and scaled to the sum of squares 1. Then the second
/// one is rotated (or reflected) and scaled so that it fits the first one best in the sense of
/// least squares. This is the definition of `scipy.spatial.procrustes`.
///
/// # Arguments
///
/// * `data1` - Reference point set (n_points × n_dimensions)
/// * `data2` - Point set to be fitted (n_points × n_dimensions)
///
/// # Returns
///
/// A tuple containing:
/// * The standardized `data1`
/// * `data2`, fitted to it
/// * The disparity: the sum of squared differences of the two, between 0 (same shape) and 1
///
/// # Errors
///
/// * Returns error if input arrays have different shapes
/// * Returns error if arrays contain non-finite values
/// * Returns error if all points of one set are equal
/// * Returns error if SVD decomposition fails
///
/// # Examples
///
/// ```
/// use scirs2_core::ndarray::array;
/// use scirs2_spatial::procrustes;
///
/// let shape = array![[1.0, 3.0], [1.0, 2.0], [1.0, 1.0], [2.0, 1.0]];
/// let moved = array![[4.0, -2.0], [4.0, -4.0], [4.0, -6.0], [2.0, -6.0]];
/// let (_, _, disparity) = procrustes(&shape.view(), &moved.view()).expect("procrustes");
/// assert!(disparity < 1e-12);
/// ```
pub fn procrustes(
    data1: &ArrayView2<'_, f64>,
    data2: &ArrayView2<'_, f64>,
) -> SpatialResult<(Array2<f64>, Array2<f64>, f64)> {
    check_pair(data1, data2)?;
    let standardize = |data: &ArrayView2<'_, f64>| {
        let (centered, _) = center(data);
        let norm = sum_of_squares(&centered).sqrt();
        if norm == 0.0 {
            return Err(SpatialError::ValueError(
                "Input arrays must contain at least two different points".to_string(),
            ));
        }
        Ok(centered / norm)
    };
    let standard1 = standardize(data1)?;
    let standard2 = standardize(data2)?;

    let (rotation, scale) = best_rotation(&standard2, &standard1, true)?;
    let fitted = standard2.dot(&rotation.t()) * scale;
    let disparity = sum_of_squares(&(&standard1 - &fitted));
    Ok((standard1, fitted, disparity))
}

/// Extended Procrustes analysis with configurable transformation options.
///
/// Finds the transformation x -> scale · rotation · x + translation that brings the points of
/// `data1` closest to the points of `data2` in the sense of least squares. Only the rotation
/// is always part of it.
///
/// # Arguments
///
/// * `data1` - Source point set (n_points × n_dimensions)
/// * `data2` - Target point set (n_points × n_dimensions)
/// * `scaling` - Whether to include scaling in the transformation
/// * `reflection` - Whether to allow reflection (determinant can be negative)
/// * `translation` - Whether to include translation in the transformation
///
/// # Returns
///
/// A tuple containing:
/// * Transformed source points
/// * Transformation parameters (ProcrustesParams)
/// * Procrustes disparity (sum of squared differences divided by the number of points)
///
/// # Errors
///
/// * Returns error if input arrays have different shapes
/// * Returns error if arrays contain non-finite values
/// * Returns error if SVD decomposition fails
pub fn procrustes_extended(
    data1: &ArrayView2<'_, f64>,
    data2: &ArrayView2<'_, f64>,
    scaling: bool,
    reflection: bool,
    translation: bool,
) -> SpatialResult<(Array2<f64>, ProcrustesParams, f64)> {
    let (n_points, n_dims) = check_pair(data1, data2)?;
    let ((source, mean1), (target, mean2)) = if translation {
        (center(data1), center(data2))
    } else {
        let origin = Array1::zeros(n_dims);
        (
            (data1.to_owned(), origin.clone()),
            (data2.to_owned(), origin),
        )
    };

    let (rotation, products) = best_rotation(&source, &target, reflection)?;
    let size = sum_of_squares(&source);
    let scale = if scaling && size > 0.0 {
        products.max(0.0) / size
    } else {
        1.0
    };
    let params = ProcrustesParams {
        scale,
        translation: mean2 - rotation.dot(&mean1) * scale,
        rotation,
    };
    let transformed = params.transform(data1);
    let disparity = sum_of_squares(&(&transformed - data2)) / n_points as f64;
    Ok((transformed, params, disparity))
}

#[cfg(test)]
mod tests {
    use super::*;
    use scirs2_core::ndarray::array;

    fn shapes() -> (Array2<f64>, Array2<f64>) {
        (
            array![[0.0, 0.0], [1.0, 0.2], [2.0, 1.0], [0.3, 1.7], [-1.0, 0.5]],
            array![[1.0, 1.0], [0.5, 2.2], [0.0, 3.1], [-1.6, 0.9], [0.3, -0.6]],
        )
    }

    fn assert_close(a: &Array2<f64>, b: &Array2<f64>, tolerance: f64) {
        let difference = (a - b).iter().fold(0.0f64, |m, d| m.max(d.abs()));
        assert!(difference < tolerance, "{a} {b}");
    }

    /// Values of scipy.spatial.procrustes
    #[test]
    fn same_result_as_scipy() {
        let (a, b) = shapes();
        let (first, second, disparity) = procrustes(&a.view(), &b.view()).expect("procrustes");
        assert!((disparity - 0.040116678948661284).abs() < 1e-14);
        let expected1 = array![
            [-0.17511901, -0.25887158],
            [0.20557449, -0.18273288],
            [0.58626798, 0.12182192],
            [-0.06091096, 0.38830736],
            [-0.5558125, -0.06852483]
        ];
        let expected2 = array![
            [-0.09405065, -0.27286045],
            [0.24963815, -0.13374601],
            [0.50776769, 0.0062395],
            [-0.11502105, 0.46894341],
            [-0.54833413, -0.06857645]
        ];
        assert_close(&first, &expected1, 1e-8);
        assert_close(&second, &expected2, 1e-8);
    }

    #[test]
    fn points_on_a_line_in_space() {
        let a = array![
            [0.0, 1.0, 2.0],
            [4.0, 6.0, 1.0],
            [3.0, 5.5, 1.0],
            [3.5, 6.0, 1.5],
            [4.25, 0.0, 3.0]
        ];
        let line = Array2::from_shape_fn((5, 3), |(i, j)| i as f64 * (j as f64 + 1.0));
        let (_, fitted, disparity) = procrustes(&a.view(), &line.view()).expect("procrustes");
        // The fit is the projection on one direction, its square the scale
        assert!((disparity - (1.0 - sum_of_squares(&fitted))).abs() < 1e-12);
        let (rotated, params, _) =
            procrustes_extended(&line.view(), &a.view(), false, false, true).expect("extended");
        assert!((determinant(params.rotation.clone()) - 1.0).abs() < 1e-12);
        let identity = params.rotation.dot(&params.rotation.t());
        assert_close(&identity, &Array2::eye(3), 1e-12);
        let (centered, _) = center(&rotated.view());
        let (line, _) = center(&line.view());
        assert!((sum_of_squares(&centered) - sum_of_squares(&line)).abs() < 1e-10);
    }

    #[test]
    fn equal_points_are_an_error() {
        let (a, _) = shapes();
        let point = Array2::from_elem(a.dim(), 2.0);
        assert!(procrustes(&a.view(), &point.view()).is_err());
    }

    #[test]
    fn known_transformation_is_found() {
        let a = array![
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.5],
            [0.0, 2.0, 0.0],
            [0.3, 0.4, 3.0],
            [-1.0, 0.2, 0.7]
        ];
        let (sin, cos) = 0.8f64.sin_cos();
        let truth = ProcrustesParams {
            scale: 2.5,
            rotation: array![[cos, -sin, 0.0], [sin, cos, 0.0], [0.0, 0.0, 1.0]],
            translation: array![3.0, -1.0, 7.0],
        };
        let b = truth.transform(&a.view());
        for reflection in [false, true] {
            let (moved, params, disparity) =
                procrustes_extended(&a.view(), &b.view(), true, reflection, true).expect("fit");
            assert!(disparity < 1e-24);
            assert_close(&moved, &b, 1e-12);
            assert_close(&params.rotation, &truth.rotation, 1e-12);
            assert!((params.scale - 2.5).abs() < 1e-12);
        }

        // Only a reflection brings the mirror image into place
        let mirror = Array2::from_shape_fn(
            a.dim(),
            |(i, j)| if j == 0 { -a[[i, 0]] } else { a[[i, j]] },
        );
        let fit = |reflection| {
            procrustes_extended(&a.view(), &mirror.view(), true, reflection, true).expect("fit")
        };
        let (_, params, disparity) = fit(true);
        assert!(disparity < 1e-24 && determinant(params.rotation) < 0.0);
        let (_, params, disparity) = fit(false);
        assert!(disparity > 0.01 && determinant(params.rotation) > 0.0);
    }

    /// No angle and no scale on a grid gives a smaller sum of squares
    #[test]
    fn fit_is_the_best_one() {
        let (a, mut b) = shapes();
        b.column_mut(0).mapv_inplace(|x| -x);
        for (scaling, translation) in [(true, true), (false, true), (true, false), (false, false)] {
            let (_, params, disparity) =
                procrustes_extended(&a.view(), &b.view(), scaling, false, translation)
                    .expect("fit");
            let mut smallest = f64::INFINITY;
            for step in 0..720 {
                let (sin, cos) = (step as f64 * std::f64::consts::PI / 360.0).sin_cos();
                for factor in if scaling { 0..300 } else { 100..101 } {
                    let scale = factor as f64 / 100.0;
                    let rotation = array![[cos, -sin], [sin, cos]];
                    let moved = a.dot(&rotation.t()) * scale;
                    let mut rest = &moved - &b;
                    if translation {
                        rest = center(&rest.view()).0;
                    }
                    smallest = smallest.min(sum_of_squares(&rest) / 5.0);
                }
            }
            assert!(disparity <= smallest + 1e-12 && disparity > smallest - 1e-3);
            assert!(scaling || params.scale == 1.0);
            assert!(translation || params.translation.iter().all(|x| *x == 0.0));
        }
    }
}
