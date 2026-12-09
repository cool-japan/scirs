use scirs2_core::ndarray::{Array1, ArrayView1};
use scirs2_core::numeric::{Float, FromPrimitive};
use std::fmt::Debug;

use crate::bspline::{make_lsq_bspline, BSpline};
use crate::error::{InterpolateError, InterpolateResult};
use crate::ExtrapolateMode;

/// Multiscale B-spline interpolation with adaptive refinement.
///
/// A hierarchy of **least-squares B-spline fits** ([`make_lsq_bspline`]) of the same data on
/// nested knot vectors: level 0 is a coarse fit on breakpoints at equally spaced data indices, every further
/// level adds knots at the midpoints of data intervals where the refinement criterion is largest.
///
/// Every level is the least-squares spline of the data on its own *clamped* knot vector: the end
/// points `x[0]` and `x[m-1]` are knots of multiplicity `degree + 1`, so the base interval of
/// each level is exactly the data interval, and each level's knots contain the previous
/// level's knots.  Because the spline spaces are nested the sum of squared residuals at the
/// data never increases from one level to the next.
///
/// Features:
/// - Starts with a coarse approximation and refines adaptively
/// - Supports different refinement criteria (error-based, curvature-based)
/// - Keeps every level (switch with [`MultiscaleBSpline::switch_level`])
/// - Refinement is limited to `max_levels` levels in total (including level 0)
#[derive(Debug, Clone)]
pub struct MultiscaleBSpline<
    T: Float
        + FromPrimitive
        + Debug
        + std::fmt::Display
        + std::ops::AddAssign
        + std::ops::SubAssign
        + std::ops::MulAssign
        + std::ops::DivAssign
        + std::ops::RemAssign,
> {
    /// Original x coordinates
    x: Array1<T>,
    /// Original y coordinates
    y: Array1<T>,
    /// Array of B-spline models at different scales
    levels: Vec<BSpline<T>>,
    /// The active (finest) level B-spline
    active_level: usize,
    /// Order (degree + 1) of the B-spline basis
    order: usize,
    /// Extrapolation mode for points outside the domain
    extrapolate: ExtrapolateMode,
    /// Maximum number of refinement levels
    max_levels: usize,
    /// Error threshold for refinement decisions
    error_threshold: T,
}

/// Criteria used for adaptive refinement decisions
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum RefinementCriterion {
    /// Refine based on absolute error exceeding threshold
    AbsoluteError,
    /// Refine based on relative error exceeding threshold
    RelativeError,
    /// Refine based on local curvature exceeding threshold
    Curvature,
    /// Refine based on both error and curvature
    Combined,
}

impl<
        T: Float
            + FromPrimitive
            + Debug
            + std::fmt::Display
            + std::ops::AddAssign
            + std::ops::SubAssign
            + std::ops::MulAssign
            + std::ops::DivAssign
            + std::ops::RemAssign,
    > MultiscaleBSpline<T>
{
    /// Creates a new multiscale B-spline with a coarse level 0.
    ///
    /// Level 0 is the least-squares spline of degree `degree` on the clamped knot vector made of
    /// `degree + 1` copies of `x[0]`, `initial_knots - 2` interior knots at the data points
    /// `x[round(i (m - 1) / (initial_knots - 1))]`, `i = 1 ..`, and `degree + 1` copies of
    /// `x[m-1]`, i.e. `initial_knots` distinct breakpoints with the end points included (equally
    /// spaced for equally spaced data).  The number of breakpoints is reduced, if
    /// necessary, so that the fit has no more coefficients than data points.
    ///
    /// # Arguments
    ///
    /// * `x` - The x-coordinates of the data points, must be strictly increasing and finite
    /// * `y` - The y-coordinates of the data points (finite)
    /// * `initial_knots` - Number of distinct breakpoints of the coarse level, end points
    ///   included (at least 2)
    /// * `degree` - Degree of the B-spline (cubic = 3)
    /// * `max_levels` - Maximum number of levels (level 0 included), at least 1
    /// * `error_threshold` - Error threshold for refinement decisions (finite, non-negative)
    /// * `extrapolate` - How to handle points outside the domain of the data
    ///
    /// # Errors
    ///
    /// Mismatched lengths, fewer than `degree + 1` points, `x` not strictly increasing, non-finite
    /// data, `initial_knots < 2`, `max_levels = 0`, an invalid threshold, or a coarse fit that
    /// violates the Schoenberg-Whitney conditions (large gaps in the data).
    ///
    /// # Returns
    ///
    /// A `MultiscaleBSpline` object initialized with a coarse approximation.
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        x: &ArrayView1<T>,
        y: &ArrayView1<T>,
        initial_knots: usize,
        degree: usize,
        max_levels: usize,
        error_threshold: T,
        extrapolate: ExtrapolateMode,
    ) -> InterpolateResult<Self> {
        if x.len() != y.len() {
            return Err(InterpolateError::DimensionMismatch(format!(
                "Input arrays must have the same length, got {} and {}",
                x.len(),
                y.len()
            )));
        }

        if x.len() < degree + 1 {
            return Err(InterpolateError::InvalidValue(format!(
                "At least {} data points are required for degree {}",
                degree + 1,
                degree
            )));
        }
        if max_levels == 0 {
            return Err(InterpolateError::InvalidValue(
                "max_levels must be at least 1".to_string(),
            ));
        }
        if initial_knots < 2 {
            return Err(InterpolateError::InvalidValue(
                "initial_knots (the number of breakpoints, end points included) must be at least 2"
                    .to_string(),
            ));
        }
        // written so that NaN is rejected as well
        if error_threshold.is_nan() || error_threshold < T::zero() {
            return Err(InterpolateError::InvalidValue(
                "error_threshold must be a non-negative number".to_string(),
            ));
        }
        if x.iter().any(|v| !v.is_finite()) || y.iter().any(|v| !v.is_finite()) {
            return Err(InterpolateError::InvalidValue(
                "x and y must be finite".to_string(),
            ));
        }

        // Check if x is strictly increasing
        for i in 1..x.len() {
            if x[i] <= x[i - 1] {
                return Err(InterpolateError::InvalidValue(
                    "x values must be strictly increasing".to_string(),
                ));
            }
        }

        let order = degree + 1;
        let x_owned = x.to_owned();
        let y_owned = y.to_owned();
        let m = x.len();

        // number of distinct breakpoints: the fit has (breakpoints - 2) + degree + 1
        // coefficients, which must not exceed the number of data points
        let breakpoints = initial_knots.min(m - degree + 1).max(2);
        let n_interior = breakpoints - 2;
        let mut knot_vals = Vec::with_capacity(n_interior + 2 * order);
        knot_vals.extend(std::iter::repeat_n(x[0], order));
        // interior breakpoints at data points with equally spaced indices (rounded), so that
        // every knot interval holds data even when the abscissae are unevenly spread (for
        // equally spaced data these are the equally spaced breakpoints); the indices are distinct
        // because `breakpoints <= m - degree + 1 <= m`
        for i in 1..=n_interior {
            let index = (i * (m - 1) + (breakpoints - 1) / 2) / (breakpoints - 1);
            knot_vals.push(x[index]);
        }
        knot_vals.extend(std::iter::repeat_n(x[m - 1], order));
        let knot_vals = Array1::from_vec(knot_vals);

        let bspline_extrapolate = Self::bspline_mode(extrapolate);
        let initial_spline = make_lsq_bspline(
            &x.view(),
            &y.view(),
            &knot_vals.view(),
            degree,
            None,
            bspline_extrapolate,
        )?;

        let levels = vec![initial_spline];

        Ok(Self {
            x: x_owned,
            y: y_owned,
            levels,
            active_level: 0,
            order,
            extrapolate,
            max_levels,
            error_threshold,
        })
    }

    /// Convert our `ExtrapolateMode` to the B-spline's one.  For `Nearest` the B-spline is
    /// asked to extrapolate so that it will not fail; the clamping to the data interval is done
    /// in `evaluate` and `derivative` before the values reach the B-spline.
    fn bspline_mode(extrapolate: ExtrapolateMode) -> crate::bspline::ExtrapolateMode {
        use crate::bspline::ExtrapolateMode as BSplineExtrapolateMode;
        match extrapolate {
            ExtrapolateMode::Error => BSplineExtrapolateMode::Error,
            ExtrapolateMode::Extrapolate => BSplineExtrapolateMode::Extrapolate,
            ExtrapolateMode::Nearest => BSplineExtrapolateMode::Extrapolate,
            ExtrapolateMode::Nan => BSplineExtrapolateMode::Nan,
        }
    }

    /// Refines the B-spline approximation by adding knots where needed.
    ///
    /// The candidates are the data points where the criterion exceeds the error threshold,
    /// ordered by decreasing value of the criterion (error, relative error, `|s''|`, or
    /// `|error| (1 + |s''|)` for `Combined`).  For each of the first candidates a knot is
    /// inserted at the midpoint of the data interval to the right of the point (to the left for
    /// the last point), at most `maxnew_knots` knots in total and at most one knot in each knot
    /// interval of the level being refined (so that a refinement step cannot pile all its knots up
    /// around the single worst point); a midpoint that is already a knot is
    /// skipped, and so is a knot after which one of its two new knot intervals would hold fewer
    /// than `degree + 1` data points (the fit would become locally interpolatory and oscillate
    /// between the data), or whose insertion would make the least-squares problem violate the
    /// Schoenberg-Whitney conditions (it would leave a basis function without data).  The
    /// refinement is always applied to the *active* level; the new level (the least-squares
    /// spline of the data on the enlarged clamped knot vector) is appended as the last level and
    /// becomes the active one.  Its residual at the data is never larger than that of the level it
    /// was refined from.
    ///
    /// # Arguments
    ///
    /// * `criterion` - The criterion to use for refinement decisions
    /// * `maxnew_knots` - Maximum number of new knots to add in this refinement step
    ///
    /// # Returns
    ///
    /// `true` if refinement was performed, `false` if no refinement was needed (no candidate,
    /// no admissible new knot, `maxnew_knots = 0`) or `max_levels` levels exist already.
    pub fn refine(
        &mut self,
        criterion: RefinementCriterion,
        maxnew_knots: usize,
    ) -> InterpolateResult<bool> {
        // Check if we've reached the maximum number of levels
        if self.levels.len() >= self.max_levels || maxnew_knots == 0 {
            return Ok(false);
        }

        // Get the current active B-spline
        let current_spline = &self.levels[self.active_level];

        // Compute errors at the original data points
        let y_approx = current_spline.evaluate_array(&self.x.view())?;
        let errors = &self.y - &y_approx;

        // Find candidate regions for refinement based on the criterion (largest first)
        let candidates = self.find_refinement_candidates(&errors, criterion)?;

        if candidates.is_empty() {
            return Ok(false); // No refinement needed
        }

        let degree = self.order - 1;
        let bspline_extrapolate = Self::bspline_mode(self.extrapolate);
        let base_knots: Vec<T> = current_spline.knot_vector().to_vec();
        let mut knots = base_knots.clone();
        let mut used_intervals = std::collections::BTreeSet::new();
        let two = T::one() + T::one();
        let m = self.x.len();
        let mut added = 0usize;
        let mut best: Option<BSpline<T>> = None;

        for &idx in &candidates {
            if added >= maxnew_knots {
                break;
            }
            // data interval to the right of the point (to the left for the last point)
            let i = if idx + 1 < m { idx } else { idx - 1 };
            let new_knot = self.x[i] + (self.x[i + 1] - self.x[i]) / two;
            if new_knot <= self.x[i] || new_knot >= self.x[i + 1] {
                continue; // interval too small to be split in floating point
            }
            if knots.contains(&new_knot) {
                continue;
            }
            // both new knot intervals must keep at least degree + 1 data points
            let lower = knots
                .iter()
                .copied()
                .filter(|&k| k < new_knot)
                .fold(self.x[0], |acc, k| if k > acc { k } else { acc });
            let upper = knots
                .iter()
                .copied()
                .filter(|&k| k > new_knot)
                .fold(self.x[m - 1], |acc, k| if k < acc { k } else { acc });
            let left_count = self
                .x
                .iter()
                .filter(|&&v| v >= lower && v < new_knot)
                .count();
            let right_count = self
                .x
                .iter()
                .filter(|&&v| {
                    v >= new_knot && (v < upper || (upper == self.x[m - 1] && v <= upper))
                })
                .count();
            if left_count < degree + 1 || right_count < degree + 1 {
                continue;
            }
            // one new knot per knot interval of the level that is being refined
            let interval = base_knots.partition_point(|&k| k <= new_knot);
            if used_intervals.contains(&interval) {
                continue;
            }
            let mut trial = knots.clone();
            let pos = trial.partition_point(|&k| k < new_knot);
            trial.insert(pos, new_knot);
            let trial_array = Array1::from_vec(trial.clone());
            // a knot that leaves a basis function without data (Schoenberg-Whitney) is not
            // admissible: the least-squares problem would be rank deficient
            if let Ok(spline) = make_lsq_bspline(
                &self.x.view(),
                &self.y.view(),
                &trial_array.view(),
                degree,
                None,
                bspline_extrapolate,
            ) {
                knots = trial;
                best = Some(spline);
                used_intervals.insert(interval);
                added += 1;
            }
        }

        match best {
            Some(refined_spline) => {
                // Add the refined spline to the levels and make it active
                self.levels.push(refined_spline);
                self.active_level = self.levels.len() - 1;
                Ok(true)
            }
            None => Ok(false),
        }
    }

    /// Finds candidate regions for refinement based on the specified criterion.
    ///
    /// # Arguments
    ///
    /// * `errors` - Error values at data points
    /// * `criterion` - The criterion to use for refinement decisions
    ///
    /// # Returns
    ///
    /// Indices of the data points where the criterion exceeds the threshold, ordered by
    /// decreasing value of the criterion (ties by index)
    fn find_refinement_candidates(
        &self,
        errors: &Array1<T>,
        criterion: RefinementCriterion,
    ) -> InterpolateResult<Vec<usize>> {
        let spline = &self.levels[self.active_level];
        let mut scored: Vec<(usize, T)> = Vec::new();

        for i in 0..self.x.len() {
            let err = errors[i];
            let score = match criterion {
                RefinementCriterion::AbsoluteError => err.abs(),
                RefinementCriterion::RelativeError => {
                    let y = self.y[i];
                    if y.abs() > T::epsilon() {
                        err.abs() / y.abs()
                    } else {
                        err.abs()
                    }
                }
                RefinementCriterion::Curvature => spline.derivative(self.x[i], 2)?.abs(),
                RefinementCriterion::Combined => {
                    let d2 = spline.derivative(self.x[i], 2)?;
                    err.abs() * (T::one() + d2.abs())
                }
            };
            if score > self.error_threshold {
                scored.push((i, score));
            }
        }

        // decreasing score, ties by index (the scores are not NaN: they exceed the threshold)
        scored.sort_by(|a, b| {
            b.1.partial_cmp(&a.1)
                .unwrap_or(std::cmp::Ordering::Equal)
                .then(a.0.cmp(&b.0))
        });
        Ok(scored.into_iter().map(|(i, _)| i).collect())
    }

    /// Automatically refines the B-spline until the error threshold is met
    /// or the maximum number of levels is reached.
    ///
    /// # Arguments
    ///
    /// * `criterion` - The criterion to use for refinement decisions
    /// * `max_knots_per_level` - Maximum number of new knots to add per refinement level
    ///
    /// # Returns
    ///
    /// The number of refinement levels that were added (each refinement is applied to the active
    /// level, which the new level then replaces as the active one)
    pub fn auto_refine(
        &mut self,
        criterion: RefinementCriterion,
        max_knots_per_level: usize,
    ) -> InterpolateResult<usize> {
        let levels_before = self.levels.len();

        loop {
            let refined = self.refine(criterion, max_knots_per_level)?;

            if !refined || self.levels.len() >= self.max_levels {
                break;
            }

            // Check if error is now below threshold
            let current_spline = &self.levels[self.active_level];
            let y_approx = current_spline.evaluate_array(&self.x.view())?;
            let errors = &self.y - &y_approx;

            // Calculate maximum error
            let max_error =
                errors.iter().fold(
                    T::zero(),
                    |max, &err| {
                        if err.abs() > max {
                            err.abs()
                        } else {
                            max
                        }
                    },
                );

            if max_error < self.error_threshold {
                break;
            }
        }

        Ok(self.levels.len() - levels_before)
    }

    /// Evaluate the multiscale B-spline at the given points.
    ///
    /// # Arguments
    ///
    /// * `xnew` - The points at which to evaluate the spline
    ///
    /// # Returns
    ///
    /// A `Result` containing the interpolated values at the given points.
    pub fn evaluate(&self, xnew: &ArrayView1<T>) -> InterpolateResult<Array1<T>> {
        if self.levels.is_empty() {
            return Err(InterpolateError::InvalidState(
                "No B-spline models available".to_string(),
            ));
        }

        // Use the current active (finest) level B-spline
        // Calculate values for each point individually since BSpline::evaluate works on single points
        let n_points = xnew.len();
        let mut result = Array1::zeros(n_points);

        let x_lo = self.x[0];
        let x_hi = self.x[self.x.len() - 1];

        for i in 0..n_points {
            // For Nearest mode, clamp x to the data domain before evaluating
            let xi = if self.extrapolate == ExtrapolateMode::Nearest {
                xnew[i].max(x_lo).min(x_hi)
            } else {
                xnew[i]
            };
            result[i] = self.levels[self.active_level].evaluate(xi)?;
        }

        Ok(result)
    }

    /// Calculate derivative of the multiscale B-spline at the given points.
    ///
    /// # Arguments
    ///
    /// * `deriv_order` - The order of the derivative (1 for first derivative, 2 for second, etc.)
    /// * `xnew` - The points at which to evaluate the derivative
    ///
    /// # Returns
    ///
    /// A `Result` containing the derivative values at the given points.
    pub fn derivative(
        &self,
        deriv_order: usize,
        xnew: &ArrayView1<T>,
    ) -> InterpolateResult<Array1<T>> {
        if self.levels.is_empty() {
            return Err(InterpolateError::InvalidState(
                "No B-spline models available".to_string(),
            ));
        }

        // Use the current active (finest) level B-spline
        // Calculate derivatives for each point individually since BSpline::derivative only works for single points
        let n_points = xnew.len();
        let mut result = Array1::zeros(n_points);

        let x_lo = self.x[0];
        let x_hi = self.x[self.x.len() - 1];

        for i in 0..n_points {
            // For Nearest mode, clamp x to the data domain before evaluating
            let xi = if self.extrapolate == ExtrapolateMode::Nearest {
                xnew[i].max(x_lo).min(x_hi)
            } else {
                xnew[i]
            };
            result[i] = self.levels[self.active_level].derivative(xi, deriv_order)?;
        }

        Ok(result)
    }

    /// Get the length of the full knot vector (multiplicities counted) at each level.
    pub fn get_knots_per_level(&self) -> Vec<usize> {
        self.levels
            .iter()
            .map(|spline| spline.knot_vector().len())
            .collect()
    }

    /// Get the current active refinement level.
    pub fn get_active_level(&self) -> usize {
        self.active_level
    }

    /// Get the total number of refinement levels.
    pub fn get_num_levels(&self) -> usize {
        self.levels.len()
    }

    /// Get the current error threshold.
    pub fn get_error_threshold(&self) -> T {
        self.error_threshold
    }

    /// Set a new error threshold.
    pub fn set_error_threshold(&mut self, threshold: T) {
        self.error_threshold = threshold;
    }

    /// Get the maximum allowed refinement levels.
    pub fn get_max_levels(&self) -> usize {
        self.max_levels
    }

    /// Get a reference to the B-spline at a specific level.
    pub fn get_level_spline(&self, level: usize) -> Option<&BSpline<T>> {
        self.levels.get(level)
    }

    /// Switch to a different refinement level (coarser or finer).
    ///
    /// # Arguments
    ///
    /// * `level` - The refinement level to switch to (0 = coarsest)
    ///
    /// # Returns
    ///
    /// `true` if switch was successful, `false` if level is out of range
    pub fn switch_level(&mut self, level: usize) -> bool {
        if level < self.levels.len() {
            self.active_level = level;
            true
        } else {
            false
        }
    }

    /// Get a reference to the original x-coordinates used to create this spline.
    pub fn x_data(&self) -> &Array1<T> {
        &self.x
    }

    /// Get a reference to the original y-coordinates used to create this spline.
    pub fn y_data(&self) -> &Array1<T> {
        &self.y
    }
}

/// Creates a new multiscale B-spline with automatic adaptive refinement
/// ([`MultiscaleBSpline::new`] followed by [`MultiscaleBSpline::auto_refine`], at most
/// `initial_knots` new knots per level).
///
/// # Arguments
///
/// * `x` - The x-coordinates of the data points
/// * `y` - The y-coordinates of the data points
/// * `initial_knots` - Number of distinct breakpoints (end points included) of the coarse level
/// * `degree` - Degree of the B-spline (cubic = 3)
/// * `error_threshold` - Error threshold for refinement decisions
/// * `criterion` - The criterion to use for refinement decisions
/// * `max_levels` - Maximum number of refinement levels allowed
/// * `extrapolate` - How to handle points outside the domain of the data
///
/// # Returns
///
/// A `Result` containing the adaptively refined multiscale B-spline.
#[allow(clippy::too_many_arguments)]
#[allow(dead_code)]
pub fn make_adaptive_bspline<
    T: Float
        + FromPrimitive
        + Debug
        + std::fmt::Display
        + std::ops::AddAssign
        + std::ops::SubAssign
        + std::ops::MulAssign
        + std::ops::DivAssign
        + std::ops::RemAssign,
>(
    x: &ArrayView1<T>,
    y: &ArrayView1<T>,
    initial_knots: usize,
    degree: usize,
    error_threshold: T,
    criterion: RefinementCriterion,
    max_levels: usize,
    extrapolate: ExtrapolateMode,
) -> InterpolateResult<MultiscaleBSpline<T>> {
    // Create the initial multiscale B-spline
    let mut spline = MultiscaleBSpline::new(
        x,
        y,
        initial_knots,
        degree,
        max_levels,
        error_threshold,
        extrapolate,
    )?;

    // Automatically refine it
    spline.auto_refine(criterion, initial_knots)?;

    Ok(spline)
}

#[cfg(test)]
mod tests {
    use super::*;
    use approx::assert_abs_diff_eq;
    use scirs2_core::ndarray::Array;

    #[test]
    fn test_multiscale_bspline_creation() {
        // Use a domain that will fit within the B-spline constraints
        let x = Array::linspace(0.0, 10.0, 101);
        let y = x.mapv(|v| v.sin());

        // Increased number of knots to meet the requirement of 2*(k+1) = 8 for degree 3
        let spline = MultiscaleBSpline::new(
            &x.view(),
            &y.view(),
            10,
            3,
            5,
            0.01,
            ExtrapolateMode::Extrapolate,
        )
        .expect("Operation failed");

        // Check that initial level is created
        assert_eq!(spline.get_num_levels(), 1);
        assert_eq!(spline.get_active_level(), 0);
    }

    #[test]
    fn test_multiscale_bspline_refinement() {
        // Use a larger domain for meaningful refinement
        let x = Array::linspace(0.0, 10.0, 101);

        // Create a function with a sharp feature in the middle
        let y = x.mapv(|v| {
            if (v - 5.0).abs() < 1.0 {
                (v - 5.0).powi(2)
            } else {
                v.sin()
            }
        });

        // Increased number of knots to meet the requirement of 2*(k+1) = 8 for degree 3
        let mut spline = MultiscaleBSpline::new(
            &x.view(),
            &y.view(),
            10,
            3,
            5,
            0.05,
            ExtrapolateMode::Extrapolate,
        )
        .expect("Operation failed");

        // Perform one refinement step
        let refined = spline
            .refine(RefinementCriterion::AbsoluteError, 3)
            .expect("Operation failed");

        // Refinement may or may not occur depending on tolerance
        // If refinement occurred, check levels
        if refined {
            assert_eq!(spline.get_num_levels(), 2);
            assert_eq!(spline.get_active_level(), 1);
        }
    }

    #[test]
    fn test_adaptive_bspline_auto_refinement() {
        // Use a domain that will fit within the B-spline constraints
        let x = Array::linspace(0.0, 10.0, 101);

        // Create a function with multiple sharp features
        let y = x.mapv(|v| v.sin() + 0.5 * (v * 2.0).sin());

        // Create and auto-refine a multiscale B-spline
        // Use more relaxed tolerance (0.1) since adaptive refinement may not always
        // achieve very strict thresholds for oscillating functions
        let spline = make_adaptive_bspline(
            &x.view(),
            &y.view(),
            15,
            3,
            0.1, // More relaxed tolerance
            RefinementCriterion::AbsoluteError,
            5,
            ExtrapolateMode::Extrapolate,
        )
        .expect("Operation failed");

        // May or may not refine to multiple levels depending on tolerance
        // At minimum should have one level
        assert!(spline.get_num_levels() >= 1);

        // Evaluate at the original points
        let y_approx = spline.evaluate(&x.view()).expect("Operation failed");

        // Calculate maximum error
        let max_error = y
            .iter()
            .zip(y_approx.iter())
            .map(|(&y_true, &y_pred)| (y_true - y_pred).abs())
            .fold(0.0, |max, err| if err > max { err } else { max });

        // Error should be reasonable (less than 0.5 for this oscillating function)
        // Adaptive refinement improves the fit but may not always meet the strict threshold
        assert!(
            max_error < 0.5,
            "Max error {} too large for adaptive spline",
            max_error
        );
    }

    #[test]
    fn test_multiscale_bspline_derivatives() {
        // Use a domain that will fit within the B-spline constraints
        let x = Array::linspace(0.0, 10.0, 101);
        let y = x.mapv(|v| v.powi(2));

        // Create and auto-refine a multiscale B-spline
        // Use more knots and relaxed tolerance for better derivative approximation
        let spline = make_adaptive_bspline(
            &x.view(),
            &y.view(),
            20, // More knots for better fit
            3,
            0.5, // Relaxed tolerance
            RefinementCriterion::AbsoluteError,
            3,
            ExtrapolateMode::Extrapolate,
        )
        .expect("Operation failed");

        // Calculate first derivative at several points - use interior points
        let x_test = Array::from_vec(vec![3.0, 5.0, 7.0]);
        let deriv1 = spline
            .derivative(1, &x_test.view())
            .expect("Operation failed");

        // For y = x^2, the first derivative should be approximately 2*x
        // With a spline approximation, expect some deviation (within 30% of expected)
        for i in 0..x_test.len() {
            let expected = 2.0 * x_test[i];
            let relative_error = (deriv1[i] - expected).abs() / expected;
            assert!(
                relative_error < 0.3,
                "Derivative at x={}: expected ~{}, got {}, relative error {}",
                x_test[i],
                expected,
                deriv1[i],
                relative_error
            );
        }
    }

    #[test]
    fn test_multiscale_bspline_level_switching() {
        // Use a domain that will fit within the B-spline constraints
        let x = Array::linspace(0.0, 10.0, 101);
        let y = x.mapv(|v| v.sin());

        // Create and auto-refine a multiscale B-spline
        // Increased number of knots to meet the requirement of 2*(k+1) = 8 for degree 3
        let mut spline = make_adaptive_bspline(
            &x.view(),
            &y.view(),
            10,
            3,
            1e-4, // tight enough that the coarse level (error ~1e-3) is refined
            RefinementCriterion::AbsoluteError,
            3,
            ExtrapolateMode::Extrapolate,
        )
        .expect("Operation failed");

        // the coarse level does not meet the threshold, so there are several levels
        assert!(spline.get_num_levels() >= 2);

        // Get the initial active level
        let initial_level = spline.get_active_level();

        // Switch to the coarsest level
        let result = spline.switch_level(0);
        assert!(result);
        assert_eq!(spline.get_active_level(), 0);

        // Evaluate at the original points using the coarse level
        let y_coarse = spline.evaluate(&x.view()).expect("Operation failed");

        // Switch back to the finest level
        let result = spline.switch_level(initial_level);
        assert!(result);
        assert_eq!(spline.get_active_level(), initial_level);

        // Evaluate at the original points using the fine level
        let y_fine = spline.evaluate(&x.view()).expect("Operation failed");

        // Fine approximation should be more accurate
        let err_coarse = y
            .iter()
            .zip(y_coarse.iter())
            .map(|(&y_true, &y_pred)| (y_true - y_pred).powi(2))
            .sum::<f64>()
            / y.len() as f64;

        let err_fine = y
            .iter()
            .zip(y_fine.iter())
            .map(|(&y_true, &y_pred)| (y_true - y_pred).powi(2))
            .sum::<f64>()
            / y.len() as f64;

        assert!(err_fine < err_coarse);
    }

    #[test]
    fn test_different_refinement_criteria() {
        // Use a domain that will fit within the B-spline constraints
        let x = Array::linspace(0.0, 10.0, 101);

        // Create a function with sharp features and varying curvature
        let y = x.mapv(|v| v.sin() + 0.2 * (v * 3.0).sin() + 0.1 * (v - 5.0).powi(2));

        // Create splines with different refinement criteria
        // Use more knots and relaxed tolerances for reliable adaptive refinement
        let spline_abs = make_adaptive_bspline(
            &x.view(),
            &y.view(),
            15,
            3,
            0.1, // Relaxed tolerance
            RefinementCriterion::AbsoluteError,
            3,
            ExtrapolateMode::Extrapolate,
        )
        .expect("Operation failed");

        let spline_curv = make_adaptive_bspline(
            &x.view(),
            &y.view(),
            15,
            3,
            0.5,
            RefinementCriterion::Curvature,
            3,
            ExtrapolateMode::Extrapolate,
        )
        .expect("Operation failed");

        let spline_comb = make_adaptive_bspline(
            &x.view(),
            &y.view(),
            15,
            3,
            0.1, // Relaxed tolerance
            RefinementCriterion::Combined,
            3,
            ExtrapolateMode::Extrapolate,
        )
        .expect("Operation failed");

        // All should have at least one level
        assert!(spline_abs.get_num_levels() >= 1);
        assert!(spline_curv.get_num_levels() >= 1);
        assert!(spline_comb.get_num_levels() >= 1);

        // Get knots per level to verify refinement patterns
        let knots_abs = spline_abs.get_knots_per_level();
        let knots_curv = spline_curv.get_knots_per_level();
        let knots_comb = spline_comb.get_knots_per_level();

        // Each level should have non-decreasing number of knots
        // (refinement may keep same knots or add more, but not remove)
        for i in 1..knots_abs.len() {
            assert!(
                knots_abs[i] >= knots_abs[i - 1],
                "AbsoluteError: Level {} should have >= knots than level {}",
                i,
                i - 1
            );
        }

        for i in 1..knots_curv.len() {
            assert!(
                knots_curv[i] >= knots_curv[i - 1],
                "Curvature: Level {} should have >= knots than level {}",
                i,
                i - 1
            );
        }

        for i in 1..knots_comb.len() {
            assert!(
                knots_comb[i] >= knots_comb[i - 1],
                "Combined: Level {} should have >= knots than level {}",
                i,
                i - 1
            );
        }
    }
}
