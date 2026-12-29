//! Incremental Cointegration Testing for Streaming VAR Models
//!
//! Implements an online Johansen trace test over a rolling window of
//! multivariate observations.  The Johansen test determines the number of
//! long-run cointegrating relationships among a set of I(1) time series.
//!
//! # Algorithm
//!
//! 1. Buffer observations up to `window_size`.
//! 2. Every `test_frequency` updates run the trace test on the current window:
//!    a. Build the VECM differenced system `ΔY` and the lagged level `Y_{-1}` with a constant.
//!    b. Partial out the short-run dynamics (lags 1 … p-1) via OLS residuals.
//!    c. Compute eigenvalues of the reduced-rank regression matrix via
//!       the generalized eigenvalue problem of the sample canonical correlations.
//!    d. Form the trace statistic and compare to tabulated 5% critical values.
//!
//! # Reference
//!
//! Johansen, S. (1991). "Estimation and Hypothesis Testing of Cointegration
//! Vectors in Gaussian Vector Autoregressive Models." *Econometrica*, 59(6),
//! 1551–1580.

use crate::error::{Result, TimeSeriesError};
use scirs2_core::ndarray::{s, Array2};
use scirs2_core::numeric::matrix_functions::symmetric_definite_eigen;

// ─────────────────────────────────────────────────────────────────────────────
// Configuration
// ─────────────────────────────────────────────────────────────────────────────

/// Configuration for [`StreamingCointegrationTester`].
#[non_exhaustive]
#[derive(Debug, Clone)]
pub struct StreamingCointegrationConfig {
    /// Rolling window size (number of observations). Default: `200`.
    pub window_size: usize,
    /// Significance level for hypothesis tests. Default: `0.05`.
    pub significance: f64,
    /// VAR lag order p (VECM uses lags 1 … p-1). Default: `1`.
    pub lag_order: usize,
    /// Run the trace test every this many updates. Default: `10`.
    pub test_frequency: usize,
}

impl Default for StreamingCointegrationConfig {
    fn default() -> Self {
        Self {
            window_size: 200,
            significance: 0.05,
            lag_order: 1,
            test_frequency: 10,
        }
    }
}

// ─────────────────────────────────────────────────────────────────────────────
// Result
// ─────────────────────────────────────────────────────────────────────────────

/// Result of a single Johansen trace test.
#[derive(Debug, Clone)]
pub struct CointegrationTestResult {
    /// Estimated rank `r` (number of cointegrating vectors).
    pub n_cointegrating_vectors: usize,
    /// Trace statistic: `−T Σ_{i=r+1}^{p} ln(1 − λ_i)`.
    pub test_statistic: f64,
    /// 5 % critical value for the trace test at rank `r`.
    pub critical_value: f64,
    /// Estimated cointegrating vectors (columns of `β`): `[r × n_vars]`.
    pub cointegrating_vectors: Vec<Vec<f64>>,
    /// Whether the null hypothesis of no cointegration is rejected.
    pub is_cointegrated: bool,
    /// Update count at which this test was run.
    pub timestamp: usize,
}

// ─────────────────────────────────────────────────────────────────────────────
// StreamingCointegrationTester
// ─────────────────────────────────────────────────────────────────────────────

/// Incrementally tests for cointegration in a stream of multivariate
/// observations.
pub struct StreamingCointegrationTester {
    config: StreamingCointegrationConfig,
    /// Rolling buffer: at most `window_size` rows, each of length `n_vars`.
    buffer: Vec<Vec<f64>>,
    n_vars: usize,
    n_updates: usize,
    results: Vec<CointegrationTestResult>,
}

impl StreamingCointegrationTester {
    /// Create a new tester for a `n_vars`-dimensional series.
    ///
    /// # Errors
    ///
    /// Returns [`TimeSeriesError::InvalidInput`] when `n_vars` is zero.
    pub fn new(n_vars: usize, config: StreamingCointegrationConfig) -> Result<Self> {
        if n_vars == 0 {
            return Err(TimeSeriesError::InvalidInput(
                "n_vars must be at least 1".into(),
            ));
        }
        Ok(Self {
            config,
            buffer: Vec::new(),
            n_vars,
            n_updates: 0,
            results: Vec::new(),
        })
    }

    /// Add one multivariate observation and (possibly) run the trace test.
    ///
    /// Returns `Some(result)` if the test was executed, otherwise `None`.
    ///
    /// # Errors
    ///
    /// Returns [`TimeSeriesError::InvalidInput`] when `observation` has wrong
    /// length.
    pub fn update(&mut self, observation: &[f64]) -> Result<Option<CointegrationTestResult>> {
        if observation.len() != self.n_vars {
            return Err(TimeSeriesError::InvalidInput(format!(
                "observation length {} != n_vars {}",
                observation.len(),
                self.n_vars,
            )));
        }
        // Rolling window
        if self.buffer.len() >= self.config.window_size {
            self.buffer.remove(0);
        }
        self.buffer.push(observation.to_vec());
        self.n_updates += 1;

        // Only test once window is full and on schedule
        let min_obs = self.config.lag_order + self.n_vars + 2;
        if self.buffer.len() < min_obs {
            return Ok(None);
        }
        if self.n_updates % self.config.test_frequency != 0 {
            return Ok(None);
        }

        let result = self.johansen_trace_test(&self.buffer);
        self.results.push(result.clone());
        Ok(Some(result))
    }

    /// All test results computed so far.
    pub fn results(&self) -> &[CointegrationTestResult] {
        &self.results
    }

    /// Most recent cointegrating vectors, if any test has been run and found
    /// cointegration.
    pub fn latest_vectors(&self) -> Option<&[Vec<f64>]> {
        self.results
            .last()
            .filter(|r| r.is_cointegrated)
            .map(|r| r.cointegrating_vectors.as_slice())
    }

    // ─── Johansen trace test ─────────────────────────────────────────────────

    /// Full Johansen trace test on the supplied window.
    fn johansen_trace_test(&self, data: &[Vec<f64>]) -> CointegrationTestResult {
        let t = data.len();
        let n = self.n_vars;
        let lag = self.config.lag_order;
        let timestamp = self.n_updates;

        if t <= lag + 1 || n == 0 {
            return self.degenerate_result(timestamp);
        }

        let (eigenvalues, evectors) = Self::reduced_rank_regression(data, lag);

        // Trace statistic for H_0: rank ≤ r  vs  H_1: rank > r
        // Use sequential testing: find smallest r where we fail to reject.
        let t_eff = (t - lag.max(1)) as f64;
        let mut r_hat = 0_usize;
        let mut trace_stat = 0.0_f64;
        let mut crit_val = 0.0_f64;

        // Compute full trace statistic first (r=0)
        let full_trace: f64 = eigenvalues
            .iter()
            .map(|&lam| -t_eff * (1.0 - lam.min(1.0 - 1e-12).max(1e-12)).ln())
            .sum();

        trace_stat = full_trace;
        crit_val = Self::critical_value(n, 0);

        // Sequential downward trace test
        let mut running_trace = full_trace;
        for r in 0..n {
            let cv = Self::critical_value(n, r);
            if running_trace <= cv {
                r_hat = r;
                crit_val = cv;
                trace_stat = running_trace;
                break;
            }
            if r < n {
                let lam_r = eigenvalues.get(r).copied().unwrap_or(0.0);
                let contribution = -t_eff * (1.0 - lam_r.min(1.0 - 1e-12).max(1e-12)).ln();
                running_trace -= contribution;
                if r + 1 == n {
                    r_hat = n;
                    crit_val = Self::critical_value(n, n - 1);
                    trace_stat = running_trace;
                }
            }
        }

        let is_cointegrated = r_hat > 0;

        // Collect cointegrating vectors (first r_hat eigenvectors)
        let cointegrating_vectors: Vec<Vec<f64>> = evectors.into_iter().take(r_hat).collect();

        CointegrationTestResult {
            n_cointegrating_vectors: r_hat,
            test_statistic: trace_stat,
            critical_value: crit_val,
            cointegrating_vectors,
            is_cointegrated,
            timestamp,
        }
    }

    /// Degenerate result when there is insufficient data.
    fn degenerate_result(&self, timestamp: usize) -> CointegrationTestResult {
        CointegrationTestResult {
            n_cointegrating_vectors: 0,
            test_statistic: 0.0,
            critical_value: Self::critical_value(self.n_vars, 0),
            cointegrating_vectors: vec![],
            is_cointegrated: false,
            timestamp,
        }
    }

    // ─── Reduced rank regression ─────────────────────────────────────────────

    /// Eigenvalues and eigenvectors of Johansen's reduced rank regression with a constant in
    /// the cointegration relations only (the first `lag - 1` lagged differences are partialled out).
    ///
    /// Returns `(eigenvalues, eigenvectors)` where eigenvalues are in
    /// *descending* order and eigenvectors have one entry per variable.
    fn reduced_rank_regression(data: &[Vec<f64>], lag: usize) -> (Vec<f64>, Vec<Vec<f64>>) {
        let n = data[0].len();
        Self::canonical_correlations(data, lag.max(1))
            .unwrap_or_else(|| (vec![0.0; n], vec![vec![0.0; n]; n]))
    }

    /// `None` if the window is too short or a matrix of moments is singular
    fn canonical_correlations(data: &[Vec<f64>], lag: usize) -> Option<(Vec<f64>, Vec<Vec<f64>>)> {
        let n = data[0].len();
        let t_eff = data.len().checked_sub(lag).filter(|t| *t > n * lag)?;
        let difference = |time: usize, j: usize| data[time][j] - data[time - 1][j];
        let mut r0 = Array2::from_shape_fn((t_eff, n), |(s, j)| difference(s + lag, j));
        // The critical values are those with a constant in the cointegration relations.
        let mut r1 = Array2::from_shape_fn((t_eff, n + 1), |(s, j)| {
            data[s + lag - 1].get(j).copied().unwrap_or(1.0)
        });
        if lag > 1 {
            // Residuals of the regression on the lagged differences
            let lagged = Array2::from_shape_fn((t_eff, n * (lag - 1)), |(s, k)| {
                difference(s + lag - 1 - k / n, k % n)
            });
            let (u, sizes, _) = scirs2_linalg::svd(&lagged.view(), false, None).ok()?;
            let rank = sizes.iter().filter(|x| **x > 1e-12 * sizes[0]).count();
            let u = u.slice(s![.., ..rank]);
            r0 = &r0 - &u.dot(&u.t().dot(&r0));
            r1 = &r1 - &u.dot(&u.t().dot(&r1));
        }

        // S01' S00^-1 S01 v = λ S11 v
        let s00 = r0.t().dot(&r0);
        let s01 = r0.t().dot(&r1);
        let s11 = r1.t().dot(&r1);
        let solved = scirs2_linalg::solve_multiple(&s00.view(), &s01.view(), None).ok()?;
        let (values, vectors) =
            symmetric_definite_eigen(&s01.t().dot(&solved).view(), &s11.view()).ok()?;
        let largest = |k: usize| values[k].clamp(0.0, 1.0 - 1e-12);
        Some((
            (1..=n).rev().map(largest).collect(),
            (1..=n)
                .rev()
                .map(|k| vectors.column(k).iter().take(n).copied().collect())
                .collect(),
        ))
    }

    // ─── Critical value table ─────────────────────────────────────────────────

    /// Tabulated 5 % critical values for the Johansen trace test with a constant in the
    /// cointegration relations.
    ///
    /// They depend on `n_vars - rank` only. Source: MacKinnon, Haug & Michelis (1999), Case II;
    /// above ten variables the values are continued with a constant second difference.
    pub fn critical_value(n_vars: usize, rank: usize) -> f64 {
        const CV: [f64; 10] = [
            9.164546, 20.26184, 35.19275, 54.07904, 76.97277, 103.8473, 134.6780, 169.5991,
            208.4374, 251.2650,
        ];
        let free = n_vars.saturating_sub(rank).max(1);
        match CV.get(free - 1) {
            Some(value) => *value,
            None => {
                let further = (free - CV.len()) as f64;
                CV[9] + further * (CV[9] - CV[8]) + 2.0 * further * (further + 1.0)
            }
        }
    }
}

// ─────────────────────────────────────────────────────────────────────────────
// Tests
// ─────────────────────────────────────────────────────────────────────────────

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_config_default() {
        let cfg = StreamingCointegrationConfig::default();
        assert_eq!(cfg.window_size, 200);
        assert!((cfg.significance - 0.05).abs() < 1e-12);
        assert_eq!(cfg.lag_order, 1);
        assert_eq!(cfg.test_frequency, 10);
    }

    #[test]
    fn test_returns_none_before_window_filled() {
        let cfg = StreamingCointegrationConfig {
            window_size: 50,
            test_frequency: 10,
            ..Default::default()
        };
        let mut tester = StreamingCointegrationTester::new(2, cfg).expect("new should succeed");
        // Only 5 observations – far below minimum
        for i in 0..5 {
            let obs = vec![i as f64, i as f64 * 1.5];
            let res = tester.update(&obs).expect("update should succeed");
            assert!(res.is_none(), "should be None before window filled");
        }
    }

    #[test]
    fn test_results_grows_after_test_frequency() {
        let cfg = StreamingCointegrationConfig {
            window_size: 50,
            test_frequency: 10,
            lag_order: 1,
            ..Default::default()
        };
        let mut tester = StreamingCointegrationTester::new(2, cfg).expect("new should succeed");
        // Feed 50 observations
        for i in 0..50 {
            let obs = vec![i as f64, i as f64 + 0.1];
            let _ = tester.update(&obs).expect("update should succeed");
        }
        // Should have run the test at some point
        assert!(
            tester.results().len() > 0,
            "should have at least one result"
        );
    }

    #[test]
    fn test_wrong_obs_dim_error() {
        let cfg = StreamingCointegrationConfig::default();
        let mut tester = StreamingCointegrationTester::new(2, cfg).expect("new should succeed");
        let obs = vec![1.0, 2.0, 3.0]; // wrong: 3 instead of 2
        assert!(tester.update(&obs).is_err());
    }

    #[test]
    fn test_critical_values_positive() {
        for n in 1..=5 {
            for r in 0..n {
                let cv = StreamingCointegrationTester::critical_value(n, r);
                assert!(cv > 0.0, "CV({n},{r}) should be positive, got {cv}");
            }
        }
    }

    #[test]
    fn test_critical_values_decreasing_with_rank() {
        // Higher rank → smaller critical value (fewer free parameters)
        for n in 2..=5 {
            let cv0 = StreamingCointegrationTester::critical_value(n, 0);
            let cv1 = StreamingCointegrationTester::critical_value(n, 1);
            assert!(cv0 > cv1, "CV({n},0)={cv0} should be > CV({n},1)={cv1}");
        }
    }

    #[test]
    fn test_single_var_returns_valid_result() {
        // For n_vars=1 the Johansen machinery runs but returns at most r=0
        // because you can't have more cointegrating vectors than variables - 1.
        // (rank r < n_vars always in the Johansen setup)
        let cfg = StreamingCointegrationConfig {
            window_size: 30,
            test_frequency: 10,
            lag_order: 1,
            ..Default::default()
        };
        let mut tester = StreamingCointegrationTester::new(1, cfg).expect("new should succeed");
        for i in 0..30 {
            let obs = vec![i as f64 * 0.5];
            let _ = tester.update(&obs).expect("update should succeed");
        }
        // At least one result should have been produced
        assert!(
            !tester.results().is_empty(),
            "should produce at least one test result"
        );
        // n_cointegrating_vectors <= n_vars (= 1) is always respected
        for res in tester.results() {
            assert!(
                res.n_cointegrating_vectors <= 1,
                "n_cointegrating_vectors={} > n_vars=1",
                res.n_cointegrating_vectors
            );
        }
    }
}
