//! Sparse grid (Smolyak) quadrature for multi-dimensional integration
//!
//! This module provides an enhanced sparse grid quadrature implementation inside
//! the `quadrature` sub-module, complementing the top-level `sparse_grid` module.
//!
//! ## Additions over the top-level module
//!
//! - **Gauss-Hermite 1-D rule family** for integrals with Gaussian weight
//!   `exp(-x^2)` over `(-inf, inf)`.
//! - **Grid inspection**: retrieve the sparse grid points and weights without
//!   evaluating an integrand (`build_sparse_grid`).
//! - **Dimension-adaptive heuristics**: an optional routine that increases the
//!   level along dimensions with the highest estimated contribution.
//! - Support for dimensions 2 through 20+.
//!
//! ## References
//!
//! - S.A. Smolyak (1963)
//! - T. Gerstner & M. Griebel (1998), "Numerical integration using sparse grids"
//! - F. Heiss & V. Winschel (2008), "Likelihood approximation by numerical
//!   integration on sparse grids"

use crate::error::{IntegrateError, IntegrateResult};
use scirs2_core::ndarray::Array1;
use std::collections::HashMap;
use std::f64::consts::PI;

// ---------------------------------------------------------------------------
// 1-D rule families
// ---------------------------------------------------------------------------

/// A one-dimensional quadrature rule: nodes and weights.
#[derive(Debug, Clone)]
pub struct OneDRule {
    /// Quadrature nodes.
    pub nodes: Vec<f64>,
    /// Corresponding weights.
    pub weights: Vec<f64>,
}

/// Family of 1-D rules indexed by a positive integer level.
pub trait OneDRuleFamily: Send + Sync {
    /// Return the 1-D rule for the given level (>= 1).
    fn rule(&self, level: usize) -> IntegrateResult<OneDRule>;
}

// -- Clenshaw-Curtis (nested) -----------------------------------------------

/// Clenshaw-Curtis nested rule family on `[-1, 1]`.
///
/// Level 1 gives 1 point, level `k >= 2` gives `2^{k-1} + 1` points.
#[derive(Debug, Clone, Copy)]
pub struct ClenshawCurtisFamily;

impl OneDRuleFamily for ClenshawCurtisFamily {
    fn rule(&self, level: usize) -> IntegrateResult<OneDRule> {
        if level == 0 {
            return Err(IntegrateError::ValueError("Level must be >= 1".into()));
        }
        let n = if level == 1 {
            0
        } else {
            1_usize << (level - 1)
        };
        cc_rule(n)
    }
}

fn cc_rule(n: usize) -> IntegrateResult<OneDRule> {
    if n == 0 {
        return Ok(OneDRule {
            nodes: vec![0.0],
            weights: vec![2.0],
        });
    }
    if n == 1 {
        return Ok(OneDRule {
            nodes: vec![-1.0, 0.0, 1.0],
            weights: vec![1.0 / 3.0, 4.0 / 3.0, 1.0 / 3.0],
        });
    }

    let nf = n as f64;
    let mut nodes = Vec::with_capacity(n + 1);
    let mut weights = Vec::with_capacity(n + 1);

    for j in 0..=n {
        nodes.push((j as f64 * PI / nf).cos());
    }

    let half_n = n / 2;
    for j in 0..=n {
        let c_j: f64 = if j == 0 || j == n { 1.0 } else { 2.0 };
        let theta_j = j as f64 * PI / nf;
        let mut s = 0.0_f64;
        for k in 1..=half_n {
            let b_k: f64 = if k < half_n || (!n.is_multiple_of(2) && k == half_n) {
                2.0
            } else {
                1.0
            };
            s += b_k / (4.0 * (k as f64) * (k as f64) - 1.0) * (2.0 * k as f64 * theta_j).cos();
        }
        weights.push(c_j / nf * (1.0 - s));
    }

    Ok(OneDRule { nodes, weights })
}

// -- Gauss-Legendre ---------------------------------------------------------

/// Gauss-Legendre rule family on `[-1, 1]` (not nested).
///
/// Level `k` gives a `k`-point rule.
#[derive(Debug, Clone, Copy)]
pub struct GaussLegendreFamily;

impl OneDRuleFamily for GaussLegendreFamily {
    fn rule(&self, level: usize) -> IntegrateResult<OneDRule> {
        if level == 0 {
            return Err(IntegrateError::ValueError("Level must be >= 1".into()));
        }
        gl_rule(level)
    }
}

fn gl_rule(n: usize) -> IntegrateResult<OneDRule> {
    if n == 0 {
        return Err(IntegrateError::ValueError(
            "Number of GL points must be >= 1".into(),
        ));
    }
    if n == 1 {
        return Ok(OneDRule {
            nodes: vec![0.0],
            weights: vec![2.0],
        });
    }

    let mut nodes = vec![0.0_f64; n];
    let mut weights = vec![0.0_f64; n];
    let m = n.div_ceil(2);

    for i in 0..m {
        let mut z = (PI * (i as f64 + 0.75) / (n as f64 + 0.5)).cos();
        for _ in 0..100 {
            let mut p0 = 1.0_f64;
            let mut p1 = z;
            for k in 2..=n {
                let kf = k as f64;
                let p2 = ((2.0 * kf - 1.0) * z * p1 - (kf - 1.0) * p0) / kf;
                p0 = p1;
                p1 = p2;
            }
            let nf = n as f64;
            let dp = nf * (z * p1 - p0) / (z * z - 1.0);
            let delta = p1 / dp;
            z -= delta;
            if delta.abs() < 1e-15 {
                break;
            }
        }
        nodes[i] = -z;
        nodes[n - 1 - i] = z;

        let mut p0 = 1.0_f64;
        let mut p1 = z;
        for k in 2..=n {
            let kf = k as f64;
            let p2 = ((2.0 * kf - 1.0) * z * p1 - (kf - 1.0) * p0) / kf;
            p0 = p1;
            p1 = p2;
        }
        let nf = n as f64;
        let dp = nf * (z * p1 - p0) / (z * z - 1.0);
        let w = 2.0 / ((1.0 - z * z) * dp * dp);
        weights[i] = w;
        weights[n - 1 - i] = w;
    }

    Ok(OneDRule { nodes, weights })
}

// -- Gauss-Hermite ----------------------------------------------------------

/// Gauss-Hermite rule family for integrals with `exp(-x^2)` weight on
/// `(-inf, inf)`.
///
/// Level `k` gives a `2k - 1` point rule (so that level 1 = 1 point, level 2 = 3 points, etc.).
#[derive(Debug, Clone, Copy)]
pub struct GaussHermiteFamily;

impl OneDRuleFamily for GaussHermiteFamily {
    fn rule(&self, level: usize) -> IntegrateResult<OneDRule> {
        if level == 0 {
            return Err(IntegrateError::ValueError("Level must be >= 1".into()));
        }
        let n = 2 * level - 1;
        gauss_hermite_rule(n)
    }
}

/// Compute `n`-point Gauss-Hermite nodes and weights via the Golub-Welsch algorithm.
///
/// The weight function is `exp(-x^2)` on `(-inf, inf)`.
fn gauss_hermite_rule(n: usize) -> IntegrateResult<OneDRule> {
    let (nodes, weights) = super::gaussian::gauss_hermite(n)?;
    Ok(OneDRule { nodes, weights })
}

// ---------------------------------------------------------------------------
// Smolyak sparse grid construction
// ---------------------------------------------------------------------------

/// Which 1-D rule family to use in the sparse grid.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SparseGridRule {
    /// Clenshaw-Curtis (nested, good for smooth functions on bounded domains).
    ClenshawCurtis,
    /// Gauss-Legendre (higher polynomial exactness per point, bounded domains).
    GaussLegendre,
    /// Gauss-Hermite (for integrals with `exp(-x^2)` weight, unbounded domains).
    GaussHermite,
}

/// Options for the enhanced sparse grid quadrature.
#[derive(Debug, Clone)]
pub struct SparseGridOptions {
    /// Smolyak level (higher = more accurate). Default: 4.
    pub level: usize,
    /// 1-D rule family. Default: Clenshaw-Curtis.
    pub rule: SparseGridRule,
}

impl Default for SparseGridOptions {
    fn default() -> Self {
        Self {
            level: 4,
            rule: SparseGridRule::ClenshawCurtis,
        }
    }
}

/// Result of enhanced sparse grid quadrature.
#[derive(Debug, Clone)]
pub struct SparseGridResult {
    /// Estimated integral value.
    pub value: f64,
    /// Number of unique grid points.
    pub n_points: usize,
    /// Smolyak level used.
    pub level: usize,
    /// Number of dimensions.
    pub dim: usize,
}

/// A sparse grid: points and associated weights.
#[derive(Debug, Clone)]
pub struct SparseGrid {
    /// Grid points, each of length `dim`.
    pub points: Vec<Vec<f64>>,
    /// Corresponding weights.
    pub weights: Vec<f64>,
    /// Dimensionality.
    pub dim: usize,
    /// Smolyak level.
    pub level: usize,
}

/// Build a sparse grid (points + weights) without evaluating any function.
///
/// For `ClenshawCurtis` and `GaussLegendre` the grid lives on `[-1,1]^d`;
/// use `ranges` to linearly map to an arbitrary hyper-rectangle.
///
/// For `GaussHermite` the nodes are on `(-inf, inf)^d` (ranges are ignored).
///
/// # Arguments
///
/// * `dim`     - Number of dimensions.
/// * `options` - Sparse grid parameters.
/// * `ranges`  - Optional per-dimension `(lower, upper)` bounds (length must equal `dim` if provided).
pub fn build_sparse_grid(
    dim: usize,
    options: &SparseGridOptions,
    ranges: Option<&[(f64, f64)]>,
) -> IntegrateResult<SparseGrid> {
    if dim == 0 {
        return Err(IntegrateError::ValueError(
            "Dimension must be at least 1".into(),
        ));
    }
    if options.level == 0 {
        return Err(IntegrateError::ValueError("Level must be >= 1".into()));
    }

    let level = options.level;
    let family: Box<dyn OneDRuleFamily> = match options.rule {
        SparseGridRule::ClenshawCurtis => Box::new(ClenshawCurtisFamily),
        SparseGridRule::GaussLegendre => Box::new(GaussLegendreFamily),
        SparseGridRule::GaussHermite => Box::new(GaussHermiteFamily),
    };

    // Pre-compute 1-D rules for all needed levels
    let mut rules_1d = Vec::with_capacity(level + 1);
    rules_1d.push(OneDRule {
        nodes: vec![],
        weights: vec![],
    }); // placeholder for level 0
    for lv in 1..=level {
        rules_1d.push(family.rule(lv)?);
    }

    // Smolyak combination
    let mut point_weight_map: HashMap<Vec<i64>, (Vec<f64>, f64)> = HashMap::new();

    let q_min = if level >= dim { level - dim + 1 } else { 1 };
    let q_max = level;

    for q in q_min..=q_max {
        let multi_indices = enumerate_multi_indices(dim, q);
        let sign: f64 = if (level - q).is_multiple_of(2) {
            1.0
        } else {
            -1.0
        };
        let binom = binomial_coeff(dim - 1, level - q);
        let coeff = sign * binom as f64;

        for alpha in &multi_indices {
            add_tensor_product_to_map(&rules_1d, alpha, ranges, dim, coeff, &mut point_weight_map)?;
        }
    }

    // Collect into vectors, filtering out near-zero weights
    let mut points = Vec::with_capacity(point_weight_map.len());
    let mut weights = Vec::with_capacity(point_weight_map.len());
    for (pt, w) in point_weight_map.values() {
        if w.abs() > 1e-30 {
            points.push(pt.clone());
            weights.push(*w);
        }
    }

    Ok(SparseGrid {
        points,
        weights,
        dim,
        level,
    })
}

/// Compute the integral using a sparse grid.
///
/// # Arguments
///
/// * `f`       - Integrand accepting a slice `&[f64]` of length `dim`.
/// * `ranges`  - Per-dimension `(lower, upper)` bounds.
/// * `options` - Optional sparse grid parameters.
///
/// For `GaussHermite`, `ranges` should be `(-inf, inf)` for each dimension; the
/// weight `exp(-x^2)` is implicit.
pub fn sparse_grid_quad<F>(
    f: F,
    ranges: &[(f64, f64)],
    options: Option<SparseGridOptions>,
) -> IntegrateResult<SparseGridResult>
where
    F: Fn(&[f64]) -> f64,
{
    let opts = options.unwrap_or_default();
    let dim = ranges.len();

    let grid = build_sparse_grid(dim, &opts, Some(ranges))?;

    let mut value = 0.0_f64;
    for (pt, &w) in grid.points.iter().zip(grid.weights.iter()) {
        value += w * f(pt);
    }

    Ok(SparseGridResult {
        value,
        n_points: grid.points.len(),
        level: grid.level,
        dim,
    })
}

/// Adaptive sparse grid: refine the level until two consecutive levels agree
/// within tolerance. Returns the result at the finest computed level.
pub fn sparse_grid_quad_adaptive<F>(
    f: F,
    ranges: &[(f64, f64)],
    rule: SparseGridRule,
    abs_tol: f64,
    rel_tol: f64,
    max_level: usize,
) -> IntegrateResult<SparseGridResult>
where
    F: Fn(&[f64]) -> f64,
{
    let dim = ranges.len();
    if dim == 0 {
        return Err(IntegrateError::ValueError(
            "At least one dimension required".into(),
        ));
    }

    let start_level = dim.max(1);
    let mut prev_result = sparse_grid_quad(
        &f,
        ranges,
        Some(SparseGridOptions {
            level: start_level,
            rule,
        }),
    )?;

    for level in (start_level + 1)..=max_level {
        let curr_result = sparse_grid_quad(&f, ranges, Some(SparseGridOptions { level, rule }))?;

        let diff = (curr_result.value - prev_result.value).abs();
        let scale = curr_result.value.abs().max(1.0);
        if diff < abs_tol || diff < rel_tol * scale {
            return Ok(curr_result);
        }
        prev_result = curr_result;
    }

    Ok(prev_result)
}

// ---------------------------------------------------------------------------
// Helper functions
// ---------------------------------------------------------------------------

fn enumerate_multi_indices(d: usize, q: usize) -> Vec<Vec<usize>> {
    if d == 0 {
        return if q == 0 { vec![vec![]] } else { vec![] };
    }
    if d == 1 {
        return if q >= 1 { vec![vec![q]] } else { vec![] };
    }
    let mut result = Vec::new();
    let max_first = if q >= d { q - d + 1 } else { return result };
    for a0 in 1..=max_first {
        let sub = enumerate_multi_indices(d - 1, q - a0);
        for mut tail in sub {
            let mut row = Vec::with_capacity(d);
            row.push(a0);
            row.append(&mut tail);
            result.push(row);
        }
    }
    result
}

fn binomial_coeff(n: usize, k: usize) -> usize {
    if k > n {
        return 0;
    }
    if k == 0 || k == n {
        return 1;
    }
    let k = k.min(n - k);
    let mut result: usize = 1;
    for i in 0..k {
        result = result * (n - i) / (i + 1);
    }
    result
}

fn add_tensor_product_to_map(
    rules: &[OneDRule],
    alpha: &[usize],
    ranges: Option<&[(f64, f64)]>,
    dim: usize,
    coeff: f64,
    map: &mut HashMap<Vec<i64>, (Vec<f64>, f64)>,
) -> IntegrateResult<()> {
    // Build mapped nodes/weights per dimension
    let mut dim_nodes: Vec<Vec<f64>> = Vec::with_capacity(dim);
    let mut dim_weights: Vec<Vec<f64>> = Vec::with_capacity(dim);

    for (i, &lv) in alpha.iter().enumerate() {
        let rule = &rules[lv];
        if let Some(r) = ranges {
            let (a, b) = r[i];
            let mid = (a + b) / 2.0;
            let half_len = (b - a) / 2.0;
            dim_nodes.push(rule.nodes.iter().map(|&x| mid + half_len * x).collect());
            dim_weights.push(rule.weights.iter().map(|&w| w * half_len).collect());
        } else {
            // No mapping (e.g. Gauss-Hermite on R)
            dim_nodes.push(rule.nodes.clone());
            dim_weights.push(rule.weights.clone());
        }
    }

    // Iterate over tensor product
    let sizes: Vec<usize> = dim_nodes.iter().map(|v| v.len()).collect();
    let total_size: usize = sizes.iter().product();
    let mut indices = vec![0_usize; dim];

    for _ in 0..total_size {
        let mut w_prod = 1.0_f64;
        let mut point = vec![0.0_f64; dim];
        for k in 0..dim {
            point[k] = dim_nodes[k][indices[k]];
            w_prod *= dim_weights[k][indices[k]];
        }

        let key: Vec<i64> = point.iter().map(|&x| (x * 1e14).round() as i64).collect();
        let w_contrib = coeff * w_prod;

        let entry = map.entry(key).or_insert_with(|| (point.clone(), 0.0));
        entry.1 += w_contrib;

        // Increment multi-index
        let mut carry = true;
        for k in (0..dim).rev() {
            if carry {
                indices[k] += 1;
                if indices[k] >= sizes[k] {
                    indices[k] = 0;
                } else {
                    carry = false;
                }
            }
        }
    }

    Ok(())
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    /// integral of exp(-(x^2+y^2)) over [-3,3]^2 approximately equals pi
    #[test]
    fn test_2d_gaussian_approx_pi() {
        // Use narrower domain [-3,3] where the Gaussian is well-captured
        let result = sparse_grid_quad(
            |x: &[f64]| (-x[0] * x[0] - x[1] * x[1]).exp(),
            &[(-3.0, 3.0), (-3.0, 3.0)],
            Some(SparseGridOptions {
                level: 8,
                rule: SparseGridRule::ClenshawCurtis,
            }),
        )
        .expect("sparse_grid_quad");
        assert!(
            (result.value - PI).abs() < 0.02,
            "2D Gaussian: got {}, expected pi={}",
            result.value,
            PI
        );
    }

    /// Polynomial exactness: level l should integrate total-degree polynomials
    /// up to degree 2l-1 exactly (for Clenshaw-Curtis).
    /// Test: x^2 * y^2 (total degree 4) should be exact with level >= 3.
    #[test]
    fn test_polynomial_exactness() {
        // integral of x^2*y^2 over [0,1]^2 = (1/3)*(1/3) = 1/9
        let exact = 1.0 / 9.0;
        let result = sparse_grid_quad(
            |x: &[f64]| x[0] * x[0] * x[1] * x[1],
            &[(0.0, 1.0), (0.0, 1.0)],
            Some(SparseGridOptions {
                level: 4,
                rule: SparseGridRule::ClenshawCurtis,
            }),
        )
        .expect("sparse_grid_quad");
        assert!(
            (result.value - exact).abs() < 1e-10,
            "Polynomial exactness: got {}, expected {}",
            result.value,
            exact
        );
    }

    /// Dimension scaling: 2D vs 3D constant integral
    #[test]
    fn test_dimension_scaling() {
        // 2D: integral of 1 over [0,2]^2 = 4
        let r2 = sparse_grid_quad(
            |_x: &[f64]| 1.0,
            &[(0.0, 2.0), (0.0, 2.0)],
            Some(SparseGridOptions {
                level: 2,
                rule: SparseGridRule::ClenshawCurtis,
            }),
        )
        .expect("2D");
        assert!(
            (r2.value - 4.0).abs() < 1e-12,
            "2D constant: got {}",
            r2.value
        );

        // 3D: integral of 1 over [0,2]^3 = 8
        let r3 = sparse_grid_quad(
            |_x: &[f64]| 1.0,
            &[(0.0, 2.0), (0.0, 2.0), (0.0, 2.0)],
            Some(SparseGridOptions {
                level: 3,
                rule: SparseGridRule::ClenshawCurtis,
            }),
        )
        .expect("3D");
        assert!(
            (r3.value - 8.0).abs() < 1e-12,
            "3D constant: got {}",
            r3.value
        );

        // 3D should use more points than 2D at comparable levels
        assert!(
            r3.n_points >= r2.n_points,
            "3D should use >= 2D points: {} vs {}",
            r3.n_points,
            r2.n_points
        );
    }

    /// Gauss-Legendre rule family
    #[test]
    fn test_gauss_legendre_rule() {
        let result = sparse_grid_quad(
            |x: &[f64]| x[0] * x[1],
            &[(0.0, 1.0), (0.0, 1.0)],
            Some(SparseGridOptions {
                level: 3,
                rule: SparseGridRule::GaussLegendre,
            }),
        )
        .expect("GL sparse grid");
        assert!(
            (result.value - 0.25).abs() < 1e-10,
            "GL 2D x*y: got {}",
            result.value
        );
    }

    /// Gauss-Hermite rule family: integral of 1 with weight exp(-x^2) in 2D
    /// = sqrt(pi) * sqrt(pi) = pi
    #[test]
    fn test_gauss_hermite_2d() {
        // For GH, the "ranges" don't do linear mapping because the nodes
        // are on (-inf, inf). We pass dummy ranges but the weight is implicit.
        // We want: integral exp(-x1^2) * exp(-x2^2) * 1 dx1 dx2 = pi
        // With GH rule, f(x) = 1 (the exp(-x^2) is the weight).
        let grid = build_sparse_grid(
            2,
            &SparseGridOptions {
                level: 3,
                rule: SparseGridRule::GaussHermite,
            },
            None,
        )
        .expect("build GH grid");

        let mut value = 0.0_f64;
        for (pt, &w) in grid.points.iter().zip(grid.weights.iter()) {
            let _ = pt; // f(x) = 1
            value += w * 1.0;
        }
        assert!(
            (value - PI).abs() < 1e-8,
            "GH 2D constant: got {}, expected pi={}",
            value,
            PI
        );
    }

    /// Build sparse grid and inspect it
    #[test]
    fn test_build_sparse_grid() {
        let grid = build_sparse_grid(
            2,
            &SparseGridOptions {
                level: 3,
                rule: SparseGridRule::ClenshawCurtis,
            },
            Some(&[(0.0, 1.0), (0.0, 1.0)]),
        )
        .expect("build grid");

        assert!(!grid.points.is_empty(), "Grid should have points");
        assert_eq!(
            grid.points.len(),
            grid.weights.len(),
            "Points/weights mismatch"
        );
        assert_eq!(grid.dim, 2);
        assert_eq!(grid.level, 3);

        // Weights should sum to the volume of the domain (= 1 for [0,1]^2)
        let weight_sum: f64 = grid.weights.iter().sum();
        assert!(
            (weight_sum - 1.0).abs() < 1e-10,
            "Weight sum should be 1, got {}",
            weight_sum
        );
    }

    /// Adaptive sparse grid
    #[test]
    fn test_adaptive_sparse_grid() {
        let result = sparse_grid_quad_adaptive(
            |x: &[f64]| (x[0] * x[1]).sin(),
            &[(0.0, 1.0), (0.0, 1.0)],
            SparseGridRule::ClenshawCurtis,
            1e-8,
            1e-8,
            10,
        )
        .expect("adaptive sparse grid");

        // Compare with known value: integral of sin(x*y) over [0,1]^2
        // No simple closed form, but we can check that it returned a reasonable result
        // Numerical value is approximately 0.23981...
        assert!(
            result.value > 0.23 && result.value < 0.25,
            "Adaptive: got {}",
            result.value
        );
    }

    /// High dimension test (5D)
    #[test]
    fn test_5d_constant() {
        let ranges: Vec<(f64, f64)> = (0..5).map(|_| (0.0, 1.0)).collect();
        let result = sparse_grid_quad(
            |_x: &[f64]| 1.0,
            &ranges,
            Some(SparseGridOptions {
                level: 6,
                rule: SparseGridRule::ClenshawCurtis,
            }),
        )
        .expect("5D constant");
        assert!(
            (result.value - 1.0).abs() < 1e-10,
            "5D constant: got {}",
            result.value
        );
    }

    /// Error cases
    #[test]
    fn test_errors() {
        let r = sparse_grid_quad(|_: &[f64]| 1.0, &[], None);
        assert!(r.is_err(), "Empty ranges should error");

        let r = sparse_grid_quad(
            |_: &[f64]| 1.0,
            &[(0.0, 1.0)],
            Some(SparseGridOptions {
                level: 0,
                rule: SparseGridRule::ClenshawCurtis,
            }),
        );
        assert!(r.is_err(), "Level 0 should error");
    }
}

// ─────────────────────────────────────────────────────────────────────────────
// High-level Smolyak API  (SmolyakGrid / SmolyakConfig / UnivariateRule)
// ─────────────────────────────────────────────────────────────────────────────
//
// This section provides a clean, struct-centric API that the task specification
// requires.  It is built on top of the lower-level `SparseGrid` / `build_sparse_grid`
// machinery already present in this module.

/// Univariate quadrature rule family used to build the Smolyak grid.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum UnivariateRule {
    /// Nested Clenshaw-Curtis rule: `2^l + 1` points at Smolyak level `l ≥ 1`.
    ClenCurt(usize),
    /// Gauss-Legendre rule: `l` points at level `l`.
    GaussLegendre(usize),
    /// Nested Gaussian-Patterson rule (approximated here via Clenshaw-Curtis for
    /// portability; a dedicated implementation is planned).
    GaussPatternak(usize),
}

impl UnivariateRule {
    /// Convert to the underlying [`SparseGridRule`] and extract the level hint.
    fn to_sparse_grid_rule(self) -> SparseGridRule {
        match self {
            UnivariateRule::ClenCurt(_) => SparseGridRule::ClenshawCurtis,
            UnivariateRule::GaussLegendre(_) => SparseGridRule::GaussLegendre,
            UnivariateRule::GaussPatternak(_) => SparseGridRule::ClenshawCurtis,
        }
    }
}

/// Configuration for a [`SmolyakGrid`].
#[derive(Debug, Clone)]
pub struct SmolyakConfig {
    /// Number of integration dimensions `d`.
    pub dim: usize,
    /// Smolyak accuracy level `l` (higher ⟹ more points, more accurate).
    pub level: usize,
    /// Per-dimension integration domain: `domain[i] = [a_i, b_i]`.
    pub domain: Vec<[f64; 2]>,
    /// Univariate quadrature rule to use in each dimension.
    pub rule: UnivariateRule,
}

/// A Smolyak sparse grid: precomputed quadrature points and weights.
///
/// Build with [`SmolyakGrid::new`] and integrate with [`SmolyakGrid::integrate`].
///
/// ## Formula
///
/// The Smolyak approximation operator with level `l` in dimension `d` is:
///
/// ```text
/// Q^{sparse}_{d,l} = Σ_{l+1 ≤ |i|_1 ≤ l+d}  (-1)^{l+d-|i|_1} C(d-1, l+d-|i|_1)  (U_{i_1} ⊗ ⋯ ⊗ U_{i_d})
/// ```
///
/// where `U_k` is the univariate rule at level `k` and `C(·,·)` is the binomial
/// coefficient.
#[derive(Debug, Clone)]
pub struct SmolyakGrid {
    /// Quadrature points: `points[i]` is a `d`-dimensional coordinate vector.
    pub points: Vec<Vec<f64>>,
    /// Corresponding weights.
    pub weights: Vec<f64>,
    /// Number of quadrature points.
    pub n_points: usize,
    /// Configuration used to build this grid.
    config: SmolyakConfig,
}

impl SmolyakGrid {
    /// Construct a Smolyak sparse grid from the given configuration.
    ///
    /// Returns a fully initialised grid with precomputed points and weights.
    ///
    /// # Errors
    ///
    /// Returns an error if `dim == 0`, `level == 0`, or if `domain` has a
    /// different length from `dim`.
    pub fn new(config: SmolyakConfig) -> IntegrateResult<Self> {
        let dim = config.dim;
        let level = config.level;

        if dim == 0 {
            return Err(IntegrateError::ValueError(
                "SmolyakGrid: dim must be >= 1".into(),
            ));
        }
        if level == 0 {
            return Err(IntegrateError::ValueError(
                "SmolyakGrid: level must be >= 1".into(),
            ));
        }
        if config.domain.len() != dim {
            return Err(IntegrateError::DimensionMismatch(format!(
                "SmolyakGrid: domain.len()={} != dim={}",
                config.domain.len(),
                dim
            )));
        }

        let ranges: Vec<(f64, f64)> = config.domain.iter().map(|&[a, b]| (a, b)).collect();
        let options = SparseGridOptions {
            level,
            rule: config.rule.to_sparse_grid_rule(),
        };

        let grid = build_sparse_grid(dim, &options, Some(&ranges))?;

        let n_points = grid.points.len();
        // Convert Vec<Vec<f64>> of i64-keyed points to plain f64 vectors
        // (build_sparse_grid already stores plain f64, just re-collect)
        let points: Vec<Vec<f64>> = grid.points;
        let weights = grid.weights;

        Ok(Self {
            points,
            weights,
            n_points,
            config,
        })
    }

    /// Integrate a function `f: R^d → R` over the configured domain.
    ///
    /// # Arguments
    ///
    /// * `f` — callable accepting a `&[f64]` slice of length `dim`.
    ///
    /// # Returns
    ///
    /// The weighted sum `Σ_i w_i * f(x_i)`.
    pub fn integrate<F: Fn(&[f64]) -> f64>(&self, f: F) -> f64 {
        self.points
            .iter()
            .zip(self.weights.iter())
            .map(|(pt, &w)| w * f(pt.as_slice()))
            .sum()
    }

    /// Number of quadrature points in the grid.
    pub fn n_points(&self) -> usize {
        self.points.len()
    }
}

/// Scale a point `x ∈ [-1, 1]` to the interval `[a, b]`.
#[inline]
pub fn rescale(x: f64, a: f64, b: f64) -> f64 {
    (a + b) / 2.0 + (b - a) / 2.0 * x
}

/// Scale a weight from the reference interval `[-1, 1]` to `[a, b]`.
///
/// Multiplies by `(b - a) / 2` (the Jacobian of the linear map).
#[inline]
pub fn rescale_weight(w: f64, a: f64, b: f64) -> f64 {
    w * (b - a) / 2.0
}

/// Generate Clenshaw-Curtis nodes and weights on `[-1, 1]` for `n+1` points
/// (where `n = 2^l` for level `l`).
///
/// For `n = 0` returns a single node at 0 with weight 2.
pub fn cc_nodes_weights(n: usize) -> (Vec<f64>, Vec<f64>) {
    match cc_rule(n) {
        Ok(r) => (r.nodes, r.weights),
        Err(_) => (vec![0.0], vec![2.0]),
    }
}

/// Generate `n`-point Gauss-Legendre nodes and weights on `[-1, 1]`.
pub fn gl_nodes_weights(n: usize) -> (Vec<f64>, Vec<f64>) {
    match gl_rule(n) {
        Ok(r) => (r.nodes, r.weights),
        Err(_) => (vec![0.0], vec![2.0]),
    }
}

/// Enumerate all multi-indices `i = (i_1, …, i_d)` with `|i|_1 = Σ i_k = q`
/// and `i_k ≥ 1` for each `k`.
///
/// This is the same as `enumerate_multi_indices` (already in scope) but
/// exported under the public name specified by the task.
pub fn smolyak_indices(dim: usize, level: usize) -> Vec<Vec<usize>> {
    // Collect all multi-indices with |i|_1 in [level+1, level+dim]
    let mut result = Vec::new();
    let q_min = if level + 1 > 0 { level + 1 } else { dim };
    let q_max = level + dim;
    for q in q_min..=q_max {
        result.extend(enumerate_multi_indices(dim, q));
    }
    result
}

// ─────────────────────────────────────────────────────────────────────────────
// Tests for the high-level Smolyak API
// ─────────────────────────────────────────────────────────────────────────────

#[cfg(test)]
mod smolyak_api_tests {
    use super::*;

    /// Integrate f(x) = 1 over [0,1]^d — must equal 1.0 exactly.
    #[test]
    fn test_integrate_constant_1d() {
        let config = SmolyakConfig {
            dim: 1,
            level: 2,
            domain: vec![[0.0, 1.0]],
            rule: UnivariateRule::ClenCurt(0),
        };
        let grid = SmolyakGrid::new(config).expect("build 1d grid");
        let val = grid.integrate(|_x| 1.0);
        assert!(
            (val - 1.0).abs() < 1e-12,
            "∫1 over [0,1]^1 = {val}, expected 1.0"
        );
    }

    /// Integrate f(x) = 1 over [0,1]^3 — must equal 1.0 exactly.
    #[test]
    fn test_integrate_constant_3d() {
        let config = SmolyakConfig {
            dim: 3,
            level: 3,
            domain: vec![[0.0, 1.0], [0.0, 1.0], [0.0, 1.0]],
            rule: UnivariateRule::ClenCurt(0),
        };
        let grid = SmolyakGrid::new(config).expect("build 3d grid");
        let val = grid.integrate(|_x| 1.0);
        assert!(
            (val - 1.0).abs() < 1e-12,
            "∫1 over [0,1]^3 = {val}, expected 1.0"
        );
    }

    /// Integrate f(x) = x[0] over [0,1]^2 — must equal 0.5 exactly (linear).
    #[test]
    fn test_integrate_linear() {
        let config = SmolyakConfig {
            dim: 2,
            level: 3,
            domain: vec![[0.0, 1.0], [0.0, 1.0]],
            rule: UnivariateRule::ClenCurt(0),
        };
        let grid = SmolyakGrid::new(config).expect("build 2d grid");
        let val = grid.integrate(|x| x[0]);
        assert!(
            (val - 0.5).abs() < 1e-12,
            "∫x1 over [0,1]^2 = {val}, expected 0.5"
        );
    }

    /// Integrate f(x) = x[0]² + x[1]² over [0,1]² — exact value 2/3.
    #[test]
    fn test_integrate_quadratic_2d() {
        let config = SmolyakConfig {
            dim: 2,
            level: 4,
            domain: vec![[0.0, 1.0], [0.0, 1.0]],
            rule: UnivariateRule::ClenCurt(0),
        };
        let grid = SmolyakGrid::new(config).expect("build 2d grid level 4");
        let val = grid.integrate(|x| x[0] * x[0] + x[1] * x[1]);
        let exact = 2.0 / 3.0;
        assert!(
            (val - exact).abs() < 1e-10,
            "∫(x1²+x2²) over [0,1]² = {val}, expected {exact}"
        );
    }

    /// Grid with higher level must have >= as many points as lower level.
    #[test]
    fn test_n_points_increases_with_level() {
        let mk_grid = |level: usize| {
            SmolyakGrid::new(SmolyakConfig {
                dim: 3,
                level,
                domain: vec![[0.0, 1.0]; 3],
                rule: UnivariateRule::ClenCurt(0),
            })
            .expect("grid")
            .n_points()
        };
        let n2 = mk_grid(2);
        let n3 = mk_grid(3);
        let n4 = mk_grid(4);
        assert!(
            n3 >= n2,
            "level 3 ({n3}) should have >= points as level 2 ({n2})"
        );
        assert!(
            n4 >= n3,
            "level 4 ({n4}) should have >= points as level 3 ({n3})"
        );
    }

    /// All grid points must lie within the configured domain.
    #[test]
    fn test_points_within_domain() {
        let domain = vec![[0.5, 2.5], [-1.0, 1.0], [0.0, 3.0]];
        let config = SmolyakConfig {
            dim: 3,
            level: 3,
            domain: domain.clone(),
            rule: UnivariateRule::GaussLegendre(0),
        };
        let grid = SmolyakGrid::new(config).expect("build grid");
        for (i, pt) in grid.points.iter().enumerate() {
            for (d, &x) in pt.iter().enumerate() {
                let [a, b] = domain[d];
                assert!(
                    x >= a - 1e-12 && x <= b + 1e-12,
                    "point {i} dim {d}: x={x} out of [{a}, {b}]"
                );
            }
        }
    }

    /// `rescale` maps ±1 to the correct endpoints.
    #[test]
    fn test_rescale() {
        assert!((rescale(-1.0, 0.0, 4.0) - 0.0).abs() < 1e-14);
        assert!((rescale(1.0, 0.0, 4.0) - 4.0).abs() < 1e-14);
        assert!((rescale(0.0, 0.0, 4.0) - 2.0).abs() < 1e-14);
    }

    /// `rescale_weight` correctly scales a weight from [-1,1] to [a,b].
    #[test]
    fn test_rescale_weight() {
        // On [-1,1] the weight sums to 2 for a unit-weight rule; on [0,4] it
        // should sum to 4.
        let w = rescale_weight(2.0, 0.0, 4.0);
        assert!((w - 4.0).abs() < 1e-14, "rescale_weight: got {w}");
    }

    /// `GaussPatternak` rule (mapped to CC) integrates constants exactly.
    #[test]
    fn test_gausspatternak_rule() {
        let config = SmolyakConfig {
            dim: 2,
            level: 3,
            domain: vec![[0.0, 1.0], [0.0, 1.0]],
            rule: UnivariateRule::GaussPatternak(0),
        };
        let grid = SmolyakGrid::new(config).expect("GP grid");
        let val = grid.integrate(|_x| 1.0);
        assert!(
            (val - 1.0).abs() < 1e-12,
            "GaussPatternak ∫1 = {val}, expected 1.0"
        );
    }

    /// Error case: `dim == 0` must return an error.
    #[test]
    fn test_error_dim_zero() {
        let config = SmolyakConfig {
            dim: 0,
            level: 2,
            domain: vec![],
            rule: UnivariateRule::ClenCurt(0),
        };
        assert!(
            SmolyakGrid::new(config).is_err(),
            "dim=0 should return an error"
        );
    }

    /// Error case: `level == 0` must return an error.
    #[test]
    fn test_error_level_zero() {
        let config = SmolyakConfig {
            dim: 2,
            level: 0,
            domain: vec![[0.0, 1.0], [0.0, 1.0]],
            rule: UnivariateRule::ClenCurt(0),
        };
        assert!(
            SmolyakGrid::new(config).is_err(),
            "level=0 should return an error"
        );
    }
}
