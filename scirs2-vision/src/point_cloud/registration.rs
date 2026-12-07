//! Rigid registration of point clouds: point-to-point ICP and a
//! correspondence-free RANSAC global registration built on congruent
//! triangles.
//!
//! Every transform returned from this module is a proper rigid motion
//! `x ↦ R·x + t` with `R` orthogonal and `det R = +1`.

use super::{dist2, IcpResult, PointCloud, PointKdTree};
use crate::error::{Result, VisionError};
use scirs2_core::ndarray::Array2;
use scirs2_linalg::svd;

type Vec3 = [f64; 3];
type Mat3 = [[f64; 3]; 3];

const IDENTITY3: Mat3 = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];

/// Relative threshold below which a singular value of the cross-covariance
/// counts as zero (see [`kabsch`]).
const RANK_REL_TOL: f64 = 1e-10;
/// Every rotation produced here satisfies `max|RᵀR − I| ≤ ORTHO_TOL` and
/// `|det R − 1| ≤ ORTHO_TOL`.
const ORTHO_TOL: f64 = 1e-9;

// ── RANSAC caps (see the `ransac_registration` docs) ──────────────────────
/// Attempts per iteration to draw a well-conditioned source triangle.
const MAX_TRIANGLE_ATTEMPTS: usize = 64;
/// Target anchor points (images of the first triangle vertex) per iteration.
const MAX_ANCHORS_PER_ITER: usize = 64;
/// Anchor/second-vertex pairs examined per iteration.
const MAX_PAIRS_PER_ITER: usize = 1024;
/// Third-vertex distance checks per iteration.
const MAX_VERTEX_CHECKS_PER_ITER: usize = 65_536;
/// Congruent target triples screened per iteration.
const MAX_TRIPLES_PER_ITER: usize = 1024;
/// Hypotheses verified (Kabsch + full scoring) per iteration.
const MAX_VERIFIED_PER_ITER: usize = 8;
/// Source points used to screen a triple before it is verified.
const SCREEN_LEN: usize = 32;
/// Length of the quick first screening stage.
const QUICK_SCREEN_LEN: usize = 8;
/// A screened triple must hit at least this many screen points.
const SCREEN_MIN_HITS: usize = 3;
/// Shortest side of a sampled source triangle, relative to the cloud extent.
const MIN_SIDE_FRAC: f64 = 0.1;
/// Smallest triangle height relative to its longest side.
const MIN_HEIGHT_RATIO: f64 = 0.15;
/// Iteration cap of the final ICP refinement.
const REFINE_MAX_ITER: usize = 50;
/// RMSE (relative to the coordinate scale) that counts as round-off.
const ROUNDOFF_RMSE: f64 = 1e-12;

// ─────────────────────────────────────────────────────────────────────────────
// ICP
// ─────────────────────────────────────────────────────────────────────────────

/// Point-to-point Iterative Closest Point (ICP) registration.
///
/// Aligns `source` into the coordinate frame of `target` by iteratively
/// finding nearest-neighbour correspondences and solving for the optimal
/// rigid-body transform with the Kabsch algorithm.
///
/// Each step is a proper rotation plus translation, also for
/// rank-deficient correspondences:
/// * coplanar correspondences determine the rotation uniquely (the
///   determinant correction is applied on the direction of the smallest
///   singular value);
/// * collinear correspondences leave the rotation about the common line
///   undetermined: the step uses the **minimal-angle** rotation that turns
///   the source line direction onto the target line direction;
/// * coincident correspondences (all source or all target points equal)
///   give the identity rotation and a pure translation.
///
/// `fitness` and `inlier_rmse` of the result describe the final alignment
/// (the source moved by the returned transformation).
///
/// # Arguments
/// * `source` – the cloud to be aligned.
/// * `target` – the reference cloud.
/// * `max_correspondence_dist` – only correspondences with distance ≤ this
///   value contribute to the estimate.
/// * `max_iter` – maximum number of ICP iterations.
/// * `tolerance` – convergence threshold: stop when the change in RMSE
///   between two consecutive iterations is smaller than this value.
pub fn icp(
    source: &PointCloud,
    target: &PointCloud,
    max_correspondence_dist: f64,
    max_iter: usize,
    tolerance: f64,
) -> Result<IcpResult> {
    if source.n_points() == 0 || target.n_points() == 0 {
        return Err(VisionError::InvalidParameter(
            "Source and target clouds must be non-empty".to_string(),
        ));
    }

    let target_tree = PointKdTree::build(target);
    let tgt_all = cloud_points(target);
    let mut cur = cloud_points(source);
    let mcd2 = max_correspondence_dist * max_correspondence_dist;
    let mut acc_r = IDENTITY3;
    let mut acc_t = [0.0f64; 3];
    let mut prev_rmse = f64::INFINITY;
    let mut converged = false;
    let mut iterations = 0usize;

    let mut src_pts: Vec<Vec3> = Vec::with_capacity(cur.len());
    let mut tgt_pts: Vec<Vec3> = Vec::with_capacity(cur.len());
    for iter in 0..max_iter {
        src_pts.clear();
        tgt_pts.clear();
        let mut sum_d2 = 0.0f64;
        for q in &cur {
            if let Some((j, d2)) = target_tree.nearest_within(q, mcd2) {
                src_pts.push(*q);
                tgt_pts.push(tgt_all[j]);
                sum_d2 += d2;
            }
        }
        if src_pts.is_empty() {
            break;
        }

        let fit = kabsch(&src_pts, &tgt_pts)?;
        for p in cur.iter_mut() {
            *p = apply(&fit.r, &fit.t, p);
        }
        acc_t = apply(&fit.r, &fit.t, &acc_t);
        acc_r = mat_mul(&fit.r, &acc_r);
        iterations = iter + 1;

        let rmse = (sum_d2 / src_pts.len() as f64).sqrt();
        if (prev_rmse - rmse).abs() < tolerance {
            converged = true;
            break;
        }
        prev_rmse = rmse;
    }

    let (count, sum_d2) = alignment_stats(&cur, &target_tree, mcd2);
    Ok(IcpResult {
        transformation: build_transform(&acc_r, &acc_t),
        fitness: count as f64 / cur.len() as f64,
        inlier_rmse: rmse_of(count, sum_d2),
        converged,
        n_iterations: iterations,
    })
}

// ─────────────────────────────────────────────────────────────────────────────
// RANSAC global registration
// ─────────────────────────────────────────────────────────────────────────────

/// Correspondence-free global rigid registration (RANSAC over congruent
/// triangles), refined with a final ICP pass.
///
/// No initial alignment is needed: the returned transform may be arbitrarily
/// far from the identity.
///
/// # Algorithm
/// Each of the `n_iterations` iterations:
/// 1. **Samples a source triangle** `(a, b, c)` with the seeded generator
///    (up to 64 attempts). A triangle is accepted only if its shortest side is
///    at least 10 % of the source extent and its smallest height is at least
///    15 % of its longest side; small or thin triangles give ill-conditioned
///    rotations.
/// 2. **Finds congruent target triples** `(A, B, C)` with
///    `| |AB| − |ab| |`, `| |BC| − |bc| |`, `| |CA| − |ca| |` all
///    `≤ tol = max_correspondence_dist`. Anchors `A` are drawn without
///    replacement from the seeded generator; `B` and `C` come from distance
///    annuli around `A` ([`PointKdTree::annulus_search`]) and `|BC|` is
///    checked directly. Enumerating ordered triples covers every consistent
///    vertex order (including those of isosceles/equilateral triangles).
/// 3. **Screens** each triple with the triangle-frame rotation on fixed
///    source points (a seeded permutation): it must hit at least
///    `need = max(3, ⌈½·best_fitness·32⌉)` of the first 32 of them, after a
///    quick stage requiring `max(1, ⌊need/8⌋)` hits among the first 8.
///    Screening is the only non-exact step: it trades a small chance of
///    skipping a correct triple (which a later iteration samples again) for
///    a large saving on wrong ones.
/// 4. **Verifies** survivors: `R, t` from the three correspondences by
///    Kabsch, which always yields a proper rotation; a hypothesis whose `R`
///    is not orthogonal to 1e-9, whose cross-covariance has rank < 2, or
///    whose vertices do not map onto each other within `tol` is discarded
///    and never scored.
/// 5. **Scores** it: inliers are transformed source points whose nearest
///    target point lies within `max_correspondence_dist`. Hypotheses are
///    ranked by inlier count, then by lower inlier RMSE; any remaining tie
///    keeps the hypothesis found first in the seeded sampling order. Scoring
///    stops early (exactly) once a hypothesis can no longer reach the best
///    count.
///
/// The search stops early when a hypothesis explains every source point with
/// an RMSE at round-off level (`≤ 1e-12 ×` the coordinate scale). The best
/// hypothesis is refined by ICP (at most 50 iterations); the returned
/// `transformation` is the composition, and `fitness` / `inlier_rmse`
/// describe the final alignment.
///
/// # Work per iteration and complexity
/// Per iteration at most 64 anchors, 1 024 anchor/vertex pairs, 65 536
/// third-vertex checks, 1 024 screened triples and 8 verified hypotheses.
/// With `n_s` source and `n_t` target points one iteration therefore costs
/// `O(64·(log n_t + k) + 65 536 + 1 024·32·log n_t + 8·n_s·log n_t)` where
/// `k` is the annulus size, and a call costs that times `n_iterations`, plus
/// `O(n_t log² n_t)` for the k-d tree and the ICP refinement. For clouds
/// with more than 64 points the anchors cover only part of the target in one
/// iteration, so the expected number of iterations to sample a correct
/// hypothesis grows roughly like `n_t / 64 / p³` (`p` = fraction of source
/// points that have a counterpart); downsample large clouds first
/// ([`PointCloud::voxel_downsample`]).
///
/// # Determinism
/// All randomness comes from a 64-bit LCG seeded with `seed`; the same seed
/// gives bit-identical results.
///
/// # Errors
/// * fewer than 3 points in either cloud, or a non-positive / non-finite
///   `max_correspondence_dist`;
/// * all source or all target points identical, or all collinear (the
///   rotation cannot be determined);
/// * no hypothesis found within `n_iterations` (for example when no target
///   triangle is congruent to a sampled source triangle, or `n_iterations`
///   is 0).
///
/// # Example
/// ```
/// use scirs2_vision::point_cloud::{ransac_registration, PointCloud};
///
/// # fn main() -> Result<(), Box<dyn std::error::Error>> {
/// let src = vec![
///     [0.0, 0.0, 0.0],
///     [1.0, 0.0, 0.0],
///     [0.0, 2.0, 0.0],
///     [0.0, 0.0, 3.0],
///     [1.0, 1.0, 0.5],
///     [0.3, 1.7, 2.2],
/// ];
/// // Target: rotated by 90° about z, then shifted by (2, 0, 0).
/// let tgt: Vec<[f64; 3]> = src.iter().map(|p| [2.0 - p[1], p[0], p[2]]).collect();
/// let result = ransac_registration(
///     &PointCloud::from_vec(src),
///     &PointCloud::from_vec(tgt),
///     0.05,
///     50,
///     7,
/// )?;
/// let t = &result.transformation;
/// assert!((t[[0, 3]] - 2.0).abs() < 1e-6);
/// assert!((t[[0, 1]] + 1.0).abs() < 1e-6 && (t[[1, 0]] - 1.0).abs() < 1e-6);
/// assert!((result.fitness - 1.0).abs() < 1e-12);
/// # Ok(())
/// # }
/// ```
pub fn ransac_registration(
    source: &PointCloud,
    target: &PointCloud,
    max_correspondence_dist: f64,
    n_iterations: usize,
    seed: u64,
) -> Result<IcpResult> {
    if source.n_points() < 3 || target.n_points() < 3 {
        return Err(VisionError::InvalidParameter(
            "Both clouds must have at least 3 points for RANSAC".to_string(),
        ));
    }
    if !max_correspondence_dist.is_finite() || max_correspondence_dist <= 0.0 {
        return Err(VisionError::InvalidParameter(
            "ransac_registration: max_correspondence_dist must be positive and finite".to_string(),
        ));
    }

    let src = cloud_points(source);
    let tgt = cloud_points(target);
    if src
        .iter()
        .chain(tgt.iter())
        .flat_map(|p| p.iter())
        .any(|v| !v.is_finite())
    {
        return Err(VisionError::InvalidInput(
            "ransac_registration: point coordinates must be finite".to_string(),
        ));
    }
    let src_extent = check_spread(&src, "source")?;
    check_spread(&tgt, "target")?;

    let ns = src.len();
    let nt = tgt.len();
    let tol = max_correspondence_dist;
    let mcd2 = tol * tol;
    let tree = PointKdTree::build(target);
    let coord_scale = src
        .iter()
        .chain(tgt.iter())
        .flat_map(|p| p.iter())
        .fold(1.0f64, |m, v| m.max(v.abs()));
    let roundoff_rmse = ROUNDOFF_RMSE * coord_scale;

    let mut rng = LcgRng::new(seed);
    let mut order: Vec<usize> = (0..ns).collect();
    for k in (1..ns).rev() {
        let j = rng.next_usize(k + 1);
        order.swap(k, j);
    }
    let scorer = Scorer {
        src: &src,
        order: &order,
        tree: &tree,
        mcd2,
    };
    let screen_len = ns.min(SCREEN_LEN);
    let mut anchor_pool: Vec<usize> = (0..nt).collect();
    let min_side = MIN_SIDE_FRAC * src_extent;

    let mut best: Option<Hypothesis> = None;
    let mut iterations_run = 0usize;

    'iterations: for _ in 0..n_iterations {
        iterations_run += 1;
        let Some(s_tri) = sample_source_triangle(&src, &mut rng, min_side) else {
            continue;
        };
        let Some(s_frame) = triangle_frame(&s_tri) else {
            continue;
        };
        let s_cen = centroid_of(&s_tri);
        let d_ab = dist(&s_tri[0], &s_tri[1]);
        let d_bc = dist(&s_tri[1], &s_tri[2]);
        let d_ca = dist(&s_tri[2], &s_tri[0]);

        let mut pairs = 0usize;
        let mut checks = 0usize;
        let mut triples = 0usize;
        let mut verified = 0usize;
        for k in 0..nt.min(MAX_ANCHORS_PER_ITER) {
            let pick = k + rng.next_usize(nt - k);
            anchor_pool.swap(k, pick);
            let a = anchor_pool[k];
            let pa = tgt[a];
            let shell_b = tree.annulus_search(&pa, d_ab - tol, d_ab + tol);
            if shell_b.is_empty() {
                continue;
            }
            let shell_c = tree.annulus_search(&pa, d_ca - tol, d_ca + tol);
            if shell_c.is_empty() {
                continue;
            }
            for &(b, _) in &shell_b {
                if b == a {
                    continue;
                }
                pairs += 1;
                if pairs > MAX_PAIRS_PER_ITER {
                    continue 'iterations;
                }
                let pb = tgt[b];
                for &(c, _) in &shell_c {
                    checks += 1;
                    if checks > MAX_VERTEX_CHECKS_PER_ITER {
                        continue 'iterations;
                    }
                    if c == a || c == b {
                        continue;
                    }
                    let pc = tgt[c];
                    if (dist(&pb, &pc) - d_bc).abs() > tol {
                        continue;
                    }
                    triples += 1;
                    if triples > MAX_TRIPLES_PER_ITER {
                        continue 'iterations;
                    }
                    let t_tri = [pa, pb, pc];

                    // Screening with the cheap triangle-frame rotation.
                    let Some(t_frame) = triangle_frame(&t_tri) else {
                        continue;
                    };
                    let r_f = frame_rotation(&s_frame, &t_frame);
                    let t_f = translation_for(&r_f, &s_cen, &centroid_of(&t_tri));
                    let best_count = best.as_ref().map_or(0, |h| h.count);
                    let need = SCREEN_MIN_HITS
                        .max((best_count * screen_len).div_ceil(2 * ns))
                        .min(screen_len);
                    let quick_len = screen_len.min(QUICK_SCREEN_LEN);
                    let quick_need = (need / QUICK_SCREEN_LEN).max(1);
                    if !scorer.screen(&r_f, &t_f, quick_len, quick_need)
                        || !scorer.screen(&r_f, &t_f, screen_len, need)
                    {
                        continue;
                    }

                    // Verification: Kabsch, rotation and vertex checks.
                    if verified >= MAX_VERIFIED_PER_ITER {
                        continue 'iterations;
                    }
                    verified += 1;
                    let fit = match kabsch(&s_tri, &t_tri) {
                        Ok(f) if f.rank >= 2 => f,
                        _ => continue,
                    };
                    let maps =
                        (0..3).all(|v| dist2(&apply(&fit.r, &fit.t, &s_tri[v]), &t_tri[v]) <= mcd2);
                    if !maps {
                        continue;
                    }

                    // Scoring.
                    let Some((count, sum_d2)) = scorer.score(&fit.r, &fit.t, best_count) else {
                        continue;
                    };
                    let candidate = Hypothesis {
                        r: fit.r,
                        t: fit.t,
                        count,
                        sum_d2,
                    };
                    if best.as_ref().is_none_or(|h| candidate.beats(h)) {
                        let perfect = count == ns && rmse_of(count, sum_d2) <= roundoff_rmse;
                        best = Some(candidate);
                        if perfect {
                            break 'iterations;
                        }
                    }
                }
            }
        }
    }

    let best = best.ok_or_else(|| {
        VisionError::OperationError(format!(
            "ransac_registration: no hypothesis found in {n_iterations} iterations (no target \
             triangle congruent to a sampled source triangle within {tol})"
        ))
    })?;

    // Final ICP refinement; the result is the composition.
    let best_t = build_transform(&best.r, &best.t);
    let moved = source.transform(&best_t)?;
    let refined = icp(&moved, target, tol, REFINE_MAX_ITER, 1e-10)?;
    let final_t = refined.transformation.dot(&best_t);
    let final_r = [
        [final_t[[0, 0]], final_t[[0, 1]], final_t[[0, 2]]],
        [final_t[[1, 0]], final_t[[1, 1]], final_t[[1, 2]]],
        [final_t[[2, 0]], final_t[[2, 1]], final_t[[2, 2]]],
    ];
    let final_tv = [final_t[[0, 3]], final_t[[1, 3]], final_t[[2, 3]]];
    let aligned: Vec<Vec3> = src.iter().map(|p| apply(&final_r, &final_tv, p)).collect();
    let (count, sum_d2) = alignment_stats(&aligned, &tree, mcd2);

    Ok(IcpResult {
        transformation: final_t,
        fitness: count as f64 / ns as f64,
        inlier_rmse: rmse_of(count, sum_d2),
        converged: refined.converged,
        n_iterations: iterations_run + refined.n_iterations,
    })
}

/// A scored registration hypothesis.
struct Hypothesis {
    r: Mat3,
    t: Vec3,
    count: usize,
    sum_d2: f64,
}

impl Hypothesis {
    /// Strictly better: more inliers, or as many with a lower RMSE.
    fn beats(&self, other: &Hypothesis) -> bool {
        if self.count != other.count {
            return self.count > other.count;
        }
        // Same count (> 0 for any scored hypothesis): compare mean squares.
        self.sum_d2 < other.sum_d2
    }
}

/// Inlier counting against the target tree, in a fixed seeded order.
struct Scorer<'a> {
    src: &'a [Vec3],
    order: &'a [usize],
    tree: &'a PointKdTree,
    mcd2: f64,
}

impl Scorer<'_> {
    /// `true` when at least `need` of the first `len` points (in scoring
    /// order) are inliers under `x ↦ r·x + t`.
    fn screen(&self, r: &Mat3, t: &Vec3, len: usize, need: usize) -> bool {
        let mut hits = 0usize;
        for (k, &i) in self.order[..len].iter().enumerate() {
            let q = apply(r, t, &self.src[i]);
            if self.tree.nearest_within(&q, self.mcd2).is_some() {
                hits += 1;
                if hits >= need {
                    return true;
                }
            }
            if hits + (len - k - 1) < need {
                return false;
            }
        }
        hits >= need
    }

    /// Inlier count and sum of squared inlier distances, or `None` as soon
    /// as the count can no longer reach `best_count` (exact early exit).
    fn score(&self, r: &Mat3, t: &Vec3, best_count: usize) -> Option<(usize, f64)> {
        let n = self.order.len();
        let mut count = 0usize;
        let mut sum_d2 = 0.0f64;
        for (k, &i) in self.order.iter().enumerate() {
            let q = apply(r, t, &self.src[i]);
            if let Some((_, d2)) = self.tree.nearest_within(&q, self.mcd2) {
                count += 1;
                sum_d2 += d2;
            }
            if count + (n - k - 1) < best_count {
                return None;
            }
        }
        Some((count, sum_d2))
    }
}

/// Reject clouds whose points are all identical or all collinear; return an
/// extent estimate (between half the diameter and the diameter).
fn check_spread(pts: &[Vec3], which: &str) -> Result<f64> {
    let farthest = |from: &Vec3| -> usize {
        let mut best = 0usize;
        let mut best_d2 = -1.0f64;
        for (i, p) in pts.iter().enumerate() {
            let d2 = dist2(from, p);
            if d2 > best_d2 {
                best_d2 = d2;
                best = i;
            }
        }
        best
    };
    let ia = farthest(&pts[0]);
    let ib = farthest(&pts[ia]);
    let pa = pts[ia];
    let extent = dist(&pa, &pts[ib]);
    let scale = pts
        .iter()
        .flat_map(|p| p.iter())
        .fold(0.0f64, |m, v| m.max(v.abs()));
    if extent <= 1e-12 * scale || extent == 0.0 {
        return Err(VisionError::InvalidInput(format!(
            "ransac_registration: all {which} points are identical; a rotation cannot be \
             determined"
        )));
    }
    let dir = scale_vec(&sub(&pts[ib], &pa), 1.0 / extent);
    let max_perp = pts
        .iter()
        .map(|p| norm(&cross(&sub(p, &pa), &dir)))
        .fold(0.0f64, f64::max);
    if max_perp <= 1e-9 * extent {
        return Err(VisionError::InvalidInput(format!(
            "ransac_registration: all {which} points are collinear; the rotation about their \
             common line cannot be determined"
        )));
    }
    Ok(extent)
}

/// Draw a well-conditioned source triangle (see the `ransac_registration`
/// docs), or `None` after `MAX_TRIANGLE_ATTEMPTS` failures.
fn sample_source_triangle(pts: &[Vec3], rng: &mut LcgRng, min_side: f64) -> Option<[Vec3; 3]> {
    let n = pts.len();
    for _ in 0..MAX_TRIANGLE_ATTEMPTS {
        let i0 = rng.next_usize(n);
        let i1 = rng.next_usize(n);
        let i2 = rng.next_usize(n);
        if i0 == i1 || i1 == i2 || i0 == i2 {
            continue;
        }
        let tri = [pts[i0], pts[i1], pts[i2]];
        let sides = [
            dist(&tri[0], &tri[1]),
            dist(&tri[1], &tri[2]),
            dist(&tri[2], &tri[0]),
        ];
        let shortest = sides[0].min(sides[1]).min(sides[2]);
        let longest = sides[0].max(sides[1]).max(sides[2]);
        if shortest < min_side {
            continue;
        }
        let twice_area = norm(&cross(&sub(&tri[1], &tri[0]), &sub(&tri[2], &tri[0])));
        let height = twice_area / longest;
        if height >= MIN_HEIGHT_RATIO * longest {
            return Some(tri);
        }
    }
    None
}

/// Orthonormal frame `[e1, e2, e3]` of a triangle: `e1` along the first
/// edge, `e3` normal to the triangle. `None` for a (near-)collinear triangle.
fn triangle_frame(tri: &[Vec3; 3]) -> Option<[Vec3; 3]> {
    let ab = sub(&tri[1], &tri[0]);
    let ac = sub(&tri[2], &tri[0]);
    let lab = norm(&ab);
    let n = cross(&ab, &ac);
    let ln = norm(&n);
    if lab <= 0.0 || ln <= 1e-12 * lab * norm(&ac) {
        return None;
    }
    let e1 = scale_vec(&ab, 1.0 / lab);
    let e3 = scale_vec(&n, 1.0 / ln);
    let e2 = cross(&e3, &e1);
    Some([e1, e2, e3])
}

/// Rotation taking source frame vectors onto target frame vectors:
/// `R = Σ_k t_k s_kᵀ` (proper by construction).
fn frame_rotation(s: &[Vec3; 3], t: &[Vec3; 3]) -> Mat3 {
    let mut r = [[0.0f64; 3]; 3];
    for (tk, sk) in t.iter().zip(s.iter()) {
        for (i, row) in r.iter_mut().enumerate() {
            for (j, v) in row.iter_mut().enumerate() {
                *v += tk[i] * sk[j];
            }
        }
    }
    r
}

// ─────────────────────────────────────────────────────────────────────────────
// Kabsch
// ─────────────────────────────────────────────────────────────────────────────

/// Least-squares rigid fit of `tgt ≈ R·src + t`.
#[derive(Debug, Clone, Copy)]
struct RigidFit {
    r: Mat3,
    t: Vec3,
    /// Numerical rank (0–3) of the centred cross-covariance.
    rank: usize,
}

/// Kabsch algorithm: the rigid motion minimising `Σ |R·s_k + t − t_k|²`.
///
/// With `H = Σ (s_k − s̄)(t_k − t̄)ᵀ = U Σ Vᵀ` the optimal rotation is
/// `R = V·diag(1, 1, d)·Uᵀ`, the sign `d = det(V·Uᵀ)` acting on the direction
/// of the **smallest** singular value. It is evaluated as
/// `R = v₁u₁ᵀ + v₂u₂ᵀ + (v₁×v₂)(u₁×u₂)ᵀ` with `(u₁, v₁)`, `(u₂, v₂)` the two
/// largest singular directions selected **by value**, which is that formula
/// and never depends on the order or on the null-space columns returned by
/// the SVD. The result is always a proper rotation:
/// * rank ≥ 2 (non-collinear correspondences): `R` is unique;
/// * rank 1 (collinear): the minimal-angle rotation turning `u₁` into `v₁`;
/// * rank 0 (coincident points): the identity.
///
/// Errors if the SVD fails or the computed `R` is not orthogonal to 1e-9.
fn kabsch(src: &[Vec3], tgt: &[Vec3]) -> Result<RigidFit> {
    if src.is_empty() || src.len() != tgt.len() {
        return Err(VisionError::InvalidParameter(
            "kabsch: point sets must be non-empty and of equal length".to_string(),
        ));
    }
    let mu_s = centroid_of(src);
    let mu_t = centroid_of(tgt);
    let mut h = [[0.0f64; 3]; 3];
    let mut ss = 0.0f64;
    let mut st = 0.0f64;
    for (s, t) in src.iter().zip(tgt.iter()) {
        let ds = sub(s, &mu_s);
        let dt = sub(t, &mu_t);
        for (r, row) in h.iter_mut().enumerate() {
            for (c, v) in row.iter_mut().enumerate() {
                *v += ds[r] * dt[c];
            }
        }
        ss += dot(&ds, &ds);
        st += dot(&dt, &dt);
    }
    let scale = (ss * st).sqrt();

    let (r, rank) = if scale <= 0.0 || !scale.is_finite() {
        (IDENTITY3, 0)
    } else {
        let h_arr = Array2::from_shape_fn((3, 3), |(i, j)| h[i][j]);
        let (u, s, vt) =
            svd(&h_arr.view(), false, None).map_err(|e| VisionError::LinAlgError(e.to_string()))?;
        if u.shape() != [3, 3] || vt.shape() != [3, 3] || s.len() != 3 {
            return Err(VisionError::LinAlgError(
                "kabsch: unexpected SVD shapes for a 3×3 matrix".to_string(),
            ));
        }
        let mut idx = [0usize, 1, 2];
        idx.sort_by(|&a, &b| s[b].total_cmp(&s[a]));
        let (s1, s2, s3) = (s[idx[0]], s[idx[1]], s[idx[2]]);
        if s1 <= RANK_REL_TOL * scale {
            (IDENTITY3, 0)
        } else {
            let col = |k: usize| [u[[0, k]], u[[1, k]], u[[2, k]]];
            let row = |k: usize| [vt[[k, 0]], vt[[k, 1]], vt[[k, 2]]];
            let u1 = normalized(&col(idx[0]))?;
            let v1 = normalized(&row(idx[0]))?;
            if s2 <= RANK_REL_TOL * s1 {
                (min_rotation(&u1, &v1), 1)
            } else {
                // Gram–Schmidt guards against slightly non-orthogonal SVD output.
                let u2 = normalized(&orthogonal_part(&col(idx[1]), &u1))?;
                let v2 = normalized(&orthogonal_part(&row(idx[1]), &v1))?;
                let u3 = cross(&u1, &u2);
                let v3 = cross(&v1, &v2);
                let mut r = [[0.0f64; 3]; 3];
                for (i, rrow) in r.iter_mut().enumerate() {
                    for (j, v) in rrow.iter_mut().enumerate() {
                        *v = v1[i] * u1[j] + v2[i] * u2[j] + v3[i] * u3[j];
                    }
                }
                let rank = if s3 > RANK_REL_TOL * s1 { 3 } else { 2 };
                (r, rank)
            }
        }
    };

    if !is_rotation(&r, ORTHO_TOL) {
        return Err(VisionError::LinAlgError(
            "kabsch: computed rotation is not orthogonal with det +1".to_string(),
        ));
    }
    let t = translation_for(&r, &mu_s, &mu_t);
    Ok(RigidFit { r, t, rank })
}

/// Crate-internal entry point to [`kabsch`]: `(R, t)` with `R` a proper
/// rotation for every input (see [`kabsch`] for the rank-deficient cases).
pub(crate) fn kabsch_rigid(src: &[Vec3], tgt: &[Vec3]) -> Result<(Mat3, Vec3)> {
    kabsch(src, tgt).map(|f| (f.r, f.t))
}

/// Minimal-angle rotation turning unit vector `a` into unit vector `b`.
fn min_rotation(a: &Vec3, b: &Vec3) -> Mat3 {
    let c = dot(a, b);
    let v = cross(a, b);
    if c <= -1.0 + 1e-12 {
        // Antiparallel: half turn about a deterministic axis ⟂ a.
        let k = if a[0].abs() <= a[1].abs() && a[0].abs() <= a[2].abs() {
            0
        } else if a[1].abs() <= a[2].abs() {
            1
        } else {
            2
        };
        let mut e = [0.0f64; 3];
        e[k] = 1.0;
        let p = cross(a, &e);
        let lp = norm(&p);
        let p = scale_vec(&p, 1.0 / lp);
        let mut r = [[0.0f64; 3]; 3];
        for (i, row) in r.iter_mut().enumerate() {
            for (j, x) in row.iter_mut().enumerate() {
                *x = 2.0 * p[i] * p[j] - if i == j { 1.0 } else { 0.0 };
            }
        }
        return r;
    }
    // Rodrigues: R = I + [v]× + [v]×² / (1 + c).
    let vx = [[0.0, -v[2], v[1]], [v[2], 0.0, -v[0]], [-v[1], v[0], 0.0]];
    let vx2 = mat_mul(&vx, &vx);
    let f = 1.0 / (1.0 + c);
    let mut r = IDENTITY3;
    for (i, row) in r.iter_mut().enumerate() {
        for (j, x) in row.iter_mut().enumerate() {
            *x += vx[i][j] + f * vx2[i][j];
        }
    }
    r
}

fn is_rotation(r: &Mat3, tol: f64) -> bool {
    for i in 0..3 {
        for j in 0..3 {
            let d = r[0][i] * r[0][j] + r[1][i] * r[1][j] + r[2][i] * r[2][j];
            let want = if i == j { 1.0 } else { 0.0 };
            if (d - want).abs() > tol || d.is_nan() {
                return false;
            }
        }
    }
    (det3(r) - 1.0).abs() <= tol
}

// ─────────────────────────────────────────────────────────────────────────────
// Small helpers
// ─────────────────────────────────────────────────────────────────────────────

fn cloud_points(c: &PointCloud) -> Vec<Vec3> {
    (0..c.n_points())
        .map(|i| [c.points[[i, 0]], c.points[[i, 1]], c.points[[i, 2]]])
        .collect()
}

/// Inlier count and sum of squared distances of `pts` against the tree.
fn alignment_stats(pts: &[Vec3], tree: &PointKdTree, mcd2: f64) -> (usize, f64) {
    let mut count = 0usize;
    let mut sum_d2 = 0.0f64;
    for p in pts {
        if let Some((_, d2)) = tree.nearest_within(p, mcd2) {
            count += 1;
            sum_d2 += d2;
        }
    }
    (count, sum_d2)
}

fn rmse_of(count: usize, sum_d2: f64) -> f64 {
    if count == 0 {
        0.0
    } else {
        (sum_d2 / count as f64).sqrt()
    }
}

fn build_transform(r: &Mat3, t: &Vec3) -> Array2<f64> {
    let mut m = Array2::zeros((4, 4));
    for row in 0..3 {
        for col in 0..3 {
            m[[row, col]] = r[row][col];
        }
        m[[row, 3]] = t[row];
    }
    m[[3, 3]] = 1.0;
    m
}

fn centroid_of(pts: &[Vec3]) -> Vec3 {
    let n = pts.len().max(1) as f64;
    let mut s = [0.0f64; 3];
    for p in pts {
        s[0] += p[0];
        s[1] += p[1];
        s[2] += p[2];
    }
    [s[0] / n, s[1] / n, s[2] / n]
}

/// `t = μ_t − R·μ_s`.
fn translation_for(r: &Mat3, mu_s: &Vec3, mu_t: &Vec3) -> Vec3 {
    let rm = apply(r, &[0.0; 3], mu_s);
    sub(mu_t, &rm)
}

#[inline]
fn apply(r: &Mat3, t: &Vec3, p: &Vec3) -> Vec3 {
    [
        r[0][0] * p[0] + r[0][1] * p[1] + r[0][2] * p[2] + t[0],
        r[1][0] * p[0] + r[1][1] * p[1] + r[1][2] * p[2] + t[1],
        r[2][0] * p[0] + r[2][1] * p[1] + r[2][2] * p[2] + t[2],
    ]
}

fn mat_mul(a: &Mat3, b: &Mat3) -> Mat3 {
    let mut m = [[0.0f64; 3]; 3];
    for (i, row) in m.iter_mut().enumerate() {
        for (j, v) in row.iter_mut().enumerate() {
            *v = a[i][0] * b[0][j] + a[i][1] * b[1][j] + a[i][2] * b[2][j];
        }
    }
    m
}

fn det3(m: &Mat3) -> f64 {
    m[0][0] * (m[1][1] * m[2][2] - m[1][2] * m[2][1])
        - m[0][1] * (m[1][0] * m[2][2] - m[1][2] * m[2][0])
        + m[0][2] * (m[1][0] * m[2][1] - m[1][1] * m[2][0])
}

#[inline]
fn sub(a: &Vec3, b: &Vec3) -> Vec3 {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

#[inline]
fn dot(a: &Vec3, b: &Vec3) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

#[inline]
fn cross(a: &Vec3, b: &Vec3) -> Vec3 {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

#[inline]
fn norm(a: &Vec3) -> f64 {
    dot(a, a).sqrt()
}

#[inline]
fn dist(a: &Vec3, b: &Vec3) -> f64 {
    dist2(a, b).sqrt()
}

#[inline]
fn scale_vec(a: &Vec3, s: f64) -> Vec3 {
    [a[0] * s, a[1] * s, a[2] * s]
}

/// `a − (a·u) u` for unit `u`.
fn orthogonal_part(a: &Vec3, u: &Vec3) -> Vec3 {
    let d = dot(a, u);
    [a[0] - d * u[0], a[1] - d * u[1], a[2] - d * u[2]]
}

fn normalized(a: &Vec3) -> Result<Vec3> {
    let n = norm(a);
    if n > 1e-6 && n.is_finite() {
        Ok(scale_vec(a, 1.0 / n))
    } else {
        Err(VisionError::LinAlgError(
            "kabsch: degenerate singular vector returned by the SVD".to_string(),
        ))
    }
}

// ─────────────────────────────────────────────────────────────────────────────
// Random numbers
// ─────────────────────────────────────────────────────────────────────────────

/// 64-bit linear congruential generator (period 2⁶⁴) for reproducible RANSAC.
struct LcgRng {
    state: u64,
}

impl LcgRng {
    /// The seed is scrambled (SplitMix64 finaliser) so that nearby seeds give
    /// unrelated streams.
    fn new(seed: u64) -> Self {
        let mut z = seed.wrapping_add(0x9E37_79B9_7F4A_7C15);
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        LcgRng {
            state: z ^ (z >> 31),
        }
    }

    fn next_u64(&mut self) -> u64 {
        self.state = self
            .state
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        self.state
    }

    /// Uniform integer in `0..bound` (0 when `bound == 0`).
    ///
    /// Uses the **high** bits (multiply-high): the low bits of a
    /// power-of-two-modulus LCG have short periods (bit `k` has period
    /// `2^(k+1)`), so `state % bound` would be badly non-random.
    fn next_usize(&mut self, bound: usize) -> usize {
        ((u128::from(self.next_u64()) * bound as u128) >> 64) as usize
    }
}
