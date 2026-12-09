use super::*;
use approx::assert_abs_diff_eq;

/// Build a simple cube-like point cloud for testing.
fn make_cube(n: usize) -> PointCloud {
    let step = 1.0 / (n as f64 - 1.0).max(1.0);
    let mut pts = Vec::with_capacity(n * n * n);
    for i in 0..n {
        for j in 0..n {
            for k in 0..n {
                pts.push([i as f64 * step, j as f64 * step, k as f64 * step]);
            }
        }
    }
    PointCloud::from_vec(pts)
}

#[test]
fn test_pointcloud_new_valid() {
    let arr = Array2::zeros((10, 3));
    let pc = PointCloud::new(arr);
    assert!(pc.is_ok());
    assert_eq!(pc.map(|p| p.n_points()).unwrap_or(0), 10);
}

#[test]
fn test_pointcloud_new_invalid_shape() {
    let arr = Array2::zeros((10, 2));
    let pc = PointCloud::new(arr);
    assert!(pc.is_err());
}

#[test]
fn test_from_vec_and_n_points() {
    let pts = vec![[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]];
    let pc = PointCloud::from_vec(pts);
    assert_eq!(pc.n_points(), 3);
}

#[test]
fn test_centroid() {
    let pts = vec![
        [1.0, 0.0, 0.0],
        [-1.0, 0.0, 0.0],
        [0.0, 2.0, 0.0],
        [0.0, -2.0, 0.0],
    ];
    let pc = PointCloud::from_vec(pts);
    let c = pc.centroid();
    assert_abs_diff_eq!(c[0], 0.0, epsilon = 1e-12);
    assert_abs_diff_eq!(c[1], 0.0, epsilon = 1e-12);
    assert_abs_diff_eq!(c[2], 0.0, epsilon = 1e-12);
}

#[test]
fn test_bounding_box() {
    let pts = vec![[0.0, 1.0, -1.0], [3.0, -2.0, 5.0]];
    let pc = PointCloud::from_vec(pts);
    let (mn, mx) = pc.bounding_box();
    assert_abs_diff_eq!(mn[0], 0.0, epsilon = 1e-12);
    assert_abs_diff_eq!(mn[1], -2.0, epsilon = 1e-12);
    assert_abs_diff_eq!(mn[2], -1.0, epsilon = 1e-12);
    assert_abs_diff_eq!(mx[0], 3.0, epsilon = 1e-12);
    assert_abs_diff_eq!(mx[1], 1.0, epsilon = 1e-12);
    assert_abs_diff_eq!(mx[2], 5.0, epsilon = 1e-12);
}

#[test]
fn test_voxel_downsample_reduces_count() {
    let cloud = make_cube(5); // 125 points on a 1×1×1 grid
    let downsampled = cloud.voxel_downsample(0.5).expect("downsample failed");
    assert!(
        downsampled.n_points() < cloud.n_points(),
        "Downsampled count {} should be < original {}",
        downsampled.n_points(),
        cloud.n_points()
    );
}

#[test]
fn test_voxel_downsample_empty() {
    let cloud = PointCloud::from_vec(vec![]);
    let down = cloud
        .voxel_downsample(0.1)
        .expect("downsample of empty failed");
    assert_eq!(down.n_points(), 0);
}

#[test]
fn test_statistical_outlier_removal() {
    // Cloud with one outlier far away.
    let mut pts: Vec<[f64; 3]> = (0..20)
        .flat_map(|i| (0..20).map(move |j| [i as f64 * 0.1, j as f64 * 0.1, 0.0]))
        .collect();
    pts.push([100.0, 100.0, 100.0]); // clear outlier
    let cloud = PointCloud::from_vec(pts.clone());
    let n_before = cloud.n_points();
    let filtered = cloud
        .remove_statistical_outliers(5, 1.0)
        .expect("filter failed");
    assert!(
        filtered.n_points() < n_before,
        "outlier removal should reduce count"
    );
}

#[test]
fn test_normal_estimation_unit_length() {
    let mut cloud = make_cube(4); // 64 points
    cloud.estimate_normals(6).expect("normal estimation failed");
    let nrm = cloud.normals.as_ref().expect("normals should be set");
    let n = cloud.n_points();
    for i in 0..n {
        let nx = nrm[[i, 0]];
        let ny = nrm[[i, 1]];
        let nz = nrm[[i, 2]];
        let len = (nx * nx + ny * ny + nz * nz).sqrt();
        assert_abs_diff_eq!(len, 1.0, epsilon = 1e-6);
    }
}

#[test]
fn test_kdtree_knn() {
    let pts = vec![
        [0.0, 0.0, 0.0],
        [1.0, 0.0, 0.0],
        [2.0, 0.0, 0.0],
        [3.0, 0.0, 0.0],
    ];
    let cloud = PointCloud::from_vec(pts);
    let tree = PointKdTree::build(&cloud);
    let result = tree.knn(&[0.5, 0.0, 0.0], 2);
    assert_eq!(result.len(), 2);
    // Nearest should be index 0 or 1 (both at dist² 0.25).
    let indices: Vec<usize> = result.iter().map(|(i, _)| *i).collect();
    assert!(indices.contains(&0) || indices.contains(&1));
}

#[test]
fn test_kdtree_radius_search() {
    let pts = vec![[0.0, 0.0, 0.0], [0.5, 0.0, 0.0], [2.0, 0.0, 0.0]];
    let cloud = PointCloud::from_vec(pts);
    let tree = PointKdTree::build(&cloud);
    let result = tree.radius_search(&[0.0, 0.0, 0.0], 1.0);
    // Points at 0.0 and 0.5 should be within radius 1.0.
    assert_eq!(result.len(), 2);
}

#[test]
fn test_icp_identical_clouds_converges() {
    let cloud = make_cube(3); // 27 points
    let result = icp(&cloud, &cloud, 1.0, 50, 1e-6).expect("ICP failed");
    // On identical clouds the very first iteration should find near-zero error
    // and converge. Fitness should be 1.0 (all inliers).
    assert!(result.converged || result.inlier_rmse < 1e-6);
    // The transformation should be close to identity.
    let t = &result.transformation;
    assert_abs_diff_eq!(t[[0, 0]], 1.0, epsilon = 1e-3);
    assert_abs_diff_eq!(t[[1, 1]], 1.0, epsilon = 1e-3);
    assert_abs_diff_eq!(t[[2, 2]], 1.0, epsilon = 1e-3);
    assert_abs_diff_eq!(t[[0, 3]], 0.0, epsilon = 1e-3);
}

#[test]
fn test_ransac_registration_recovers_translation() {
    // Source shifted by (1, 0, 0).
    let source = make_cube(3);
    let target_pts: Vec<[f64; 3]> = (0..source.n_points())
        .map(|i| {
            [
                source.points[[i, 0]] + 1.0,
                source.points[[i, 1]],
                source.points[[i, 2]],
            ]
        })
        .collect();
    let target = PointCloud::from_vec(target_pts.clone());
    let result = ransac_registration(&source, &target, 0.2, 100, 42).expect("RANSAC failed");
    // The cube has 24 rotational symmetries, so 24 rigid maps align it
    // perfectly with the shifted cube; any of them is a correct answer.
    // What must hold: a proper rotation, a perfect fit, every transformed
    // source point on a target point, and tx in {1, 2}.
    let t = &result.transformation;
    assert_proper_rigid(t, 1e-9);
    assert!(
        (result.fitness - 1.0).abs() < 1e-12,
        "fitness {}",
        result.fitness
    );
    assert!(result.inlier_rmse < 1e-9, "rmse {}", result.inlier_rmse);
    let tx = t[[0, 3]];
    assert!(
        (tx - 1.0).abs() < 1e-9 || (tx - 2.0).abs() < 1e-9,
        "Expected tx in {{1, 2}}, got {tx}"
    );
    for i in 0..source.n_points() {
        let p = apply_t(t, &row(&source, i));
        let hit = target_pts.iter().any(|q| dist2(&p, q) < 1e-18);
        assert!(
            hit,
            "transformed source point {i} = {p:?} is not on the target"
        );
    }
}

// ───────────── registration test helpers ─────────────

/// SplitMix64 generator, independent of the code under test.
struct TestRng(u64);
impl TestRng {
    fn next_f64(&mut self) -> f64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^= z >> 31;
        (z >> 11) as f64 / (1u64 << 53) as f64
    }
}

/// `n` uniformly random points in an anisotropic box: no symmetry.
fn random_cloud(n: usize, seed: u64, extent: [f64; 3]) -> Vec<[f64; 3]> {
    let mut rng = TestRng(seed);
    (0..n)
        .map(|_| {
            [
                rng.next_f64() * extent[0],
                rng.next_f64() * extent[1],
                rng.next_f64() * extent[2],
            ]
        })
        .collect()
}

fn rotation(axis: [f64; 3], angle_deg: f64) -> [[f64; 3]; 3] {
    let n = (axis[0] * axis[0] + axis[1] * axis[1] + axis[2] * axis[2]).sqrt();
    let (x, y, z) = (axis[0] / n, axis[1] / n, axis[2] / n);
    let th = angle_deg.to_radians();
    let (s, c) = th.sin_cos();
    let v = 1.0 - c;
    [
        [c + x * x * v, x * y * v - z * s, x * z * v + y * s],
        [y * x * v + z * s, c + y * y * v, y * z * v - x * s],
        [z * x * v - y * s, z * y * v + x * s, c + z * z * v],
    ]
}

fn apply_rt(r: &[[f64; 3]; 3], t: &[f64; 3], p: &[f64; 3]) -> [f64; 3] {
    let mut o = [0.0; 3];
    for (k, ok) in o.iter_mut().enumerate() {
        *ok = r[k][0] * p[0] + r[k][1] * p[1] + r[k][2] * p[2] + t[k];
    }
    o
}

fn apply_t(t: &Array2<f64>, p: &[f64; 3]) -> [f64; 3] {
    let mut o = [0.0; 3];
    for (k, ok) in o.iter_mut().enumerate() {
        *ok = t[[k, 0]] * p[0] + t[[k, 1]] * p[1] + t[[k, 2]] * p[2] + t[[k, 3]];
    }
    o
}

fn row(c: &PointCloud, i: usize) -> [f64; 3] {
    [c.points[[i, 0]], c.points[[i, 1]], c.points[[i, 2]]]
}

/// Assert the 4×4 matrix is [R | t; 0 0 0 1] with R orthogonal, det +1.
fn assert_proper_rigid(t: &Array2<f64>, tol: f64) {
    assert_eq!(t.shape(), &[4, 4]);
    for r in 0..3 {
        for c in 0..3 {
            let mut dot = 0.0;
            for k in 0..3 {
                dot += t[[k, r]] * t[[k, c]];
            }
            let want = if r == c { 1.0 } else { 0.0 };
            assert!(
                (dot - want).abs() < tol,
                "RᵀR[{r}][{c}] = {dot}, not orthogonal: {t:?}"
            );
        }
    }
    let det = t[[0, 0]] * (t[[1, 1]] * t[[2, 2]] - t[[1, 2]] * t[[2, 1]])
        - t[[0, 1]] * (t[[1, 0]] * t[[2, 2]] - t[[1, 2]] * t[[2, 0]])
        + t[[0, 2]] * (t[[1, 0]] * t[[2, 1]] - t[[1, 1]] * t[[2, 0]]);
    assert!((det - 1.0).abs() < tol, "det(R) = {det}: {t:?}");
    for c in 0..3 {
        assert_eq!(t[[3, c]], 0.0);
    }
    assert_eq!(t[[3, 3]], 1.0);
}

fn assert_transform_close(t: &Array2<f64>, r0: &[[f64; 3]; 3], t0: &[f64; 3], tol: f64) {
    for r in 0..3 {
        for c in 0..3 {
            assert!(
                (t[[r, c]] - r0[r][c]).abs() < tol,
                "R[{r}][{c}] = {} vs {}: {t:?}",
                t[[r, c]],
                r0[r][c]
            );
        }
        assert!(
            (t[[r, 3]] - t0[r]).abs() < tol,
            "t[{r}] = {} vs {}: {t:?}",
            t[[r, 3]],
            t0[r]
        );
    }
}

const SKEW_AXIS: [f64; 3] = [0.3, -0.5, 0.8];
const T0: [f64; 3] = [0.15, -0.1, 0.12]; // ≈ 11 × max_correspondence_dist
const MCD: f64 = 0.02;
const BOX: [f64; 3] = [1.0, 0.7, 0.45];

#[test]
fn test_ransac_recovers_rigid_transform_asymmetric() {
    let r0 = rotation(SKEW_AXIS, 40.0);
    for seed in [1u64, 2, 3, 4, 5, 6] {
        let src = random_cloud(120, 1000 + seed, BOX);
        let tgt: Vec<[f64; 3]> = src.iter().map(|p| apply_rt(&r0, &T0, p)).collect();
        let res = ransac_registration(
            &PointCloud::from_vec(src),
            &PointCloud::from_vec(tgt),
            MCD,
            200,
            seed,
        )
        .expect("registration failed");
        assert_proper_rigid(&res.transformation, 1e-9);
        assert_transform_close(&res.transformation, &r0, &T0, 1e-6);
        assert!((res.fitness - 1.0).abs() < 1e-12, "fitness {}", res.fitness);
        assert!(res.inlier_rmse < 1e-9, "rmse {}", res.inlier_rmse);
    }
}

#[test]
fn test_ransac_recovers_rigid_transform_with_target_outliers() {
    let r0 = rotation(SKEW_AXIS, 40.0);
    for seed in [11u64, 12, 13, 14, 15] {
        let src = random_cloud(120, 2000 + seed, BOX);
        let mut tgt: Vec<[f64; 3]> = src.iter().map(|p| apply_rt(&r0, &T0, p)).collect();
        // 30 % extra clutter around the transformed object.
        let clutter = random_cloud(36, 3000 + seed, [1.4, 1.4, 1.4]);
        tgt.extend(clutter.iter().map(|p| [p[0] - 0.4, p[1] - 0.5, p[2] - 0.4]));
        let res = ransac_registration(
            &PointCloud::from_vec(src),
            &PointCloud::from_vec(tgt),
            MCD,
            200,
            seed,
        )
        .expect("registration failed");
        assert_proper_rigid(&res.transformation, 1e-9);
        assert_transform_close(&res.transformation, &r0, &T0, 1e-6);
        assert!((res.fitness - 1.0).abs() < 1e-12, "fitness {}", res.fitness);
    }
}

#[test]
fn test_ransac_recovers_rigid_transform_partial_overlap() {
    let r0 = rotation(SKEW_AXIS, 40.0);
    for seed in [21u64, 22, 23, 24, 25] {
        let object = random_cloud(200, 4000 + seed, BOX);
        // The source sees x < 0.7, the target sees x > 0.3 (transformed).
        let tgt: Vec<[f64; 3]> = object
            .iter()
            .filter(|p| p[0] > 0.3)
            .map(|p| apply_rt(&r0, &T0, p))
            .collect();
        // Source points without a counterpart are kept only when they are
        // clearly away from every target point, so the true overlap
        // fraction is unambiguous.
        let src: Vec<[f64; 3]> = object
            .iter()
            .filter(|p| p[0] < 0.7)
            .filter(|p| {
                p[0] > 0.3 || {
                    let q = apply_rt(&r0, &T0, p);
                    tgt.iter().all(|t| dist2(&q, t) > (3.0 * MCD) * (3.0 * MCD))
                }
            })
            .copied()
            .collect();
        let overlap = src.iter().filter(|p| p[0] > 0.3).count() as f64 / src.len() as f64;
        assert!(overlap > 0.4 && overlap < 0.8, "overlap {overlap}");
        let res = ransac_registration(
            &PointCloud::from_vec(src),
            &PointCloud::from_vec(tgt),
            MCD,
            300,
            seed,
        )
        .expect("registration failed");
        assert_proper_rigid(&res.transformation, 1e-9);
        assert_transform_close(&res.transformation, &r0, &T0, 1e-6);
        assert!(
            (res.fitness - overlap).abs() < 1e-12,
            "fitness {} vs overlap {overlap}",
            res.fitness
        );
        assert!(res.inlier_rmse < 1e-9, "rmse {}", res.inlier_rmse);
    }
}

#[test]
fn test_ransac_is_deterministic() {
    let r0 = rotation(SKEW_AXIS, 40.0);
    let src = PointCloud::from_vec(random_cloud(100, 77, BOX));
    let tgt_pts: Vec<[f64; 3]> = (0..src.n_points())
        .map(|i| apply_rt(&r0, &T0, &row(&src, i)))
        .collect();
    let tgt = PointCloud::from_vec(tgt_pts);
    let a = ransac_registration(&src, &tgt, MCD, 200, 9).expect("run a");
    let b = ransac_registration(&src, &tgt, MCD, 200, 9).expect("run b");
    assert_transform_close(&a.transformation, &r0, &T0, 1e-6);
    for (x, y) in a.transformation.iter().zip(b.transformation.iter()) {
        assert_eq!(x.to_bits(), y.to_bits());
    }
    assert_eq!(a.fitness.to_bits(), b.fitness.to_bits());
    assert_eq!(a.inlier_rmse.to_bits(), b.inlier_rmse.to_bits());
    assert_eq!(a.n_iterations, b.n_iterations);
    for seed in [10u64, 31, 4242] {
        let c = ransac_registration(&src, &tgt, MCD, 200, seed).expect("run c");
        for (x, y) in a.transformation.iter().zip(c.transformation.iter()) {
            assert!((x - y).abs() < 1e-6, "seed {seed}: {x} vs {y}");
        }
    }
}

#[test]
fn test_ransac_degenerate_inputs_are_errors() {
    let good = PointCloud::from_vec(random_cloud(30, 5, BOX));
    let line: Vec<[f64; 3]> = (0..20)
        .map(|i| {
            let s = i as f64 * 0.1;
            [1.0 + s, 2.0 - 0.5 * s, 0.25 * s]
        })
        .collect();
    let line = PointCloud::from_vec(line);
    let same = PointCloud::from_vec(vec![[0.3, -0.2, 0.9]; 10]);
    for (src, tgt) in [(&line, &good), (&good, &line)] {
        let msg = ransac_registration(src, tgt, MCD, 50, 1)
            .err()
            .map(|e| e.to_string())
            .unwrap_or_default();
        assert!(msg.contains("collinear"), "got: {msg:?}");
    }
    for (src, tgt) in [(&same, &good), (&good, &same)] {
        let msg = ransac_registration(src, tgt, MCD, 50, 1)
            .err()
            .map(|e| e.to_string())
            .unwrap_or_default();
        assert!(msg.contains("identical"), "got: {msg:?}");
    }
    // A tetrahedron and the same tetrahedron scaled ×3: no triangle of one
    // is congruent to a triangle of the other.
    let tet = vec![
        [0.0, 0.0, 0.0],
        [1.0, 0.0, 0.0],
        [0.0, 1.3, 0.0],
        [0.0, 0.0, 1.7],
    ];
    let big: Vec<[f64; 3]> = tet
        .iter()
        .map(|p| [3.0 * p[0], 3.0 * p[1], 3.0 * p[2]])
        .collect();
    let msg = ransac_registration(
        &PointCloud::from_vec(tet.clone()),
        &PointCloud::from_vec(big),
        MCD,
        100,
        1,
    )
    .err()
    .map(|e| e.to_string())
    .unwrap_or_default();
    assert!(msg.contains("no hypothesis"), "got: {msg:?}");
    // Zero iterations cannot produce a hypothesis either.
    let tet_c = PointCloud::from_vec(tet);
    let msg = ransac_registration(&tet_c, &tet_c, MCD, 0, 1)
        .err()
        .map(|e| e.to_string())
        .unwrap_or_default();
    assert!(msg.contains("no hypothesis"), "got: {msg:?}");
}

#[test]
fn test_icp_coplanar_cloud_gives_proper_rotation() {
    let mut pts = random_cloud(40, 99, [1.0, 0.8, 1.0]);
    for p in &mut pts {
        p[2] = 0.0;
    }
    let r0 = rotation(SKEW_AXIS, 8.0);
    let t0 = [0.02, -0.01, 0.03];
    let src = PointCloud::from_vec(pts.clone());
    let tgt = PointCloud::from_vec(pts.iter().map(|p| apply_rt(&r0, &t0, p)).collect());
    let res = icp(&src, &tgt, 1.0, 100, 1e-12).expect("icp failed");
    assert_proper_rigid(&res.transformation, 1e-9);
    // Identical correspondences on a plane (H symmetric, rank 2).
    let res = icp(&src, &src, 1.0, 10, 1e-12).expect("icp failed");
    assert_proper_rigid(&res.transformation, 1e-9);
    assert_transform_close(
        &res.transformation,
        &rotation([0.0, 0.0, 1.0], 0.0),
        &[0.0; 3],
        1e-9,
    );
}

#[test]
fn test_icp_collinear_cloud_gives_minimal_rotation() {
    // Source on the x axis, target the same segment rotated by 30° about z.
    // The rotation about the line itself is undetermined; `icp` returns
    // the minimal-angle rotation, which keeps e_z fixed.
    let src_pts: Vec<[f64; 3]> = (0..11).map(|i| [i as f64 * 0.1, 0.0, 0.0]).collect();
    let rz = rotation([0.0, 0.0, 1.0], 30.0);
    let tgt_pts: Vec<[f64; 3]> = src_pts
        .iter()
        .map(|p| apply_rt(&rz, &[0.0; 3], p))
        .collect();
    let src = PointCloud::from_vec(src_pts);
    let tgt = PointCloud::from_vec(tgt_pts);
    let res = icp(&src, &tgt, 10.0, 100, 1e-14).expect("icp failed");
    let t = &res.transformation;
    assert_proper_rigid(t, 1e-9);
    for k in 0..3 {
        let want = if k == 2 { 1.0 } else { 0.0 };
        assert!((t[[k, 2]] - want).abs() < 1e-9, "R e_z = column 2 of {t:?}");
    }
    // All points identical: H = 0, rotation is the identity.
    let same = PointCloud::from_vec(vec![[1.0, 2.0, 3.0]; 5]);
    let moved = PointCloud::from_vec(vec![[1.5, 2.0, 3.0]; 5]);
    let res = icp(&same, &moved, 1.0, 10, 1e-12).expect("icp failed");
    assert_proper_rigid(&res.transformation, 1e-9);
    assert_transform_close(
        &res.transformation,
        &rotation([0.0, 0.0, 1.0], 0.0),
        &[0.5, 0.0, 0.0],
        1e-12,
    );
}

#[test]
fn test_ransac_large_cloud_time_budget() {
    // 2,000 points, 200 iterations, noisy correspondences so that the
    // round-off early stop never fires: every iteration runs, and the
    // per-iteration caps must keep the total cost bounded.
    let r0 = rotation(SKEW_AXIS, 40.0);
    let src = random_cloud(2000, 123, [1.0, 1.0, 1.0]);
    let mut noise = TestRng(456);
    let tgt: Vec<[f64; 3]> = src
        .iter()
        .map(|p| {
            let q = apply_rt(&r0, &T0, p);
            [
                q[0] + (noise.next_f64() - 0.5) * 0.002,
                q[1] + (noise.next_f64() - 0.5) * 0.002,
                q[2] + (noise.next_f64() - 0.5) * 0.002,
            ]
        })
        .collect();
    let start = std::time::Instant::now();
    let res = ransac_registration(
        &PointCloud::from_vec(src),
        &PointCloud::from_vec(tgt),
        0.01,
        200,
        3,
    );
    let elapsed = start.elapsed();
    eprintln!(
        "2000-point RANSAC, 200 iterations: {elapsed:?}, fitness {:?}",
        res.as_ref().map(|r| r.fitness).ok()
    );
    assert!(elapsed.as_secs_f64() < 60.0, "took {elapsed:?}");
    let r = res.expect("a 2000-point cloud always yields some hypothesis");
    assert_proper_rigid(&r.transformation, 1e-9);
}

#[test]
fn test_crop_box() {
    let pts = vec![[0.5, 0.5, 0.5], [2.0, 0.5, 0.5], [-1.0, 0.5, 0.5]];
    let cloud = PointCloud::from_vec(pts);
    let cropped = cloud.crop_box(&[0.0, 0.0, 0.0], &[1.0, 1.0, 1.0]);
    assert_eq!(cropped.n_points(), 1);
}

#[test]
fn test_transform_identity() {
    let cloud = make_cube(2); // 8 points
    let t = Array2::<f64>::eye(4);
    let transformed = cloud.transform(&t).expect("transform failed");
    for i in 0..cloud.n_points() {
        for k in 0..3 {
            assert_abs_diff_eq!(
                cloud.points[[i, k]],
                transformed.points[[i, k]],
                epsilon = 1e-10
            );
        }
    }
}
