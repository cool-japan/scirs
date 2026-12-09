//! 3D Point Cloud Processing
//!
//! Provides data structures and algorithms for working with 3D point clouds,
//! including nearest-neighbor queries via a K-D tree, voxel downsampling,
//! outlier removal, normal estimation, and registration algorithms (ICP and
//! correspondence-free RANSAC global registration).

use crate::error::{Result, VisionError};
use scirs2_core::ndarray::Array2;
use scirs2_linalg::svd;

// ─────────────────────────────────────────────────────────────────────────────
// PointCloud
// ─────────────────────────────────────────────────────────────────────────────

/// 3D point cloud: n×3 matrix of (x, y, z) points.
///
/// Optionally carries per-point RGB colours (in \[0,1\]) and unit surface
/// normals.
#[derive(Debug, Clone)]
pub struct PointCloud {
    /// Shape (n, 3) – each row is `[x, y, z]`.
    pub points: Array2<f64>,
    /// Shape (n, 3) – RGB values in \[0, 1\].  `None` when unavailable.
    pub colors: Option<Array2<f64>>,
    /// Shape (n, 3) – unit surface normals.  `None` until
    /// [`PointCloud::estimate_normals`] is called.
    pub normals: Option<Array2<f64>>,
}

impl PointCloud {
    /// Create a new point cloud from an existing (n, 3) array.
    ///
    /// Returns `Err` when the second dimension is not 3.
    pub fn new(points: Array2<f64>) -> Result<Self> {
        let shape = points.shape();
        if shape.len() != 2 || shape[1] != 3 {
            return Err(VisionError::InvalidParameter(
                "PointCloud::new expects an (n, 3) array".to_string(),
            ));
        }
        Ok(Self {
            points,
            colors: None,
            normals: None,
        })
    }

    /// Convenience constructor from a `Vec` of `[f64; 3]` triples.
    pub fn from_vec(points: Vec<[f64; 3]>) -> Self {
        let n = points.len();
        let mut arr = Array2::zeros((n, 3));
        for (i, p) in points.iter().enumerate() {
            arr[[i, 0]] = p[0];
            arr[[i, 1]] = p[1];
            arr[[i, 2]] = p[2];
        }
        Self {
            points: arr,
            colors: None,
            normals: None,
        }
    }

    /// Number of points.
    #[inline]
    pub fn n_points(&self) -> usize {
        self.points.nrows()
    }

    /// Centroid (mean position) of the point cloud.
    pub fn centroid(&self) -> [f64; 3] {
        let n = self.n_points();
        if n == 0 {
            return [0.0; 3];
        }
        let mut sum = [0.0f64; 3];
        for i in 0..n {
            sum[0] += self.points[[i, 0]];
            sum[1] += self.points[[i, 1]];
            sum[2] += self.points[[i, 2]];
        }
        let n_f = n as f64;
        [sum[0] / n_f, sum[1] / n_f, sum[2] / n_f]
    }

    /// Axis-aligned bounding box: `(min_xyz, max_xyz)`.
    pub fn bounding_box(&self) -> ([f64; 3], [f64; 3]) {
        let n = self.n_points();
        if n == 0 {
            return ([0.0; 3], [0.0; 3]);
        }
        let mut mn = [f64::INFINITY; 3];
        let mut mx = [f64::NEG_INFINITY; 3];
        for i in 0..n {
            for k in 0..3 {
                let v = self.points[[i, k]];
                if v < mn[k] {
                    mn[k] = v;
                }
                if v > mx[k] {
                    mx[k] = v;
                }
            }
        }
        (mn, mx)
    }

    /// Voxel grid downsampling.
    ///
    /// Each voxel of side `voxel_size` retains the centroid of the points
    /// that fall into it.  Colours and normals are averaged when present.
    pub fn voxel_downsample(&self, voxel_size: f64) -> Result<PointCloud> {
        if voxel_size <= 0.0 {
            return Err(VisionError::InvalidParameter(
                "voxel_size must be positive".to_string(),
            ));
        }
        let n = self.n_points();
        if n == 0 {
            return PointCloud::new(Array2::zeros((0, 3)));
        }

        // Map each point to its voxel key.
        use std::collections::HashMap;
        // key → (sum_xyz, count, sum_rgb, sum_nrm)
        #[allow(clippy::type_complexity)]
        let mut voxels: HashMap<
            (i64, i64, i64),
            (Vec<[f64; 3]>, Vec<[f64; 3]>, Vec<[f64; 3]>),
        > = HashMap::new();

        for i in 0..n {
            let x = self.points[[i, 0]];
            let y = self.points[[i, 1]];
            let z = self.points[[i, 2]];
            let key = (
                (x / voxel_size).floor() as i64,
                (y / voxel_size).floor() as i64,
                (z / voxel_size).floor() as i64,
            );
            let entry = voxels
                .entry(key)
                .or_insert_with(|| (Vec::new(), Vec::new(), Vec::new()));
            entry.0.push([x, y, z]);
            if let Some(ref c) = self.colors {
                entry.1.push([c[[i, 0]], c[[i, 1]], c[[i, 2]]]);
            }
            if let Some(ref nrm) = self.normals {
                entry.2.push([nrm[[i, 0]], nrm[[i, 1]], nrm[[i, 2]]]);
            }
        }

        let m = voxels.len();
        let mut pts = Array2::zeros((m, 3));
        let has_colors = self.colors.is_some();
        let has_normals = self.normals.is_some();
        let mut cols: Option<Array2<f64>> = if has_colors {
            Some(Array2::zeros((m, 3)))
        } else {
            None
        };
        let mut nrms: Option<Array2<f64>> = if has_normals {
            Some(Array2::zeros((m, 3)))
        } else {
            None
        };

        for (idx, (_, (ps, cs, ns))) in voxels.iter().enumerate() {
            let cnt = ps.len() as f64;
            for k in 0..3 {
                pts[[idx, k]] = ps.iter().map(|p| p[k]).sum::<f64>() / cnt;
            }
            if let Some(ref mut ca) = cols {
                for k in 0..3 {
                    ca[[idx, k]] = cs.iter().map(|c| c[k]).sum::<f64>() / cnt;
                }
            }
            if let Some(ref mut na) = nrms {
                let mut nv = [0.0f64; 3];
                for k in 0..3 {
                    nv[k] = ns.iter().map(|n| n[k]).sum::<f64>() / cnt;
                }
                let len = (nv[0] * nv[0] + nv[1] * nv[1] + nv[2] * nv[2]).sqrt();
                if len > 1e-12 {
                    for k in 0..3 {
                        na[[idx, k]] = nv[k] / len;
                    }
                }
            }
        }

        Ok(PointCloud {
            points: pts,
            colors: cols,
            normals: nrms,
        })
    }

    /// Statistical outlier removal.
    ///
    /// For each point, computes the mean distance to its `nb_neighbors`
    /// nearest neighbours.  Points whose mean distance exceeds
    /// `global_mean + std_ratio * global_std` are removed.
    pub fn remove_statistical_outliers(
        &self,
        nb_neighbors: usize,
        std_ratio: f64,
    ) -> Result<PointCloud> {
        if nb_neighbors == 0 {
            return Err(VisionError::InvalidParameter(
                "nb_neighbors must be > 0".to_string(),
            ));
        }
        let n = self.n_points();
        if n <= nb_neighbors {
            // Not enough points; return a clone.
            return Ok(self.clone());
        }

        let tree = PointKdTree::build(self);
        let mut mean_dists = Vec::with_capacity(n);

        for i in 0..n {
            let q = [
                self.points[[i, 0]],
                self.points[[i, 1]],
                self.points[[i, 2]],
            ];
            // k+1 because the point itself is the first result.
            let nn = tree.knn(&q, nb_neighbors + 1);
            // Skip self (dist² == 0).
            let valid: Vec<f64> = nn
                .iter()
                .filter(|(_, d2)| *d2 > 1e-20)
                .map(|(_, d2)| d2.sqrt())
                .collect();
            if valid.is_empty() {
                mean_dists.push(0.0f64);
            } else {
                mean_dists.push(valid.iter().sum::<f64>() / valid.len() as f64);
            }
        }

        let global_mean = mean_dists.iter().sum::<f64>() / n as f64;
        let variance = mean_dists
            .iter()
            .map(|d| (d - global_mean).powi(2))
            .sum::<f64>()
            / n as f64;
        let global_std = variance.sqrt();
        let threshold = global_mean + std_ratio * global_std;

        let keep: Vec<usize> = mean_dists
            .iter()
            .enumerate()
            .filter(|(_, d)| **d <= threshold)
            .map(|(i, _)| i)
            .collect();

        Ok(self.select_indices(&keep))
    }

    /// Radius outlier removal.
    ///
    /// Removes points that have fewer than `nb_points` neighbours within
    /// `radius`.
    pub fn remove_radius_outliers(&self, nb_points: usize, radius: f64) -> Result<PointCloud> {
        if radius <= 0.0 {
            return Err(VisionError::InvalidParameter(
                "radius must be positive".to_string(),
            ));
        }
        let n = self.n_points();
        let tree = PointKdTree::build(self);
        let mut keep = Vec::with_capacity(n);

        for i in 0..n {
            let q = [
                self.points[[i, 0]],
                self.points[[i, 1]],
                self.points[[i, 2]],
            ];
            let neighbours = tree.radius_search(&q, radius);
            // Subtract 1 for the point itself.
            let cnt = neighbours.iter().filter(|(_, d2)| *d2 > 1e-20).count();
            if cnt >= nb_points {
                keep.push(i);
            }
        }

        Ok(self.select_indices(&keep))
    }

    /// Estimate surface normals via PCA on each point's k-nearest-neighbour
    /// neighbourhood.
    ///
    /// Normals are oriented towards the origin (simple heuristic).
    pub fn estimate_normals(&mut self, k: usize) -> Result<()> {
        if k < 3 {
            return Err(VisionError::InvalidParameter(
                "k must be >= 3 for normal estimation".to_string(),
            ));
        }
        let n = self.n_points();
        let tree = PointKdTree::build(self);
        let mut normals = Array2::zeros((n, 3));

        for i in 0..n {
            let q = [
                self.points[[i, 0]],
                self.points[[i, 1]],
                self.points[[i, 2]],
            ];
            let mut nn = tree.knn(&q, k + 1);
            // Include the point itself by keeping up to k neighbours.
            nn.truncate(k + 1);
            let nbrs: Vec<usize> = nn.iter().map(|(idx, _)| *idx).collect();

            // Compute centroid of the neighbourhood.
            let mut cen = [0.0f64; 3];
            for &j in &nbrs {
                cen[0] += self.points[[j, 0]];
                cen[1] += self.points[[j, 1]];
                cen[2] += self.points[[j, 2]];
            }
            let cnt = nbrs.len() as f64;
            cen[0] /= cnt;
            cen[1] /= cnt;
            cen[2] /= cnt;

            // Build 3×m centered matrix.
            let m_pts = nbrs.len();
            let mut mat = Array2::zeros((m_pts, 3));
            for (row, &j) in nbrs.iter().enumerate() {
                mat[[row, 0]] = self.points[[j, 0]] - cen[0];
                mat[[row, 1]] = self.points[[j, 1]] - cen[1];
                mat[[row, 2]] = self.points[[j, 2]] - cen[2];
            }

            // Covariance (3×3) = matT × mat.
            let cov = mat.t().dot(&mat);

            // SVD on the 3×3 covariance – the normal is the right singular
            // vector corresponding to the smallest singular value.
            let normal = match svd(&cov.view(), false, None) {
                Ok((_u, s, vt)) => {
                    // Singular values are in descending order; smallest is last.
                    let min_idx = if s[0] <= s[1] && s[0] <= s[2] {
                        0
                    } else if s[1] <= s[2] {
                        1
                    } else {
                        2
                    };
                    [vt[[min_idx, 0]], vt[[min_idx, 1]], vt[[min_idx, 2]]]
                }
                Err(_) => {
                    // Fall back to z-axis normal.
                    [0.0, 0.0, 1.0]
                }
            };

            // Orient towards origin.
            let dot = normal[0] * (-cen[0]) + normal[1] * (-cen[1]) + normal[2] * (-cen[2]);
            let sign = if dot < 0.0 { -1.0 } else { 1.0 };
            let len =
                (normal[0] * normal[0] + normal[1] * normal[1] + normal[2] * normal[2]).sqrt();
            if len > 1e-12 {
                normals[[i, 0]] = sign * normal[0] / len;
                normals[[i, 1]] = sign * normal[1] / len;
                normals[[i, 2]] = sign * normal[2] / len;
            } else {
                normals[[i, 0]] = 0.0;
                normals[[i, 1]] = 0.0;
                normals[[i, 2]] = 1.0;
            }
        }

        self.normals = Some(normals);
        Ok(())
    }

    /// Apply a 4×4 homogeneous transformation matrix.
    ///
    /// The input array must have shape (4, 4).
    pub fn transform(&self, t: &Array2<f64>) -> Result<PointCloud> {
        if t.shape() != [4, 4] {
            return Err(VisionError::InvalidParameter(
                "Transformation matrix must be 4×4".to_string(),
            ));
        }
        let n = self.n_points();
        let mut new_pts = Array2::zeros((n, 3));
        for i in 0..n {
            let x = self.points[[i, 0]];
            let y = self.points[[i, 1]];
            let z = self.points[[i, 2]];
            new_pts[[i, 0]] = t[[0, 0]] * x + t[[0, 1]] * y + t[[0, 2]] * z + t[[0, 3]];
            new_pts[[i, 1]] = t[[1, 0]] * x + t[[1, 1]] * y + t[[1, 2]] * z + t[[1, 3]];
            new_pts[[i, 2]] = t[[2, 0]] * x + t[[2, 1]] * y + t[[2, 2]] * z + t[[2, 3]];
        }
        let new_nrm = self.normals.as_ref().map(|nrm| {
            let mut nn = Array2::zeros((n, 3));
            for i in 0..n {
                let nx = nrm[[i, 0]];
                let ny = nrm[[i, 1]];
                let nz = nrm[[i, 2]];
                let rx = t[[0, 0]] * nx + t[[0, 1]] * ny + t[[0, 2]] * nz;
                let ry = t[[1, 0]] * nx + t[[1, 1]] * ny + t[[1, 2]] * nz;
                let rz = t[[2, 0]] * nx + t[[2, 1]] * ny + t[[2, 2]] * nz;
                let len = (rx * rx + ry * ry + rz * rz).sqrt();
                if len > 1e-12 {
                    nn[[i, 0]] = rx / len;
                    nn[[i, 1]] = ry / len;
                    nn[[i, 2]] = rz / len;
                }
            }
            nn
        });
        Ok(PointCloud {
            points: new_pts,
            colors: self.colors.clone(),
            normals: new_nrm,
        })
    }

    /// Axis-aligned bounding-box crop.
    ///
    /// Returns a new cloud containing only the points strictly inside
    /// `[min_pt, max_pt]` (inclusive bounds).
    pub fn crop_box(&self, min_pt: &[f64; 3], max_pt: &[f64; 3]) -> PointCloud {
        let n = self.n_points();
        let mut keep = Vec::with_capacity(n);
        for i in 0..n {
            let x = self.points[[i, 0]];
            let y = self.points[[i, 1]];
            let z = self.points[[i, 2]];
            if x >= min_pt[0]
                && x <= max_pt[0]
                && y >= min_pt[1]
                && y <= max_pt[1]
                && z >= min_pt[2]
                && z <= max_pt[2]
            {
                keep.push(i);
            }
        }
        self.select_indices(&keep)
    }

    // ─────────────────── internal helpers ───────────────────

    /// Build a sub-cloud from an index list.
    fn select_indices(&self, indices: &[usize]) -> PointCloud {
        let m = indices.len();
        let mut pts = Array2::zeros((m, 3));
        let mut cols: Option<Array2<f64>> = self.colors.as_ref().map(|_| Array2::zeros((m, 3)));
        let mut nrms: Option<Array2<f64>> = self.normals.as_ref().map(|_| Array2::zeros((m, 3)));

        for (row, &i) in indices.iter().enumerate() {
            for k in 0..3 {
                pts[[row, k]] = self.points[[i, k]];
            }
            if let (Some(ref mut ca), Some(ref c)) = (&mut cols, &self.colors) {
                for k in 0..3 {
                    ca[[row, k]] = c[[i, k]];
                }
            }
            if let (Some(ref mut na), Some(ref nrm)) = (&mut nrms, &self.normals) {
                for k in 0..3 {
                    na[[row, k]] = nrm[[i, k]];
                }
            }
        }

        PointCloud {
            points: pts,
            colors: cols,
            normals: nrms,
        }
    }
}

// ─────────────────────────────────────────────────────────────────────────────
// PointKdTree
// ─────────────────────────────────────────────────────────────────────────────

/// A simple recursive K-D tree for 3-D nearest-neighbour queries.
///
/// Built once from a [`PointCloud`], then used for multiple queries.
pub struct PointKdTree {
    nodes: Vec<KdNode>,
    points: Vec<[f64; 3]>,
}

#[derive(Clone)]
struct KdNode {
    /// Index into `PointKdTree::points`.
    point_idx: usize,
    /// Split axis (0 = x, 1 = y, 2 = z).
    axis: usize,
    left: Option<usize>,  // child node index
    right: Option<usize>, // child node index
    /// Axis-aligned bounds of all points in this subtree.
    lo: [f64; 3],
    hi: [f64; 3],
}

impl PointKdTree {
    /// Build the tree from a point cloud.
    pub fn build(cloud: &PointCloud) -> Self {
        let n = cloud.n_points();
        let pts: Vec<[f64; 3]> = (0..n)
            .map(|i| {
                [
                    cloud.points[[i, 0]],
                    cloud.points[[i, 1]],
                    cloud.points[[i, 2]],
                ]
            })
            .collect();
        let mut indices: Vec<usize> = (0..n).collect();
        let mut nodes: Vec<KdNode> = Vec::with_capacity(n);
        Self::build_recursive(&pts, &mut indices, 0, &mut nodes);
        PointKdTree { nodes, points: pts }
    }

    fn build_recursive(
        pts: &[[f64; 3]],
        indices: &mut [usize],
        depth: usize,
        nodes: &mut Vec<KdNode>,
    ) -> Option<usize> {
        if indices.is_empty() {
            return None;
        }
        let axis = depth % 3;
        indices.sort_unstable_by(|&a, &b| {
            pts[a][axis]
                .partial_cmp(&pts[b][axis])
                .unwrap_or(std::cmp::Ordering::Equal)
        });
        let mid = indices.len() / 2;
        let node_idx = nodes.len();
        let mut lo = [f64::INFINITY; 3];
        let mut hi = [f64::NEG_INFINITY; 3];
        for &i in indices.iter() {
            for ((l, h), v) in lo.iter_mut().zip(hi.iter_mut()).zip(pts[i].iter()) {
                *l = l.min(*v);
                *h = h.max(*v);
            }
        }
        nodes.push(KdNode {
            point_idx: indices[mid],
            axis,
            left: None,
            right: None,
            lo,
            hi,
        });
        let left_child = Self::build_recursive(pts, &mut indices[..mid], depth + 1, nodes);
        nodes[node_idx].left = left_child;
        let right_child = Self::build_recursive(pts, &mut indices[mid + 1..], depth + 1, nodes);
        nodes[node_idx].right = right_child;
        Some(node_idx)
    }

    /// Nearest neighbour of `query` as `(index, dist²)`; `None` for an empty
    /// tree. Does not allocate.
    pub fn nearest(&self, query: &[f64; 3]) -> Option<(usize, f64)> {
        self.nearest_within(query, f64::INFINITY)
    }

    /// Nearest neighbour of `query` among the points with squared distance
    /// `≤ max_dist2`, as `(index, dist²)`; `None` when there is none.
    ///
    /// The bound prunes the search, so small radii are much cheaper than
    /// [`PointKdTree::knn`]. Does not allocate.
    pub fn nearest_within(&self, query: &[f64; 3], max_dist2: f64) -> Option<(usize, f64)> {
        if self.nodes.is_empty() {
            return None;
        }
        let mut best: Option<(usize, f64)> = None;
        let mut bound = max_dist2;
        self.nearest_recursive(0, query, &mut best, &mut bound);
        best
    }

    fn nearest_recursive(
        &self,
        node_idx: usize,
        query: &[f64; 3],
        best: &mut Option<(usize, f64)>,
        bound: &mut f64,
    ) {
        let node = &self.nodes[node_idx];
        let pt = self.points[node.point_idx];
        let d2 = dist2(query, &pt);
        if d2 <= *bound && best.is_none_or(|(_, bd)| d2 < bd) {
            *best = Some((node.point_idx, d2));
            *bound = d2;
        }
        let diff = query[node.axis] - pt[node.axis];
        let (near, far) = if diff <= 0.0 {
            (node.left, node.right)
        } else {
            (node.right, node.left)
        };
        if let Some(nc) = near {
            self.nearest_recursive(nc, query, best, bound);
        }
        if diff * diff <= *bound {
            if let Some(fc) = far {
                self.nearest_recursive(fc, query, best, bound);
            }
        }
    }

    /// Return all points whose distance `d` from `query` satisfies
    /// `r_min ≤ d ≤ r_max` (a spherical shell; `r_min ≤ 0` gives a plain
    /// radius search).
    ///
    /// Returns `(index, dist²)` pairs in a deterministic (traversal) order.
    /// Subtrees whose bounding box lies entirely outside the outer sphere or
    /// entirely inside the inner sphere are skipped.
    pub fn annulus_search(&self, query: &[f64; 3], r_min: f64, r_max: f64) -> Vec<(usize, f64)> {
        let mut result = Vec::new();
        if self.nodes.is_empty() || r_max < 0.0 || r_max < r_min {
            return result;
        }
        let r_min2 = if r_min > 0.0 { r_min * r_min } else { 0.0 };
        let r_max2 = r_max * r_max;
        self.annulus_recursive(0, query, r_min2, r_max2, &mut result);
        result
    }

    fn annulus_recursive(
        &self,
        node_idx: usize,
        query: &[f64; 3],
        r_min2: f64,
        r_max2: f64,
        result: &mut Vec<(usize, f64)>,
    ) {
        let node = &self.nodes[node_idx];
        let mut box_min2 = 0.0f64;
        let mut box_max2 = 0.0f64;
        for ((&q, &lo), &hi) in query.iter().zip(node.lo.iter()).zip(node.hi.iter()) {
            let gap = (lo - q).max(q - hi).max(0.0);
            box_min2 += gap * gap;
            let far = (q - lo).abs().max((hi - q).abs());
            box_max2 += far * far;
        }
        if box_min2 > r_max2 || box_max2 < r_min2 {
            return;
        }
        let d2 = dist2(query, &self.points[node.point_idx]);
        if d2 >= r_min2 && d2 <= r_max2 {
            result.push((node.point_idx, d2));
        }
        if let Some(l) = node.left {
            self.annulus_recursive(l, query, r_min2, r_max2, result);
        }
        if let Some(r) = node.right {
            self.annulus_recursive(r, query, r_min2, r_max2, result);
        }
    }

    /// Return the `k` nearest neighbours of `query` as `(index, dist²)` pairs,
    /// sorted by ascending distance squared.
    pub fn knn(&self, query: &[f64; 3], k: usize) -> Vec<(usize, f64)> {
        if self.nodes.is_empty() || k == 0 {
            return Vec::new();
        }
        let mut result: Vec<(usize, f64)> = Vec::with_capacity(k);

        // Bounded best list: (dist², idx), kept sorted descending so best[0] is worst.
        let mut best: Vec<(f64, usize)> = Vec::with_capacity(k + 1); // (dist², idx)

        self.knn_recursive(0, query, k, &mut best);

        best.sort_unstable_by(|a, b| a.0.partial_cmp(&b.0).unwrap_or(std::cmp::Ordering::Equal));
        for (d2, idx) in best {
            result.push((idx, d2));
        }
        result
    }

    fn knn_recursive(
        &self,
        node_idx: usize,
        query: &[f64; 3],
        k: usize,
        best: &mut Vec<(f64, usize)>,
    ) {
        if node_idx >= self.nodes.len() {
            return;
        }
        let node = &self.nodes[node_idx];
        let pt = self.points[node.point_idx];
        let d2 = dist2(query, &pt);

        // Attempt to insert into best list.
        if best.len() < k {
            best.push((d2, node.point_idx));
            // Keep sorted by dist² descending so best[0] is worst.
            best.sort_unstable_by(|a, b| {
                b.0.partial_cmp(&a.0).unwrap_or(std::cmp::Ordering::Equal)
            });
        } else {
            let worst_d2 = best[0].0;
            if d2 < worst_d2 {
                best[0] = (d2, node.point_idx);
                best.sort_unstable_by(|a, b| {
                    b.0.partial_cmp(&a.0).unwrap_or(std::cmp::Ordering::Equal)
                });
            }
        }

        let axis = node.axis;
        let diff = query[axis] - pt[axis];
        let (near_child, far_child) = if diff <= 0.0 {
            (node.left, node.right)
        } else {
            (node.right, node.left)
        };

        if let Some(nc) = near_child {
            self.knn_recursive(nc, query, k, best);
        }
        // Recompute worst after near subtree.
        let current_worst = if best.len() < k {
            f64::INFINITY
        } else {
            best[0].0
        };
        // Only visit the far subtree if the splitting plane is within range.
        if diff * diff < current_worst {
            if let Some(fc) = far_child {
                self.knn_recursive(fc, query, k, best);
            }
        }
    }

    /// Return all points within squared distance ≤ `radius²` from `query`.
    ///
    /// Returns `(index, dist²)` pairs, unsorted.
    pub fn radius_search(&self, query: &[f64; 3], radius: f64) -> Vec<(usize, f64)> {
        if self.nodes.is_empty() {
            return Vec::new();
        }
        let r2 = radius * radius;
        let mut result = Vec::new();
        self.radius_recursive(0, query, r2, &mut result);
        result
    }

    fn radius_recursive(
        &self,
        node_idx: usize,
        query: &[f64; 3],
        r2: f64,
        result: &mut Vec<(usize, f64)>,
    ) {
        if node_idx >= self.nodes.len() {
            return;
        }
        let node = &self.nodes[node_idx];
        let pt = self.points[node.point_idx];
        let d2 = dist2(query, &pt);
        if d2 <= r2 {
            result.push((node.point_idx, d2));
        }
        let axis = node.axis;
        let diff = query[axis] - pt[axis];
        if let Some(nc) = if diff <= 0.0 { node.left } else { node.right } {
            self.radius_recursive(nc, query, r2, result);
        }
        if diff * diff <= r2 {
            if let Some(fc) = if diff <= 0.0 { node.right } else { node.left } {
                self.radius_recursive(fc, query, r2, result);
            }
        }
    }
}

#[inline]
fn dist2(a: &[f64; 3], b: &[f64; 3]) -> f64 {
    let dx = a[0] - b[0];
    let dy = a[1] - b[1];
    let dz = a[2] - b[2];
    dx * dx + dy * dy + dz * dz
}

// ─────────────────────────────────────────────────────────────────────────────
// ICP result
// ─────────────────────────────────────────────────────────────────────────────

/// Result of a point cloud registration algorithm.
#[derive(Debug, Clone)]
pub struct IcpResult {
    /// 4×4 homogeneous rigid-body transformation (source → target space).
    pub transformation: Array2<f64>,
    /// Fraction of source points that found a close-enough correspondence.
    pub fitness: f64,
    /// Root-mean-square error of inlier correspondences.
    pub inlier_rmse: f64,
    /// Whether the algorithm converged within `max_iter` iterations.
    pub converged: bool,
    /// Number of iterations executed.
    pub n_iterations: usize,
}

mod registration;
pub(crate) use registration::kabsch_rigid;
pub use registration::{icp, ransac_registration};

#[cfg(test)]
mod tests;
