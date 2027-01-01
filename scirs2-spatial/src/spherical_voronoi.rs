//! SphericalVoronoi Implementation
//!
//! This module provides a SphericalVoronoi implementation similar to SciPy's
//! SphericalVoronoi. It computes Voronoi diagrams on the surface of a sphere.
//!
//! The Voronoi diagram is calculated from input points on the surface of the sphere.
//! The algorithm calculates the convex hull of the input points, which is equivalent
//! to their Delaunay triangulation on the sphere. The Voronoi vertices are the points of the
//! sphere in the direction of the outward normals of its facets.

use crate::error::{SpatialError, SpatialResult};
use crate::extreme_rays::extreme_rays;
use scirs2_core::ndarray::{Array1, Array2, ArrayView1, ArrayView2, Axis};
use std::fmt;

/// Vertices, regions, circumcenters and simplices
type VoronoiDiagramResult = (Array2<f64>, Vec<Vec<usize>>, Array2<f64>, Vec<Vec<usize>>);

/// SphericalVoronoi calculates a Voronoi diagram on the surface of a sphere.
///
/// # Examples
///
/// ```
/// # use scirs2_spatial::spherical_voronoi::SphericalVoronoi;
/// # use scirs2_core::ndarray::array;
/// # fn main() -> Result<(), Box<dyn std::error::Error>> {
/// // Create points on a sphere (these should be normalized)
/// // Using points that avoid degenerate simplices
/// let angles = [(0.5_f64, 0.0_f64), (0.5_f64, 1.0_f64), (1.0_f64, 0.5_f64),
///              (1.5_f64, 1.0_f64), (0.8_f64, 1.5_f64)];
/// let mut points = Vec::new();
/// for &(phi, theta) in angles.iter() {
///     let x = phi.sin() * theta.cos();
///     let y = phi.sin() * theta.sin();
///     let z = phi.cos();
///     points.push([x, y, z]);
/// }
/// let points = scirs2_core::ndarray::arr2(&points);
///
/// // Create a SphericalVoronoi diagram
/// let radius = 1.0;
/// let center = array![0.0, 0.0, 0.0];
/// let sv = SphericalVoronoi::new(&points.view(), radius, Some(&center), None)?;
///
/// // Access the Voronoi regions
/// let regions = sv.regions();
/// println!("Number of regions: {}", regions.len());
///
/// // Access the Voronoi vertices
/// let vertices = sv.vertices();
/// println!("Number of vertices: {}", vertices.nrows());
///
/// # Ok(())
/// # }
/// ```
pub struct SphericalVoronoi {
    /// Input points on the sphere (generators)
    points: Array2<f64>,
    /// Radius of the sphere
    radius: f64,
    /// Center of the sphere
    center: Array1<f64>,
    /// Dimension of the space
    dim: usize,
    /// Voronoi vertices on the sphere
    vertices: Array2<f64>,
    /// Voronoi regions defined as lists of vertex indices
    regions: Vec<Vec<usize>>,
    /// Areas of the Voronoi regions (calculated on demand)
    areas: Option<Vec<f64>>,
    /// Circumcenters for the Delaunay triangles
    circumcenters: Array2<f64>,
    /// Delaunay triangulation of the input points
    simplices: Vec<Vec<usize>>,
    /// Whether vertices of regions are sorted in counterclockwise order
    vertices_sorted: bool,
}

impl fmt::Debug for SphericalVoronoi {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        writeln!(f, "SphericalVoronoi {{")?;
        writeln!(f, "  points: {:?}", self.points)?;
        writeln!(f, "  radius: {}", self.radius)?;
        writeln!(f, "  center: {:?}", self.center)?;
        writeln!(f, "  dim: {}", self.dim)?;
        writeln!(f, "  vertices: {:?}", self.vertices)?;
        writeln!(f, "  regions: {:?}", self.regions)?;
        writeln!(f, "  areas: {:?}", self.areas)?;
        writeln!(f, "  verticessorted: {}", self.vertices_sorted)?;
        writeln!(f, "  simplices: {:?}", self.simplices)?;
        write!(f, "}}")
    }
}

impl SphericalVoronoi {
    /// Creates a new SphericalVoronoi diagram from points on a sphere.
    ///
    /// # Arguments
    ///
    /// * `points` - Coordinates of points from which to construct the diagram.
    ///   These points should be on the surface of a sphere in the three-dimensional space.
    /// * `radius` - Radius of the sphere.
    /// * `center` - Center of the sphere. If None, the origin will be used.
    /// * `threshold` - Threshold for detecting duplicate points and mismatches
    ///   between points and sphere parameters. If None, 1e-6 is used.
    ///
    /// # Returns
    ///
    /// Returns a Result containing the SphericalVoronoi object if successful,
    /// or an error if the input is invalid.
    pub fn new(
        points: &ArrayView2<'_, f64>,
        radius: f64,
        center: Option<&Array1<f64>>,
        threshold: Option<f64>,
    ) -> SpatialResult<Self> {
        let threshold = threshold.unwrap_or(1e-6);

        if radius <= 0.0 {
            return Err(SpatialError::ValueError("Radius must be positive".into()));
        }

        let dim = points.ncols();
        if dim != 3 {
            return Err(SpatialError::DimensionError(format!(
                "SphericalVoronoi is only supported for 3D spheres, got points with {dim} coordinates"
            )));
        }
        if points.iter().any(|x| !x.is_finite()) {
            return Err(SpatialError::ValueError("Points must be finite".into()));
        }

        // Initialize center
        let center = match center {
            Some(c) => {
                if c.len() != dim {
                    return Err(SpatialError::DimensionError(format!(
                        "Center dimension {} does not match points dimension {}",
                        c.len(),
                        dim
                    )));
                }
                c.clone()
            }
            None => Array1::zeros(dim),
        };

        // Check for degenerate input
        let rank = Self::compute_rank(points, threshold * radius)?;
        if rank < dim {
            return Err(SpatialError::ValueError(format!(
                "Rank of input points must be at least {dim}"
            )));
        }

        // Check for duplicate points
        if Self::has_duplicates(points, threshold * radius)? {
            return Err(SpatialError::ValueError(
                "Duplicate generators present".into(),
            ));
        }

        // Verify points are on the sphere
        let points_array = points.to_owned();
        if !Self::points_on_sphere(&points_array, &center, radius, threshold)? {
            return Err(SpatialError::ValueError(
                "Radius inconsistent with generators. Points must be on the sphere.".into(),
            ));
        }

        let (vertices, regions, circumcenters, simplices) =
            Self::compute_voronoi_diagram(&points_array, &center, radius)?;

        Ok(SphericalVoronoi {
            points: points_array,
            radius,
            center,
            dim,
            vertices,
            regions,
            areas: None,
            circumcenters,
            simplices,
            vertices_sorted: false,
        })
    }

    /// Returns the input points.
    pub fn points(&self) -> &Array2<f64> {
        &self.points
    }

    /// Returns the Voronoi vertices.
    pub fn vertices(&self) -> &Array2<f64> {
        &self.vertices
    }

    /// Returns the Voronoi regions as lists of vertex indices.
    pub fn regions(&self) -> &Vec<Vec<usize>> {
        &self.regions
    }

    /// Returns the radius of the sphere.
    pub fn radius(&self) -> f64 {
        self.radius
    }

    /// Returns the center of the sphere.
    pub fn center(&self) -> &Array1<f64> {
        &self.center
    }

    /// Returns the Delaunay simplices (triangulations on the sphere).
    pub fn simplices(&self) -> &[Vec<usize>] {
        &self.simplices
    }

    /// Returns the circumcenters of the Delaunay triangulations.
    pub fn circumcenters(&self) -> &Array2<f64> {
        &self.circumcenters
    }

    /// Sorts the vertices of each Voronoi region in a counterclockwise order.
    /// This is useful for visualization purposes.
    pub fn sort_vertices_of_regions(&mut self) -> SpatialResult<()> {
        for region_idx in 0..self.regions.len() {
            // Skip regions with less than 3 vertices (they're already "sorted")
            if self.regions[region_idx].len() < 3 {
                continue;
            }

            // Get the generator point for this region
            let generator = self.points.row(region_idx).to_owned();

            // Sort vertices in counterclockwise order around the generator
            self.sort_vertices_counterclockwise(region_idx, &generator.view())?;
        }

        self.vertices_sorted = true;
        Ok(())
    }

    /// Calculates the areas of the Voronoi regions.
    ///
    /// For 3D point sets, the sum of all areas will be 4π * radius².
    pub fn calculate_areas(&mut self) -> SpatialResult<&[f64]> {
        // If areas are already calculated, return them
        if let Some(ref areas) = self.areas {
            return Ok(areas);
        }

        if self.dim != 3 {
            return Err(SpatialError::ValueError(
                "Area calculation is only supported for 3D spheres".into(),
            ));
        }

        // Ensure vertices are sorted for area calculation
        if !self.vertices_sorted {
            self.sort_vertices_of_regions()?;
        }

        let mut areas = Vec::with_capacity(self.regions.len());

        let direction = |point: ArrayView1<f64>| {
            let vector = &point - &self.center;
            let length = norm(&vector);
            vector / length
        };
        for (region, point) in self.regions.iter().zip(self.points.rows()) {
            // The region is the union of the triangles between the generator and its edges
            let generator = direction(point);
            let corners: Vec<Array1<f64>> = region
                .iter()
                .map(|vertex| direction(self.vertices.row(*vertex)))
                .collect();
            let solid_angle: f64 = (0..corners.len())
                .map(|i| {
                    let next = &corners[(i + 1) % corners.len()];
                    Self::calculate_solid_angle(&[generator.view(), corners[i].view(), next.view()])
                })
                .sum();
            areas.push(solid_angle * self.radius * self.radius);
        }

        // Store the areas
        self.areas = Some(areas);

        // Return the newly calculated areas
        if let Some(ref areas) = self.areas {
            Ok(areas)
        } else {
            // This shouldn't happen, but just in case
            Err(SpatialError::ComputationError(
                "Failed to store calculated areas".into(),
            ))
        }
    }

    /// Returns pre-calculated areas of Voronoi regions, or calculates them if not already available.
    pub fn areas(&mut self) -> SpatialResult<&[f64]> {
        self.calculate_areas()
    }

    /// Calculate the geodesic distance between two points on the sphere.
    ///
    /// # Arguments
    ///
    /// * `point1` - First point on the sphere
    /// * `point2` - Second point on the sphere
    ///
    /// # Returns
    ///
    /// The geodesic distance (great-circle distance) between the two points
    pub fn geodesic_distance(
        &self,
        point1: &ArrayView1<f64>,
        point2: &ArrayView1<f64>,
    ) -> SpatialResult<f64> {
        if point1.len() != self.dim || point2.len() != self.dim {
            return Err(SpatialError::DimensionError(format!(
                "Point dimensions ({}, {}) do not match SphericalVoronoi dimension {}",
                point1.len(),
                point2.len(),
                self.dim
            )));
        }

        // Convert points to unit vectors (relative to center)
        let v1 = point1.to_owned() - &self.center;
        let v2 = point2.to_owned() - &self.center;

        let v1_norm = norm(&v1);
        let v2_norm = norm(&v2);

        if v1_norm < 1e-10 || v2_norm < 1e-10 {
            return Err(SpatialError::ComputationError(
                "Points too close to center for accurate geodesic distance calculation".into(),
            ));
        }

        // Convert to unit vectors
        let v1_unit = v1 / v1_norm;
        let v2_unit = v2 / v2_norm;

        // Calculate dot product and cross product
        let dot_product = v1_unit.dot(&v2_unit);
        let cross_product = cross_3d(&v1_unit, &v2_unit);
        let cross_norm = norm(&cross_product);

        // Accurate for every angle, unlike the arc sine and the arc cosine
        Ok(cross_norm.atan2(dot_product) * self.radius)
    }

    /// Calculate geodesic distances from a point to all generators.
    ///
    /// # Arguments
    ///
    /// * `point` - Query point on the sphere
    ///
    /// # Returns
    ///
    /// A vector of distances from the query point to all generator points
    pub fn geodesic_distances_to_generators(
        &self,
        point: &ArrayView1<f64>,
    ) -> SpatialResult<Vec<f64>> {
        if point.len() != self.dim {
            return Err(SpatialError::DimensionError(format!(
                "Point dimension {} does not match SphericalVoronoi dimension {}",
                point.len(),
                self.dim
            )));
        }

        let mut distances = Vec::with_capacity(self.points.nrows());

        for i in 0..self.points.nrows() {
            let generator = self.points.row(i);
            let distance = self.geodesic_distance(point, &generator)?;
            distances.push(distance);
        }

        Ok(distances)
    }

    /// Find the nearest generator point to a query point.
    ///
    /// # Arguments
    ///
    /// * `point` - Query point on the sphere
    ///
    /// # Returns
    ///
    /// The index of the nearest generator point and its geodesic distance
    pub fn nearest_generator(&self, point: &ArrayView1<f64>) -> SpatialResult<(usize, f64)> {
        let distances = self.geodesic_distances_to_generators(point)?;

        // Find the minimum distance
        let mut min_dist = f64::MAX;
        let mut min_idx = 0;

        for (i, &dist) in distances.iter().enumerate() {
            if dist < min_dist {
                min_dist = dist;
                min_idx = i;
            }
        }

        Ok((min_idx, min_dist))
    }

    // Private helper methods

    /// Dimension of the smallest flat with a distance of at most `tol` from all points
    fn compute_rank(points: &ArrayView2<'_, f64>, tol: f64) -> SpatialResult<usize> {
        if points.is_empty() {
            return Err(SpatialError::ValueError("Empty _points array".into()));
        }
        let mut rests = points - &points.row(0);
        for rank in 0..points.ncols() {
            let lengths = rests.map_axis(Axis(1), |rest| rest.dot(&rest).sqrt());
            let (farthest, length) =
                lengths.iter().enumerate().fold(
                    (0, 0.0),
                    |best, (i, l)| if *l > best.1 { (i, *l) } else { best },
                );
            if length <= tol {
                return Ok(rank);
            }
            let axis = &rests.row(farthest) / length;
            for mut rest in rests.rows_mut() {
                let along = rest.dot(&axis);
                rest.scaled_add(-along, &axis);
            }
        }
        Ok(points.ncols())
    }

    /// Checks if there are duplicate points in the input.
    fn has_duplicates(points: &ArrayView2<'_, f64>, threshold: f64) -> SpatialResult<bool> {
        let npoints = points.nrows();
        let threshold_sq = threshold * threshold;

        for i in 0..npoints {
            let p1 = points.row(i);
            for j in (i + 1)..npoints {
                let p2 = points.row(j);

                let dist_sq: f64 = (0..p1.len()).map(|k| (p1[k] - p2[k]).powi(2)).sum();

                if dist_sq < threshold_sq {
                    return Ok(true);
                }
            }
        }

        Ok(false)
    }

    /// Verifies that all points are on the surface of the sphere.
    fn points_on_sphere(
        points: &Array2<f64>,
        center: &Array1<f64>,
        radius: f64,
        threshold: f64,
    ) -> SpatialResult<bool> {
        let npoints = points.nrows();
        // Use more lenient tolerances for numerical stability
        let threshold_abs = threshold * 100.0; // More lenient absolute tolerance
        let threshold_rel = threshold * 10.0; // More lenient relative tolerance

        for i in 0..npoints {
            let point = points.row(i);

            // Calculate distance from point to center
            let mut dist_sq = 0.0;
            for j in 0..point.len() {
                dist_sq += (point[j] - center[j]).powi(2);
            }
            let dist = dist_sq.sqrt();

            // Check if distance is approximately equal to radius
            // Use both absolute and relative tolerance (AND logic for more lenient)
            let abs_error = (dist - radius).abs();
            let rel_error = abs_error / radius;

            if abs_error > threshold_abs && rel_error > threshold_rel {
                return Ok(false);
            }
        }

        Ok(true)
    }

    /// Computes the Voronoi diagram on the sphere.
    ///
    /// The planes n·x = h with all generators x on the side n·x ≤ h form a cone of pairs (h, n),
    /// the extreme rays of which are the facets of the convex hull. The normal of a facet points
    /// to the center of the empty circle through its generators, which is a Voronoi vertex.
    fn compute_voronoi_diagram(
        points: &Array2<f64>,
        center: &Array1<f64>,
        radius: f64,
    ) -> SpatialResult<VoronoiDiagramResult> {
        let directions: Vec<Array1<f64>> = points
            .rows()
            .into_iter()
            .map(|point| {
                let vector = &point - center;
                let length = norm(&vector);
                vector / length
            })
            .collect();
        let rows: Vec<Vec<f64>> = directions
            .iter()
            .map(|direction| vec![1.0, -direction[0], -direction[1], -direction[2]])
            .collect();
        let facets = extreme_rays(&rows).ok_or_else(|| {
            SpatialError::ComputationError("All generators are on one circle".into())
        })?;

        let mut vertices = Array2::zeros((facets.len(), 3));
        let mut regions = vec![Vec::new(); points.nrows()];
        let mut simplices = Vec::new();
        let mut simplex_vertices = Vec::new();
        for (index, facet) in facets.iter().enumerate() {
            let normal = Array1::from(facet.direction[1..].to_vec());
            let length = norm(&normal);
            let normal = normal / length;
            vertices
                .row_mut(index)
                .assign(&(center + &(&normal * radius)));

            // Generators around the circle; more than three of them make several triangles
            let first = facet.tight[0];
            let second = cross_3d(&normal, &directions[first]);
            let angle = |generator: &usize| {
                if *generator == first {
                    return 0.0;
                }
                let direction = &directions[*generator];
                let along = direction - &(&normal * normal.dot(direction));
                let angle = direction.dot(&second).atan2(along.dot(&directions[first]));
                if angle < 0.0 {
                    angle + std::f64::consts::TAU
                } else {
                    angle
                }
            };
            let mut circle = facet.tight.clone();
            circle.sort_by(|a, b| angle(a).total_cmp(&angle(b)));
            for &generator in &circle {
                regions[generator].push(index);
            }
            for edge in circle[1..].windows(2) {
                simplices.push(vec![first, edge[0], edge[1]]);
                simplex_vertices.push(index);
            }
        }
        let circumcenters = vertices.select(Axis(0), &simplex_vertices);
        Ok((vertices, regions, circumcenters, simplices))
    }

    /// Sorts the vertices of a region counterclockwise around the generator point.
    fn sort_vertices_counterclockwise(
        &mut self,
        region_idx: usize,
        generator: &ArrayView1<f64>,
    ) -> SpatialResult<()> {
        let region = &mut self.regions[region_idx];
        let n_verts = region.len();

        if n_verts < 3 {
            return Ok(());
        }

        // Find a reference vector perpendicular to the generator
        let gen_vec = generator.to_owned() - &self.center;
        let gen_vec_norm = norm(&gen_vec);

        if gen_vec_norm < 1e-10 {
            return Err(SpatialError::ComputationError(
                "Generator is too close to center".into(),
            ));
        }

        let gen_unit = gen_vec / gen_vec_norm;

        let temp_vec = if gen_unit[0].abs() < 0.9 {
            Array1::from_vec(vec![1.0, 0.0, 0.0])
        } else {
            Array1::from_vec(vec![0.0, 1.0, 0.0])
        };
        let ref_dir = cross_3d(&gen_unit, &temp_vec);
        let ref_dir = &ref_dir / norm(&ref_dir);

        // Calculate angles for sorting
        let mut vertex_angles = Vec::with_capacity(n_verts);

        for vert_idx in region.iter() {
            let vert_idx = *vert_idx;
            let vert_vec = self.vertices.row(vert_idx).to_owned() - &self.center;
            let vert_vec_norm = norm(&vert_vec);
            let vert_unit = vert_vec / vert_vec_norm;

            // Project vertex onto plane perpendicular to generator
            let proj = &vert_unit - &gen_unit * vert_unit.dot(&gen_unit);
            let proj_norm = norm(&proj);

            if proj_norm < 1e-10 {
                return Err(SpatialError::ComputationError(
                    "Vertex projection too small".into(),
                ));
            }

            let proj_unit = proj / proj_norm;

            // Calculate angle from reference direction
            let cos_angle = proj_unit.dot(&ref_dir);
            let sin_angle = cross_3d(&ref_dir, &proj_unit).dot(&gen_unit);
            let angle = sin_angle.atan2(cos_angle);

            vertex_angles.push((vert_idx, angle));
        }

        // Sort the vertices by angle
        vertex_angles.sort_by(|a, b| a.1.partial_cmp(&b.1).unwrap_or(std::cmp::Ordering::Equal));

        // Update the region with sorted vertices
        for (i, (vert_idx_, _)) in vertex_angles.into_iter().enumerate() {
            region[i] = vert_idx_;
        }

        Ok(())
    }

    /// Calculates the solid angle subtended by a triangle.
    fn calculate_solid_angle(vectors: &[ArrayView1<f64>; 3]) -> f64 {
        // Formula of Van Oosterom and Strackee; for more than a hemisphere the denominator is
        // negative
        let [a, b, c] = vectors.each_ref().map(|vector| vector.to_owned());
        let numerator = a.dot(&cross_3d(&b, &c));
        let denominator = 1.0 + a.dot(&b) + b.dot(&c) + c.dot(&a);
        2.0 * numerator.atan2(denominator)
    }
}

/// Computes the Euclidean norm of a vector.
fn norm(v: &Array1<f64>) -> f64 {
    v.dot(v).sqrt()
}

/// Computes the cross product of two 3D vectors.
fn cross_3d(a: &Array1<f64>, b: &Array1<f64>) -> Array1<f64> {
    Array1::from_vec(vec![
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ])
}

#[cfg(test)]
mod tests {
    use super::*;
    use approx::assert_relative_eq;
    use scirs2_core::ndarray::array;

    fn octahedron() -> Array2<f64> {
        array![
            [0.0, 0.0, 1.0],
            [0.0, 0.0, -1.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, -1.0, 0.0],
            [-1.0, 0.0, 0.0]
        ]
    }

    /// Every vertex has the same distance to the generators of its regions and no nearer one,
    /// and corners of a region follow each other counter-clockwise
    fn check(sv: &SphericalVoronoi) {
        for (index, vertex) in sv.vertices().rows().into_iter().enumerate() {
            let (_, nearest) = sv.nearest_generator(&vertex).expect("nearest");
            let distances = sv.geodesic_distances_to_generators(&vertex).expect("all");
            for (distance, region) in distances.iter().zip(sv.regions()) {
                let is_near = *distance < nearest + 1e-7;
                assert_eq!(region.contains(&index), is_near, "vertex {index}");
            }
        }
        for (simplex, vertex) in sv.simplices().iter().zip(sv.circumcenters().rows()) {
            let (_, nearest) = sv.nearest_generator(&vertex).expect("nearest");
            for generator in simplex {
                let point = sv.points().row(*generator);
                let distance = sv.geodesic_distance(&vertex, &point).expect("distance");
                assert!((distance - nearest).abs() < 1e-7);
            }
        }
        assert_eq!(sv.simplices().len(), 2 * sv.points().nrows() - 4);
    }

    #[test]
    fn test_spherical_voronoi_octahedron() {
        let mut sv =
            SphericalVoronoi::new(&octahedron().view(), 1.0, None, None).expect("octahedron");
        check(&sv);
        assert_eq!(sv.vertices().nrows(), 8);
        let third = 1.0 / 3.0f64.sqrt();
        assert!(sv
            .vertices()
            .iter()
            .all(|x| (x.abs() - third).abs() < 1e-12));
        assert!(sv.regions().iter().all(|region| region.len() == 4));
        for area in sv.areas().expect("areas") {
            assert_relative_eq!(*area, 4.0 * std::f64::consts::PI / 6.0, epsilon = 1e-12);
        }
        // Sorted: neighbours in a region are corners of the cube with a common edge
        for region in sv.regions() {
            for i in 0..4 {
                let edge = &sv.vertices().row(region[i]) - &sv.vertices().row(region[(i + 1) % 4]);
                assert_relative_eq!(norm(&edge), 2.0 * third, epsilon = 1e-12);
            }
        }
    }

    #[test]
    fn test_spherical_voronoi_cube() {
        let side = 2.0 / 3.0f64.sqrt();
        let center = array![4.0, 5.0, 6.0];
        let points = Array2::from_shape_fn((8, 3), |(i, k)| {
            center[k] + if (i >> k) & 1 == 1 { side } else { -side }
        });
        let mut sv = SphericalVoronoi::new(&points.view(), 2.0, Some(&center), None).expect("cube");
        check(&sv);
        assert_eq!((sv.vertices().nrows(), sv.circumcenters().nrows()), (6, 12));
        assert!(sv.regions().iter().all(|region| region.len() == 3));
        for area in sv.areas().expect("areas") {
            assert_relative_eq!(*area, 2.0 * std::f64::consts::PI, epsilon = 1e-12);
        }
    }

    /// Areas of scipy.spatial.SphericalVoronoi; the last points are all on one half of the sphere
    #[test]
    fn same_regions_as_scipy() {
        let center = array![1.0, -2.0, 3.0];
        let references = [
            (
                10,
                0.97,
                0.0,
                [3.295796219903318, 13.03848139269435, 9.757068782277567],
            ),
            (
                60,
                0.97,
                0.0,
                [0.6397759946696024, 2.302235964155331, 0.7413660744308535],
            ),
            (
                9,
                0.45,
                0.5,
                [6.089260147667882, 18.619134400944883, 17.907118423465818],
            ),
        ];
        for (n, height, shift, expected) in references {
            let points = Array2::from_shape_fn((n, 3), |(i, k)| {
                let i = i as f64;
                let z = (i * 1.3 + 0.2).cos() * height + shift;
                let angle = i * i * 0.9 + i * 0.37;
                let rho = (1.0 - z * z).sqrt();
                center[k] + 2.5 * [rho * angle.cos(), rho * angle.sin(), z][k]
            });
            let mut sv =
                SphericalVoronoi::new(&points.view(), 2.5, Some(&center), None).expect("diagram");
            check(&sv);
            assert_eq!(sv.vertices().nrows(), 2 * n - 4);
            let areas = sv.areas().expect("areas");
            let sphere = 4.0 * std::f64::consts::PI * 6.25;
            assert_relative_eq!(areas.iter().sum::<f64>(), sphere, max_relative = 1e-10);
            for (area, expected) in areas.iter().zip(expected) {
                assert_relative_eq!(*area, expected, max_relative = 1e-9);
            }
        }
    }

    #[test]
    fn generators_without_a_diagram_are_errors() {
        let new = |points: Array2<f64>| SphericalVoronoi::new(&points.view(), 1.0, None, None);
        // All on the equator
        let circle = Array2::from_shape_fn((6, 3), |(i, k)| {
            let (sin, cos) = (i as f64).sin_cos();
            [cos, sin, 0.0][k]
        });
        assert!(new(circle).is_err());
        assert!(new(array![[1.0, 0.0], [0.0, 1.0], [-1.0, 0.0]]).is_err());
        assert!(new(octahedron() * 1.1).is_err());
        assert!(new(array![[f64::NAN, 0.0, 1.0], [0.0, 1.0, 0.0]]).is_err());
    }

    #[test]
    fn test_calculate_solid_angle() {
        // Create a right-angled spherical triangle
        let v1 = array![1.0, 0.0, 0.0];
        let v2 = array![0.0, 1.0, 0.0];
        let v3 = array![0.0, 0.0, 1.0];

        let angle = SphericalVoronoi::calculate_solid_angle(&[v1.view(), v2.view(), v3.view()]);

        // Expected solid angle of a right-angled spherical triangle is π/2
        assert_relative_eq!(angle, std::f64::consts::FRAC_PI_2, epsilon = 1e-10);
    }

    #[test]
    fn test_geodesic_distance() {
        let points = octahedron() * 2.0;
        let sv = SphericalVoronoi::new(&points.view(), 2.0, None, None).expect("octahedron");
        for angle in [
            1e-9f64,
            0.1,
            1.0,
            std::f64::consts::FRAC_PI_2,
            2.0,
            3.0,
            3.14,
        ] {
            let point = array![2.0 * angle.cos(), 0.0, 2.0 * angle.sin()];
            let distance = sv
                .geodesic_distance(&points.row(2), &point.view())
                .expect("distance");
            assert_relative_eq!(distance, 2.0 * angle, max_relative = 1e-12);
        }
    }

    #[test]
    fn test_nearest_generator() {
        // Create points at the vertices of an octahedron
        let points = array![
            [0.0, 0.0, 1.0],  // North pole
            [0.0, 0.0, -1.0], // South pole
            [1.0, 0.0, 0.0],  // Points on the equator
            [0.0, 1.0, 0.0],
            [0.0, -1.0, 0.0],
            [-1.0, 0.0, 0.0]
        ];

        let radius = 1.0;
        let center = array![0.0, 0.0, 0.0];

        // Create SphericalVoronoi
        let sv = SphericalVoronoi::new(&points.view(), radius, Some(&center), None)
            .expect("Operation failed");

        // Test that the nearest generator to each generator point is itself
        for i in 0..points.nrows() {
            let point = points.row(i);
            let (nearest_idx, dist) = sv.nearest_generator(&point).expect("Operation failed");
            assert_eq!(nearest_idx, i, "Point {i} should be nearest to itself");
            assert!(dist < 1e-10, "Distance to self should be near zero");
        }

        // Test an intermediate point
        let test_point = array![0.5, 0.5, 0.0];
        // Normalize to sphere surface
        let norm_val = norm(&test_point);
        let test_point_normalized = test_point / norm_val;

        let (nearest_idx, _dist) = sv
            .nearest_generator(&test_point_normalized.view())
            .expect("Operation failed");

        // The test point should be closest to one of the equatorial points
        assert!(
            (2..=5).contains(&nearest_idx),
            "Test point should be nearest to an equatorial generator"
        );
    }
}
