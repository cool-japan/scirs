//! Halfspace intersection and convex polytope construction
//!
//! This module provides algorithms for computing the intersection of halfspaces
//! to construct convex polytopes. Halfspace intersection is the dual problem
//! to convex hull computation and is fundamental in computational geometry.
//!
//! # Theory
//!
//! A halfspace in d-dimensional space is defined by a linear inequality:
//! a₁x₁ + a₂x₂ + ... + aₐxₐ ≤ b
//!
//! The intersection of multiple halfspaces forms a convex polytope.
//! This module implements algorithms to:
//! - Compute the vertices of the polytope
//! - Extract faces and facets
//! - Handle degenerate cases
//! - Check feasibility
//!
//! # Examples
//!
//! ```
//! # use scirs2_spatial::halfspace::{HalfspaceIntersection, Halfspace};
//! # use scirs2_core::ndarray::array;
//! # fn main() -> Result<(), Box<dyn std::error::Error>> {
//! // Define halfspaces for a unit square: x ≥ 0, y ≥ 0, x ≤ 1, y ≤ 1
//! let halfspaces = vec![
//!     Halfspace::new(array![-1.0, 0.0], 0.0),   // -x ≤ 0  =>  x ≥ 0
//!     Halfspace::new(array![0.0, -1.0], 0.0),   // -y ≤ 0  =>  y ≥ 0
//!     Halfspace::new(array![1.0, 0.0], 1.0),    //  x ≤ 1
//!     Halfspace::new(array![0.0, 1.0], 1.0),    //  y ≤ 1
//! ];
//!
//! let intersection = HalfspaceIntersection::new(&halfspaces, None)?;
//!
//! // Get the vertices of the resulting polytope
//! let vertices = intersection.vertices();
//! println!("Polytope vertices: {:?}", vertices);
//!
//! // Check if the polytope is bounded
//! println!("Is bounded: {}", intersection.is_bounded());
//! # Ok(())
//! # }
//! ```

use crate::error::{SpatialError, SpatialResult};
use crate::extreme_rays::{extreme_rays, ExtremeRay};
use scirs2_core::ndarray::{Array1, Array2, ArrayView1};

/// Representation of a halfspace: a·x ≤ b
#[derive(Debug, Clone, PartialEq)]
pub struct Halfspace {
    /// Normal vector (coefficients a)
    normal: Array1<f64>,
    /// Offset value b
    offset: f64,
}

impl Halfspace {
    /// Create a new halfspace with normal vector and offset
    ///
    /// # Arguments
    ///
    /// * `normal` - Normal vector (a₁, a₂, ..., aₐ)
    /// * `offset` - Offset value b
    ///
    /// # Returns
    ///
    /// * A new Halfspace instance
    ///
    /// # Examples
    ///
    /// ```
    /// use scirs2_spatial::halfspace::Halfspace;
    /// use scirs2_core::ndarray::array;
    ///
    /// // Halfspace x + y ≤ 1
    /// let hs = Halfspace::new(array![1.0, 1.0], 1.0);
    /// ```
    pub fn new(normal: Array1<f64>, offset: f64) -> Self {
        Self { normal, offset }
    }

    /// Get the normal vector
    pub fn normal(&self) -> &Array1<f64> {
        &self.normal
    }

    /// Get the offset
    pub fn offset(&self) -> f64 {
        self.offset
    }

    /// Get the dimension of the halfspace
    pub fn dim(&self) -> usize {
        self.normal.len()
    }

    /// Check if a point satisfies the halfspace constraint
    ///
    /// # Arguments
    ///
    /// * `point` - Point to test
    ///
    /// # Returns
    ///
    /// * true if point satisfies a·x ≤ b, false otherwise
    pub fn contains(&self, point: &ArrayView1<f64>) -> bool {
        if point.len() != self.normal.len() {
            return false;
        }

        let dot_product: f64 = self
            .normal
            .iter()
            .zip(point.iter())
            .map(|(a, x)| a * x)
            .sum();
        dot_product <= self.offset + 1e-10 // Small tolerance for numerical errors
    }

    /// Get the distance from a point to the halfspace boundary
    ///
    /// # Arguments
    ///
    /// * `point` - Point to measure distance from
    ///
    /// # Returns
    ///
    /// * Signed distance (negative if inside halfspace, positive if outside)
    pub fn distance(&self, point: &ArrayView1<f64>) -> SpatialResult<f64> {
        if point.len() != self.normal.len() {
            return Err(SpatialError::ValueError(
                "Point dimension must match halfspace dimension".to_string(),
            ));
        }

        let dot_product: f64 = self
            .normal
            .iter()
            .zip(point.iter())
            .map(|(a, x)| a * x)
            .sum();
        let normal_norm = (self.normal.iter().map(|x| x * x).sum::<f64>()).sqrt();

        if normal_norm < 1e-15 {
            return Err(SpatialError::ValueError(
                "Halfspace normal vector cannot be zero".to_string(),
            ));
        }

        Ok((dot_product - self.offset) / normal_norm)
    }

    /// Normalize the halfspace so that the normal vector has unit length
    ///
    /// # Returns
    ///
    /// * A new normalized Halfspace
    pub fn normalize(&self) -> SpatialResult<Self> {
        let normal_norm = (self.normal.iter().map(|x| x * x).sum::<f64>()).sqrt();

        if normal_norm < 1e-15 {
            return Err(SpatialError::ValueError(
                "Cannot normalize halfspace with zero normal vector".to_string(),
            ));
        }

        Ok(Self {
            normal: &self.normal / normal_norm,
            offset: self.offset / normal_norm,
        })
    }
}

/// Result of halfspace intersection computation
#[derive(Debug, Clone)]
pub struct HalfspaceIntersection {
    /// Input halfspaces
    halfspaces: Vec<Halfspace>,
    /// Vertices of the resulting polytope
    vertices: Array2<f64>,
    /// Facets of the polytope (indices into vertices array)
    faces: Vec<Vec<usize>>,
    /// Dimension of the space
    dim: usize,
    /// Whether the polytope is bounded
    is_bounded: bool,
    /// Interior point (if provided)
    #[allow(dead_code)]
    interior_point: Option<Array1<f64>>,
}

impl HalfspaceIntersection {
    /// Compute the intersection of halfspaces
    ///
    /// # Arguments
    ///
    /// * `halfspaces` - Vector of halfspaces to intersect
    /// * `interior_point` - Optional point of the intersection. It is not needed; if the
    ///   polytope is small and far from the origin, it makes the vertices more accurate.
    ///
    /// # Returns
    ///
    /// * HalfspaceIntersection result, or an error if the intersection is empty or has no
    ///   vertex, because it contains a whole line
    ///
    /// # Examples
    ///
    /// ```
    /// # use scirs2_spatial::halfspace::{HalfspaceIntersection, Halfspace};
    /// # use scirs2_core::ndarray::array;
    /// # fn main() -> Result<(), Box<dyn std::error::Error>> {
    /// let halfspaces = vec![
    ///     Halfspace::new(array![-1.0, 0.0], 0.0),   // x ≥ 0
    ///     Halfspace::new(array![0.0, -1.0], 0.0),   // y ≥ 0
    ///     Halfspace::new(array![1.0, 1.0], 2.0),    // x + y ≤ 2
    /// ];
    ///
    /// let intersection = HalfspaceIntersection::new(&halfspaces, None)?;
    /// # Ok(())
    /// # }
    /// ```
    pub fn new(
        halfspaces: &[Halfspace],
        interior_point: Option<Array1<f64>>,
    ) -> SpatialResult<Self> {
        if halfspaces.is_empty() {
            return Err(SpatialError::ValueError(
                "At least one halfspace is required".to_string(),
            ));
        }

        let dim = halfspaces[0].dim();
        if halfspaces.iter().any(|hs| hs.dim() != dim) {
            return Err(SpatialError::ValueError(
                "All halfspaces must have the same dimension".to_string(),
            ));
        }

        if dim < 2 {
            return Err(SpatialError::ValueError(
                "Halfspace intersection requires at least 2D".to_string(),
            ));
        }

        // Validate interior point if provided
        if let Some(ref point) = interior_point {
            if point.len() != dim {
                return Err(SpatialError::ValueError(
                    "Interior point dimension must match halfspace dimension".to_string(),
                ));
            }

            // Check that the point is actually interior to all halfspaces
            for hs in halfspaces {
                if !hs.contains(&point.view()) {
                    return Err(SpatialError::ValueError(
                        "Provided point is not in the interior of all halfspaces".to_string(),
                    ));
                }
            }
        }

        if halfspaces
            .iter()
            .any(|hs| !hs.offset.is_finite() || hs.normal.iter().any(|x| !x.is_finite()))
        {
            return Err(SpatialError::ValueError(
                "Halfspaces must be finite".to_string(),
            ));
        }

        let origin = interior_point.clone().unwrap_or_else(|| Array1::zeros(dim));
        let (vertices, faces, is_bounded) = Self::vertices_and_facets(halfspaces, &origin)?;

        Ok(HalfspaceIntersection {
            halfspaces: halfspaces.to_vec(),
            vertices,
            faces,
            dim,
            is_bounded,
            interior_point,
        })
    }

    /// Vertices, facets and whether there are no directions to infinity
    ///
    /// The points x of the polytope are the points (1, x) of the cone of all (t, y) with t ≥ 0
    /// and a·y ≤ b t. Its extreme rays with t > 0 are the vertices, the others directions to
    /// infinity.
    fn vertices_and_facets(
        halfspaces: &[Halfspace],
        origin: &Array1<f64>,
    ) -> SpatialResult<(Array2<f64>, Vec<Vec<usize>>, bool)> {
        let dim = origin.len();
        let mut planes = Vec::with_capacity(halfspaces.len());
        for hs in halfspaces {
            let length = hs.normal.iter().fold(0.0f64, |norm, x| norm.hypot(*x));
            let gap = hs.offset - hs.normal.dot(origin);
            // 0 ≤ b holds everywhere or nowhere
            let length = if length == 0.0 {
                gap.abs().max(1.0)
            } else {
                length
            };
            planes.push((gap / length, &hs.normal / length));
        }
        let scale = match planes.iter().fold(0.0f64, |m, (gap, _)| m.max(gap.abs())) {
            0.0 => 1.0,
            largest => largest,
        };
        let mut rows = Vec::with_capacity(planes.len() + 1);
        rows.push(std::iter::once(1.0).chain(vec![0.0; dim]).collect());
        for (gap, normal) in &planes {
            rows.push(
                std::iter::once(gap / scale)
                    .chain(normal.iter().map(|x| -x))
                    .collect(),
            );
        }

        let rays = extreme_rays(&rows).ok_or_else(|| {
            SpatialError::ComputationError(
                "The intersection has no vertex: it is empty or contains a line".to_string(),
            )
        })?;
        // The first row is t ≥ 0
        let (infinite, corners): (Vec<ExtremeRay>, Vec<ExtremeRay>) = rays
            .into_iter()
            .partition(|ray| ray.tight.first() == Some(&0));
        if corners.is_empty() {
            return Err(SpatialError::ComputationError(
                "The intersection is empty".to_string(),
            ));
        }

        let mut vertices = Array2::zeros((corners.len(), dim));
        for (mut vertex, ray) in vertices.rows_mut().into_iter().zip(&corners) {
            for (k, x) in vertex.iter_mut().enumerate() {
                *x = origin[k] + scale * ray.direction[k + 1] / ray.direction[0];
            }
        }

        let mut facets = Vec::new();
        for row in facet_rows(&corners, &infinite, rows.len()) {
            let mut facet: Vec<usize> = (0..corners.len())
                .filter(|i| corners[*i].tight.binary_search(&row).is_ok())
                .collect();
            if dim == 3 {
                sort_around(&mut facet, &vertices, &halfspaces[row - 1].normal);
            }
            facets.push(facet);
        }
        if dim == 2 {
            vertices = polygon_order(&vertices);
            facets = if corners.len() >= 3 {
                vec![(0..corners.len()).collect()]
            } else {
                Vec::new()
            };
        }
        Ok((vertices, facets, infinite.is_empty()))
    }

    /// Get the vertices of the intersection polytope
    pub fn vertices(&self) -> &Array2<f64> {
        &self.vertices
    }

    /// Get the faces of the intersection polytope
    ///
    /// In the plane this is the polygon itself, with the vertices counter-clockwise. Otherwise
    /// it is one list of vertices for each facet; in space they are in counter-clockwise order
    /// seen from outside. Facets that reach to infinity have only their vertices.
    pub fn faces(&self) -> &[Vec<usize>] {
        &self.faces
    }

    /// Get the dimension of the space
    pub fn dim(&self) -> usize {
        self.dim
    }

    /// Check if the polytope is bounded
    pub fn is_bounded(&self) -> bool {
        self.is_bounded
    }

    /// Get the number of vertices
    pub fn num_vertices(&self) -> usize {
        self.vertices.nrows()
    }

    /// Get the number of faces
    pub fn num_faces(&self) -> usize {
        self.faces.len()
    }

    /// Check if the intersection is feasible (non-empty)
    pub fn is_feasible(&self) -> bool {
        self.vertices.nrows() > 0
    }

    /// Get the input halfspaces
    pub fn halfspaces(&self) -> &[Halfspace] {
        &self.halfspaces
    }

    /// Compute the volume of the polytope (2D area, 3D volume)
    pub fn volume(&self) -> SpatialResult<f64> {
        if !self.is_bounded {
            return Err(SpatialError::ComputationError(
                "Cannot compute volume of unbounded polytope".to_string(),
            ));
        }

        if self.vertices.nrows() == 0 {
            return Ok(0.0);
        }

        match self.dim {
            2 => Ok(self.polygon_area()),
            3 => Ok(self.polyhedron_volume()),
            _ => Ok(self.polytope_volume()),
        }
    }

    /// Shoelace formula; the vertices are in order
    fn polygon_area(&self) -> f64 {
        let n = self.vertices.nrows();
        let at = |i: usize, k: usize| self.vertices[[i % n, k]] - self.vertices[[0, k]];
        (1..n)
            .map(|i| at(i, 0) * at(i + 1, 1) - at(i + 1, 0) * at(i, 1))
            .sum::<f64>()
            / 2.0
    }

    /// Tetrahedra between the first vertex and the triangles of the facets
    fn polyhedron_volume(&self) -> f64 {
        self.faces
            .iter()
            .filter(|facet| !facet.contains(&0))
            .flat_map(|facet| {
                facet[1..]
                    .windows(2)
                    .map(|edge| self.simplex_volume(&[0, facet[0], edge[0], edge[1]]))
            })
            .sum()
    }

    fn polytope_volume(&self) -> f64 {
        let all: Vec<usize> = (0..self.vertices.nrows()).collect();
        let mut simplices = Vec::new();
        self.triangulate(&all, &mut Vec::new(), &mut simplices);
        simplices
            .iter()
            .filter(|simplex| simplex.len() == self.dim + 1)
            .map(|simplex| self.simplex_volume(simplex))
            .sum()
    }

    /// Splits a face into the pyramids between its first vertex and those of its own facets
    /// that do not contain this vertex, and these facets in the same way
    fn triangulate(
        &self,
        face: &[usize],
        apexes: &mut Vec<usize>,
        simplices: &mut Vec<Vec<usize>>,
    ) {
        let Some((&apex, rest)) = face.split_first() else {
            return;
        };
        apexes.push(apex);
        if rest.is_empty() {
            simplices.push(apexes.clone());
        } else {
            let mut parts: Vec<Vec<usize>> = self
                .faces
                .iter()
                .map(|facet| {
                    face.iter()
                        .copied()
                        .filter(|i| facet.binary_search(i).is_ok())
                        .collect::<Vec<usize>>()
                })
                .filter(|part| !part.is_empty() && part.len() < face.len())
                .collect();
            parts.sort_by_key(|part| std::cmp::Reverse(part.len()));
            let mut facets: Vec<Vec<usize>> = Vec::new();
            for part in parts {
                let is_inside =
                    |facet: &Vec<usize>| part.iter().all(|i| facet.binary_search(i).is_ok());
                if !facets.iter().any(is_inside) {
                    facets.push(part);
                }
            }
            for facet in facets.iter().filter(|facet| facet[0] != apex) {
                self.triangulate(facet, apexes, simplices);
            }
        }
        apexes.pop();
    }

    fn simplex_volume(&self, simplex: &[usize]) -> f64 {
        let n = self.dim;
        let mut edges = Array2::from_shape_fn((n, n), |(i, k)| {
            self.vertices[[simplex[i + 1], k]] - self.vertices[[simplex[0], k]]
        });
        let mut volume = 1.0;
        for k in 0..n {
            let pivot = (k..n).fold(k, |best, row| {
                if edges[[row, k]].abs() > edges[[best, k]].abs() {
                    row
                } else {
                    best
                }
            });
            if edges[[pivot, k]] == 0.0 {
                return 0.0;
            }
            for column in k..n {
                edges.swap([pivot, column], [k, column]);
            }
            volume *= edges[[k, k]].abs() / (k + 1) as f64;
            for row in k + 1..n {
                let factor = edges[[row, k]] / edges[[k, k]];
                for column in k..n {
                    let change = factor * edges[[k, column]];
                    edges[[row, column]] -= change;
                }
            }
        }
        volume
    }
}

/// The rows whose planes contain a facet, each facet only once
///
/// The first row is the plane at infinity and does not count.
fn facet_rows(corners: &[ExtremeRay], infinite: &[ExtremeRay], n_rows: usize) -> Vec<usize> {
    let rays: Vec<&ExtremeRay> = corners.iter().chain(infinite).collect();
    let mut rays_of_row = vec![Vec::new(); n_rows];
    for (id, ray) in rays.iter().enumerate() {
        for &row in &ray.tight {
            rays_of_row[row].push(id);
        }
    }
    (1..n_rows)
        .filter(|&row| {
            let own = &rays_of_row[row];
            let Some(&first) = own.first() else {
                return false;
            };
            first < corners.len()
                && !rays[first].tight.iter().any(|&other| {
                    let larger = &rays_of_row[other];
                    other != 0
                        && other != row
                        && (larger.len() > own.len() || (larger.len() == own.len() && other < row))
                        && own.iter().all(|id| larger.binary_search(id).is_ok())
                })
        })
        .collect()
}

/// Sorts the corners of a convex polygon in space counter-clockwise around the normal
fn sort_around(polygon: &mut [usize], vertices: &Array2<f64>, normal: &Array1<f64>) {
    let mut center = [0.0; 3];
    for &i in polygon.iter() {
        for k in 0..3 {
            center[k] += vertices[[i, k]] / polygon.len() as f64;
        }
    }
    let to = |i: usize| [0, 1, 2].map(|k| vertices[[i, k]] - center[k]);
    let cross = |a: [f64; 3], b: [f64; 3]| {
        [
            a[1] * b[2] - a[2] * b[1],
            a[2] * b[0] - a[0] * b[2],
            a[0] * b[1] - a[1] * b[0],
        ]
    };
    let dot = |a: [f64; 3], b: [f64; 3]| a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
    let Some(&start) = polygon.first() else {
        return;
    };
    let length = normal.iter().fold(0.0f64, |norm, x| norm.hypot(*x));
    let axis = [0, 1, 2].map(|k| normal[k] / length);
    let first = to(start);
    let second = cross(axis, first);
    let angle = |i: &usize| {
        let angle = dot(to(*i), second).atan2(dot(to(*i), first));
        if *i == start {
            0.0
        } else if angle < 0.0 {
            angle + std::f64::consts::TAU
        } else {
            angle
        }
    };
    polygon.sort_by(|a, b| angle(a).total_cmp(&angle(b)));
}

/// The corners of a convex polygon in the plane, counter-clockwise
fn polygon_order(vertices: &Array2<f64>) -> Array2<f64> {
    let n = vertices.nrows();
    let center = vertices.sum_axis(scirs2_core::ndarray::Axis(0)) / n as f64;
    let angle = |i: &usize| (vertices[[*i, 1]] - center[1]).atan2(vertices[[*i, 0]] - center[0]);
    let mut order: Vec<usize> = (0..n).collect();
    order.sort_by(|a, b| angle(a).total_cmp(&angle(b)));
    vertices.select(scirs2_core::ndarray::Axis(0), &order)
}

#[cfg(test)]
mod tests {
    use super::*;
    use approx::assert_relative_eq;
    use scirs2_core::ndarray::{arr1, array};

    #[test]
    fn test_halfspace_creation() {
        let hs = Halfspace::new(arr1(&[1.0, 2.0]), 3.0);
        assert_eq!(hs.normal(), &arr1(&[1.0, 2.0]));
        assert_eq!(hs.offset(), 3.0);
        assert_eq!(hs.dim(), 2);
    }

    #[test]
    fn test_halfspace_contains() {
        let hs = Halfspace::new(arr1(&[1.0, 1.0]), 1.0); // x + y ≤ 1

        assert!(hs.contains(&arr1(&[0.0, 0.0]).view())); // Origin
        assert!(hs.contains(&arr1(&[0.5, 0.5]).view())); // On boundary
        assert!(!hs.contains(&arr1(&[1.0, 1.0]).view())); // Outside (just barely)
        assert!(!hs.contains(&arr1(&[2.0, 0.0]).view())); // Clearly outside
    }

    #[test]
    fn test_halfspace_distance() {
        let hs = Halfspace::new(arr1(&[1.0, 0.0]), 1.0); // x ≤ 1

        let dist1 = hs
            .distance(&arr1(&[0.0, 0.0]).view())
            .expect("Operation failed");
        assert_relative_eq!(dist1, -1.0, epsilon = 1e-10); // Inside

        let dist2 = hs
            .distance(&arr1(&[1.0, 0.0]).view())
            .expect("Operation failed");
        assert_relative_eq!(dist2, 0.0, epsilon = 1e-10); // On boundary

        let dist3 = hs
            .distance(&arr1(&[2.0, 0.0]).view())
            .expect("Operation failed");
        assert_relative_eq!(dist3, 1.0, epsilon = 1e-10); // Outside
    }

    #[test]
    fn test_unit_square_intersection() {
        let halfspaces = vec![
            Halfspace::new(arr1(&[-1.0, 0.0]), 0.0), // x ≥ 0
            Halfspace::new(arr1(&[0.0, -1.0]), 0.0), // y ≥ 0
            Halfspace::new(arr1(&[1.0, 0.0]), 1.0),  // x ≤ 1
            Halfspace::new(arr1(&[0.0, 1.0]), 1.0),  // y ≤ 1
        ];

        let intersection = HalfspaceIntersection::new(&halfspaces, None).expect("Operation failed");

        assert!(intersection.is_feasible());
        assert!(intersection.is_bounded());
        assert_eq!(intersection.dim(), 2);

        // Should have 4 vertices for unit square
        assert_eq!(intersection.num_vertices(), 4);

        // Check area
        let area = intersection.volume().expect("Operation failed");
        assert_relative_eq!(area, 1.0, epsilon = 1e-6);
    }

    #[test]
    fn test_triangle_intersection() {
        let halfspaces = vec![
            Halfspace::new(arr1(&[-1.0, 0.0]), 0.0), // x ≥ 0
            Halfspace::new(arr1(&[0.0, -1.0]), 0.0), // y ≥ 0
            Halfspace::new(arr1(&[1.0, 1.0]), 1.0),  // x + y ≤ 1
        ];

        let intersection = HalfspaceIntersection::new(&halfspaces, None).expect("Operation failed");

        assert!(intersection.is_feasible());
        assert!(intersection.is_bounded());
        assert_eq!(intersection.num_vertices(), 3);

        // Triangle area should be 0.5
        let area = intersection.volume().expect("Operation failed");
        assert_relative_eq!(area, 0.5, epsilon = 1e-6);
    }

    #[test]
    fn test_empty_intersection() {
        let halfspaces = vec![
            Halfspace::new(arr1(&[1.0, 0.0]), 0.0),   // x ≤ 0
            Halfspace::new(arr1(&[-1.0, 0.0]), -1.0), // x ≥ 1
        ];

        // These halfspaces have no intersection
        let result = HalfspaceIntersection::new(&halfspaces, None);
        assert!(result.is_err());

        let halfspaces = vec![
            Halfspace::new(arr1(&[-1.0, 0.0, 0.0]), 0.0),
            Halfspace::new(arr1(&[0.0, -1.0, 0.0]), 0.0),
            Halfspace::new(arr1(&[0.0, 0.0, -1.0]), 0.0),
            Halfspace::new(arr1(&[1.0, 1.0, 1.0]), -0.5),
        ];
        assert!(HalfspaceIntersection::new(&halfspaces, None).is_err());
    }

    #[test]
    fn test_halfspace_normalize() {
        let hs = Halfspace::new(arr1(&[3.0, 4.0]), 10.0);
        let normalized = hs.normalize().expect("Operation failed");

        let normal_norm = (normalized.normal()[0].powi(2) + normalized.normal()[1].powi(2)).sqrt();
        assert_relative_eq!(normal_norm, 1.0, epsilon = 1e-10);

        // The normalized offset should be 10/5 = 2
        assert_relative_eq!(normalized.offset(), 2.0, epsilon = 1e-10);
    }

    #[test]
    fn test_invalid_dimensions() {
        let halfspaces = vec![
            Halfspace::new(arr1(&[1.0, 0.0]), 1.0),
            Halfspace::new(arr1(&[1.0, 0.0, 0.0]), 1.0), // Different dimension
        ];

        let result = HalfspaceIntersection::new(&halfspaces, None);
        assert!(result.is_err());
    }

    #[test]
    fn test_interior_point_validation() {
        let halfspaces = vec![
            Halfspace::new(arr1(&[-1.0, 0.0]), 0.0), // x ≥ 0
            Halfspace::new(arr1(&[0.0, -1.0]), 0.0), // y ≥ 0
            Halfspace::new(arr1(&[1.0, 1.0]), 1.0),  // x + y ≤ 1
        ];

        // Valid interior point
        let valid_interior = arr1(&[0.2, 0.2]);
        let result1 = HalfspaceIntersection::new(&halfspaces, Some(valid_interior));
        assert!(result1.is_ok());

        // Invalid interior point (outside)
        let invalid_interior = arr1(&[2.0, 2.0]);
        let result2 = HalfspaceIntersection::new(&halfspaces, Some(invalid_interior));
        assert!(result2.is_err());
    }

    fn cube(dim: usize, corner: f64, side: f64) -> Vec<Halfspace> {
        (0..dim)
            .flat_map(|k| {
                let axis =
                    |sign: f64| Array1::from_shape_fn(dim, |j| if j == k { sign } else { 0.0 });
                [
                    Halfspace::new(axis(-1.0), -corner),
                    Halfspace::new(axis(1.0), corner + side),
                ]
            })
            .collect()
    }

    /// Every vertex is in all halfspaces, and every facet on the boundary of one
    fn check(polytope: &HalfspaceIntersection) {
        for vertex in polytope.vertices().rows() {
            for halfspace in polytope.halfspaces() {
                assert!(halfspace.distance(&vertex).expect("distance") < 1e-9);
            }
        }
        for facet in polytope.faces() {
            let on_plane = |halfspace: &Halfspace| {
                facet.iter().all(|i| {
                    let vertex = polytope.vertices().row(*i);
                    halfspace.distance(&vertex).expect("distance").abs() < 1e-9
                })
            };
            assert!(polytope.dim() == 2 || polytope.halfspaces().iter().any(on_plane));
        }
    }

    #[test]
    fn cubes_of_every_dimension() {
        for (corner, side) in [(0.0, 1.0), (-3.0, 2.0), (5.0, 0.5), (1000.0, 1.0)] {
            for dim in 2..=5 {
                let halfspaces = cube(dim, corner, side);
                let inside = Array1::from_elem(dim, corner + side / 3.0);
                for point in [None, Some(inside)] {
                    let polytope = HalfspaceIntersection::new(&halfspaces, point).expect("cube");
                    check(&polytope);
                    assert!(polytope.is_bounded());
                    assert_eq!(polytope.num_vertices(), 1 << dim);
                    assert_eq!(polytope.num_faces(), if dim == 2 { 1 } else { 2 * dim });
                    let volume = polytope.volume().expect("volume");
                    assert_relative_eq!(volume, side.powi(dim as i32), max_relative = 1e-9);
                }
            }
        }
    }

    /// Facets are polygons in order: neighbours have the distance one in the unit cube
    #[test]
    fn facets_are_ordered_and_redundant_halfspaces_have_none() {
        let mut halfspaces = cube(3, 0.0, 1.0);
        halfspaces.push(Halfspace::new(array![1.0, 1.0, 1.0], 9.0));
        // Touches one corner, and one plane twice
        halfspaces.push(Halfspace::new(array![1.0, 1.0, 1.0], 3.0));
        halfspaces.push(Halfspace::new(array![0.0, 0.0, 4.0], 4.0));
        halfspaces.push(Halfspace::new(array![0.0, 0.0, 0.0], 1.0));
        let polytope = HalfspaceIntersection::new(&halfspaces, None).expect("cube");
        assert_eq!((polytope.num_vertices(), polytope.num_faces()), (8, 6));
        let vertices = polytope.vertices();
        for facet in polytope.faces() {
            assert_eq!(facet.len(), 4);
            let edge = |a: usize, b: usize| &vertices.row(facet[b]) - &vertices.row(facet[a]);
            for i in 0..4 {
                let step = edge(i, (i + 1) % 4);
                assert_relative_eq!(step.dot(&step), 1.0, epsilon = 1e-12);
            }
            let (u, v) = (edge(0, 1), edge(1, 2));
            let normal = array![
                u[1] * v[2] - u[2] * v[1],
                u[2] * v[0] - u[0] * v[2],
                u[0] * v[1] - u[1] * v[0]
            ];
            let outwards = &vertices.row(facet[0]) - &array![0.5, 0.5, 0.5];
            assert!(normal.dot(&outwards) > 0.0);
        }
        halfspaces.push(Halfspace::new(array![0.0, 0.0, 0.0], -1.0));
        assert!(HalfspaceIntersection::new(&halfspaces, None).is_err());
    }

    /// Planes that touch the unit sphere; numbers and volumes of scipy.spatial
    #[test]
    fn planes_around_a_sphere() {
        for (dim, n, vertices, volume) in [
            (2, 15, 15, 3.6794850655506766),
            (3, 12, 20, 10.42678247776212),
            (3, 60, 116, 4.757236873263396),
            (3, 400, 796, 4.2805849560092755),
            (4, 25, 109, 94.85353074850289),
            (5, 24, 246, 550.3386951057164),
        ] {
            let halfspaces: Vec<Halfspace> = (0..n)
                .map(|i| {
                    let normal = Array1::from_shape_fn(dim, |k| {
                        ((i * i + 3 * i * (k + 1)) as f64 * 0.7 + (k * k) as f64).sin()
                    });
                    let norm = normal.dot(&normal).sqrt();
                    Halfspace::new(normal, norm)
                })
                .collect();
            let polytope = HalfspaceIntersection::new(&halfspaces, None).expect("polytope");
            check(&polytope);
            assert!(polytope.is_bounded());
            assert_eq!(polytope.num_vertices(), vertices);
            let result = polytope.volume().expect("volume");
            assert_relative_eq!(result, volume, max_relative = 1e-9);
        }
    }

    #[test]
    fn unbounded_and_flat_intersections() {
        // The octant x, y, z ≥ 0 without its corner
        let mut halfspaces: Vec<Halfspace> = cube(3, 0.0, 1.0).into_iter().step_by(2).collect();
        halfspaces.push(Halfspace::new(array![-1.0, -1.0, -1.0], -1.0));
        let polytope = HalfspaceIntersection::new(&halfspaces, None).expect("octant");
        check(&polytope);
        assert!(!polytope.is_bounded() && polytope.volume().is_err());
        assert_eq!((polytope.num_vertices(), polytope.num_faces()), (3, 4));

        // Bounded in no direction, though every coordinate has a limit on both sides
        let wedge = [
            Halfspace::new(array![1.0, -1.0], 0.0),
            Halfspace::new(array![-2.0, 1.0], 0.0),
        ];
        let wedge = HalfspaceIntersection::new(&wedge, None).expect("wedge");
        assert!(!wedge.is_bounded() && wedge.num_vertices() == 1);

        let mut square = cube(3, 0.0, 1.0);
        square[1] = Halfspace::new(array![1.0, 0.0, 0.0], 0.0);
        let square = HalfspaceIntersection::new(&square, None).expect("square");
        assert_eq!((square.num_vertices(), square.num_faces()), (4, 1));
        assert_eq!(square.volume().expect("volume"), 0.0);

        let slab = cube(3, 0.0, 1.0);
        assert!(HalfspaceIntersection::new(&slab[..2], None).is_err());
        assert!(
            HalfspaceIntersection::new(&[Halfspace::new(array![f64::NAN, 1.0], 1.0)], None)
                .is_err()
        );
    }
}
