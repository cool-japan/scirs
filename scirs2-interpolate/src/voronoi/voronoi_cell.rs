//! Voronoi cell implementation
//!
//! This module provides data structures and operations for working with Voronoi cells,
//! which are the building blocks for Voronoi-based interpolation methods, in any
//! dimension from 2 on.
//!
//! The cells of a diagram are the exact cells, cut by the bounds of the diagram. The
//! coordinates for interpolation ([`VoronoiDiagram::natural_neighbors`]) belong to the
//! unbounded diagram and do not depend on the bounds.

use scirs2_core::ndarray::{Array1, Array2, ArrayView1, ArrayView2};
use scirs2_core::numeric::{Float, FromPrimitive, ToPrimitive};
use std::collections::HashMap;
use std::fmt::Debug;

use super::polytope::{difference, dot, norm, Polytope};
use crate::error::{InterpolateError, InterpolateResult};

/// Represents a single Voronoi cell in a Voronoi diagram
///
/// A Voronoi cell is the region of space that is closer to a specific site (point)
/// than to any other site. This structure stores the geometry and properties of
/// a Voronoi cell needed for interpolation.
#[derive(Debug, Clone)]
pub struct VoronoiCell<F: Float + FromPrimitive + Debug> {
    /// The center point (site) of this Voronoi cell
    pub site: Array1<F>,

    /// The vertices of the Voronoi cell, counter-clockwise in 2D, in no special order in
    /// higher dimensions
    pub vertices: Array2<F>,

    /// The neighboring cells (indices to other cells in the diagram), which share an edge
    /// (2D) or a face within the bounds of the diagram
    pub neighbors: Vec<usize>,

    /// The area (2D) or volume (3D+) of the cell
    pub measure: F,

    /// The value associated with this cell's site (used in interpolation)
    pub value: F,

    /// The rows of `vertices` for 4 and more dimensions, empty otherwise
    pub voronoi_vertices_nd: Vec<Array1<F>>,
}

impl<F: Float + FromPrimitive + ToPrimitive + Debug + scirs2_core::ndarray::ScalarOperand>
    VoronoiCell<F>
{
    /// Creates a new Voronoi cell with the given site and value
    pub fn new(site: Array1<F>, value: F) -> Self {
        VoronoiCell {
            site,
            vertices: Array2::zeros((0, 0)),
            neighbors: Vec::new(),
            measure: F::zero(),
            value,
            voronoi_vertices_nd: Vec::new(),
        }
    }

    /// Returns the Voronoi cell vertices for dimension n ≥ 2.
    pub fn vertices_nd(&self) -> InterpolateResult<Vec<Array1<F>>> {
        Ok(self
            .vertices
            .rows()
            .into_iter()
            .map(|row| row.to_owned())
            .collect())
    }

    /// Returns the volume (area in 2D) of the Voronoi cell.
    pub fn volume_nd(&self) -> InterpolateResult<F> {
        Ok(self.measure)
    }

    /// Returns the indices of neighbouring Voronoi sites.
    pub fn neighbours_nd(&self) -> InterpolateResult<Vec<usize>> {
        Ok(self.neighbors.clone())
    }

    /// Sets the vertices of the Voronoi cell
    pub fn set_vertices(&mut self, vertices: Array2<F>) {
        self.vertices = vertices;
    }

    /// Sets the neighbors of the Voronoi cell
    pub fn set_neighbors(&mut self, neighbors: Vec<usize>) {
        self.neighbors = neighbors;
    }

    /// Computes and sets the measure (area in 2D, volume in 3D) of the cell
    ///
    /// This is the volume of the convex hull of the vertices.
    ///
    /// # Errors
    ///
    /// Returns an error if there are fewer vertices than a simplex has.
    pub fn compute_measure(&mut self) -> InterpolateResult<()> {
        if self.vertices.nrows() <= self.site.len() {
            return Err(InterpolateError::InsufficientData(
                "Voronoi cell has too few vertices to compute its measure".to_string(),
            ));
        }
        let hull = Polytope::hull(self.site.len(), &to_rows(self.vertices.view())?);
        self.measure = from_f64(hull.volume())?;
        Ok(())
    }

    /// Computes the intersection between this cell and another Voronoi cell
    ///
    /// Returns the vertices of the intersection polygon/polyhedron and its measure
    pub fn intersection(&self, other: &VoronoiCell<F>) -> InterpolateResult<(Array2<F>, F)> {
        let dim = self.site.len();
        let empty = Ok((Array2::zeros((0, dim)), F::zero()));
        if self.vertices.is_empty() || other.vertices.is_empty() {
            return empty;
        }
        let (mut body, own) = Polytope::hull_with_planes(dim, &to_rows(self.vertices.view())?);
        let (_, planes) = Polytope::hull_with_planes(dim, &to_rows(other.vertices.view())?);
        if body.vertices.is_empty() || planes.is_empty() {
            return empty;
        }
        for (i, (normal, offset)) in planes.iter().enumerate() {
            body.cut(normal, *offset, own.len() + i);
        }
        let origin = vec![0.0; dim];
        Ok((vertex_array(&body, &origin)?, from_f64(body.volume())?))
    }
}

pub(super) fn to_f64<F: ToPrimitive + Debug>(value: F) -> InterpolateResult<f64> {
    value
        .to_f64()
        .filter(|v| v.is_finite())
        .ok_or_else(|| InterpolateError::InvalidValue(format!("{value:?} is not a finite number")))
}

pub(super) fn from_f64<F: FromPrimitive>(value: f64) -> InterpolateResult<F> {
    F::from_f64(value)
        .ok_or_else(|| InterpolateError::NumericalError(format!("Could not convert {value}")))
}

fn to_rows<F: Float + ToPrimitive + Debug>(
    points: ArrayView2<F>,
) -> InterpolateResult<Vec<Vec<f64>>> {
    points
        .rows()
        .into_iter()
        .map(|row| row.iter().map(|&v| to_f64(v)).collect())
        .collect()
}

/// The vertices relative to `-origin`, counter-clockwise in 2D
fn vertex_array<F: Float + FromPrimitive>(
    body: &Polytope,
    origin: &[f64],
) -> InterpolateResult<Array2<F>> {
    let mut positions: Vec<&[f64]> = body.vertices.iter().map(|v| &v.position[..]).collect();
    if let ([_, _], false) = (origin, positions.is_empty()) {
        let count = positions.len() as f64;
        let x = positions.iter().map(|p| p[0]).sum::<f64>() / count;
        let y = positions.iter().map(|p| p[1]).sum::<f64>() / count;
        let angle = |p: &[f64]| (p[1] - y).atan2(p[0] - x);
        positions.sort_by(|a, b| angle(a).total_cmp(&angle(b)));
    }
    let mut result = Array2::zeros((positions.len(), origin.len()));
    for (mut row, position) in result.rows_mut().into_iter().zip(positions) {
        for (axis, value) in row.iter_mut().enumerate() {
            *value = from_f64(position[axis] + origin[axis])?;
        }
    }
    Ok(result)
}

/// The sites relative to a point, in the order of their distance as far as it was needed
struct Surroundings {
    dim: usize,
    /// Coordinates of one site after the other
    relative: Vec<f64>,
    indices: Vec<usize>,
    /// Distances and positions in `indices`
    order: Vec<(f64, usize)>,
    sorted: usize,
}

struct Neighbor<'a> {
    distance: f64,
    index: usize,
    relative: &'a [f64],
}

impl Surroundings {
    fn new(dim: usize, relative: Vec<f64>, indices: Vec<usize>) -> Self {
        let order = relative
            .chunks_exact(dim)
            .map(norm)
            .enumerate()
            .map(|(i, distance)| (distance, i))
            .collect();
        let mut result = Self {
            dim,
            relative,
            indices,
            order,
            sorted: 0,
        };
        result.sort(1);
        result
    }

    fn len(&self) -> usize {
        self.order.len()
    }

    /// Put at least the first `count` sites in order
    fn sort(&mut self, count: usize) {
        if count <= self.sorted || self.sorted == self.len() {
            return;
        }
        let compare = |a: &(f64, usize), b: &(f64, usize)| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1));
        let end = count.max(2 * self.sorted).max(32).min(self.len());
        let rest = &mut self.order[self.sorted..];
        let part = end - self.sorted;
        if part < rest.len() {
            rest.select_nth_unstable_by(part, compare);
        }
        rest[..part].sort_unstable_by(compare);
        self.sorted = end;
    }

    /// The closest sites have to be sorted before.
    fn get(&self, i: usize) -> Neighbor<'_> {
        let (distance, position) = self.order[i];
        Neighbor {
            distance,
            index: self.indices[position],
            relative: &self.relative[self.dim * position..][..self.dim],
        }
    }

    fn farthest(&self) -> f64 {
        self.order.iter().map(|o| o.0).fold(0.0, f64::max)
    }

    /// The sites with the given positions in the order, in coordinates of a hyperplane
    fn project(&self, face: &[usize], outward: &[f64]) -> Self {
        let basis = plane_basis(outward);
        let mut relative = Vec::with_capacity(face.len() * (self.dim - 1));
        let mut indices = Vec::with_capacity(face.len());
        for &i in face {
            let site = self.get(i);
            relative.extend(basis.iter().map(|b| dot(b, site.relative)));
            indices.push(site.index);
        }
        Self::new(self.dim - 1, relative, indices)
    }
}

/// Cut a box to the points that are closer to the origin than to all sites
///
/// The facet to the site at position `i` of the order gets the number `2 dim + i`.
fn cut_to_cell(body: &mut Polytope, sites: &mut Surroundings) {
    let mut radius = body.radius();
    for i in 0..sites.len() {
        sites.sort(i + 1);
        let site = sites.get(i);
        // Half of the distance is the closest that the bisector can be.
        if site.distance / 2.0 > radius * (1.0 + 1e-9) {
            break;
        }
        let normal: Vec<f64> = site.relative.iter().map(|v| v / site.distance).collect();
        body.cut(&normal, site.distance / 2.0, 2 * sites.dim + i);
        radius = body.radius();
    }
}

/// Where a point lies relative to the convex hull of other points
enum Position {
    Inside,
    Outside,
    /// On a face of the hull: an outward direction, and the positions in the list of the
    /// sites on the face
    OnFace(Vec<f64>, Vec<usize>),
}

/// A point with a distance below `tolerance` from the hull lies on it, in units of the
/// largest distance of a site.
fn position_in_hull(sites: &mut Surroundings, tolerance: f64) -> Position {
    sites.sort(sites.len());
    let dim = sites.dim;
    let extent = sites.farthest();
    // All directions with no site in front of the point. Within the hull only directions
    // of nearly zero length satisfy this.
    // On the hull this is thinner than what other polytopes resolve.
    let mut cone = Polytope::cuboid(&vec![-1.0; dim], &vec![1.0; dim]).with_tolerance(1e-15);
    for i in 0..sites.len() {
        let site = sites.get(i);
        let normal: Vec<f64> = site.relative.iter().map(|v| v / site.distance).collect();
        cone.cut(&normal, tolerance * extent / site.distance, 2 * dim + i);
    }
    let far: Vec<&[f64]> = cone
        .vertices
        .iter()
        .map(|v| &v.position[..])
        .filter(|v| v.iter().any(|x| x.abs() > 0.5))
        .collect();
    if far.is_empty() {
        return Position::Inside;
    }
    // In the middle of the cone only the sites of the smallest face around the point are
    // not behind it.
    let mut outward = vec![0.0; dim];
    for direction in &far {
        let length = norm(direction);
        outward
            .iter_mut()
            .zip(*direction)
            .for_each(|(o, d)| *o += d / length);
    }
    let length = norm(&outward);
    if length < 1e-6 {
        // All sites lie in a plane through the point, and both sides are outside.
        outward = cone
            .vertices
            .iter()
            .map(|v| &v.position)
            .max_by(|a, b| norm(a).total_cmp(&norm(b)))
            .cloned()
            .unwrap_or(outward);
    }
    let length = norm(&outward);
    outward.iter_mut().for_each(|o| *o /= length);
    // The direction is less certain close to the border of the face, where the directions
    // in the cone differ more. On the border itself their difference is the angle between
    // two faces, and only the sites on both are wanted.
    let spread = far
        .iter()
        .map(|v| {
            let length = norm(v);
            let unit: Vec<f64> = v.iter().map(|x| x / length).collect();
            norm(&difference(&unit, &outward))
        })
        .fold(0.0, f64::max);
    let depth = (2.0 * spread + 3.0 * tolerance).min(1e-4);
    let face: Vec<usize> = (0..sites.len())
        .filter(|&i| dot(sites.get(i).relative, &outward) > -depth * extent)
        .collect();
    if face.is_empty() {
        Position::Outside
    } else {
        Position::OnFace(outward, face)
    }
}

/// Coordinates of a hyperplane: all unit vectors without the longest part of the normal,
/// made orthogonal to it
fn plane_basis(normal: &[f64]) -> Vec<Vec<f64>> {
    let dim = normal.len();
    let longest = (0..dim)
        .max_by(|&a, &b| normal[a].abs().total_cmp(&normal[b].abs()))
        .unwrap_or(0);
    // Householder reflection that takes the axis of the longest part to the normal
    let sign = if normal[longest] > 0.0 { 1.0 } else { -1.0 };
    let mut mirror = normal.to_vec();
    mirror[longest] += sign;
    let square = dot(&mirror, &mirror);
    (0..dim)
        .filter(|&axis| axis != longest)
        .map(|axis| {
            (0..dim)
                .map(|k| {
                    let unit = if k == axis { 1.0 } else { 0.0 };
                    unit - 2.0 * mirror[axis] * mirror[k] / square
                })
                .collect()
        })
        .collect()
}

/// A natural neighbour of a point
#[derive(Debug, Clone)]
pub(super) struct NaturalNeighbor {
    pub index: usize,
    /// Share of the cell of the point that belonged to the cell of the site (Sibson)
    pub sibson: f64,
    /// Derivative of the share, before the shares are divided by their sum; empty at a
    /// site and on the convex hull or next to it
    pub derivative: Vec<f64>,
    /// Size of the common facet divided by the distance of the sites, with the sum 1
    pub laplace: f64,
}

/// Size of the cell of a point from which on its volume is not used, relative to the
/// largest distance of a site
const NEXT_TO_HULL: f64 = 1e7;

fn without_derivatives(mut neighbors: Vec<NaturalNeighbor>) -> Vec<NaturalNeighbor> {
    neighbors.iter_mut().for_each(|n| n.derivative.clear());
    neighbors
}

/// The natural neighbours of the origin, or `None` outside of the convex hull
///
/// - R. Sibson, "A vector identity for the Dirichlet tessellation", Math. Proc. Camb.
///   Phil. Soc. 87 (1980) 151-155.
/// - V. V. Belikov, V. D. Ivanov, V. K. Kontorovich, S. A. Korytnik, A. Yu. Semenov, "The
///   non-Sibsonian interpolation", Comput. Math. Math. Phys. 37 (1997) 9-15.
///
/// On the hull the cell is not bounded. The shares have a limit, which are the ones
/// within the face of the hull, because far away all cells are prisms over that face.
fn natural_neighbors_of_origin(
    sites: &mut Surroundings,
    with_sibson: bool,
    tolerance: f64,
) -> InterpolateResult<Option<Vec<NaturalNeighbor>>> {
    if sites.len() == 0 {
        return Ok(None);
    }
    let dim = sites.dim;
    let extent = sites.farthest();
    let nearest = sites.get(0);
    if nearest.distance <= 1e-14 * extent {
        return Ok(Some(vec![NaturalNeighbor {
            index: nearest.index,
            sibson: 1.0,
            derivative: Vec::new(),
            laplace: 1.0,
        }]));
    }
    if dim == 1 {
        sites.sort(sites.len());
        let side = |sign: f64| {
            (0..sites.len())
                .map(|i| sites.get(i))
                .find(|site| site.relative[0] * sign > 0.0)
        };
        let (Some(a), Some(b)) = (side(-1.0), side(1.0)) else {
            return Ok(None);
        };
        return Ok(Some(
            [(&a, &b), (&b, &a)]
                .map(|(site, other)| {
                    let share = other.distance / (a.distance + b.distance);
                    NaturalNeighbor {
                        index: site.index,
                        sibson: share,
                        derivative: Vec::new(),
                        laplace: share,
                    }
                })
                .to_vec(),
        ));
    }

    let mut size = 10.0 * extent;
    let mut is_inside = false;
    let cell = loop {
        let mut cell =
            Polytope::cuboid(&vec![-size; dim], &vec![size; dim]).with_tolerance(TOLERANCES[0]);
        cut_to_cell(&mut cell, sites);
        if !cell.touches(2 * dim) {
            break cell;
        }
        if !is_inside {
            match position_in_hull(sites, tolerance) {
                Position::Inside => is_inside = true,
                Position::Outside => return Ok(None),
                Position::OnFace(outward, face) => {
                    let mut projected = sites.project(&face, &outward);
                    let result =
                        natural_neighbors_of_origin(&mut projected, with_sibson, tolerance)?;
                    return Ok(result.map(without_derivatives));
                }
            }
        }
        size *= 100.0;
        if size > 1e18 * extent {
            return Err(InterpolateError::NumericalError(
                "The Voronoi cell of the point is too large".to_string(),
            ));
        }
    };

    // Next to the hull the ends of the cell are too far away for differences of volumes,
    // but not for the coordinates of Laplace. Both have nearly the same difference as on
    // the hull, and adding it keeps linear functions exact.
    let radius = cell.radius() / extent;
    if with_sibson && radius > NEXT_TO_HULL {
        if let Position::OnFace(outward, face) = position_in_hull(sites, 1.0 / radius) {
            let Some(mut result) = natural_neighbors_of_origin(sites, false, tolerance)? else {
                return Ok(None);
            };
            result.iter_mut().for_each(|n| n.sibson = n.laplace);
            let mut projected = sites.project(&face, &outward);
            let on_face = natural_neighbors_of_origin(&mut projected, true, tolerance)?;
            // Outside of the face its border is close, where both are the same.
            for neighbor in on_face.unwrap_or_default() {
                let change = neighbor.sibson - neighbor.laplace;
                match result.iter_mut().find(|n| n.index == neighbor.index) {
                    Some(n) => n.sibson += change,
                    None => result.push(NaturalNeighbor {
                        sibson: change,
                        laplace: 0.0,
                        ..neighbor
                    }),
                }
            }
            return Ok(Some(without_derivatives(result)));
        }
    }

    let mut best = shares(&cell, sites, with_sibson);
    for tolerance in &TOLERANCES[1..] {
        if best.0 <= 1e-10 {
            break;
        }
        let mut other =
            Polytope::cuboid(&vec![-size; dim], &vec![size; dim]).with_tolerance(*tolerance);
        cut_to_cell(&mut other, sites);
        let other = shares(&other, sites, with_sibson);
        if other.0 < best.0 {
            best = other;
        }
    }
    if best.0 > 1e-6 {
        return Err(InterpolateError::NumericalError(
            "The Voronoi cell of the point is degenerate".to_string(),
        ));
    }
    Ok(Some(best.1))
}

/// Limits for planes through a vertex. Data on regular grids has many vertices with more
/// planes than dimensions, and which limit separates them from close vertices depends on
/// the shape of the cell.
const TOLERANCES: [f64; 6] = [1e-14, 1e-15, 1e-13, 1e-12, 1e-11, 1e-10];

/// The weights of the neighbours for the cell of the origin
///
/// The first number is the distance of the weighted mean of the sites from the origin,
/// relative to the largest distance of a site. It is zero without errors.
fn shares(cell: &Polytope, sites: &Surroundings, with_sibson: bool) -> (f64, Vec<NaturalNeighbor>) {
    let dim = sites.dim;
    let facets = cell.facets_from(2 * dim);
    if facets.len() <= dim {
        return (f64::INFINITY, Vec::new());
    }
    let mut result = Vec::with_capacity(facets.len());
    for &facet in &facets {
        let site = sites.get(facet - 2 * dim);
        let (area, center) = cell.facet(facet);
        let mut stolen = 0.0;
        if with_sibson {
            // Within the cell of the point only its neighbours are the next ones.
            let mut part = cell.clone();
            for &other in facets.iter().filter(|&&other| other != facet) {
                let other_site = sites.get(other - 2 * dim);
                let normal = difference(other_site.relative, site.relative);
                let length = norm(&normal);
                let normal: Vec<f64> = normal.iter().map(|v| v / length).collect();
                let offset = (other_site.distance - site.distance)
                    * (other_site.distance + site.distance)
                    / (2.0 * length);
                part.cut(&normal, offset, 2 * dim + sites.len() + other);
                if part.vertices.is_empty() {
                    break;
                }
            }
            stolen = part.volume();
        }
        result.push(NaturalNeighbor {
            index: site.index,
            sibson: stolen,
            // When the point moves by δ, its border to the site moves at x by
            // x·δ / distance, and the rest of the stolen part does not move.
            derivative: center.iter().map(|c| area * c / site.distance).collect(),
            laplace: area / site.distance,
        });
    }
    let volume: f64 = result.iter().map(|n| n.sibson).sum();
    let sum: f64 = result.iter().map(|n| n.laplace).sum();
    for neighbor in &mut result {
        if with_sibson {
            neighbor.sibson /= volume;
            neighbor.derivative.iter_mut().for_each(|d| *d /= volume);
        }
        neighbor.laplace /= sum;
    }
    let extent = sites.farthest();
    let defect = |weight: fn(&NaturalNeighbor) -> f64| {
        let mut mean = vec![0.0; dim];
        for (&facet, neighbor) in facets.iter().zip(&result) {
            let site = sites.get(facet - 2 * dim).relative;
            for (m, s) in mean.iter_mut().zip(site) {
                *m += weight(neighbor) * s / extent;
            }
        }
        norm(&mean)
    };
    let mut error = defect(|n| n.laplace);
    if with_sibson {
        // The parts also have to fill the cell.
        let parts = (volume / cell.volume() - 1.0).abs();
        error = error.max(defect(|n| n.sibson)).max(parts);
    }
    (
        if error.is_finite() {
            error
        } else {
            f64::INFINITY
        },
        result,
    )
}

/// A collection of Voronoi cells forming a Voronoi diagram
#[derive(Debug, Clone)]
pub struct VoronoiDiagram<
    F: Float + FromPrimitive + ToPrimitive + Debug + scirs2_core::ndarray::ScalarOperand + 'static,
> {
    /// The cells that make up the Voronoi diagram
    pub cells: Vec<VoronoiCell<F>>,

    /// The dimension of the space
    pub dim: usize,

    /// Bounds of the domain (min_x, min_y, max_x, max_y, etc.)
    /// Format: [min_dim0, min_dim1, ..., max_dim0, max_dim1, ...]
    pub bounds: Array1<F>,
}

impl<
        F: Float + FromPrimitive + ToPrimitive + Debug + scirs2_core::ndarray::ScalarOperand + 'static,
    > VoronoiDiagram<F>
{
    /// Creates a new Voronoi diagram from sites and values
    pub fn new(
        sites: ArrayView2<F>,
        values: ArrayView1<F>,
        bounds: Option<Array1<F>>,
    ) -> InterpolateResult<Self> {
        let n_sites = sites.nrows();
        let dim = sites.ncols();

        if n_sites != values.len() {
            return Err(InterpolateError::DimensionMismatch(format!(
                "Number of sites ({}) does not match number of values ({})",
                n_sites,
                values.len()
            )));
        }

        // Compute bounds for any dimension (general n-D)
        let default_bounds = {
            let mut min_coords = Array1::from_elem(dim, F::infinity());
            let mut max_coords = Array1::from_elem(dim, F::neg_infinity());

            for i in 0..n_sites {
                for j in 0..dim {
                    let val = sites[[i, j]];
                    min_coords[j] = min_coords[j].min(val);
                    max_coords[j] = max_coords[j].max(val);
                }
            }

            // Add 10% padding on each side to avoid numerical issues at boundaries
            // Format: [min_0, min_1, ..., min_{d-1}, max_0, max_1, ..., max_{d-1}]
            let mut bounds_vec = Vec::with_capacity(2 * dim);
            let pad_factor = F::from(0.1_f64).expect("Failed to convert padding constant to float");
            for j in 0..dim {
                let padding = (max_coords[j] - min_coords[j]) * pad_factor;
                bounds_vec.push(min_coords[j] - padding);
            }
            for j in 0..dim {
                let padding = (max_coords[j] - min_coords[j]) * pad_factor;
                bounds_vec.push(max_coords[j] + padding);
            }
            Array1::from_vec(bounds_vec)
        };

        let bounds = bounds.unwrap_or(default_bounds);

        if bounds.len() != 2 * dim {
            return Err(InterpolateError::DimensionMismatch(format!(
                "Bounds must have {} elements for {}-dimensional data",
                2 * dim,
                dim
            )));
        }

        for j in 0..dim {
            let (low, high) = (to_f64(bounds[j])?, to_f64(bounds[dim + j])?);
            // Equal for sites in a plane
            if low > high {
                return Err(InterpolateError::InvalidValue(format!(
                    "The lower bound {low} is above the upper bound {high}"
                )));
            }
        }

        let mut cells = Vec::with_capacity(n_sites);

        for i in 0..n_sites {
            let site = sites.row(i).to_owned();
            let value = values[i];

            cells.push(VoronoiCell::new(site, value));
        }

        let mut diagram = VoronoiDiagram { cells, dim, bounds };

        // Compute the Voronoi diagram
        diagram.compute_cells()?;

        Ok(diagram)
    }

    /// Computes the Voronoi cells for the diagram
    fn compute_cells(&mut self) -> InterpolateResult<()> {
        let dim = self.dim;
        if self.cells.len() < 3 {
            return Err(InterpolateError::InsufficientData(
                "At least 3 sites are required to compute a Voronoi diagram".to_string(),
            ));
        }
        if dim < 2 {
            return Err(InterpolateError::UnsupportedOperation(format!(
                "Voronoi diagrams in {dim} dimensions"
            )));
        }
        let sites = self.sites()?;
        let bounds: Vec<f64> = self
            .bounds
            .iter()
            .map(|&v| to_f64(v))
            .collect::<InterpolateResult<_>>()?;
        for (i, site) in sites.chunks_exact(dim).enumerate() {
            let mut others = self.surroundings(&sites, site, Some(i));
            let nearest = others.get(0);
            if nearest.distance == 0.0 {
                return Err(InterpolateError::InvalidValue(format!(
                    "The sites {i} and {} are the same point",
                    nearest.index
                )));
            }
            let mut body = Polytope::cuboid(
                &difference(&bounds[..dim], site),
                &difference(&bounds[dim..], site),
            );
            cut_to_cell(&mut body, &mut others);

            // The areas of real facets and of rounding errors are far apart.
            let smallest = 1e-9 * body.radius().powi(dim as i32 - 1);
            let mut neighbors: Vec<usize> = body
                .facets_from(2 * dim)
                .into_iter()
                .filter(|&facet| body.facet(facet).0 > smallest)
                .map(|facet| others.get(facet - 2 * dim).index)
                .collect();
            neighbors.sort_unstable();

            let cell = &mut self.cells[i];
            cell.measure = from_f64(body.volume())?;
            cell.set_vertices(vertex_array(&body, site)?);
            cell.set_neighbors(neighbors);
            if dim > 3 {
                cell.voronoi_vertices_nd = cell.vertices_nd()?;
            }
        }
        Ok(())
    }

    /// Coordinates of one site after the other
    fn sites(&self) -> InterpolateResult<Vec<f64>> {
        let values = self.cells.iter().flat_map(|cell| cell.site.iter());
        values.map(|&v| to_f64(v)).collect()
    }

    /// All sites but one
    fn surroundings(&self, sites: &[f64], point: &[f64], without: Option<usize>) -> Surroundings {
        let mut relative = Vec::with_capacity(sites.len());
        let mut indices = Vec::with_capacity(self.cells.len());
        for (i, site) in sites.chunks_exact(self.dim).enumerate() {
            if Some(i) != without {
                relative.extend(site.iter().zip(point).map(|(s, p)| s - p));
                indices.push(i);
            }
        }
        Surroundings::new(self.dim, relative, indices)
    }

    /// Distance from the convex hull below which a point lies on it, relative to the
    /// extent of the sites: enough for points on the hull with rounded coordinates
    fn hull_tolerance() -> f64 {
        F::epsilon()
            .to_f64()
            .map_or(1e-12, |e| (4.0 * e).max(1e-12))
    }

    /// The natural neighbours of a point with both kinds of weights, or `None` if the
    /// point is outside of the convex hull of the sites
    ///
    /// The Sibson coordinates take most of the time. Without them they are zero.
    pub(super) fn neighbors_of(
        &self,
        point: &[f64],
        with_sibson: bool,
    ) -> InterpolateResult<Option<Vec<NaturalNeighbor>>> {
        if point.len() != self.dim {
            return Err(InterpolateError::DimensionMismatch(format!(
                "Query point dimension ({}) does not match diagram dimension ({})",
                point.len(),
                self.dim
            )));
        }
        let mut sites = self.surroundings(&self.sites()?, point, None);
        natural_neighbors_of_origin(&mut sites, with_sibson, Self::hull_tolerance())
    }

    /// The neighbours of a site, relative to it, and a weight for every one
    ///
    /// The weights are the Sibson coordinates of the site among the other sites. On the
    /// convex hull of the sites there are none, and all weights are 1.
    pub(super) fn neighbors_of_site(
        &self,
        index: usize,
    ) -> InterpolateResult<Vec<(usize, Vec<f64>, f64)>> {
        let dim = self.dim;
        let sites = self.sites()?;
        let site = &sites[dim * index..][..dim];
        let mut others = self.surroundings(&sites, site, Some(index));
        if let Some(neighbors) =
            natural_neighbors_of_origin(&mut others, true, Self::hull_tolerance())?
        {
            // Empty derivatives mark a site on the hull.
            if neighbors.iter().all(|n| !n.derivative.is_empty()) {
                return Ok(neighbors
                    .into_iter()
                    .map(|n| {
                        let other = &sites[dim * n.index..][..dim];
                        (n.index, difference(other, site), n.sibson)
                    })
                    .collect());
            }
        }
        let size = 1e3 * others.farthest();
        let mut body = Polytope::cuboid(&vec![-size; dim], &vec![size; dim]);
        cut_to_cell(&mut body, &mut others);
        Ok(body
            .facets_from(2 * dim)
            .into_iter()
            .map(|facet| {
                let other = others.get(facet - 2 * dim);
                (other.index, other.relative.to_vec(), 1.0)
            })
            .collect())
    }

    /// Finds the natural neighbors of a query point
    ///
    /// Returns a map of neighbor indices to their corresponding weights, the Sibson
    /// coordinates: the share of the Voronoi cell of the query point, if it were added to
    /// the sites, that belongs to the cell of the neighbor without it. The sum of the
    /// weights is 1, and the sum of the sites times the weights is the query point.
    ///
    /// The map is empty outside of the convex hull of the sites.
    pub fn natural_neighbors(&self, query: &ArrayView1<F>) -> InterpolateResult<HashMap<usize, F>> {
        let point: Vec<f64> = query
            .iter()
            .map(|&v| to_f64(v))
            .collect::<InterpolateResult<_>>()?;
        self.neighbors_of(&point, true)?
            .unwrap_or_default()
            .into_iter()
            .filter(|n| n.sibson > 0.0)
            .map(|n| Ok((n.index, from_f64(n.sibson)?)))
            .collect()
    }
}
