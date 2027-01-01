//! Boolean operations for polygons
//!
//! This module provides implementations of set-theoretic Boolean operations
//! on polygons in the plane: union, intersection, difference, and symmetric difference.
//!
//! # Theory
//!
//! Boolean operations on polygons are fundamental in computational geometry
//! and are used in CAD systems, GIS applications, and computer graphics.
//! Here all edges are split where they meet. Each piece then belongs to the boundary of the
//! result if the result is on exactly one of its sides, and the pieces are joined to rings.
//!
//! The polygons need not be convex, and their direction does not matter. If a polygon crosses
//! itself, its interior is given by the even-odd rule.
//!
//! The result can have several parts and holes. [`polygon_boolean`] returns all of its
//! rings. The other functions return one closed chain of points: if there is more than one
//! ring, they are connected by bridges, segments that are passed once in each direction. They
//! change neither the area nor, by the even-odd rule, the interior.
//!
//! # Examples
//!
//! ```
//! use scirs2_spatial::boolean_ops::{polygon_union, polygon_intersection};
//! use scirs2_core::ndarray::array;
//!
//! // Define two overlapping squares
//! let poly1 = array![
//!     [0.0, 0.0],
//!     [2.0, 0.0],
//!     [2.0, 2.0],
//!     [0.0, 2.0]
//! ];
//!
//! let poly2 = array![
//!     [1.0, 1.0],
//!     [3.0, 1.0],
//!     [3.0, 3.0],
//!     [1.0, 3.0]
//! ];
//!
//! // Compute union
//! let union_result = polygon_union(&poly1.view(), &poly2.view()).expect("Operation failed");
//! assert_eq!(union_result.nrows(), 8);
//!
//! // Compute intersection
//! let intersection_result = polygon_intersection(&poly1.view(), &poly2.view()).expect("Operation failed");
//! assert_eq!(intersection_result.nrows(), 4);
//! ```

use crate::error::{SpatialError, SpatialResult};
use scirs2_core::ndarray::{Array2, ArrayView2};
use std::collections::{BTreeMap, HashMap};

type Point = [f64; 2];

/// Points closer to each other than this, relative to the size of the input, are the same
const TOLERANCE: f64 = 1e-11;

/// A set operation on two polygons
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BooleanOperation {
    /// Points in at least one of the polygons
    Union,
    /// Points in both polygons
    Intersection,
    /// Points in the first but not in the second polygon
    Difference,
    /// Points in exactly one of the polygons
    SymmetricDifference,
}

impl BooleanOperation {
    fn contains(self, in_first: bool, in_second: bool) -> bool {
        match self {
            Self::Union => in_first || in_second,
            Self::Intersection => in_first && in_second,
            Self::Difference => in_first && !in_second,
            Self::SymmetricDifference => in_first != in_second,
        }
    }
}

/// Compute a Boolean operation of two polygons with all parts and holes of the result
///
/// # Arguments
///
/// * `poly1` - First polygon vertices, shape (n, 2)
/// * `poly2` - Second polygon vertices, shape (m, 2)
/// * `operation` - The operation
///
/// # Returns
///
/// * The rings of the boundary, none if the result is empty. Outer boundaries are
///   counter-clockwise, holes clockwise. Common edges and points without an area are not part
///   of the result.
///
/// # Examples
///
/// ```
/// use scirs2_core::ndarray::array;
/// use scirs2_spatial::boolean_ops::{polygon_boolean, BooleanOperation};
///
/// let bar = array![[0.0, 1.0], [3.0, 1.0], [3.0, 2.0], [0.0, 2.0]];
/// let post = array![[1.0, 0.0], [2.0, 0.0], [2.0, 3.0], [1.0, 3.0]];
/// let parts = polygon_boolean(&bar.view(), &post.view(), BooleanOperation::Difference)
///     .expect("Operation failed");
/// assert_eq!(parts.len(), 2);
/// ```
pub fn polygon_boolean(
    poly1: &ArrayView2<'_, f64>,
    poly2: &ArrayView2<'_, f64>,
    operation: BooleanOperation,
) -> SpatialResult<Vec<Array2<f64>>> {
    let rings = boolean_rings(&to_points(poly1)?, &to_points(poly2)?, operation)?;
    Ok(rings.iter().map(|ring| to_array(ring)).collect())
}

/// Compute the union of two polygons
///
/// # Arguments
///
/// * `poly1` - First polygon vertices, shape (n, 2)
/// * `poly2` - Second polygon vertices, shape (m, 2)
///
/// # Returns
///
/// * Array of union polygon vertices; separate parts and holes are connected by bridges (see
///   the description of the module)
///
/// # Examples
///
/// ```
/// use scirs2_spatial::boolean_ops::{compute_polygon_area, polygon_union};
/// use scirs2_core::ndarray::array;
///
/// let poly1 = array![[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]];
/// let poly2 = array![[0.5, 0.5], [1.5, 0.5], [1.5, 1.5], [0.5, 1.5]];
///
/// let union = polygon_union(&poly1.view(), &poly2.view()).expect("Operation failed");
/// let area = compute_polygon_area(&union.view()).expect("Operation failed");
/// assert!((area - 1.75).abs() < 1e-12);
/// ```
pub fn polygon_union(
    poly1: &ArrayView2<'_, f64>,
    poly2: &ArrayView2<'_, f64>,
) -> SpatialResult<Array2<f64>> {
    as_one_chain(poly1, poly2, BooleanOperation::Union)
}

/// Compute the intersection of two polygons
///
/// # Arguments
///
/// * `poly1` - First polygon vertices, shape (n, 2)
/// * `poly2` - Second polygon vertices, shape (m, 2)
///
/// # Returns
///
/// * Array of intersection polygon vertices, without rows if the intersection has no area;
///   separate parts are connected by bridges (see the description of the module)
pub fn polygon_intersection(
    poly1: &ArrayView2<'_, f64>,
    poly2: &ArrayView2<'_, f64>,
) -> SpatialResult<Array2<f64>> {
    as_one_chain(poly1, poly2, BooleanOperation::Intersection)
}

/// Compute the difference of two polygons (poly1 - poly2)
///
/// # Arguments
///
/// * `poly1` - First polygon vertices, shape (n, 2)
/// * `poly2` - Second polygon vertices, shape (m, 2)
///
/// # Returns
///
/// * Array of difference polygon vertices, without rows if `poly2` covers `poly1`; separate
///   parts and holes are connected by bridges (see the description of the module)
pub fn polygon_difference(
    poly1: &ArrayView2<'_, f64>,
    poly2: &ArrayView2<'_, f64>,
) -> SpatialResult<Array2<f64>> {
    as_one_chain(poly1, poly2, BooleanOperation::Difference)
}

/// Compute the symmetric difference (XOR) of two polygons
///
/// # Arguments
///
/// * `poly1` - First polygon vertices, shape (n, 2)
/// * `poly2` - Second polygon vertices, shape (m, 2)
///
/// # Returns
///
/// * Array of symmetric difference polygon vertices, without rows if the polygons are equal;
///   separate parts and holes are connected by bridges (see the description of the module)
pub fn polygon_symmetric_difference(
    poly1: &ArrayView2<'_, f64>,
    poly2: &ArrayView2<'_, f64>,
) -> SpatialResult<Array2<f64>> {
    as_one_chain(poly1, poly2, BooleanOperation::SymmetricDifference)
}

fn as_one_chain(
    poly1: &ArrayView2<'_, f64>,
    poly2: &ArrayView2<'_, f64>,
    operation: BooleanOperation,
) -> SpatialResult<Array2<f64>> {
    let rings = boolean_rings(&to_points(poly1)?, &to_points(poly2)?, operation)?;
    Ok(to_array(&join_rings(rings)))
}

fn to_points(vertices: &ArrayView2<'_, f64>) -> SpatialResult<Vec<Point>> {
    if vertices.ncols() != 2 {
        return Err(SpatialError::ValueError(
            "Polygon vertices must be 2D".to_string(),
        ));
    }
    if vertices.nrows() < 3 {
        return Err(SpatialError::ValueError(
            "Polygon must have at least 3 vertices".to_string(),
        ));
    }
    if vertices.iter().any(|x| !x.is_finite()) {
        return Err(SpatialError::ValueError(
            "Polygon vertices must be finite".to_string(),
        ));
    }
    Ok(vertices.outer_iter().map(|row| [row[0], row[1]]).collect())
}

fn to_array(points: &[Point]) -> Array2<f64> {
    Array2::from_shape_fn((points.len(), 2), |(i, k)| points[i][k])
}

fn minus(a: Point, b: Point) -> Point {
    [a[0] - b[0], a[1] - b[1]]
}

fn cross(a: Point, b: Point) -> f64 {
    a[0] * b[1] - a[1] * b[0]
}

fn dot(a: Point, b: Point) -> f64 {
    a[0] * b[0] + a[1] * b[1]
}

fn length(a: Point) -> f64 {
    a[0].hypot(a[1])
}

/// Twice the area, positive if the ring is counter-clockwise
fn signed_double_area(ring: &[Point]) -> f64 {
    let Some(&origin) = ring.first() else {
        return 0.0;
    };
    ring.windows(2)
        .map(|edge| cross(minus(edge[0], origin), minus(edge[1], origin)))
        .sum()
}

/// Points that are equal within a tolerance share a number
struct Vertices {
    points: Vec<Point>,
    cells: HashMap<(i64, i64), Vec<usize>>,
    origin: Point,
    tolerance: f64,
}

impl Vertices {
    fn number(&mut self, point: Point) -> usize {
        // A cell is much larger than the tolerance, and no coordinate exceeds 1e9 cells
        let size = self.tolerance * 1e2;
        let at = minus(point, self.origin);
        let cell = |x: f64| (x / size).floor() as i64;
        for x in cell(at[0] - self.tolerance)..=cell(at[0] + self.tolerance) {
            for y in cell(at[1] - self.tolerance)..=cell(at[1] + self.tolerance) {
                for &id in self.cells.get(&(x, y)).into_iter().flatten() {
                    if length(minus(self.points[id], point)) <= self.tolerance {
                        return id;
                    }
                }
            }
        }
        let id = self.points.len();
        self.points.push(point);
        self.cells
            .entry((cell(at[0]), cell(at[1])))
            .or_default()
            .push(id);
        id
    }

    /// Distance of a vertex from a line if its projection is between the ends of the segment
    fn is_on(&self, id: usize, segment: [usize; 2]) -> bool {
        let start = self.points[segment[0]];
        let along = minus(self.points[segment[1]], start);
        let to = minus(self.points[id], start);
        let size = length(along);
        let position = dot(to, along) / size;
        (cross(along, to) / size).abs() <= self.tolerance && position > 0.0 && position < size
    }

    /// The point where two segments cross, if neither ends there
    fn crossing(&self, a: [usize; 2], b: [usize; 2]) -> Option<Point> {
        let [a0, a1, b0, b1] = [a[0], a[1], b[0], b[1]].map(|id| self.points[id]);
        let (u, v) = (minus(a1, a0), minus(b1, b0));
        let (start, end) = (cross(v, minus(a0, b0)), cross(v, minus(a1, b0)));
        let (first, last) = (cross(u, minus(b0, a0)), cross(u, minus(b1, a0)));
        if (start > 0.0) == (end > 0.0) || (first > 0.0) == (last > 0.0) || start == end {
            return None;
        }
        let t = start / (start - end);
        Some([a0[0] + t * u[0], a0[1] + t * u[1]])
    }
}

/// A piece of an edge between two points where edges meet
struct Piece {
    ends: [usize; 2],
    /// Whether it is part of the boundary of each polygon
    is_boundary: [bool; 2],
}

/// Splits all edges where they meet
fn split_edges(polygons: [&[Point]; 2]) -> (Vec<Point>, Vec<Piece>) {
    let all = || polygons.iter().flat_map(|polygon| polygon.iter());
    let extreme = |k: usize, pick: fn(f64, f64) -> f64, start: f64| {
        all().fold(start, |best, point| pick(best, point[k]))
    };
    let low = [0, 1].map(|k| extreme(k, f64::min, f64::INFINITY));
    let high = [0, 1].map(|k| extreme(k, f64::max, f64::NEG_INFINITY));
    let largest = low
        .iter()
        .chain(&high)
        .fold(0.0f64, |m, x| m.max(x.abs() * 1e-4));
    let size = (high[0] - low[0]).max(high[1] - low[1]).max(largest);
    let mut vertices = Vertices {
        points: Vec::new(),
        cells: HashMap::new(),
        origin: low,
        tolerance: (size * TOLERANCE).max(f64::MIN_POSITIVE * 1e4),
    };

    let mut edges: Vec<(usize, [usize; 2])> = Vec::new();
    for (owner, polygon) in polygons.iter().enumerate() {
        let ids: Vec<usize> = polygon.iter().map(|p| vertices.number(*p)).collect();
        for (i, &id) in ids.iter().enumerate() {
            let next = ids[(i + 1) % ids.len()];
            if id != next {
                edges.push((owner, [id, next]));
            }
        }
    }

    let boxes: Vec<[Point; 2]> = edges
        .iter()
        .map(|(_, [a, b])| {
            let (a, b) = (vertices.points[*a], vertices.points[*b]);
            let margin = vertices.tolerance;
            [
                [a[0].min(b[0]) - margin, a[1].min(b[1]) - margin],
                [a[0].max(b[0]) + margin, a[1].max(b[1]) + margin],
            ]
        })
        .collect();
    let mut stops: Vec<Vec<usize>> = edges.iter().map(|(_, ends)| ends.to_vec()).collect();
    for i in 0..edges.len() {
        for j in i + 1..edges.len() {
            if (0..2).any(|k| boxes[i][0][k] > boxes[j][1][k] || boxes[j][0][k] > boxes[i][1][k]) {
                continue;
            }
            let (a, b) = (edges[i].1, edges[j].1);
            let mut touch = a.iter().any(|end| b.contains(end));
            for (segment, other, index) in [(a, b, i), (b, a, j)] {
                for end in other {
                    if !segment.contains(&end) && vertices.is_on(end, segment) {
                        stops[index].push(end);
                        touch = true;
                    }
                }
            }
            if touch {
                continue;
            }
            if let Some(point) = vertices.crossing(a, b) {
                let id = vertices.number(point);
                stops[i].push(id);
                stops[j].push(id);
            }
        }
    }

    // An edge that a polygon passes twice is not a boundary of it
    let mut passes: BTreeMap<[usize; 2], [usize; 2]> = BTreeMap::new();
    for ((owner, [start, end]), mut stops) in edges.into_iter().zip(stops) {
        let origin = vertices.points[start];
        let along = minus(vertices.points[end], origin);
        let position = |id: &usize| dot(minus(vertices.points[*id], origin), along);
        stops.sort_by(|a, b| position(a).total_cmp(&position(b)));
        stops.dedup();
        for pair in stops.windows(2) {
            let ends = [pair[0].min(pair[1]), pair[0].max(pair[1])];
            passes.entry(ends).or_default()[owner] += 1;
        }
    }
    let pieces = passes
        .into_iter()
        .map(|(ends, count)| Piece {
            ends,
            is_boundary: count.map(|n| n % 2 == 1),
        })
        .filter(|piece| piece.is_boundary.contains(&true))
        .collect();
    (vertices.points, pieces)
}

/// For each polygon, whether it is on the left side of a piece
///
/// Counts the boundaries that a ray from the middle of the piece to its left crosses.
fn is_inside_left(points: &[Point], pieces: &[Piece], index: usize) -> [bool; 2] {
    let [start, end] = pieces[index].ends.map(|id| points[id]);
    let along = minus(end, start);
    // The ray is parallel to the axis that is farther from the direction of the piece
    let axis = if along[0].abs() > along[1].abs() {
        1
    } else {
        0
    };
    let other = 1 - axis;
    let is_upwards = if axis == 1 {
        along[0] > 0.0
    } else {
        along[1] < 0.0
    };
    let middle = [0, 1].map(|k| start[k] + along[k] / 2.0);

    let mut inside = [false; 2];
    for (_, piece) in pieces.iter().enumerate().filter(|(i, _)| *i != index) {
        let [a, b] = piece.ends.map(|id| points[id]);
        if (a[other] > middle[other]) == (b[other] > middle[other]) {
            continue;
        }
        let share = (middle[other] - a[other]) / (b[other] - a[other]);
        let position = a[axis] + share * (b[axis] - a[axis]);
        if (position > middle[axis]) == is_upwards {
            for (flag, is_boundary) in inside.iter_mut().zip(piece.is_boundary) {
                *flag ^= is_boundary;
            }
        }
    }
    inside
}

fn boolean_rings(
    poly1: &[Point],
    poly2: &[Point],
    operation: BooleanOperation,
) -> SpatialResult<Vec<Vec<Point>>> {
    let (points, pieces) = split_edges([poly1, poly2]);

    // Edges of the result with the interior on the left
    let mut next: BTreeMap<usize, Vec<usize>> = BTreeMap::new();
    for (index, piece) in pieces.iter().enumerate() {
        let left = is_inside_left(&points, &pieces, index);
        let right = [0, 1].map(|k| left[k] ^ piece.is_boundary[k]);
        let [a, b] = piece.ends;
        match (
            operation.contains(left[0], left[1]),
            operation.contains(right[0], right[1]),
        ) {
            (true, false) => next.entry(a).or_default().push(b),
            (false, true) => next.entry(b).or_default().push(a),
            _ => {}
        }
    }

    let mut rings = Vec::new();
    while let Some((&start, _)) = next.iter().find(|(_, ends)| !ends.is_empty()) {
        let mut ring = vec![start];
        let mut from: Option<usize> = None;
        let mut at = start;
        loop {
            let ends = next.get_mut(&at).filter(|ends| !ends.is_empty());
            let Some(ends) = ends else {
                return Err(SpatialError::ComputationError(
                    "The polygons have details too small to be resolved".to_string(),
                ));
            };
            // The interior continues to the first edge clockwise from the one behind
            let choice = match from {
                Some(from) if ends.len() > 1 => {
                    let back = minus(points[from], points[at]);
                    let turn = |end: &usize| {
                        let to = minus(points[*end], points[at]);
                        let angle = cross(to, back).atan2(dot(to, back));
                        if angle > 0.0 {
                            angle
                        } else {
                            angle + std::f64::consts::TAU
                        }
                    };
                    (0..ends.len())
                        .min_by(|i, j| turn(&ends[*i]).total_cmp(&turn(&ends[*j])))
                        .unwrap_or(0)
                }
                _ => 0,
            };
            let to = ends.swap_remove(choice);
            from = Some(at);
            at = to;
            if at == start {
                break;
            }
            ring.push(at);
        }
        let ring: Vec<Point> = ring.into_iter().map(|id| points[id]).collect();
        let ring = without_straight_corners(&ring);
        if ring.len() >= 3 {
            rings.push(ring);
        }
    }
    // Largest first, so that outer boundaries come before their holes
    rings.sort_by(|a, b| {
        signed_double_area(b)
            .abs()
            .total_cmp(&signed_double_area(a).abs())
    });
    Ok(rings)
}

/// Removes the corners at which the ring goes straight on
fn without_straight_corners(ring: &[Point]) -> Vec<Point> {
    let mut kept: Vec<Point> = Vec::with_capacity(ring.len());
    let is_straight = |a: Point, b: Point, c: Point| {
        let (u, v) = (minus(b, a), minus(c, b));
        dot(u, v) > 0.0 && cross(u, v).abs() <= 1e-10 * length(u) * length(v)
    };
    for (i, &point) in ring.iter().enumerate() {
        let before = kept.last().copied().unwrap_or(ring[ring.len() - 1]);
        if !is_straight(before, point, ring[(i + 1) % ring.len()]) {
            kept.push(point);
        }
    }
    kept
}

/// Connects rings to one closed chain with bridges between close corners
fn join_rings(rings: Vec<Vec<Point>>) -> Vec<Point> {
    let mut rest = rings.into_iter();
    let mut chain = rest.next().unwrap_or_default();
    let mut rest: Vec<Vec<Point>> = rest.collect();
    while !rest.is_empty() {
        let mut best = (f64::INFINITY, 0, 0, 0);
        for (which, ring) in rest.iter().enumerate() {
            for (i, a) in chain.iter().enumerate() {
                for (j, b) in ring.iter().enumerate() {
                    let distance = length(minus(*a, *b));
                    if distance < best.0 {
                        best = (distance, which, i, j);
                    }
                }
            }
        }
        let (_, which, i, j) = best;
        let mut ring = rest.swap_remove(which);
        ring.rotate_left(j);
        ring.push(ring[0]);
        ring.push(chain[i]);
        chain.splice(i + 1..i + 1, ring);
    }
    chain
}

/// Check if a polygon is convex
///
/// A convex polygon turns in one direction only, and once around. Repeated points and corners
/// without a turn are allowed.
pub fn is_convex_polygon(vertices: &ArrayView2<'_, f64>) -> SpatialResult<bool> {
    if vertices.ncols() != 2 {
        return Err(SpatialError::ValueError("Vertices must be 2D".to_string()));
    }
    let points: Vec<Point> = vertices.outer_iter().map(|row| [row[0], row[1]]).collect();
    let edges: Vec<Point> = (0..points.len())
        .map(|i| minus(points[(i + 1) % points.len()], points[i]))
        .filter(|edge| length(*edge) > 0.0)
        .collect();
    if edges.len() < 3 {
        return Ok(false);
    }

    let mut total = 0.0;
    let mut direction = 0.0;
    for (i, edge) in edges.iter().enumerate() {
        let turn = {
            let next = edges[(i + 1) % edges.len()];
            cross(*edge, next).atan2(dot(*edge, next))
        };
        if turn.abs() > 1e-10 {
            if turn * direction < 0.0 || std::f64::consts::PI - turn.abs() < 1e-10 {
                return Ok(false);
            }
            direction = turn;
        }
        total += turn;
    }
    Ok((total.abs() - std::f64::consts::TAU).abs() < 1e-6)
}

/// Compute the area of a polygon
pub fn compute_polygon_area(vertices: &ArrayView2<'_, f64>) -> SpatialResult<f64> {
    Ok(signed_double_area(&to_points(vertices)?).abs() / 2.0)
}

/// Check if a polygon is self-intersecting
///
/// Edges that follow each other may share their common point only, all others none.
pub fn is_self_intersecting(vertices: &ArrayView2<'_, f64>) -> SpatialResult<bool> {
    let mut points = to_points(vertices)?;
    points.dedup();
    while points.len() > 1 && points.first() == points.last() {
        points.pop();
    }
    let n = points.len();
    if n < 3 {
        // Back and forth on one segment
        return Ok(n == 2);
    }

    let side = |a: Point, b: Point, c: Point| {
        let (u, v) = (minus(b, a), minus(c, a));
        let value = cross(u, v);
        if value.abs() <= 1e-14 * length(u) * length(v) {
            0.0
        } else {
            value.signum()
        }
    };
    let is_between = |a: Point, b: Point, c: Point| dot(minus(a, c), minus(b, c)) <= 0.0;
    for i in 0..n {
        let (a, b) = (points[i], points[(i + 1) % n]);
        let c = points[(i + 2) % n];
        if side(a, b, c) == 0.0 && dot(minus(a, b), minus(c, b)) > 0.0 {
            return Ok(true);
        }
        for j in i + 2..n {
            if (j + 1) % n == i {
                continue;
            }
            let (c, d) = (points[j], points[(j + 1) % n]);
            let (abc, abd) = (side(a, b, c), side(a, b, d));
            let (cda, cdb) = (side(c, d, a), side(c, d, b));
            if abc * abd < 0.0 && cda * cdb < 0.0
                || abc == 0.0 && is_between(a, b, c)
                || abd == 0.0 && is_between(a, b, d)
                || cda == 0.0 && is_between(c, d, a)
                || cdb == 0.0 && is_between(c, d, b)
            {
                return Ok(true);
            }
        }
    }
    Ok(false)
}

#[cfg(test)]
mod tests {
    use super::*;
    use approx::assert_relative_eq;
    use scirs2_core::ndarray::{arr2, array};
    use BooleanOperation::{Difference, Intersection, SymmetricDifference, Union};

    const ALL: [BooleanOperation; 4] = [Union, Intersection, Difference, SymmetricDifference];

    fn square(x: f64, y: f64, side: f64) -> Array2<f64> {
        array![[x, y], [x + side, y], [x + side, y + side], [x, y + side]]
    }

    fn area(polygon: &Array2<f64>) -> f64 {
        if polygon.is_empty() {
            return 0.0;
        }
        compute_polygon_area(&polygon.view()).expect("area")
    }

    /// Even-odd rule
    fn is_in(polygon: &Array2<f64>, x: f64, y: f64) -> bool {
        let n = polygon.nrows();
        let mut inside = false;
        for i in 0..n {
            let (a, b) = (polygon.row(i), polygon.row((i + 1) % n));
            if (a[1] > y) != (b[1] > y) && x < a[0] + (y - a[1]) / (b[1] - a[1]) * (b[0] - a[0]) {
                inside = !inside;
            }
        }
        inside
    }

    /// Compares all operations with the definition on a grid, and the areas with each other
    fn check(p: &Array2<f64>, q: &Array2<f64>) {
        let (p_view, q_view) = (p.view(), q.view());
        let mut areas = Vec::new();
        for operation in ALL {
            let rings = polygon_boolean(&p_view, &q_view, operation).expect("rings");
            let chain = as_one_chain(&p_view, &q_view, operation).expect("chain");
            let signed: f64 = rings
                .iter()
                .map(|ring| signed_double_area(&to_points(&ring.view()).expect("ring")) / 2.0)
                .sum();
            assert_relative_eq!(signed, area(&chain), epsilon = 1e-9);
            areas.push(signed);
            let bounds = |k: usize, pick: fn(f64, f64) -> f64, start: f64| {
                p.column(k)
                    .iter()
                    .chain(q.column(k))
                    .fold(start, |m, x| pick(m, *x))
            };
            let low = [0, 1].map(|k| bounds(k, f64::min, f64::INFINITY));
            let high = [0, 1].map(|k| bounds(k, f64::max, f64::NEG_INFINITY));
            for i in 0..20 {
                for j in 0..20 {
                    let at = |k: usize, i: i32| {
                        low[k] + (high[k] - low[k]) * (f64::from(i) + [0.5172839, 0.3719][k]) / 20.0
                    };
                    let (x, y) = (at(0, i), at(1, j));
                    let expected = operation.contains(is_in(p, x, y), is_in(q, x, y));
                    let count = rings.iter().filter(|ring| is_in(ring, x, y)).count();
                    assert_eq!(count % 2 == 1, expected, "{operation:?} {x} {y}");
                    assert_eq!(is_in(&chain, x, y), expected, "{operation:?} {x} {y}");
                }
            }
        }
        assert_relative_eq!(areas[0], areas[1] + areas[3], epsilon = 1e-9);
        let back = polygon_boolean(&q_view, &p_view, Difference).expect("rings");
        let back: f64 = back
            .iter()
            .map(|ring| signed_double_area(&to_points(&ring.view()).expect("ring")) / 2.0)
            .sum();
        assert_relative_eq!(areas[3], areas[2] + back, epsilon = 1e-9);
    }

    #[test]
    fn test_polygon_creation() {
        assert!(to_points(&arr2(&[[0.0, 0.0], [1.0, 0.0]]).view()).is_err());
        assert!(to_points(&arr2(&[[0.0], [1.0], [2.0]]).view()).is_err());
        assert!(to_points(&arr2(&[[0.0, 0.0], [1.0, f64::NAN], [2.0, 1.0]]).view()).is_err());
        let square = square(0.0, 0.0, 1.0);
        let points = to_points(&square.view()).expect("points");
        assert_eq!(to_array(&points), square);
        assert_relative_eq!(signed_double_area(&points), 2.0, epsilon = 1e-15);
    }

    #[test]
    fn test_line_intersection() {
        let (points, pieces) = split_edges([
            &[[0.0, 0.0], [1.0, 1.0], [0.0, 1.0]],
            &[[0.0, 1.0], [1.0, 0.0], [1.0, -1.0]],
        ]);
        let at = |p: &Point| (p[0] - 0.5).abs() < 1e-15 && (p[1] - 0.5).abs() < 1e-15;
        let middle = points.iter().position(at).expect("crossing");
        let meeting = pieces.iter().filter(|piece| piece.ends.contains(&middle));
        assert_eq!(meeting.count(), 4);
    }

    #[test]
    fn test_is_convex_polygon() {
        // Convex square
        let convex = arr2(&[[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]]);
        assert!(is_convex_polygon(&convex.view()).expect("Operation failed"));

        // Non-convex polygon (L-shape)
        let non_convex = arr2(&[
            [0.0, 0.0],
            [1.0, 0.0],
            [1.0, 0.5],
            [0.5, 0.5],
            [0.5, 1.0],
            [0.0, 1.0],
        ]);
        assert!(!is_convex_polygon(&non_convex.view()).expect("Operation failed"));

        // All turns of a pentagram go to the left, but twice around
        let star = Array2::from_shape_fn((5, 2), |(i, k)| {
            let (sin, cos) = (i as f64 * 0.8 * std::f64::consts::PI).sin_cos();
            [cos, sin][k]
        });
        assert!(!is_convex_polygon(&star.view()).expect("star"));
        assert!(is_self_intersecting(&star.view()).expect("star"));
        // The size does not matter
        assert!(!is_convex_polygon(&(&non_convex * 1e-7).view()).expect("small"));
        assert!(is_convex_polygon(&(&convex * 1e-7).view()).expect("small"));
    }

    #[test]
    fn test_polygon_area() {
        let square = arr2(&[[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]]);
        let area = compute_polygon_area(&square.view()).expect("Operation failed");
        assert_relative_eq!(area, 1.0, epsilon = 1e-10);

        let triangle = arr2(&[[0.0, 0.0], [1.0, 0.0], [0.5, 1.0]]);
        let area = compute_polygon_area(&triangle.view()).expect("Operation failed");
        assert_relative_eq!(area, 0.5, epsilon = 1e-10);
    }

    #[test]
    fn test_intersection() {
        // Non-self-intersecting square
        let square = arr2(&[[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]]);
        assert!(!is_self_intersecting(&square.view()).expect("Operation failed"));

        // Self-intersecting bowtie
        let bowtie = arr2(&[[0.0, 0.0], [1.0, 1.0], [1.0, 0.0], [0.0, 1.0]]);
        assert!(is_self_intersecting(&bowtie.view()).expect("Operation failed"));
        assert!(is_self_intersecting(&(&bowtie * 1e-7).view()).expect("small"));

        // Two edges on the same line
        let folded = arr2(&[
            [0.0, 0.0],
            [3.0, 0.0],
            [3.0, 1.0],
            [2.0, 0.0],
            [1.0, 0.0],
            [0.0, 1.0],
        ]);
        assert!(is_self_intersecting(&folded.view()).expect("folded"));
    }

    #[test]
    fn test_polygon_union_basic() {
        // Two non-overlapping squares
        let (p, q) = (square(0.0, 0.0, 1.0), square(2.0, 0.0, 1.0));
        check(&p, &q);
        let union = polygon_union(&p.view(), &q.view()).expect("union");
        assert_relative_eq!(area(&union), 2.0, epsilon = 1e-14);
        assert_eq!(union.nrows(), 4 + 4 + 2);
        let rings = polygon_boolean(&p.view(), &q.view(), Union).expect("rings");
        assert_eq!(rings.len(), 2);
        let nothing = polygon_intersection(&p.view(), &q.view()).expect("intersection");
        assert_eq!(nothing.dim(), (0, 2));
    }

    #[test]
    fn overlapping_squares() {
        let (p, q) = (square(0.0, 0.0, 2.0), square(1.0, 1.0, 2.0));
        check(&p, &q);
        let results = ALL.map(|op| as_one_chain(&p.view(), &q.view(), op).expect("chain"));
        let corners = results.each_ref().map(|result| result.nrows());
        assert_eq!(corners, [8, 4, 6, 14]);
        for (result, expected) in results.iter().zip([7.0, 1.0, 3.0, 6.0]) {
            assert_relative_eq!(area(result), expected, epsilon = 1e-13);
        }
        // The direction of the input does not matter
        let reversed = q.slice(scirs2_core::ndarray::s![..;-1, ..]).to_owned();
        check(&p, &reversed);
    }

    #[test]
    fn hole_and_cover() {
        let (outer, inner) = (square(0.0, 0.0, 4.0), square(1.0, 1.0, 1.0));
        check(&outer, &inner);
        check(&inner, &outer);
        let rings = polygon_boolean(&outer.view(), &inner.view(), Difference).expect("rings");
        let signed: Vec<f64> = rings
            .iter()
            .map(|ring| signed_double_area(&to_points(&ring.view()).expect("ring")) / 2.0)
            .collect();
        assert_eq!(signed, [16.0, -1.0]);
        let covered = polygon_difference(&inner.view(), &outer.view()).expect("difference");
        assert_eq!(covered.nrows(), 0);
    }

    /// Common edges, corners on edges, equal polygons
    #[test]
    fn shared_boundaries() {
        let base = square(0.0, 0.0, 2.0);
        for other in [
            square(2.0, 0.0, 2.0),
            square(2.0, 0.5, 1.0),
            square(0.0, 0.0, 1.0),
            square(0.5, 0.0, 1.0),
            square(2.0, 2.0, 1.0),
            square(-1.0, 1.0, 1.0),
            array![[0.0, 0.0], [2.0, 2.0], [0.0, 2.0]],
            array![[1.0, 0.0], [2.0, 1.0], [1.0, 2.0], [0.0, 1.0]],
            array![[1.0, 1.0], [3.0, 0.0], [3.0, 2.0]],
            base.clone(),
        ] {
            check(&base, &other);
            check(&other, &base);
        }
        let merged = polygon_union(&base.view(), &square(2.0, 0.0, 2.0).view()).expect("union");
        assert_eq!((merged.nrows(), area(&merged)), (4, 8.0));
        let equal = polygon_symmetric_difference(&base.view(), &base.view()).expect("nothing");
        assert_eq!(equal.nrows(), 0);
    }

    /// Stars, combs and polygons that cross themselves, at several places and sizes
    #[test]
    fn arbitrary_polygons() {
        let star = |n: usize, seed: f64| {
            Array2::from_shape_fn((n, 2), |(i, k)| {
                let angle = i as f64 / n as f64 * std::f64::consts::TAU;
                let radius = 1.5 + ((i * i) as f64 * seed).sin();
                radius * [angle.cos(), angle.sin()][k] + seed * k as f64
            })
        };
        let tangle = |n: usize, seed: f64| {
            Array2::from_shape_fn((n, 2), |(i, k)| {
                2.0 * ((i * i + 7 * i * k + 3 * i) as f64 * seed + k as f64).sin()
            })
        };
        for round in 1..25 {
            let seed = 0.137 * f64::from(round);
            check(&star(9, seed), &star(14, seed + 0.5));
            check(&tangle(7, seed), &star(11, seed));
            check(&tangle(9, seed), &tangle(6, seed + 1.0));
        }
        let (p, q) = (star(12, 0.9), tangle(8, 0.4));
        let expected = polygon_union(&p.view(), &q.view()).expect("union");
        for (scale, shift) in [(1e-6, 0.0), (1e6, 0.0), (1.0, 1000.0)] {
            let change = |polygon: &Array2<f64>| polygon * scale + shift;
            let union = polygon_union(&change(&p).view(), &change(&q).view()).expect("union");
            let ratio = area(&union) / (area(&expected) * scale * scale);
            assert_relative_eq!(ratio, 1.0, epsilon = 1e-8);
        }

        let comb = Array2::from_shape_fn((22, 2), |(i, k)| match (i, k) {
            (20, 0) => 10.0,
            (20 | 21, 1) => -1.0,
            (21, 0) => 0.0,
            (i, 0) => (i / 2) as f64 + 0.5 * (i % 2) as f64,
            (i, _) => 3.0 * (i % 2) as f64,
        });
        let bar = array![[-1.0, 1.0], [12.0, 1.1], [12.0, 2.0], [-1.0, 2.1]];
        check(&comb, &bar);
        let parts = polygon_boolean(&comb.view(), &bar.view(), Intersection).expect("parts");
        assert_eq!(parts.len(), 10);
    }
}
