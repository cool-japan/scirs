//! Convex polytopes in any dimension, cut by half-spaces
//!
//! Every vertex knows the facets it lies on. Cutting follows the double description
//! method (K. Fukuda, A. Prodon, "Double description method revisited", 1996): two
//! vertices are joined by an edge if no third one lies on all of their common facets.

use std::collections::BTreeSet;

/// Distance from a plane below which a vertex lies on it, relative to the size of the
/// polytope, if nothing else is chosen
const TOLERANCE: f64 = 1e-14;

#[derive(Debug, Clone)]
pub(super) struct Vertex {
    pub position: Vec<f64>,
    /// Numbers of the facets, in increasing order
    facets: Vec<usize>,
}

#[derive(Debug, Clone)]
pub(super) struct Polytope {
    dim: usize,
    pub vertices: Vec<Vertex>,
    tolerance: f64,
}

pub(super) fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(a, b)| a * b).sum()
}

pub(super) fn difference(a: &[f64], b: &[f64]) -> Vec<f64> {
    a.iter().zip(b).map(|(a, b)| a - b).collect()
}

pub(super) fn norm(a: &[f64]) -> f64 {
    dot(a, a).sqrt()
}

/// Whether the sorted list `a` is a part of the sorted list `b`
fn is_part(a: &[usize], b: &[usize]) -> bool {
    let mut b = b.iter();
    a.iter().all(|x| b.any(|y| x == y))
}

/// Determinant by elimination with partial pivoting
fn determinant(mut rows: Vec<Vec<f64>>) -> f64 {
    let n = rows.len();
    let mut result = 1.0;
    for column in 0..n {
        let pivot = (column..n)
            .max_by(|&a, &b| rows[a][column].abs().total_cmp(&rows[b][column].abs()))
            .unwrap_or(column);
        if rows[pivot][column] == 0.0 {
            return 0.0;
        }
        if pivot != column {
            rows.swap(pivot, column);
            result = -result;
        }
        result *= rows[column][column];
        for row in column + 1..n {
            let factor = rows[row][column] / rows[column][column];
            for k in column + 1..n {
                rows[row][k] -= factor * rows[column][k];
            }
        }
    }
    result
}

impl Polytope {
    /// The box between two corners. Its facets have the numbers 0 to 2 dim - 1.
    pub fn cuboid(low: &[f64], high: &[f64]) -> Self {
        let dim = low.len();
        let vertices = (0..1_usize << dim)
            .map(|corner| {
                let is_high = |axis: usize| corner >> axis & 1;
                Vertex {
                    position: (0..dim)
                        .map(|axis| [low[axis], high[axis]][is_high(axis)])
                        .collect(),
                    facets: (0..dim).map(|axis| 2 * axis + is_high(axis)).collect(),
                }
            })
            .collect();
        Self {
            dim,
            vertices,
            tolerance: TOLERANCE,
        }
    }

    /// The same polytope, with another limit for planes that go through a vertex
    pub fn with_tolerance(self, tolerance: f64) -> Self {
        Self { tolerance, ..self }
    }

    /// The convex hull of a few points
    ///
    /// Tries all planes through `dim` points, so this is for the vertices of a cell.
    /// Empty if all points lie in one plane.
    pub fn hull(dim: usize, points: &[Vec<f64>]) -> Self {
        Self::hull_with_planes(dim, points).0
    }

    /// The convex hull with the outward unit normals and offsets of its facets
    pub fn hull_with_planes(dim: usize, points: &[Vec<f64>]) -> (Self, Vec<(Vec<f64>, f64)>) {
        let empty = Self {
            dim,
            vertices: Vec::new(),
            tolerance: TOLERANCE,
        };
        if points.len() <= dim {
            return (empty, Vec::new());
        }
        let center: Vec<f64> = (0..dim)
            .map(|axis| points.iter().map(|p| p[axis]).sum::<f64>() / points.len() as f64)
            .collect();
        let local: Vec<Vec<f64>> = points.iter().map(|p| difference(p, &center)).collect();
        let size = local.iter().map(|p| norm(p)).fold(0.0, f64::max);
        // Coarser than for cutting, because the points have been rounded
        let tolerance = 1e-10 * size;

        let mut facets: Vec<BTreeSet<usize>> = Vec::new();
        let mut planes = Vec::new();
        let mut chosen: Vec<usize> = (0..dim).collect();
        loop {
            if !facets.iter().any(|f| chosen.iter().all(|c| f.contains(c))) {
                let edges: Vec<Vec<f64>> = chosen[1..]
                    .iter()
                    .map(|&i| difference(&local[i], &local[chosen[0]]))
                    .collect();
                // The cofactors are orthogonal to all edges.
                let mut normal: Vec<f64> = (0..dim)
                    .map(|axis| {
                        let minor = edges
                            .iter()
                            .map(|e| (0..dim).filter(|&k| k != axis).map(|k| e[k]).collect())
                            .collect();
                        let sign = if axis % 2 == 0 { 1.0 } else { -1.0 };
                        sign * determinant(minor)
                    })
                    .collect();
                let length = norm(&normal);
                if length > 1e-10 * edges.iter().map(|e| norm(e)).product::<f64>() {
                    normal.iter_mut().for_each(|v| *v /= length);
                    let offset = dot(&normal, &local[chosen[0]]);
                    let sides: Vec<f64> = local.iter().map(|p| dot(&normal, p) - offset).collect();
                    let above = sides.iter().any(|&s| s > tolerance);
                    let below = sides.iter().any(|&s| s < -tolerance);
                    if above != below {
                        let sign = if above { -1.0 } else { 1.0 };
                        normal.iter_mut().for_each(|v| *v *= sign);
                        let offset = sign * offset + dot(&normal, &center);
                        facets.push(
                            (0..points.len())
                                .filter(|&i| sides[i].abs() <= tolerance)
                                .collect(),
                        );
                        planes.push((normal, offset));
                    }
                }
            }
            // Next choice of dim points
            let Some(position) = (0..dim).rev().find(|&i| chosen[i] < points.len() - dim + i)
            else {
                break;
            };
            chosen[position] += 1;
            for i in position + 1..dim {
                chosen[i] = chosen[i - 1] + 1;
            }
        }
        if facets.len() <= dim {
            return (empty, Vec::new());
        }
        let vertices = points
            .iter()
            .enumerate()
            .map(|(i, point)| Vertex {
                position: point.clone(),
                facets: (0..facets.len())
                    .filter(|&f| facets[f].contains(&i))
                    .collect(),
            })
            .filter(|v| v.facets.len() >= dim)
            .collect();
        (
            Self {
                dim,
                vertices,
                tolerance: TOLERANCE,
            },
            planes,
        )
    }

    /// Largest distance of a vertex from the origin
    pub fn radius(&self) -> f64 {
        self.vertices
            .iter()
            .map(|v| norm(&v.position))
            .fold(0.0, f64::max)
    }

    /// Keep the part with `normal · x <= offset`, for a unit normal
    ///
    /// The new facet gets the number `facet`, which must be larger than all others.
    pub fn cut(&mut self, normal: &[f64], offset: f64, facet: usize) {
        let tolerance = self.tolerance * self.radius();
        let sides: Vec<f64> = self
            .vertices
            .iter()
            .map(|v| dot(normal, &v.position) - offset)
            .collect();
        for (vertex, side) in self.vertices.iter_mut().zip(&sides) {
            if side.abs() <= tolerance {
                vertex.facets.push(facet);
            }
        }
        if sides.iter().all(|&s| s <= tolerance) {
            return;
        }
        if sides.iter().all(|&s| s >= -tolerance) {
            self.vertices.clear();
            return;
        }

        let mut created = Vec::new();
        for (a, u) in self.vertices.iter().enumerate() {
            if sides[a] >= -tolerance {
                continue;
            }
            for (b, v) in self.vertices.iter().enumerate() {
                if sides[b] <= tolerance {
                    continue;
                }
                let mut common: Vec<usize> = u
                    .facets
                    .iter()
                    .copied()
                    .filter(|f| v.facets.binary_search(f).is_ok())
                    .collect();
                let is_edge = common.len() + 1 >= self.dim
                    && !self
                        .vertices
                        .iter()
                        .enumerate()
                        .any(|(c, w)| c != a && c != b && is_part(&common, &w.facets));
                if is_edge {
                    let t = sides[a] / (sides[a] - sides[b]);
                    common.push(facet);
                    created.push(Vertex {
                        position: u
                            .position
                            .iter()
                            .zip(&v.position)
                            .map(|(u, v)| u + t * (v - u))
                            .collect(),
                        facets: common,
                    });
                }
            }
        }
        let mut kept = sides.iter().map(|&s| s <= tolerance);
        self.vertices.retain(|_| kept.next().unwrap_or(false));
        self.vertices.append(&mut created);
    }

    /// Divide the face with the given vertices into simplices
    fn triangulate(
        &self,
        face: &[usize],
        apexes: &mut Vec<usize>,
        simplices: &mut Vec<Vec<usize>>,
    ) {
        let Some(&apex) = face.first() else {
            return;
        };
        apexes.push(apex);
        if face.len() == 1 {
            simplices.push(apexes.clone());
        } else {
            let numbers: BTreeSet<usize> = face
                .iter()
                .flat_map(|&v| self.vertices[v].facets.iter().copied())
                .collect();
            let parts: BTreeSet<Vec<usize>> = numbers
                .into_iter()
                .map(|f| self.on_facet(face, f))
                .filter(|part| part.len() < face.len())
                .collect();
            for part in &parts {
                // A facet of this face is not part of another one.
                let is_facet = !parts
                    .iter()
                    .any(|other| other.len() > part.len() && is_part(part, other));
                if is_facet && part[0] != apex {
                    self.triangulate(part, apexes, simplices);
                }
            }
        }
        apexes.pop();
    }

    fn on_facet(&self, among: &[usize], facet: usize) -> Vec<usize> {
        among
            .iter()
            .copied()
            .filter(|&v| self.vertices[v].facets.binary_search(&facet).is_ok())
            .collect()
    }

    /// Volume of a face of dimension `dim`, and its center of gravity
    fn measure_of(&self, face: &[usize], dim: usize) -> (f64, Vec<f64>) {
        let mut simplices = Vec::new();
        self.triangulate(face, &mut Vec::new(), &mut simplices);
        let mut total = 0.0;
        let mut moment = vec![0.0; self.dim];
        for simplex in simplices.iter().filter(|s| s.len() == dim + 1) {
            let first = &self.vertices[simplex[0]].position;
            let edges: Vec<Vec<f64>> = simplex[1..]
                .iter()
                .map(|&v| difference(&self.vertices[v].position, first))
                .collect();
            let factorial: f64 = (1..=dim).map(|k| k as f64).product();
            let volume = if dim == self.dim {
                determinant(edges).abs() / factorial
            } else {
                orthogonal_lengths(edges) / factorial
            };
            total += volume;
            for (axis, m) in moment.iter_mut().enumerate() {
                let sum: f64 = simplex
                    .iter()
                    .map(|&v| self.vertices[v].position[axis])
                    .sum();
                *m += volume * sum / (dim + 1) as f64;
            }
        }
        if total > 0.0 {
            moment.iter_mut().for_each(|m| *m /= total);
        }
        (total, moment)
    }

    pub fn volume(&self) -> f64 {
        let all: Vec<usize> = (0..self.vertices.len()).collect();
        self.measure_of(&all, self.dim).0
    }

    /// Length, area, ... of a facet, and its center of gravity
    pub fn facet(&self, facet: usize) -> (f64, Vec<f64>) {
        let all: Vec<usize> = (0..self.vertices.len()).collect();
        self.measure_of(&self.on_facet(&all, facet), self.dim - 1)
    }

    /// Whether a vertex lies on one of the facets with the numbers below `limit`
    pub fn touches(&self, limit: usize) -> bool {
        self.vertices
            .iter()
            .any(|v| v.facets.first().is_some_and(|&f| f < limit))
    }

    /// Numbers of all facets from `first` on, without the ones that only touch the
    /// polytope in fewer than `dim` vertices
    pub fn facets_from(&self, first: usize) -> Vec<usize> {
        let numbers: BTreeSet<usize> = self
            .vertices
            .iter()
            .flat_map(|v| v.facets.iter().copied())
            .filter(|&f| f >= first)
            .collect();
        let all: Vec<usize> = (0..self.vertices.len()).collect();
        numbers
            .into_iter()
            .filter(|&f| self.on_facet(&all, f).len() >= self.dim)
            .collect()
    }
}

/// Volume of the parallelepiped with fewer edges than dimensions, by Gram-Schmidt
fn orthogonal_lengths(mut edges: Vec<Vec<f64>>) -> f64 {
    let mut result = 1.0;
    for i in 0..edges.len() {
        let (done, rest) = edges.split_at_mut(i);
        let edge = &mut rest[0];
        // Twice, against the rounding errors of the first round
        for _ in 0..2 {
            for unit in done.iter() {
                let projection = dot(unit, edge);
                edge.iter_mut()
                    .zip(unit)
                    .for_each(|(e, u)| *e -= projection * u);
            }
        }
        let length = norm(edge);
        if length == 0.0 {
            return 0.0;
        }
        edge.iter_mut().for_each(|e| *e /= length);
        result *= length;
    }
    result
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cut_cubes() {
        for dim in 1..6 {
            let mut cube = Polytope::cuboid(&vec![0.0; dim], &vec![1.0; dim]);
            assert!((cube.volume() - 1.0).abs() < 1e-13);
            // The corner with the sum of the coordinates below 1 has the volume 1/dim!,
            // and its large facet the area sqrt(dim)/(dim-1)!.
            let unit = (dim as f64).sqrt().recip();
            cube.cut(&vec![unit; dim], unit, 2 * dim);
            let factorial: f64 = (1..=dim).map(|k| k as f64).product();
            assert_eq!(cube.vertices.len(), dim + 1);
            assert!((cube.volume() * factorial - 1.0).abs() < 1e-12, "{dim}");
            let (area, center) = cube.facet(2 * dim);
            let expected = dim as f64 / unit / factorial;
            assert!((area / expected - 1.0).abs() < 1e-12, "{dim}: {area}");
            for c in center {
                assert!((c - 1.0 / dim as f64).abs() < 1e-13);
            }
            // Nothing is left behind a plane through the facet.
            cube.cut(&vec![-unit; dim], -unit, 2 * dim + 1);
            assert_eq!(cube.volume(), 0.0);
        }
    }

    /// A cube with all corners cut in the middle of the edges, where every new plane goes
    /// through earlier vertices: the cuboctahedron
    #[test]
    fn degenerate_cuts() {
        let mut body = Polytope::cuboid(&[-1.0; 3], &[1.0; 3]);
        let unit = 1.0 / 3.0_f64.sqrt();
        for corner in 0..8 {
            let normal: Vec<f64> = (0..3)
                .map(|axis| if corner >> axis & 1 == 0 { unit } else { -unit })
                .collect();
            body.cut(&normal, 2.0 * unit, 6 + corner);
        }
        assert_eq!(body.vertices.len(), 12);
        assert_eq!(body.facets_from(0).len(), 14);
        assert!((body.volume() - 20.0 / 3.0).abs() < 1e-13);

        let points: Vec<Vec<f64>> = body.vertices.iter().map(|v| v.position.clone()).collect();
        let (hull, planes) = Polytope::hull_with_planes(3, &points);
        assert_eq!(planes.len(), 14);
        assert!((hull.volume() - 20.0 / 3.0).abs() < 1e-12);
    }
}
