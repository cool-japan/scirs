//! Extreme rays of a polyhedral cone
//!
//! Double description method: T. S. Motzkin et al., "The double description method" (1953), with
//! the combinatorial test for neighbours of K. Fukuda and A. Prodon, "Double description method
//! revisited" (1996).

/// Vectors of the length one closer than this to a plane count as part of it
const TOLERANCE: f64 = 1e-11;

/// An extreme ray of a cone
#[derive(Debug, Clone)]
pub(crate) struct ExtremeRay {
    /// Direction of the length one
    pub(crate) direction: Vec<f64>,
    /// The inequalities that hold with equality, ascending
    pub(crate) tight: Vec<usize>,
}

/// The extreme rays of the cone of all y with `row` · y ≥ 0 for every row
///
/// Returns `None` if the cone contains a line, which has no extreme rays.
/// The space must have at least three dimensions.
pub(crate) fn extreme_rays(rows: &[Vec<f64>]) -> Option<Vec<ExtremeRay>> {
    let rows: Vec<Vec<f64>> = rows.iter().map(|row| unit(row)).collect();
    let dim = rows.first()?.len();
    let basis = independent_rows(&rows, dim)?;
    let mut is_processed = vec![false; rows.len()];

    let mut cone = Cone {
        rays: Vec::new(),
        alive: Vec::new(),
        rays_of_row: vec![Vec::new(); rows.len()],
        dim,
    };
    for (j, direction) in columns_of_inverse(&rows, &basis)?.iter().enumerate() {
        let mut tight = basis.clone();
        tight.remove(j);
        tight.sort_unstable();
        cone.add(unit(direction), tight);
        is_processed[basis[j]] = true;
    }

    for (index, row) in rows.iter().enumerate() {
        if !is_processed[index] && row.iter().any(|x| *x != 0.0) {
            cone.cut(index, row);
        }
    }
    let Cone { rays, alive, .. } = cone;
    let alive: std::collections::HashSet<usize> = alive.into_iter().collect();
    Some(
        rays.into_iter()
            .enumerate()
            .filter(|(id, _)| alive.contains(id))
            .map(|(_, ray)| ray)
            .collect(),
    )
}

struct Cone {
    /// All rays found so far
    rays: Vec<ExtremeRay>,
    /// Those which have not been cut off, ascending
    alive: Vec<usize>,
    /// Those of them on the plane of a row
    rays_of_row: Vec<Vec<usize>>,
    dim: usize,
}

impl Cone {
    fn add(&mut self, direction: Vec<f64>, tight: Vec<usize>) {
        let id = self.rays.len();
        for &row in &tight {
            self.rays_of_row[row].push(id);
        }
        self.rays.push(ExtremeRay { direction, tight });
        self.alive.push(id);
    }

    /// Intersects the cone with one more halfspace
    fn cut(&mut self, index: usize, row: &[f64]) {
        let mut heights = vec![f64::NAN; self.rays.len()];
        let mut below = Vec::new();
        for &id in &self.alive {
            let height = dot(&self.rays[id].direction, row);
            if height.abs() <= TOLERANCE {
                heights[id] = 0.0;
                let tight = &mut self.rays[id].tight;
                let position = tight.partition_point(|other| *other < index);
                tight.insert(position, index);
                self.rays_of_row[index].push(id);
            } else {
                heights[id] = height;
                if height < 0.0 {
                    below.push(id);
                }
            }
        }
        if below.is_empty() {
            return;
        }

        // A new ray appears on each two-dimensional face with one ray above and one below
        let mut created = Vec::new();
        for &low in &below {
            let mut common: std::collections::BTreeMap<usize, usize> = Default::default();
            for &shared in &self.rays[low].tight {
                for &id in &self.rays_of_row[shared] {
                    if heights[id] > 0.0 {
                        *common.entry(id).or_default() += 1;
                    }
                }
            }
            for (high, count) in common {
                if count + 2 < self.dim {
                    continue;
                }
                let mut tight = intersection(&self.rays[low].tight, &self.rays[high].tight);
                if !self.only_rays_of_face(&tight, low, high) {
                    continue;
                }
                let direction: Vec<f64> = self.rays[high]
                    .direction
                    .iter()
                    .zip(&self.rays[low].direction)
                    .map(|(h, l)| l * heights[high] - h * heights[low])
                    .collect();
                let position = tight.partition_point(|other| *other < index);
                tight.insert(position, index);
                created.push((unit(&direction), tight));
            }
        }
        self.alive.retain(|id| heights[*id] >= 0.0);
        for id in below {
            self.rays[id].direction.clear();
            for row in std::mem::take(&mut self.rays[id].tight) {
                self.rays_of_row[row].retain(|other| *other != id);
            }
        }
        for (direction, tight) in created {
            self.add(direction, tight);
        }
    }

    /// Whether the face on which the rows `face` are tight has no third ray
    fn only_rays_of_face(&self, face: &[usize], first: usize, second: usize) -> bool {
        let Some(shortest) = face.iter().min_by_key(|row| self.rays_of_row[**row].len()) else {
            return self.alive.len() == 2;
        };
        !self.rays_of_row[*shortest].iter().any(|&id| {
            id != first
                && id != second
                && face
                    .iter()
                    .all(|row| self.rays[id].tight.binary_search(row).is_ok())
        })
    }
}

fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

/// The vector with the length one; zero stays zero
fn unit(vector: &[f64]) -> Vec<f64> {
    let largest = vector.iter().fold(0.0f64, |m, x| m.max(x.abs()));
    if largest == 0.0 {
        return vector.to_vec();
    }
    let scaled: Vec<f64> = vector.iter().map(|x| x / largest).collect();
    let norm = dot(&scaled, &scaled).sqrt();
    scaled.iter().map(|x| x / norm).collect()
}

fn intersection(a: &[usize], b: &[usize]) -> Vec<usize> {
    a.iter()
        .copied()
        .filter(|x| b.binary_search(x).is_ok())
        .collect()
}

/// As many linearly independent rows as there are columns, those farthest from each other first
fn independent_rows(rows: &[Vec<f64>], dim: usize) -> Option<Vec<usize>> {
    let mut rests = rows.to_vec();
    let mut chosen = Vec::with_capacity(dim);
    for _ in 0..dim {
        let (index, size) = rests
            .iter()
            .map(|rest| dot(rest, rest).sqrt())
            .enumerate()
            .fold(
                (0, 0.0),
                |best, (i, size)| if size > best.1 { (i, size) } else { best },
            );
        if size <= TOLERANCE {
            return None;
        }
        let axis = unit(&rests[index]);
        for rest in &mut rests {
            let along = dot(rest, &axis);
            rest.iter_mut()
                .zip(&axis)
                .for_each(|(x, a)| *x -= along * a);
        }
        rests[index].fill(0.0);
        chosen.push(index);
    }
    Some(chosen)
}

/// The columns of the inverse of the matrix that consists of some of the rows
fn columns_of_inverse(rows: &[Vec<f64>], basis: &[usize]) -> Option<Vec<Vec<f64>>> {
    let n = basis.len();
    let mut matrix: Vec<Vec<f64>> = basis
        .iter()
        .enumerate()
        .map(|(i, row)| {
            let mut line = rows[*row].clone();
            line.extend((0..n).map(|j| if i == j { 1.0 } else { 0.0 }));
            line
        })
        .collect();
    for k in 0..n {
        let pivot = (k..n).max_by(|a, b| matrix[*a][k].abs().total_cmp(&matrix[*b][k].abs()))?;
        matrix.swap(k, pivot);
        let divisor = matrix[k][k];
        if divisor == 0.0 {
            return None;
        }
        matrix[k].iter_mut().for_each(|x| *x /= divisor);
        let line = matrix[k].clone();
        for (_, other) in matrix.iter_mut().enumerate().filter(|(i, _)| *i != k) {
            let factor = other[k];
            other
                .iter_mut()
                .zip(&line)
                .for_each(|(x, l)| *x -= factor * l);
        }
    }
    Some(
        (0..n)
            .map(|j| matrix.iter().map(|line| line[n + j]).collect())
            .collect(),
    )
}
