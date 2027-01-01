//! Strictly convex quadratic programs, as they occur inside of the nonlinear solvers
//!
//! The dual active-set method of Goldfarb & Idnani, "A numerically stable dual method for solving
//! strictly convex quadratic programs", Math. Program. 27, 1983: start at the unconstrained
//! minimum and take up one violated constraint after the other, dropping those whose multiplier
//! would become negative. The projections are computed afresh in each step, which is simpler and
//! more accurate than updating them, and cheap enough for the sizes that occur here.

use scirs2_core::ndarray::{Array1, Array2};

/// A linear constraint `normal·d + offset >= 0`, or `= 0`
#[derive(Debug, Clone)]
pub(crate) struct LinearRow {
    pub normal: Array1<f64>,
    pub offset: f64,
    pub equality: bool,
    /// Whether the constraint may be violated at a price; see [`solve_elastic`]
    pub soft: bool,
}

/// Solution of a quadratic program
#[derive(Debug, Clone)]
pub(crate) struct QpSolution {
    pub d: Array1<f64>,
    /// Multipliers `λ` with `G d + g = Σ λᵢ normalᵢ`, one for each constraint
    pub multipliers: Array1<f64>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum QpFailure {
    /// No point satisfies the constraints
    Infeasible,
    /// The matrix is not positive definite, or the method did not end
    Numerical,
}

/// Lower triangular factor of a positive definite matrix
pub(crate) fn cholesky(matrix: &Array2<f64>) -> Option<Array2<f64>> {
    let n = matrix.nrows();
    let mut l = Array2::<f64>::zeros((n, n));
    for i in 0..n {
        for j in 0..=i {
            let mut sum = matrix[[i, j]];
            for k in 0..j {
                sum -= l[[i, k]] * l[[j, k]];
            }
            if i == j {
                if !(sum > 1e-15 * matrix[[i, i]].abs()) || !sum.is_finite() {
                    return None;
                }
                l[[i, i]] = sum.sqrt();
            } else {
                l[[i, j]] = sum / l[[j, j]];
            }
        }
    }
    Some(l)
}

/// `L⁻¹ b`
fn forward(l: &Array2<f64>, b: &Array1<f64>) -> Array1<f64> {
    let mut z = b.clone();
    for i in 0..b.len() {
        for k in 0..i {
            z[i] -= l[[i, k]] * z[k];
        }
        z[i] /= l[[i, i]];
    }
    z
}

/// `L⁻ᵀ b`
fn backward(l: &Array2<f64>, b: &Array1<f64>) -> Array1<f64> {
    let mut z = b.clone();
    for i in (0..b.len()).rev() {
        for k in i + 1..b.len() {
            z[i] -= l[[k, i]] * z[k];
        }
        z[i] /= l[[i, i]];
    }
    z
}

/// Orthonormal basis of the active normals (each multiplied by `L⁻¹`) with the triangular factor
#[derive(Default)]
struct ActiveBasis {
    q: Vec<Array1<f64>>,
    /// Column `j` of the triangular factor
    r: Vec<Vec<f64>>,
}

impl ActiveBasis {
    /// Split `v` into coefficients for the basis and the rest, which is orthogonal to it
    fn split(&self, v: &Array1<f64>) -> (Vec<f64>, Array1<f64>) {
        let mut rest = v.clone();
        let mut coefficients = vec![0.0; self.q.len()];
        for _ in 0..2 {
            for (q, c) in self.q.iter().zip(&mut coefficients) {
                let part = q.dot(&rest);
                *c += part;
                rest.scaled_add(-part, q);
            }
        }
        (coefficients, rest)
    }

    fn push(&mut self, v: &Array1<f64>) {
        let (mut column, rest) = self.split(v);
        let length = rest.dot(&rest).sqrt();
        column.push(length);
        self.r.push(column);
        self.q.push(rest / length);
    }

    /// Solve `R x = b`
    fn solve(&self, b: &[f64]) -> Vec<f64> {
        let mut x = b.to_vec();
        for i in (0..x.len()).rev() {
            x[i] /= self.r[i][i];
            for k in 0..i {
                x[k] -= self.r[i][k] * x[i];
            }
        }
        x
    }
}

/// Minimize `½ d·G d + g·d` subject to the constraints
pub(crate) fn solve_qp(
    matrix: &Array2<f64>,
    g: &Array1<f64>,
    rows: &[LinearRow],
) -> Result<QpSolution, QpFailure> {
    let l = cholesky(matrix).ok_or(QpFailure::Numerical)?;
    let mut d = backward(&l, &forward(&l, &-g));
    let normals: Vec<Array1<f64>> = rows.iter().map(|row| forward(&l, &row.normal)).collect();
    let sizes: Vec<f64> = rows
        .iter()
        .map(|row| row.normal.dot(&row.normal).sqrt())
        .collect();

    // Active constraints with the sign of their normal and their multiplier. Those that belong to
    // the vectors of the basis come first, in the same order.
    let mut active: Vec<(usize, f64, f64)> = Vec::new();
    let mut basis = ActiveBasis::default();

    for _ in 0..100 + 20 * (rows.len() + g.len()) {
        // Equalities first, then the constraint that is violated most
        let mut worst: Option<(usize, f64, f64)> = None;
        for (i, row) in rows.iter().enumerate() {
            if active.iter().any(|a| a.0 == i) {
                continue;
            }
            let value = row.normal.dot(&d) + row.offset;
            let tolerance = 1e-13 * (sizes[i] * d.dot(&d).sqrt() + row.offset.abs());
            if row.equality {
                worst = Some((i, if value > 0.0 { -1.0 } else { 1.0 }, f64::INFINITY));
                break;
            }
            if sizes[i] == 0.0 {
                if value < 0.0 {
                    return Err(QpFailure::Infeasible);
                }
                continue;
            }
            let distance = -value / sizes[i];
            if value < -tolerance && worst.is_none_or(|w| distance > w.2) {
                worst = Some((i, 1.0, distance));
            }
        }
        let Some((p, sign, _)) = worst else {
            let mut multipliers = Array1::zeros(rows.len());
            for (i, sign, multiplier) in active {
                multipliers[i] = sign * multiplier;
            }
            return Ok(QpSolution { d, multipliers });
        };

        let row = &rows[p];
        let normal = &normals[p] * sign;
        let length = normal.dot(&normal).sqrt();
        let mut multiplier = 0.0;
        loop {
            let (coefficients, rest) = basis.split(&normal);
            let change = basis.solve(&coefficients);
            let rest_length = rest.dot(&rest).sqrt();
            let independent = rest_length > 1e-10 * length;
            let value = sign * (row.normal.dot(&d) + row.offset);
            if !independent && row.equality {
                let scale = sizes[p] * d.dot(&d).sqrt() + row.offset.abs();
                if value.abs() <= 1e-9 * scale || scale == 0.0 {
                    // It follows from the others. Without a direction of its own, it must not
                    // become part of the basis.
                    active.push((p, sign, multiplier));
                    break;
                }
            }

            let mut shortest = f64::INFINITY;
            let mut leaving = None;
            for (k, &rate) in change.iter().enumerate() {
                let (i, _, u) = active[k];
                if !rows[i].equality && rate > 0.0 && u / rate < shortest {
                    shortest = u / rate;
                    leaving = Some(k);
                }
            }
            let full = if independent {
                -value / (rest_length * rest_length)
            } else {
                f64::INFINITY
            };
            let t = shortest.min(full);
            if !t.is_finite() {
                return Err(QpFailure::Infeasible);
            }
            for (k, rate) in change.iter().enumerate() {
                active[k].2 -= t * rate;
            }
            multiplier += t;
            if independent {
                d.scaled_add(t, &backward(&l, &rest));
            }
            if full <= shortest {
                active.insert(basis.q.len(), (p, sign, multiplier));
                basis.push(&normal);
                break;
            }
            if let Some(k) = leaving {
                let members = basis.q.len();
                active.remove(k);
                basis = ActiveBasis::default();
                for &(i, sign, _) in &active[..members - 1] {
                    basis.push(&(&normals[i] * sign));
                }
            }
        }
    }
    Err(QpFailure::Numerical)
}

/// Like [`solve_qp`], but the soft constraints may be violated at the price `penalty` per unit
///
/// A small quadratic term in the violations keeps the problem strictly convex. Where the
/// constraints can be satisfied with multipliers below the penalty, they are, exactly.
pub(crate) fn solve_elastic(
    matrix: &Array2<f64>,
    g: &Array1<f64>,
    rows: &[LinearRow],
    penalty: f64,
) -> Result<QpSolution, QpFailure> {
    let n = g.len();
    let soft = rows.iter().filter(|row| row.soft).count();
    // Two slacks for an equality, one for each direction
    let slacks: usize = rows
        .iter()
        .filter(|row| row.soft)
        .map(|row| if row.equality { 2 } else { 1 })
        .sum();
    if soft == 0 {
        return solve_qp(matrix, g, rows);
    }
    let largest = rows
        .iter()
        .filter(|row| row.soft)
        .fold(1e-8, |m: f64, row| m.max(row.offset.abs()));
    let total = n + slacks;
    let mut big = Array2::zeros((total, total));
    let mut big_g = Array1::from_elem(total, penalty);
    for i in 0..n {
        big_g[i] = g[i];
        for j in 0..n {
            big[[i, j]] = matrix[[i, j]];
        }
    }
    for i in n..total {
        big[[i, i]] = 1e-3 * penalty / largest;
    }
    let mut big_rows = Vec::with_capacity(rows.len() + slacks);
    let mut next = n;
    for row in rows {
        let mut normal = Array1::zeros(total);
        for i in 0..n {
            normal[i] = row.normal[i];
        }
        if row.soft {
            normal[next] = 1.0;
            next += 1;
            if row.equality {
                normal[next] = -1.0;
                next += 1;
            }
        }
        big_rows.push(LinearRow {
            normal,
            ..row.clone()
        });
    }
    for i in n..total {
        let mut normal = Array1::zeros(total);
        normal[i] = 1.0;
        big_rows.push(LinearRow {
            normal,
            offset: 0.0,
            equality: false,
            soft: false,
        });
    }
    let solution = solve_qp(&big, &big_g, &big_rows)?;
    Ok(QpSolution {
        d: solution.d.iter().take(n).copied().collect(),
        multipliers: solution
            .multipliers
            .iter()
            .take(rows.len())
            .copied()
            .collect(),
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use scirs2_core::ndarray::array;
    use scirs2_core::random::prelude::*;
    use scirs2_core::random::rngs::StdRng;

    fn row(normal: Array1<f64>, offset: f64, equality: bool) -> LinearRow {
        LinearRow {
            normal,
            offset,
            equality,
            soft: true,
        }
    }

    /// `w₀² + 4 w₁²` with `w₀ + w₁ = 1` and `w₀ + 3 w₁ >= 2.5`
    #[test]
    fn an_equality_and_an_inequality() {
        let rows = [
            row(array![1.0, 1.0], -1.0, true),
            row(array![1.0, 3.0], -2.5, false),
        ];
        let matrix = array![[2.0, 0.0], [0.0, 8.0]];
        let solution = solve_qp(&matrix, &array![0.0, 0.0], &rows).expect("feasible");
        assert!((solution.d[0] - 0.25).abs() < 1e-14);
        assert!((solution.d[1] - 0.75).abs() < 1e-14);
        // 2 w₀ = λ₁ + λ₂ and 8 w₁ = λ₁ + 3 λ₂
        assert!((solution.multipliers[0] + 2.25).abs() < 1e-12);
        assert!((solution.multipliers[1] - 2.75).abs() < 1e-12);
    }

    #[test]
    fn contradictions_are_noticed_and_divided_by_the_elastic_form() {
        let rows = [row(array![1.0], -2.0, false), row(array![-1.0], 1.0, false)];
        let matrix = array![[1.0]];
        let g = array![0.0];
        assert_eq!(
            solve_qp(&matrix, &g, &rows).err(),
            Some(QpFailure::Infeasible)
        );
        // Each point between 1 and 2 violates them by 1 in total.
        let solution = solve_elastic(&matrix, &g, &rows, 100.0).expect("always feasible");
        assert!(solution.d[0] > 0.99 && solution.d[0] < 2.01);
        let twice = [
            row(array![1.0, 2.0], -1.0, true),
            row(array![2.0, 4.0], -2.0, true),
        ];
        let solution = solve_qp(&Array2::eye(2), &array![0.0, 0.0], &twice).expect("consistent");
        assert!((solution.d[0] - 0.2).abs() < 1e-12 && (solution.d[1] - 0.4).abs() < 1e-12);
    }

    /// The conditions of Karush, Kuhn and Tucker are sufficient for a convex problem.
    #[test]
    fn random_problems_satisfy_the_optimality_conditions() {
        let mut rng = StdRng::seed_from_u64(7);
        let mut solved = 0;
        for case in 0..400 {
            let n = 1 + case % 7;
            let m = case % 12;
            let mut number = || rng.random_range(-1.0..1.0);
            let a = Array2::from_shape_simple_fn((n, n), &mut number);
            let matrix = a.dot(&a.t()) + Array2::<f64>::eye(n) * 1e-3;
            let g = Array1::from_shape_simple_fn(n, &mut number);
            let rows: Vec<LinearRow> = (0..m)
                .map(|i| {
                    let normal = Array1::from_shape_simple_fn(n, &mut number);
                    row(normal, number(), i < n / 2 && case % 3 == 0)
                })
                .collect();
            let Ok(solution) = solve_qp(&matrix, &g, &rows) else {
                continue;
            };
            solved += 1;
            let mut rest = matrix.dot(&solution.d) + &g;
            let size = 1.0
                + solution
                    .multipliers
                    .iter()
                    .fold(0.0, |m: f64, v| m.max(v.abs()));
            for (row, &multiplier) in rows.iter().zip(&solution.multipliers) {
                rest.scaled_add(-multiplier, &row.normal);
                let value = row.normal.dot(&solution.d) + row.offset;
                assert!(value > -1e-9 && (!row.equality || value < 1e-9));
                assert!(row.equality || multiplier >= -1e-10 * size);
                assert!((value * multiplier).abs() < 1e-8 * size);
            }
            assert!(rest.iter().all(|v| v.abs() < 1e-9 * size), "{case}: {rest}");
        }
        assert!(solved > 200);
    }
}
