//! Sparse LU factorisation for the shift-and-invert operators.

use crate::error::{SparseError, SparseResult};
use crate::reorder::{reverse_cuthill_mckee, AdjacencyGraph};
use scirs2_core::numeric::Float;

const NONE: usize = usize::MAX;

/// How a pivot is chosen.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum Pivoting {
    /// The largest element of the column, the diagonal one if it comes close.
    Partial,
    /// The diagonal element, which has to be positive: the factorisation
    /// succeeds exactly for symmetric matrices that are positive definite.
    PositiveDiagonal,
}

/// `P A Q = L U`, column by column (J. R. Gilbert, T. Peierls, SIAM J. Sci.
/// Stat. Comput. 9, 1988, 862-874), with the columns in the reverse
/// Cuthill-McKee order.
pub(crate) struct SparseLu<T> {
    /// Columns of `L` below the unit diagonal: original rows and values.
    lower: Vec<Vec<(usize, T)>>,
    /// Columns of `U` above the diagonal: pivot numbers and values.
    upper: Vec<Vec<(usize, T)>>,
    diagonal: Vec<T>,
    /// Row that was the pivot of each step.
    pivot_row: Vec<usize>,
    /// Column of the matrix that each step took.
    column: Vec<usize>,
}

impl<T: Float> SparseLu<T> {
    /// Factorises the `n × n` matrix with the given elements; elements at the
    /// same place are added.
    pub(crate) fn new(
        n: usize,
        triplets: &[(usize, usize, T)],
        pivoting: Pivoting,
    ) -> SparseResult<Self> {
        let mut columns: Vec<Vec<(usize, T)>> = vec![Vec::new(); n];
        let mut neighbours: Vec<Vec<usize>> = vec![Vec::new(); n];
        let mut largest = T::zero();
        for &(i, j, v) in triplets {
            columns[j].push((i, v));
            largest = largest.max(v.abs());
            if i != j {
                neighbours[i].push(j);
                neighbours[j].push(i);
            }
        }
        for list in &mut neighbours {
            list.sort_unstable();
            list.dedup();
        }
        let column = reverse_cuthill_mckee(&AdjacencyGraph::from_adjacency_list(neighbours))?;
        let threshold = T::epsilon() * largest * T::from(n.max(1)).unwrap_or_else(T::one);
        let tenth = T::from(0.1).unwrap_or_else(T::one);

        let mut lower: Vec<Vec<(usize, T)>> = Vec::with_capacity(n);
        let mut upper: Vec<Vec<(usize, T)>> = Vec::with_capacity(n);
        let mut diagonal = Vec::with_capacity(n);
        let mut pivot_row = Vec::with_capacity(n);
        let mut step_of_row = vec![NONE; n];
        let mut work = vec![T::zero(); n];
        let mut mark = vec![NONE; n];

        for (step, &col) in column.iter().enumerate() {
            // Rows that fill in, in an order in which every row comes before
            // those that it is eliminated from.
            let mut pattern: Vec<usize> = Vec::new();
            let mut stack: Vec<(usize, usize)> = Vec::new();
            for &(row, _) in &columns[col] {
                if mark[row] == step {
                    continue;
                }
                mark[row] = step;
                stack.push((row, 0));
                while let Some((r, next)) = stack.pop() {
                    let children: &[(usize, T)] = match step_of_row[r] {
                        NONE => &[],
                        s => &lower[s],
                    };
                    match children.get(next) {
                        Some(&(child, _)) => {
                            stack.push((r, next + 1));
                            if mark[child] != step {
                                mark[child] = step;
                                stack.push((child, 0));
                            }
                        }
                        None => pattern.push(r),
                    }
                }
            }
            for &(row, v) in &columns[col] {
                work[row] = work[row] + v;
            }
            let mut above = Vec::new();
            for &row in pattern.iter().rev() {
                let s = step_of_row[row];
                if s == NONE {
                    continue;
                }
                let x = work[row];
                if x != T::zero() {
                    above.push((s, x));
                    for &(r, l) in &lower[s] {
                        work[r] = work[r] - l * x;
                    }
                }
            }

            let mut pivot = NONE;
            let mut best = T::zero();
            for &row in &pattern {
                if step_of_row[row] == NONE && work[row].abs() > best {
                    best = work[row].abs();
                    pivot = row;
                }
            }
            let on_diagonal = mark[col] == step && step_of_row[col] == NONE;
            match pivoting {
                Pivoting::Partial => {
                    if on_diagonal && work[col].abs() >= tenth * best {
                        pivot = col;
                    }
                    if pivot == NONE || best <= threshold {
                        return Err(SparseError::SingularMatrix(format!(
                            "No pivot in column {col}"
                        )));
                    }
                }
                Pivoting::PositiveDiagonal => {
                    if !on_diagonal || work[col] <= threshold {
                        return Err(SparseError::ValueError(
                            "The matrix is not positive definite".to_string(),
                        ));
                    }
                    pivot = col;
                }
            }
            let d = work[pivot];
            let mut below = Vec::new();
            for &row in &pattern {
                if step_of_row[row] == NONE && row != pivot && work[row] != T::zero() {
                    below.push((row, work[row] / d));
                }
                work[row] = T::zero();
            }
            step_of_row[pivot] = step;
            pivot_row.push(pivot);
            diagonal.push(d);
            lower.push(below);
            upper.push(above);
        }
        Ok(Self {
            lower,
            upper,
            diagonal,
            pivot_row,
            column,
        })
    }

    /// Solves `A x = b`.
    pub(crate) fn solve(&self, b: &[T]) -> Vec<T> {
        let n = self.diagonal.len();
        let mut rest = b.to_vec();
        let mut y = vec![T::zero(); n];
        for step in 0..n {
            let v = rest[self.pivot_row[step]];
            y[step] = v;
            for &(row, l) in &self.lower[step] {
                rest[row] = rest[row] - l * v;
            }
        }
        let mut x = vec![T::zero(); n];
        for step in (0..n).rev() {
            let v = y[step] / self.diagonal[step];
            x[self.column[step]] = v;
            for &(s, u) in &self.upper[step] {
                y[s] = y[s] - u * v;
            }
        }
        x
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn solves_an_unsymmetric_system_that_needs_pivots() {
        let n = 30;
        let mut a = Vec::new();
        for i in 0..n {
            // A diagonal of zeros in every third row.
            if i % 3 != 0 {
                a.push((i, i, 1.0 + i as f64 * 0.1));
            }
            a.push((i, (i + 1) % n, -2.0));
            a.push((i, (i * 7 + 3) % n, 0.5));
            a.push((i, (i + 1) % n, 0.25));
        }
        let x: Vec<f64> = (0..n).map(|i| (i as f64).sin()).collect();
        let mut b = vec![0.0; n];
        for &(i, j, v) in &a {
            b[i] += v * x[j];
        }
        let lu = SparseLu::new(n, &a, Pivoting::Partial).expect("factorisation");
        for (p, q) in lu.solve(&b).iter().zip(&x) {
            assert!((p - q).abs() < 1e-11);
        }
    }

    #[test]
    fn recognises_singular_and_indefinite_matrices() {
        let singular = [(0, 0, 1.0), (0, 1, 2.0), (1, 0, 2.0), (1, 1, 4.0)];
        assert!(SparseLu::new(2, &singular, Pivoting::Partial).is_err());
        let indefinite = [(0, 0, 1.0), (0, 1, 2.0), (1, 0, 2.0), (1, 1, 1.0)];
        assert!(SparseLu::new(2, &indefinite, Pivoting::Partial).is_ok());
        assert!(SparseLu::new(2, &indefinite, Pivoting::PositiveDiagonal).is_err());
    }
}
