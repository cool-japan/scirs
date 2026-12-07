//! Dense symmetric eigensolver kernel: Householder tridiagonalisation
//! (EISPACK `tred2`) followed by the implicit-shift QL algorithm (`tql2`).
//!
//! Every routine takes a `parallel` flag. When it is set (the caller runs
//! inside a `workers` pool, see `crate::parallel::worker_pool`), the
//! independent rows/columns of each step are processed on several threads.
//! Each matrix element still goes through exactly the same floating-point
//! operations in the same order, so the result is bit-identical to the
//! sequential run.

use crate::error::{LinalgError, LinalgResult};
use crate::parallel::worker_pool::{
    accumulate_columns, fill_indexed, for_each_row, for_each_row_block,
};
use crate::pow2_scale::{finite_max_abs, mul_pow2, scaled, unit_exponent};

/// Rows per block when a QL sweep's rotations are applied to the eigenvectors.
const ROTATION_BLOCK_ROWS: usize = 16;
use scirs2_core::ndarray::{Array1, Array2, ArrayView2, ScalarOperand};
use scirs2_core::numeric::{Float, NumAssign};
use std::iter::Sum;

/// Row-major contiguous copy of `a`.
fn standard_copy<F: Float>(a: &ArrayView2<F>) -> Array2<F> {
    let mut out = Array2::<F>::zeros(a.raw_dim());
    out.assign(a);
    out
}

fn layout_error() -> LinalgError {
    LinalgError::ComputationError("internal: workspace matrix is not contiguous".to_string())
}

/// Reduce a real symmetric matrix to tridiagonal form using Householder
/// reflections (EISPACK `tred2`).
///
/// Returns `(d, e, z)` where `d` is the diagonal of the tridiagonal matrix, `e`
/// is its sub-diagonal (`e[0]` is unused and set to zero), and `z` is the
/// orthogonal transformation that maps the eigenvectors of the tridiagonal form
/// back to those of the original matrix. The combination with
/// [`symmetric_tridiagonal_ql`] yields the full symmetric eigendecomposition.
pub(crate) fn symmetric_tridiagonalize<F>(
    a: &ArrayView2<F>,
    parallel: bool,
) -> LinalgResult<(Array1<F>, Array1<F>, Array2<F>)>
where
    F: Float + NumAssign + Send + Sync,
{
    let n = a.nrows();
    let mut z_matrix = standard_copy(a);
    let mut d = Array1::<F>::zeros(n);
    let mut e = Array1::<F>::zeros(n);
    let z = z_matrix.as_slice_mut().ok_or_else(layout_error)?;
    let e_vec = e.as_slice_mut().ok_or_else(layout_error)?;

    for i in (1..n).rev() {
        let l = i - 1;
        let mut h = F::zero();
        let mut scale = F::zero();

        if l > 0 {
            for k in 0..=l {
                scale += z[i * n + k].abs();
            }
            if scale == F::zero() {
                e_vec[i] = z[i * n + l];
            } else {
                for k in 0..=l {
                    z[i * n + k] /= scale;
                    h += z[i * n + k] * z[i * n + k];
                }
                let f0 = z[i * n + l];
                let g = if f0 >= F::zero() { -h.sqrt() } else { h.sqrt() };
                e_vec[i] = scale * g;
                h -= f0 * g;
                z[i * n + l] = f0 - g;

                // e[j] = (A u)_j / h for j <= l, using only the lower triangle
                // of rows/columns <= l and row i; independent across j.
                {
                    let z_ro: &[F] = z;
                    let row_i = &z_ro[i * n..i * n + l + 1];
                    fill_indexed(&mut e_vec[..=l], parallel, 2 * (l + 1), |j| {
                        let mut gg = F::zero();
                        for k in 0..=j {
                            gg += z_ro[j * n + k] * row_i[k];
                        }
                        for k in (j + 1)..=l {
                            gg += z_ro[k * n + j] * row_i[k];
                        }
                        gg / h
                    });
                }
                let mut f = F::zero();
                for j in 0..=l {
                    z[j * n + i] = z[i * n + j] / h;
                    f += e_vec[j] * z[i * n + j];
                }

                let hh = f / (h + h);
                for j in 0..=l {
                    let fj = z[i * n + j];
                    e_vec[j] -= hh * fj;
                }
                // Rank-2 update of the lower triangle, row by row.
                let (head, tail) = z.split_at_mut(i * n);
                let row_i = &tail[..=l];
                let e_ro: &[F] = &e_vec[..=l];
                for_each_row(
                    &mut head[..(l + 1) * n],
                    n,
                    0,
                    parallel,
                    j_work(l),
                    |j, row| {
                        let fj = row_i[j];
                        let gj = e_ro[j];
                        for k in 0..=j {
                            let upd = fj * e_ro[k] + gj * row_i[k];
                            row[k] -= upd;
                        }
                    },
                );
            }
        } else {
            e_vec[i] = z[i * n + l];
        }
        d[i] = h;
    }

    if n > 0 {
        d[0] = F::zero();
        e_vec[0] = F::zero();
    }

    // Accumulate the orthogonal transformation.
    let mut g = vec![F::zero(); n];
    for i in 0..n {
        let l = i;
        if d[i] != F::zero() && l > 0 {
            // g[j] = sum_{k < l} z[i][k] * z[k][j], then z[k][j] -= g[j] * z[k][i].
            let g_l = &mut g[..l];
            g_l.iter_mut().for_each(|x| *x = F::zero());
            {
                let z_ro: &[F] = z;
                let coef = &z_ro[i * n..i * n + l];
                accumulate_columns(g_l, z_ro, n, 0, 0, coef, parallel);
            }
            let g_ro: &[F] = g_l;
            for_each_row(&mut z[..l * n], n, 0, parallel, l, |_, row| {
                let zki = row[i];
                for (x, &gj) in row[..l].iter_mut().zip(g_ro) {
                    *x -= gj * zki;
                }
            });
        }
        d[i] = z[i * n + i];
        z[i * n + i] = F::one();
        for j in 0..l {
            z[j * n + i] = F::zero();
            z[i * n + j] = F::zero();
        }
    }

    Ok((d, e, z_matrix))
}

/// Work estimate for one row of the triangular rank-2 update with `l + 1` rows.
fn j_work(l: usize) -> usize {
    l / 2 + 1
}

/// Compute the eigenvalues and eigenvectors of a real symmetric tridiagonal
/// matrix using the implicit-shift QL algorithm with deflation (EISPACK `tql2`).
///
/// `d` holds the diagonal (overwritten with the eigenvalues), `e` holds the
/// sub-diagonal (destroyed), and `z` holds the accumulated transformation from
/// [`symmetric_tridiagonalize`] on input and the eigenvectors on output (column
/// `j` corresponds to eigenvalue `d[j]`).
///
/// The Givens rotations of one QL sweep are recorded and then applied to every
/// row of `z` in sweep order; rows are independent, which is what lets the
/// eigenvector accumulation run in parallel.
pub(crate) fn symmetric_tridiagonal_ql<F>(
    d: &mut Array1<F>,
    e: &mut Array1<F>,
    z: &mut Array2<F>,
    parallel: bool,
) -> LinalgResult<()>
where
    F: Float + NumAssign + Send + Sync,
{
    let n = d.len();
    if n == 0 {
        return Ok(());
    }
    let ncols = z.ncols();
    let z_data = z.as_slice_mut().ok_or_else(layout_error)?;

    // Shift the sub-diagonal so that e[i] couples d[i] and d[i+1].
    for i in 1..n {
        e[i - 1] = e[i];
    }
    e[n - 1] = F::zero();

    let eps = F::epsilon();
    let two = F::one() + F::one();
    let mut f = F::zero();
    let mut tst1 = F::zero();
    let mut rotations: Vec<(usize, F, F)> = Vec::with_capacity(n);

    for l in 0..n {
        // Track the largest tridiagonal element seen so far for the relative
        // deflation test.
        let local = d[l].abs() + e[l].abs();
        if local > tst1 {
            tst1 = local;
        }

        // Find the smallest `m >= l` at which the sub-diagonal is negligible.
        let mut m = l;
        while m < n {
            if e[m].abs() <= eps * tst1 {
                break;
            }
            m += 1;
        }

        if m > l {
            let mut iter = 0usize;
            loop {
                iter += 1;
                if iter > 50 {
                    return Err(LinalgError::ConvergenceError(format!(
                        "Symmetric tridiagonal QL failed to converge for eigenvalue {l} after {iter} iterations"
                    )));
                }

                // Form the implicit (Wilkinson) shift from the leading 2x2.
                let g0 = d[l];
                let mut p = (d[l + 1] - g0) / (two * e[l]);
                let mut r = p.hypot(F::one());
                let signed_r = if p >= F::zero() { r.abs() } else { -r.abs() };
                d[l] = e[l] / (p + signed_r);
                d[l + 1] = e[l] * (p + signed_r);
                let dl1 = d[l + 1];
                let h = g0 - d[l];
                for item in d.iter_mut().take(n).skip(l + 2) {
                    *item -= h;
                }
                f += h;

                // Implicit QL transformation, sweeping from m down to l.
                p = d[m];
                let mut c = F::one();
                let mut c2 = c;
                let mut c3 = c;
                let el1 = e[l + 1];
                let mut s = F::zero();
                let mut s2 = F::zero();
                rotations.clear();
                for i in (l..m).rev() {
                    c3 = c2;
                    c2 = c;
                    s2 = s;
                    let g2 = c * e[i];
                    let h2 = c * p;
                    r = p.hypot(e[i]);
                    e[i + 1] = s * r;
                    s = e[i] / r;
                    c = p / r;
                    p = c * d[i] - s * g2;
                    d[i + 1] = h2 + s * (c * g2 + s * d[i]);
                    rotations.push((i, s, c));
                }

                // Accumulate the sweep's eigenvector rotations: rows in
                // blocks, rotation loop outside the row loop, so independent
                // rows overlap; each row still sees the rotations in sweep
                // order (bit-identical for every `workers`).
                let rots: &[(usize, F, F)] = &rotations;
                for_each_row_block(
                    z_data,
                    ncols,
                    ROTATION_BLOCK_ROWS,
                    parallel,
                    6 * rots.len(),
                    |_, block| {
                        for &(i, s_i, c_i) in rots {
                            for row in block.chunks_exact_mut(ncols) {
                                let hh = row[i + 1];
                                row[i + 1] = s_i * row[i] + c_i * hh;
                                row[i] = c_i * row[i] - s_i * hh;
                            }
                        }
                    },
                );

                p = -s * s2 * c3 * el1 * e[l] / dl1;
                e[l] = s * p;
                d[l] = c * p;

                if e[l].abs() <= eps * tst1 {
                    break;
                }
            }
        }
        d[l] += f;
        e[l] = F::zero();
    }

    Ok(())
}

/// Full symmetric eigendecomposition via `tred2` + `tql2`.
///
/// The matrix is scaled by an exact power of two into `[0.5, 1)` first, so
/// entries from subnormal to near overflow are handled; NaN or infinite
/// input is an error.
///
/// Eigenvalues are returned in descending order; each eigenvector is
/// normalised and its largest-magnitude component is made positive.
pub(crate) fn symmetric_eigen<F>(
    a: &ArrayView2<F>,
    parallel: bool,
) -> LinalgResult<(Array1<F>, Array2<F>)>
where
    F: Float + NumAssign + Sum + Send + Sync + ScalarOperand + 'static,
{
    use crate::norm::vector_norm;

    let n = a.nrows();

    // Exact power-of-two scaling so that max |a_ij| lies in [0.5, 1): `tql2`
    // forms products of two sub-diagonal entries, which would overflow above
    // about 1e154 and underflow below about 1e-154 (f64) without it. The
    // eigenvalues are scaled back below; the eigenvectors are unaffected.
    let amax = finite_max_abs(a).ok_or_else(|| {
        LinalgError::InvalidInputError(
            "Symmetric eigensolver: matrix contains NaN or infinite values".to_string(),
        )
    })?;
    let exponent = unit_exponent(amax);
    let a_scaled = exponent.map(|k| scaled(a, k));
    let a_work = match &a_scaled {
        Some(s) => s.view(),
        None => a.view(),
    };

    // Symmetric eigensolver via Householder tridiagonalization (`tred2`) followed
    // by the implicit-shift QL algorithm with deflation (`tql2`). This is the
    // classic, numerically stable EISPACK approach. Unlike a global-shift QR
    // sweep on the dense matrix, the implicit-shift QL on a tridiagonal form is
    // guaranteed to converge (cubically, locally) and — crucially — resolves
    // clustered / (near-)degenerate spectra reliably.
    let (mut diagonal, mut subdiag, mut q_accumulated) =
        symmetric_tridiagonalize(&a_work, parallel)?;
    drop(a_scaled);
    symmetric_tridiagonal_ql(&mut diagonal, &mut subdiag, &mut q_accumulated, parallel)?;
    let mut eigenvalues = diagonal;
    if let Some(k) = exponent {
        eigenvalues.mapv_inplace(|x| mul_pow2(x, -k));
    }
    if !eigenvalues.iter().all(|x| x.is_finite()) || !q_accumulated.iter().all(|x| x.is_finite()) {
        return Err(LinalgError::ComputationError(
            "Symmetric eigensolver: an eigenvalue or eigenvector is not representable (non-finite)"
                .to_string(),
        ));
    }

    // Sort eigenvalues and eigenvectors in descending order
    let mut indices: Vec<usize> = (0..n).collect();
    indices.sort_by(|&i, &j| {
        eigenvalues[j]
            .partial_cmp(&eigenvalues[i])
            .unwrap_or(std::cmp::Ordering::Equal)
    });

    let sorted_eigenvalues = Array1::from_iter(indices.iter().map(|&i| eigenvalues[i]));
    let mut sorted_eigenvectors = Array2::zeros((n, n));

    for (new_idx, &old_idx) in indices.iter().enumerate() {
        for i in 0..n {
            sorted_eigenvectors[[i, new_idx]] = q_accumulated[[i, old_idx]];
        }
    }

    // Normalize eigenvectors
    for j in 0..n {
        let mut col = sorted_eigenvectors.column_mut(j);
        let norm = vector_norm(&col.to_owned().view(), 2)?;

        if norm > F::epsilon() {
            col.mapv_inplace(|x| x / norm);
        }

        // Ensure consistent sign convention (largest component positive)
        let mut max_idx = 0;
        let mut max_abs = F::zero();
        for i in 0..n {
            let abs_val = col[i].abs();
            if abs_val > max_abs {
                max_abs = abs_val;
                max_idx = i;
            }
        }

        if col[max_idx] < F::zero() {
            col.mapv_inplace(|x| x * (-F::one()));
        }
    }

    Ok((sorted_eigenvalues, sorted_eigenvectors))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::parallel::worker_pool::run_with_workers;

    fn test_matrix(n: usize) -> Array2<f64> {
        let mut state = 0x2545_F491_4F6C_DD1Du64;
        let mut next = || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            (state >> 11) as f64 / (1u64 << 53) as f64 - 0.5
        };
        let b = Array2::from_shape_fn((n, n), |_| next());
        let s = b.dot(&b.t());
        (&s + &s.t()) * 0.5
    }

    #[test]
    fn parallel_kernel_is_bit_identical() {
        for n in [5usize, 40, 160] {
            let a = test_matrix(n);
            let (w_seq, v_seq) = symmetric_eigen(&a.view(), false).expect("sequential");
            let (w_par, v_par) =
                run_with_workers(Some(4), |p| symmetric_eigen(&a.view(), p)).expect("parallel");
            let bits = |x: &[f64]| x.iter().map(|v| v.to_bits()).collect::<Vec<_>>();
            assert_eq!(
                bits(w_seq.as_slice().expect("c")),
                bits(w_par.as_slice().expect("c"))
            );
            assert_eq!(
                bits(v_seq.as_slice().expect("c")),
                bits(v_par.as_slice().expect("c"))
            );
            // And it is an eigendecomposition.
            let av = a.dot(&v_seq);
            for j in 0..n {
                for i in 0..n {
                    assert!((av[[i, j]] - w_seq[j] * v_seq[[i, j]]).abs() < 1e-10);
                }
            }
        }
    }
}
