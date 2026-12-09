//! Worker pools behind the public `workers` arguments.
//!
//! `workers = Some(n)` with `n > 1` runs an operation inside a dedicated Rayon
//! pool (via [`scirs2_core::parallel_ops`]) with `n` threads; `None` and
//! `Some(0 | 1)` run it on the calling thread. Pools are built once per
//! distinct thread count and reused for the life of the process.
//!
//! The kernels that run inside these pools only parallelise over output
//! elements that are independent within one algorithmic step, and every such
//! element is computed with exactly the same sequence of floating-point
//! operations as on the sequential path. Results are therefore bit-identical
//! for every `workers` value and every run; no floating-point reduction is
//! ever split across threads.

use scirs2_core::parallel_ops::{
    IndexedParallelIterator, ParallelIterator, ParallelSliceMut, ThreadPool, ThreadPoolBuilder,
};
use std::collections::HashMap;
use std::sync::{Arc, Mutex, OnceLock};

/// Upper bound on the threads of one pool. Results do not depend on the
/// thread count, so clamping only limits resource use for absurd requests.
const MAX_POOL_THREADS: usize = 256;

/// Minimum amount of scalar work (roughly multiply-adds) in one algorithmic
/// step before it is split across threads. Below this the dispatch overhead
/// dominates (a Rayon dispatch costs tens of microseconds, about 2^16
/// multiply-adds). The value does not affect results.
pub(crate) const PAR_MIN_WORK: usize = 1 << 16;

static POOLS: OnceLock<Mutex<HashMap<usize, Arc<ThreadPool>>>> = OnceLock::new();

/// Return the shared pool with `threads` workers, building it on first use.
///
/// Returns `None` if the pool cannot be built (for example on targets without
/// thread support such as `wasm32-unknown-unknown`); callers then run
/// sequentially.
fn pool_with(threads: usize) -> Option<Arc<ThreadPool>> {
    let threads = threads.min(MAX_POOL_THREADS);
    let pools = POOLS.get_or_init(|| Mutex::new(HashMap::new()));
    let mut guard = pools
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner());
    if let Some(pool) = guard.get(&threads) {
        return Some(Arc::clone(pool));
    }
    let pool = ThreadPoolBuilder::new()
        .num_threads(threads)
        .thread_name(move |i| format!("scirs2-linalg-{threads}w-{i}"))
        .build()
        .ok()?;
    let pool = Arc::new(pool);
    guard.insert(threads, Arc::clone(&pool));
    Some(pool)
}

/// Number of threads that `workers` requests, if it requests more than one.
fn requested_threads(workers: Option<usize>) -> Option<usize> {
    workers.filter(|&n| n > 1)
}

/// Run `op` honouring a `workers` argument.
///
/// `op` receives `true` when it runs inside a dedicated pool with more than
/// one thread (so the kernels may split independent work across threads) and
/// `false` when it runs on the calling thread.
pub(crate) fn run_with_workers<R, Op>(workers: Option<usize>, op: Op) -> R
where
    R: Send,
    Op: FnOnce(bool) -> R + Send,
{
    match requested_threads(workers).and_then(pool_with) {
        Some(pool) => pool.install(|| op(true)),
        None => op(false),
    }
}

/// Apply `op(row_index, row)` to consecutive rows of a row-major buffer.
///
/// `rows` holds whole rows of length `ncols`; the first one has index
/// `first_row`. `work_per_row` estimates the scalar work for one row and is
/// only used to decide whether splitting is worthwhile. Rows are processed
/// independently, so the result is the same whether or not `parallel` is set.
pub(crate) fn for_each_row<T, Op>(
    rows: &mut [T],
    ncols: usize,
    first_row: usize,
    parallel: bool,
    work_per_row: usize,
    op: Op,
) where
    T: Send,
    Op: Fn(usize, &mut [T]) + Send + Sync,
{
    if ncols == 0 || rows.is_empty() {
        return;
    }
    let nrows = rows.len() / ncols;
    let work_per_row = work_per_row.max(1);
    if parallel && nrows > 1 && nrows.saturating_mul(work_per_row) >= PAR_MIN_WORK {
        // Give every task at least ~PAR_MIN_WORK / 4 of work.
        let min_rows = ((PAR_MIN_WORK / 4) / work_per_row).max(1);
        rows.par_chunks_mut(ncols)
            .with_min_len(min_rows)
            .enumerate()
            .for_each(|(offset, row)| op(first_row + offset, row));
    } else {
        rows.chunks_mut(ncols)
            .enumerate()
            .for_each(|(offset, row)| op(first_row + offset, row));
    }
}

/// Apply `op(first_row_index, block)` to consecutive blocks of `block_rows`
/// whole rows (the last block may be shorter) of a row-major buffer.
///
/// This lets a kernel run a loop over many small updates outside a loop over
/// the rows of a block (for example a sequence of plane rotations), which
/// keeps several independent rows in flight instead of one long dependency
/// chain per row. As long as `op` treats the rows of its block
/// independently, the result does not depend on `parallel` or on how blocks
/// are distributed. `work_per_row` is as in [`for_each_row`].
pub(crate) fn for_each_row_block<T, Op>(
    rows: &mut [T],
    ncols: usize,
    block_rows: usize,
    parallel: bool,
    work_per_row: usize,
    op: Op,
) where
    T: Send,
    Op: Fn(usize, &mut [T]) + Send + Sync,
{
    if ncols == 0 || rows.is_empty() {
        return;
    }
    let block_rows = block_rows.max(1);
    let nrows = rows.len() / ncols;
    let work_per_row = work_per_row.max(1);
    let block_len = ncols * block_rows;
    if parallel && nrows > block_rows && nrows.saturating_mul(work_per_row) >= PAR_MIN_WORK {
        // Give every task at least ~PAR_MIN_WORK / 4 of work.
        let min_blocks =
            ((PAR_MIN_WORK / 4) / work_per_row.saturating_mul(block_rows).max(1)).max(1);
        rows.par_chunks_mut(block_len)
            .with_min_len(min_blocks)
            .enumerate()
            .for_each(|(b, block)| op(b * block_rows, block));
    } else {
        rows.chunks_mut(block_len)
            .enumerate()
            .for_each(|(b, block)| op(b * block_rows, block));
    }
}

/// Fill `out[j]` with `op(j)` for every index, possibly in parallel.
///
/// Every element is produced by one call of `op`, so the result does not
/// depend on `parallel`.
pub(crate) fn fill_indexed<T, Op>(out: &mut [T], parallel: bool, work_per_item: usize, op: Op)
where
    T: Send,
    Op: Fn(usize) -> T + Send + Sync,
{
    for_each_row(out, 1, 0, parallel, work_per_item, |j, slot| {
        slot[0] = op(j);
    });
}

/// Column-wise weighted row sums of a row-major block.
///
/// For every `j` in `0..out.len()` this computes, starting from `out[j]`,
/// `out[j] = out[j] + coef[i] * data[(row0 + i) * ncols + col0 + j]` for
/// `i = 0, 1, ..., coef.len() - 1` in that order: exactly the sequential
/// left-to-right dot product of `coef` with column `col0 + j`. Columns are
/// split across threads; the summation order of each column never changes.
pub(crate) fn accumulate_columns<F>(
    out: &mut [F],
    data: &[F],
    ncols: usize,
    row0: usize,
    col0: usize,
    coef: &[F],
    parallel: bool,
) where
    F: Copy + Send + Sync + std::ops::Add<Output = F> + std::ops::Mul<Output = F>,
{
    let width = out.len();
    if width == 0 || coef.is_empty() {
        return;
    }
    let accumulate = |chunk_start: usize, chunk: &mut [F]| {
        let len = chunk.len();
        for (i, &c) in coef.iter().enumerate() {
            let start = (row0 + i) * ncols + col0 + chunk_start;
            for (acc, &x) in chunk.iter_mut().zip(&data[start..start + len]) {
                *acc = *acc + c * x;
            }
        }
    };
    let threads = scirs2_core::parallel_ops::current_num_threads().max(1);
    if parallel && threads > 1 && width > 1 && width.saturating_mul(coef.len()) >= PAR_MIN_WORK {
        // About four chunks per thread, but never narrower than 8 columns.
        let chunk_width = width.div_ceil(threads * 4).max(8);
        out.par_chunks_mut(chunk_width)
            .enumerate()
            .for_each(|(c, chunk)| accumulate(c * chunk_width, chunk));
    } else {
        accumulate(0, out);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn run_with_workers_reports_parallelism() {
        assert!(!run_with_workers(None, |par| par));
        assert!(!run_with_workers(Some(0), |par| par));
        assert!(!run_with_workers(Some(1), |par| par));
        let par = run_with_workers(Some(3), |par| par);
        // Pool construction can only fail on targets without threads.
        assert!(par || pool_with(3).is_none());
    }

    #[test]
    fn pools_are_reused_and_sized() {
        if let (Some(a), Some(b)) = (pool_with(3), pool_with(3)) {
            assert!(Arc::ptr_eq(&a, &b));
            assert_eq!(a.current_num_threads(), 3);
        }
    }

    #[test]
    fn for_each_row_matches_sequential() {
        let ncols = 37;
        let nrows = 1500;
        let mut seq: Vec<f64> = (0..nrows * ncols).map(|i| i as f64 * 0.5).collect();
        let mut par = seq.clone();
        let op = |i: usize, row: &mut [f64]| {
            for (j, x) in row.iter_mut().enumerate() {
                *x = *x * 1.5 + (i * j) as f64;
            }
        };
        for_each_row(&mut seq, ncols, 3, false, ncols, op);
        run_with_workers(Some(4), |p| for_each_row(&mut par, ncols, 3, p, ncols, op));
        assert_eq!(seq, par);
    }

    #[test]
    fn for_each_row_block_matches_sequential() {
        let ncols = 23;
        let nrows = 3001;
        let mut seq: Vec<f64> = (0..nrows * ncols).map(|i| i as f64 * 0.25).collect();
        let mut par = seq.clone();
        let mut by_row = seq.clone();
        let op = |first: usize, block: &mut [f64]| {
            for step in 0..5 {
                for (r, row) in block.chunks_exact_mut(ncols).enumerate() {
                    for (j, x) in row.iter_mut().enumerate() {
                        *x = *x * 0.75 + ((first + r) * j + step) as f64;
                    }
                }
            }
        };
        for_each_row_block(&mut seq, ncols, 16, false, 5 * ncols, op);
        run_with_workers(Some(4), |p| {
            for_each_row_block(&mut par, ncols, 16, p, 5 * ncols, op)
        });
        for_each_row(&mut by_row, ncols, 0, false, 5 * ncols, |i, row| op(i, row));
        assert_eq!(seq, par);
        assert_eq!(seq, by_row);
    }

    #[test]
    fn fill_indexed_fills_in_order() {
        let mut out = vec![0usize; 5000];
        run_with_workers(Some(2), |p| fill_indexed(&mut out, p, 64, |j| j * 2));
        assert!(out.iter().enumerate().all(|(j, &x)| x == j * 2));
    }
}
