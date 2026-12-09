//! Batch executor for independent work items.
//!
//! [`WorkStealingScheduler`] collects [`WorkItem`]s with
//! [`submit_work`](WorkStealingScheduler::submit_work) and runs them with
//! [`execute`](WorkStealingScheduler::execute) on a dedicated Rayon pool
//! (through [`scirs2_core::parallel_ops`]) with the configured number of
//! workers. Rayon provides the work stealing; this type only keeps the
//! submission queue, the result order and some statistics.
//!
//! Results are returned in submission order, independent of scheduling.

use crate::error::{LinalgError, LinalgResult};
use crate::parallel::worker_pool::run_with_workers;
use scirs2_core::parallel_ops::{IntoParallelIterator, ParallelIterator};
use std::sync::Mutex;
use std::time::{Duration, Instant};

use super::core::{
    LoadBalancingParams, MatrixOperationType, SchedulerStats, StealingStrategy, WorkComplexity,
    WorkItem, WorkloadCharacteristics,
};

/// Executor for batches of independent work items.
pub struct WorkStealingScheduler<T: Clone>
where
    T: Send + 'static,
{
    /// Items submitted since the last `execute`, in submission order.
    pending: Mutex<Vec<WorkItem<T>>>,
    /// Number of worker threads used by `execute`.
    num_workers: usize,
    /// Statistics collection
    stats: Mutex<SchedulerStats>,
    /// Requested strategy (Rayon's work stealing is used in every case; the
    /// value is kept for introspection).
    stealing_strategy: StealingStrategy,
    /// Requested load-balancing parameters (kept for introspection).
    load_balancing_params: LoadBalancingParams,
}

impl<T: Send + 'static + Clone> WorkStealingScheduler<T> {
    /// Create a new scheduler with `num_workers` worker threads.
    pub fn new(num_workers: usize) -> Self {
        Self::with_strategy(
            num_workers,
            StealingStrategy::default(),
            LoadBalancingParams::default(),
        )
    }

    /// Create a new scheduler with a custom strategy.
    pub fn with_strategy(
        num_workers: usize,
        strategy: StealingStrategy,
        params: LoadBalancingParams,
    ) -> Self {
        Self {
            pending: Mutex::new(Vec::new()),
            num_workers: num_workers.max(1),
            stats: Mutex::new(SchedulerStats::default()),
            stealing_strategy: strategy,
            load_balancing_params: params,
        }
    }

    /// Create a scheduler configured for a class of matrix operation.
    pub fn formatrix_operation(
        num_workers: usize,
        operation_type: MatrixOperationType,
        matrixsize: (usize, usize),
    ) -> Self {
        let workers = num_workers.max(1);
        let (strategy, chunksize) = match operation_type {
            MatrixOperationType::MatrixVectorMultiplication => {
                (StealingStrategy::LocalityAware, matrixsize.0 / workers)
            }
            MatrixOperationType::MatrixMatrixMultiplication => (
                StealingStrategy::Adaptive,
                (matrixsize.0 * matrixsize.1) / (workers * 8),
            ),
            MatrixOperationType::Decomposition => {
                (StealingStrategy::Adaptive, matrixsize.0 / (workers * 2))
            }
            MatrixOperationType::EigenComputation => {
                (StealingStrategy::MostLoaded, matrixsize.0 / workers)
            }
            MatrixOperationType::IterativeSolver => {
                (StealingStrategy::RoundRobin, matrixsize.0 / (workers * 4))
            }
        };
        let params = LoadBalancingParams {
            chunksize: chunksize.max(1),
            ..LoadBalancingParams::default()
        };
        Self::with_strategy(num_workers, strategy, params)
    }

    /// Queue work items for the next [`execute`](Self::execute).
    pub fn submit_work(&self, items: Vec<WorkItem<T>>) -> LinalgResult<()> {
        let mut pending = self.pending.lock().map_err(|_| poisoned())?;
        pending.extend(items);
        Ok(())
    }

    /// Number of worker threads used by [`execute`](Self::execute).
    pub fn num_workers(&self) -> usize {
        self.num_workers
    }

    /// The strategy this scheduler was configured with.
    pub fn strategy(&self) -> StealingStrategy {
        self.stealing_strategy
    }

    /// The load-balancing parameters this scheduler was configured with.
    pub fn load_balancing_params(&self) -> &LoadBalancingParams {
        &self.load_balancing_params
    }

    /// Run every queued item with `workfn` and return the results in
    /// submission order. The queue is empty afterwards.
    ///
    /// A panic in `workfn` is propagated to the caller (Rayon re-raises it
    /// after the other items have finished); no thread is left behind.
    pub fn execute<F, R>(&self, workfn: F) -> LinalgResult<Vec<R>>
    where
        F: Fn(T) -> R + Send + Sync,
        R: Send,
    {
        let items = std::mem::take(&mut *self.pending.lock().map_err(|_| poisoned())?);
        let count = items.len();
        let start = Instant::now();
        let results: Vec<R> = run_with_workers(Some(self.num_workers), |parallel| {
            if parallel {
                items
                    .into_par_iter()
                    .map(|item| workfn(item.payload))
                    .collect()
            } else {
                items.into_iter().map(|item| workfn(item.payload)).collect()
            }
        });
        let elapsed = start.elapsed();

        let mut stats = self.stats.lock().map_err(|_| poisoned())?;
        stats.total_items += count;
        stats.total_execution_time += elapsed;
        Ok(results)
    }

    /// Get current scheduler statistics.
    pub fn get_stats(&self) -> SchedulerStats {
        match self.stats.lock() {
            Ok(stats) => {
                let mut stats = stats.clone();
                // Rayon balances the load; there is no per-queue imbalance.
                stats.load_balance_efficiency = 1.0;
                stats
            }
            Err(_) => SchedulerStats::default(),
        }
    }

    /// Record workload characteristics. Rayon's work stealing adapts on its
    /// own, so this only refreshes the efficiency estimate.
    pub fn optimize_for_workload(
        &self,
        _workload_characteristics: WorkloadCharacteristics,
    ) -> LinalgResult<()> {
        let mut stats = self.stats.lock().map_err(|_| poisoned())?;
        stats.load_balance_efficiency = 1.0;
        Ok(())
    }

    /// Chunk sizes proportional to the relative efficiency of each worker,
    /// clamped to `1..=base_worksize`.
    pub fn adaptive_chunk_sizing(
        &self,
        base_worksize: usize,
        worker_efficiency: &[f64],
    ) -> Vec<usize> {
        if worker_efficiency.is_empty() {
            return Vec::new();
        }
        let total_efficiency: f64 = worker_efficiency.iter().sum();
        let avg_efficiency = total_efficiency / worker_efficiency.len() as f64;

        worker_efficiency
            .iter()
            .map(|&efficiency| {
                let efficiency_ratio = if avg_efficiency > 0.0 {
                    efficiency / avg_efficiency
                } else {
                    1.0
                };
                let chunksize = (base_worksize as f64 * efficiency_ratio) as usize;
                chunksize.clamp(1, base_worksize.max(1))
            })
            .collect()
    }

    /// Predict the execution time of one item from the history so far.
    pub fn predict_execution_time(&self, workcomplexity: WorkComplexity) -> Duration {
        let (base_time, variance) = match self.stats.lock() {
            Ok(stats) if stats.total_items > 0 => (
                stats.total_execution_time / stats.total_items.min(u32::MAX as usize) as u32,
                stats.time_variance,
            ),
            _ => (Duration::from_millis(1), 0.0),
        };

        match workcomplexity {
            WorkComplexity::Constant => base_time,
            WorkComplexity::Linear => base_time * 2,
            WorkComplexity::Quadratic => base_time * 4,
            WorkComplexity::Variable => Duration::from_nanos(
                (base_time.as_nanos() as f64 * (1.0 + variance)).max(1.0) as u64,
            ),
        }
    }
}

fn poisoned() -> LinalgError {
    LinalgError::ComputationError("work scheduler lock poisoned".to_string())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn execute_returns_results_in_submission_order() {
        for workers in [1usize, 2, 4, 64] {
            let scheduler = WorkStealingScheduler::new(workers);
            let items = (0..1000).map(|i| WorkItem::new(i, i)).collect();
            scheduler.submit_work(items).expect("submit");
            let out = scheduler.execute(|x: usize| x * 3).expect("execute");
            assert_eq!(out, (0..1000).map(|x| x * 3).collect::<Vec<_>>());
            assert_eq!(scheduler.get_stats().total_items, 1000);
        }
    }

    #[test]
    fn execute_handles_single_and_empty_batches() {
        let scheduler = WorkStealingScheduler::<u8>::new(2);
        assert!(scheduler.execute(|x| x).expect("empty").is_empty());
        scheduler
            .submit_work(vec![WorkItem::new(0, 7u8)])
            .expect("submit");
        assert_eq!(scheduler.execute(|x| x + 1).expect("single"), vec![8]);
    }

    #[test]
    fn panicking_item_is_propagated_not_hung() {
        let result = std::panic::catch_unwind(|| {
            let scheduler = WorkStealingScheduler::new(2);
            let items = (0..10).map(|i| WorkItem::new(i, i)).collect();
            scheduler.submit_work(items).expect("submit");
            scheduler.execute(|x: usize| {
                assert!(x != 5, "deliberate");
                x
            })
        });
        assert!(result.is_err());
    }
}
