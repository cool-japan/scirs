//! Work queue of the former hand-rolled work-stealing scheduler.
//!
//! Deprecated: the scheduler now runs on Rayon pools (see
//! `crate::parallel::worker_pool`), which provide the work stealing, and
//! nothing in this crate uses [`WorkQueue`] any more. The type is kept,
//! unchanged, only so that code written against earlier 0.6 releases still
//! compiles.
#![allow(deprecated)]

use std::collections::VecDeque;
use std::time::Duration;

use super::core::WorkItem;

/// Work queue for a single worker thread
#[deprecated(
    since = "0.6.6",
    note = "unused: nothing in scirs2-linalg uses WorkQueue any more; the work-stealing scheduler runs on Rayon pools"
)]
#[derive(Debug)]
pub struct WorkQueue<T: Clone> {
    /// Double-ended queue for work items
    pub items: VecDeque<WorkItem<T>>,
    /// Number of items processed by this worker
    pub processed_count: usize,
    /// Total execution time for this worker
    pub total_time: Duration,
    /// Average execution time per item
    pub avg_time: Duration,
}

impl<T: Clone> Default for WorkQueue<T> {
    fn default() -> Self {
        Self {
            items: VecDeque::new(),
            processed_count: 0,
            total_time: Duration::ZERO,
            avg_time: Duration::ZERO,
        }
    }
}

impl<T: Clone> WorkQueue<T> {
    /// Add work item to the front of the queue (for local work)
    pub fn push_front(&mut self, item: WorkItem<T>) {
        self.items.push_front(item);
    }

    /// Add work item to the back of the queue (for stolen work)
    pub fn push_back(&mut self, item: WorkItem<T>) {
        self.items.push_back(item);
    }

    /// Take work from the front (local work)
    pub fn pop_front(&mut self) -> Option<WorkItem<T>> {
        self.items.pop_front()
    }

    /// Steal work from the back (work stealing)
    pub fn steal_back(&mut self) -> Option<WorkItem<T>> {
        if self.items.len() > 1 {
            self.items.pop_back()
        } else {
            None
        }
    }

    /// Update timing statistics
    pub fn update_timing(&mut self, executiontime: Duration) {
        self.processed_count += 1;
        self.total_time += executiontime;
        self.avg_time = self.total_time / self.processed_count as u32;
    }

    /// Get the current load (estimated remaining work time)
    pub fn estimated_load(&self) -> Duration {
        let base_time = if self.avg_time.is_zero() {
            Duration::from_millis(1) // Default estimate
        } else {
            self.avg_time
        };

        self.items
            .iter()
            .map(|item| item.estimated_time.unwrap_or(base_time))
            .sum()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn work_queue_is_source_compatible() {
        let mut q: WorkQueue<u32> = WorkQueue::default();
        q.push_front(WorkItem::new(0, 10));
        q.push_back(WorkItem::new(1, 11));
        assert_eq!(q.estimated_load(), Duration::from_millis(2));
        assert_eq!(q.steal_back().map(|w| w.payload), Some(11));
        assert!(q.steal_back().is_none());
        assert_eq!(q.pop_front().map(|w| w.id), Some(0));
        q.update_timing(Duration::from_millis(4));
        q.update_timing(Duration::from_millis(2));
        assert_eq!(q.processed_count, 2);
        assert_eq!(q.avg_time, Duration::from_millis(3));
        assert_eq!(q.total_time, Duration::from_millis(6));
        assert!(q.items.is_empty());
    }
}
