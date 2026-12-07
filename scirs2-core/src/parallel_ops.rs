//! Parallel operations abstraction layer
//!
//! One import — `use scirs2_core::parallel_ops::*;` — for code that runs on
//! Rayon when the `parallel` feature is on and on the calling thread when it
//! is off (for example on `wasm32-unknown-unknown`, which has no threads).
//!
//! # Usage
//!
//! ```rust
//! use scirs2_core::parallel_ops::*;
//!
//! // Works with or without the parallel feature
//! let results: Vec<i32> = (0..1000)
//!     .into_par_iter()
//!     .map(|x| x * x)
//!     .collect();
//! assert_eq!(results[999], 999 * 999);
//!
//! let doubled = parallel_map(&[1, 2, 3], |x| x * 2);
//! assert_eq!(doubled, vec![2, 4, 6]);
//! ```
//!
//! # With the `parallel` feature
//!
//! Rayon's prelude is re-exported unchanged, together with `ThreadPool` and
//! `ThreadPoolBuilder`.
//!
//! # Without the `parallel` feature
//!
//! The same names resolve to sequential stand-ins built on `std` iterators:
//!
//! - The entry points `into_par_iter()`, `par_iter()`, `par_iter_mut()`,
//!   `par_chunks()`, `par_chunks_mut()`, `par_windows()` and `par_bridge()`
//!   return the corresponding `std` iterator, and the `par_sort*` family sorts
//!   in place.
//! - Every adapter that `std::iter::Iterator` has under the same name and
//!   shape — `map`, `filter`, `filter_map`, `flat_map`, `enumerate`, `zip`,
//!   `for_each`, `try_for_each`, `sum`, `count`, `any`, `all`, `min_by`,
//!   `collect`, … — is therefore the `std` one.
//! - Rayon-only adapters with an obvious sequential meaning (`reduce_with`,
//!   `find_any`, `map_init`, `flat_map_iter`, `with_min_len`,
//!   `collect_into_vec`, …) come from the stand-in `ParallelIterator` and
//!   `IndexedParallelIterator` traits.
//! - The free functions of this module ([`parallel_map`], [`par_join`],
//!   [`num_threads`], …) run a plain loop; `num_threads()` is 1.
//!
//! ## What does not carry over
//!
//! Code that uses the following compiles only with `parallel`, and is gated
//! on the feature by the crate that writes it:
//!
//! - `fold`, `reduce`, `try_fold` and `try_reduce`. Rayon's take an identity
//!   *closure* (`reduce(|| 0, |a, b| a + b)`); `std`'s take a value, or
//!   nothing. They fail to compile rather than change meaning. `reduce_with`,
//!   `sum` and [`parallel_tree_reduce`] are spelled the same both ways.
//! - Rayon adapters with no stand-in here (`chunks`, `update`, `while_some`,
//!   `find_map_any`, `take_any`, …).
//! - `ThreadPool` and `ThreadPoolBuilder`.
//! - `ndarray`'s own parallel methods (`par_mapv_inplace`,
//!   `Zip::par_for_each`, `par_azip!`), which need `ndarray`'s Rayon support.
//!
//! The stand-ins accept closures that are neither `Sync` nor `Send`; Rayon
//! does not. Code written with the feature off must still be built with it on.

// When parallel is enabled, directly re-export Rayon's prelude
#[cfg(feature = "parallel")]
pub use rayon::prelude::*;

// Re-export ThreadPoolBuilder and ThreadPool when parallel is enabled
#[cfg(feature = "parallel")]
pub use rayon::{ThreadPool, ThreadPoolBuilder};

/// Sequential stand-ins for the Rayon names this module re-exports when the
/// `parallel` feature is on. The module documentation lists what is covered
/// and what is not.
///
/// Design rule: the entry points hand out plain `std` iterators, and the
/// stand-in iterator traits declare **no method that `Iterator` declares**.
/// A trait that re-declared `map` or `collect` would make every `.map(…)` in
/// a file that glob-imports this module ambiguous.
#[cfg(not(feature = "parallel"))]
mod sequential {
    use std::cmp::Ordering;
    use std::marker::PhantomData;

    /// Stand-in for `rayon::iter::IntoParallelIterator`: `into_par_iter()` is
    /// `into_iter()`.
    pub trait IntoParallelIterator {
        /// The `std` iterator returned in place of a parallel one.
        type Iter: Iterator<Item = Self::Item>;
        /// The type of item the iterator yields.
        type Item;

        /// Returns the `std` iterator over `self`.
        fn into_par_iter(self) -> Self::Iter;
    }

    impl<I: IntoIterator> IntoParallelIterator for I {
        type Iter = I::IntoIter;
        type Item = I::Item;

        fn into_par_iter(self) -> Self::Iter {
            self.into_iter()
        }
    }

    /// Stand-in for `rayon::iter::IntoParallelRefIterator`: `par_iter()` is
    /// `(&collection).into_iter()`.
    pub trait IntoParallelRefIterator<'data> {
        /// The `std` iterator returned in place of a parallel one.
        type Iter: Iterator<Item = Self::Item>;
        /// The type of item the iterator yields (a shared reference).
        type Item;

        /// Returns the `std` iterator over shared references into `self`.
        fn par_iter(&'data self) -> Self::Iter;
    }

    impl<'data, C: 'data + ?Sized> IntoParallelRefIterator<'data> for C
    where
        &'data C: IntoIterator,
    {
        type Iter = <&'data C as IntoIterator>::IntoIter;
        type Item = <&'data C as IntoIterator>::Item;

        fn par_iter(&'data self) -> Self::Iter {
            <&'data C as IntoIterator>::into_iter(self)
        }
    }

    /// Stand-in for `rayon::iter::IntoParallelRefMutIterator`:
    /// `par_iter_mut()` is `(&mut collection).into_iter()`.
    pub trait IntoParallelRefMutIterator<'data> {
        /// The `std` iterator returned in place of a parallel one.
        type Iter: Iterator<Item = Self::Item>;
        /// The type of item the iterator yields (a mutable reference).
        type Item;

        /// Returns the `std` iterator over mutable references into `self`.
        fn par_iter_mut(&'data mut self) -> Self::Iter;
    }

    impl<'data, C: 'data + ?Sized> IntoParallelRefMutIterator<'data> for C
    where
        &'data mut C: IntoIterator,
    {
        type Iter = <&'data mut C as IntoIterator>::IntoIter;
        type Item = <&'data mut C as IntoIterator>::Item;

        fn par_iter_mut(&'data mut self) -> Self::Iter {
            <&'data mut C as IntoIterator>::into_iter(self)
        }
    }

    /// Stand-in for `rayon::slice::ParallelSlice`.
    pub trait ParallelSlice<T> {
        /// The slice the other methods work on.
        fn as_parallel_slice(&self) -> &[T];

        /// `chunks(chunk_size)`.
        fn par_chunks(&self, chunk_size: usize) -> std::slice::Chunks<'_, T> {
            self.as_parallel_slice().chunks(chunk_size)
        }

        /// `chunks_exact(chunk_size)`.
        fn par_chunks_exact(&self, chunk_size: usize) -> std::slice::ChunksExact<'_, T> {
            self.as_parallel_slice().chunks_exact(chunk_size)
        }

        /// `windows(window_size)`.
        fn par_windows(&self, window_size: usize) -> std::slice::Windows<'_, T> {
            self.as_parallel_slice().windows(window_size)
        }
    }

    impl<T> ParallelSlice<T> for [T] {
        fn as_parallel_slice(&self) -> &[T] {
            self
        }
    }

    /// Stand-in for `rayon::slice::ParallelSliceMut`.
    pub trait ParallelSliceMut<T> {
        /// The slice the other methods work on.
        fn as_parallel_slice_mut(&mut self) -> &mut [T];

        /// `chunks_mut(chunk_size)`.
        fn par_chunks_mut(&mut self, chunk_size: usize) -> std::slice::ChunksMut<'_, T> {
            self.as_parallel_slice_mut().chunks_mut(chunk_size)
        }

        /// `chunks_exact_mut(chunk_size)`.
        fn par_chunks_exact_mut(&mut self, chunk_size: usize) -> std::slice::ChunksExactMut<'_, T> {
            self.as_parallel_slice_mut().chunks_exact_mut(chunk_size)
        }

        /// `sort()` (stable).
        fn par_sort(&mut self)
        where
            T: Ord,
        {
            self.as_parallel_slice_mut().sort();
        }

        /// `sort_by(compare)` (stable).
        fn par_sort_by<F>(&mut self, compare: F)
        where
            F: FnMut(&T, &T) -> Ordering,
        {
            self.as_parallel_slice_mut().sort_by(compare);
        }

        /// `sort_by_key(key)` (stable).
        fn par_sort_by_key<K, F>(&mut self, key: F)
        where
            K: Ord,
            F: FnMut(&T) -> K,
        {
            self.as_parallel_slice_mut().sort_by_key(key);
        }

        /// `sort_by_cached_key(key)` (stable).
        fn par_sort_by_cached_key<K, F>(&mut self, key: F)
        where
            K: Ord,
            F: FnMut(&T) -> K,
        {
            self.as_parallel_slice_mut().sort_by_cached_key(key);
        }

        /// `sort_unstable()`.
        fn par_sort_unstable(&mut self)
        where
            T: Ord,
        {
            self.as_parallel_slice_mut().sort_unstable();
        }

        /// `sort_unstable_by(compare)`.
        fn par_sort_unstable_by<F>(&mut self, compare: F)
        where
            F: FnMut(&T, &T) -> Ordering,
        {
            self.as_parallel_slice_mut().sort_unstable_by(compare);
        }

        /// `sort_unstable_by_key(key)`.
        fn par_sort_unstable_by_key<K, F>(&mut self, key: F)
        where
            K: Ord,
            F: FnMut(&T) -> K,
        {
            self.as_parallel_slice_mut().sort_unstable_by_key(key);
        }
    }

    impl<T> ParallelSliceMut<T> for [T] {
        fn as_parallel_slice_mut(&mut self) -> &mut [T] {
            self
        }
    }

    /// Stand-in for `rayon::iter::ParallelBridge`: `par_bridge()` returns the
    /// iterator itself.
    pub trait ParallelBridge: Iterator + Sized {
        /// Returns `self`.
        fn par_bridge(self) -> Self {
            self
        }
    }

    impl<I: Iterator> ParallelBridge for I {}

    /// Stand-in for `rayon::iter::ParallelIterator`, implemented for every
    /// `std` iterator.
    ///
    /// It adds only Rayon adapters that `Iterator` lacks; see the design rule
    /// on this module.
    pub trait ParallelIterator: Iterator + Sized {
        /// Rayon's `reduce` without an identity: `None` for an empty iterator.
        fn reduce_with<OP>(self, op: OP) -> Option<Self::Item>
        where
            OP: FnMut(Self::Item, Self::Item) -> Self::Item,
        {
            Iterator::reduce(self, op)
        }

        /// The first item that satisfies `predicate`. Rayon may return any
        /// match; the first one is a valid answer.
        fn find_any<P>(mut self, predicate: P) -> Option<Self::Item>
        where
            P: FnMut(&Self::Item) -> bool,
        {
            Iterator::find(&mut self, predicate)
        }

        /// The first item that satisfies `predicate`.
        fn find_first<P>(mut self, predicate: P) -> Option<Self::Item>
        where
            P: FnMut(&Self::Item) -> bool,
        {
            Iterator::find(&mut self, predicate)
        }

        /// `flat_map` whose closure returns a sequential iterator.
        fn flat_map_iter<U, F>(self, map_op: F) -> std::iter::FlatMap<Self, U, F>
        where
            U: IntoIterator,
            F: FnMut(Self::Item) -> U,
        {
            Iterator::flat_map(self, map_op)
        }

        /// `flatten` over items that are sequential iterators.
        fn flatten_iter(self) -> std::iter::Flatten<Self>
        where
            Self::Item: IntoIterator,
        {
            Iterator::flatten(self)
        }

        /// `map` with a mutable state handed to every call. Rayon clones
        /// `init` once per worker; here there is one worker and one state.
        fn map_with<T, F, R>(self, init: T, mut map_op: F) -> impl Iterator<Item = R>
        where
            F: FnMut(&mut T, Self::Item) -> R,
        {
            let mut state = init;
            Iterator::map(self, move |item| map_op(&mut state, item))
        }

        /// `map` with a mutable state built by `init`. Rayon calls `init` once
        /// per worker; here it is called once.
        fn map_init<INIT, T, F, R>(self, init: INIT, mut map_op: F) -> impl Iterator<Item = R>
        where
            INIT: FnOnce() -> T,
            F: FnMut(&mut T, Self::Item) -> R,
        {
            let mut state = init();
            Iterator::map(self, move |item| map_op(&mut state, item))
        }

        /// `for_each` with a mutable state handed to every call.
        fn for_each_with<T, OP>(self, init: T, mut op: OP)
        where
            OP: FnMut(&mut T, Self::Item),
        {
            let mut state = init;
            Iterator::for_each(self, |item| op(&mut state, item));
        }

        /// `for_each` with a mutable state built by `init`.
        fn for_each_init<INIT, T, OP>(self, init: INIT, mut op: OP)
        where
            INIT: FnOnce() -> T,
            OP: FnMut(&mut T, Self::Item),
        {
            let mut state = init();
            Iterator::for_each(self, |item| op(&mut state, item));
        }
    }

    impl<I: Iterator> ParallelIterator for I {}

    /// Stand-in for `rayon::iter::IndexedParallelIterator`, implemented for
    /// every `std` iterator.
    pub trait IndexedParallelIterator: ParallelIterator {
        /// Rayon splitting hint. There is nothing to split sequentially.
        fn with_min_len(self, _min: usize) -> Self {
            self
        }

        /// Rayon splitting hint. There is nothing to split sequentially.
        fn with_max_len(self, _max: usize) -> Self {
            self
        }

        /// Index of the first item that satisfies `predicate`. Rayon may
        /// return any match; the first one is a valid answer.
        fn position_any<P>(mut self, predicate: P) -> Option<usize>
        where
            P: FnMut(Self::Item) -> bool,
        {
            Iterator::position(&mut self, predicate)
        }

        /// Index of the first item that satisfies `predicate`.
        fn position_first<P>(mut self, predicate: P) -> Option<usize>
        where
            P: FnMut(Self::Item) -> bool,
        {
            Iterator::position(&mut self, predicate)
        }

        /// Replaces the contents of `target` with the items, in order.
        fn collect_into_vec(self, target: &mut Vec<Self::Item>) {
            target.clear();
            target.extend(self);
        }
    }

    impl<I: Iterator> IndexedParallelIterator for I {}

    /// Stand-in for `rayon::Scope`, handed to the closure given to [`scope`].
    pub struct Scope<'scope> {
        // Invariant in `'scope`, as Rayon's `Scope` is.
        marker: PhantomData<fn(&'scope ()) -> &'scope ()>,
    }

    impl<'scope> Scope<'scope> {
        /// Runs `body` at once, on the calling thread, and returns when it has
        /// finished. Rayon may run it later and on another thread; tasks that
        /// wait for each other therefore need the `parallel` feature.
        pub fn spawn<BODY>(&self, body: BODY)
        where
            BODY: FnOnce(&Scope<'scope>) + 'scope,
        {
            body(self);
        }
    }

    /// Stand-in for `rayon::scope`: runs `op` on the calling thread.
    pub fn scope<'scope, OP, R>(op: OP) -> R
    where
        OP: FnOnce(&Scope<'scope>) -> R,
    {
        op(&Scope {
            marker: PhantomData,
        })
    }

    /// Stand-in for `rayon::join`: runs `oper_a`, then `oper_b`.
    pub fn join<A, B, RA, RB>(oper_a: A, oper_b: B) -> (RA, RB)
    where
        A: FnOnce() -> RA,
        B: FnOnce() -> RB,
    {
        let result_a = oper_a();
        let result_b = oper_b();
        (result_a, result_b)
    }
}

// The trait names Rayon's prelude provides, as sequential stand-ins.
#[cfg(not(feature = "parallel"))]
pub use sequential::{
    IndexedParallelIterator, IntoParallelIterator, IntoParallelRefIterator,
    IntoParallelRefMutIterator, ParallelBridge, ParallelIterator, ParallelSlice, ParallelSliceMut,
};

/// Helper function to create a parallel iterator from a range
#[allow(dead_code)]
pub fn par_range(start: usize, end: usize) -> impl ParallelIterator<Item = usize> {
    (start..end).into_par_iter()
}

/// Helper function for parallel chunks processing
#[cfg(feature = "parallel")]
#[allow(dead_code)]
pub fn par_chunks<T: Sync>(slice: &[T], chunksize: usize) -> rayon::slice::Chunks<'_, T> {
    slice.par_chunks(chunksize)
}

/// Sequential fallback for par_chunks
#[cfg(not(feature = "parallel"))]
#[allow(dead_code)]
pub fn par_chunks<T>(slice: &[T], chunksize: usize) -> std::slice::Chunks<'_, T> {
    slice.chunks(chunksize)
}

/// Helper function for parallel mutable chunks processing
#[cfg(feature = "parallel")]
#[allow(dead_code)]
pub fn par_chunks_mut<T: Send>(
    slice: &mut [T],
    chunk_size: usize,
) -> rayon::slice::ChunksMut<'_, T> {
    slice.par_chunks_mut(chunk_size)
}

/// Sequential fallback for par_chunks_mut
#[cfg(not(feature = "parallel"))]
#[allow(dead_code)]
pub fn par_chunks_mut<T>(slice: &mut [T], chunk_size: usize) -> std::slice::ChunksMut<'_, T> {
    slice.chunks_mut(chunk_size)
}

/// Simple parallel map function that returns Result type
#[cfg(feature = "parallel")]
#[allow(dead_code)]
pub fn parallel_map<T, U, F>(items: &[T], f: F) -> Vec<U>
where
    T: Sync,
    U: Send,
    F: Fn(&T) -> U + Sync + Send,
{
    use rayon::prelude::*;
    items.par_iter().map(f).collect()
}

/// Sequential fallback for parallel_map
#[cfg(not(feature = "parallel"))]
#[allow(dead_code)]
pub fn parallel_map<T, U, F>(items: &[T], f: F) -> Vec<U>
where
    F: Fn(&T) -> U,
{
    items.iter().map(f).collect()
}

/// Parallel map function that handles Results
#[cfg(feature = "parallel")]
#[allow(dead_code)]
pub fn parallel_map_result<T, U, E, F>(items: &[T], f: F) -> Result<Vec<U>, E>
where
    T: Sync,
    U: Send,
    E: Send,
    F: Fn(&T) -> Result<U, E> + Sync + Send,
{
    use rayon::prelude::*;
    items.par_iter().map(f).collect()
}

/// Sequential fallback for parallel_map_result
#[cfg(not(feature = "parallel"))]
#[allow(dead_code)]
pub fn parallel_map_result<T, U, E, F>(items: &[T], f: F) -> Result<Vec<U>, E>
where
    F: Fn(&T) -> Result<U, E>,
{
    items.iter().map(f).collect()
}

/// Check if parallel processing is available
#[allow(dead_code)]
pub fn is_parallel_enabled() -> bool {
    cfg!(feature = "parallel")
}

/// Get the number of threads that would be used for parallel operations
#[cfg(feature = "parallel")]
#[allow(dead_code)]
pub fn num_threads() -> usize {
    rayon::current_num_threads()
}

/// Sequential fallback returns 1
#[cfg(not(feature = "parallel"))]
#[allow(dead_code)]
pub fn num_threads() -> usize {
    1
}

/// Alias for rayon compatibility - returns the number of threads in the current pool
///
/// This is an alias for `num_threads()` that matches rayon's API exactly.
/// Useful for code migrating from rayon to scirs2_core.
#[cfg(feature = "parallel")]
#[allow(dead_code)]
pub fn current_num_threads() -> usize {
    rayon::current_num_threads()
}

/// Sequential fallback for current_num_threads
#[cfg(not(feature = "parallel"))]
#[allow(dead_code)]
pub fn current_num_threads() -> usize {
    1
}

/// Alias for num_threads() for compatibility
#[allow(dead_code)]
pub fn get_num_threads() -> usize {
    num_threads()
}

/// Set the number of threads for parallel operations
#[cfg(feature = "parallel")]
#[allow(dead_code)]
pub fn set_num_threads(numthreads: usize) {
    rayon::ThreadPoolBuilder::new()
        .num_threads(numthreads)
        .build_global()
        .expect("Failed to initialize thread pool");
}

/// Sequential fallback: there is no thread pool to size, so this does nothing
/// and [`num_threads`] stays 1.
#[cfg(not(feature = "parallel"))]
#[allow(dead_code)]
pub fn set_num_threads(_numthreads: usize) {}

/// Parallel-aware scope helper
#[cfg(feature = "parallel")]
pub use rayon::scope as par_scope;

/// Sequential fallback for par_scope
#[cfg(not(feature = "parallel"))]
pub use sequential::scope as par_scope;

/// Parallel join helper
#[cfg(feature = "parallel")]
pub use rayon::join as par_join;

/// Sequential fallback for par_join
#[cfg(not(feature = "parallel"))]
pub use sequential::join as par_join;

/// Applies `mapper` to `data` and returns the result.
///
/// Despite the name there is no splitting and no reduction: an arbitrary `D`
/// cannot be divided into chunks, so `mapper` receives `data` whole and
/// `reducer` is never called. It is accepted so that call sites read like a
/// map-reduce and can move to a chunked form unchanged. For a real chunked
/// map-reduce use [`parallel_map_reduce_indexed`], or [`parallel_map`] followed
/// by [`parallel_tree_reduce`].
///
/// # Arguments
///
/// * `data` - The data to process, passed to `mapper` whole
/// * `mapper` - Function that processes the data and returns a result
/// * `reducer` - Unused; see above
///
/// # Returns
///
/// `mapper(data)`
#[cfg(feature = "parallel")]
#[allow(dead_code)]
pub fn parallel_map_reduce<D, T, M, Red>(data: D, mapper: M, reducer: Red) -> T
where
    D: Send + Sync,
    T: Send + Clone,
    M: Fn(D) -> T + Sync + Send + Clone,
    Red: Fn(T, T) -> T + Sync + Send,
{
    mapper(data)
}

/// Sequential fallback for parallel_map_reduce
#[cfg(not(feature = "parallel"))]
#[allow(dead_code)]
pub fn parallel_map_reduce<D, T, M, Red>(data: D, mapper: M, reducer: Red) -> T
where
    T: Clone,
    M: Fn(D) -> T,
    Red: Fn(T, T) -> T,
{
    mapper(data)
}

/// Parallel map-collect operation on a collection
///
/// This function maps over a collection in parallel and collects the results.
///
/// # Arguments
///
/// * `items` - The items to process
/// * `mapper` - Function that processes each item
///
/// # Returns
///
/// Vector of mapped results
#[cfg(feature = "parallel")]
#[allow(dead_code)]
pub fn parallel_map_collect<I, T, U, M>(items: I, mapper: M) -> Vec<U>
where
    I: IntoParallelIterator<Item = T>,
    T: Send,
    U: Send,
    M: Fn(T) -> U + Sync + Send,
{
    use rayon::prelude::*;
    items.into_par_iter().map(mapper).collect()
}

/// Sequential fallback for parallel_map_collect
#[cfg(not(feature = "parallel"))]
#[allow(dead_code)]
pub fn parallel_map_collect<I, T, U, M>(items: I, mapper: M) -> Vec<U>
where
    I: IntoIterator<Item = T>,
    M: Fn(T) -> U,
{
    items.into_iter().map(mapper).collect()
}

/// Parallel map-reduce operation on indexed chunks
///
/// This function takes a range of indices, splits them into chunks of the specified size,
/// processes each chunk in parallel using the mapper function, and then reduces the results
/// using the reducer function.
///
/// # Arguments
///
/// * `range` - The range of indices to process (e.g., 0..n)
/// * `chunk_size` - Size of each chunk for parallel processing
/// * `mapper` - Function that processes a slice of indices and returns a result
/// * `reducer` - Function that combines two results into one
///
/// # Returns
///
/// The final reduced result
#[cfg(feature = "parallel")]
#[allow(dead_code)]
pub fn parallel_map_reduce_indexed<R, T, M, Red>(
    range: R,
    chunk_size: usize,
    mapper: M,
    reducer: Red,
) -> T
where
    R: Iterator<Item = usize> + Send,
    T: Send + Clone,
    M: Fn(&[usize]) -> T + Sync + Send,
    Red: Fn(T, T) -> T + Sync + Send,
{
    use rayon::prelude::*;

    let indices: Vec<usize> = range.collect();

    indices
        .chunks(chunk_size)
        .collect::<Vec<_>>()
        .into_par_iter()
        .map(&mapper)
        .reduce_with(reducer)
        .unwrap_or_else(|| mapper(&[]))
}

/// Sequential fallback for parallel_map_reduce_indexed
#[cfg(not(feature = "parallel"))]
#[allow(dead_code)]
pub fn parallel_map_reduce_indexed<R, T, M, Red>(
    range: R,
    chunk_size: usize,
    mapper: M,
    reducer: Red,
) -> T
where
    R: Iterator<Item = usize>,
    T: Clone,
    M: Fn(&[usize]) -> T,
    Red: Fn(T, T) -> T,
{
    let indices: Vec<usize> = range.collect();

    let mut results = Vec::new();
    for chunk in indices.chunks(chunk_size) {
        results.push(mapper(chunk));
    }

    results
        .into_iter()
        .reduce(reducer)
        .unwrap_or_else(|| mapper(&[]))
}

#[cfg(test)]
#[allow(clippy::items_after_test_module)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicUsize, Ordering as AtomicOrdering};

    #[test]
    fn test_par_range() {
        let result: Vec<usize> = par_range(0, 10).collect();
        assert_eq!(result, vec![0, 1, 2, 3, 4, 5, 6, 7, 8, 9]);
    }

    #[test]
    fn test_par_map() {
        let data = vec![1, 2, 3, 4, 5];
        let result: Vec<i32> = data.into_par_iter().map(|x| x * 2).collect();
        assert_eq!(result, vec![2, 4, 6, 8, 10]);
    }

    #[test]
    fn test_par_filter() {
        let data = vec![1, 2, 3, 4, 5, 6];
        let result: Vec<i32> = data.into_par_iter().filter(|x| x % 2 == 0).collect();
        assert_eq!(result, vec![2, 4, 6]);
    }

    #[test]
    fn test_par_try_for_each() {
        let data = vec![1, 2, 3, 4, 5];
        let result =
            data.into_par_iter()
                .try_for_each(|x| if x < 6 { Ok(()) } else { Err("Too large") });
        assert!(result.is_ok());
    }

    #[test]
    fn test_par_chunks() {
        let data = vec![1, 2, 3, 4, 5, 6, 7, 8];
        let chunks: Vec<Vec<i32>> = par_chunks(&data, 3).map(|chunk| chunk.to_vec()).collect();
        assert_eq!(chunks.len(), 3);
        assert_eq!(chunks[0], vec![1, 2, 3]);
        assert_eq!(chunks[1], vec![4, 5, 6]);
        assert_eq!(chunks[2], vec![7, 8]);
    }

    #[test]
    fn test_is_parallel_enabled() {
        let enabled = is_parallel_enabled();
        #[cfg(feature = "parallel")]
        assert!(enabled);
        #[cfg(not(feature = "parallel"))]
        assert!(!enabled);
    }

    #[test]
    fn test_num_threads() {
        let threads = num_threads();
        #[cfg(feature = "parallel")]
        assert!(threads > 0);
        #[cfg(not(feature = "parallel"))]
        assert_eq!(threads, 1);
    }

    /// The entry points, and the adapters Rayon and `std` share, give the same
    /// answers with and without the `parallel` feature.
    #[test]
    fn test_entry_points_agree_in_both_configurations() {
        let data: Vec<i64> = (1..=100).collect();

        let by_ref: i64 = data.par_iter().map(|x| x * 2).sum();
        assert_eq!(by_ref, 10_100);

        let mut doubled = data.clone();
        doubled.par_iter_mut().for_each(|x| *x *= 2);
        assert_eq!(doubled[99], 200);

        let picked: Vec<(usize, i64)> = data
            .par_iter()
            .copied()
            .enumerate()
            .filter(|(index, _)| index % 25 == 0)
            .collect();
        assert_eq!(picked, vec![(0, 1), (25, 26), (50, 51), (75, 76)]);

        let dot: i64 = data
            .par_iter()
            .zip(doubled.par_iter())
            .map(|(a, b)| a * b)
            .sum();
        assert_eq!(dot, 676_700);

        let chunk_sums: Vec<i64> = data
            .par_chunks(30)
            .map(|chunk| chunk.iter().sum())
            .collect();
        assert_eq!(chunk_sums, vec![465, 1365, 2265, 955]);

        let arithmetic_windows = data
            .par_windows(3)
            .filter(|w| w[0] + w[2] == 2 * w[1])
            .count();
        assert_eq!(arithmetic_windows, 98);

        let mut cells = vec![0_usize; 10];
        cells
            .par_chunks_mut(4)
            .enumerate()
            .for_each(|(index, chunk)| {
                for cell in chunk {
                    *cell = index;
                }
            });
        assert_eq!(cells, vec![0, 0, 0, 0, 1, 1, 1, 1, 2, 2]);

        let bridged: i64 = data.iter().par_bridge().copied().sum();
        assert_eq!(bridged, 5050);
    }

    #[test]
    fn test_par_sort_family() {
        let unsorted = vec![5, 3, 9, 1, 7, 3];
        let ascending = vec![1, 3, 3, 5, 7, 9];
        let descending = vec![9, 7, 5, 3, 3, 1];

        let mut values = unsorted.clone();
        values.par_sort();
        assert_eq!(values, ascending);

        let mut values = unsorted.clone();
        values.par_sort_unstable();
        assert_eq!(values, ascending);

        let mut values = unsorted.clone();
        values.par_sort_by(|a, b| b.cmp(a));
        assert_eq!(values, descending);

        let mut values = unsorted.clone();
        values.par_sort_unstable_by(|a, b| b.cmp(a));
        assert_eq!(values, descending);

        let mut values = unsorted.clone();
        values.par_sort_by_key(|x| std::cmp::Reverse(*x));
        assert_eq!(values, descending);

        let mut values = unsorted.clone();
        values.par_sort_unstable_by_key(|x| std::cmp::Reverse(*x));
        assert_eq!(values, descending);

        let mut values = unsorted;
        values.par_sort_by_cached_key(|x| std::cmp::Reverse(*x));
        assert_eq!(values, descending);
    }

    /// Rayon adapters that `std::iter::Iterator` does not have.
    #[test]
    fn test_rayon_only_adapters_agree_in_both_configurations() {
        let data: Vec<i64> = (1..=100).collect();

        assert_eq!(
            data.par_iter().copied().reduce_with(|a, b| a + b),
            Some(5050)
        );
        assert_eq!(
            Vec::<i64>::new().into_par_iter().reduce_with(|a, b| a + b),
            None
        );

        // One item matches each predicate below, or the first match is asked
        // for, so the answer does not depend on scheduling.
        assert_eq!(data.par_iter().find_any(|x| **x == 42), Some(&42));
        assert_eq!(data.par_iter().find_first(|x| **x > 90), Some(&91));
        assert_eq!(data.par_iter().position_any(|x| *x == 42), Some(41));
        assert_eq!(data.par_iter().position_first(|x| *x > 90), Some(90));

        let hinted: i64 = data
            .par_iter()
            .with_min_len(8)
            .with_max_len(32)
            .copied()
            .sum();
        assert_eq!(hinted, 5050);

        let mirrored: Vec<i64> = data.par_iter().flat_map_iter(|x| [*x, -*x]).collect();
        assert_eq!(mirrored.len(), 200);
        assert_eq!(&mirrored[..4], &[1, -1, 2, -2]);

        let nested = vec![vec![1, 2], vec![], vec![3]];
        let flat: Vec<i32> = nested.into_par_iter().flatten_iter().collect();
        assert_eq!(flat, vec![1, 2, 3]);

        let with_state: Vec<i64> = data
            .par_iter()
            .map_with(10_i64, |offset, x| *offset + *x)
            .collect();
        assert_eq!(with_state[0], 11);
        assert_eq!(with_state[99], 110);

        let with_init: Vec<i64> = data
            .par_iter()
            .map_init(|| 10_i64, |offset, x| *offset + *x)
            .collect();
        assert_eq!(with_init, with_state);

        let weighted = AtomicUsize::new(0);
        data.par_iter().for_each_with(3_usize, |weight, x| {
            weighted.fetch_add(*weight * (*x as usize), AtomicOrdering::Relaxed);
        });
        assert_eq!(weighted.load(AtomicOrdering::Relaxed), 15_150);

        let weighted = AtomicUsize::new(0);
        data.par_iter().for_each_init(
            || 2_usize,
            |weight, x| {
                weighted.fetch_add(*weight * (*x as usize), AtomicOrdering::Relaxed);
            },
        );
        assert_eq!(weighted.load(AtomicOrdering::Relaxed), 10_100);

        let mut target = vec![99_i64; 3];
        data.par_iter().copied().collect_into_vec(&mut target);
        assert_eq!(target, data);
    }

    #[test]
    fn test_par_join_and_par_scope() {
        let (left, right) = par_join(|| 6 * 7, || "done");
        assert_eq!((left, right), (42, "done"));

        let counter = AtomicUsize::new(0);
        par_scope(|s| {
            s.spawn(|_| {
                counter.fetch_add(1, AtomicOrdering::SeqCst);
            });
            s.spawn(|inner| {
                counter.fetch_add(10, AtomicOrdering::SeqCst);
                inner.spawn(|_| {
                    counter.fetch_add(100, AtomicOrdering::SeqCst);
                });
            });
        });
        assert_eq!(counter.load(AtomicOrdering::SeqCst), 111);
    }

    /// Every free function of the module, on data small enough to check by
    /// hand. The expected values are the same with and without `parallel`.
    #[test]
    fn test_free_functions_agree_in_both_configurations() {
        let data: Vec<i64> = (1..=10).collect();
        let plus_one: Vec<i64> = (2..=11).collect();

        assert_eq!(parallel_map(&data, |x| x + 1), plus_one);
        assert_eq!(parallel_map_collect(data.clone(), |x| x + 1), plus_one);
        assert_eq!(parallel_map_work_stealing(&data, |x| x + 1), plus_one);
        assert_eq!(parallel_map_numa_aware(&data, |x| x + 1), plus_one);

        let all_ok: Result<Vec<i64>, String> = parallel_map_result(&data, |x| Ok(*x + 1));
        assert_eq!(all_ok, Ok(plus_one));
        let one_bad: Result<Vec<i64>, String> = parallel_map_result(&data, |x| {
            if *x == 7 {
                Err(format!("bad {x}"))
            } else {
                Ok(*x)
            }
        });
        assert_eq!(one_bad, Err("bad 7".to_string()));

        assert_eq!(
            parallel_zip(&data, &data, |a, b| a * b),
            vec![1, 4, 9, 16, 25, 36, 49, 64, 81, 100]
        );
        assert_eq!(
            parallel_matrix_rows(&[&data[..5], &data[5..]], |row| row.iter().sum::<i64>()),
            vec![15, 40]
        );
        assert_eq!(
            parallel_scan(&data, 0, |acc, x| acc + x),
            vec![1, 3, 6, 10, 15, 21, 28, 36, 45, 55]
        );

        // A sum and a product: neither has `items[0]` as its identity, so a
        // reduction that seeds every split with the first item gets these wrong.
        assert_eq!(parallel_tree_reduce(&data, |a, b| a + b), Some(55));
        assert_eq!(parallel_tree_reduce(&data, |a, b| a * b), Some(3_628_800));
        let large: Vec<i64> = (1..=10_000).collect();
        assert_eq!(parallel_tree_reduce(&large, |a, b| a + b), Some(50_005_000));
        assert_eq!(parallel_tree_reduce(&[7_i64], |a, b| a + b), Some(7));
        assert_eq!(parallel_tree_reduce(&Vec::<i64>::new(), |a, b| a + b), None);

        let mut order = vec![3, 1, 2];
        parallel_sort(&mut order, |a, b| a.cmp(b));
        assert_eq!(order, vec![1, 2, 3]);

        let batches_reported = AtomicUsize::new(0);
        let batched = parallel_batch_process(
            &data,
            4,
            |chunk| chunk.iter().map(|x| x * 2).collect(),
            |_done, total| {
                assert_eq!(total, 3);
                batches_reported.fetch_add(1, AtomicOrdering::Relaxed);
            },
        );
        assert_eq!(batched, vec![2, 4, 6, 8, 10, 12, 14, 16, 18, 20]);
        assert_eq!(batches_reported.load(AtomicOrdering::Relaxed), 3);

        let chunked_sum = parallel_map_reduce_indexed(
            0..10,
            3,
            |indices| indices.iter().map(|&index| data[index]).sum::<i64>(),
            |a, b| a + b,
        );
        assert_eq!(chunked_sum, 55);

        assert_eq!(parallel_map_reduce(&data, |d| d.len(), |a, b| a + b), 10);

        assert_eq!(get_num_threads(), num_threads());
        assert_eq!(current_num_threads(), num_threads());
    }
}

/// Parallel scan (prefix sum) operation
///
/// Computes cumulative operation (like cumulative sum) in parallel.
/// Returns a vector where each element is the result of applying the operation
/// to all preceding elements including itself.
#[cfg(feature = "parallel")]
pub fn parallel_scan<T, F>(items: &[T], init: T, op: F) -> Vec<T>
where
    T: Clone + Send + Sync,
    F: Fn(&T, &T) -> T + Sync,
{
    use rayon::prelude::*;

    if items.is_empty() {
        return Vec::new();
    }

    let mut result = vec![init.clone(); items.len()];

    // Simple sequential approach for now - can be optimized with proper parallel scan
    result[0] = op(&init, &items[0]);
    for i in 1..items.len() {
        result[i] = op(&result[i - 1], &items[i]);
    }

    result
}

/// Sequential fallback for parallel_scan
#[cfg(not(feature = "parallel"))]
pub fn parallel_scan<T, F>(items: &[T], init: T, op: F) -> Vec<T>
where
    T: Clone,
    F: Fn(&T, &T) -> T,
{
    if items.is_empty() {
        return Vec::new();
    }

    let mut result = vec![init.clone(); items.len()];
    result[0] = op(&init, &items[0]);
    for i in 1..items.len() {
        result[i] = op(&result[i - 1], &items[i]);
    }

    result
}

/// Parallel matrix row operations
///
/// Applies an operation to each row of a matrix represented as a slice of slices.
/// Useful for BLAS-like operations on matrices.
#[cfg(feature = "parallel")]
pub fn parallel_matrix_rows<T, U, F>(matrix: &[&[T]], op: F) -> Vec<U>
where
    T: Sync,
    U: Send,
    F: Fn(&[T]) -> U + Sync,
{
    use rayon::prelude::*;
    matrix.par_iter().map(|row| op(row)).collect()
}

/// Sequential fallback for parallel_matrix_rows
#[cfg(not(feature = "parallel"))]
pub fn parallel_matrix_rows<T, U, F>(matrix: &[&[T]], op: F) -> Vec<U>
where
    F: Fn(&[T]) -> U,
{
    matrix.iter().map(|row| op(row)).collect()
}

/// Parallel zip operation for multiple arrays
///
/// Processes multiple arrays element-wise in parallel, similar to zip but
/// optimized for scientific computing workloads.
#[cfg(feature = "parallel")]
pub fn parallel_zip<T, U, V, F>(a: &[T], b: &[U], op: F) -> Vec<V>
where
    T: Sync,
    U: Sync,
    V: Send,
    F: Fn(&T, &U) -> V + Sync,
{
    use rayon::prelude::*;
    a.par_iter()
        .zip(b.par_iter())
        .map(|(x, y)| op(x, y))
        .collect()
}

/// Sequential fallback for parallel_zip
#[cfg(not(feature = "parallel"))]
pub fn parallel_zip<T, U, V, F>(a: &[T], b: &[U], op: F) -> Vec<V>
where
    F: Fn(&T, &U) -> V,
{
    a.iter().zip(b.iter()).map(|(x, y)| op(x, y)).collect()
}

/// Parallel sorting with custom comparison
///
/// Sorts a vector in parallel using a custom comparison function.
/// More efficient than sequential sort for large datasets.
#[cfg(feature = "parallel")]
pub fn parallel_sort<T, F>(items: &mut [T], compare: F)
where
    T: Send,
    F: Fn(&T, &T) -> std::cmp::Ordering + Sync,
{
    use rayon::slice::ParallelSliceMut;
    items.par_sort_by(compare);
}

/// Sequential fallback for parallel_sort
#[cfg(not(feature = "parallel"))]
pub fn parallel_sort<T, F>(items: &mut [T], compare: F)
where
    F: Fn(&T, &T) -> std::cmp::Ordering,
{
    items.sort_by(compare);
}

/// Work-stealing parallel map for unbalanced workloads
///
/// Uses work-stealing to balance load when work per item varies significantly.
/// Automatically adjusts chunk sizes based on work completion rates.
#[cfg(feature = "parallel")]
pub fn parallel_map_work_stealing<T, U, F>(items: &[T], op: F) -> Vec<U>
where
    T: Sync,
    U: Send,
    F: Fn(&T) -> U + Sync,
{
    use rayon::prelude::*;

    // Start with smaller chunks to enable better work stealing
    let chunk_size = std::cmp::max(1, items.len() / (num_threads() * 4));

    items
        .par_chunks(chunk_size)
        .flat_map(|chunk| chunk.par_iter().map(&op))
        .collect()
}

/// Sequential fallback for parallel_map_work_stealing
#[cfg(not(feature = "parallel"))]
pub fn parallel_map_work_stealing<T, U, F>(items: &[T], op: F) -> Vec<U>
where
    F: Fn(&T) -> U,
{
    items.iter().map(op).collect()
}

/// NUMA-aware parallel processing
///
/// Attempts to optimize parallel operations for NUMA (Non-Uniform Memory Access) systems
/// by keeping work close to where data resides in memory.
#[cfg(feature = "parallel")]
pub fn parallel_map_numa_aware<T, U, F>(items: &[T], op: F) -> Vec<U>
where
    T: Sync,
    U: Send,
    F: Fn(&T) -> U + Sync,
{
    use rayon::prelude::*;

    let num_cpus = num_threads();
    let chunk_size = std::cmp::max(1, items.len() / num_cpus);

    // Try to keep chunks aligned to cache lines and NUMA boundaries
    let aligned_chunk_size = ((chunk_size + 63) / 64) * 64; // Align to 64-element boundaries

    items
        .par_chunks(aligned_chunk_size)
        .flat_map(|chunk| chunk.par_iter().map(&op))
        .collect()
}

/// Sequential fallback for parallel_map_numa_aware
#[cfg(not(feature = "parallel"))]
pub fn parallel_map_numa_aware<T, U, F>(items: &[T], op: F) -> Vec<U>
where
    F: Fn(&T) -> U,
{
    items.iter().map(op).collect()
}

/// Parallel reduction with tree-based approach
///
/// Uses a binary tree reduction pattern for optimal performance on large datasets.
/// More efficient than linear reduction for associative operations.
///
/// `op` must be associative; it needs no identity element. Returns `None` for
/// an empty slice.
#[cfg(feature = "parallel")]
pub fn parallel_tree_reduce<T, F>(items: &[T], op: F) -> Option<T>
where
    T: Clone + Send + Sync,
    F: Fn(T, T) -> T + Sync,
{
    use rayon::prelude::*;

    // `reduce_with` is Rayon's tree reduction for an operation that has no
    // identity element to hand: `None` for an empty slice. (`reduce` seeds
    // every split with its identity, so passing `items[0]` there folds the
    // first item in once per split.)
    items.par_iter().cloned().reduce_with(&op)
}

/// Sequential fallback for parallel_tree_reduce
#[cfg(not(feature = "parallel"))]
pub fn parallel_tree_reduce<T, F>(items: &[T], op: F) -> Option<T>
where
    T: Clone,
    F: Fn(T, T) -> T,
{
    items.iter().cloned().reduce(op)
}

/// Parallel batch processing with progress tracking
///
/// Processes items in batches and provides progress information.
/// Useful for long-running operations where progress feedback is needed.
#[cfg(feature = "parallel")]
pub fn parallel_batch_process<T, U, F, P>(
    items: &[T],
    batch_size: usize,
    processor: F,
    progress_callback: P,
) -> Vec<U>
where
    T: Sync,
    U: Send,
    F: Fn(&[T]) -> Vec<U> + Sync,
    P: Fn(usize, usize) + Sync,
{
    use rayon::prelude::*;

    let total_batches = (items.len() + batch_size - 1) / batch_size;
    let results: Vec<Vec<U>> = items
        .par_chunks(batch_size)
        .enumerate()
        .map(|(batch_idx, chunk)| {
            let result = processor(chunk);
            progress_callback(batch_idx + 1, total_batches);
            result
        })
        .collect();

    results.into_iter().flatten().collect()
}

/// Sequential fallback for parallel_batch_process
#[cfg(not(feature = "parallel"))]
pub fn parallel_batch_process<T, U, F, P>(
    items: &[T],
    batch_size: usize,
    processor: F,
    progress_callback: P,
) -> Vec<U>
where
    F: Fn(&[T]) -> Vec<U>,
    P: Fn(usize, usize),
{
    let total_batches = (items.len() + batch_size - 1) / batch_size;
    let mut results = Vec::new();

    for (batch_idx, chunk) in items.chunks(batch_size).enumerate() {
        results.extend(processor(chunk));
        progress_callback(batch_idx + 1, total_batches);
    }

    results
}
