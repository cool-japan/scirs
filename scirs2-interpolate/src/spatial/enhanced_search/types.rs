//! Types of the enhanced nearest-neighbour searcher.
//!
//! The exact indexes ([`KdTreeIndex`], [`BallTreeIndex`], brute force) follow the contract of
//! [`search_common`](crate::spatial::search_common): distances are `sqrt(sum (p_i - q_i)^2)` bit
//! for bit, results are ordered by `(distance, index)` (smallest index first among equal
//! distances), a radius query includes the boundary, `k = 0` gives an empty list, `k > n` returns
//! every point, and NaN or infinite coordinates in the data or in a query are errors.  The
//! [`LSHIndex`] is approximate by design: it may miss neighbours, but the distances it reports are
//! exact, it never returns a point twice, and its answer does not depend on the run.

use crate::error::{InterpolateError, InterpolateResult};
use crate::spatial::balltree::BallTree;
use crate::spatial::kdtree::KdTree;
use crate::spatial::search_common::{
    check_finite_data, check_query, check_radius, sort_neighbours, KnnCollector, QueryStats,
};
use scirs2_core::ndarray::{Array2, ArrayView1, ArrayView2, Axis};
use scirs2_core::numeric::{Float, FromPrimitive};
use scirs2_core::parallel_ops::*;
use std::collections::{BTreeSet, HashMap};
use std::fmt::Debug;

/// One query's answer together with its search statistics.
type KnnAnswer<F> = (InterpolateResult<Vec<(usize, F)>>, SearchStats);

/// Adds the counters of one tree query to the cumulative statistics.
fn add_stats(stats: &mut SearchStats, q: &QueryStats) {
    stats.nodes_visited += q.nodes_visited;
    stats.distance_computations += q.distance_evaluations;
}

/// `sqrt(sum (row_i - query_i)^2)`, summed sequentially in coordinate order.
fn euclid_to_row<F: Float>(row: ArrayView1<F>, query: &[F]) -> F {
    let mut s = F::zero();
    for (&a, &b) in row.iter().zip(query.iter()) {
        let d = a - b;
        s = s + d * d;
    }
    s.sqrt()
}

/// Locality Sensitive Hashing index for approximate search.
///
/// Queries hash into the buckets of `num_tables` random-projection tables; the points of the
/// neighbouring buckets are the candidates, which are then ranked by their exact distance.  The
/// answer is approximate (true neighbours can be missing), but every reported distance is exact,
/// the candidates are processed in index order (so the result is reproducible), and results are
/// ordered by `(distance, index)`.
#[derive(Debug)]
pub struct LSHIndex<F: Float> {
    /// Hash tables
    hash_tables: Vec<HashMap<u64, Vec<usize>>>,
    /// Random projection matrices
    projections: Vec<Array2<F>>,
    /// Number of hash functions per table
    hash_functions_per_table: usize,
    /// Number of hash tables
    num_tables: usize,
    /// Hash bucket width
    bucket_width: F,
}

impl<F: Float + FromPrimitive> LSHIndex<F> {
    /// Builds the index.
    ///
    /// # Errors
    ///
    /// Empty or non-finite points, or an `approximation_factor` that is not positive and finite.
    pub fn new(points: &Array2<F>, config: &SearchConfig) -> InterpolateResult<Self> {
        if points.is_empty() {
            return Err(InterpolateError::invalid_input("Points array is empty"));
        }
        check_finite_data(points.iter().copied(), "Points array")?;
        if !(config.approximation_factor.is_finite() && config.approximation_factor > 0.0) {
            return Err(InterpolateError::invalid_input(
                "approximation_factor must be positive and finite",
            ));
        }
        let dimensions = points.ncols();
        let num_points = points.nrows();
        let num_tables = if num_points > 10000 { 20 } else { 10 };
        let hash_functions_per_table = if dimensions > 50 { 10 } else { 6 };
        let bucket_width = F::from_f64(config.approximation_factor * 0.5).ok_or_else(|| {
            InterpolateError::ComputationError(
                "Failed to convert bucket width to float type".to_string(),
            )
        })?;
        let mut hash_tables = Vec::with_capacity(num_tables);
        let mut projections = Vec::with_capacity(num_tables);
        let mut seed = 42u64;
        for _ in 0..num_tables {
            hash_tables.push(HashMap::new());
            let mut projection = Array2::zeros((hash_functions_per_table, dimensions));
            for i in 0..hash_functions_per_table {
                for j in 0..dimensions {
                    seed = seed.wrapping_mul(1103515245).wrapping_add(12345);
                    let random_val = (seed as f64) / (u64::MAX as f64) * 2.0 - 1.0;
                    projection[[i, j]] = F::from_f64(random_val).ok_or_else(|| {
                        InterpolateError::ComputationError(
                            "Failed to convert random value to float type".to_string(),
                        )
                    })?;
                }
            }
            projections.push(projection);
        }
        let mut index = Self {
            hash_tables,
            projections,
            hash_functions_per_table,
            num_tables,
            bucket_width,
        };
        for (point_idx, point) in points.axis_iter(Axis(0)).enumerate() {
            for table_idx in 0..num_tables {
                let hash_key = index.compute_hash(&point, table_idx)?;
                index.hash_tables[table_idx]
                    .entry(hash_key)
                    .or_default()
                    .push(point_idx);
            }
        }
        Ok(index)
    }

    /// Dimension of the indexed points.
    fn dimension(&self) -> usize {
        self.projections.first().map_or(0, |p| p.ncols())
    }

    /// Compute hash key for a point using a specific table's projection
    fn compute_hash(&self, point: &ArrayView1<F>, tableidx: usize) -> InterpolateResult<u64> {
        let projection = &self.projections[tableidx];
        let mut hash_key = 0u64;
        for hash_func_idx in 0..self.hash_functions_per_table {
            let projection_row = projection.row(hash_func_idx);
            let dot_product = point
                .iter()
                .zip(projection_row.iter())
                .map(|(&p, &proj)| p * proj)
                .fold(F::zero(), |acc, x| acc + x);
            // negative projections must land in buckets of their own, not all in bucket 0
            let bucket = (dot_product / self.bucket_width)
                .floor()
                .to_i64()
                .unwrap_or(0) as u64;
            hash_key ^= bucket.wrapping_shl(hash_func_idx as u32);
        }
        Ok(hash_key)
    }

    /// Candidate indices of a query: the neighbouring buckets of every table, in index order.
    fn candidates(
        &self,
        query: &ArrayView1<F>,
        offsets: std::ops::RangeInclusive<i64>,
        out: &mut BTreeSet<usize>,
    ) -> InterpolateResult<()> {
        for table_idx in 0..self.num_tables {
            let hash_key = self.compute_hash(query, table_idx)?;
            for offset in offsets.clone() {
                let neighbor_key = (hash_key as i64).wrapping_add(offset) as u64;
                if let Some(bucket_points) = self.hash_tables[table_idx].get(&neighbor_key) {
                    out.extend(bucket_points.iter().copied());
                }
            }
        }
        Ok(())
    }

    /// Approximate k nearest neighbours: `(index, distance)` ordered by `(distance, index)`, at
    /// most `k` of them (fewer when the buckets of the query hold fewer candidates).  `points`
    /// must be the array the index was built from.
    ///
    /// # Errors
    ///
    /// Wrong query dimension or a non-finite query coordinate.
    pub fn approximate_k_nearest_neighbors(
        &self,
        query: &ArrayView1<F>,
        k: usize,
        points: &Array2<F>,
        stats: &mut SearchStats,
    ) -> InterpolateResult<Vec<(usize, F)>> {
        let q = query.to_vec();
        check_query(&q, self.dimension(), "LSH index")?;
        if k == 0 {
            return Ok(Vec::new());
        }
        let mut candidates = BTreeSet::new();
        self.candidates(query, -1i64..=1i64, &mut candidates)?;
        if candidates.len() < k.saturating_mul(2) {
            self.candidates(query, -2i64..=2i64, &mut candidates)?;
        }
        let mut collector = KnnCollector::new(k);
        for &candidate_idx in &candidates {
            let d = euclid_to_row(points.row(candidate_idx), &q);
            stats.distance_computations += 1;
            collector.offer(d, candidate_idx);
        }
        Ok(collector.into_sorted())
    }

    /// Approximate radius search: the candidate points whose distance is `<= radius`, ordered by
    /// `(distance, index)`; points outside the buckets of the query are missed.
    ///
    /// # Errors
    ///
    /// Wrong query dimension, a non-finite query coordinate, a negative or NaN radius.
    pub fn approximate_radius_neighbors(
        &self,
        query: &ArrayView1<F>,
        radius: F,
        points: &Array2<F>,
        stats: &mut SearchStats,
    ) -> InterpolateResult<Vec<(usize, F)>> {
        let q = query.to_vec();
        check_query(&q, self.dimension(), "LSH index")?;
        check_radius(radius)?;
        let search_width = if radius.is_finite() {
            ((radius / self.bucket_width).ceil().to_i64().unwrap_or(3)).clamp(3, 1 << 20)
        } else {
            3
        };
        let mut candidates = BTreeSet::new();
        self.candidates(query, -search_width..=search_width, &mut candidates)?;
        let mut neighbors = Vec::new();
        for &candidate_idx in &candidates {
            let d = euclid_to_row(points.row(candidate_idx), &q);
            stats.distance_computations += 1;
            if d <= radius {
                neighbors.push((candidate_idx, d));
            }
        }
        sort_neighbours(&mut neighbors);
        Ok(neighbors)
    }
}

/// Helper struct for priority queues of neighbours: ordered by `(distance, index)`.
#[derive(Debug, Clone)]
pub struct Neighbor<F: Float> {
    pub(super) index: usize,
    pub(super) distance: OrderedFloat<F>,
}

/// Ball tree index (a thin adapter of [`BallTree`] that reports into [`SearchStats`]).
#[derive(Debug)]
pub struct BallTreeIndex<F: Float> {
    tree: BallTree<F>,
}

impl<F: Float + FromPrimitive> BallTreeIndex<F> {
    /// Build a new Ball tree from points.
    ///
    /// # Errors
    ///
    /// Empty or non-finite points.
    pub fn new(points: &Array2<F>) -> InterpolateResult<Self> {
        if points.is_empty() {
            return Err(InterpolateError::invalid_input("Points array is empty"));
        }
        Ok(Self {
            tree: BallTree::new(points.to_owned())?,
        })
    }

    /// Find the `k` nearest neighbours (exact; ordered by `(distance, index)`).
    pub fn k_nearest_neighbors(
        &self,
        query: &ArrayView1<F>,
        k: usize,
        stats: &mut SearchStats,
    ) -> InterpolateResult<Vec<(usize, F)>> {
        self.knn_slice(&query.to_vec(), k, stats)
    }

    fn knn_slice(
        &self,
        query: &[F],
        k: usize,
        stats: &mut SearchStats,
    ) -> InterpolateResult<Vec<(usize, F)>> {
        let (found, q) = self.tree.k_nearest_neighbors_with_stats(query, k)?;
        add_stats(stats, &q);
        Ok(found)
    }

    /// Find all neighbours within `radius` (boundary included; ordered by `(distance, index)`).
    pub fn radius_neighbors(
        &self,
        query: &ArrayView1<F>,
        radius: F,
        stats: &mut SearchStats,
    ) -> InterpolateResult<Vec<(usize, F)>> {
        self.radius_slice(&query.to_vec(), radius, stats)
    }

    fn radius_slice(
        &self,
        query: &[F],
        radius: F,
        stats: &mut SearchStats,
    ) -> InterpolateResult<Vec<(usize, F)>> {
        let (found, q) = self.tree.points_within_radius_with_stats(query, radius)?;
        add_stats(stats, &q);
        Ok(found)
    }
}

/// Enhanced nearest neighbor searcher with multiple algorithms.
///
/// `BruteForce`, `KdTree`, `BallTree` (and `Adaptive`, which resolves to one of them) are exact;
/// `LSH` is approximate.  With `cache_results` the answer of a repeated query (the same
/// coordinates bit for bit, the same `k` or radius) is served from a cache.
#[derive(Debug)]
pub struct EnhancedNearestNeighborSearcher<F: Float + FromPrimitive + Debug + Send + Sync> {
    /// Training data points
    points: Array2<F>,
    /// Spatial index type currently in use
    index_type: IndexType,
    /// Search configuration
    config: SearchConfig,
    /// KD-tree index (if applicable)
    kdtree: Option<KdTreeIndex<F>>,
    /// Ball tree index (if applicable)
    balltree: Option<BallTreeIndex<F>>,
    /// LSH index for approximate search (if applicable)
    lsh_index: Option<LSHIndex<F>>,
    /// Query cache for repeated searches
    query_cache: HashMap<QueryKey, Vec<(usize, F)>>,
    /// Performance statistics
    stats: SearchStats,
}

impl<F> EnhancedNearestNeighborSearcher<F>
where
    F: Float + FromPrimitive + Debug + Send + Sync + 'static,
{
    /// Create a new enhanced nearest neighbor searcher
    ///
    /// # Arguments
    ///
    /// * `points` - Training data points with shape (n_points, n_dims)
    /// * `index_type` - Type of spatial index to use
    /// * `config` - Search configuration
    ///
    /// # Errors
    ///
    /// No points, or a non-finite coordinate.
    ///
    /// # Examples
    ///
    /// ```rust
    /// use scirs2_core::ndarray::Array2;
    /// use scirs2_interpolate::spatial::enhanced_search::{
    ///     EnhancedNearestNeighborSearcher, IndexType, SearchConfig
    /// };
    ///
    /// let points = Array2::from_shape_vec((5, 2), vec![
    ///     0.0, 0.0,
    ///     1.0, 0.0,
    ///     0.0, 1.0,
    ///     1.0, 1.0,
    ///     0.5, 0.5,
    /// ]).expect("Operation failed");
    ///
    /// let config = SearchConfig::default();
    /// let searcher = EnhancedNearestNeighborSearcher::new(
    ///     points, IndexType::Adaptive, config
    /// ).expect("Operation failed");
    /// ```
    pub fn new(
        points: Array2<F>,
        index_type: IndexType,
        config: SearchConfig,
    ) -> InterpolateResult<Self> {
        let n_points = points.nrows();
        let n_dims = points.ncols();
        if n_points == 0 {
            return Err(InterpolateError::invalid_input(
                "Cannot create searcher with zero points".to_string(),
            ));
        }
        if n_dims == 0 {
            return Err(InterpolateError::invalid_input(
                "Points must have at least one coordinate".to_string(),
            ));
        }
        check_finite_data(points.iter().copied(), "Points array")?;
        let actual_index_type = match index_type {
            IndexType::Adaptive => Self::choose_index_type(n_points, n_dims, &config),
            other => other,
        };
        let mut searcher = Self {
            points,
            index_type: actual_index_type.clone(),
            config,
            kdtree: None,
            balltree: None,
            lsh_index: None,
            query_cache: HashMap::new(),
            stats: SearchStats::default(),
        };
        searcher.build_index(actual_index_type)?;
        Ok(searcher)
    }

    /// Choose the best index type based on data characteristics
    fn choose_index_type(n_points: usize, n_dims: usize, config: &SearchConfig) -> IndexType {
        if config.approximation_factor > 1.0 && n_points > 10000 {
            IndexType::LSH
        } else if n_dims <= 10 && n_points > 100 {
            IndexType::KdTree
        } else if n_dims <= 50 && n_points > 50 {
            IndexType::BallTree
        } else {
            IndexType::BruteForce
        }
    }

    /// Build the spatial index
    fn build_index(&mut self, indextype: IndexType) -> InterpolateResult<()> {
        match indextype {
            IndexType::KdTree => {
                self.kdtree = Some(KdTreeIndex::new(&self.points)?);
            }
            IndexType::BallTree => {
                self.balltree = Some(BallTreeIndex::new(&self.points)?);
            }
            IndexType::LSH => {
                self.lsh_index = Some(LSHIndex::new(&self.points, &self.config)?);
            }
            IndexType::BruteForce | IndexType::Adaptive => {}
        }
        Ok(())
    }

    /// k nearest neighbours of a query without touching the cache or the searcher's statistics
    /// (shared by the single and the parallel batch path).
    fn knn_readonly(
        &self,
        query: &[F],
        k: usize,
        stats: &mut SearchStats,
    ) -> InterpolateResult<Vec<(usize, F)>> {
        check_query(query, self.points.ncols(), "searcher")?;
        match (
            &self.index_type,
            &self.kdtree,
            &self.balltree,
            &self.lsh_index,
        ) {
            (IndexType::KdTree, Some(kd), _, _) => kd.knn_slice(query, k, stats),
            (IndexType::BallTree, _, Some(ball), _) => ball.knn_slice(query, k, stats),
            (IndexType::LSH, _, _, Some(lsh)) => lsh.approximate_k_nearest_neighbors(
                &ArrayView1::from(query),
                k,
                &self.points,
                stats,
            ),
            _ => Ok(self.brute_force_knn(query, k, stats)),
        }
    }

    /// Radius search of a query without touching the cache or the searcher's statistics.
    fn radius_readonly(
        &self,
        query: &[F],
        radius: F,
        stats: &mut SearchStats,
    ) -> InterpolateResult<Vec<(usize, F)>> {
        check_query(query, self.points.ncols(), "searcher")?;
        check_radius(radius)?;
        match (
            &self.index_type,
            &self.kdtree,
            &self.balltree,
            &self.lsh_index,
        ) {
            (IndexType::KdTree, Some(kd), _, _) => kd.radius_slice(query, radius, stats),
            (IndexType::BallTree, _, Some(ball), _) => ball.radius_slice(query, radius, stats),
            (IndexType::LSH, _, _, Some(lsh)) => lsh.approximate_radius_neighbors(
                &ArrayView1::from(query),
                radius,
                &self.points,
                stats,
            ),
            _ => Ok(self.brute_force_radius(query, radius, stats)),
        }
    }

    fn merge_stats(&mut self, local: &SearchStats) {
        self.stats.distance_computations += local.distance_computations;
        self.stats.nodes_visited += local.nodes_visited;
    }

    /// Find k nearest neighbors for a query point
    ///
    /// # Arguments
    ///
    /// * `query` - Query point coordinates
    /// * `k` - Number of nearest neighbors to find
    ///
    /// # Returns
    ///
    /// Vector of (point_index, distance) pairs sorted by `(distance, index)`; at most
    /// `min(k, n)` of them (fewer only for the approximate `LSH` index).
    ///
    /// # Errors
    ///
    /// Wrong query dimension or a non-finite query coordinate.
    ///
    /// # Examples
    ///
    /// ```rust
    /// use scirs2_core::ndarray::{Array1, Array2};
    /// use scirs2_interpolate::spatial::enhanced_search::{
    ///     EnhancedNearestNeighborSearcher, IndexType, SearchConfig
    /// };
    ///
    /// let points = Array2::from_shape_vec((4, 2), vec![
    ///     0.0, 0.0,
    ///     1.0, 0.0,
    ///     0.0, 1.0,
    ///     1.0, 1.0,
    /// ]).expect("Operation failed");
    ///
    /// let mut searcher = EnhancedNearestNeighborSearcher::new(
    ///     points, IndexType::BruteForce, SearchConfig::default()
    /// ).expect("Operation failed");
    ///
    /// let query = Array1::from_vec(vec![0.5, 0.5]);
    /// let neighbors = searcher.k_nearest_neighbors(&query.view(), 2).expect("Operation failed");
    ///
    /// assert_eq!(neighbors.len(), 2);
    /// // all four corners are equally far away: the smallest indices win
    /// assert_eq!(neighbors[0].0, 0);
    /// assert_eq!(neighbors[1].0, 1);
    /// ```
    pub fn k_nearest_neighbors(
        &mut self,
        query: &ArrayView1<F>,
        k: usize,
    ) -> InterpolateResult<Vec<(usize, F)>> {
        let q = query.to_vec();
        check_query(&q, self.points.ncols(), "searcher")?;
        self.stats.total_queries += 1;
        let cache_key = QueryKey::from_coords(&q, k, None);
        if self.config.cache_results {
            if let Some(cached_result) = self.query_cache.get(&cache_key) {
                self.stats.cache_hits += 1;
                return Ok(cached_result.clone());
            }
        }
        let mut local = SearchStats::default();
        let result = self.knn_readonly(&q, k, &mut local)?;
        self.merge_stats(&local);
        if self.config.cache_results {
            self.query_cache.insert(cache_key, result.clone());
        }
        Ok(result)
    }

    /// Find all neighbors within a given radius
    ///
    /// # Arguments
    ///
    /// * `query` - Query point coordinates
    /// * `radius` - Search radius (`>= 0`; the boundary is included)
    ///
    /// # Returns
    ///
    /// Vector of (point_index, distance) pairs within the radius, ordered by
    /// `(distance, index)`
    ///
    /// # Errors
    ///
    /// Wrong query dimension, a non-finite query coordinate, a negative or NaN radius.
    pub fn radius_neighbors(
        &mut self,
        query: &ArrayView1<F>,
        radius: F,
    ) -> InterpolateResult<Vec<(usize, F)>> {
        let q = query.to_vec();
        check_query(&q, self.points.ncols(), "searcher")?;
        check_radius(radius)?;
        self.stats.total_queries += 1;
        let cache_key = QueryKey::from_coords(&q, 0, Some(radius));
        if self.config.cache_results {
            if let Some(cached_result) = self.query_cache.get(&cache_key) {
                self.stats.cache_hits += 1;
                return Ok(cached_result.clone());
            }
        }
        let mut local = SearchStats::default();
        let result = self.radius_readonly(&q, radius, &mut local)?;
        self.merge_stats(&local);
        if self.config.cache_results {
            self.query_cache.insert(cache_key, result.clone());
        }
        Ok(result)
    }

    /// Perform k-nearest neighbor search on multiple query points
    ///
    /// With `parallel_search` and at least 10 queries the queries run in parallel on the global
    /// thread pool (`num_threads` is not honoured); the parallel path uses the index but not the
    /// query cache.  Otherwise the queries run one after the other through
    /// [`k_nearest_neighbors`](Self::k_nearest_neighbors).
    ///
    /// # Arguments
    ///
    /// * `queries` - Query points with shape (n_queries, n_dims)
    /// * `k` - Number of nearest neighbors per query
    ///
    /// # Returns
    ///
    /// Vector of neighbor results for each query point
    pub fn batch_k_nearest_neighbors(
        &mut self,
        queries: &ArrayView2<F>,
        k: usize,
    ) -> InterpolateResult<Vec<Vec<(usize, F)>>> {
        let n_queries = queries.nrows();
        if queries.ncols() != self.points.ncols() {
            return Err(InterpolateError::DimensionMismatch(format!(
                "Query dimension {} doesn't match searcher dimension {}",
                queries.ncols(),
                self.points.ncols()
            )));
        }
        if !self.config.parallel_search || n_queries < 10 {
            let mut results = Vec::with_capacity(n_queries);
            for i in 0..n_queries {
                let query = queries.row(i);
                results.push(self.k_nearest_neighbors(&query, k)?);
            }
            Ok(results)
        } else {
            let (results, local) = self.parallel_batch_knn(queries, k)?;
            self.stats.total_queries += n_queries;
            self.merge_stats(&local);
            Ok(results)
        }
    }

    /// Parallel implementation of batch k-nearest neighbor search
    // the return type mirrors the public batch API verbatim
    #[allow(clippy::type_complexity)]
    fn parallel_batch_knn(
        &self,
        queries: &ArrayView2<F>,
        k: usize,
    ) -> InterpolateResult<(Vec<Vec<(usize, F)>>, SearchStats)> {
        let rows: Vec<Vec<F>> = queries.axis_iter(Axis(0)).map(|r| r.to_vec()).collect();
        let answers: Vec<KnnAnswer<F>> = (0..rows.len())
            .into_par_iter()
            .map(|i| {
                let mut local = SearchStats::default();
                let r = self.knn_readonly(&rows[i], k, &mut local);
                (r, local)
            })
            .collect();
        let mut results = Vec::with_capacity(answers.len());
        let mut total = SearchStats::default();
        for (r, local) in answers {
            results.push(r?);
            total.distance_computations += local.distance_computations;
            total.nodes_visited += local.nodes_visited;
        }
        Ok((results, total))
    }

    /// Brute force k-nearest neighbor search
    fn brute_force_knn(&self, query: &[F], k: usize, stats: &mut SearchStats) -> Vec<(usize, F)> {
        let mut collector = KnnCollector::new(k);
        for (idx, point) in self.points.axis_iter(Axis(0)).enumerate() {
            let d = euclid_to_row(point, query);
            stats.distance_computations += 1;
            collector.offer(d, idx);
        }
        collector.into_sorted()
    }

    /// Brute force radius neighbor search
    fn brute_force_radius(
        &self,
        query: &[F],
        radius: F,
        stats: &mut SearchStats,
    ) -> Vec<(usize, F)> {
        let mut neighbors = Vec::new();
        for (idx, point) in self.points.axis_iter(Axis(0)).enumerate() {
            let d = euclid_to_row(point, query);
            stats.distance_computations += 1;
            if d <= radius {
                neighbors.push((idx, d));
            }
        }
        sort_neighbours(&mut neighbors);
        neighbors
    }

    /// Get performance statistics
    pub fn stats(&self) -> &SearchStats {
        &self.stats
    }

    /// Clear the query cache
    pub fn clear_cache(&mut self) {
        self.query_cache.clear();
    }

    /// Get cache hit ratio
    pub fn cache_hit_ratio(&self) -> f64 {
        if self.stats.total_queries == 0 {
            0.0
        } else {
            self.stats.cache_hits as f64 / self.stats.total_queries as f64
        }
    }

    /// Record the wall-clock time the *caller* measured for `n_queries` queries.
    ///
    /// The searcher itself never reads a clock (`std::time::Instant::now()` aborts the program
    /// on `wasm32-unknown-unknown`), so the timing statistics of [`SearchStats`] stay `None`
    /// until a caller that has a clock hands over a duration it measured around its own query
    /// calls.  Search results never depend on this value.  Durations add up over calls; the
    /// microseconds are truncated per call.
    pub fn record_query_time(&mut self, elapsed: std::time::Duration, n_queries: usize) {
        let micros = u64::try_from(elapsed.as_micros()).unwrap_or(u64::MAX);
        let total = self.stats.total_query_time_us.unwrap_or(0);
        self.stats.total_query_time_us = Some(total.saturating_add(micros));
        self.stats.timed_queries += n_queries;
    }

    /// Average query time in microseconds over the queries whose time was handed to
    /// [`record_query_time`](Self::record_query_time); `None` if no time was recorded.
    pub fn average_query_time_us(&self) -> Option<f64> {
        match self.stats.total_query_time_us {
            Some(total) if self.stats.timed_queries > 0 => {
                Some(total as f64 / self.stats.timed_queries as f64)
            }
            _ => None,
        }
    }
}

/// Performance statistics for search operations
#[derive(Debug, Clone, Default)]
pub struct SearchStats {
    /// Total number of queries processed
    pub total_queries: usize,
    /// Total query time in microseconds as measured by the caller and handed over with
    /// [`EnhancedNearestNeighborSearcher::record_query_time`]; `None` until then (the searcher
    /// reads no clock itself)
    pub total_query_time_us: Option<u64>,
    /// Number of queries covered by `total_query_time_us`
    pub timed_queries: usize,
    /// Number of cache hits
    pub cache_hits: usize,
    /// Number of distance computations
    pub distance_computations: usize,
    /// Number of nodes visited (for tree-based methods)
    pub nodes_visited: usize,
}

/// KD-tree index (a thin adapter of [`KdTree`] that reports into [`SearchStats`]).
#[derive(Debug)]
pub struct KdTreeIndex<F: Float> {
    tree: KdTree<F>,
}

impl<F: Float + FromPrimitive> KdTreeIndex<F> {
    /// Build a new KD-tree from points.
    ///
    /// # Errors
    ///
    /// Empty or non-finite points.
    pub fn new(points: &Array2<F>) -> InterpolateResult<Self> {
        if points.is_empty() {
            return Err(InterpolateError::invalid_input("Points array is empty"));
        }
        Ok(Self {
            tree: KdTree::new(points.view())?,
        })
    }

    /// Find the `k` nearest neighbours (exact; ordered by `(distance, index)`).
    pub fn k_nearest_neighbors(
        &self,
        query: &ArrayView1<F>,
        k: usize,
        stats: &mut SearchStats,
    ) -> InterpolateResult<Vec<(usize, F)>> {
        self.knn_slice(&query.to_vec(), k, stats)
    }

    fn knn_slice(
        &self,
        query: &[F],
        k: usize,
        stats: &mut SearchStats,
    ) -> InterpolateResult<Vec<(usize, F)>> {
        let (found, q) = self.tree.k_nearest_neighbors_with_stats(query, k)?;
        add_stats(stats, &q);
        Ok(found)
    }

    /// Find all neighbours within `radius` (boundary included; ordered by `(distance, index)`).
    pub fn radius_neighbors(
        &self,
        query: &ArrayView1<F>,
        radius: F,
        stats: &mut SearchStats,
    ) -> InterpolateResult<Vec<(usize, F)>> {
        self.radius_slice(&query.to_vec(), radius, stats)
    }

    fn radius_slice(
        &self,
        query: &[F],
        radius: F,
        stats: &mut SearchStats,
    ) -> InterpolateResult<Vec<(usize, F)>> {
        let (found, q) = self.tree.points_within_radius_with_stats(query, radius)?;
        add_stats(stats, &q);
        Ok(found)
    }
}

/// Wrapper for floating point values to make them orderable
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct OrderedFloat<F: Float>(pub(super) F);

/// Configuration for enhanced nearest neighbor search
#[derive(Debug, Clone)]
pub struct SearchConfig {
    /// Maximum number of neighbors to search for
    pub max_neighbors: usize,
    /// Search radius (for radius-based searches)
    pub radius: Option<f64>,
    /// Approximation factor (1.0 = exact, >1.0 = approximate)
    pub approximation_factor: f64,
    /// Enable parallel search for large query sets
    pub parallel_search: bool,
    /// IGNORED: the number of threads is not honoured, the global thread pool is always used
    pub num_threads: Option<usize>,
    /// Use adaptive indexing for dynamic data
    pub adaptive_indexing: bool,
    /// Cache search results for repeated queries (keyed by the exact query coordinates)
    pub cache_results: bool,
}

/// Types of spatial indices available
#[derive(Debug, Clone, PartialEq)]
pub enum IndexType {
    /// Brute force search (O(n) per query)
    BruteForce,
    /// KD-tree (efficient for low dimensions)
    KdTree,
    /// Ball tree (efficient for high dimensions)
    BallTree,
    /// Locality Sensitive Hashing (approximate)
    LSH,
    /// Adaptive hybrid approach
    Adaptive,
}

/// Query key for caching: the exact bit patterns of the query coordinates (so two different
/// queries never share an entry), the number of neighbours and the exact radius.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
struct QueryKey {
    /// Bit patterns of the coordinates
    coords: Vec<u64>,
    /// Number of neighbors requested
    k: usize,
    /// Bit pattern of the radius (if applicable)
    radius: Option<u64>,
}

impl QueryKey {
    /// Create a new query key from coordinates
    fn from_coords<F: Float>(coords: &[F], k: usize, radius: Option<F>) -> Self {
        // `+ 0.0` turns -0.0 into 0.0: both give identical distances
        let bits = |x: &F| (x.to_f64().unwrap_or(f64::NAN) + 0.0).to_bits();
        Self {
            coords: coords.iter().map(bits).collect(),
            k,
            radius: radius.as_ref().map(bits),
        }
    }
}
