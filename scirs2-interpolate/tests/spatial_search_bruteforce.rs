//! Exactness tests for every spatial search structure of `scirs2-interpolate`
//! (`spatial::{KdTree, BallTree, optimized_search, simd_enhancements, enhanced_search}` and
//! `gpu_kdtree`, CPU paths) against a brute-force scan written in this file.
//!
//! Contract that is tested (see the module documentation of `scirs2_interpolate::spatial`):
//!
//! * the distance of a point `p` to a query `q` is `sqrt(sum_i (p_i - q_i)^2)`, summed
//!   sequentially in coordinate order starting from `0.0` (the structures that report squared
//!   distances report the sum before the `sqrt`);
//! * results are ordered by `(reported distance, index)`: among points at the same reported
//!   distance the one with the smallest index comes first, and when the k-th place is shared the
//!   smallest indices are kept;
//! * a radius query returns exactly the points whose reported distance is `<= r` (the boundary
//!   is included, as in `scipy.spatial.cKDTree.query_ball_point`);
//! * distances are compared bit for bit, index lists for equality.
//!
//! The data sets are deterministic: Halton points in 1 to 8 dimensions (1, 2, 3, 17, 64, 1000 and
//! 5000 points), integer lattices with many exact ties, duplicated points, clustered and
//! collinear sets.  Queries sit at data points, near them, far outside the bounding box and at
//! exact ties.  Every test prints a table with the number of checks and of wrong answers per
//! structure and query type, then asserts that nothing was wrong.

use scirs2_core::ndarray::{Array2, ArrayView1, ArrayView2, ShapeBuilder};
use scirs2_interpolate::gpu_kdtree::{knn_auto_dispatch, GpuKdTree, KdTreeConfig};
use scirs2_interpolate::spatial::enhanced_search::{
    BallTreeIndex, EnhancedNearestNeighborSearcher, IndexType, KdTreeIndex, LSHIndex, SearchConfig,
    SearchStats,
};
use scirs2_interpolate::spatial::optimized_search::{
    CacheFriendlyKNN, OptimizedSpatialSearch, SimdDistanceOps,
};
use scirs2_interpolate::spatial::{BallTree, KdTree};
use std::cell::RefCell;
use std::panic::{catch_unwind, AssertUnwindSafe};

mod spatial_search_common;
use spatial_search_common::*;

// ---- structure builders ---------------------------------------------------------------------

fn kd_adapter<'a>(tree: &'a KdTree<f64>, leaf: usize) -> Adapter<'a> {
    Adapter {
        structure: "KdTree".to_string(),
        mode: Mode::Euclid,
        queries: vec![
            Query::Knn {
                name: "nearest_neighbor",
                fixed_k: Some(1),
                f: Box::new(move |q, _| {
                    let (i, d) = tree.nearest_neighbor(q).map_err(|e| format!("{e}"))?;
                    Ok(vec![(i, d)])
                }),
            },
            Query::Knn {
                name: "k_nearest_neighbors",
                fixed_k: None,
                f: Box::new(move |q, k| to_res(tree.k_nearest_neighbors(q, k))),
            },
            Query::Knn {
                name: "k_nearest_neighbors_optimized(None)",
                fixed_k: None,
                f: Box::new(move |q, k| to_res(tree.k_nearest_neighbors_optimized(q, k, None))),
            },
            Query::KnnMax {
                name: "k_nearest_neighbors_optimized(max)",
                f: Box::new(move |q, k, r| {
                    to_res(tree.k_nearest_neighbors_optimized(q, k, Some(r)))
                }),
            },
            Query::Knn {
                name: "query_nearest",
                fixed_k: None,
                f: Box::new(move |q, k| {
                    let view = ArrayView1::from(q);
                    let idx = tree.query_nearest(&view, k).map_err(|e| format!("{e}"))?;
                    // distances are not returned: recompute them with the documented formula
                    Ok(idx
                        .iter()
                        .map(|&i| {
                            (
                                i,
                                dist_sq(tree.points().row(i).to_vec().as_slice(), q).sqrt(),
                            )
                        })
                        .collect())
                }),
            },
            Query::Radius {
                name: "points_within_radius",
                f: Box::new(move |q, r| to_res(tree.points_within_radius(q, r))),
            },
            Query::Radius {
                name: "radius_neighbors",
                f: Box::new(move |q, r| to_res(tree.radius_neighbors(q, r))),
            },
            Query::Radius {
                name: "radius_neighbors_view",
                f: Box::new(move |q, r| {
                    to_res(tree.radius_neighbors_view(&ArrayView1::from(q), r))
                }),
            },
        ],
    }
    .with_leaf(leaf)
}

impl<'a> Adapter<'a> {
    fn with_leaf(self, _leaf: usize) -> Self {
        self
    }
}

fn ball_adapter<'a>(tree: &'a BallTree<f64>) -> Adapter<'a> {
    Adapter {
        structure: "BallTree".to_string(),
        mode: Mode::Euclid,
        queries: vec![
            Query::Knn {
                name: "nearest_neighbor",
                fixed_k: Some(1),
                f: Box::new(move |q, _| {
                    let (i, d) = tree.nearest_neighbor(q).map_err(|e| format!("{e}"))?;
                    Ok(vec![(i, d)])
                }),
            },
            Query::Knn {
                name: "k_nearest_neighbors",
                fixed_k: None,
                f: Box::new(move |q, k| to_res(tree.k_nearest_neighbors(q, k))),
            },
            Query::Knn {
                name: "k_nearest_neighbors_optimized(None)",
                fixed_k: None,
                f: Box::new(move |q, k| to_res(tree.k_nearest_neighbors_optimized(q, k, None))),
            },
            Query::KnnMax {
                name: "k_nearest_neighbors_optimized(max)",
                f: Box::new(move |q, k, r| {
                    to_res(tree.k_nearest_neighbors_optimized(q, k, Some(r)))
                }),
            },
            Query::Knn {
                name: "approximate_k_nearest_neighbors(all)",
                fixed_k: None,
                // max_checks >= n must be exact
                f: Box::new(move |q, k| {
                    to_res(tree.approximate_k_nearest_neighbors(q, k, tree.len() + 1))
                }),
            },
            Query::Radius {
                name: "points_within_radius",
                f: Box::new(move |q, r| to_res(tree.points_within_radius(q, r))),
            },
            Query::Radius {
                name: "radius_neighbors",
                f: Box::new(move |q, r| to_res(tree.radius_neighbors(q, r))),
            },
            Query::Radius {
                name: "radius_neighbors_view",
                f: Box::new(move |q, r| {
                    to_res(tree.radius_neighbors_view(&ArrayView1::from(q), r))
                }),
            },
        ],
    }
}

/// `OptimizedSpatialSearch` methods of a tree.
fn optimized_adapter<'a, T>(structure: &str, tree: &'a T, dim: usize) -> Adapter<'a>
where
    T: OptimizedSpatialSearch<f64>,
{
    Adapter {
        structure: structure.to_string(),
        mode: Mode::Euclid,
        queries: vec![
            Query::Knn {
                name: "adaptive_k_nearest_neighbors",
                fixed_k: None,
                f: Box::new(move |q, k| to_res(tree.adaptive_k_nearest_neighbors(q, k))),
            },
            Query::Batch {
                name: "batch_k_nearest_neighbors",
                f: Box::new(move |qs, k| {
                    let arr = rows_to_array(qs, dim);
                    tree.batch_k_nearest_neighbors(&arr.view(), k)
                        .map_err(|e| format!("{e}"))
                }),
            },
            Query::Batch {
                name: "parallel_k_nearest_neighbors",
                f: Box::new(move |qs, k| {
                    let arr = rows_to_array(qs, dim);
                    tree.parallel_k_nearest_neighbors(&arr.view(), k, Some(3))
                        .map_err(|e| format!("{e}"))
                }),
            },
            Query::MultiRadius {
                name: "multi_radius_search",
                f: Box::new(move |q, radii| {
                    tree.multi_radius_search(q, radii)
                        .map_err(|e| format!("{e}"))
                }),
            },
        ],
    }
}

fn gpu_adapter<'a>(tree: &'a GpuKdTree) -> Adapter<'a> {
    let to_neighbours = |r: scirs2_interpolate::gpu_kdtree::KdQueryResult| -> Neighbours {
        r.indices.into_iter().zip(r.distances_sq).collect()
    };
    Adapter {
        structure: "GpuKdTree".to_string(),
        mode: Mode::Squared,
        queries: vec![
            Query::Knn {
                name: "knn",
                fixed_k: None,
                f: Box::new(move |q, k| {
                    tree.knn(q, k)
                        .map(to_neighbours)
                        .map_err(|e| format!("{e}"))
                }),
            },
            Query::Batch {
                name: "knn_batch",
                f: Box::new(move |qs, k| {
                    Ok(tree
                        .knn_batch(qs, k)
                        .map_err(|e| format!("{e}"))?
                        .into_iter()
                        .map(to_neighbours)
                        .collect())
                }),
            },
            Query::Batch {
                name: "knn_auto_dispatch",
                f: Box::new(move |qs, k| {
                    let cfg = KdTreeConfig {
                        gpu_threshold_points: 0,
                        gpu_threshold_queries: 0,
                    };
                    Ok(knn_auto_dispatch(tree, qs, k, &cfg)
                        .map_err(|e| format!("{e}"))?
                        .results
                        .into_iter()
                        .map(to_neighbours)
                        .collect())
                }),
            },
        ],
    }
}

/// The searcher needs `&mut self`: interior mutability for the adapter.
fn searcher_adapter<'a>(
    structure: String,
    searcher: &'a RefCell<EnhancedNearestNeighborSearcher<f64>>,
    dim: usize,
) -> Adapter<'a> {
    Adapter {
        structure,
        mode: Mode::Euclid,
        queries: vec![
            Query::Knn {
                name: "k_nearest_neighbors",
                fixed_k: None,
                // asked twice: the second answer comes from the cache when it is enabled
                f: Box::new(move |q, k| {
                    let first = searcher
                        .borrow_mut()
                        .k_nearest_neighbors(&ArrayView1::from(q), k)
                        .map_err(|e| format!("{e}"))?;
                    let second = searcher
                        .borrow_mut()
                        .k_nearest_neighbors(&ArrayView1::from(q), k)
                        .map_err(|e| format!("{e}"))?;
                    if first != second {
                        return Err("repeated query changed its answer".to_string());
                    }
                    Ok(first)
                }),
            },
            Query::Radius {
                name: "radius_neighbors",
                f: Box::new(move |q, r| {
                    to_res(
                        searcher
                            .borrow_mut()
                            .radius_neighbors(&ArrayView1::from(q), r),
                    )
                }),
            },
            Query::Batch {
                name: "batch_k_nearest_neighbors",
                f: Box::new(move |qs, k| {
                    let arr = rows_to_array(qs, dim);
                    searcher
                        .borrow_mut()
                        .batch_k_nearest_neighbors(&arr.view(), k)
                        .map_err(|e| format!("{e}"))
                }),
            },
        ],
    }
}

fn run_sweep(
    title: &str,
    only: impl Fn(&Data) -> bool,
    build: impl Fn(&mut Report, &Data, &[RefQuery]),
) {
    let mut report = Report::default();
    for data in all_datasets().iter().filter(|d| only(d)) {
        let refs = make_queries(data);
        build(&mut report, data, &refs);
    }
    report.print_and_assert(title);
}

// ---------------------------------------------------------------------------------------------
// the tests
// ---------------------------------------------------------------------------------------------

/// `reduced`: `None` runs the sweep as it is; `Some(rotation)` gives the test a reduced default
/// mode (see `reduce_leaves` and `Report::reduced`) and the full sweep under `SCIRS2_FULL_SWEEP`.
fn kdtree_sweep(
    title: &str,
    datasets: Vec<Data>,
    leaves: impl Fn(&Data) -> Vec<usize>,
    reduced: Option<usize>,
) {
    let mut report = match reduced {
        Some(_) => Report::with_reduced_mode(),
        None => Report::default(),
    };
    for (index, data) in datasets.iter().enumerate() {
        let refs = if report.reduced {
            reduce_queries(make_queries(data))
        } else {
            make_queries(data)
        };
        let all_leaves = leaves(data);
        let used = match reduced {
            Some(rotation) if report.reduced => reduce_leaves(data, index, &all_leaves, rotation),
            _ => all_leaves,
        };
        for leaf in used {
            match catch_unwind(AssertUnwindSafe(|| {
                KdTree::with_leaf_size(data.array(), leaf)
            })) {
                Ok(Ok(tree)) => {
                    let adapter = kd_adapter(&tree, leaf);
                    run_adapter(&mut report, data, &refs, &adapter, &format!("leaf={leaf}"));
                }
                Ok(Err(e)) => {
                    report.record("KdTree :: build", Outcome::Error(format!("{e}")), || {
                        format!("{} leaf={leaf}", data.name)
                    })
                }
                Err(_) => report.record("KdTree :: build", Outcome::Panic, || {
                    format!("{} leaf={leaf}", data.name)
                }),
            }
        }
    }
    report.print_and_assert(title);
}

fn balltree_sweep(
    title: &str,
    datasets: Vec<Data>,
    leaves: impl Fn(&Data) -> Vec<usize>,
    reduced: Option<usize>,
) {
    let mut report = match reduced {
        Some(_) => Report::with_reduced_mode(),
        None => Report::default(),
    };
    for (index, data) in datasets.iter().enumerate() {
        let refs = if report.reduced {
            reduce_queries(make_queries(data))
        } else {
            make_queries(data)
        };
        let all_leaves = leaves(data);
        let used = match reduced {
            Some(rotation) if report.reduced => reduce_leaves(data, index, &all_leaves, rotation),
            _ => all_leaves,
        };
        for leaf in used {
            match catch_unwind(AssertUnwindSafe(|| {
                BallTree::with_leafsize(data.array(), leaf)
            })) {
                Ok(Ok(tree)) => {
                    let adapter = ball_adapter(&tree);
                    run_adapter(&mut report, data, &refs, &adapter, &format!("leaf={leaf}"));
                }
                Ok(Err(e)) => {
                    report.record("BallTree :: build", Outcome::Error(format!("{e}")), || {
                        format!("{} leaf={leaf}", data.name)
                    })
                }
                Err(_) => report.record("BallTree :: build", Outcome::Panic, || {
                    format!("{} leaf={leaf}", data.name)
                }),
            }
        }
    }
    report.print_and_assert(title);
}

fn group_data(g: Group) -> Vec<Data> {
    all_datasets()
        .into_iter()
        .filter(|d| in_group(g, d))
        .collect()
}

macro_rules! tree_group_tests {
    ($($kd:ident, $ball:ident, $group:expr, $title:expr, $reduced:expr;)*) => {$(
        #[test]
        fn $kd() {
            kdtree_sweep(
                concat!("KdTree, ", $title),
                group_data($group),
                leaf_sizes,
                $reduced,
            );
        }
        #[test]
        fn $ball() {
            balltree_sweep(
                concat!("BallTree, ", $title),
                group_data($group),
                leaf_sizes,
                $reduced,
            );
        }
    )*};
}

tree_group_tests! {
    kdtree_small_sets, balltree_small_sets, Group::Small, "n <= 64, leaf sizes 1..=40", Some(3);
    kdtree_halton_low_dim_1000, balltree_halton_low_dim_1000, Group::HaltonLowDim, "Halton 1000 points, 1-4 dimensions", None;
    kdtree_halton_high_dim_1000, balltree_halton_high_dim_1000, Group::HaltonHighDim, "Halton 1000 points, 5-8 dimensions", None;
    kdtree_lattice_duplicate_collinear_full_sweep, balltree_lattice_duplicate_collinear_full_sweep, Group::OtherFull, "lattice, duplicate and collinear sets, leaf sizes 1..=40", Some(3);
    kdtree_clustered_and_other_sets, balltree_clustered_and_other_sets, Group::OtherRest, "clustered, collinear and lattice sets, a spread of leaf sizes", None;
    kdtree_5000_points, balltree_5000_points, Group::Big, "5000 points", Some(1);
}

#[test]
fn kdtree_many_identical_points() {
    kdtree_sweep(
        "KdTree, identical points",
        identical_datasets(),
        |_| (1..=40).collect(),
        None,
    );
}

#[test]
fn balltree_many_identical_points() {
    balltree_sweep(
        "BallTree, identical points",
        identical_datasets(),
        |_| (1..=40).collect(),
        None,
    );
}

#[test]
fn optimized_search_trait_matches_brute_force() {
    run_sweep(
        "OptimizedSpatialSearch for KdTree and BallTree (leaf 1, 4, 10, 40)",
        light,
        |report, data, refs| {
            for &leaf in &[1usize, 4, 10, 40] {
                if let Ok(tree) = KdTree::with_leaf_size(data.array(), leaf) {
                    let adapter =
                        optimized_adapter("OptimizedSpatialSearch<KdTree>", &tree, data.dim);
                    run_adapter(report, data, refs, &adapter, &format!("leaf={leaf}"));
                }
                if let Ok(Ok(tree)) = catch_unwind(AssertUnwindSafe(|| {
                    BallTree::with_leafsize(data.array(), leaf)
                })) {
                    let adapter =
                        optimized_adapter("OptimizedSpatialSearch<BallTree>", &tree, data.dim);
                    run_adapter(report, data, refs, &adapter, &format!("leaf={leaf}"));
                }
            }
        },
    );
}

#[test]
fn cache_friendly_knn_matches_brute_force() {
    run_sweep(
        "CacheFriendlyKNN over KdTree and BallTree",
        light,
        |report, data, refs| {
            let helper = CacheFriendlyKNN::<f64>::new(1000);
            let kd = KdTree::with_leaf_size(data.array(), 7);
            let ball = BallTree::with_leafsize(data.array(), 7);
            for (name, tree_ok) in [("KdTree", kd.is_ok()), ("BallTree", ball.is_ok())] {
                if !tree_ok {
                    continue;
                }
                let key = format!("CacheFriendlyKNN<{name}> :: find_k_nearest");
                for rq in refs {
                    for &k in &ks_for(data.n()) {
                        let o = guarded(|| {
                            let got = match (&kd, &ball, name) {
                                (Ok(t), _, "KdTree") => helper.find_k_nearest(t, &rq.q, k),
                                (_, Ok(t), _) => helper.find_k_nearest(t, &rq.q, k),
                                _ => return Err("no tree".to_string()),
                            }
                            .map_err(|e| format!("{e}"))?;
                            Ok(compare_knn(&rq.euclid[..k.min(data.n())], &got))
                        });
                        report.record(&key, outcome_of(o), || {
                            format!("{} k={k} q={}", data.name, rq.kind)
                        });
                    }
                }
            }
        },
    );
}

fn searcher_sweep(title: &str, datasets: Vec<Data>) {
    let mut report = Report::default();
    for data in &datasets {
        let refs = make_queries(data);
        for (name, ty) in [
            ("BruteForce", IndexType::BruteForce),
            ("KdTree", IndexType::KdTree),
            ("BallTree", IndexType::BallTree),
            ("Adaptive", IndexType::Adaptive),
        ] {
            let configs: Vec<(bool, bool)> = if data.n() <= 64 {
                vec![(false, false), (false, true), (true, false), (true, true)]
            } else {
                vec![(false, false), (true, true)]
            };
            for (cache, parallel) in configs {
                let config = SearchConfig {
                    cache_results: cache,
                    parallel_search: parallel,
                    ..SearchConfig::default()
                };
                let built = catch_unwind(AssertUnwindSafe(|| {
                    EnhancedNearestNeighborSearcher::new(data.array(), ty.clone(), config)
                }));
                match built {
                    Ok(Ok(s)) => {
                        let cell = RefCell::new(s);
                        let adapter = searcher_adapter(
                            format!("Searcher<{name}, cache={cache}, parallel={parallel}>"),
                            &cell,
                            data.dim,
                        );
                        run_adapter(&mut report, data, &refs, &adapter, "");
                    }
                    Ok(Err(e)) => report.record(
                        &format!("Searcher<{name}> :: build"),
                        Outcome::Error(format!("{e}")),
                        || data.name.clone(),
                    ),
                    Err(_) => report.record(
                        &format!("Searcher<{name}> :: build"),
                        Outcome::Panic,
                        || data.name.clone(),
                    ),
                }
            }
        }
    }
    report.print_and_assert(title);
}

#[test]
fn enhanced_searcher_small_sets() {
    searcher_sweep(
        "EnhancedNearestNeighborSearcher, n <= 64",
        group_data(Group::Small),
    );
}

#[test]
fn enhanced_searcher_mid_sets() {
    let mut sets = group_data(Group::HaltonLowDim);
    sets.extend(group_data(Group::OtherFull));
    sets.extend(group_data(Group::OtherRest));
    searcher_sweep("EnhancedNearestNeighborSearcher, 65..1100 points", sets);
}

#[test]
fn enhanced_searcher_mid_sets_high_dim() {
    searcher_sweep(
        "EnhancedNearestNeighborSearcher, Halton 1000 points, 5-8 dimensions",
        group_data(Group::HaltonHighDim),
    );
}

#[test]
fn enhanced_searcher_identical_points() {
    searcher_sweep(
        "EnhancedNearestNeighborSearcher, identical points",
        identical_datasets(),
    );
}

#[test]
fn enhanced_index_structs_match_brute_force() {
    run_sweep(
        "KdTreeIndex and BallTreeIndex (enhanced_search)",
        light,
        |report, data, refs| {
            let n = data.n();
            let arr = data.array();
            let kd = catch_unwind(AssertUnwindSafe(|| KdTreeIndex::new(&arr)));
            let ball = catch_unwind(AssertUnwindSafe(|| BallTreeIndex::new(&arr)));
            let check = |report: &mut Report,
                         name: &str,
                         knn: &dyn Fn(&[f64], usize) -> Res,
                         rad: &dyn Fn(&[f64], f64) -> Res| {
                for rq in refs {
                    for &k in &ks_for(n) {
                        let o = guarded(|| {
                            let got = knn(&rq.q, k)?;
                            Ok(compare_knn(&rq.euclid[..k.min(n)], &got))
                        });
                        report.record(
                            &format!("{name} :: k_nearest_neighbors"),
                            outcome_of(o),
                            || format!("{} k={k} q={}", data.name, rq.kind),
                        );
                    }
                    for &r in &radii_for(&rq.euclid) {
                        let o = guarded(|| {
                            let got = rad(&rq.q, r)?;
                            Ok(compare_radius(&rq.euclid, r, &got))
                        });
                        report.record(
                            &format!("{name} :: radius_neighbors"),
                            outcome_of(o),
                            || format!("{} r={r:e} q={}", data.name, rq.kind),
                        );
                    }
                }
            };
            match kd {
                Ok(Ok(idx)) => check(
                    report,
                    "KdTreeIndex",
                    &|q, k| {
                        let mut st = SearchStats::default();
                        to_res(idx.k_nearest_neighbors(&ArrayView1::from(q), k, &mut st))
                    },
                    &|q, r| {
                        let mut st = SearchStats::default();
                        to_res(idx.radius_neighbors(&ArrayView1::from(q), r, &mut st))
                    },
                ),
                _ => report.record("KdTreeIndex :: build", Outcome::Panic, || data.name.clone()),
            }
            match ball {
                Ok(Ok(idx)) => check(
                    report,
                    "BallTreeIndex",
                    &|q, k| {
                        let mut st = SearchStats::default();
                        to_res(idx.k_nearest_neighbors(&ArrayView1::from(q), k, &mut st))
                    },
                    &|q, r| {
                        let mut st = SearchStats::default();
                        to_res(idx.radius_neighbors(&ArrayView1::from(q), r, &mut st))
                    },
                ),
                _ => report.record("BallTreeIndex :: build", Outcome::Panic, || {
                    data.name.clone()
                }),
            }
        },
    );
}

fn gpu_sweep(title: &str, datasets: Vec<Data>) {
    let mut report = Report::default();
    for data in &datasets {
        let refs = make_queries(data);
        for leaf in leaf_sizes(data) {
            match catch_unwind(AssertUnwindSafe(|| {
                GpuKdTree::with_leaf_size(data.rows(), leaf)
            })) {
                Ok(Ok(tree)) => {
                    let adapter = gpu_adapter(&tree);
                    run_adapter(&mut report, data, &refs, &adapter, &format!("leaf={leaf}"));
                }
                Ok(Err(e)) => {
                    report.record("GpuKdTree :: build", Outcome::Error(format!("{e}")), || {
                        format!("{} leaf={leaf}", data.name)
                    })
                }
                Err(_) => report.record("GpuKdTree :: build", Outcome::Panic, || {
                    format!("{} leaf={leaf}", data.name)
                }),
            }
        }
    }
    report.print_and_assert(title);
}

#[test]
fn gpu_kdtree_small_sets() {
    gpu_sweep("GpuKdTree CPU paths, n <= 64", group_data(Group::Small));
}

#[test]
fn gpu_kdtree_mid_sets() {
    let mut sets = group_data(Group::HaltonLowDim);
    sets.extend(group_data(Group::HaltonHighDim));
    sets.extend(group_data(Group::OtherFull));
    sets.extend(group_data(Group::OtherRest));
    gpu_sweep("GpuKdTree CPU paths, 65..1100 points", sets);
}

#[test]
fn gpu_kdtree_5000_points() {
    gpu_sweep("GpuKdTree CPU paths, 5000 points", group_data(Group::Big));
}

#[test]
fn gpu_kdtree_identical_points() {
    gpu_sweep(
        "GpuKdTree CPU paths, identical points",
        identical_datasets(),
    );
}

// ---- SIMD ------------------------------------------------------------------------------------

#[cfg(feature = "simd")]
mod simd {
    use super::*;
    use scirs2_interpolate::spatial::simd_enhancements::AdvancedSimdOps;

    fn simd_adapter<'a>(data: &'a Data) -> Adapter<'a> {
        let dim = data.dim;
        let points = data.array();
        let points2 = points.clone();
        let points3 = points.clone();
        let points4 = points.clone();
        let points5 = points.clone();
        let points6 = points.clone();
        let mut queries = vec![
            Query::Knn {
                name: "simd_single_knn",
                fixed_k: None,
                f: Box::new(move |q, k| {
                    AdvancedSimdOps::simd_single_knn(&points.view(), &ArrayView1::from(q), k)
                        .map_err(|e| format!("{e}"))
                }),
            },
            Query::Knn {
                name: "streaming_knn(chunk=7)",
                fixed_k: None,
                f: Box::new(move |q, k| {
                    AdvancedSimdOps::streaming_knn(&points2.view(), &ArrayView1::from(q), k, 7)
                        .map_err(|e| format!("{e}"))
                }),
            },
            Query::Radius {
                name: "simd_range_search(r^2)",
                // the radius argument is the squared radius: the reference is in Squared mode
                f: Box::new(move |q, r2| {
                    AdvancedSimdOps::simd_range_search(&points3.view(), &ArrayView1::from(q), r2)
                        .map_err(|e| format!("{e}"))
                }),
            },
            Query::Batch {
                name: "adaptive_simd_strategy",
                f: Box::new(move |qs, k| {
                    let arr = rows_to_array(qs, dim);
                    AdvancedSimdOps::adaptive_simd_strategy(&points4.view(), &arr.view(), k)
                        .map_err(|e| format!("{e}"))
                }),
            },
        ];
        #[cfg(feature = "parallel")]
        queries.push(Query::Batch {
            name: "parallel_batch_knn",
            f: Box::new(move |qs, k| {
                let arr = rows_to_array(qs, dim);
                AdvancedSimdOps::parallel_batch_knn(&points5.view(), &arr.view(), k)
                    .map_err(|e| format!("{e}"))
            }),
        });
        #[cfg(not(feature = "parallel"))]
        let _ = &points5;
        let _ = &points6;
        Adapter {
            structure: "AdvancedSimdOps".to_string(),
            mode: Mode::Squared,
            queries,
        }
    }

    #[test]
    fn simd_selection_matches_brute_force() {
        run_sweep(
            "AdvancedSimdOps selection functions (squared distances)",
            light,
            |report, data, refs| {
                let adapter = simd_adapter(data);
                run_adapter(report, data, refs, &adapter, "");
            },
        );
    }

    #[test]
    fn simd_distance_kernels_agree_with_the_sequential_formula() {
        let mut report = Report::default();
        for data in all_datasets().iter().filter(|d| light(d)) {
            let refs = make_queries(data);
            let arr = data.array();
            let queries: Vec<Vec<f64>> = refs.iter().map(|r| r.q.clone()).collect();
            let qarr = rows_to_array(&queries, data.dim);
            let n = data.n();
            // matrix of squared distances
            let o = guarded(|| {
                let m = AdvancedSimdOps::vectorized_distance_matrix(&qarr.view(), &arr.view())
                    .map_err(|e| format!("{e}"))?;
                let mut worst = 0.0f64;
                for (qi, rq) in refs.iter().enumerate() {
                    for i in 0..n {
                        let want = dist_sq(data.point(i), &rq.q);
                        worst = worst.max(kernel_excess(want, m[[qi, i]], data.dim));
                    }
                }
                Ok(worst)
            });
            record_kernel(&mut report, "vectorized_distance_matrix", o, data);
            let o = guarded(|| {
                let mut worst = 0.0f64;
                for rq in &refs {
                    for i in 0..n {
                        let want = dist_sq(data.point(i), &rq.q);
                        let got = SimdDistanceOps::squared_euclidean_distance(data.point(i), &rq.q);
                        worst = worst.max(kernel_excess(want, got, data.dim));
                    }
                }
                Ok(worst)
            });
            record_kernel(&mut report, "squared_euclidean_distance", o, data);
            let o = guarded(|| {
                let mut worst = 0.0f64;
                for rq in &refs {
                    let got = SimdDistanceOps::batch_distances_to_query(&arr.view(), &rq.q);
                    for (i, &value) in got.iter().enumerate().take(n) {
                        worst = worst.max(kernel_excess(
                            dist_sq(data.point(i), &rq.q),
                            value,
                            data.dim,
                        ));
                    }
                }
                Ok(worst)
            });
            record_kernel(&mut report, "batch_distances_to_query", o, data);
            let o = guarded(|| {
                let got = SimdDistanceOps::enhanced_batch_distances(&arr.view(), &qarr.view());
                let mut worst = 0.0f64;
                for (qi, rq) in refs.iter().enumerate() {
                    for (i, &value) in got[qi].iter().enumerate().take(n) {
                        worst = worst.max(kernel_excess(
                            dist_sq(data.point(i), &rq.q),
                            value,
                            data.dim,
                        ));
                    }
                }
                Ok(worst)
            });
            record_kernel(&mut report, "enhanced_batch_distances", o, data);
        }
        report.print_and_assert(
            "SIMD distance kernels (within 2 (dim + 2) eps of the sequential sum)",
        );
    }

    /// `|got - want|` in units of the documented bound `2 (dim + 2) eps * want` of the
    /// difference between two evaluations of the sum of `dim` squares (the SIMD kernel
    /// accumulates in lanes, the reference sequentially): at most 1 is within the bound.
    fn kernel_excess(want: f64, got: f64, dim: usize) -> f64 {
        if want.to_bits() == got.to_bits() {
            return 0.0;
        }
        let bound = 2.0 * (dim as f64 + 2.0) * f64::EPSILON * want;
        if bound == 0.0 {
            return f64::INFINITY;
        }
        (got - want).abs() / bound
    }

    fn record_kernel(report: &mut Report, name: &str, r: Result<f64, Option<String>>, data: &Data) {
        let outcome = match r {
            Ok(excess) if excess <= 1.0 => Outcome::Ok,
            Ok(excess) => Outcome::Wrong(format!(
                "{excess:.3} times the documented bound 2 (dim + 2) eps from the sequential sum"
            )),
            Err(Some(e)) => Outcome::Error(e),
            Err(None) => Outcome::Panic,
        };
        report.record(&format!("SimdDistanceOps :: {name}"), outcome, || {
            data.name.clone()
        });
    }
}

// ---- LSH (approximate by design) -------------------------------------------------------------

#[test]
fn lsh_results_are_exact_for_what_they_return() {
    // LSH is approximate: it may miss points.  What it returns must still be a set of distinct
    // data points with bit-exact distances, ordered by (distance, index), at most k of them, all
    // within the radius for a radius query, and it must not depend on the run (HashSet order).
    let mut report = Report::default();
    let mut recall_num = 0usize;
    let mut recall_den = 0usize;
    for data in all_datasets()
        .iter()
        .filter(|d| d.n() >= 17 && (d.n() <= 64 || d.name == "halton d=3 n=1000"))
    {
        let refs = make_queries(data);
        let arr = data.array();
        let config = SearchConfig::default();
        let lsh = match LSHIndex::new(&arr, &config) {
            Ok(l) => l,
            Err(e) => {
                report.record("LSHIndex :: build", Outcome::Error(format!("{e}")), || {
                    data.name.clone()
                });
                continue;
            }
        };
        for rq in &refs {
            for &k in &[1usize, 5, 17] {
                let mut st = SearchStats::default();
                let got = lsh.approximate_k_nearest_neighbors(
                    &ArrayView1::from(rq.q.as_slice()),
                    k,
                    &arr,
                    &mut st,
                );
                let outcome = match got {
                    Err(e) => Outcome::Error(format!("{e}")),
                    Ok(v) => {
                        let mut again_stats = SearchStats::default();
                        let again = lsh
                            .approximate_k_nearest_neighbors(
                                &ArrayView1::from(rq.q.as_slice()),
                                k,
                                &arr,
                                &mut again_stats,
                            )
                            .unwrap_or_default();
                        check_approx(&rq.euclid, &v, k, None, &again)
                    }
                };
                {
                    let want: Vec<usize> = rq.euclid.iter().take(k).map(|e| e.0).collect();
                    let mut st2 = SearchStats::default();
                    let hits = lsh
                        .approximate_k_nearest_neighbors(
                            &ArrayView1::from(rq.q.as_slice()),
                            k,
                            &arr,
                            &mut st2,
                        )
                        .unwrap_or_default();
                    recall_den += want.len();
                    recall_num += hits.iter().filter(|h| want.contains(&h.0)).count();
                }
                report.record(
                    "LSHIndex :: approximate_k_nearest_neighbors",
                    outcome,
                    || format!("{} k={k} q={}", data.name, rq.kind),
                );
            }
            for &r in radii_for(&rq.euclid).iter().take(3) {
                let mut st = SearchStats::default();
                let got = lsh.approximate_radius_neighbors(
                    &ArrayView1::from(rq.q.as_slice()),
                    r,
                    &arr,
                    &mut st,
                );
                let outcome = match got {
                    Err(e) => Outcome::Error(format!("{e}")),
                    Ok(v) => {
                        let mut st2 = SearchStats::default();
                        let again = lsh
                            .approximate_radius_neighbors(
                                &ArrayView1::from(rq.q.as_slice()),
                                r,
                                &arr,
                                &mut st2,
                            )
                            .unwrap_or_default();
                        check_approx(&rq.euclid, &v, usize::MAX, Some(r), &again)
                    }
                };
                report.record("LSHIndex :: approximate_radius_neighbors", outcome, || {
                    format!("{} r={r:e} q={}", data.name, rq.kind)
                });
            }
        }
    }
    println!(
        "LSH recall of the true k nearest (informational): {recall_num}/{recall_den} = {:.3}",
        recall_num as f64 / recall_den.max(1) as f64
    );
    report.print_and_assert("LSHIndex (approximate): returned answers are exact");
}

/// Checks the invariants of an approximate answer.
fn check_approx(
    exact: &[(usize, f64)],
    got: &[(usize, f64)],
    k: usize,
    radius: Option<f64>,
    again: &[(usize, f64)],
) -> Outcome {
    if got.len() > k {
        return Outcome::Wrong(format!("{} results for k={k}", got.len()));
    }
    let mut seen = std::collections::BTreeSet::new();
    for g in got {
        if !seen.insert(g.0) {
            return Outcome::Wrong(format!("index {} returned twice", g.0));
        }
        let want = exact.iter().find(|e| e.0 == g.0).map(|e| e.1);
        match want {
            Some(w) if same_bits(w, g.1) => {}
            other => {
                return Outcome::Wrong(format!(
                    "point {} reported distance {:e}, exact {:?}",
                    g.0, g.1, other
                ))
            }
        }
        if let Some(r) = radius {
            if g.1 > r {
                return Outcome::Wrong(format!("point {} at {:e} beyond radius {r:e}", g.0, g.1));
            }
        }
    }
    for w in got.windows(2) {
        let ordered = w[0].1 < w[1].1 || (same_bits(w[0].1, w[1].1) && w[0].0 < w[1].0);
        if !ordered {
            return Outcome::Wrong("not ordered by (distance, index)".to_string());
        }
    }
    if got != again {
        return Outcome::Wrong("two identical queries gave different answers".to_string());
    }
    Outcome::Ok
}

#[test]
fn enhanced_searcher_lsh_is_consistent() {
    let mut report = Report::default();
    for data in all_datasets()
        .iter()
        .filter(|d| d.n() >= 17 && (d.n() <= 64 || d.name == "halton d=3 n=1000"))
    {
        let refs = make_queries(data);
        let config = SearchConfig {
            cache_results: false,
            ..SearchConfig::default()
        };
        let Ok(mut searcher) =
            EnhancedNearestNeighborSearcher::new(data.array(), IndexType::LSH, config)
        else {
            report.record("Searcher<LSH> :: build", Outcome::Panic, || {
                data.name.clone()
            });
            continue;
        };
        for rq in &refs {
            for &k in &[1usize, 5, 17] {
                let got = searcher.k_nearest_neighbors(&ArrayView1::from(rq.q.as_slice()), k);
                let again = searcher
                    .k_nearest_neighbors(&ArrayView1::from(rq.q.as_slice()), k)
                    .unwrap_or_default();
                let outcome = match got {
                    Ok(v) => check_approx(&rq.euclid, &v, k, None, &again),
                    Err(e) => Outcome::Error(format!("{e}")),
                };
                report.record("Searcher<LSH> :: k_nearest_neighbors", outcome, || {
                    format!("{} k={k} q={}", data.name, rq.kind)
                });
            }
        }
    }
    report.print_and_assert("EnhancedNearestNeighborSearcher<LSH>");
}

// ---- the query cache -------------------------------------------------------------------------

#[test]
fn query_cache_never_returns_the_answer_of_another_query() {
    // 21 queries closer to each other than 1e-3 (and a data set of a small scale): the cache must
    // distinguish them
    let mut flat = Vec::new();
    for i in 0..400 {
        flat.push(1e-5 * halton(i + 1, 2));
        flat.push(1e-5 * halton(i + 1, 3));
    }
    let data = Data {
        name: "tiny-scale halton d=2 n=400".to_string(),
        dim: 2,
        flat,
    };
    let mut report = Report::default();
    for (name, ty) in [
        ("BruteForce", IndexType::BruteForce),
        ("KdTree", IndexType::KdTree),
        ("BallTree", IndexType::BallTree),
    ] {
        let mut searcher = EnhancedNearestNeighborSearcher::new(
            data.array(),
            ty,
            SearchConfig {
                cache_results: true,
                ..SearchConfig::default()
            },
        )
        .expect("build");
        for i in 0..21 {
            let q = [2e-7 * i as f64, 3e-7 * i as f64 + 1e-7];
            let sorted = brute_sorted(&data, &q, Mode::Euclid);
            let got = searcher.k_nearest_neighbors(&ArrayView1::from(&q[..]), 5);
            let outcome = match got {
                Ok(v) => compare_knn(&sorted[..5], &v),
                Err(e) => Outcome::Error(format!("{e}")),
            };
            report.record(&format!("Searcher<{name}> cache :: knn"), outcome, || {
                format!("query {i}")
            });
            let r = sorted[7].1;
            let got = searcher.radius_neighbors(&ArrayView1::from(&q[..]), r);
            let outcome = match got {
                Ok(v) => compare_radius(&sorted, r, &v),
                Err(e) => Outcome::Error(format!("{e}")),
            };
            report.record(
                &format!("Searcher<{name}> cache :: radius"),
                outcome,
                || format!("query {i}"),
            );
        }
    }
    report.print_and_assert("query cache");
}

// ---- the stress test of optimized_search.rs: KdTree cross-check ---------------------------------

#[test]
fn kdtree_agrees_with_balltree_and_brute_force_at_12000_points_in_8d() {
    let data = halton_data(12_000, 8);
    let kd = KdTree::new(data.array()).expect("kd");
    let ball = BallTree::new(data.array()).expect("ball");
    let mut report = Report::default();
    for rq in make_queries(&data) {
        let want = &rq.euclid[..10];
        let k = kd
            .k_nearest_neighbors(&rq.q, 10)
            .map_err(|e| format!("{e}"));
        let b = ball
            .k_nearest_neighbors(&rq.q, 10)
            .map_err(|e| format!("{e}"));
        let o = match k {
            Ok(v) => compare_knn(want, &v),
            Err(e) => Outcome::Error(e),
        };
        report.record("KdTree 12000x8 :: k_nearest_neighbors", o, || {
            rq.kind.to_string()
        });
        let o = match b {
            Ok(v) => compare_knn(want, &v),
            Err(e) => Outcome::Error(e),
        };
        report.record("BallTree 12000x8 :: k_nearest_neighbors", o, || {
            rq.kind.to_string()
        });
    }
    report.print_and_assert("KdTree / BallTree at 12000 points, 8 dimensions");
}

#[allow(dead_code)]
fn unused(_: ArrayView2<f64>) {}
