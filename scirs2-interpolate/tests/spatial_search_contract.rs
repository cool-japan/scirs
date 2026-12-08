//! Contract tests of the spatial search structures that go beyond the brute-force sweep of
//! `tests/spatial_search_bruteforce.rs`: other metrics and per-coordinate scales of `KdTree`,
//! `f32`, node-visit counts (pruning) and the edge cases (empty trees, `k = 0`, `k > n`, NaN,
//! zero radius, leaf size 0, non-contiguous input) of every structure.

use scirs2_core::ndarray::{Array2, ArrayView1, ShapeBuilder};
use scirs2_interpolate::gpu_kdtree::{knn_auto_dispatch, GpuKdTree, KdTreeConfig};
use scirs2_interpolate::spatial::enhanced_search::{
    BallTreeIndex, EnhancedNearestNeighborSearcher, IndexType, KdTreeIndex, LSHIndex, SearchConfig,
};
use scirs2_interpolate::spatial::optimized_search::OptimizedSpatialSearch;
use scirs2_interpolate::spatial::{BallTree, KdTree};
use std::panic::{catch_unwind, AssertUnwindSafe};

mod spatial_search_common;
use spatial_search_common::*;

// ---------------------------------------------------------------------------------------------
// other metrics and per-coordinate scales of KdTree
// ---------------------------------------------------------------------------------------------

use scirs2_interpolate::spatial::Metric;

/// The documented distance of `KdTree` for a metric and scales.
fn metric_distance(metric: Metric, scales: &[f64], a: &[f64], b: &[f64]) -> f64 {
    let mut acc = 0.0f64;
    for k in 0..a.len() {
        let u = (a[k] - b[k]) * scales[k];
        match metric {
            Metric::Euclidean | Metric::SquaredEuclidean => acc += u * u,
            Metric::Manhattan => acc += u.abs(),
            Metric::Chebyshev => {
                if u.abs() > acc {
                    acc = u.abs();
                }
            }
            Metric::Minkowski(p) => acc += u.abs().powf(p),
        }
    }
    match metric {
        Metric::Euclidean => acc.sqrt(),
        Metric::Minkowski(p) => acc.powf(1.0 / p),
        _ => acc,
    }
}

fn brute_metric(data: &Data, q: &[f64], metric: Metric, scales: &[f64]) -> Vec<(usize, f64)> {
    let mut v: Vec<(usize, f64)> = (0..data.n())
        .map(|i| (i, metric_distance(metric, scales, data.point(i), q)))
        .collect();
    v.sort_by(|a, b| a.1.partial_cmp(&b.1).expect("finite").then(a.0.cmp(&b.0)));
    v
}

#[test]
fn kdtree_metrics_and_scales_match_brute_force() {
    let metrics = [
        Metric::Euclidean,
        Metric::SquaredEuclidean,
        Metric::Manhattan,
        Metric::Chebyshev,
        Metric::Minkowski(3.0),
        Metric::Minkowski(1.5),
        Metric::Minkowski(0.5),
    ];
    let mut report = Report::default();
    for data in all_datasets()
        .iter()
        .filter(|d| d.n() >= 2 && (d.n() <= 64 || d.name == "halton d=3 n=1000"))
    {
        let refs = make_queries(data);
        for metric in metrics {
            for scaled in [false, true] {
                let scales: Vec<f64> = (0..data.dim)
                    .map(|k| {
                        if scaled {
                            [4.0, 0.25, 3.0, 0.5][k % 4]
                        } else {
                            1.0
                        }
                    })
                    .collect();
                for &leaf in &[1usize, 10, 40] {
                    let tree = if scaled {
                        KdTree::with_scaling(data.array(), leaf, metric, &scales)
                    } else {
                        KdTree::with_metric(data.array(), leaf, metric)
                    };
                    let tree = match tree {
                        Ok(t) => t,
                        Err(e) => {
                            report.record(
                                "KdTree metric :: build",
                                Outcome::Error(format!("{e}")),
                                || data.name.clone(),
                            );
                            continue;
                        }
                    };
                    let key = format!("KdTree {metric:?} scaled={scaled}");
                    for rq in &refs {
                        let sorted = brute_metric(data, &rq.q, metric, &scales);
                        for &k in &ks_for(data.n()) {
                            let o = match tree.k_nearest_neighbors(&rq.q, k) {
                                Ok(v) => compare_knn(&sorted[..k.min(data.n())], &v),
                                Err(e) => Outcome::Error(format!("{e}")),
                            };
                            report.record(&format!("{key} :: knn"), o, || {
                                format!("{} leaf={leaf} k={k} q={}", data.name, rq.kind)
                            });
                        }
                        for &r in &radii_for(&sorted) {
                            let o = match tree.points_within_radius(&rq.q, r) {
                                Ok(v) => compare_radius(&sorted, r, &v),
                                Err(e) => Outcome::Error(format!("{e}")),
                            };
                            report.record(&format!("{key} :: radius"), o, || {
                                format!("{} leaf={leaf} r={r:e} q={}", data.name, rq.kind)
                            });
                        }
                        // the tree's own distance function is the documented formula
                        let o = match tree.distance(data.point(0), &rq.q) {
                            Ok(d)
                                if same_bits(
                                    d,
                                    metric_distance(metric, &scales, data.point(0), &rq.q),
                                ) =>
                            {
                                Outcome::Ok
                            }
                            Ok(d) => Outcome::Wrong(format!("distance() = {d:e}")),
                            Err(e) => Outcome::Error(format!("{e}")),
                        };
                        report.record(&format!("{key} :: distance()"), o, || data.name.clone());
                    }
                }
            }
        }
    }
    report.print_and_assert("KdTree with other metrics and per-coordinate scales");
}

#[test]
fn kdtree_works_for_f32() {
    // the generic float type: the distances are the sequential f32 sums
    let data = halton_data(600, 3);
    let pts32: Vec<f32> = data.flat.iter().map(|&v| v as f32).collect();
    let arr = Array2::from_shape_vec((600, 3), pts32.clone()).expect("shape");
    let mut report = Report::default();
    for &leaf in &[1usize, 7, 40] {
        let kd = KdTree::with_leaf_size(arr.clone(), leaf).expect("kd");
        let ball = BallTree::with_leafsize(arr.clone(), leaf).expect("ball");
        for rq in make_queries(&data) {
            let q32: Vec<f32> = rq.q.iter().map(|&v| v as f32).collect();
            let mut want: Vec<(usize, f32)> = (0..600)
                .map(|i| {
                    let mut s = 0.0f32;
                    for k in 0..3 {
                        let d = pts32[3 * i + k] - q32[k];
                        s += d * d;
                    }
                    (i, s.sqrt())
                })
                .collect();
            want.sort_by(|a, b| a.1.partial_cmp(&b.1).expect("finite").then(a.0.cmp(&b.0)));
            for (name, got) in [
                ("KdTree<f32>", kd.k_nearest_neighbors(&q32, 12)),
                ("BallTree<f32>", ball.k_nearest_neighbors(&q32, 12)),
            ] {
                let o = match got {
                    Ok(v)
                        if v.len() == 12
                            && v.iter()
                                .zip(want.iter())
                                .all(|(g, w)| g.0 == w.0 && g.1.to_bits() == w.1.to_bits()) =>
                    {
                        Outcome::Ok
                    }
                    Ok(_) => Outcome::Wrong("f32 answer differs".to_string()),
                    Err(e) => Outcome::Error(format!("{e}")),
                };
                report.record(&format!("{name} :: knn"), o, || {
                    format!("leaf={leaf} q={}", rq.kind)
                });
            }
            let r = want[20].1;
            let expected: Vec<usize> = want.iter().filter(|w| w.1 <= r).map(|w| w.0).collect();
            for (name, got) in [
                ("KdTree<f32>", kd.points_within_radius(&q32, r)),
                ("BallTree<f32>", ball.points_within_radius(&q32, r)),
            ] {
                let o = match got {
                    Ok(v) if v.iter().map(|g| g.0).collect::<Vec<_>>() == expected => Outcome::Ok,
                    Ok(_) => Outcome::Wrong("f32 radius answer differs".to_string()),
                    Err(e) => Outcome::Error(format!("{e}")),
                };
                report.record(&format!("{name} :: radius"), o, || {
                    format!("leaf={leaf} q={}", rq.kind)
                });
            }
        }
    }
    report.print_and_assert("KdTree / BallTree in f32");
}

// ---------------------------------------------------------------------------------------------
// pruning: node visits
// ---------------------------------------------------------------------------------------------

#[test]
fn kdtree_and_balltree_prune_for_5000_uniform_points_in_2d() {
    let data = halton_data(5000, 2);
    let n = data.n();
    let log2n = (n as f64).log2();
    let kd = KdTree::new(data.array()).expect("kd");
    let ball = BallTree::new(data.array()).expect("ball");
    // 300 deterministic queries, 20 % of them outside the unit square
    let queries: Vec<Vec<f64>> = (0..300)
        .map(|i| {
            let scale = if i % 5 == 0 { 1.4 } else { 1.0 };
            vec![
                scale * halton(i + 7001, 2) - 0.2 * (scale - 1.0) / 0.4,
                scale * halton(i + 7001, 3),
            ]
        })
        .collect();
    let mut report = Report::default();
    let mut summary = Vec::new();
    for (name, run) in [
        (
            "KdTree",
            Box::new(|q: &[f64]| {
                let (r, st) = kd.nearest_neighbor_with_stats(q).expect("nn");
                (vec![r], st)
            })
                as Box<dyn Fn(&[f64]) -> (Neighbours, scirs2_interpolate::spatial::QueryStats)>,
        ),
        (
            "BallTree",
            Box::new(|q: &[f64]| {
                let (r, st) = ball.nearest_neighbor_with_stats(q).expect("nn");
                (vec![r], st)
            }),
        ),
    ] {
        let mut total_leaves = 0usize;
        let mut max_leaves = 0usize;
        let mut max_evals = 0usize;
        for q in &queries {
            let (got, st) = run(q);
            let want = brute_sorted(&data, q, Mode::Euclid);
            report.record(
                &format!("{name} :: nearest_neighbor (pruning run)"),
                compare_knn(&want[..1], &got),
                || format!("q={q:?}"),
            );
            total_leaves += st.leaves_visited;
            max_leaves = max_leaves.max(st.leaves_visited);
            max_evals = max_evals.max(st.distance_evaluations);
        }
        let mean_leaves = total_leaves as f64 / queries.len() as f64;
        println!(
            "{name}: n={n}, log2(n)={log2n:.1}; nearest neighbour over {} queries: mean leaves {mean_leaves:.2}, max leaves {max_leaves}, max distance evaluations {max_evals} (a scan would take {n})",
            queries.len()
        );
        summary.push((name, mean_leaves, max_leaves, max_evals));
    }
    // k = 10 and a small radius for the k-d tree
    let mut knn_leaves = 0usize;
    let mut rad_leaves = 0usize;
    for q in &queries {
        let (_, st) = kd.k_nearest_neighbors_with_stats(q, 10).expect("knn");
        knn_leaves += st.leaves_visited;
        let (_, st) = kd.points_within_radius_with_stats(q, 0.02).expect("radius");
        rad_leaves += st.leaves_visited;
    }
    println!(
        "KdTree: k=10 mean leaves {:.2}; radius 0.02 mean leaves {:.2}",
        knn_leaves as f64 / queries.len() as f64,
        rad_leaves as f64 / queries.len() as f64
    );
    report.print_and_assert("pruning runs agree with the brute force");
    for (name, mean_leaves, max_leaves, max_evals) in summary {
        assert!(
            mean_leaves <= 2.0 * log2n && (max_leaves as f64) <= 4.0 * log2n,
            "{name}: a nearest-neighbour query visits too many leaves (mean {mean_leaves:.1}, max {max_leaves}, log2 n = {log2n:.1})"
        );
        assert!(
            max_evals * 20 <= n,
            "{name}: {max_evals} distance evaluations of {n} points: the search does not prune"
        );
    }
    assert!(knn_leaves as f64 / (queries.len() as f64) <= 3.0 * log2n);
    assert!(rad_leaves as f64 / (queries.len() as f64) <= 3.0 * log2n);
}

// ---------------------------------------------------------------------------------------------
// edge cases: empty trees, k = 0, k > n, NaN, zero radius, leaf size 0, non-contiguous input
// ---------------------------------------------------------------------------------------------

#[test]
fn edge_cases_of_every_structure() {
    let data = halton_data(40, 2);
    let q = [0.3, 0.7];
    let nan = [f64::NAN, 0.5];
    let inf = [f64::INFINITY, 0.5];
    let mut report = Report::default();
    let mut check = |name: &str, what: &str, ok: bool| {
        report.record(
            &format!("{name} :: edge cases"),
            if ok {
                Outcome::Ok
            } else {
                Outcome::Wrong(what.to_string())
            },
            || what.to_string(),
        );
    };

    // --- KdTree and BallTree
    let kd = KdTree::new(data.array()).expect("kd");
    let ball = BallTree::new(data.array()).expect("ball");
    let kd_empty = KdTree::new(Array2::<f64>::zeros((0, 2))).expect("empty kd");
    let ball_empty = BallTree::new(Array2::<f64>::zeros((0, 2))).expect("empty ball");
    check(
        "KdTree",
        "empty tree: k nearest is empty",
        kd_empty
            .k_nearest_neighbors(&q, 3)
            .map(|v| v.is_empty())
            .unwrap_or(false),
    );
    check(
        "KdTree",
        "empty tree: radius is empty",
        kd_empty
            .points_within_radius(&q, 1.0)
            .map(|v| v.is_empty())
            .unwrap_or(false),
    );
    check(
        "KdTree",
        "empty tree: nearest_neighbor is an error",
        kd_empty.nearest_neighbor(&q).is_err(),
    );
    check(
        "BallTree",
        "empty tree: k nearest is empty",
        ball_empty
            .k_nearest_neighbors(&q, 3)
            .map(|v| v.is_empty())
            .unwrap_or(false),
    );
    check(
        "BallTree",
        "empty tree: radius is empty",
        ball_empty
            .points_within_radius(&q, 1.0)
            .map(|v| v.is_empty())
            .unwrap_or(false),
    );
    check(
        "BallTree",
        "empty tree: nearest_neighbor is an error",
        ball_empty.nearest_neighbor(&q).is_err(),
    );
    check(
        "KdTree",
        "k = 0 is empty",
        kd.k_nearest_neighbors(&q, 0)
            .map(|v| v.is_empty())
            .unwrap_or(false),
    );
    check(
        "BallTree",
        "k = 0 is empty",
        ball.k_nearest_neighbors(&q, 0)
            .map(|v| v.is_empty())
            .unwrap_or(false),
    );
    check(
        "KdTree",
        "k > n returns n points",
        kd.k_nearest_neighbors(&q, 1000)
            .map(|v| v.len() == 40)
            .unwrap_or(false),
    );
    check(
        "BallTree",
        "k > n returns n points",
        ball.k_nearest_neighbors(&q, 1000)
            .map(|v| v.len() == 40)
            .unwrap_or(false),
    );
    check(
        "KdTree",
        "k = usize::MAX does not allocate",
        kd.k_nearest_neighbors(&q, usize::MAX)
            .map(|v| v.len() == 40)
            .unwrap_or(false),
    );
    check(
        "KdTree",
        "NaN query is an error",
        kd.nearest_neighbor(&nan).is_err()
            && kd.k_nearest_neighbors(&nan, 3).is_err()
            && kd.points_within_radius(&nan, 1.0).is_err(),
    );
    check(
        "BallTree",
        "NaN query is an error",
        ball.nearest_neighbor(&nan).is_err()
            && ball.k_nearest_neighbors(&nan, 3).is_err()
            && ball.points_within_radius(&nan, 1.0).is_err(),
    );
    check(
        "KdTree",
        "infinite query is an error",
        kd.nearest_neighbor(&inf).is_err(),
    );
    check(
        "KdTree",
        "NaN radius is an error",
        kd.points_within_radius(&q, f64::NAN).is_err(),
    );
    check(
        "BallTree",
        "NaN radius is an error",
        ball.points_within_radius(&q, f64::NAN).is_err(),
    );
    check(
        "KdTree",
        "negative radius is an error",
        kd.points_within_radius(&q, -1.0).is_err(),
    );
    check(
        "BallTree",
        "negative radius is an error",
        ball.points_within_radius(&q, -1.0).is_err(),
    );
    check(
        "KdTree",
        "NaN max_distance is an error",
        kd.k_nearest_neighbors_optimized(&q, 3, Some(f64::NAN))
            .is_err(),
    );
    check(
        "BallTree",
        "NaN max_distance is an error",
        ball.k_nearest_neighbors_optimized(&q, 3, Some(f64::NAN))
            .is_err(),
    );
    check(
        "KdTree",
        "radius infinity returns every point",
        kd.points_within_radius(&q, f64::INFINITY)
            .map(|v| v.len() == 40)
            .unwrap_or(false),
    );
    check(
        "KdTree",
        "wrong dimension is an error",
        kd.nearest_neighbor(&[0.1]).is_err(),
    );
    check(
        "BallTree",
        "wrong dimension is an error",
        ball.nearest_neighbor(&[0.1]).is_err(),
    );
    let mut with_nan = data.array();
    with_nan[[3, 1]] = f64::NAN;
    check(
        "KdTree",
        "NaN in the data is an error",
        KdTree::new(with_nan.clone()).is_err(),
    );
    check(
        "BallTree",
        "NaN in the data is an error",
        BallTree::new(with_nan.clone()).is_err(),
    );
    let mut with_inf = data.array();
    with_inf[[3, 1]] = f64::INFINITY;
    check(
        "KdTree",
        "infinity in the data is an error",
        KdTree::new(with_inf.clone()).is_err(),
    );
    check(
        "KdTree",
        "leaf size 0 is an error",
        KdTree::with_leaf_size(data.array(), 0).is_err(),
    );
    check(
        "BallTree",
        "leaf size 0 is an error",
        BallTree::with_leafsize(data.array(), 0).is_err(),
    );
    check(
        "KdTree",
        "zero-dimensional points are an error",
        KdTree::new(Array2::<f64>::zeros((3, 0))).is_err(),
    );
    check(
        "KdTree",
        "bad scales are an error",
        KdTree::with_scaling(data.array(), 4, Metric::Euclidean, &[1.0, 0.0]).is_err()
            && KdTree::with_scaling(data.array(), 4, Metric::Euclidean, &[1.0, f64::NAN]).is_err()
            && KdTree::with_scaling(data.array(), 4, Metric::Euclidean, &[1.0]).is_err(),
    );
    check(
        "KdTree",
        "bad Minkowski exponent is an error",
        KdTree::with_metric(data.array(), 4, Metric::Minkowski(0.0)).is_err()
            && KdTree::with_metric(data.array(), 4, Metric::Minkowski(f64::NAN)).is_err(),
    );
    // radius zero: the points that coincide with the query
    let at_point = data.point(5).to_vec();
    check(
        "KdTree",
        "radius 0 finds the coinciding point",
        kd.points_within_radius(&at_point, 0.0)
            .map(|v| v == vec![(5, 0.0)])
            .unwrap_or(false),
    );
    check(
        "BallTree",
        "radius 0 finds the coinciding point",
        ball.points_within_radius(&at_point, 0.0)
            .map(|v| v == vec![(5, 0.0)])
            .unwrap_or(false),
    );
    check(
        "KdTree",
        "radius 0 away from the data is empty",
        kd.points_within_radius(&q, 0.0)
            .map(|v| v.is_empty())
            .unwrap_or(false),
    );
    // Fortran-order points and strided queries
    let fortran = {
        let mut a = Array2::<f64>::zeros((40, 2).f());
        a.assign(&data.array());
        a
    };
    let kd_f = KdTree::new(fortran.view()).expect("kd from Fortran order");
    check(
        "KdTree",
        "Fortran-order points give the same tree answers",
        kd_f.k_nearest_neighbors(&q, 9).ok() == kd.k_nearest_neighbors(&q, 9).ok(),
    );
    let strided =
        Array2::from_shape_vec((2, 3), vec![0.3, 9.0, 9.0, 0.7, 9.0, 9.0]).expect("shape");
    let column = strided.column(0); // not contiguous in memory? (stride 3) -> a strided view
    check(
        "KdTree",
        "strided query view (radius_neighbors_view)",
        kd.radius_neighbors_view(&column, 0.2).ok() == kd.points_within_radius(&q, 0.2).ok(),
    );
    check(
        "KdTree",
        "strided query view (query_nearest)",
        kd.query_nearest(&column, 4).map(|a| a.to_vec()).ok()
            == kd
                .k_nearest_neighbors(&q, 4)
                .map(|v| v.iter().map(|x| x.0).collect())
                .ok(),
    );
    check(
        "BallTree",
        "strided query view (radius_neighbors_view)",
        ball.radius_neighbors_view(&column, 0.2).ok() == ball.points_within_radius(&q, 0.2).ok(),
    );
    // OptimizedSpatialSearch with strided query rows
    let rows_f = {
        let mut a = Array2::<f64>::zeros((3, 2).f());
        for i in 0..3 {
            a[[i, 0]] = 0.1 * (i as f64 + 1.0);
            a[[i, 1]] = 0.2 * (i as f64 + 1.0);
        }
        a
    };
    check(
        "OptimizedSpatialSearch<KdTree>",
        "Fortran-order query matrix does not panic",
        catch_unwind(AssertUnwindSafe(|| {
            kd.batch_k_nearest_neighbors(&rows_f.view(), 3)
                .map(|r| r.len())
        }))
        .map(|r| r.ok() == Some(3))
        .unwrap_or(false),
    );
    check(
        "OptimizedSpatialSearch<BallTree>",
        "Fortran-order query matrix does not panic",
        catch_unwind(AssertUnwindSafe(|| {
            ball.batch_k_nearest_neighbors(&rows_f.view(), 3)
                .map(|r| r.len())
        }))
        .map(|r| r.ok() == Some(3))
        .unwrap_or(false),
    );
    check(
        "OptimizedSpatialSearch<KdTree>",
        "multi_radius with a negative radius is an error",
        kd.multi_radius_search(&q, &[0.1, -0.1]).is_err(),
    );

    // --- approximate ball tree search
    for budget in [0usize, 1, 5, 17, 100, 1000] {
        let o = ball.approximate_k_nearest_neighbors(&q, 5, budget);
        let all = brute_sorted(&data, &q, Mode::Euclid);
        let ok = match o {
            Ok(v) => {
                v.len() <= 5
                    && (budget >= 40 || v.len() <= budget)
                    && v.iter()
                        .all(|g| all.iter().any(|a| a.0 == g.0 && same_bits(a.1, g.1)))
                    && v.windows(2).all(|w| (w[0].1, w[0].0) < (w[1].1, w[1].0))
                    && (budget < 40 || v == all[..5].to_vec())
                    && (budget != 0 || v.is_empty())
            }
            Err(_) => false,
        };
        check(
            "BallTree",
            &format!("approximate_k_nearest_neighbors with budget {budget}"),
            ok,
        );
    }

    // --- GpuKdTree
    let gpu = GpuKdTree::new(data.rows()).expect("gpu");
    let gpu_empty = GpuKdTree::new(Vec::new()).expect("empty gpu");
    check(
        "GpuKdTree",
        "empty tree: knn is empty",
        gpu_empty
            .knn(&[], 3)
            .map(|r| r.indices.is_empty())
            .unwrap_or(false),
    );
    check(
        "GpuKdTree",
        "k = 0 is empty",
        gpu.knn(&q, 0)
            .map(|r| r.indices.is_empty())
            .unwrap_or(false),
    );
    check(
        "GpuKdTree",
        "k > n returns n points",
        gpu.knn(&q, 1000)
            .map(|r| r.indices.len() == 40)
            .unwrap_or(false),
    );
    check(
        "GpuKdTree",
        "NaN query is an error",
        gpu.knn(&nan, 3).is_err() && gpu.knn_batch(&[nan.to_vec()], 3).is_err(),
    );
    check(
        "GpuKdTree",
        "NaN in the data is an error",
        GpuKdTree::new(vec![vec![0.0, f64::NAN], vec![1.0, 1.0]]).is_err(),
    );
    check(
        "GpuKdTree",
        "ragged points are an error",
        GpuKdTree::new(vec![vec![0.0, 1.0], vec![1.0]]).is_err(),
    );
    check(
        "GpuKdTree",
        "wrong query dimension is an error",
        gpu.knn(&[0.1], 3).is_err(),
    );
    check(
        "GpuKdTree",
        "knn_auto_dispatch with no queries",
        knn_auto_dispatch(&gpu, &[], 3, &KdTreeConfig::default())
            .map(|r| r.results.is_empty() && r.gpu_fallback_reason.is_none())
            .unwrap_or(false),
    );

    // --- enhanced searcher
    let mut s = EnhancedNearestNeighborSearcher::new(
        data.array(),
        IndexType::KdTree,
        SearchConfig::default(),
    )
    .expect("searcher");
    check(
        "Searcher",
        "NaN query is an error",
        s.k_nearest_neighbors(&ArrayView1::from(&nan[..]), 3)
            .is_err()
            && s.radius_neighbors(&ArrayView1::from(&nan[..]), 1.0)
                .is_err(),
    );
    check(
        "Searcher",
        "wrong query dimension is an error (no panic)",
        catch_unwind(AssertUnwindSafe(|| {
            s.k_nearest_neighbors(&ArrayView1::from(&[0.1][..]), 3)
                .is_err()
        }))
        .unwrap_or(false),
    );
    check(
        "Searcher",
        "negative and NaN radius are errors",
        s.radius_neighbors(&ArrayView1::from(&q[..]), -1.0).is_err()
            && s.radius_neighbors(&ArrayView1::from(&q[..]), f64::NAN)
                .is_err(),
    );
    check(
        "Searcher",
        "k = 0 is empty",
        s.k_nearest_neighbors(&ArrayView1::from(&q[..]), 0)
            .map(|v| v.is_empty())
            .unwrap_or(false),
    );
    check(
        "Searcher",
        "radius 0 finds the coinciding point",
        s.radius_neighbors(&ArrayView1::from(&at_point[..]), 0.0)
            .map(|v| v == vec![(5, 0.0)])
            .unwrap_or(false),
    );
    check(
        "Searcher",
        "NaN in the data is an error",
        EnhancedNearestNeighborSearcher::new(
            with_nan.clone(),
            IndexType::BruteForce,
            SearchConfig::default(),
        )
        .is_err(),
    );
    check(
        "Searcher",
        "zero points is an error",
        EnhancedNearestNeighborSearcher::new(
            Array2::<f64>::zeros((0, 2)),
            IndexType::BruteForce,
            SearchConfig::default(),
        )
        .is_err(),
    );
    check(
        "Searcher",
        "batch with the wrong dimension is an error",
        s.batch_k_nearest_neighbors(&Array2::<f64>::zeros((12, 3)).view(), 2)
            .is_err(),
    );
    check(
        "KdTreeIndex",
        "NaN data is an error",
        KdTreeIndex::new(&with_nan).is_err(),
    );
    check(
        "BallTreeIndex",
        "NaN data is an error",
        BallTreeIndex::new(&with_nan).is_err(),
    );
    check(
        "LSHIndex",
        "NaN data is an error",
        LSHIndex::new(&with_nan, &SearchConfig::default()).is_err(),
    );

    report.print_and_assert("edge cases");
}

#[cfg(feature = "simd")]
#[test]
fn simd_functions_edge_cases() {
    use scirs2_interpolate::spatial::simd_enhancements::AdvancedSimdOps as Ops;
    let data = halton_data(40, 5);
    let pts = data.array();
    let q = data.point(3).to_vec();
    let qv = ArrayView1::from(&q[..]);
    let knn = |k: usize| Ops::simd_single_knn(&pts.view(), &qv, k).expect("finite input");
    assert!(knn(0).is_empty());
    assert_eq!(knn(1000).len(), 40);
    assert_eq!(knn(3)[0], (3, 0.0));
    // chunk size zero is treated as one
    assert_eq!(
        Ops::streaming_knn(&pts.view(), &qv, 4, 0).expect("finite input"),
        knn(4)
    );
    // no points
    let none = Array2::<f64>::zeros((0, 5));
    assert!(Ops::simd_single_knn(&none.view(), &qv, 3)
        .expect("no points")
        .is_empty());
    assert!(Ops::simd_range_search(&none.view(), &qv, 1.0)
        .expect("no points")
        .is_empty());
    // a negative squared radius selects nothing; radius 0 the coinciding point
    assert!(Ops::simd_range_search(&pts.view(), &qv, -1.0)
        .expect("negative radius")
        .is_empty());
    assert_eq!(
        Ops::simd_range_search(&pts.view(), &qv, 0.0).expect("zero radius"),
        vec![(3, 0.0)]
    );
}

/// Every argument error of the SIMD functions is an `Err`, never a panic and never a wrong
/// answer: NaN / infinite coordinates in the query and in the data, dimension mismatches, a NaN
/// radius; the same for the batch functions.
#[cfg(feature = "simd")]
#[test]
fn simd_functions_report_argument_errors() {
    use scirs2_interpolate::error::InterpolateError;
    use scirs2_interpolate::spatial::simd_enhancements::AdvancedSimdOps as Ops;
    // dimensions 3 (scalar path) and 5 (SIMD filter path)
    for dim in [3usize, 5] {
        let data = halton_data(40, dim);
        let pts = data.array();
        let good = data.point(3).to_vec();
        let good_v = ArrayView1::from(&good[..]);
        let queries = Array2::from_shape_fn((6, dim), |(i, j)| (i * dim + j) as f64 * 0.01);

        for bad in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            // bad query coordinate
            let mut bq = good.clone();
            bq[dim - 1] = bad;
            let bqv = ArrayView1::from(&bq[..]);
            let name = format!("dim {dim}, bad value {bad}");
            let is_invalid = |r: Result<_, InterpolateError>, what: &str| match r {
                Err(InterpolateError::InvalidValue(_)) => {}
                Err(e) => panic!("{name}: {what}: wrong error kind {e}"),
                Ok(_) => panic!("{name}: {what}: accepted a non-finite coordinate"),
            };
            is_invalid(
                Ops::simd_single_knn(&pts.view(), &bqv, 3).map(|_| ()),
                "knn query",
            );
            is_invalid(
                Ops::streaming_knn(&pts.view(), &bqv, 3, 8).map(|_| ()),
                "streaming query",
            );
            is_invalid(
                Ops::simd_range_search(&pts.view(), &bqv, 3.0).map(|_| ()),
                "range query",
            );
            // bad data coordinate (even one far from the query)
            let mut bad_pts = pts.clone();
            bad_pts[[17, 0]] = bad;
            is_invalid(
                Ops::simd_single_knn(&bad_pts.view(), &good_v, 3).map(|_| ()),
                "knn data",
            );
            is_invalid(
                Ops::streaming_knn(&bad_pts.view(), &good_v, 3, 8).map(|_| ()),
                "streaming data",
            );
            is_invalid(
                Ops::simd_range_search(&bad_pts.view(), &good_v, 3.0).map(|_| ()),
                "range data",
            );
            is_invalid(
                Ops::adaptive_simd_strategy(&bad_pts.view(), &queries.view(), 3).map(|_| ()),
                "adaptive data",
            );
            let mut bad_queries = queries.clone();
            bad_queries[[4, 1]] = bad;
            is_invalid(
                Ops::adaptive_simd_strategy(&pts.view(), &bad_queries.view(), 3).map(|_| ()),
                "adaptive query",
            );
            #[cfg(feature = "parallel")]
            {
                is_invalid(
                    Ops::parallel_batch_knn(&bad_pts.view(), &queries.view(), 3).map(|_| ()),
                    "parallel data",
                );
                is_invalid(
                    Ops::parallel_batch_knn(&pts.view(), &bad_queries.view(), 3).map(|_| ()),
                    "parallel query",
                );
            }
        }

        // NaN radius
        assert!(matches!(
            Ops::simd_range_search(&pts.view(), &good_v, f64::NAN),
            Err(InterpolateError::InvalidValue(_))
        ));
        // dimension mismatch
        let short = &good[..dim - 1];
        let short_v = ArrayView1::from(short);
        assert!(matches!(
            Ops::simd_single_knn(&pts.view(), &short_v, 3),
            Err(InterpolateError::DimensionMismatch(_))
        ));
        assert!(matches!(
            Ops::streaming_knn(&pts.view(), &short_v, 3, 4),
            Err(InterpolateError::DimensionMismatch(_))
        ));
        assert!(matches!(
            Ops::simd_range_search(&pts.view(), &short_v, 1.0),
            Err(InterpolateError::DimensionMismatch(_))
        ));
        let wrong_cols = Array2::<f64>::zeros((6, dim + 1));
        assert!(matches!(
            Ops::adaptive_simd_strategy(&pts.view(), &wrong_cols.view(), 3),
            Err(InterpolateError::DimensionMismatch(_))
        ));
        assert!(matches!(
            Ops::vectorized_distance_matrix(&wrong_cols.view(), &pts.view()),
            Err(InterpolateError::DimensionMismatch(_))
        ));
        #[cfg(feature = "parallel")]
        assert!(matches!(
            Ops::parallel_batch_knn(&pts.view(), &wrong_cols.view(), 3),
            Err(InterpolateError::DimensionMismatch(_))
        ));

        // a batch without queries is fine whatever its column count
        let no_queries = Array2::<f64>::zeros((0, 0));
        assert!(
            Ops::adaptive_simd_strategy(&pts.view(), &no_queries.view(), 3)
                .expect("no queries")
                .is_empty()
        );
        // and the checks do not change valid answers
        let batch = Ops::adaptive_simd_strategy(&pts.view(), &queries.view(), 3).expect("valid");
        for (i, row) in batch.iter().enumerate() {
            let single = Ops::simd_single_knn(&pts.view(), &queries.row(i), 3).expect("valid");
            assert_eq!(row, &single, "dim {dim} query {i}");
        }
    }
}

/// The searcher reads no clock: the timing statistics stay `None` until the caller hands over
/// a duration it measured itself, and the answers never depend on them.
#[test]
fn query_timing_is_supplied_by_the_caller_not_measured() {
    use std::time::Duration;
    let data = halton_data(60, 3);
    let q = data.point(7).to_vec();
    let qv = ArrayView1::from(&q[..]);
    let mut s = EnhancedNearestNeighborSearcher::new(
        data.array(),
        IndexType::KdTree,
        SearchConfig::default(),
    )
    .expect("searcher");
    let first = s.k_nearest_neighbors(&qv, 4).expect("query");
    let radius = s.radius_neighbors(&qv, 0.3).expect("radius query");
    assert_eq!(s.stats().total_queries, 2);
    assert_eq!(s.stats().total_query_time_us, None);
    assert_eq!(s.stats().timed_queries, 0);
    assert_eq!(s.average_query_time_us(), None);

    s.record_query_time(Duration::from_micros(300), 2);
    s.record_query_time(Duration::from_micros(100), 2);
    assert_eq!(s.stats().total_query_time_us, Some(400));
    assert_eq!(s.stats().timed_queries, 4);
    assert_eq!(s.average_query_time_us(), Some(100.0));

    // recording a time changes no answer
    s.clear_cache();
    assert_eq!(s.k_nearest_neighbors(&qv, 4).expect("query"), first);
    assert_eq!(s.radius_neighbors(&qv, 0.3).expect("radius query"), radius);
}

/// `knn_auto_dispatch` reports the back end that answered; below the (default) thresholds and
/// without a GPU back end that is the CPU, with no fallback reason.
#[test]
fn knn_auto_dispatch_reports_the_backend() {
    use scirs2_interpolate::gpu_kdtree::KnnBackend;
    let data = halton_data(50, 3);
    let pts: Vec<Vec<f64>> = (0..data.n()).map(|i| data.point(i).to_vec()).collect();
    let tree = GpuKdTree::new(pts).expect("tree");
    let queries = vec![data.point(2).to_vec(), data.point(9).to_vec()];
    let outcome = knn_auto_dispatch(&tree, &queries, 3, &KdTreeConfig::default()).expect("query");
    assert_eq!(outcome.backend, KnnBackend::Cpu);
    assert!(outcome.gpu_fallback_reason.is_none());
    assert_eq!(outcome.results.len(), 2);
    assert_eq!(outcome.results[0].indices[0], 2);
    assert_eq!(outcome.results[1].indices[0], 9);
}
