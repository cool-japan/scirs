//! Library code must never write process environment variables.
//!
//! The backend is pure Rust (OxiBLAS); nothing reads `OMP_NUM_THREADS` and
//! friends, and `std::env::set_var` is unsound in multi-threaded processes
//! (and aborts on `wasm32-unknown-unknown`). Each test records the affected
//! variables, exercises one group of public entry points with `workers`
//! set, and asserts the environment is untouched.

use scirs2_core::ndarray::{array, Array1, Array2};
use scirs2_linalg::parallel::affinity::{AffinityManager, AffinityStrategy, CoreAffinity};
use scirs2_linalg::parallel::numa::NumaTopology;
use scirs2_linalg::parallel::thread_pool::{
    initialize_global_pool, AdaptiveThreadPool, ThreadPoolManager, ThreadPoolProfile,
};
use scirs2_linalg::parallel::{
    configure_workers, get_global_workers, set_global_workers, WorkerConfig,
};
use scirs2_linalg::{cholesky, eigh, inv, lstsq, lu, qr, solve, solve_multiple, svd};
use std::ffi::OsString;
use std::sync::Mutex;

const VARS: [&str; 6] = [
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
    "GOMP_CPU_AFFINITY",
    "KMP_AFFINITY",
    "NUMA_NODE_HINT",
    "THREAD_AFFINITY_MASK",
];

/// Serialises the tests so a failure is attributable to a single group.
static LOCK: Mutex<()> = Mutex::new(());

fn snapshot() -> Vec<Option<OsString>> {
    VARS.iter().map(std::env::var_os).collect()
}

fn assert_env_unchanged(before: &[Option<OsString>], what: &str) {
    let after = snapshot();
    for (i, name) in VARS.iter().enumerate() {
        assert_eq!(
            before[i], after[i],
            "{what} modified environment variable {name}"
        );
    }
}

fn spd() -> Array2<f64> {
    array![[4.0, 2.0, 0.6], [2.0, 5.0, 1.0], [0.6, 1.0, 3.0]]
}

fn large_spd(n: usize) -> Array2<f64> {
    let mut a = Array2::<f64>::zeros((n, n));
    for i in 0..n {
        for j in 0..n {
            a[[i, j]] = 1.0 / (1.0 + (i as f64 - j as f64).abs());
        }
        a[[i, i]] += n as f64;
    }
    a
}

#[test]
fn decompositions_do_not_touch_env() {
    let _guard = LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let before = snapshot();
    let a = spd();
    cholesky(&a.view(), Some(2)).expect("cholesky");
    lu(&a.view(), Some(2)).expect("lu");
    qr(&a.view(), Some(2)).expect("qr");
    svd(&a.view(), false, Some(2)).expect("svd");
    // Above 100 rows with workers > 1 (the multi-threaded path).
    let big = large_spd(120);
    cholesky(&big.view(), Some(2)).expect("cholesky (120x120)");
    lu(&big.view(), Some(2)).expect("lu (120x120)");
    qr(&big.view(), Some(2)).expect("qr (120x120)");
    svd(&big.view(), false, Some(2)).expect("svd (120x120)");
    eigh(&big.view(), Some(2)).expect("eigh (120x120)");
    assert_env_unchanged(&before, "decomposition functions");
}

#[test]
fn solvers_do_not_touch_env() {
    let _guard = LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let before = snapshot();
    let a = large_spd(6);
    let b = array![1.0, 2.0, 3.0, 4.0, 5.0, 6.0];
    solve(&a.view(), &b.view(), Some(2)).expect("solve");
    lstsq(&a.view(), &b.view(), Some(2)).expect("lstsq");
    let bm = Array2::<f64>::ones((6, 2));
    solve_multiple(&a.view(), &bm.view(), Some(2)).expect("solve_multiple");
    // Above 100 rows with workers > 1 (the multi-threaded path).
    let big = large_spd(120);
    let big_b = Array1::from_shape_fn(120, |i| i as f64);
    solve(&big.view(), &big_b.view(), Some(2)).expect("solve (120x120)");
    lstsq(&big.view(), &big_b.view(), Some(2)).expect("lstsq (120x120)");
    let big_bm = Array2::<f64>::ones((120, 3));
    solve_multiple(&big.view(), &big_bm.view(), Some(2)).expect("solve_multiple (120x120)");
    inv(&big.view(), Some(2)).expect("inv (120x120)");
    assert_env_unchanged(&before, "solver functions");
}

#[test]
fn lowrank_does_not_touch_env() {
    let _guard = LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let before = snapshot();
    let a = large_spd(12);
    // Results are irrelevant here (some are randomized); only the
    // environment side effects are under test.
    let _ = scirs2_linalg::lowrank::randomized_svd(&a.view(), 3, Some(2), Some(1), Some(2));
    let _ = scirs2_linalg::lowrank::truncated_svd(&a.view(), 3, Some(2));
    let _ = scirs2_linalg::lowrank::pca(&a.view(), 3, Some(2));
    let _ = scirs2_linalg::lowrank::nmf(&a.view(), 3, Some(5), None, Some(2));
    let _ = scirs2_linalg::lowrank::cur_decomposition(&a.view(), 3, Some(2), Some(2));
    // Above 100 rows with workers > 1 (the multi-threaded path).
    let big = large_spd(120);
    let _ = scirs2_linalg::lowrank::randomized_svd(&big.view(), 5, Some(5), Some(1), Some(2));
    let _ = scirs2_linalg::lowrank::truncated_svd(&big.view(), 5, Some(2));
    let _ = scirs2_linalg::lowrank::pca(&big.view(), 5, Some(2));
    let _ = scirs2_linalg::lowrank::cur_decomposition(&big.view(), 5, Some(5), Some(2));
    assert_env_unchanged(&before, "low-rank functions");
}

#[test]
fn global_workers_do_not_touch_env() {
    let _guard = LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let before = snapshot();
    set_global_workers(Some(3));
    assert_eq!(get_global_workers(), Some(3));
    assert_eq!(configure_workers(None), Some(3));
    assert_eq!(configure_workers(Some(2)), Some(2));
    WorkerConfig::new().with_workers(2).apply();
    set_global_workers(None);
    assert_eq!(get_global_workers(), None);
    assert_eq!(configure_workers(None), None);
    assert_env_unchanged(&before, "global worker configuration");
}

#[test]
fn thread_pool_does_not_touch_env() {
    let _guard = LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let before = snapshot();
    // The global rayon pool can only be built once per process; a second
    // attempt returns Err, which is irrelevant here.
    let _ = ThreadPoolManager::new()
        .with_profile(ThreadPoolProfile::Custom(2))
        .initialize();
    let _ = initialize_global_pool(ThreadPoolProfile::Custom(2));
    let pool = AdaptiveThreadPool::new(1, 8);
    pool.adapt(0.95);
    pool.adapt(0.1);
    assert_env_unchanged(&before, "thread pool configuration");
}

#[test]
fn affinity_does_not_touch_env() {
    let _guard = LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let before = snapshot();
    let topology = NumaTopology::detect();
    let manager = AffinityManager::new(AffinityStrategy::Pinned, topology.clone());
    let mut affinity = CoreAffinity::cores(vec![0, 1]);
    affinity.numa_node = Some(0);
    let _ = manager.apply_current_thread_affinity(&affinity);
    for assignment in manager.generate_assignments(2) {
        let _ = manager.apply_current_thread_affinity(&assignment);
    }
    let _ = manager.apply_current_thread_affinity(&CoreAffinity::numa_node(0, &topology));
    assert_env_unchanged(&before, "affinity configuration");
}
