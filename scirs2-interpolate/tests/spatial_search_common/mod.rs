//! Shared harness of the spatial search tests: deterministic data sets, the brute-force
//! reference, the comparison rules and the per-structure bookkeeping (see
//! `tests/spatial_search_bruteforce.rs` for the contract that is tested).
#![allow(dead_code)]

use scirs2_core::ndarray::{Array2, ArrayView1};
use std::collections::BTreeMap;
use std::panic::{catch_unwind, AssertUnwindSafe};

// ---------------------------------------------------------------------------------------------
// deterministic data
// ---------------------------------------------------------------------------------------------

pub const PRIMES: [usize; 8] = [2, 3, 5, 7, 11, 13, 17, 19];

pub fn halton(mut index: usize, base: usize) -> f64 {
    let mut f = 1.0;
    let mut r = 0.0;
    while index > 0 {
        f /= base as f64;
        r += f * (index % base) as f64;
        index /= base;
    }
    r
}

#[derive(Clone)]
pub struct Data {
    pub name: String,
    pub dim: usize,
    pub flat: Vec<f64>,
}

impl Data {
    pub fn n(&self) -> usize {
        self.flat.len() / self.dim
    }
    pub fn point(&self, i: usize) -> &[f64] {
        &self.flat[i * self.dim..(i + 1) * self.dim]
    }
    pub fn array(&self) -> Array2<f64> {
        Array2::from_shape_vec((self.n(), self.dim), self.flat.clone()).expect("shape")
    }
    pub fn rows(&self) -> Vec<Vec<f64>> {
        (0..self.n()).map(|i| self.point(i).to_vec()).collect()
    }
}

pub fn halton_data(n: usize, dim: usize) -> Data {
    let mut flat = Vec::with_capacity(n * dim);
    for i in 0..n {
        for &base in PRIMES.iter().take(dim) {
            flat.push(halton(i + 1, base));
        }
    }
    Data {
        name: format!("halton d={dim} n={n}"),
        dim,
        flat,
    }
}

pub fn lattice_data(dim: usize, side: usize) -> Data {
    let n = side.pow(dim as u32);
    let mut flat = Vec::with_capacity(n * dim);
    for i in 0..n {
        let mut rest = i;
        let mut coords = vec![0.0; dim];
        for d in (0..dim).rev() {
            coords[d] = (rest % side) as f64;
            rest /= side;
        }
        flat.extend_from_slice(&coords);
    }
    Data {
        name: format!("lattice d={dim} side={side}"),
        dim,
        flat,
    }
}

pub fn duplicated_data(n: usize, dim: usize, copies: usize) -> Data {
    let base = halton_data(n, dim);
    let mut flat = Vec::new();
    for i in 0..n {
        for _ in 0..copies {
            flat.extend_from_slice(base.point(i));
        }
    }
    Data {
        name: format!("duplicated d={dim} n={n}x{copies}"),
        dim,
        flat,
    }
}

pub fn identical_data(n: usize, dim: usize) -> Data {
    let mut flat = Vec::new();
    for _ in 0..n {
        for d in 0..dim {
            flat.push(0.25 * (d as f64 + 1.0));
        }
    }
    Data {
        name: format!("identical d={dim} n={n}"),
        dim,
        flat,
    }
}

pub fn clustered_data(n: usize, dim: usize) -> Data {
    let mut flat = Vec::new();
    for i in 0..n {
        let c = i % 4;
        for d in 0..dim {
            let centre = 100.0 * halton(c + 1, PRIMES[d]);
            flat.push(centre + 1e-3 * halton(i + 1, PRIMES[(d + 3) % 8]));
        }
    }
    Data {
        name: format!("clustered d={dim} n={n}"),
        dim,
        flat,
    }
}

pub fn collinear_data(n: usize, dim: usize) -> Data {
    let mut flat = Vec::new();
    for i in 0..n {
        let t = 10.0 * halton(i + 1, 2);
        for d in 0..dim {
            flat.push(1.0 + t * (d as f64 + 1.0));
        }
    }
    Data {
        name: format!("collinear d={dim} n={n}"),
        dim,
        flat,
    }
}

/// Every data set of the exactness sweep.
pub fn all_datasets() -> Vec<Data> {
    let mut out = Vec::new();
    for dim in 1..=8 {
        for &n in &[1usize, 2, 3, 17, 64, 1000, 5000] {
            out.push(halton_data(n, dim));
        }
    }
    for &(dim, side) in &[(1, 30), (2, 7), (2, 32), (3, 4), (3, 10), (4, 3), (5, 3)] {
        out.push(lattice_data(dim, side));
    }
    for &(n, dim) in &[(17, 2), (300, 3), (200, 5)] {
        out.push(duplicated_data(n, dim, 3));
    }
    for &(n, dim) in &[(200, 2), (1000, 3), (1000, 6)] {
        out.push(clustered_data(n, dim));
    }
    for &(n, dim) in &[(100, 1), (1000, 2), (1000, 3), (100, 8)] {
        out.push(collinear_data(n, dim));
    }
    out
}

/// Data sets with many copies of one point (they used to send the ball tree into endless
/// recursion, so they have their own tests).
pub fn identical_datasets() -> Vec<Data> {
    let mut out = Vec::new();
    for &(n, dim) in &[(7, 1), (50, 2), (50, 3), (400, 2)] {
        out.push(identical_data(n, dim));
    }
    out
}

/// The data sets that get every leaf size from 1 to 40 (the others get a spread of them, to
/// keep the run time of one test below a minute).
pub fn full_leaf_sweep(data: &Data) -> bool {
    data.n() <= 64
        || data.name == "halton d=2 n=1000"
        || data.name == "lattice d=3 side=10"
        || data.name == "duplicated d=3 n=300x3"
        || data.name == "collinear d=3 n=1000"
}

/// Leaf sizes used for a data set.
pub fn leaf_sizes(data: &Data) -> Vec<usize> {
    if full_leaf_sweep(data) {
        (1..=40).collect()
    } else if data.n() <= 1100 {
        vec![1, 2, 3, 5, 8, 10, 16, 25, 40]
    } else {
        vec![1, 10, 40]
    }
}

/// `SCIRS2_FULL_SWEEP` set (any value): run the tests that have a reduced default mode with
/// their full sizes (all leaf sizes, all radii).
pub fn full_sweep() -> bool {
    std::env::var_os("SCIRS2_FULL_SWEEP").is_some()
}

/// Reduced default mode of the slow sweeps (deterministic, no sampling): the leaf sizes that
/// `full` lists, thinned as follows.
///
/// * a leaf size larger than the number of points builds the same one-leaf tree as the
///   smallest such size, so of those only the smallest one and the largest listed one are
///   kept (a single-leaf tree and the extreme size are still exercised);
/// * with `rotation > 1` the data set number `index` of the group gets only the sizes with
///   `size % rotation == index % rotation` plus a fixed spread (1, 2, 3, 5, 8, 10, 16, 25, 40),
///   so every size of the full list is still used on at least one data set of the group when
///   the group has `rotation` or more data sets.
pub fn reduce_leaves(data: &Data, index: usize, full: &[usize], rotation: usize) -> Vec<usize> {
    let n = data.n();
    let largest = full.iter().copied().max().unwrap_or(0);
    let first_above = full.iter().copied().filter(|&l| l >= n).min();
    let spread = [1usize, 2, 3, 5, 8, 10, 16, 25, 40];
    full.iter()
        .copied()
        .filter(|&l| l <= n || Some(l) == first_above || l == largest)
        .filter(|&l| {
            rotation <= 1 || l % rotation == index % rotation || spread.contains(&l) || l == largest
        })
        .collect()
}

#[derive(Clone, Copy, Debug)]
pub enum Group {
    Small,
    HaltonLowDim,
    HaltonHighDim,
    OtherFull,
    OtherRest,
    Big,
}

pub fn in_group(g: Group, d: &Data) -> bool {
    let halton = d.name.starts_with("halton");
    match g {
        Group::Small => d.n() <= 64,
        Group::HaltonLowDim => halton && d.n() > 64 && d.n() <= 1100 && d.dim <= 4,
        Group::HaltonHighDim => halton && d.n() > 64 && d.n() <= 1100 && d.dim > 4,
        Group::OtherFull => !halton && d.n() > 64 && d.n() <= 1100 && full_leaf_sweep(d),
        Group::OtherRest => !halton && d.n() > 64 && d.n() <= 1100 && !full_leaf_sweep(d),
        Group::Big => d.n() > 1100,
    }
}

// ---------------------------------------------------------------------------------------------
// brute force
// ---------------------------------------------------------------------------------------------

/// Squared Euclidean distance, summed sequentially in coordinate order.
pub fn dist_sq(a: &[f64], b: &[f64]) -> f64 {
    let mut s = 0.0;
    for k in 0..a.len() {
        let d = a[k] - b[k];
        s += d * d;
    }
    s
}

#[derive(Clone, Copy, PartialEq, Debug)]
pub enum Mode {
    /// reported distance = sqrt(sum)
    Euclid,
    /// reported distance = sum
    Squared,
}

pub fn reported(sum: f64, mode: Mode) -> f64 {
    match mode {
        Mode::Euclid => sum.sqrt(),
        Mode::Squared => sum,
    }
}

/// All `(index, distance)` of `data` to `q` ordered by `(distance, index)`.
pub fn brute_sorted(data: &Data, q: &[f64], mode: Mode) -> Vec<(usize, f64)> {
    let mut v: Vec<(usize, f64)> = (0..data.n())
        .map(|i| (i, reported(dist_sq(data.point(i), q), mode)))
        .collect();
    v.sort_by(|a, b| a.1.partial_cmp(&b.1).expect("finite").then(a.0.cmp(&b.0)));
    v
}

pub struct RefQuery {
    pub kind: &'static str,
    pub q: Vec<f64>,
    pub euclid: Vec<(usize, f64)>,
    pub squared: Vec<(usize, f64)>,
}

impl RefQuery {
    pub fn sorted(&self, mode: Mode) -> &Vec<(usize, f64)> {
        match mode {
            Mode::Euclid => &self.euclid,
            Mode::Squared => &self.squared,
        }
    }
}

pub fn bbox(data: &Data) -> (Vec<f64>, Vec<f64>) {
    let mut lo = vec![f64::INFINITY; data.dim];
    let mut hi = vec![f64::NEG_INFINITY; data.dim];
    for i in 0..data.n() {
        for d in 0..data.dim {
            lo[d] = lo[d].min(data.point(i)[d]);
            hi[d] = hi[d].max(data.point(i)[d]);
        }
    }
    (lo, hi)
}

/// Query points of the four families (at data points, near them, far outside, exact ties).
pub fn make_queries(data: &Data) -> Vec<RefQuery> {
    let n = data.n();
    let dim = data.dim;
    let (lo, hi) = bbox(data);
    let extent: Vec<f64> = (0..dim)
        .map(|d| {
            let e = hi[d] - lo[d];
            if e > 0.0 {
                e
            } else {
                1.0
            }
        })
        .collect();
    let mut qs: Vec<(&'static str, Vec<f64>)> = Vec::new();
    let picks: Vec<usize> = {
        let mut p = vec![0, n / 3, (2 * n) / 3, n - 1];
        p.dedup();
        p
    };
    for &i in &picks {
        qs.push(("at-data", data.point(i).to_vec()));
    }
    for (j, &i) in picks.iter().enumerate() {
        let near: Vec<f64> = (0..dim)
            .map(|d| data.point(i)[d] + 2e-3 * extent[d] * (halton(j + 2, PRIMES[d]) - 0.5))
            .collect();
        qs.push(("near-data", near));
    }
    qs.push((
        "near-data",
        (0..dim)
            .map(|d| data.point(picks[0])[d] + 1e-12 * extent[0])
            .collect(),
    ));
    qs.push((
        "far-outside",
        (0..dim).map(|d| hi[d] + 10.0 * extent[d]).collect(),
    ));
    qs.push((
        "far-outside",
        (0..dim).map(|d| lo[d] - 1e3 * extent[d]).collect(),
    ));
    qs.push((
        "far-outside",
        (0..dim)
            .map(|d| {
                if d == 0 {
                    hi[d] + 5.0 * extent[d]
                } else {
                    0.5 * (lo[d] + hi[d])
                }
            })
            .collect(),
    ));
    // exact ties: midpoint of two data points, cell centre of a lattice, mean of the data
    if n >= 2 {
        qs.push((
            "tie",
            (0..dim)
                .map(|d| 0.5 * (data.point(0)[d] + data.point(1)[d]))
                .collect(),
        ));
    }
    qs.push(("tie", (0..dim).map(|d| lo[d] + 0.5).collect()));
    qs.push(("tie", (0..dim).map(|d| 0.5 * (lo[d] + hi[d])).collect()));
    qs.into_iter()
        .map(|(kind, q)| RefQuery {
            kind,
            euclid: brute_sorted(data, &q, Mode::Euclid),
            squared: brute_sorted(data, &q, Mode::Squared),
            q,
        })
        .collect()
}

/// Reduced default mode: of each query family (at-data, near-data, far-outside) every second
/// query is kept (and every query of a family with at most two); the exact ties are all kept.
pub fn reduce_queries(refs: Vec<RefQuery>) -> Vec<RefQuery> {
    let mut total: BTreeMap<&'static str, usize> = BTreeMap::new();
    for rq in &refs {
        *total.entry(rq.kind).or_default() += 1;
    }
    let mut seen: BTreeMap<&'static str, usize> = BTreeMap::new();
    refs.into_iter()
        .filter(|rq| {
            let position = seen.entry(rq.kind).or_default();
            let keep = rq.kind == "tie" || total[rq.kind] <= 2 || (*position).is_multiple_of(2);
            *position += 1;
            keep
        })
        .collect()
}

pub fn ks_for(n: usize) -> Vec<usize> {
    let mut ks = vec![0usize, 1, 3, 10, 17];
    if n <= 64 {
        ks.push(n);
        ks.push(n + 7);
    } else {
        ks.push(100);
    }
    ks.sort_unstable();
    ks.dedup();
    ks
}

/// Radii for a query: every one is the distance of some data point (boundary included) or a
/// value between two distances.
pub fn radii_for(sorted: &[(usize, f64)]) -> Vec<f64> {
    let n = sorted.len();
    // large data sets: radii that select up to a few hundred points (the answers of the
    // huge-radius queries are covered by the small sets)
    let mut js = if n <= 200 {
        vec![0usize, 1, 4, n / 8, n / 2, n - 1]
    } else {
        vec![0usize, 1, 4, 20, 100, 400]
    };
    js.retain(|&j| j < n);
    js.sort_unstable();
    js.dedup();
    let mut radii = Vec::new();
    for &j in &js {
        radii.push(sorted[j].1);
        if j + 1 < n {
            radii.push(0.5 * (sorted[j].1 + sorted[j + 1].1));
        }
    }
    radii.push(2.0 * sorted[n - 1].1 + 1.0);
    radii.retain(|&r| r > 0.0);
    radii.sort_by(|a, b| a.partial_cmp(b).expect("finite"));
    radii.dedup();
    radii
}

// ---------------------------------------------------------------------------------------------
// comparison and bookkeeping
// ---------------------------------------------------------------------------------------------

pub enum Outcome {
    Ok,
    /// the distances are bit-identical to the brute force, only the choice among equal distances
    /// differs
    TieOrder(String),
    Wrong(String),
    Error(String),
    Panic,
}

pub fn same_bits(a: f64, b: f64) -> bool {
    a.to_bits() == b.to_bits()
}

pub fn compare_knn(expected: &[(usize, f64)], got: &[(usize, f64)]) -> Outcome {
    if expected.len() != got.len() {
        return Outcome::Wrong(format!("length {} expected {}", got.len(), expected.len()));
    }
    let dist_ok = expected
        .iter()
        .zip(got.iter())
        .all(|(e, g)| same_bits(e.1, g.1));
    let idx_ok = expected.iter().zip(got.iter()).all(|(e, g)| e.0 == g.0);
    match (dist_ok, idx_ok) {
        (true, true) => Outcome::Ok,
        (true, false) => Outcome::TieOrder(format!(
            "indices {:?} expected {:?}",
            &got[..got.len().min(6)],
            &expected[..expected.len().min(6)]
        )),
        _ => Outcome::Wrong(format!(
            "got {:?} expected {:?}",
            &got[..got.len().min(6)],
            &expected[..expected.len().min(6)]
        )),
    }
}

pub fn compare_radius(sorted: &[(usize, f64)], r: f64, got: &[(usize, f64)]) -> Outcome {
    // `sorted` is ordered by distance, so the points within `r` are a prefix of it
    let cut = sorted.partition_point(|e| e.1 <= r);
    let expected = &sorted[..cut];
    let n = sorted.len();
    // the returned indices must be the expected ones as a multiset (counted per index; an
    // index outside 0..n can never be expected)
    let mut balance = vec![0i64; n];
    let mut want_dist = vec![f64::NAN; n];
    for e in expected {
        balance[e.0] += 1;
        want_dist[e.0] = e.1;
    }
    let mut same_set = got.len() == expected.len();
    for g in got {
        if g.0 < n {
            balance[g.0] -= 1;
        } else {
            same_set = false;
        }
    }
    if same_set {
        same_set = expected.iter().all(|e| balance[e.0] == 0)
            && got.iter().all(|g| g.0 < n && balance[g.0] == 0);
    }
    if !same_set {
        return Outcome::Wrong(format!(
            "radius {r:e}: {} points returned, {} expected",
            got.len(),
            expected.len()
        ));
    }
    // distances of the returned points must be bit-identical to the brute force
    for g in got {
        let want = want_dist[g.0];
        if !same_bits(want, g.1) {
            return Outcome::Wrong(format!(
                "radius {r:e}: point {} distance {:e} expected {:e}",
                g.0, g.1, want
            ));
        }
    }
    compare_knn(expected, got)
}

#[derive(Default, Clone)]
pub struct Tally {
    pub checks: u64,
    pub wrong: u64,
    pub tie_order: u64,
    pub errors: u64,
    pub panics: u64,
    pub inexact: u64,
    pub examples: Vec<String>,
}

#[derive(Default)]
pub struct Report {
    pub map: BTreeMap<String, Tally>,
    /// the test has a reduced default mode and a full one (`SCIRS2_FULL_SWEEP`)
    pub has_reduced_mode: bool,
    /// the reduced default mode is running
    pub reduced: bool,
}

impl Report {
    /// A report of a test that has a reduced default mode and a full one (`SCIRS2_FULL_SWEEP`).
    pub fn with_reduced_mode() -> Self {
        Report {
            has_reduced_mode: true,
            reduced: !full_sweep(),
            ..Report::default()
        }
    }

    pub fn mode_label(&self) -> &'static str {
        match (self.has_reduced_mode, self.reduced) {
            (false, _) => "full sweep (this test has no reduced mode)",
            (true, true) => "reduced default sweep (SCIRS2_FULL_SWEEP=1 runs the full one)",
            (true, false) => "FULL sweep (SCIRS2_FULL_SWEEP set)",
        }
    }

    pub fn record(&mut self, key: &str, outcome: Outcome, ctx: impl FnOnce() -> String) {
        let t = self.map.entry(key.to_string()).or_default();
        t.checks += 1;
        let note = |t: &mut Tally, what: &str, msg: String, ctx: String| {
            if t.examples.len() < 3 {
                t.examples.push(format!("[{what}] {ctx}: {msg}"));
            }
        };
        match outcome {
            Outcome::Ok => {}
            Outcome::TieOrder(m) => {
                t.tie_order += 1;
                note(t, "tie-order", m, ctx());
            }
            Outcome::Wrong(m) => {
                t.wrong += 1;
                note(t, "WRONG", m, ctx());
            }
            Outcome::Error(m) => {
                t.errors += 1;
                note(t, "error", m, ctx());
            }
            Outcome::Panic => {
                t.panics += 1;
                note(t, "panic", String::new(), ctx());
            }
        }
    }

    pub fn bad(&self) -> u64 {
        self.map
            .values()
            .map(|t| t.wrong + t.tie_order + t.errors + t.panics)
            .sum()
    }

    pub fn print_and_assert(&self, title: &str) {
        println!("=== {title} -- mode: {}", self.mode_label());
        println!(
            "{:<46} {:>8} {:>7} {:>9} {:>7} {:>7}",
            "structure :: query", "checks", "wrong", "tie-order", "errors", "panics"
        );
        for (k, t) in &self.map {
            println!(
                "{:<46} {:>8} {:>7} {:>9} {:>7} {:>7}",
                k, t.checks, t.wrong, t.tie_order, t.errors, t.panics
            );
            for e in &t.examples {
                println!("      e.g. {e}");
            }
        }
        let bad = self.bad();
        println!(
            "=== {title}: {bad} bad answers of {} checks (mode: {})",
            self.map.values().map(|t| t.checks).sum::<u64>(),
            self.mode_label()
        );
        assert_eq!(bad, 0, "{title}: {bad} wrong answers (see table above)");
    }
}

pub type Neighbours = Vec<(usize, f64)>;
pub type Res = Result<Neighbours, String>;

pub fn to_res<E: std::fmt::Display>(r: Result<Neighbours, E>) -> Res {
    r.map_err(|e| format!("{e}"))
}

pub fn guarded<T>(f: impl FnOnce() -> Result<T, String>) -> Result<T, Option<String>> {
    match catch_unwind(AssertUnwindSafe(f)) {
        Ok(Ok(v)) => Ok(v),
        Ok(Err(e)) => Err(Some(e)),
        Err(_) => Err(None),
    }
}

pub fn outcome_of(r: Result<Outcome, Option<String>>) -> Outcome {
    match r {
        Ok(o) => o,
        Err(Some(e)) => Outcome::Error(e),
        Err(None) => Outcome::Panic,
    }
}

// ---------------------------------------------------------------------------------------------
// adapters: one per structure, with its query types
// ---------------------------------------------------------------------------------------------

pub type KnnFn<'a> = Box<dyn Fn(&[f64], usize) -> Res + 'a>;
pub type KnnMaxFn<'a> = Box<dyn Fn(&[f64], usize, f64) -> Res + 'a>;
pub type RadiusFn<'a> = Box<dyn Fn(&[f64], f64) -> Res + 'a>;
pub type BatchFn<'a> = Box<dyn Fn(&[Vec<f64>], usize) -> Result<Vec<Neighbours>, String> + 'a>;
pub type MultiRadiusFn<'a> = Box<dyn Fn(&[f64], &[f64]) -> Result<Vec<Neighbours>, String> + 'a>;

pub enum Query<'a> {
    /// `fixed_k`: the query always returns exactly this many (nearest_neighbor)
    Knn {
        name: &'static str,
        fixed_k: Option<usize>,
        f: KnnFn<'a>,
    },
    KnnMax {
        name: &'static str,
        f: KnnMaxFn<'a>,
    },
    Radius {
        name: &'static str,
        f: RadiusFn<'a>,
    },
    Batch {
        name: &'static str,
        f: BatchFn<'a>,
    },
    MultiRadius {
        name: &'static str,
        f: MultiRadiusFn<'a>,
    },
}

pub struct Adapter<'a> {
    pub structure: String,
    pub mode: Mode,
    pub queries: Vec<Query<'a>>,
}

/// Runs every query type of `adapter` against the brute force.
pub fn run_adapter(
    report: &mut Report,
    data: &Data,
    refs: &[RefQuery],
    adapter: &Adapter,
    label: &str,
) {
    let n = data.n();
    let ks = ks_for(n);
    for query in &adapter.queries {
        match query {
            Query::Knn { name, fixed_k, f } => {
                let key = format!("{} :: {}", adapter.structure, name);
                for rq in refs {
                    let sorted = rq.sorted(adapter.mode);
                    let ks_here: Vec<usize> = match fixed_k {
                        Some(k) => vec![*k],
                        None => ks.clone(),
                    };
                    for &k in &ks_here {
                        let o = guarded(|| {
                            let got = f(&rq.q, k)?;
                            Ok(compare_knn(&sorted[..k.min(n)], &got))
                        });
                        report.record(&key, outcome_of(o), || {
                            format!("{} {} k={k} q={}", label, data.name, rq.kind)
                        });
                    }
                }
            }
            Query::KnnMax { name, f } => {
                let key = format!("{} :: {}", adapter.structure, name);
                for rq in refs {
                    let sorted = rq.sorted(adapter.mode);
                    for &k in &ks {
                        for &r in radii_for(sorted).iter().take(2) {
                            let o = guarded(|| {
                                let got = f(&rq.q, k, r)?;
                                let want: Vec<(usize, f64)> = sorted
                                    .iter()
                                    .copied()
                                    .filter(|e| e.1 <= r)
                                    .take(k)
                                    .collect();
                                Ok(compare_knn(&want, &got))
                            });
                            report.record(&key, outcome_of(o), || {
                                format!("{} {} k={k} max={r:e} q={}", label, data.name, rq.kind)
                            });
                        }
                    }
                }
            }
            Query::Radius { name, f } => {
                let key = format!("{} :: {}", adapter.structure, name);
                for rq in refs {
                    let sorted = rq.sorted(adapter.mode);
                    let mut radii = radii_for(sorted);
                    if report.reduced && n > 1100 {
                        // reduced mode: not the radius that returns every point of a big set
                        // (that answer is covered by the sets of up to 1000 points)
                        radii.pop();
                    }
                    for &r in &radii {
                        let o = guarded(|| {
                            let got = f(&rq.q, r)?;
                            Ok(compare_radius(sorted, r, &got))
                        });
                        report.record(&key, outcome_of(o), || {
                            format!("{} {} r={r:e} q={}", label, data.name, rq.kind)
                        });
                    }
                }
            }
            Query::Batch { name, f } => {
                let key = format!("{} :: {}", adapter.structure, name);
                let queries: Vec<Vec<f64>> = refs.iter().map(|r| r.q.clone()).collect();
                for &k in &ks {
                    let o = guarded(|| {
                        let got = f(&queries, k)?;
                        if got.len() != refs.len() {
                            return Ok(Outcome::Wrong(format!("{} rows", got.len())));
                        }
                        for (rq, row) in refs.iter().zip(got.iter()) {
                            let sorted = rq.sorted(adapter.mode);
                            match compare_knn(&sorted[..k.min(n)], row) {
                                Outcome::Ok => {}
                                other => return Ok(other),
                            }
                        }
                        Ok(Outcome::Ok)
                    });
                    report.record(&key, outcome_of(o), || {
                        format!("{} {} k={k}", label, data.name)
                    });
                }
            }
            Query::MultiRadius { name, f } => {
                let key = format!("{} :: {}", adapter.structure, name);
                for rq in refs {
                    let sorted = rq.sorted(adapter.mode);
                    let radii = radii_for(sorted);
                    let o = guarded(|| {
                        let got = f(&rq.q, &radii)?;
                        if got.len() != radii.len() {
                            return Ok(Outcome::Wrong(format!("{} rows", got.len())));
                        }
                        for (r, row) in radii.iter().zip(got.iter()) {
                            match compare_radius(sorted, *r, row) {
                                Outcome::Ok => {}
                                other => return Ok(other),
                            }
                        }
                        Ok(Outcome::Ok)
                    });
                    report.record(&key, outcome_of(o), || {
                        format!("{} {} q={}", label, data.name, rq.kind)
                    });
                }
            }
        }
    }
}

pub fn rows_to_array(rows: &[Vec<f64>], dim: usize) -> Array2<f64> {
    let mut flat = Vec::new();
    for r in rows {
        flat.extend_from_slice(r);
    }
    Array2::from_shape_vec((rows.len(), dim), flat).expect("shape")
}

/// Data sets for the tests of the secondary structures: all small sets and a few of 1000.
pub fn light(d: &Data) -> bool {
    d.n() <= 64
        || d.name == "halton d=3 n=1000"
        || d.name == "halton d=8 n=1000"
        || d.name == "lattice d=3 side=10"
        || d.name == "clustered d=3 n=1000"
        || d.name == "duplicated d=3 n=300x3"
}
