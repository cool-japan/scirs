//! Public functions that take `workers` must behave identically above the
//! size where they switch to a multi-threaded path.
//!
//! For every such function, on seeded well-conditioned 101x101, 120x120 and
//! 200x200 inputs (plus a tall 200x120 where accepted, and a graded
//! condition-number-1e10 input for the SVD), each test checks that:
//!
//! * the `workers = None` result satisfies the defining identity of the
//!   factorisation to 1e-10, and two `None` calls give the same bits;
//! * for `workers` in {1, 2, 4, 64} the result is **bit-identical** to the
//!   `workers = None` result. Every kernel behind these functions promises
//!   this (each output element sees the same floating-point operations in the
//!   same order for every thread count), so any differing bit is a failure;
//!   for such a cell the tolerance comparison against `None` and the
//!   identities are reported as well, to help diagnose it.
//!
//! The singular / indefinite / rank-deficient tests at the end require the
//! same outcome (same bits, or the same error) for `workers` in
//! {None, 1, 2, 4, 64}. `randomized_svd` and `cur_decomposition` draw their
//! sketches from the process RNG, so they are only checked for accuracy.
//!
//! There is no in-test deadline: a hang (for example a deadlock inside a
//! worker pool) is caught by nextest's own timeout, which in this workspace
//! (`.config/nextest.toml`) marks a test slow after 60 s and terminates it
//! after 2 periods (120 s) in the default profile, or after 3 x 120 s in the
//! `ci` profile. The largest case is 200x200 so that each test stays well
//! below the 60 s slow mark in the unoptimised `test` profile even on a
//! heavily loaded machine.

use scirs2_core::ndarray::{s, Array1, Array2, Axis};
use scirs2_linalg::error::LinalgError;
use scirs2_linalg::lowrank::{cur_decomposition, pca, randomized_svd, truncated_svd};
use scirs2_linalg::{
    cholesky, det, eigh, eigvalsh, inv, lstsq, lu, matrix_power, qr, solve, solve_multiple, svd,
};
use std::sync::{mpsc, Arc};
use std::thread;

/// Relative tolerance for the identities (and for the diagnostic comparison
/// with `workers = None`).
const TOL: f64 = 1e-10;
const PARALLEL_WORKERS: [usize; 4] = [1, 2, 4, 64];

// ---------------------------------------------------------------------------
// Deterministic matrix generation (SplitMix64, no OS randomness)
// ---------------------------------------------------------------------------

struct SplitMix64(u64);

impl SplitMix64 {
    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    /// Uniform in [-1, 1).
    fn next_sym(&mut self) -> f64 {
        ((self.next_u64() >> 11) as f64 / (1u64 << 53) as f64) * 2.0 - 1.0
    }
}

/// `I + (0.25 / sqrt(max(m, n))) * M` with `M` uniform in [-1, 1): singular
/// values stay within roughly [0.5, 1.5], so every factorisation is well
/// conditioned and the determinant stays in range.
fn general(m: usize, n: usize, seed: u64) -> Array2<f64> {
    let mut rng = SplitMix64(seed ^ ((m as u64) << 32) ^ n as u64);
    let scale = 0.25 / (m.max(n) as f64).sqrt();
    let mut a = Array2::from_shape_fn((m, n), |_| scale * rng.next_sym());
    for i in 0..m.min(n) {
        a[[i, i]] += 1.0;
    }
    a
}

/// Symmetric positive definite `G Gᵀ` (condition number below ~10), exactly
/// symmetric.
fn spd(n: usize, seed: u64) -> Array2<f64> {
    let g = general(n, n, seed);
    let s = g.dot(&g.t());
    let st = s.t().to_owned();
    (&s + &st) * 0.5
}

/// `Q1 diag(σ) Q2ᵀ` with orthogonal `Q1`, `Q2` (from QR of seeded matrices)
/// and singular values graded geometrically from 1 down to 1e-10.
fn graded(n: usize, seed: u64) -> Array2<f64> {
    let (q1, _) = qr(&general(n, n, seed).view(), None).expect("qr for graded");
    let (q2, _) = qr(&general(n, n, seed + 1).view(), None).expect("qr for graded");
    let mut q1s = q1;
    for j in 0..n {
        let sigma = 10f64.powf(-10.0 * j as f64 / (n - 1) as f64);
        q1s.column_mut(j).mapv_inplace(|x| x * sigma);
    }
    q1s.dot(&q2.t())
}

/// Exactly rank-`k` `m x n` matrix with well separated singular values.
fn low_rank(m: usize, n: usize, k: usize, seed: u64) -> Array2<f64> {
    let left = general(m, k, seed);
    let right = general(k, n, seed.wrapping_add(17));
    let mut mid = Array2::<f64>::zeros((k, k));
    for i in 0..k {
        mid[[i, i]] = 10.0 / (1.0 + i as f64);
    }
    left.dot(&mid).dot(&right)
}

fn rhs(n: usize, seed: u64) -> Array1<f64> {
    let mut rng = SplitMix64(seed ^ 0xABCD ^ n as u64);
    Array1::from_shape_fn(n, |_| rng.next_sym())
}

// ---------------------------------------------------------------------------
// Comparison helpers
// ---------------------------------------------------------------------------

fn max_abs<'a>(it: impl IntoIterator<Item = &'a f64>) -> f64 {
    it.into_iter().fold(0.0_f64, |acc, &x| acc.max(x.abs()))
}

/// max |a - b| / max(1, max |b|); infinite on shape mismatch.
fn rel_diff(a: &Array2<f64>, b: &Array2<f64>) -> f64 {
    if a.dim() != b.dim() {
        return f64::INFINITY;
    }
    let diff = a
        .iter()
        .zip(b.iter())
        .fold(0.0_f64, |acc, (x, y)| acc.max((x - y).abs()));
    diff / max_abs(b.iter()).max(1.0)
}

fn rel_diff_1d(a: &Array1<f64>, b: &Array1<f64>) -> f64 {
    if a.len() != b.len() {
        return f64::INFINITY;
    }
    let diff = a
        .iter()
        .zip(b.iter())
        .fold(0.0_f64, |acc, (x, y)| acc.max((x - y).abs()));
    diff / max_abs(b.iter()).max(1.0)
}

fn push_bits_2d(out: &mut Vec<u64>, a: &Array2<f64>) {
    out.extend(a.shape().iter().map(|&d| d as u64));
    out.extend(a.iter().map(|x| x.to_bits()));
}

fn push_bits_1d(out: &mut Vec<u64>, a: &Array1<f64>) {
    out.push(a.len() as u64);
    out.extend(a.iter().map(|x| x.to_bits()));
}

/// ‖QᵀQ − I‖ (max norm) over the columns of `q`.
fn orthonormality_error(q: &Array2<f64>) -> f64 {
    let qtq = q.t().dot(q);
    rel_diff(&qtq, &Array2::<f64>::eye(qtq.nrows()))
}

/// Flip column `j` of `cols` (and row `j` of `rows`, if given) so that the
/// largest-magnitude entry of column `j` is positive.
fn normalize_signs(cols: &mut Array2<f64>, mut rows: Option<&mut Array2<f64>>) {
    for j in 0..cols.ncols() {
        let pivot =
            cols.column(j)
                .iter()
                .copied()
                .fold(0.0_f64, |acc, x| if x.abs() > acc.abs() { x } else { acc });
        if pivot < 0.0 {
            cols.column_mut(j).mapv_inplace(|x| -x);
            if let Some(r) = rows.as_deref_mut() {
                if j < r.nrows() {
                    r.row_mut(j).mapv_inplace(|x| -x);
                }
            }
        }
    }
}

/// Collects `(what, error)` pairs that exceed the tolerance.
#[derive(Default)]
struct Report(Vec<String>);

impl Report {
    fn check(&mut self, what: &str, err: f64) {
        if err.is_nan() || err > TOL {
            self.0
                .push(format!("{what} = {err:.3e} (tolerance {TOL:.0e})"));
        }
    }
    fn fail(&mut self, msg: String) {
        self.0.push(msg);
    }
}

// ---------------------------------------------------------------------------
// Case runner
// ---------------------------------------------------------------------------

/// One public function under test.
trait Case: 'static {
    type Input: Send + Sync + 'static;
    type Output: Send + 'static;
    const NAME: &'static str;
    fn input(m: usize, n: usize) -> Self::Input;
    fn call(input: &Self::Input, workers: Option<usize>) -> Result<Self::Output, String>;
    fn bits(out: &Self::Output) -> Vec<u64>;
    /// Defining identities of a single result.
    fn verify(input: &Self::Input, out: &Self::Output, report: &mut Report);
    /// Agreement of `out` with the `workers = None` reference.
    fn compare(out: &Self::Output, reference: &Self::Output, report: &mut Report);
}

fn workers_name(workers: Option<usize>) -> String {
    match workers {
        None => "None".to_string(),
        Some(n) => format!("Some({n})"),
    }
}

/// Outcome of one cell: the result bits and the result, or an error.
type CellResult<T> = Result<(Vec<u64>, T), String>;

/// Run `C::call(input, workers)` on a helper thread.
///
/// Without `reference` (the `workers = None` cell) the call is made twice and
/// the two results must be bit-identical. With `reference`, a result whose
/// bits equal the reference is accepted after one call (it is then
/// bit-identical to every other such call); otherwise a second call must
/// reproduce it bit for bit.
fn spawn_cell<C: Case>(
    input: &Arc<C::Input>,
    workers: Option<usize>,
    reference: Option<Arc<Vec<u64>>>,
) -> mpsc::Receiver<CellResult<C::Output>> {
    let (tx, rx) = mpsc::channel();
    let input = Arc::clone(input);
    thread::spawn(move || {
        let outcome = C::call(&input, workers).and_then(|first| {
            let b1 = C::bits(&first);
            if reference.as_deref() == Some(&b1) {
                return Ok((b1, first));
            }
            let second = C::call(&input, workers)?;
            if b1 == C::bits(&second) {
                Ok((b1, first))
            } else {
                Err("two calls gave different bits".to_string())
            }
        });
        // The receiver may have given up already; nothing to do then.
        let _ = tx.send(outcome);
    });
    rx
}

fn run<C: Case>(m: usize, n: usize) {
    let label = format!("{} {m}x{n}", C::NAME);
    let input = Arc::new(C::input(m, n));
    let mut failures = Vec::new();

    let reference_rx = spawn_cell::<C>(&input, None, None);
    let reference = match reference_rx.recv() {
        Err(_) => {
            failures.push("workers=None: the call panicked".to_string());
            None
        }
        Ok(Err(e)) => {
            failures.push(format!("workers=None: {e}"));
            None
        }
        Ok(Ok((bits, out))) => {
            let mut report = Report::default();
            C::verify(&input, &out, &mut report);
            failures.extend(report.0.into_iter().map(|e| format!("workers=None: {e}")));
            Some((bits, out))
        }
    };

    let cells: Vec<_> = PARALLEL_WORKERS
        .iter()
        .map(|&w| {
            let ref_bits = reference.as_ref().map(|(bits, _)| Arc::new(bits.clone()));
            (Some(w), spawn_cell::<C>(&input, Some(w), ref_bits))
        })
        .collect();
    for (workers, rx) in cells {
        let tag = format!("workers={}", workers_name(workers));
        match rx.recv() {
            Err(_) => failures.push(format!("{tag}: the call panicked")),
            Ok(Err(e)) => failures.push(format!("{tag}: {e}")),
            Ok(Ok((bits, out))) => {
                if let Some((ref_bits, ref_out)) = &reference {
                    if &bits != ref_bits {
                        let differing = bits
                            .iter()
                            .zip(ref_bits.iter())
                            .filter(|(x, y)| x != y)
                            .count()
                            + bits.len().abs_diff(ref_bits.len());
                        failures.push(format!(
                            "{tag}: result is not bit-identical to workers=None \
                             ({differing} of {} words differ)",
                            ref_bits.len()
                        ));
                        let mut report = Report::default();
                        C::compare(&out, ref_out, &mut report);
                        C::verify(&input, &out, &mut report);
                        failures.extend(report.0.into_iter().map(|e| format!("{tag}: {e}")));
                    }
                }
            }
        }
    }

    if !failures.is_empty() {
        panic!(
            "{label}: {} failure(s):\n  {}",
            failures.len(),
            failures.join("\n  ")
        );
    }
}

// ---------------------------------------------------------------------------
// Cases
// ---------------------------------------------------------------------------

struct Cholesky;
impl Case for Cholesky {
    type Input = Array2<f64>;
    type Output = Array2<f64>;
    const NAME: &'static str = "cholesky";
    fn input(_m: usize, n: usize) -> Self::Input {
        spd(n, 1)
    }
    fn call(a: &Self::Input, w: Option<usize>) -> Result<Self::Output, String> {
        cholesky(&a.view(), w).map_err(|e| e.to_string())
    }
    fn bits(l: &Self::Output) -> Vec<u64> {
        let mut b = Vec::new();
        push_bits_2d(&mut b, l);
        b
    }
    fn verify(a: &Self::Input, l: &Self::Output, r: &mut Report) {
        r.check("|A - L L^T|", rel_diff(&l.dot(&l.t()), a));
        let upper = (0..l.nrows())
            .flat_map(|i| ((i + 1)..l.ncols()).map(move |j| (i, j)))
            .fold(0.0_f64, |acc, (i, j)| acc.max(l[[i, j]].abs()));
        r.check("max |L_ij|, j > i", upper);
    }
    fn compare(l: &Self::Output, l_ref: &Self::Output, r: &mut Report) {
        r.check("|L - L_none|", rel_diff(l, l_ref));
    }
}

struct Qr;
impl Case for Qr {
    type Input = Array2<f64>;
    type Output = (Array2<f64>, Array2<f64>);
    const NAME: &'static str = "qr";
    fn input(m: usize, n: usize) -> Self::Input {
        general(m, n, 2)
    }
    fn call(a: &Self::Input, w: Option<usize>) -> Result<Self::Output, String> {
        qr(&a.view(), w).map_err(|e| e.to_string())
    }
    fn bits((q, r): &Self::Output) -> Vec<u64> {
        let mut b = Vec::new();
        push_bits_2d(&mut b, q);
        push_bits_2d(&mut b, r);
        b
    }
    fn verify(a: &Self::Input, (q, rr): &Self::Output, r: &mut Report) {
        r.check("|A - QR|", rel_diff(&q.dot(rr), a));
        r.check("|Q^T Q - I|", orthonormality_error(q));
        let lower = (0..rr.nrows())
            .flat_map(|i| (0..i.min(rr.ncols())).map(move |j| (i, j)))
            .fold(0.0_f64, |acc, (i, j)| acc.max(rr[[i, j]].abs()));
        r.check("max |R_ij|, i > j", lower);
    }
    fn compare((q, rr): &Self::Output, (q_ref, r_ref): &Self::Output, r: &mut Report) {
        // First n columns of Q and the rows of R, up to sign.
        let n = rr.ncols();
        let mut q1 = q.slice(s![.., ..n]).to_owned();
        let mut r1 = rr.slice(s![..n, ..]).to_owned();
        let mut q2 = q_ref.slice(s![.., ..n]).to_owned();
        let mut r2 = r_ref.slice(s![..n, ..]).to_owned();
        normalize_signs(&mut q1, Some(&mut r1));
        normalize_signs(&mut q2, Some(&mut r2));
        r.check("|Q - Q_none| (signs fixed)", rel_diff(&q1, &q2));
        r.check("|R - R_none| (signs fixed)", rel_diff(&r1, &r2));
    }
}

struct Lu;
impl Case for Lu {
    type Input = Array2<f64>;
    type Output = (Array2<f64>, Array2<f64>, Array2<f64>);
    const NAME: &'static str = "lu";
    fn input(m: usize, n: usize) -> Self::Input {
        general(m, n, 3)
    }
    fn call(a: &Self::Input, w: Option<usize>) -> Result<Self::Output, String> {
        lu(&a.view(), w).map_err(|e| e.to_string())
    }
    fn bits((p, l, u): &Self::Output) -> Vec<u64> {
        let mut b = Vec::new();
        push_bits_2d(&mut b, p);
        push_bits_2d(&mut b, l);
        push_bits_2d(&mut b, u);
        b
    }
    fn verify(a: &Self::Input, (p, l, u): &Self::Output, r: &mut Report) {
        r.check("|PA - LU|", rel_diff(&l.dot(u), &p.dot(a)));
    }
    fn compare((p, l, u): &Self::Output, (p0, l0, u0): &Self::Output, r: &mut Report) {
        r.check("|P - P_none|", rel_diff(p, p0));
        r.check("|L - L_none|", rel_diff(l, l0));
        r.check("|U - U_none|", rel_diff(u, u0));
    }
}

type Usv = (Array2<f64>, Array1<f64>, Array2<f64>);

fn usv_bits((u, s, vt): &Usv) -> Vec<u64> {
    let mut b = Vec::new();
    push_bits_2d(&mut b, u);
    push_bits_1d(&mut b, s);
    push_bits_2d(&mut b, vt);
    b
}

/// ‖A − U Σ Vᵀ‖ and orthonormality of a thin (U, s, Vᵀ).
fn verify_usv(a: &Array2<f64>, (u, s, vt): &Usv, r: &mut Report) {
    let k = s.len();
    let mut us = u.slice(s![.., ..k]).to_owned();
    for (j, mut col) in us.axis_iter_mut(Axis(1)).enumerate() {
        col.mapv_inplace(|x| x * s[j]);
    }
    let vt_k = vt.slice(s![..k, ..]).to_owned();
    r.check("|A - U S V^T|", rel_diff(&us.dot(&vt_k), a));
    r.check("|U^T U - I|", orthonormality_error(u));
    r.check("|V V^T - I|", orthonormality_error(&vt.t().to_owned()));
}

fn compare_usv((u, s, vt): &Usv, (u0, s0, vt0): &Usv, r: &mut Report) {
    r.check("|s - s_none|", rel_diff_1d(s, s0));
    let (mut u1, mut v1, mut u2, mut v2) = (u.clone(), vt.clone(), u0.clone(), vt0.clone());
    normalize_signs(&mut u1, Some(&mut v1));
    normalize_signs(&mut u2, Some(&mut v2));
    r.check("|U - U_none| (signs fixed)", rel_diff(&u1, &u2));
    r.check("|Vt - Vt_none| (signs fixed)", rel_diff(&v1, &v2));
}

struct Svd;
impl Case for Svd {
    type Input = Array2<f64>;
    type Output = Usv;
    const NAME: &'static str = "svd";
    fn input(m: usize, n: usize) -> Self::Input {
        general(m, n, 4)
    }
    fn call(a: &Self::Input, w: Option<usize>) -> Result<Self::Output, String> {
        svd(&a.view(), false, w).map_err(|e| e.to_string())
    }
    fn bits(out: &Self::Output) -> Vec<u64> {
        usv_bits(out)
    }
    fn verify(a: &Self::Input, out: &Self::Output, r: &mut Report) {
        verify_usv(a, out, r);
    }
    fn compare(out: &Self::Output, reference: &Self::Output, r: &mut Report) {
        compare_usv(out, reference, r);
    }
}

struct SvdFull;
impl Case for SvdFull {
    type Input = Array2<f64>;
    type Output = Usv;
    const NAME: &'static str = "svd(full_matrices)";
    fn input(m: usize, n: usize) -> Self::Input {
        general(m, n, 5)
    }
    fn call(a: &Self::Input, w: Option<usize>) -> Result<Self::Output, String> {
        svd(&a.view(), true, w).map_err(|e| e.to_string())
    }
    fn bits(out: &Self::Output) -> Vec<u64> {
        usv_bits(out)
    }
    fn verify(a: &Self::Input, out: &Self::Output, r: &mut Report) {
        let (u, _, vt) = out;
        if u.dim() != (a.nrows(), a.nrows()) || vt.dim() != (a.ncols(), a.ncols()) {
            r.fail(format!(
                "full_matrices shapes U {:?}, Vt {:?}",
                u.dim(),
                vt.dim()
            ));
            return;
        }
        verify_usv(a, out, r);
    }
    fn compare(out: &Self::Output, reference: &Self::Output, r: &mut Report) {
        let k = out.1.len();
        let thin = |(u, s, vt): &Usv| (u.slice(s![.., ..k]).to_owned(), s.clone(), vt.clone());
        compare_usv(&thin(out), &thin(reference), r);
    }
}

/// Singular values of [`graded`]: `10^(-10 j / (n - 1))`.
fn graded_sigma(n: usize) -> Vec<f64> {
    (0..n)
        .map(|j| 10f64.powf(-10.0 * j as f64 / (n - 1) as f64))
        .collect()
}

/// Above this fraction of `sigma_max` a singular value must be accurate to
/// `TOL` relative; below it, to `TOL * sigma_max` absolute (the most any
/// backward-stable SVD can promise).
const GRADED_SPLIT: f64 = 1e-3;

/// max over j of `|s_j - want_j| / bound_j` (`<= 1` passes), with
/// `bound_j = TOL * want_j` above the split and `TOL * sigma_max` below.
fn graded_error(s: &Array1<f64>, want: &[f64]) -> f64 {
    if s.len() != want.len() {
        return f64::INFINITY;
    }
    let sigma_max = want.iter().copied().fold(0.0_f64, f64::max);
    s.iter()
        .zip(want)
        .map(|(&got, &w)| {
            let bound = if w >= GRADED_SPLIT * sigma_max {
                TOL * w
            } else {
                TOL * sigma_max
            };
            (got - w).abs() / bound
        })
        .fold(0.0_f64, f64::max)
}

/// SVD of a matrix with singular values graded from 1 to 1e-10 (condition
/// number 1e10): the singular values must match the constructed ones, the
/// large ones to 1e-10 relative and the small ones to 1e-10 * sigma_max
/// absolute (see [`GRADED_SPLIT`]); the same bound applies against
/// `workers = None`.
struct SvdGraded;
impl Case for SvdGraded {
    type Input = Array2<f64>;
    type Output = Usv;
    const NAME: &'static str = "svd(graded, cond 1e10)";
    fn input(_m: usize, n: usize) -> Self::Input {
        graded(n, 12)
    }
    fn call(a: &Self::Input, w: Option<usize>) -> Result<Self::Output, String> {
        svd(&a.view(), false, w).map_err(|e| e.to_string())
    }
    fn bits(out: &Self::Output) -> Vec<u64> {
        usv_bits(out)
    }
    fn verify(a: &Self::Input, out: &Self::Output, r: &mut Report) {
        let worst = graded_error(&out.1, &graded_sigma(a.nrows()));
        if worst.is_nan() || worst > 1.0 {
            r.fail(format!(
                "singular values vs constructed: worst error is {worst:.3e} x the bound \
                 (relative {TOL:.0e} above {GRADED_SPLIT:.0e} sigma_max, absolute below)"
            ));
        }
        verify_usv(a, out, r);
    }
    fn compare(out: &Self::Output, reference: &Self::Output, r: &mut Report) {
        let worst = graded_error(&out.1, reference.1.as_slice().unwrap_or(&[]));
        if worst.is_nan() || worst > 1.0 {
            r.fail(format!(
                "singular values vs workers=None: {worst:.3e} x the bound"
            ));
        }
    }
}

struct Eigh;
impl Case for Eigh {
    type Input = Array2<f64>;
    type Output = (Array1<f64>, Array2<f64>);
    const NAME: &'static str = "eigh";
    fn input(_m: usize, n: usize) -> Self::Input {
        spd(n, 6)
    }
    fn call(a: &Self::Input, w: Option<usize>) -> Result<Self::Output, String> {
        eigh(&a.view(), w).map_err(|e| e.to_string())
    }
    fn bits((vals, vecs): &Self::Output) -> Vec<u64> {
        let mut b = Vec::new();
        push_bits_1d(&mut b, vals);
        push_bits_2d(&mut b, vecs);
        b
    }
    fn verify(a: &Self::Input, (vals, vecs): &Self::Output, r: &mut Report) {
        let mut av = a.dot(vecs);
        for (j, mut col) in av.axis_iter_mut(Axis(1)).enumerate() {
            col.zip_mut_with(&vecs.column(j), |x, &v| *x -= vals[j] * v);
        }
        r.check("|A V - V Lambda|", max_abs(av.iter()) / max_abs(a.iter()));
        r.check("|V^T V - I|", orthonormality_error(vecs));
    }
    fn compare((vals, vecs): &Self::Output, (v0, vecs0): &Self::Output, r: &mut Report) {
        r.check("|lambda - lambda_none|", rel_diff_1d(vals, v0));
        let (mut a1, mut a2) = (vecs.clone(), vecs0.clone());
        normalize_signs(&mut a1, None);
        normalize_signs(&mut a2, None);
        r.check("|V - V_none| (signs fixed)", rel_diff(&a1, &a2));
    }
}

struct Eigvalsh;
impl Case for Eigvalsh {
    type Input = Array2<f64>;
    type Output = Array1<f64>;
    const NAME: &'static str = "eigvalsh";
    fn input(_m: usize, n: usize) -> Self::Input {
        spd(n, 6)
    }
    fn call(a: &Self::Input, w: Option<usize>) -> Result<Self::Output, String> {
        eigvalsh(&a.view(), w).map_err(|e| e.to_string())
    }
    fn bits(vals: &Self::Output) -> Vec<u64> {
        let mut b = Vec::new();
        push_bits_1d(&mut b, vals);
        b
    }
    fn verify(a: &Self::Input, vals: &Self::Output, r: &mut Report) {
        // sum(lambda) = trace(A) and sum(lambda^2) = |A|_F^2.
        let trace: f64 = a.diag().sum();
        let fro2: f64 = a.iter().map(|x| x * x).sum();
        let sum: f64 = vals.sum();
        let sum2: f64 = vals.iter().map(|x| x * x).sum();
        r.check(
            "|sum(lambda) - trace| / trace",
            (sum - trace).abs() / trace.abs(),
        );
        r.check(
            "|sum(lambda^2) - |A|_F^2| / |A|_F^2",
            (sum2 - fro2).abs() / fro2,
        );
        if vals.iter().any(|&x| x <= 0.0) {
            r.fail("non-positive eigenvalue of an SPD matrix".to_string());
        }
    }
    fn compare(vals: &Self::Output, v0: &Self::Output, r: &mut Report) {
        r.check("|lambda - lambda_none|", rel_diff_1d(vals, v0));
    }
}

struct Solve;
impl Case for Solve {
    type Input = (Array2<f64>, Array1<f64>);
    type Output = (Array1<f64>, Array2<f64>);
    const NAME: &'static str = "solve/solve_multiple";
    fn input(_m: usize, n: usize) -> Self::Input {
        (general(n, n, 7), rhs(n, 7))
    }
    fn call((a, b): &Self::Input, w: Option<usize>) -> Result<Self::Output, String> {
        let x = solve(&a.view(), &b.view(), w).map_err(|e| e.to_string())?;
        let bm = scirs2_core::ndarray::stack(Axis(1), &[b.view(), (b * 2.0).view()])
            .map_err(|e| e.to_string())?;
        let xm = solve_multiple(&a.view(), &bm.view(), w).map_err(|e| e.to_string())?;
        Ok((x, xm))
    }
    fn bits((x, xm): &Self::Output) -> Vec<u64> {
        let mut b = Vec::new();
        push_bits_1d(&mut b, x);
        push_bits_2d(&mut b, xm);
        b
    }
    fn verify((a, b): &Self::Input, (x, xm): &Self::Output, r: &mut Report) {
        r.check("|Ax - b|", max_abs((a.dot(x) - b).iter()));
        r.check("|X[:,0] - x|", rel_diff_1d(&xm.column(0).to_owned(), x));
    }
    fn compare((x, xm): &Self::Output, (x0, xm0): &Self::Output, r: &mut Report) {
        r.check("|x - x_none|", rel_diff_1d(x, x0));
        r.check("|X - X_none|", rel_diff(xm, xm0));
    }
}

struct Lstsq;
impl Case for Lstsq {
    type Input = (Array2<f64>, Array1<f64>);
    type Output = (Array1<f64>, Array1<f64>, usize);
    const NAME: &'static str = "lstsq";
    fn input(m: usize, n: usize) -> Self::Input {
        (general(m, n, 8), rhs(m, 8))
    }
    fn call((a, b): &Self::Input, w: Option<usize>) -> Result<Self::Output, String> {
        let res = lstsq(&a.view(), &b.view(), w).map_err(|e| e.to_string())?;
        Ok((res.x, res.s, res.rank))
    }
    fn bits((x, s, rank): &Self::Output) -> Vec<u64> {
        let mut b = Vec::new();
        push_bits_1d(&mut b, x);
        push_bits_1d(&mut b, s);
        b.push(*rank as u64);
        b
    }
    fn verify((a, b): &Self::Input, (x, _, rank): &Self::Output, r: &mut Report) {
        if *rank != a.ncols() {
            r.fail(format!("rank {rank}, expected {}", a.ncols()));
        }
        // Normal equations: A^T (A x - b) = 0.
        r.check("|A^T (Ax - b)|", max_abs(a.t().dot(&(a.dot(x) - b)).iter()));
    }
    fn compare((x, s, rank): &Self::Output, (x0, s0, rank0): &Self::Output, r: &mut Report) {
        r.check("|x - x_none|", rel_diff_1d(x, x0));
        r.check("|s - s_none|", rel_diff_1d(s, s0));
        if rank != rank0 {
            r.fail(format!("rank {rank}, reference {rank0}"));
        }
    }
}

struct Inv;
impl Case for Inv {
    type Input = Array2<f64>;
    type Output = Array2<f64>;
    const NAME: &'static str = "inv";
    fn input(_m: usize, n: usize) -> Self::Input {
        general(n, n, 9)
    }
    fn call(a: &Self::Input, w: Option<usize>) -> Result<Self::Output, String> {
        inv(&a.view(), w).map_err(|e| e.to_string())
    }
    fn bits(ai: &Self::Output) -> Vec<u64> {
        let mut b = Vec::new();
        push_bits_2d(&mut b, ai);
        b
    }
    fn verify(a: &Self::Input, ai: &Self::Output, r: &mut Report) {
        r.check(
            "|A inv - I|",
            rel_diff(&a.dot(ai), &Array2::<f64>::eye(a.nrows())),
        );
    }
    fn compare(ai: &Self::Output, ai0: &Self::Output, r: &mut Report) {
        r.check("|inv - inv_none|", rel_diff(ai, ai0));
    }
}

struct DetPower;
impl Case for DetPower {
    type Input = Array2<f64>;
    type Output = (f64, Array2<f64>);
    const NAME: &'static str = "det/matrix_power(-1)";
    fn input(_m: usize, n: usize) -> Self::Input {
        general(n, n, 9)
    }
    fn call(a: &Self::Input, w: Option<usize>) -> Result<Self::Output, String> {
        let d = det(&a.view(), w).map_err(|e| e.to_string())?;
        let am1 = matrix_power(&a.view(), -1, w).map_err(|e| e.to_string())?;
        Ok((d, am1))
    }
    fn bits((d, am1): &Self::Output) -> Vec<u64> {
        let mut b = vec![d.to_bits()];
        push_bits_2d(&mut b, am1);
        b
    }
    fn verify(a: &Self::Input, (d, am1): &Self::Output, r: &mut Report) {
        r.check(
            "|A matrix_power(-1) - I|",
            rel_diff(&a.dot(am1), &Array2::<f64>::eye(a.nrows())),
        );
        if !(d.is_finite() && *d != 0.0) {
            r.fail(format!("det = {d}"));
        }
    }
    fn compare((d, am1): &Self::Output, (d0, am10): &Self::Output, r: &mut Report) {
        r.check("|det - det_none| / |det_none|", (d - d0).abs() / d0.abs());
        r.check("|A^-1 - A^-1_none|", rel_diff(am1, am10));
    }
}

type Pca = (Array2<f64>, Array1<f64>, Array1<f64>);

struct TruncatedSvd;
impl Case for TruncatedSvd {
    type Input = Array2<f64>;
    type Output = Usv;
    const NAME: &'static str = "truncated_svd";
    fn input(m: usize, n: usize) -> Self::Input {
        general(m, n, 10)
    }
    fn call(a: &Self::Input, w: Option<usize>) -> Result<Self::Output, String> {
        truncated_svd(&a.view(), 10, w).map_err(|e| e.to_string())
    }
    fn bits(t: &Self::Output) -> Vec<u64> {
        usv_bits(t)
    }
    fn verify(a: &Self::Input, (u, s, vt): &Self::Output, r: &mut Report) {
        r.check("|U_k^T U_k - I|", orthonormality_error(u));
        r.check("|V_k V_k^T - I|", orthonormality_error(&vt.t().to_owned()));
        // A v_i = s_i u_i for each retained triplet.
        let av = a.dot(&vt.t());
        let mut worst = 0.0_f64;
        for j in 0..s.len() {
            for i in 0..u.nrows() {
                worst = worst.max((av[[i, j]] - s[j] * u[[i, j]]).abs());
            }
        }
        r.check("|A V_k - U_k S_k|", worst / s[0].max(1.0));
    }
    fn compare(t: &Self::Output, t0: &Self::Output, r: &mut Report) {
        compare_usv(t, t0, r);
    }
}

struct PcaCase;
impl Case for PcaCase {
    type Input = Array2<f64>;
    type Output = Pca;
    const NAME: &'static str = "pca";
    fn input(m: usize, n: usize) -> Self::Input {
        general(m, n, 10)
    }
    fn call(a: &Self::Input, w: Option<usize>) -> Result<Self::Output, String> {
        pca(&a.view(), 10, w).map_err(|e| e.to_string())
    }
    fn bits((c, v, ratio): &Self::Output) -> Vec<u64> {
        let mut b = Vec::new();
        push_bits_2d(&mut b, c);
        push_bits_1d(&mut b, v);
        push_bits_1d(&mut b, ratio);
        b
    }
    fn verify(_a: &Self::Input, (c, v, ratio): &Self::Output, r: &mut Report) {
        r.check("|C C^T - I|", orthonormality_error(&c.t().to_owned()));
        if v.windows(2).into_iter().any(|w| w[0] < w[1])
            || ratio.iter().any(|&x| !(0.0..=1.0).contains(&x))
        {
            r.fail("explained variance not sorted or ratio outside [0, 1]".to_string());
        }
    }
    fn compare(p: &Self::Output, p0: &Self::Output, r: &mut Report) {
        r.check("|var - var_none|", rel_diff_1d(&p.1, &p0.1));
        r.check("|ratio - ratio_none|", rel_diff_1d(&p.2, &p0.2));
        let (mut c1, mut c2) = (p.0.t().to_owned(), p0.0.t().to_owned());
        normalize_signs(&mut c1, None);
        normalize_signs(&mut c2, None);
        r.check("|components - none|", rel_diff(&c1, &c2));
    }
}

// ---------------------------------------------------------------------------
// Tests: one per (function, shape)
// ---------------------------------------------------------------------------

macro_rules! cases {
    ($case:ty: $($name:ident => ($m:expr, $n:expr)),+ $(,)?) => {
        $(
            #[test]
            fn $name() {
                run::<$case>($m, $n);
            }
        )+
    };
}

cases!(Cholesky:
    cholesky_101 => (101, 101), cholesky_120 => (120, 120), cholesky_200 => (200, 200));
cases!(Qr:
    qr_101 => (101, 101), qr_120 => (120, 120), qr_200 => (200, 200), qr_200x120 => (200, 120));
cases!(Lu:
    lu_101 => (101, 101), lu_120 => (120, 120), lu_200 => (200, 200), lu_200x120 => (200, 120));
cases!(Svd:
    svd_101 => (101, 101), svd_120 => (120, 120), svd_200 => (200, 200), svd_200x120 => (200, 120));
cases!(SvdFull: svd_full_200x120 => (200, 120));
cases!(SvdGraded: svd_graded_120 => (120, 120), svd_graded_200 => (200, 200));
cases!(Eigh: eigh_101 => (101, 101), eigh_120 => (120, 120), eigh_200 => (200, 200));
cases!(Eigvalsh:
    eigvalsh_101 => (101, 101), eigvalsh_120 => (120, 120), eigvalsh_200 => (200, 200));
cases!(Solve: solve_101 => (101, 101), solve_120 => (120, 120), solve_200 => (200, 200));
cases!(Lstsq:
    lstsq_101 => (101, 101), lstsq_120 => (120, 120), lstsq_200 => (200, 200),
    lstsq_200x120 => (200, 120));
cases!(Inv: inv_101 => (101, 101), inv_120 => (120, 120), inv_200 => (200, 200));
cases!(DetPower:
    det_power_101 => (101, 101), det_power_120 => (120, 120), det_power_200 => (200, 200));
cases!(TruncatedSvd:
    truncated_svd_101 => (101, 101), truncated_svd_120 => (120, 120),
    truncated_svd_200 => (200, 200), truncated_svd_200x120 => (200, 120));
cases!(PcaCase:
    pca_101 => (101, 101), pca_120 => (120, 120), pca_200 => (200, 200),
    pca_200x120 => (200, 120));

/// `randomized_svd` and `cur_decomposition` draw their sketches from the
/// process RNG, so neither agreement with `workers = None` nor bit-identical
/// repeats can be required of them. On an exactly low-rank input they must
/// still return, recover the singular values, and reconstruct the matrix.
fn randomized_case(m: usize, n: usize) {
    let k = 8;
    let a = Arc::new(low_rank(m, n, k, 11));
    let mut failures = Vec::new();
    let exact = svd(&a.view(), false, None).map(|(_, s, _)| s.slice(s![..k]).to_owned());
    let exact = match exact {
        Ok(s) => s,
        Err(e) => panic!("reference svd failed: {e}"),
    };
    let pending: Vec<_> = std::iter::once(None)
        .chain(PARALLEL_WORKERS.iter().map(|&w| Some(w)))
        .map(|workers| {
            let (tx, rx) = mpsc::channel();
            let a_cell = Arc::clone(&a);
            thread::spawn(move || {
                let r = randomized_svd(&a_cell.view(), k, Some(10), Some(2), workers)
                    .and_then(|usv| {
                        cur_decomposition(&a_cell.view(), k, Some(10), workers)
                            .map(|cur| (usv, cur))
                    })
                    .map_err(|e| e.to_string());
                let _ = tx.send(r);
            });
            (workers, rx)
        })
        .collect();
    for (workers, rx) in pending {
        let tag = format!("workers={}", workers_name(workers));
        match rx.recv() {
            Err(_) => failures.push(format!("{tag}: the call panicked")),
            Ok(Err(e)) => failures.push(format!("{tag}: {e}")),
            Ok(Ok(((u, sv, vt), (c, umid, r, _, _)))) => {
                // Sketch-based methods are accurate to roundoff on exactly
                // rank-k input, but not to the deterministic 1e-10 bound.
                let s_err = rel_diff_1d(&sv, &exact);
                if s_err > 1e-8 {
                    failures.push(format!("{tag}: |s - s_exact| = {s_err:.3e}"));
                }
                let mut us = u.clone();
                for (j, mut col) in us.axis_iter_mut(Axis(1)).enumerate() {
                    col.mapv_inplace(|x| x * sv[j]);
                }
                let rec = rel_diff(&us.dot(&vt), &a);
                if rec > 1e-8 {
                    failures.push(format!("{tag}: randomized |A - U S V^T| = {rec:.3e}"));
                }
                let cur = rel_diff(&c.dot(&umid).dot(&r), &a);
                if cur > 1e-6 {
                    failures.push(format!("{tag}: |A - C U R| = {cur:.3e}"));
                }
            }
        }
    }
    if !failures.is_empty() {
        panic!(
            "randomized_svd/cur_decomposition {m}x{n}: {} failure(s):\n  {}",
            failures.len(),
            failures.join("\n  ")
        );
    }
}

#[test]
fn randomized_lowrank_120() {
    randomized_case(120, 120);
}

#[test]
fn randomized_lowrank_200() {
    randomized_case(200, 200);
}

#[test]
fn randomized_lowrank_200x120() {
    randomized_case(200, 120);
}

/// The generators produce what the other tests assume.
#[test]
fn generators_are_well_conditioned() {
    let a = spd(120, 1);
    assert!(a.iter().zip(a.t().iter()).all(|(x, y)| x == y));
    let (_, sv, _) = svd(&general(120, 120, 2).view(), false, None).expect("svd");
    let cond = sv[0] / sv[sv.len() - 1];
    assert!(cond < 10.0, "condition number {cond}");
    let (_, gs, _) = svd(&graded(120, 12).view(), false, None).expect("svd");
    let cond = gs[0] / gs[gs.len() - 1];
    assert!(cond > 1e8, "graded condition number {cond}");
}

// ---------------------------------------------------------------------------
// Singular, non-positive-definite and rank-deficient inputs: every `workers`
// setting must report the same error (same variant and message) or return
// the same bits.
// ---------------------------------------------------------------------------

/// `Ok(bits)` or `Err(variant, message)` of one call.
type Outcome = Result<Vec<u64>, (std::mem::Discriminant<LinalgError>, String)>;

/// Run `f(workers)` for `workers` in {None, Some(1), Some(2), Some(4),
/// Some(64)} on helper threads, require identical outcomes (same bits, or
/// the same error variant and message), and return the common outcome.
fn same_outcome<F>(label: &str, f: F) -> Outcome
where
    F: Fn(Option<usize>) -> Result<Vec<u64>, LinalgError> + Send + Sync + 'static,
{
    let f = Arc::new(f);
    let pending: Vec<_> = [None, Some(1), Some(2), Some(4), Some(64)]
        .into_iter()
        .map(|workers| {
            let (tx, rx) = mpsc::channel::<Outcome>();
            let f = Arc::clone(&f);
            thread::spawn(move || {
                let outcome = f(workers).map_err(|e| (std::mem::discriminant(&e), e.to_string()));
                let _ = tx.send(outcome);
            });
            (workers, rx)
        })
        .collect();
    let mut outcomes = Vec::new();
    for (workers, rx) in pending {
        match rx.recv() {
            Ok(outcome) => outcomes.push((workers, outcome)),
            Err(_) => panic!("{label}: workers={} panicked", workers_name(workers)),
        }
    }
    let (_, reference) = &outcomes[0];
    for (workers, outcome) in &outcomes[1..] {
        if outcome != reference {
            let show = |o: &Outcome| match o {
                Ok(_) => "Ok(..)".to_string(),
                Err((_, msg)) => format!("Err({msg})"),
            };
            panic!(
                "{label}: workers={} gave {}, workers=None gave {}",
                workers_name(*workers),
                show(outcome),
                show(reference)
            );
        }
    }
    outcomes.swap_remove(0).1
}

fn bits_of(arrays: &[&Array2<f64>]) -> Vec<u64> {
    let mut b = Vec::new();
    for a in arrays {
        push_bits_2d(&mut b, a);
    }
    b
}

/// 120x120 with row 77 equal to row 3: exactly singular.
fn singular_120() -> Arc<Array2<f64>> {
    let mut a = general(120, 120, 21);
    let row = a.row(3).to_owned();
    a.row_mut(77).assign(&row);
    Arc::new(a)
}

#[test]
fn singular_matrix_is_reported_identically() {
    let a = singular_120();
    let b = Arc::new(rhs(120, 21));
    {
        let (a, b) = (Arc::clone(&a), Arc::clone(&b));
        let outcome = same_outcome("solve(singular)", move |w| {
            solve(&a.view(), &b.view(), w).map(|x| x.iter().map(|v| v.to_bits()).collect())
        });
        assert!(outcome.is_err(), "solve of a singular matrix must fail");
    }
    {
        let a = Arc::clone(&a);
        let outcome = same_outcome("inv(singular)", move |w| {
            inv(&a.view(), w).map(|x| bits_of(&[&x]))
        });
        assert!(outcome.is_err(), "inv of a singular matrix must fail");
    }
    {
        let a = Arc::clone(&a);
        let outcome = same_outcome("lu(singular)", move |w| {
            lu(&a.view(), w).map(|(p, l, u)| bits_of(&[&p, &l, &u]))
        });
        assert!(outcome.is_err(), "lu of a singular matrix must fail");
    }
    // det may report 0 or a singular-matrix error; it must not depend on
    // `workers` and must not be a non-zero value.
    let outcome = same_outcome("det(singular)", move |w| {
        det(&a.view(), w).map(|d| vec![d.to_bits()])
    });
    if let Ok(bits) = &outcome {
        let d = f64::from_bits(bits[0]);
        assert!(d.abs() < 1e-10, "det of a singular matrix = {d}");
    }
}

#[test]
fn non_positive_definite_is_reported_identically() {
    // Symmetric with one negative eigenvalue: SPD matrix minus a rank-one
    // term that pushes one direction below zero.
    let mut a = spd(120, 22);
    let v = rhs(120, 22);
    let scale = 20.0 / v.dot(&v);
    for i in 0..120 {
        for j in 0..120 {
            a[[i, j]] -= scale * v[i] * v[j];
        }
    }
    let at = a.t().to_owned();
    let a = Arc::new((&a + &at) * 0.5);
    let outcome = same_outcome("cholesky(indefinite)", move |w| {
        cholesky(&a.view(), w).map(|l| bits_of(&[&l]))
    });
    assert!(
        outcome.is_err(),
        "cholesky of an indefinite matrix must fail"
    );
}

#[test]
fn rank_deficient_tall_is_handled_identically() {
    // 200x120 of exact rank 40.
    let a = Arc::new(low_rank(200, 120, 40, 23));
    let b = Arc::new(rhs(200, 23));
    {
        let (a, b) = (Arc::clone(&a), Arc::clone(&b));
        // Documented result: Ok, with the true rank and the minimum-norm
        // solution.
        let outcome = same_outcome("lstsq(rank-deficient)", move |w| {
            lstsq(&a.view(), &b.view(), w).map(|r| {
                let mut bits: Vec<u64> = r.x.iter().map(|v| v.to_bits()).collect();
                bits.push(r.rank as u64);
                bits
            })
        });
        match outcome {
            Ok(bits) => assert_eq!(bits.last().copied(), Some(40), "lstsq rank"),
            Err((_, msg)) => panic!("lstsq of a rank-deficient matrix failed: {msg}"),
        }
    }
    let outcome = same_outcome("qr(rank-deficient)", move |w| {
        qr(&a.view(), w).map(|(q, r)| bits_of(&[&q, &r]))
    });
    assert!(outcome.is_ok(), "qr is defined for rank-deficient input");
}
