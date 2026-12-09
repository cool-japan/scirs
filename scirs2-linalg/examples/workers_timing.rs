//! Wall-clock comparison of `workers = None` against `workers = Some(n)` for
//! the dense factorisations that honour `workers`.
//!
//! Run in release mode:
//!
//! ```text
//! cargo run --release -p scirs2-linalg --example workers_timing [-- n1 n2 ... [--workers k]]
//! ```
//!
//! Defaults: sizes 300 and 1000, `workers = Some(4)`, 3 repetitions
//! (`--reps r`). The `None` and `Some(n)` runs are interleaved so both see the
//! same machine load, and each cell reports the minimum. Results are also
//! checked to be bit-identical.

use scirs2_core::ndarray::{Array1, Array2};
use scirs2_linalg::lowrank::truncated_svd;
use scirs2_linalg::{cholesky, eigh, inv, lstsq, lu, qr, solve, svd};
use std::time::{Duration, Instant};

/// Seeded `I + (0.25 / sqrt(n)) * M` with `M` uniform in [-1, 1).
fn general(n: usize, seed: u64) -> Array2<f64> {
    let mut state = seed.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut next = move || {
        state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^= z >> 31;
        ((z >> 11) as f64 / (1u64 << 53) as f64) * 2.0 - 1.0
    };
    let scale = 0.25 / (n as f64).sqrt();
    let mut a = Array2::from_shape_fn((n, n), |_| scale * next());
    for i in 0..n {
        a[[i, i]] += 1.0;
    }
    a
}

fn spd(n: usize) -> Array2<f64> {
    let g = general(n, 1);
    let s = g.dot(&g.t());
    let st = s.t().to_owned();
    (&s + &st) * 0.5
}

/// Minimum wall time of `f(None)` and `f(Some(n))` over `reps` interleaved
/// runs, plus one result of each.
fn time_pair<T>(
    reps: usize,
    some: Option<usize>,
    f: &dyn Fn(Option<usize>) -> T,
) -> (Duration, Duration, T, T) {
    let run = |w: Option<usize>| {
        let start = Instant::now();
        let out = f(w);
        (start.elapsed(), out)
    };
    let (mut t_seq, mut r_seq) = run(None);
    let (mut t_par, mut r_par) = run(some);
    for _ in 1..reps {
        let (t, r) = run(None);
        if t < t_seq {
            t_seq = t;
            r_seq = r;
        }
        let (t, r) = run(some);
        if t < t_par {
            t_par = t;
            r_par = r;
        }
    }
    (t_seq, t_par, r_seq, r_par)
}

fn bits(arrays: &[&Array2<f64>]) -> Vec<u64> {
    arrays
        .iter()
        .flat_map(|a| a.iter().map(|x| x.to_bits()))
        .collect()
}

fn main() {
    let mut sizes = Vec::new();
    let mut workers = 4usize;
    let mut reps = 3usize;
    let mut args = std::env::args().skip(1);
    while let Some(arg) = args.next() {
        if arg == "--workers" {
            workers = args.next().and_then(|w| w.parse().ok()).unwrap_or(workers);
        } else if arg == "--reps" {
            reps = args
                .next()
                .and_then(|r| r.parse().ok())
                .unwrap_or(reps)
                .max(1);
        } else if let Ok(n) = arg.parse::<usize>() {
            sizes.push(n);
        }
    }
    if sizes.is_empty() {
        sizes = vec![300, 1000];
    }
    let some = Some(workers);

    println!("| op | n | None (ms) | Some({workers}) (ms) | speed-up | bit-identical |");
    println!("|---|---|---|---|---|---|");
    for &n in &sizes {
        let a = general(n, 2);
        let s = spd(n);
        let b = Array1::from_shape_fn(n, |i| (i as f64 * 0.37).sin());
        let tall = general(n, 3)
            .slice(scirs2_core::ndarray::s![.., ..(n * 2 / 5).max(1)])
            .to_owned();

        type Op<'a> = (&'a str, Box<dyn Fn(Option<usize>) -> Vec<u64> + 'a>);
        let ops: Vec<Op> = vec![
            (
                "cholesky",
                Box::new(|w| bits(&[&cholesky(&s.view(), w).expect("cholesky")])),
            ),
            (
                "qr",
                Box::new(|w| {
                    let (q, r) = qr(&a.view(), w).expect("qr");
                    bits(&[&q, &r])
                }),
            ),
            (
                "lu",
                Box::new(|w| {
                    let (p, l, u) = lu(&a.view(), w).expect("lu");
                    bits(&[&p, &l, &u])
                }),
            ),
            (
                "svd",
                Box::new(|w| {
                    let (u, sv, vt) = svd(&a.view(), false, w).expect("svd");
                    let sv = sv.insert_axis(scirs2_core::ndarray::Axis(0));
                    bits(&[&u, &sv, &vt])
                }),
            ),
            (
                "eigh",
                Box::new(|w| {
                    let (vals, vecs) = eigh(&s.view(), w).expect("eigh");
                    let vals = vals.insert_axis(scirs2_core::ndarray::Axis(0));
                    bits(&[&vals, &vecs])
                }),
            ),
            (
                "inv",
                Box::new(|w| bits(&[&inv(&a.view(), w).expect("inv")])),
            ),
            (
                "solve",
                Box::new(|w| {
                    let x = solve(&a.view(), &b.view(), w).expect("solve");
                    bits(&[&x.insert_axis(scirs2_core::ndarray::Axis(0))])
                }),
            ),
            (
                "lstsq(tall)",
                Box::new(|w| {
                    let r = lstsq(&tall.view(), &b.view(), w).expect("lstsq");
                    bits(&[&r.x.insert_axis(scirs2_core::ndarray::Axis(0))])
                }),
            ),
            (
                "truncated_svd",
                Box::new(|w| {
                    let (u, sv, vt) = truncated_svd(&a.view(), 10, w).expect("truncated_svd");
                    let sv = sv.insert_axis(scirs2_core::ndarray::Axis(0));
                    bits(&[&u, &sv, &vt])
                }),
            ),
        ];

        for (name, op) in &ops {
            let (t_seq, t_par, r_seq, r_par) = time_pair(reps, some, op.as_ref());
            println!(
                "| {name} | {n} | {:.1} | {:.1} | {:.2}x | {} |",
                t_seq.as_secs_f64() * 1e3,
                t_par.as_secs_f64() * 1e3,
                t_seq.as_secs_f64() / t_par.as_secs_f64().max(1e-12),
                if r_seq == r_par { "yes" } else { "NO" }
            );
        }
    }
}
