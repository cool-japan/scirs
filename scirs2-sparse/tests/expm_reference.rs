//! The exponential of sparse matrices and its action against reference values (mpmath, 120
//! digits; the second matrix: SciPy-independent closed form of a nilpotent shift).

use scirs2_sparse::csr::CsrMatrix;
use scirs2_sparse::linalg::{expm, expm_multiply, AsLinearOperator};

fn sparse(rows: &[&[f64]]) -> CsrMatrix<f64> {
    let (mut i, mut j, mut v) = (vec![], vec![], vec![]);
    for (r, row) in rows.iter().enumerate() {
        for (c, x) in row.iter().enumerate() {
            if *x != 0.0 {
                i.push(r);
                j.push(c);
                v.push(*x);
            }
        }
    }
    CsrMatrix::new(v, i, j, (rows.len(), rows.len())).expect("matrix")
}

const A: [&[f64]; 3] = [&[12.0, -7.0, 3.0], &[4.0, -15.0, 6.0], &[-3.0, 11.0, 7.0]];
const EXP_A: [[f64; 3]; 3] = [
    [25499.723177028744, 4999.128093521962, 28787.45026157546],
    [-2161.5899343027772, 2383.738270317337, 4055.6893494984442],
    [-27165.65598358599, 6624.533335085746, -3017.8292563900627],
];
const B: [&[f64]; 3] = [&[1.0, -2.0, 0.5], &[2.0, 1.0, 0.25], &[0.0, 0.5, 3.0]];
const EXP_B: [[f64; 3]; 3] = [
    [-0.9091958485864331, -2.16341922670002, 1.8859693320370563],
    [2.7612479046387093, -0.6102815096170884, 3.9321280557119755],
    [2.3913147117547577, 3.081626687914435, 21.281484089059685],
];

fn error(x: impl Fn(usize, usize) -> f64, expected: &[[f64; 3]; 3]) -> f64 {
    let (mut d, mut s) = (0.0_f64, 0.0_f64);
    for (i, row) in expected.iter().enumerate() {
        for (j, e) in row.iter().enumerate() {
            d += (x(i, j) - e).abs();
            s += e.abs();
        }
    }
    d / s
}

#[test]
fn exponential() {
    for (rows, expected) in [(A, EXP_A), (B, EXP_B)] {
        let e = expm(&sparse(&rows)).expect("expm");
        let error = error(|i, j| e.get(i, j), &expected);
        assert!(error < 1e-13, "relative error {error:.2e}");
    }
}

#[test]
fn small_elements_are_kept() {
    let e = expm(&sparse(&[&[0.0, 1e-20], &[0.0, 0.0]])).expect("expm");
    assert_eq!(e.get(0, 1), 1e-20);
}

#[test]
fn action_on_vectors() {
    for (rows, expected) in [(A, EXP_A), (B, EXP_B)] {
        let a = sparse(&rows);
        let operator = a.as_linear_operator();
        let columns: Vec<Vec<f64>> = (0..3)
            .map(|j| {
                let mut e = vec![0.0; 3];
                e[j] = 1.0;
                expm_multiply(operator.as_ref(), &e, 1.0, Some(3), Some(1e-12)).expect("action")
            })
            .collect();
        let error = error(|i, j| columns[j][i], &expected);
        assert!(error < 1e-13, "relative error {error:.2e}");
    }
}

/// A subspace that is too small for one step: the function has to divide the interval.
#[test]
fn action_with_a_small_subspace() {
    let n = 60;
    let rows: Vec<Vec<f64>> = (0..n)
        .map(|i| {
            (0..n)
                .map(|j| match j as i64 - i as i64 {
                    0 => -4.0,
                    1 => 2.5,
                    -1 => 1.5,
                    _ => 0.0,
                })
                .collect()
        })
        .collect();
    let a = sparse(&rows.iter().map(|r| r.as_slice()).collect::<Vec<_>>());
    let v: Vec<f64> = (0..n).map(|i| (i as f64 * 0.3).cos()).collect();
    let e = expm(
        &CsrMatrix::from_raw_csr(
            a.data.iter().map(|x| x * 5.0).collect(),
            a.indptr.clone(),
            a.indices.clone(),
            (n, n),
        )
        .expect("matrix"),
    )
    .expect("expm");
    let x = expm_multiply(
        a.as_linear_operator().as_ref(),
        &v,
        5.0,
        Some(8),
        Some(1e-9),
    )
    .expect("action");
    for (i, x) in x.iter().enumerate() {
        let expected: f64 = (0..n).map(|j| e.get(i, j) * v[j]).sum();
        assert!(
            (x - expected).abs() < 1e-8,
            "{i}: {x} instead of {expected}"
        );
    }
}
