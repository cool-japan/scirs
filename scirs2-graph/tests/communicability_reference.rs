//! Communicability and subgraph centrality, which are elements of the exponential of the
//! adjacency matrix, against reference values (mpmath, 120 digits).

use scirs2_graph::centrality::advanced_centrality::{communicability, subgraph_centrality};

const EDGES: [(usize, usize, f64); 4] = [(0, 1, 1.0), (0, 2, 2.0), (0, 3, 0.5), (1, 2, 1.5)];
const EXPECTED: [[f64; 4]; 4] = [
    [
        7.5920056869768135,
        6.136935863093401,
        7.895205796822638,
        1.3249373815984744,
    ],
    [
        6.136935863093401,
        5.645931940592741,
        6.678153198273286,
        0.8651520901429134,
    ],
    [
        7.895205796822638,
        6.678153198273286,
        8.56504256016885,
        1.162353699965484,
    ],
    [
        1.3249373815984744,
        0.8651520901429134,
        1.162353699965484,
        1.2122867068290504,
    ],
];

#[test]
fn communicability_is_the_exponential() {
    let g = communicability(&EDGES, 4).expect("communicability");
    let s = subgraph_centrality(&EDGES, 4).expect("subgraph centrality");
    for i in 0..4 {
        for j in 0..4 {
            let error = (g[i][j] - EXPECTED[i][j]).abs();
            assert!(error < 1e-13, "({i}, {j}): error {error:.2e}");
        }
        assert!((s[i] - EXPECTED[i][i]).abs() < 1e-13, "centrality of {i}");
    }
}
