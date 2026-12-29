//! The matrix exponentials and logarithms of the crate against reference values (mpmath, 120
//! digits).

use scirs2_core::ndarray::{array, Array2};
use scirs2_integrate::geometric::{ExponentialMap, GLn, Gln};
use scirs2_integrate::specialized::quantum::tdhf::propagation::matrix_exp_pade4;

fn cases() -> [(Array2<f64>, Array2<f64>); 2] {
    [
        (
            array![[12.0, -7.0, 3.0], [4.0, -15.0, 6.0], [-3.0, 11.0, 7.0]],
            array![
                [25499.723177028744, 4999.128093521962, 28787.45026157546],
                [-2161.5899343027772, 2383.738270317337, 4055.6893494984442],
                [-27165.65598358599, 6624.533335085746, -3017.8292563900627]
            ],
        ),
        (
            array![[1.0, -2.0, 0.5], [2.0, 1.0, 0.25], [0.0, 0.5, 3.0]],
            array![
                [-0.9091958485864331, -2.16341922670002, 1.8859693320370563],
                [2.7612479046387093, -0.6102815096170884, 3.9321280557119755],
                [2.3913147117547577, 3.081626687914435, 21.281484089059685]
            ],
        ),
    ]
}

fn relative_error(x: &Array2<f64>, expected: &Array2<f64>) -> f64 {
    let sum = |a: &Array2<f64>| a.iter().map(|x| x.abs()).sum::<f64>();
    sum(&(x - expected)) / sum(expected)
}

#[test]
fn propagator_of_time_dependent_hartree_fock() {
    for (a, expected) in cases() {
        let error = relative_error(&matrix_exp_pade4(&a), &expected);
        assert!(error < 1e-13, "relative error {error:.2e}");
    }
}

#[test]
fn exponential_map_of_the_general_linear_group() {
    for (matrix, expected) in cases() {
        let error = relative_error(&GLn::exp(&Gln { n: 3, matrix }).matrix, &expected);
        assert!(error < 1e-13, "relative error {error:.2e}");
    }
}

#[test]
fn logarithm_of_the_general_linear_group() {
    let matrix = array![[1.0, -2.0, 0.5], [2.0, 1.0, 0.25], [0.0, 0.5, 3.0]];
    let expected = array![
        [0.8210227527574563, -1.1266076120200268, 0.22494309778884253],
        [
            1.1014036985906204,
            0.8084207960427531,
            -0.013548018252610197
        ],
        [
            -0.10081565371762517,
            0.17453527093002993,
            1.1032992648923723
        ]
    ];
    let error = relative_error(&GLn { n: 3, matrix }.log().matrix, &expected);
    assert!(error < 1e-14, "relative error {error:.2e}");
}
