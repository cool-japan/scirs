//! DCT and `fftfreq` against SciPy 1.17.1 and NumPy; the values were computed outside of this
//! workspace with `scipy.fft.dct(x, type, norm=...)`

use scirs2_fft::{dct, dct2, fftfreq, idct, idct2, DCTType};

type Case = (usize, &'static [f64], &'static [f64]);

/// `scipy.fft.dct(x, type, norm="ortho")`
const ORTHO: &[Case] = &[
    (
        1,
        &[3.0, -1.0, 4.0, 1.0],
        &[
            3.3650439694243306,
            -0.8865409139400634,
            1.0846562053669142,
            3.703247926875856,
        ],
    ),
    (
        2,
        &[3.0, -1.0, 4.0, 1.0],
        &[
            3.4999999999999996,
            -0.04642728548911612,
            0.4999999999999999,
            3.8076035123371375,
        ],
    ),
    (
        3,
        &[3.0, -1.0, 4.0, 1.0],
        &[
            3.1173165676349095,
            -1.4238795325112863,
            0.4238795325112871,
            3.8826834323650896,
        ],
    ),
    (
        4,
        &[3.0, -1.0, 4.0, 1.0],
        &[
            3.2019615731892177,
            -1.2651640765673362,
            3.0117989200172923,
            2.464927830295609,
        ],
    ),
    (
        1,
        &[3.0, -1.0, 4.0, 1.0, -5.0],
        &[
            1.2928932188134525,
            3.0,
            -3.82842712474619,
            5.0,
            1.2928932188134525,
        ],
    ),
    (
        2,
        &[3.0, -1.0, 4.0, 1.0, -5.0],
        &[
            0.894427190999916,
            4.068511571139997,
            -3.553156675338089,
            4.176986185696568,
            2.138943112964993,
        ],
    ),
    (
        3,
        &[3.0, -1.0, 4.0, 1.0, -5.0],
        &[
            2.18135942243501,
            2.144970134701188,
            -4.350459001803209,
            4.091468113636649,
            2.6408652635297325,
        ],
    ),
    (
        4,
        &[3.0, -1.0, 4.0, 1.0, -5.0],
        &[
            2.8917788304763667,
            0.6137488514083277,
            -1.788854381999832,
            6.191457615407992,
            -1.314070066476703,
        ],
    ),
    (
        1,
        &[3.0, -1.0, 4.0, 1.0, -5.0, 9.0, 2.0],
        &[
            4.70936199668497,
            -1.9936754981828206,
            4.0619673944830055,
            -4.787904132242769,
            0.5978657793452509,
            8.00632450181718,
            -2.6391072316645663,
        ],
    ),
    (
        2,
        &[3.0, -1.0, 4.0, 1.0, -5.0, 9.0, 2.0],
        &[
            4.913538149119955,
            -1.5706586449241793,
            3.158226957875295,
            -1.952975357341848,
            -1.532893423169337,
            9.20428805909183,
            -3.087552929570085,
        ],
    ),
    (
        3,
        &[3.0, -1.0, 4.0, 1.0, -5.0, 9.0, 2.0],
        &[
            3.615855326596319,
            -1.9888499835365985,
            4.366821645136151,
            -4.7458539030456555,
            -1.6494124556189356,
            8.690980261247455,
            -0.35228695758496364,
        ],
    ),
    (
        4,
        &[3.0, -1.0, 4.0, 1.0, -5.0, 9.0, 2.0],
        &[
            3.5639484407449906,
            -1.1587707877004871,
            3.488066933508586,
            -5.669467095138408,
            6.434889974656025,
            3.9800560667607843,
            -4.625732203370869,
        ],
    ),
];

/// `scipy.fft.dct([3, -1, 4, 1, -5], type)`
const PLAIN: &[(usize, &[f64])] = &[
    (1, &[6.0, 5.17157287525381, -10.0, 10.82842712474619, 6.0]),
    (
        2,
        &[
            4.0,
            12.865763251552565,
            -11.236067977499788,
            13.208790101860183,
            6.76393202250021,
        ],
    ),
    (
        3,
        &[
            5.655423483244745,
            5.540350451574639,
            -15.0,
            11.695717525925147,
            7.1085085392554666,
        ],
    ),
    (
        4,
        &[
            9.144607593763256,
            1.9408442817625577,
            -5.656854249492381,
            19.579108101084078,
            -4.155454415115255,
        ],
    ),
];

const TYPES: [DCTType; 4] = [
    DCTType::Type1,
    DCTType::Type2,
    DCTType::Type3,
    DCTType::Type4,
];

fn close(found: &[f64], expected: &[f64], what: &str) {
    assert_eq!(found.len(), expected.len(), "{what}");
    for (f, e) in found.iter().zip(expected) {
        assert!(
            (f - e).abs() < 1e-12 * found.len() as f64,
            "{what}: {found:?}, expected {expected:?}"
        );
    }
}

#[test]
fn orthogonal_transforms_equal_scipy() {
    for (kind, x, y) in ORTHO {
        let what = format!("type {kind}, {} values", x.len());
        let t = Some(TYPES[kind - 1]);
        close(&dct(x, t, Some("ortho")).expect("dct"), y, &what);
        close(
            &idct(y, t, Some("ortho")).expect("idct"),
            x,
            &format!("inverse, {what}"),
        );
    }
}

/// Half of SciPy's values, and for type 3 the inverse of type 2
#[test]
fn plain_transforms_are_scaled_as_documented() {
    let x = [3.0, -1.0, 4.0, 1.0, -5.0];
    for (kind, y) in PLAIN {
        let factor = if *kind == 3 { 0.2 } else { 0.5 };
        let expected: Vec<f64> = y.iter().map(|v| v * factor).collect();
        let found = dct(&x, Some(TYPES[kind - 1]), None).expect("dct");
        close(&found, &expected, &format!("type {kind}"));
    }
}

#[test]
fn every_inverse_undoes_its_transform() {
    for n in 2..40_usize {
        let x: Vec<f64> = (0..n).map(|i| ((i * i) as f64 * 0.7).sin() + 0.3).collect();
        for t in TYPES {
            for norm in [None, Some("ortho")] {
                let y = dct(&x, Some(t), norm).expect("dct");
                let back = idct(&y, Some(t), norm).expect("idct");
                close(&back, &x, &format!("{t:?}, {norm:?}, {n} values"));
            }
        }
    }
    let image = scirs2_core::ndarray::Array2::from_shape_fn((4, 5), |(i, j)| {
        ((3 * i + j * j) as f64).cos()
    });
    for t in TYPES {
        for norm in [None, Some("ortho")] {
            let y = dct2(&image.view(), Some(t), norm).expect("dct2");
            let back = idct2(&y.view(), Some(t), norm).expect("idct2");
            for (f, e) in back.iter().zip(&image) {
                assert!((f - e).abs() < 1e-12, "two dimensions, {t:?}, {norm:?}");
            }
        }
    }
}

/// `numpy.fft.fftfreq(n, d)`
#[test]
fn frequencies_of_odd_lengths() {
    for (d, step) in [(1.0, 1.0 / 7.0), (0.01, 100.0 / 7.0), (2.5, 0.4 / 7.0)] {
        let expected: Vec<f64> = [0.0, 1.0, 2.0, 3.0, -3.0, -2.0, -1.0]
            .iter()
            .map(|k| k * step)
            .collect();
        close(&fftfreq(7, d).expect("fftfreq"), &expected, "fftfreq(7)");
    }
    let expected: Vec<f64> = [0.0, 1.0, 2.0, -2.0, -1.0]
        .iter()
        .map(|k| k * 0.4)
        .collect();
    close(&fftfreq(5, 0.5).expect("fftfreq"), &expected, "fftfreq(5)");
}
