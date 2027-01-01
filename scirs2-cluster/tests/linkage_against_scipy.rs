//! Linkage matrices computed with scipy.cluster.hierarchy.linkage (SciPy 1.18.1)

use scirs2_cluster::hierarchy::{linkage, parallel_linkage, LinkageMethod, Metric};
use scirs2_core::ndarray::{array, Array2};

/// Fourteen points in space without equal distances between clusters
fn points() -> Array2<f64> {
    Array2::from_shape_fn((14, 3), |(i, k)| match k {
        0 => ((i * i * 17 + i * 5) % 53) as f64 / 4.0,
        1 => ((i * i * i * 7 + i * 11) % 47) as f64 / 3.0,
        _ => ((i * 29) % 31) as f64 / 5.0 + i as f64 / 7.0,
    })
}

type Merges = [(usize, usize, f64, usize); 13];

#[rustfmt::skip]
fn expected() -> Vec<(LinkageMethod, Merges)> {
    vec![
        (LinkageMethod::Single, [
            (8, 12, 1.323783829829445, 2),
            (5, 7, 1.8746972544702698, 2),
            (1, 4, 1.9837791758646184, 2),
            (13, 14, 2.0233388808495154, 3),
            (2, 15, 2.0531831931149727, 3),
            (9, 11, 2.0801417730333593, 2),
            (3, 6, 2.569444781516189, 2),
            (18, 20, 2.9360618494291755, 5),
            (16, 21, 3.0845566611619204, 7),
            (17, 22, 3.6856658357834373, 10),
            (10, 23, 4.237798277450545, 11),
            (19, 24, 4.907722176473649, 13),
            (0, 25, 5.657455999830902, 14),
        ]),
        (LinkageMethod::Complete, [
            (8, 12, 1.323783829829445, 2),
            (5, 7, 1.8746972544702698, 2),
            (1, 4, 1.9837791758646184, 2),
            (9, 11, 2.0801417730333593, 2),
            (2, 15, 2.1581478264512666, 3),
            (3, 6, 2.569444781516189, 2),
            (13, 14, 3.1069375958473633, 3),
            (10, 20, 5.5638307982834485, 4),
            (18, 19, 6.014751329863165, 5),
            (16, 22, 6.493771654037782, 7),
            (0, 21, 7.564771332044509, 5),
            (17, 23, 10.495713680781037, 9),
            (24, 25, 17.273490529035797, 14),
        ]),
        (LinkageMethod::Average, [
            (8, 12, 1.323783829829445, 2),
            (5, 7, 1.8746972544702698, 2),
            (1, 4, 1.9837791758646184, 2),
            (9, 11, 2.0801417730333593, 2),
            (2, 15, 2.10566550978312, 3),
            (13, 14, 2.5651382383484393, 3),
            (3, 6, 2.569444781516189, 2),
            (18, 20, 4.455361983575223, 5),
            (10, 19, 4.721791249675783, 4),
            (16, 21, 5.199241164732013, 7),
            (0, 22, 6.265660432541027, 5),
            (17, 23, 7.239940046655738, 9),
            (24, 25, 9.352401308060438, 14),
        ]),
        (LinkageMethod::Weighted, [
            (8, 12, 1.323783829829445, 2),
            (5, 7, 1.8746972544702698, 2),
            (1, 4, 1.9837791758646184, 2),
            (9, 11, 2.0801417730333593, 2),
            (2, 15, 2.10566550978312, 3),
            (13, 14, 2.5651382383484393, 3),
            (3, 6, 2.569444781516189, 2),
            (18, 20, 4.487869327999605, 5),
            (16, 19, 4.610537299354895, 5),
            (0, 10, 5.657455999830902, 2),
            (21, 22, 6.6573191837770285, 10),
            (17, 24, 8.281041364760918, 12),
            (23, 25, 11.758197827303494, 14),
        ]),
        (LinkageMethod::Ward, [
            (8, 12, 1.323783829829445, 2),
            (5, 7, 1.8746972544702698, 2),
            (1, 4, 1.9837791758646184, 2),
            (9, 11, 2.0801417730333593, 2),
            (2, 15, 2.178060049271207, 3),
            (3, 6, 2.569444781516189, 2),
            (13, 14, 2.929250147186501, 3),
            (10, 20, 5.603166958940781, 4),
            (18, 19, 6.5173032380424525, 5),
            (0, 21, 7.4422182341623095, 5),
            (16, 22, 7.794178230302044, 7),
            (17, 24, 11.977904591901638, 9),
            (23, 25, 21.58195601415278, 14),
        ]),
        (LinkageMethod::Centroid, [
            (8, 12, 1.323783829829445, 2),
            (5, 7, 1.8746972544702698, 2),
            (2, 15, 1.8862553336368513, 3),
            (1, 4, 1.9837791758646184, 2),
            (9, 11, 2.0801417730333593, 2),
            (13, 14, 2.5368050415028156, 3),
            (3, 6, 2.569444781516189, 2),
            (16, 20, 4.206901150520349, 5),
            (10, 19, 4.574966664342352, 4),
            (17, 21, 4.611098025416506, 7),
            (0, 22, 5.883590115997309, 5),
            (18, 23, 6.790833595249359, 9),
            (24, 25, 8.512038243671629, 14),
        ]),
        (LinkageMethod::Median, [
            (8, 12, 1.323783829829445, 2),
            (5, 7, 1.8746972544702698, 2),
            (2, 15, 1.8862553336368513, 3),
            (1, 4, 1.9837791758646184, 2),
            (9, 11, 2.0801417730333593, 2),
            (13, 14, 2.5368050415028156, 3),
            (3, 6, 2.569444781516189, 2),
            (16, 20, 4.227580086766267, 5),
            (17, 19, 4.378175232599415, 5),
            (10, 22, 5.338340549140163, 6),
            (21, 23, 6.190576950874117, 11),
            (18, 24, 8.76259443960902, 13),
            (0, 25, 12.75137276776977, 14),
        ]),
    ]
}

#[test]
fn every_method_gives_the_matrix_of_scipy() {
    for (method, merges) in expected() {
        let serial = linkage(points().view(), method, Metric::Euclidean).expect("linkage");
        let parallel =
            parallel_linkage(points().view(), method, Metric::Euclidean).expect("parallel_linkage");
        assert_eq!(serial, parallel);
        for (row, (first, second, distance, size)) in serial.rows().into_iter().zip(merges) {
            assert_eq!(
                (row[0] as usize, row[1] as usize, row[3] as usize),
                (first, second, size),
                "{method:?}"
            );
            assert!(
                (row[2] - distance).abs() < 1e-9,
                "{method:?}: {} instead of {distance}",
                row[2]
            );
        }
    }
}

#[test]
fn heights_with_the_manhattan_metric() {
    let expected = [
        2.195238095238095,
        2.7642857142857147,
        3.0142857142857142,
        3.2785714285714285,
        3.3547619047619053,
        3.854761904761906,
        4.188095238095237,
        6.098809523809525,
        6.377777777777777,
        7.069285714285715,
        10.185714285714287,
        10.274999999999999,
        13.837142857142858,
    ];
    let z = linkage(points().view(), LinkageMethod::Average, Metric::Manhattan).expect("linkage");
    for (found, expected) in z.column(2).iter().zip(expected) {
        assert!((found - expected).abs() < 1e-9);
    }
}

/// Three points, for which Centroid and Median had no room for their centres
#[test]
fn three_points() {
    let points = array![[0.0f32, 0.0], [3.0, 0.0], [0.0, 10.0]];
    // The third point is 10.11 from the middle of the others, and for Ward sqrt(4/3) times that
    let to_middle = (1.5f32 * 1.5 + 100.0).sqrt();
    for (method, height) in [
        (LinkageMethod::Centroid, to_middle),
        (LinkageMethod::Median, to_middle),
        (LinkageMethod::Ward, (4.0f32 / 3.0).sqrt() * to_middle),
    ] {
        let z = linkage(points.view(), method, Metric::Euclidean).expect("linkage");
        assert_eq!((z[[0, 0]], z[[0, 1]], z[[0, 2]]), (0.0, 1.0, 3.0));
        assert!((z[[1, 2]] - height).abs() < 1e-5, "{method:?}");
        // Distances between centres of clusters need Euclidean distances between points
        for metric in [Metric::Manhattan, Metric::Cosine] {
            assert!(linkage(points.view(), method, metric).is_err());
            assert!(parallel_linkage(points.view(), method, metric).is_err());
        }
    }
}
