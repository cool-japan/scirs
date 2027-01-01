//! Natural neighbor interpolation against values from the definition
//!
//! The reference values were computed with SciPy: the cells as `HalfspaceIntersection`,
//! their areas and volumes with `ConvexHull`.

use scirs2_core::ndarray::{array, Array1, Array2};
use scirs2_interpolate::voronoi::extrapolation::{
    constant_value_extrapolation, inverse_distance_extrapolation, linear_gradient_extrapolation,
    nearest_neighbor_extrapolation, Extrapolation,
};
use scirs2_interpolate::voronoi::gradient::GradientEstimation;
use scirs2_interpolate::voronoi::natural::{
    make_laplace_interpolator, make_sibson_interpolator, NaturalNeighborInterpolator,
};
use scirs2_interpolate::voronoi::voronoi_cell::VoronoiDiagram;

fn plane_points() -> Array2<f64> {
    Array2::from_shape_fn((49, 2), |(row, axis)| {
        let (i, j) = ((row / 7) as f64, (row % 7) as f64);
        match axis {
            0 => i + 0.3 * (12.9 * i + 4.1 * j).sin(),
            _ => j + 0.3 * (7.3 * i + 9.7 * j).cos(),
        }
    })
}

fn space_points() -> Array2<f64> {
    Array2::from_shape_fn((64, 3), |(row, axis)| {
        let (i, j, k) = ((row / 16) as f64, (row / 4 % 4) as f64, (row % 4) as f64);
        match axis {
            0 => i + 0.3 * (12.9 * i + 4.1 * j + 2.3 * k).sin(),
            1 => j + 0.3 * (7.3 * i + 9.7 * j + 5.9 * k).cos(),
            _ => k + 0.3 * (3.1 * i + 8.3 * j + 6.7 * k).sin(),
        }
    })
}

fn values(points: &Array2<f64>, f: impl Fn(&[f64]) -> f64) -> Array1<f64> {
    points.rows().into_iter().map(|p| f(&p.to_vec())).collect()
}

fn curved(p: &[f64]) -> f64 {
    (-p[0] / 3.0).exp() * p[1].sin() + p.get(2).map_or(0.0, |z| z * z)
}

fn both(points: &Array2<f64>, f: impl Fn(&[f64]) -> f64) -> [NaturalNeighborInterpolator<f64>; 2] {
    let values = values(points, f);
    [
        make_sibson_interpolator(points.clone(), values.clone()).expect("sibson"),
        make_laplace_interpolator(points.clone(), values).expect("laplace"),
    ]
}

#[test]
fn values_from_the_definition() {
    let plane = [
        (array![2.5, 2.5], [0.1929561056286, 0.1984385309378]),
        (array![3.3, 1.7], [0.3245615562938, 0.3217301622595]),
        (array![0.9, 4.6], [-0.6055186192677, -0.6116331371541]),
        (array![5.1, 5.2], [-0.1301956449594, -0.1320634716471]),
    ];
    let space = [
        (array![1.5, 1.5, 1.5], [3.0352493644222, 3.0468718241135]),
        (array![1.2, 1.9, 0.8], [1.3951596428658, 1.3972037979774]),
        (array![2.1, 0.9, 1.7], [3.4479378418463, 3.4341182629352]),
    ];
    for (points, references) in [(plane_points(), &plane[..]), (space_points(), &space[..])] {
        let interpolators = both(&points, curved);
        for (query, expected) in references {
            for (interpolator, expected) in interpolators.iter().zip(expected) {
                let result = interpolator.interpolate(&query.view()).expect("value");
                assert!(
                    (result - expected).abs() < 1e-11,
                    "{query}: {result} for {expected}"
                );
            }
        }
    }
}

#[test]
fn cells_from_the_definition() {
    let cases = [
        (
            plane_points(),
            6.5,
            [
                (0, 1.0367729969348),
                (24, 1.1653776132073),
                (40, 0.8644430748487),
            ],
        ),
        (
            space_points(),
            3.5,
            [
                (0, 1.1441573733649),
                (21, 0.9460739244137),
                (42, 1.1493200549639),
            ],
        ),
    ];
    for (points, high, references) in cases {
        let dim = points.ncols();
        let bounds = Array1::from_shape_fn(2 * dim, |i| if i < dim { -0.5 } else { high });
        let zeros = Array1::zeros(points.nrows());
        let diagram =
            VoronoiDiagram::new(points.view(), zeros.view(), Some(bounds)).expect("diagram");
        for (i, expected) in references {
            let mut cell = diagram.cells[i].clone();
            assert!((cell.measure - expected).abs() < 1e-11, "{i}");
            cell.compute_measure().expect("measure");
            assert!((cell.measure - expected).abs() < 1e-11, "{i} from vertices");
        }
        let total: f64 = diagram.cells.iter().map(|c| c.measure).sum();
        assert!((total - (high + 0.5).powi(dim as i32)).abs() < 1e-9);

        for (i, cell) in diagram.cells.iter().enumerate() {
            for &j in &cell.neighbors {
                assert!(diagram.cells[j].neighbors.contains(&i), "{i} and {j}");
            }
            // Cells only share their borders.
            let (_, own) = cell.intersection(cell).expect("intersection");
            assert!((own - cell.measure).abs() < 1e-10);
            let (_, common) = cell
                .intersection(&diagram.cells[(i + 1) % points.nrows()])
                .expect("intersection");
            assert!(common.abs() < 1e-10);
        }
    }
}

/// The values from the list of known defects, and a grid
#[test]
fn planes_are_reproduced() {
    let plane = |p: &[f64]| 2.0 * p[0] - p[1] + 1.0 + p.get(2).map_or(0.0, |z| 3.0 * z);
    for interpolator in both(&plane_points(), plane) {
        for (query, expected) in [(array![2.5, 2.5], 3.5), (array![3.3, 1.7], 5.9)] {
            let result = interpolator.interpolate(&query.view()).expect("value");
            assert!((result - expected).abs() < 1e-12);
        }
        for i in 0..400 {
            let query = array![0.5 + (i % 20) as f64 * 0.26, 0.5 + (i / 20) as f64 * 0.26];
            let result = interpolator.interpolate(&query.view()).expect("value");
            assert!((result - plane(&query.to_vec())).abs() < 1e-11, "{query}");
            let gradient = interpolator.gradient(&query.view()).expect("gradient");
            assert!((gradient[0] - 2.0).abs() < 1e-6, "{query}: {gradient}");
            assert!((gradient[1] + 1.0).abs() < 1e-6, "{query}: {gradient}");
        }
    }
    for interpolator in both(&space_points(), plane) {
        for i in 0..64 {
            let query = array![
                0.5 + (i % 4) as f64 * 0.66,
                0.5 + (i / 4 % 4) as f64 * 0.66,
                0.5 + (i / 16) as f64 * 0.66
            ];
            let result = interpolator.interpolate(&query.view()).expect("value");
            assert!((result - plane(&query.to_vec())).abs() < 1e-11, "{query}");
            let gradient = interpolator.gradient(&query.view()).expect("gradient");
            for (g, expected) in gradient.iter().zip([2.0, -1.0, 3.0]) {
                assert!((g - expected).abs() < 1e-6, "{query}: {gradient}");
            }
        }
    }
}

/// Regular grids, where all natural neighbors lie on common circles, up to the hull
#[test]
fn grids_with_their_borders() {
    for scale in [1e-6, 1.0, 1e5] {
        let f = |p: &[f64]| (2.0 * p[0] - 3.0 * p[1] + 5.0 * p[2]) / scale;
        let grid = Array2::from_shape_fn((27, 3), |(row, axis)| {
            scale * (row / 3_usize.pow(axis as u32) % 3) as f64
        });
        for interpolator in both(&grid, f) {
            for i in 0..11_usize.pow(3) {
                let query = Array1::from_shape_fn(3, |axis| {
                    scale * 0.2 * (i / 11_usize.pow(axis as u32) % 11) as f64
                });
                let result = interpolator.interpolate(&query.view()).expect("value");
                let expected = f(&query.to_vec());
                assert!((result - expected).abs() < 1e-9, "{query}: {result}");
            }
        }
    }
}

/// On a sloping border of the hull, from very close to a data point to the middle
#[test]
fn points_on_the_hull() {
    let points = array![[0.1, 0.2], [1.3, 0.9], [0.4, 1.7], [0.7, 0.55], [0.6, 0.9]];
    let f = |p: &[f64]| 4.0 * p[0] + 7.0 * p[1];
    for interpolator in both(&points, f) {
        for exponent in 1..26 {
            let t = 0.5_f64.powi(exponent);
            let query = array![0.1 + 1.2 * t, 0.2 + 0.7 * t];
            let result = interpolator.interpolate(&query.view()).expect("value");
            assert!((result - f(&query.to_vec())).abs() < 1e-9, "{t}: {result}");
            let gradient = interpolator.gradient(&query.view()).expect("gradient");
            assert!((gradient[0] - 4.0).abs() < 1e-6, "{t}: {gradient}");
            assert!((gradient[1] - 7.0).abs() < 1e-6, "{t}: {gradient}");
        }
    }
    let single = points.mapv(|v| v as f32);
    let values: Array1<f32> = single
        .rows()
        .into_iter()
        .map(|p| 4.0 * p[0] + 7.0 * p[1])
        .collect();
    let interpolator = make_sibson_interpolator(single, values).expect("f32");
    for i in 1..50 {
        let t = i as f32 / 50.0;
        let query = array![0.1 + 1.2 * t, 0.2 + 0.7 * t];
        let result = interpolator.interpolate(&query.view()).expect("value");
        assert!(
            (result - 4.0 * query[0] - 7.0 * query[1]).abs() < 1e-4,
            "{t}: {result}"
        );
    }
}

#[test]
fn gradient_is_the_derivative() {
    for points in [plane_points(), space_points()] {
        let dim = points.ncols();
        for interpolator in both(&points, curved) {
            for i in 0..20 {
                let query = Array1::from_shape_fn(dim, |axis| {
                    0.7 + 1.6 * (0.37 * (i * (axis + 2)) as f64).sin().abs()
                });
                let gradient = interpolator.gradient(&query.view()).expect("gradient");
                for axis in 0..dim {
                    let value_at = |step: f64| {
                        let mut moved = query.clone();
                        moved[axis] += step;
                        interpolator.interpolate(&moved.view()).expect("value")
                    };
                    let expected = (value_at(1e-6) - value_at(-1e-6)) / 2e-6;
                    assert!(
                        (gradient[axis] - expected).abs() < 1e-4,
                        "{query}: {gradient}, {expected}"
                    );
                }
            }
        }
    }
}

#[test]
fn extrapolation_starts_at_the_hull() {
    // (0.9, 0.9) is outside of the triangle, but within the box around it.
    let points = array![[0.0, 0.0], [1.0, 0.0], [0.0, 1.0], [0.3, 0.3]];
    let f = |p: &[f64]| 1.0 + 2.0 * p[0] + 3.0 * p[1];
    for interpolator in both(&points, f) {
        for (query, outside) in [
            (array![0.9, 0.9], true),
            (array![0.4, 0.7], true),
            (array![0.4, 0.5], false),
            (array![0.4, 0.6], false),
        ] {
            let value = |params| {
                interpolator
                    .interpolate_or_extrapolate(&query.view(), &params)
                    .expect("value")
            };
            let plane = f(&query.to_vec());
            assert!((value(linear_gradient_extrapolation()) - plane).abs() < 1e-12);
            if outside {
                assert_eq!(value(constant_value_extrapolation(-7.0)), -7.0);
                let nearest = value(nearest_neighbor_extrapolation());
                assert!(nearest == 4.0 || nearest == 2.5 || nearest == 3.0);
                assert!((value(inverse_distance_extrapolation(3, 2.0)) - plane).abs() > 0.1);
            } else {
                assert!((value(constant_value_extrapolation(-7.0)) - plane).abs() < 1e-12);
            }
        }
    }
}

#[test]
fn errors() {
    let points = array![[0.0, 0.0], [1.0, 0.0], [0.0, 1.0], [1.0, 0.0]];
    assert!(make_sibson_interpolator(points, Array1::zeros(4)).is_err());
    let interpolator = &both(&plane_points(), curved)[0];
    assert!(interpolator
        .interpolate(&array![f64::NAN, 1.0].view())
        .is_err());
    assert!(interpolator.interpolate(&array![1.0].view()).is_err());
    // On a line the values are interpolated, but the gradient is not determined.
    let line = array![[0.0, 0.0], [1.0, 1.0], [3.0, 3.0]];
    for interpolator in both(&line, |p| p[0] + p[1]) {
        let query = array![2.0, 2.0];
        let result = interpolator.interpolate(&query.view()).expect("value");
        assert!((result - 4.0).abs() < 1e-12);
        assert!(interpolator.gradient(&query.view()).is_err());
    }
}

/// Cells of a regular grid are boxes, and their vertices lie on four bisectors.
#[test]
fn cells_of_a_grid() {
    let grid = Array2::from_shape_fn((125, 3), |(row, axis)| {
        0.1 * (row / 5_usize.pow(axis as u32) % 5) as f64
    });
    let bounds = array![0.0, 0.0, 0.0, 0.4, 0.4, 0.4];
    let diagram =
        VoronoiDiagram::new(grid.view(), Array1::zeros(125).view(), Some(bounds)).expect("diagram");
    for cell in &diagram.cells {
        let borders = cell
            .site
            .iter()
            .filter(|&&x| !(0.05..0.35).contains(&x))
            .count();
        let expected = 1e-3 * 0.5_f64.powi(borders as i32);
        assert!((cell.measure - expected).abs() < 1e-15, "{}", cell.site);
        assert_eq!(cell.neighbors.len(), 6 - borders);
        assert_eq!(cell.vertices.nrows(), 8);
    }
}
