//! Shortest ways around polygons. The lengths were computed outside of this workspace: the
//! visible pairs of points with shapely 2.2.0, the shortest way with NetworkX.

use scirs2_core::ndarray::{array, Array2};
use scirs2_spatial::pathplanning::VisibilityGraphPlanner;

type Case = (Vec<Array2<f64>>, [f64; 2], [f64; 2], f64);

fn cases() -> Vec<Case> {
    let square = array![[1.0, 1.0], [2.0, 1.0], [2.0, 2.0], [1.0, 2.0]];
    let bay = array![
        [2.0, 0.0],
        [6.0, 0.0],
        [6.0, 1.0],
        [3.0, 1.0],
        [3.0, 4.0],
        [6.0, 4.0],
        [6.0, 5.0],
        [2.0, 5.0]
    ];
    let triangle = array![[4.0, 2.0], [5.0, 1.5], [5.5, 3.0]];
    let hexagon = array![
        [7.0, 2.0],
        [8.0, 1.0],
        [9.0, 2.0],
        [9.0, 3.0],
        [8.0, 4.0],
        [7.0, 3.0]
    ];
    let all = vec![bay.clone(), triangle, hexagon];
    vec![
        (
            vec![square.clone()],
            [1.0, 0.5],
            [4.0, 1.8],
            3.269556544854363,
        ),
        (vec![square], [0.5, 1.5], [4.0, 1.4], 3.7467145866236615),
        (vec![bay], [3.5, 2.5], [0.0, 2.5], 11.117038066139074),
        (all.clone(), [3.5, 3.0], [10.0, 2.2], 7.300497038061185),
        (all, [0.0, -1.0], [10.0, 6.0], 13.487680877585884),
    ]
}

#[test]
fn length_of_the_shortest_way() {
    for (obstacles, start, goal, expected) in cases() {
        for fast_path in [true, false] {
            for (from, to) in [(start, goal), (goal, start)] {
                let mut planner =
                    VisibilityGraphPlanner::new(obstacles.clone()).with_fast_path(fast_path);
                let path = planner.find_path(from, to).expect("find_path");
                let path = path.expect("there is a way");
                let what = format!("{from:?} to {to:?}: {:?}", path.nodes);
                assert!(
                    (path.cost - expected).abs() < 1e-9,
                    "{what}, {} {expected}",
                    path.cost
                );
                let steps = path.nodes.windows(2);
                let length: f64 = steps
                    .map(|s| (s[1][0] - s[0][0]).hypot(s[1][1] - s[0][1]))
                    .sum();
                assert!((length - expected).abs() < 1e-9, "{what}");
            }
        }
    }
}

/// The unit of length does not matter
#[test]
fn small_and_large_maps() {
    for scale in [1e-6, 1e6] {
        for (obstacles, start, goal, expected) in cases() {
            let scaled = obstacles.iter().map(|o| o * scale).collect();
            let mut planner = VisibilityGraphPlanner::new(scaled);
            let path = planner
                .find_path(start.map(|v| v * scale), goal.map(|v| v * scale))
                .expect("find_path");
            let cost = path.expect("there is a way").cost / scale;
            assert!(
                (cost - expected).abs() < 1e-6 * expected,
                "scale {scale}: {cost}, {expected}"
            );
        }
    }
}
