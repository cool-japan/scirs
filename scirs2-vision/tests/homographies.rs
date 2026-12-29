//! Exact correspondences of a homography in pixels have to give it back.

use scirs2_vision::feature::homography::find_homography as ransac;
use scirs2_vision::features::homography_ransac::dlt_homography;
use scirs2_vision::pose::compute_homography;
use scirs2_vision::stitch::{find_homography, HomographyMethod};
use scirs2_vision::transform::perspective::PerspectiveTransform;

const H: [[f64; 3]; 3] = [[0.9, 0.12, 35.0], [-0.08, 1.1, -12.0], [2e-4, -1e-4, 1.0]];

fn map(h: &[[f64; 3]; 3], (x, y): (f64, f64)) -> (f64, f64) {
    let row = |i: usize| h[i][0] * x + h[i][1] * y + h[i][2];
    (row(0) / row(2), row(1) / row(2))
}

fn points() -> Vec<(f64, f64)> {
    (0..12)
        .map(|i| ((i * 157 % 640) as f64, (i * 211 % 480) as f64))
        .collect()
}

fn check(name: &str, tolerance: f64, found: impl Fn((f64, f64)) -> (f64, f64)) {
    for point in [(10.0, 20.0), (600.0, 30.0), (320.0, 240.0), (50.0, 470.0)] {
        let (a, b) = (found(point), map(&H, point));
        let error = (a.0 - b.0).hypot(a.1 - b.1);
        assert!(error < tolerance, "{name}: {a:?} {b:?}");
    }
}

fn target() -> Vec<(f64, f64)> {
    points().into_iter().map(|p| map(&H, p)).collect()
}

#[test]
fn perspective_transform() {
    let found = PerspectiveTransform::from_points(&points(), &target()).expect("twelve points");
    check("from_points", 1e-6, |p| found.transform_point(p));
}

#[test]
fn stitching() {
    let narrow = |p: Vec<(f64, f64)>| -> Vec<(f32, f32)> {
        p.into_iter().map(|(x, y)| (x as f32, y as f32)).collect()
    };
    let (source, target) = (narrow(points()), narrow(target()));
    let (h, _) = find_homography(&source, &target, HomographyMethod::DLT, 1.0, 10).expect("points");
    let h = [0, 1, 2].map(|i| [0, 1, 2].map(|j| h[[i, j]]));
    check("stitch", 1e-2, |p| map(&h, p));
}

#[test]
fn normalised_dlt() {
    let found = dlt_homography(&points(), &target()).expect("twelve points");
    let h = found.data;
    check("dlt", 1e-8, |p| map(&h, p));
}

#[test]
fn pose() {
    let arrays = |p: Vec<(f64, f64)>| -> Vec<[f64; 2]> { p.iter().map(|p| [p.0, p.1]).collect() };
    let h = compute_homography(&arrays(points()), &arrays(target())).expect("twelve points");
    check("pose", 1e-6, |p| map(&h, p));
}

#[test]
fn robust_estimate() {
    let (found, mask) = ransac(&points(), &target(), 1.0, 0.99).expect("twelve points");
    assert!(mask.iter().all(|inlier| *inlier));
    check("ransac", 1e-5, |p| found.transform_point(p.0, p.1));
}
