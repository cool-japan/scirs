//! Transforms between pixels and metres, whose matrices have small elements

use scirs2_vision::registration::{invert_transform, transform_point, Point2D};
use scirs2_vision::transform::{estimate_affine_transform, AffineTransform};

const POINTS: [(f64, f64); 4] = [(0.0, 0.0), (640.0, 0.0), (0.0, 480.0), (600.0, 400.0)];

#[test]
fn inverse_of_a_small_scale() {
    for scale in [1e-9, 1e-6, 1.0, 1e6] {
        let transform = AffineTransform::new(
            2.0 * scale,
            0.5 * scale,
            1.0,
            -0.5 * scale,
            3.0 * scale,
            -2.0,
        );
        let inverse = transform.inverse().expect("inverse");
        for (x, y) in POINTS {
            let (u, v) = transform.transform_point(x, y);
            let (x2, y2) = inverse.transform_point(u, v);
            // The translation of one costs the digits below EPSILON / scale
            let error = 1e-9 + 1e-15 / scale;
            assert!((x - x2).abs() < error && (y - y2).abs() < error, "{scale}");
        }

        let mut matrix = scirs2_vision::registration::identity_transform();
        matrix[[0, 0]] = scale;
        matrix[[1, 1]] = -scale;
        let inverse = invert_transform(&matrix).expect("invert_transform");
        let there = transform_point(Point2D::new(12.0, 34.0), &matrix);
        let back = transform_point(there, &inverse);
        assert!((back.x - 12.0).abs() < 1e-9 && (back.y - 34.0).abs() < 1e-9);
    }
}

#[test]
fn estimate_from_points_in_metres() {
    for scale in [1e-9, 1e-6, 1.0, 1e6] {
        let expected = AffineTransform::new(2.0, 0.5, 0.0, -0.5, 3.0, 0.0);
        let source: Vec<_> = POINTS.iter().map(|(x, y)| (x * scale, y * scale)).collect();
        let target: Vec<_> = source
            .iter()
            .map(|&(x, y)| expected.transform_point(x, y))
            .collect();
        let found = estimate_affine_transform(&source, &target).expect("estimate");
        for &(x, y) in &source {
            let ((a, b), (c, d)) = (found.transform_point(x, y), expected.transform_point(x, y));
            assert!((a - c).abs() + (b - d).abs() < 1e-9 * scale, "{scale}");
        }
    }
}
