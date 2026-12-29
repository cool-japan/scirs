//! Pixels of 1e-5 degrees (one metre) once counted as a singular transform: every place was
//! pixel (0, 0).

use scirs2_io::formats::geospatial::GeoTransform;

#[test]
fn pixels_of_any_size() {
    for size in [1e-9, 1e-5, 0.01, 30.0, 1e6] {
        let mut transform = GeoTransform::new(139.7, 35.6, size, -size);
        transform.x_rotation = 0.25 * size;
        transform.y_rotation = 0.5 * size;
        // Undo the origin, whose rounding errors are large against a tiny pixel
        (transform.x_origin, transform.y_origin) = (0.0, 0.0);
        let (x, y) = transform.pixel_to_geo(1234.0, 567.0);
        assert!((x / size - (1234.0 + 0.25 * 567.0)).abs() < 1e-9);
        let (column, row) = transform.geo_to_pixel(x, y);
        assert!((column - 1234.0).abs() < 1e-9 && (row - 567.0).abs() < 1e-9);
    }
}

#[test]
fn singular_transform_has_no_pixels() {
    let mut transform = GeoTransform::new(0.0, 0.0, 0.1, 0.6);
    transform.x_rotation = 0.2;
    transform.y_rotation = 0.3;
    let (column, row) = transform.geo_to_pixel(1.0, 2.0);
    assert!(column.is_nan() && row.is_nan());
}
