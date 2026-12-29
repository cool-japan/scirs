//! `clahe` against OpenCV 5.1.0 and `unsharp_mask` against its definition
//!
//! The values were computed outside of this workspace: with
//! `cv2.createCLAHE(clip, (columns, rows)).apply(image)`, for sizes that are no multiple of the
//! tile after `cv2.copyMakeBorder(..., cv2.BORDER_REFLECT_101)`, and with NumPy.

use image::{DynamicImage, GrayImage, Luma};
use scirs2_vision::preprocessing::{clahe, unsharp_mask};

/// Low contrast is nowhere special here, and both halves have values below 100
fn picture(height: u32, width: u32) -> DynamicImage {
    let value = |x: u32, y: u32| {
        (x * x * 3 + 7 * y * x + 11 * y) % 97 + if x < width / 2 { 100 } else { 20 }
    };
    DynamicImage::ImageLuma8(GrayImage::from_fn(width, height, |x, y| {
        Luma([value(x, y) as u8])
    }))
}

type Case = ((u32, u32), u32, f32, [u8; 12], u64);

const CASES: [Case; 4] = [
    (
        (64, 64),
        16,
        2.0,
        [53, 104, 85, 74, 37, 235, 162, 132, 31, 119, 75, 110],
        552626,
    ),
    (
        (48, 80),
        16,
        4.0,
        [9, 218, 82, 62, 64, 218, 113, 101, 123, 66, 37, 212],
        485855,
    ),
    (
        (64, 64),
        8,
        2.0,
        [28, 100, 56, 72, 35, 218, 139, 115, 20, 114, 54, 103],
        514675,
    ),
    (
        (50, 70),
        16,
        3.0,
        [24, 91, 149, 179, 128, 219, 138, 110, 177, 100, 48, 218],
        442263,
    ),
];

#[test]
fn clahe_equals_opencv() {
    for ((h, w), tile, clip, expected, sum) in CASES {
        let result = clahe(&picture(h, w), tile, clip).expect("clahe").to_luma8();
        assert_eq!(result.dimensions(), (w, h));
        let points = [
            (0, 0),
            (1, w - 1),
            (h - 1, 0),
            (h - 1, w - 1),
            (h / 2, w / 2),
            (7, 9),
            (13, 31),
            (33, 21),
            (20, w - 5),
            (h - 3, 40),
            (24, 24),
            (31, 32),
        ];
        let found = points.map(|(y, x)| result.get_pixel(x, y)[0]);
        // OpenCV rounds in another order of operations: one grey level is left open
        for (f, e) in found.iter().zip(&expected) {
            assert!(
                f.abs_diff(*e) <= 1,
                "{h} x {w}, tile {tile}: {found:?}, not {expected:?}"
            );
        }
        let total: u64 = result.pixels().map(|p| p[0] as u64).sum();
        let allowed = (h * w) as u64 / 100;
        assert!(
            total.abs_diff(sum) <= allowed,
            "{h} x {w}, tile {tile}: sum {total}, not {sum}"
        );
    }
}

#[test]
fn clahe_of_small_images() {
    for (h, w) in [(1, 1), (1, 9), (5, 3), (8, 8)] {
        let result = clahe(&picture(h, w), 8, 2.0).expect("clahe").to_luma8();
        assert_eq!(result.dimensions(), (w, h));
    }
}

#[test]
fn unsharp_mask_uses_the_amount_given() {
    let image = DynamicImage::ImageLuma8(GrayImage::from_fn(8, 6, |x, y| {
        let v = [
            [100, 103, 112, 127, 68, 95, 31, 70],
            [111, 121, 137, 159, 107, 44, 84, 33],
            [122, 139, 162, 191, 49, 90, 40, 93],
            [133, 157, 187, 126, 88, 39, 93, 56],
            [144, 175, 115, 158, 30, 85, 49, 116],
            [155, 193, 140, 190, 69, 34, 102, 79],
        ];
        Luma([v[y as usize][x as usize]])
    }));
    let half = [
        [95, 97, 107, 132, 54, 106, 16, 76],
        [107, 118, 138, 175, 111, 29, 94, 19],
        [118, 138, 170, 220, 25, 99, 27, 106],
        [128, 160, 206, 125, 86, 23, 104, 47],
        [139, 185, 98, 174, 1, 93, 37, 133],
        [152, 209, 134, 220, 58, 16, 115, 76],
    ];
    let twice = [
        [88, 86, 94, 143, 18, 139, 0, 97],
        [102, 115, 137, 209, 126, 0, 128, 0],
        [109, 136, 178, 255, 0, 131, 0, 143],
        [117, 166, 250, 114, 91, 0, 139, 17],
        [127, 208, 46, 218, 0, 125, 0, 177],
        [142, 248, 111, 255, 35, 0, 151, 63],
    ];
    for (sigma, amount, expected) in [(1.0, 0.5, half), (0.8, 2.0, twice)] {
        let found = unsharp_mask(&image, sigma, amount)
            .expect("mask")
            .to_luma8();
        for (y, row) in expected.iter().enumerate() {
            for (x, &e) in row.iter().enumerate() {
                let f = found.get_pixel(x as u32, y as u32)[0];
                assert_eq!(f, e, "({y}, {x}), sigma {sigma}, amount {amount}");
            }
        }
    }
    let flat = DynamicImage::ImageLuma8(GrayImage::from_pixel(9, 9, Luma([101])));
    let found = unsharp_mask(&flat, 1.5, 5.0).expect("mask").to_luma8();
    assert!(
        found.pixels().all(|p| p[0] == 101),
        "a flat image stays as it is"
    );
}
