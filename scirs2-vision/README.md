# SciRS2 Vision

[![crates.io](https://img.shields.io/crates/v/scirs2-vision.svg)](https://crates.io/crates/scirs2-vision)
[![License](https://img.shields.io/badge/license-Apache--2.0-blue.svg)](../LICENSE)
[![Documentation](https://img.shields.io/docsrs/scirs2-vision)](https://docs.rs/scirs2-vision)
[![Version](https://img.shields.io/badge/version-0.6.8-green)]()
[![Status](https://img.shields.io/badge/status-partial-yellow)]()

**scirs2-vision** is the computer vision crate for the [SciRS2](https://github.com/cool-japan/scirs) scientific computing library. It provides comprehensive tools for feature detection, image segmentation, geometric transformations, stereo vision, 3D reconstruction, object detection, video processing, and camera calibration with APIs familiar to users of OpenCV and scikit-image. Recent waves added Neural Radiance Fields (NeRF) with Instant-NGP hash-grid acceleration, monocular and sparse-LiDAR depth completion, and temporal action segmentation primitives.

**0.6.8:** homographies, fundamental matrices and affine estimates from many points, `clahe` and `unsharp_mask` are repaired, and a blur on Metal blurs. Known issues: `registration::ransac_estimate_transform`, the image of `otsu_threshold`, `fast_corners` with 9 to 11 pixels, SURF keypoints near the edge. See CHANGELOG.md `[0.6.8]`.

**0.6.6:** `ransac_registration` is a real global rigid registration, and the rotations returned by `icp`, `optimal_rigid_transform`, `decompose_essential_matrix`, `EssentialMatrix::decompose` and the pose routines are corrected; `orb_matches.png` (example output) is excluded from the crates.io package. See CHANGELOG.md `[0.6.6]`.

## What scirs2-vision Provides

Use scirs2-vision when you need to:

- Detect and match features in images (Harris corners, SIFT, ORB, FAST, HOG)
- Segment images with watershed, SLIC superpixels, instance segmentation, or panoptic segmentation
- Estimate camera pose (PnP), calibrate cameras, or work with stereo depth
- Process video frames: optical flow, video stabilization, frame extraction
- Build a 3D reconstruction pipeline (ICP, RANSAC-based registration)
- Perform object detection and face detection
- Apply style transfer or image quality enhancement

## Features (v0.6.8)

### Feature Detection and Description
- **Edge Detection**: Sobel, Canny, Prewitt, Laplacian, Laplacian of Gaussian (LoG)
- **Corner Detection**: Harris corners, Shi-Tomasi (Good Features to Track), FAST corners
- **Blob Detection**: Difference of Gaussians (DoG), LoG, MSER (Maximally Stable Extremal Regions)
- **Keypoint Descriptors**: SIFT (Scale-Invariant Feature Transform), ORB, BRIEF, HOG (Histogram of Oriented Gradients)
- **Feature Matching**: RANSAC-based robust matching, homography estimation
- **Hough Transforms**: Hough circle transform, Hough line transform
- **Sub-pixel refinement**: Corner refinement to sub-pixel accuracy

### Image Segmentation
- **Thresholding**: Binary, Otsu's automatic, adaptive (mean/Gaussian)
- **Region-Based**: SLIC superpixels, watershed algorithm, region growing
- **Instance Segmentation**: Mask generation, per-instance labeling
- **Panoptic Segmentation**: Combined semantic and instance segmentation
- **Interactive Segmentation**: GrabCut-style foreground/background separation
- **Advanced**: Mean shift clustering, connected component analysis

### Camera and 3D Vision
- **Camera Calibration**: Intrinsic parameter estimation, lens distortion correction
- **Camera Models**: Pinhole camera with radial and tangential distortion
- **Stereo Depth Estimation**: Disparity map computation, depth from stereo pairs
- **PnP Pose Estimation**: Perspective-n-Point solver for 6-DOF pose from 2D-3D correspondences
- **SLAM Foundations**: Feature tracking, map points

### Point Cloud Processing
- **ICP (Iterative Closest Point)**: Point cloud registration and alignment
- **RANSAC Registration**: Robust point cloud alignment with outlier rejection
- **Point Cloud I/O**: Load/save PLY, XYZ formats
- **3D Reconstruction Pipeline**: Multi-view stereo foundations; `structure_from_motion()` currently returns an empty point cloud unconditionally (real feature extraction/matching/pose estimation/triangulation is not yet wired in) — see Known Issues in `TODO.md`

### Video Processing
- **Frame Extraction**: Extract frames from image-sequence directories (`VideoStreamReader::from_source(VideoSource::ImageSequence(...))`); direct video-container decoding (mp4/avi) and live camera capture are not yet implemented — see Known Issues in `TODO.md`
- **Dense Optical Flow**: Farneback algorithm, Lucas-Kanade dense flow
- **Video Stabilization**: Feature-based and mesh-based stabilization
- **Motion Detection**: Frame differencing, background subtraction

### Object Detection
- **Detection Framework**: Bounding box prediction, Non-Maximum Suppression (NMS)
- **Sliding Window**: Multi-scale sliding window detector

### Face Detection
- **Viola-Jones Foundation**: Haar cascade evaluation
- **Face Detection Pipeline**: Multi-scale face candidate generation

### Image Enhancement and Preprocessing
- **Noise Reduction**: Non-local means denoising, bilateral filtering, guided filtering
- **Enhancement**: Histogram equalization, CLAHE, gamma correction
- **Filtering**: Gaussian blur, median, unsharp masking
- **Super-Resolution**: Single-image super-resolution algorithms

### Color Processing
- **Color Space Conversions**: RGB to/from HSV, LAB, YCbCr, grayscale
- **Channel Operations**: Splitting, merging, per-channel processing
- **Color Quantization**: K-means, median cut, octree quantization

### Geometric Transformations
- **Affine**: Translation, rotation, scaling, shearing with multiple interpolation modes
- **Perspective**: Homography-based warping with robust estimation
- **Non-Rigid**: Thin-plate spline deformation, elastic transformations
- **Interpolation Methods**: Bilinear, bicubic, Lanczos, edge-preserving

### Image Registration
- **Feature-Based Registration**: Using detected keypoints and RANSAC
- **Intensity-Based Registration**: Normalized cross-correlation, mutual information
- **Supported Transforms**: Rigid, similarity, affine, homography

### Morphological Operations
- Erosion, dilation with customizable structuring elements
- Opening, closing, morphological gradient
- Top-hat, black-hat transforms

### Style Transfer
- Neural style transfer interface
- Artistic stylization using statistical feature matching

### Image Quality
- PSNR (Peak Signal-to-Noise Ratio)
- SSIM (Structural Similarity Index)
- Blind image quality assessment

### Texture Analysis
- Gray-level co-occurrence matrix (GLCM)
- Local binary patterns (LBP)
- Gabor filters
- Tamura texture features

### Medical Imaging
- DICOM-compatible array handling
- Frangi vesselness filter
- Bone enhancement filters
- Basic segmentation for medical images

## Installation

```toml
[dependencies]
scirs2-vision = "0.6.8"
```

Parallel (Rayon-based) processing is provided unconditionally via `scirs2-core` — there is no separate `parallel` feature to enable. For GPU-accelerated kernels:

```toml
[dependencies]
scirs2-vision = { version = "0.6.8", features = ["wgpu"] }
```

## Quick Start

### Feature Detection

Known issue in 0.6.8: `fast_corners` with 9 to 11 pixels in a row misses the corners of a
square that lies parallel to the axes; use `harris_corners`.

```rust
use image::{DynamicImage, GrayImage, Luma};
use scirs2_vision::feature::canny_simple;
use scirs2_vision::harris_corners;

// A white square on black; `image::open("photo.jpg")?` reads a file
let img = DynamicImage::ImageLuma8(GrayImage::from_fn(64, 64, |x, y| {
    Luma([if (20..44).contains(&x) && (20..44).contains(&y) { 255 } else { 0 }])
}));
let count = |mask: &GrayImage| mask.pixels().filter(|p| p[0] > 0).count();

// The results are images that are white at the points found
let corners = harris_corners(&img, 3, 0.04, 0.001)?;
let edges = canny_simple(&img, 1.0)?;
println!("Harris {}, Canny {} pixels", count(&corners), count(&edges));
```

### Stereo Depth Estimation

```rust
use scirs2_vision::stereo::BlockMatching;

// Rectified grey images, row by row: the right one is the left one shifted by 4 pixels
let (width, height) = (64, 32);
let texture = |x: usize, y: usize| ((x * x * 7 + y * 131 + x * y * 3) % 251) as u8;
let left: Vec<u8> = (0..width * height).map(|i| texture(i % width, i / width)).collect();
let right: Vec<u8> = (0..width * height).map(|i| texture(i % width + 4, i / width)).collect();

// Blocks of 7 x 7 pixels, disparities from 0 to 16
let disparity = BlockMatching::new(7, 0, 16).compute(&left, &right, width, height)?;
println!("Disparity {}", disparity.get(16, 40));
// Baseline 0.1 m, focal length 500 pixels
let depth = disparity.to_depth(0.1, 500.0);
println!("Depth {} m", depth[16 * width + 40]);
```

### Camera Pose Estimation (PnP)

```rust
use scirs2_vision::pose::solve_pnp;
use scirs2_vision::camera::CameraIntrinsics;

// Focal lengths, principal point, and five coefficients of distortion
let intrinsics = CameraIntrinsics::new(500.0, 500.0, 320.0, 240.0, 0.0, 0.0, 0.0, 0.0, 0.0);
let object = [
    [0.0, 0.0, 0.0], [1.0, 0.0, 0.2], [0.0, 1.0, 0.5], [1.0, 1.0, 0.1],
    [0.5, 0.2, 1.0], [0.2, 0.8, 0.9], [0.9, 0.4, 0.7],
];
// Pixels of a camera without rotation, 5 units in front of the object
let image = object.map(|[x, y, z]: [f64; 3]| {
    [320.0 + 500.0 * x / (z + 5.0), 240.0 + 500.0 * y / (z + 5.0)]
});

let pose = solve_pnp(&object, &image, &intrinsics, false)?;
println!("Translation: {:.3?}, error {:.1e} pixels", pose.translation, pose.reprojection_error);
```

### ICP Point Cloud Registration

```rust
use scirs2_vision::point_cloud::{icp, PointCloud};

let points = |shift: f64| -> Vec<[f64; 3]> {
    (0..60)
        .map(|i| i as f64)
        .map(|t| [(0.7 * t).sin() + shift, (1.1 * t).cos(), (0.3 * t).sin()])
        .collect()
};
let source = PointCloud::from_vec(points(0.0));
let target = PointCloud::from_vec(points(0.05));

// Pairs up to a distance of 0.5, at most 50 iterations
let result = icp(&source, &target, 0.5, 50, 1e-9)?;
println!("converged: {}, RMSE {:.1e}", result.converged, result.inlier_rmse);
println!("{:.3}", result.transformation);
```

### Dense Optical Flow

```rust
use scirs2_core::ndarray::Array2;
use scirs2_vision::optical_flow_dense::horn_schunck;

// A blob that moves by half a pixel to the right
let frame = |shift: f64| {
    Array2::from_shape_fn((48, 48), |(y, x)| {
        let (dx, dy) = (x as f64 - 24.0 - shift, y as f64 - 24.0);
        (-(dx * dx + dy * dy) / 50.0).exp()
    })
};
let (u, v) = horn_schunck(&frame(0.0), &frame(0.5), 0.01, 500)?;
println!("Flow beside the centre: ({:.2}, {:.2})", u[[24, 28]], v[[24, 28]]);
```

### Instance Segmentation

```rust
use scirs2_core::ndarray::Array2;
use scirs2_vision::instance_segmentation::{label_map_to_instances, mask_nms};

// Objects as masks out of a label map (0 = background); there is no neural network with
// trained weights in the crate
let mut labels = Array2::<i32>::zeros((32, 32));
labels.slice_mut(scirs2_core::ndarray::s![2..10, 2..10]).fill(1);
labels.slice_mut(scirs2_core::ndarray::s![15..30, 12..28]).fill(2);
let instances = label_map_to_instances(&labels)?;

// Of two masks that overlap by more than half only the better one stays
for instance in mask_nms(&instances, 0.5)? {
    println!("class {}: {} pixels, box {:?}", instance.class_id, instance.area(), instance.bbox);
}
```

### Image Segmentation

```rust
use image::{DynamicImage, GrayImage, Luma};
use scirs2_vision::segmentation::{
    adaptive_threshold, connected_components, otsu_threshold, threshold_binary, AdaptiveMethod,
};

// Two bright squares; `image::open("image.png")?` reads a file
let img = DynamicImage::ImageLuma8(GrayImage::from_fn(64, 64, |x, y| {
    let square = |a: u32| (a..a + 12).contains(&x) && (a..a + 12).contains(&y);
    Luma([if square(8) || square(40) { 200 } else { 30 }])
}));

// Otsu's automatic threshold
let (_, threshold) = otsu_threshold(&img)?;
// Known issue in 0.6.8: the image that `otsu_threshold` returns counts the brightest grey of the
// background as an object; half a grey level more separates them
let binary = threshold_binary(&img, threshold + 0.5 / 255.0)?;
println!("Otsu threshold: {threshold}");

// Adaptive thresholding for uneven illumination
let _adaptive = adaptive_threshold(&img, 11, 0.02, AdaptiveMethod::Gaussian)?;

// Connected components
let (_labels, count) = connected_components(&binary)?;
println!("Found {count} objects");
```

## Feature Flags

| Flag | Description |
|------|-------------|
| `wgpu` | Real GPU (WebGPU/wgpu) execution for accelerated vision kernels; without it, kernel dispatch transparently falls back to CPU/SIMD |
| `cuda` | Direct oxicuda (COOLJAPAN Pure Rust CUDA) backend |

Rayon-based parallel processing is always compiled in via `scirs2-core` and is not a separate opt-in feature.

## Performance

- Parallel processing via Rayon for CPU-intensive operations
- SIMD-accelerated convolution kernels for filtering
- Memory-efficient streaming for video and large image sequences

## Testing

1,411 tests passing (default features) / 1,415 tests passing (`cargo test -p scirs2-vision --all-features`), plus 131 documentation examples (2026-12-28). 0 `todo!()`/`unimplemented!()` markers in `src/` — see Known Issues in `TODO.md` for the silent-stub findings that keep this crate at "Partial" status despite the clean test run.

## Documentation

Full API reference: [docs.rs/scirs2-vision](https://docs.rs/scirs2-vision)

## Dependencies

- `scirs2-core`: Core SciRS2 abstractions (error handling, array types, parallel, random, GPU)
- `scirs2-linalg`: Linear algebra (used by pose/stereo/registration solvers)
- `image`: Rust image loading and format support
- `statrs`, `ordered-float`: Statistical distributions and total-order float wrappers
- `oxicuda-driver` / `oxicuda-memory` / `oxicuda-dnn` (optional, `cuda` feature): COOLJAPAN Pure Rust CUDA backend

Note: `scirs2-ndimage` is not currently a dependency (commented out in `Cargo.toml`; not referenced anywhere in `src/`), and `num-traits`/`num-complex` are not direct dependencies either — numeric traits are used via `scirs2-core` re-exports.

## License

Licensed under the Apache License 2.0. See [LICENSE](../LICENSE) for details.

## Authors

COOLJAPAN OU (Team KitaSan)
