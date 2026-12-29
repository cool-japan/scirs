//! 3D Object Detection
//!
//! Provides PointPillar-style 3D object detection from point cloud data.
//! The pipeline consists of:
//! 1. **Voxelization** — discretize the point cloud into pillars/voxels
//! 2. **Backbone** — 2D CNN over bird's-eye-view features
//! 3. **Detection head** — anchor-based classification and bounding-box regression

pub mod backbone;
pub mod detection_head;
pub mod frustum;
pub mod types;
pub mod voxelization;

pub use backbone::{FeaturePyramidNeck, SimpleBEVBackbone};
pub use detection_head::{
    decode_predictions, focal_loss, iou_3d_bev, nms_3d, smooth_l1_loss, AnchorGenerator,
    DetectionHead,
};
pub use types::{BoundingBox3D, Detection3D, DetectionResult, PointPillarConfig, VoxelConfig};
pub use voxelization::{scatter_to_bev, PillarFeatureNet, Voxel, VoxelGrid};

use scirs2_core::ndarray::Array2;
use scirs2_core::random::rngs::SmallRng;
use scirs2_core::random::{Distribution, SeedableRng, StandardNormal};

/// Normally distributed weights with the given standard deviation, the same in each run
fn initial_weights(shape: (usize, usize), deviation: f64) -> Array2<f64> {
    let mut rng = SmallRng::seed_from_u64((shape.0 * 10007 + shape.1) as u64);
    Array2::from_shape_simple_fn(shape, || {
        let z: f64 = StandardNormal.sample(&mut rng);
        z * deviation
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The weights once were `sin(a i + b j)`, a matrix of the rank two.
    #[test]
    fn features_are_not_confined_to_a_plane() {
        let net = PillarFeatureNet::new(8);
        // relu(w x) - relu(-w x) = w x
        let feature = |axis: usize| {
            let voxel = |sign: f64| {
                let mut point = [0.0; 4];
                point[axis] = sign;
                Voxel {
                    points: vec![point],
                    center: [0.0; 3],
                }
            };
            let y = net.forward(&[voxel(1.0), voxel(-1.0)]).expect("features");
            &y.row(0) - &y.row(1)
        };
        let points = [feature(0), feature(1), feature(2), feature(3)];
        let volume = gram_determinant(&points);
        assert!(volume > 1e-8, "{volume}");
        let head = DetectionHead::new(6, 5);
        let outputs: Vec<_> = (0..4)
            .map(|i| {
                let mut x = vec![0.0; 6];
                x[i] = 1.0;
                scirs2_core::ndarray::Array1::from(head.predict(&x).expect("prediction").0)
            })
            .collect();
        let volume = gram_determinant(&outputs);
        assert!(volume > 1e-8, "{volume}");
    }

    fn gram_determinant(rows: &[scirs2_core::ndarray::Array1<f64>]) -> f64 {
        let mut basis: Vec<scirs2_core::ndarray::Array1<f64>> = Vec::new();
        let mut product = 1.0;
        for row in rows {
            let mut r = row.clone();
            for b in &basis {
                let p = b.dot(&r);
                r.scaled_add(-p, b);
            }
            let norm = r.dot(&r);
            product *= norm;
            basis.push(r / norm.sqrt().max(1e-300));
        }
        product
    }
}
