//! Decomposition tree building and optimization for wavelet packets
//!
//! This module provides functions for building optimal wavelet packet decomposition
//! trees, basis selection, and tree traversal optimization.

use super::packets::{packet, split_depth};
use super::types::*;
use crate::error::{SignalError, SignalResult};
use scirs2_core::ndarray::Array3;
use statrs::statistics::Statistics;

/// Build optimal decomposition tree for wavelet packet coefficients
pub fn build_optimal_decomposition_tree(
    coefficients: &Array3<f64>,
    cost_function: CostFunction,
    max_levels: usize,
    min_subband_size: usize,
) -> SignalResult<DecompositionTree> {
    if coefficients.is_empty() {
        return Err(SignalError::ValueError(
            "Empty coefficients array".to_string(),
        ));
    }

    let (planes, height, width) = coefficients.dim();
    let depth = split_depth((height, width), max_levels.min(planes), min_subband_size);
    let cost = Cost::new(coefficients, cost_function);
    let mut nodes = Vec::new();
    let mut optimal_basis = Vec::new();
    build_tree_recursive(
        coefficients,
        (0, 0),
        None,
        depth,
        &cost,
        &mut nodes,
        &mut optimal_basis,
    )?;

    // Compute traversal statistics
    let traversal_stats = compute_traversal_statistics(&nodes);

    Ok(DecompositionTree {
        nodes,
        optimal_basis,
        cost_function,
        traversal_stats,
    })
}

/// Recursively build decomposition tree; returns the cost of the best basis below the node
fn build_tree_recursive(
    coefficients: &Array3<f64>,
    (level, index): (usize, usize),
    parent: Option<usize>,
    depth: usize,
    cost: &Cost,
    nodes: &mut Vec<TreeNode>,
    basis: &mut Vec<usize>,
) -> SignalResult<f64> {
    let node_coefficients = extract_node_coefficients(coefficients, level, index);
    let (energy, entropy) = compute_node_statistics(&node_coefficients)?;
    let is_leaf = level == depth;

    // The node stands before its children, so that `parent`, `children` and the basis are positions
    let current_id = nodes.len();
    nodes.push(TreeNode {
        level,
        index,
        parent,
        children: Vec::new(),
        energy,
        entropy,
        is_leaf,
        subband_type: classify_subband(index),
    });

    let own_cost = cost.of(&node_coefficients);
    let first = basis.len();
    if !is_leaf {
        let mut children_cost = 0.0;
        // Create 4 children for 2D wavelet decomposition
        for child_index in 0..4 {
            let child_id = nodes.len();
            nodes[current_id].children.push(child_id);
            children_cost += build_tree_recursive(
                coefficients,
                (level + 1, index * 4 + child_index),
                Some(current_id),
                depth,
                cost,
                nodes,
                basis,
            )?;
        }
        // The image itself is no choice, as its values are not among the coefficients
        if level == 0 || children_cost < own_cost {
            return Ok(children_cost);
        }
    }
    basis.truncate(first);
    basis.push(current_id);
    Ok(own_cost)
}

/// Additive cost of coefficients, so that the best basis can be found from the leaves upwards
struct Cost {
    function: CostFunction,
    /// Energy of the image
    energy: f64,
    /// Mean energy of a coefficient
    mean: f64,
    /// Variance of the noise, from the median of the finest diagonal details
    variance: f64,
    /// Square of the universal threshold for that variance
    threshold: f64,
}

impl Cost {
    fn new(coefficients: &Array3<f64>, function: CostFunction) -> Self {
        let values = extract_node_coefficients(coefficients, 0, 0);
        let count = values.len().max(1) as f64;
        let energy: f64 = values.iter().map(|x| x * x).sum();
        let mut finest: Vec<f64> = extract_node_coefficients(coefficients, 1, 3);
        finest.iter_mut().for_each(|x| *x = x.abs());
        finest.sort_unstable_by(f64::total_cmp);
        let median = finest.get(finest.len() / 2).copied().unwrap_or(0.0);
        let variance = (median / 0.6745).powi(2);
        Self {
            function,
            energy,
            mean: energy / count,
            variance,
            threshold: 2.0 * variance * count.ln(),
        }
    }

    fn of(&self, coefficients: &[f64]) -> f64 {
        if self.energy <= 0.0 {
            return 0.0;
        }
        let entropy = |square: f64| {
            let share = square / self.energy;
            if share > 0.0 {
                -share * share.ln()
            } else {
                0.0
            }
        };
        let sum = |term: &dyn Fn(f64) -> f64| coefficients.iter().map(|x| term(x * x)).sum();
        match self.function {
            CostFunction::Entropy => sum(&entropy),
            CostFunction::Energy => sum(&|square| square.min(self.mean) / self.energy),
            CostFunction::LogEntropy => sum(&|square| (square / self.mean).ln_1p()),
            // Risk of the soft threshold
            CostFunction::Sure => sum(&|square| {
                if square <= self.threshold {
                    square - self.variance
                } else {
                    self.threshold + self.variance
                }
            }),
            // Risk of the best choice between keeping a coefficient and dropping it
            CostFunction::Minimax => sum(&|square| square.min(self.variance)),
            CostFunction::Adaptive => {
                sum(&|square| 0.5 * entropy(square) + 0.5 * square.min(self.mean) / self.energy)
            }
        }
    }
}

/// Compute statistics for a tree node
fn compute_node_statistics(coefficients: &[f64]) -> SignalResult<(f64, f64)> {
    if coefficients.is_empty() {
        return Ok((0.0, 0.0));
    }

    // Compute energy
    let energy = coefficients.iter().map(|&x| x * x).sum::<f64>();

    // Compute entropy
    let entropy = compute_shannon_entropy(coefficients)?;

    Ok((energy, entropy))
}

/// Extract coefficients for a specific tree node
///
/// The root stands for the image. Its own values are not stored; it gets those of the first split.
fn extract_node_coefficients(coefficients: &Array3<f64>, level: usize, index: usize) -> Vec<f64> {
    if level == 0 {
        let first = coefficients.outer_iter().next();
        return first.map_or(Vec::new(), |plane| plane.iter().copied().collect());
    }
    packet(coefficients, level, index).map_or(Vec::new(), |p| p.iter().copied().collect())
}

/// Compute Shannon entropy of coefficients
fn compute_shannon_entropy(coefficients: &[f64]) -> SignalResult<f64> {
    if coefficients.is_empty() {
        return Ok(0.0);
    }

    // Normalize coefficients to probabilities
    let sum_abs: f64 = coefficients.iter().map(|&x| x.abs()).sum();

    if sum_abs == 0.0 {
        return Ok(0.0);
    }

    let mut entropy = 0.0;
    for &coeff in coefficients {
        let prob = coeff.abs() / sum_abs;
        if prob > 1e-12 {
            entropy -= prob * prob.ln();
        }
    }

    Ok(entropy)
}

/// Compute traversal statistics for the tree
fn compute_traversal_statistics(nodes: &[TreeNode]) -> TreeTraversalStats {
    let total_nodes = nodes.len();
    let leaf_nodes = nodes.iter().filter(|n| n.is_leaf).count();

    let max_depth = nodes.iter().map(|n| n.level).max().unwrap_or(0);

    // Compute average branching factor
    let non_leaf_nodes: Vec<_> = nodes.iter().filter(|n| !n.is_leaf).collect();
    let avg_branching_factor = if !non_leaf_nodes.is_empty() {
        non_leaf_nodes
            .iter()
            .map(|n| n.children.len())
            .sum::<usize>() as f64
            / non_leaf_nodes.len() as f64
    } else {
        0.0
    };

    TreeTraversalStats {
        total_nodes,
        leaf_nodes,
        max_depth,
        avg_branching_factor,
    }
}

/// Classify subband type based on index
fn classify_subband(index: usize) -> SubbandType {
    match index % 4 {
        0 => SubbandType::Approximation,
        1 => SubbandType::HorizontalDetail,
        2 => SubbandType::VerticalDetail,
        3 => SubbandType::DiagonalDetail,
        _ => SubbandType::Approximation, // Should never happen
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::dwt2d_super_refined::packets::{decompose, reconstruct};
    use scirs2_core::ndarray::{Array2, Array3};

    #[test]
    fn test_build_decomposition_tree() {
        let coefficients = Array3::zeros((3, 16, 16));
        let tree = build_optimal_decomposition_tree(&coefficients, CostFunction::Entropy, 2, 4);

        assert!(tree.is_ok());
        let tree = tree.expect("Operation failed");
        assert!(!tree.nodes.is_empty());
        assert!(tree.traversal_stats.total_nodes > 0);
    }

    #[test]
    fn test_shannon_entropy() {
        let coefficients = vec![1.0, 2.0, 3.0, 4.0];
        let entropy = compute_shannon_entropy(&coefficients);

        assert!(entropy.is_ok());
        let entropy = entropy.expect("Operation failed");
        assert!(entropy > 0.0);
    }

    #[test]
    fn test_node_statistics() {
        let coefficients = vec![1.0, -2.0, 3.0, -4.0];
        let (energy, entropy) = compute_node_statistics(&coefficients).expect("Operation failed");

        assert_eq!(energy, 30.0); // 1 + 4 + 9 + 16
        assert!(entropy > 0.0);
    }

    #[test]
    fn test_empty_coefficients() {
        let empty_coefficients = Array3::zeros((0, 0, 0));
        let result =
            build_optimal_decomposition_tree(&empty_coefficients, CostFunction::Entropy, 2, 4);

        assert!(result.is_err());
    }

    #[test]
    fn test_subband_classification() {
        assert_eq!(classify_subband(0), SubbandType::Approximation);
        assert_eq!(classify_subband(1), SubbandType::HorizontalDetail);
        assert_eq!(classify_subband(2), SubbandType::VerticalDetail);
        assert_eq!(classify_subband(3), SubbandType::DiagonalDetail);
        assert_eq!(classify_subband(4), SubbandType::Approximation);
    }

    /// A wave in one band costs least in the deepest packets, a single pixel in the first ones, and
    /// each basis covers the image once
    #[test]
    fn test_basis_follows_the_image() {
        let filters = crate::dwt::Wavelet::DB(4).filters().expect("filters");
        let wave = |(_, j): (usize, usize)| (0.4 * std::f64::consts::PI * j as f64).cos();
        let pixel = |(i, j): (usize, usize)| if (i, j) == (20, 33) { 1.0 } else { 0.0 };
        let depth = |image: Array2<f64>, function| {
            let planes = decompose(&image, &filters, 4, 4);
            let tree = build_optimal_decomposition_tree(&planes, function, 4, 4).expect("tree");
            assert_eq!(tree.nodes.len(), 341);
            for (position, node) in tree.nodes.iter().enumerate() {
                for child in &node.children {
                    assert_eq!(tree.nodes[*child].parent, Some(position));
                    assert_eq!(tree.nodes[*child].index / 4, node.index);
                }
            }
            let y = reconstruct(&planes, &tree, &filters).expect("inverse");
            assert!((&y - &image).iter().all(|x| x.abs() < 1e-11));
            let basis = tree.optimal_basis.iter().map(|k| &tree.nodes[*k]);
            let energy: f64 = image.iter().map(|x| x * x).sum();
            basis
                .map(|node| node.level as f64 * node.energy)
                .sum::<f64>()
                / energy
        };
        let wave = depth(Array2::from_shape_fn((64, 64), wave), CostFunction::Entropy);
        let pixel = depth(
            Array2::from_shape_fn((64, 64), pixel),
            CostFunction::Entropy,
        );
        assert!(wave > 3.5 && pixel < 2.0, "{wave} {pixel}");
        for function in [
            CostFunction::Energy,
            CostFunction::LogEntropy,
            CostFunction::Sure,
            CostFunction::Minimax,
            CostFunction::Adaptive,
        ] {
            let image = Array2::from_shape_fn((40, 27), |(i, j)| ((i * j) as f64 * 0.13).sin());
            depth(image, function);
        }
    }
}
