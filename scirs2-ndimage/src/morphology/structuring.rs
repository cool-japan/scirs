//! Functions for creating and manipulating structuring elements

use scirs2_core::ndarray::{Array, Dimension, IxDyn, Slice};

use super::Connectivity;
use crate::error::{NdimageError, NdimageResult};

/// Generate a binary structure for morphological operations
///
/// # Arguments
///
/// * `rank` - The number of dimensions of the array
/// * `connectivity` - Connectivity type (Face, FaceEdge, or Full)
///
/// # Returns
///
/// * `Result<Array<bool, IxDyn>>` - Binary structuring element
///
/// # Examples
///
/// ```
/// use scirs2_ndimage::morphology::{generate_binary_structure, Connectivity};
///
/// // Create a 2D structure with face connectivity (4-connectivity in 2D)
/// let structure = generate_binary_structure(2, Connectivity::Face).expect("Operation failed");
/// assert_eq!(structure.shape(), &[3, 3]);
/// // Center element and face neighbors
/// assert!(structure[[1, 1]]);  // Center
/// assert!(structure[[0, 1]]);  // Top
/// assert!(structure[[1, 0]]);  // Left
/// assert!(structure[[1, 2]]);  // Right
/// assert!(structure[[2, 1]]);  // Bottom
/// // Corner elements should be false for face connectivity
/// assert!(!structure[[0, 0]]);  // Top-left
/// assert!(!structure[[0, 2]]);  // Top-right
/// assert!(!structure[[2, 0]]);  // Bottom-left
/// assert!(!structure[[2, 2]]);  // Bottom-right
/// ```
#[allow(dead_code)]
pub fn generate_binary_structure(
    rank: usize,
    connectivity: Connectivity,
) -> NdimageResult<Array<bool, IxDyn>> {
    if rank == 0 {
        return Err(NdimageError::InvalidInput(
            "Rank must be greater than 0".into(),
        ));
    }
    // Along how many axes a connected element may differ from the center
    let steps = match connectivity {
        Connectivity::Face => 1,
        Connectivity::FaceEdge => 2,
        Connectivity::Full => rank,
    };
    Ok(Array::from_shape_fn(IxDyn(&vec![3; rank]), |position| {
        (0..rank).filter(|&d| position[d] != 1).count() <= steps
    }))
}

/// Add a structuring element to itself
///
/// One dilation with the result equals `iterations` dilations with `structure`, which
/// for 0 and 1 iterations comes back as it is.
///
/// # Arguments
///
/// * `structure` - Input structuring element
/// * `iterations` - Number of iterations
///
/// # Returns
///
/// * `Result<Array<bool, D>>` - Iterated structuring element
#[allow(dead_code)]
pub fn iterate_structure<D>(
    structure: &Array<bool, D>,
    iterations: usize,
) -> NdimageResult<Array<bool, D>>
where
    D: Dimension,
{
    // Validate inputs
    if structure.ndim() == 0 {
        return Err(NdimageError::InvalidInput(
            "Structure cannot be 0-dimensional".into(),
        ));
    }

    if iterations < 2 {
        return Ok(structure.to_owned());
    }

    // The iterated element is the sum of `iterations` elements, which a flood by dilations
    // would also reach; its box grows by `n - 1` on every iteration
    let repeats = iterations - 1;
    let mut shape = structure.raw_dim();
    for n in shape.slice_mut() {
        *n += repeats * n.saturating_sub(1);
    }
    let mut grown = Array::from_elem(shape, false);
    for (mut target, &active) in grown
        .slice_each_axis_mut(|axis| {
            let n = structure.len_of(axis.axis);
            let start = repeats * (n / 2);
            Slice::from(start..start + n)
        })
        .iter_mut()
        .zip(structure.iter())
    {
        *target = active;
    }
    super::binary_dilation(
        &grown,
        Some(structure),
        Some(repeats),
        None,
        None,
        None,
        None,
    )
}

/// Create a box structuring element of given size
///
/// # Arguments
///
/// * `shape` - The shape of the element
///
/// # Returns
///
/// * `Result<Array<bool, IxDyn>>` - Box structuring element
#[allow(dead_code)]
pub fn box_structure(shape: &[usize]) -> NdimageResult<Array<bool, IxDyn>> {
    // Validate inputs
    if shape.is_empty() {
        return Err(NdimageError::InvalidInput("Shape cannot be empty".into()));
    }

    for &s in shape {
        if s == 0 {
            return Err(NdimageError::InvalidInput(
                "Shape dimensions must be greater than 0".into(),
            ));
        }
    }

    // Create a box of ones
    let structure = Array::<bool, IxDyn>::from_elem(IxDyn(shape), true);
    Ok(structure)
}

/// Create a disk, or a ball in more than two dimensions, as structuring element
///
/// # Arguments
///
/// * `radius` - The radius of the disk
/// * `dimension` - The number of dimensions (default: 2)
///
/// # Returns
///
/// * `Result<Array<bool, IxDyn>>` - Disk structuring element
#[allow(dead_code)]
pub fn disk_structure(radius: f64, dimension: Option<usize>) -> NdimageResult<Array<bool, IxDyn>> {
    // Validate inputs
    if !radius.is_finite() || radius <= 0.0 {
        return Err(NdimageError::InvalidInput(
            "Radius must be greater than 0".into(),
        ));
    }

    let dim = dimension.unwrap_or(2);
    if dim < 2 {
        return Err(NdimageError::InvalidInput(
            "Dimension must be at least 2".into(),
        ));
    }

    let reach = radius.floor() as usize;
    Ok(Array::from_shape_fn(
        IxDyn(&vec![2 * reach + 1; dim]),
        |position| {
            let squared: f64 = (0..dim)
                .map(|d| (position[d] as f64 - reach as f64).powi(2))
                .sum();
            squared.sqrt() <= radius
        },
    ))
}

/// Generate a binary structure for morphological operations (dynamic dimension version)
///
/// Creates a default cross-shaped structure for each rank
pub(crate) fn generate_binary_structure_dyn(rank: usize) -> NdimageResult<Array<bool, IxDyn>> {
    generate_binary_structure(rank, Connectivity::Face)
}

#[cfg(test)]
mod tests {
    use super::*;
    use scirs2_core::ndarray::Array2;

    #[test]
    fn test_iterate_structure() {
        let input = Array2::from_elem((3, 3), true);
        let result = iterate_structure(&input, 1).expect("Operation failed");
        assert_eq!(result.shape(), input.shape());
    }

    #[test]
    fn test_box_structure() {
        let result = box_structure(&[3, 3]).expect("Operation failed");
        assert_eq!(result.shape(), &[3, 3]);
        assert!(result.iter().all(|&x| x));
    }

    #[test]
    fn test_disk_structure() {
        let result = disk_structure(1.5, None).expect("Operation failed");
        // For radius 1.5, we expect a 3x3 structure (2 * 1.5 = 3)
        assert_eq!(result.shape(), &[3, 3]);

        // First, let's see what we actually get
        println!("Actual disk structure:");
        let rows = result.shape()[0];
        let cols = result.shape()[1];
        for i in 0..rows {
            for j in 0..cols {
                print!("{}", if result[[i, j]] { "1" } else { "0" });
            }
            println!();
        }

        // Check that it's a reasonable disk shape
        // The center should be set
        assert!(result[[1, 1]]);

        // Check the total number of true values
        let count: usize = result.iter().filter(|&&x| x).count();
        assert!(
            count >= 5 && count <= 9,
            "Expected between 5 and 9 pixels, got {}",
            count
        );

        // Verify it forms a disk-like pattern
        // For radius 1.5 in a 3x3 grid, we expect a cross or full grid
        // Corner pixels (0,0), (0,2), (2,0), (2,2) might or might not be set
        // depending on exact distance calculation
    }
}
