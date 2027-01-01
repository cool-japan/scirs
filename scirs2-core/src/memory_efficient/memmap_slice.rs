//! Slicing operations for memory-mapped arrays.
//!
//! This module provides functionality for efficiently slicing memory-mapped arrays
//! without loading the entire array into memory. These slicing operations maintain
//! the memory-mapping and only load the required data when accessed.

use super::memmap::MemoryMappedArray;
use crate::error::{CoreError, CoreResult, ErrorContext};
use ::ndarray::{ArrayBase, ArrayView, Dimension, IxDyn, Slice, SliceInfo, SliceInfoElem};
use std::marker::PhantomData;
use std::ops::RangeBounds;

/// A slice of a memory-mapped array that maintains memory-mapping.
///
/// This provides a view into a subset of a memory-mapped array without
/// loading the entire array into memory. Data is only loaded when
/// accessed through the slice.
pub struct MemoryMappedSlice<A, D>
where
    A: Clone + Copy + 'static + Send + Sync,
    D: Dimension,
{
    /// The source memory-mapped array
    source: MemoryMappedArray<A>,

    /// The slice information
    slice_info: SliceInfo<Vec<SliceInfoElem>, D, D>,

    /// Phantom data for dimension type
    phantom: PhantomData<D>,
}

impl<A, D> MemoryMappedSlice<A, D>
where
    A: Clone + Copy + 'static + Send + Sync,
    D: Dimension,
{
    /// Creates a new slice from a memory-mapped array and slice information.
    pub fn new(
        source: MemoryMappedArray<A>,
        slice_info: SliceInfo<Vec<SliceInfoElem>, D, D>,
    ) -> Self {
        Self {
            source,
            slice_info,
            phantom: PhantomData,
        }
    }

    /// Returns the shape of the slice, or the default of its type (no elements) if the slice does
    /// not fit the array; [`Self::calculatedshape`] says what is wrong.
    pub fn shape(&self) -> D {
        self.calculatedshape().unwrap_or_default()
    }

    /// Returns the shape of the slice.
    pub fn calculatedshape(&self) -> CoreResult<D> {
        let shape: Vec<usize> = self
            .axes()?
            .iter()
            .map(|axis| match axis.end {
                Some(end) => ((end - axis.start) as usize).div_ceil(axis.step.unsigned_abs()),
                None => 0,
            })
            .collect();
        D::from_dimension(&IxDyn(&shape)).ok_or_else(|| {
            CoreError::DimensionError(ErrorContext::new(format!(
                "Dimension mismatch: the slice has the shape {shape:?}, but {:?} dimensions are \
                 expected",
                D::NDIM
            )))
        })
    }

    /// What is taken of each axis of the source: `0 <= start <= end <= length`
    fn axes(&self) -> CoreResult<Vec<Slice>> {
        resolve(self.slice_info.as_ref(), &self.source.shape)
    }

    /// Returns a reference to the source memory-mapped array.
    pub const fn source(&self) -> &MemoryMappedArray<A> {
        &self.source
    }

    /// Returns the slice information.
    pub const fn slice_info(&self) -> &SliceInfo<Vec<SliceInfoElem>, D, D> {
        &self.slice_info
    }

    /// Loads the slice data into memory.
    ///
    /// Only the parts of the file that belong to the slice are read.
    pub fn load(&self) -> CoreResult<ArrayBase<crate::ndarray::OwnedRepr<A>, D>> {
        let axes = self.axes()?;
        let whole = ArrayView::from_shape(IxDyn(&self.source.shape), self.source.as_slice())
            .map_err(|e| {
                CoreError::ShapeError(ErrorContext::new(format!(
                    "Failed to create array view from source shape {:?}: {e}",
                    self.source.shape
                )))
            })?;
        let part = whole.slice_each_axis(|axis| axes[axis.axis.index()]);
        let shape = part.shape().to_vec();
        part.to_owned().into_dimensionality::<D>().map_err(|_| {
            CoreError::DimensionError(ErrorContext::new(format!(
                "Dimension mismatch: the slice has the shape {shape:?}, but {:?} dimensions are \
                 expected",
                D::NDIM
            )))
        })
    }
}

/// Make the elements of a slice definite for the given shape, by the rules of ndarray: negative
/// numbers count from the end, a negative step goes backwards from the end of the range, and what
/// lies outside of the array is an error. An index keeps its axis with the length one.
fn resolve(elements: &[SliceInfoElem], shape: &[usize]) -> CoreResult<Vec<Slice>> {
    if elements.len() > shape.len() {
        return Err(CoreError::DimensionError(ErrorContext::new(format!(
            "A slice with {} elements does not fit an array of the shape {shape:?}",
            elements.len()
        ))));
    }
    let mut axes = Vec::with_capacity(shape.len());
    for (axis, &length) in shape.iter().enumerate() {
        let length = length as isize;
        let outside = |what: &dyn std::fmt::Debug| {
            CoreError::IndexError(ErrorContext::new(format!(
                "{what:?} is outside of the axis {axis} of an array of the shape {shape:?}"
            )))
        };
        let absolute = |index: isize| if index < 0 { length + index } else { index };
        axes.push(match elements.get(axis) {
            None => Slice::new(0, Some(length), 1),
            Some(element @ &SliceInfoElem::Slice { start, end, step }) => {
                let (start, end) = (absolute(start), end.map_or(length, absolute));
                if start < 0 || start > length || end < 0 || end > length || step == 0 {
                    return Err(outside(element));
                }
                Slice::new(start, Some(end.max(start)), step)
            }
            Some(element @ &SliceInfoElem::Index(index)) => {
                let index = absolute(index);
                if index < 0 || index >= length {
                    return Err(outside(element));
                }
                Slice::new(index, Some(index + 1), 1)
            }
            Some(SliceInfoElem::NewAxis) => {
                return Err(CoreError::DimensionError(ErrorContext::new(
                    "A slice of a memory-mapped array cannot have new axes",
                )))
            }
        });
    }
    Ok(axes)
}

fn slice_info<D: Dimension>(
    elements: Vec<SliceInfoElem>,
) -> CoreResult<SliceInfo<Vec<SliceInfoElem>, D, D>> {
    SliceInfo::try_from(elements).map_err(|e| {
        CoreError::ShapeError(ErrorContext::new(format!(
            "Failed to create slice info: {e}"
        )))
    })
}

/// Extension trait for adding slicing functionality to MemoryMappedArray.
pub trait MemoryMappedSlicing<A: Clone + Copy + 'static + Send + Sync> {
    /// Creates a slice of the memory-mapped array using standard slice syntax.
    ///
    /// The slice has as many dimensions as the array: an index such as in `s![3, ..]` leaves an
    /// axis of the length one. A range that is not inside of the array is an error.
    fn slice<I, E>(&self, sliceinfo: I) -> CoreResult<MemoryMappedSlice<A, E>>
    where
        I: crate::ndarray::SliceArg<E>,
        E: Dimension;

    /// Creates a 1D slice using a range.
    fn slice_1d(
        &self,
        range: impl RangeBounds<usize>,
    ) -> CoreResult<MemoryMappedSlice<A, crate::ndarray::Ix1>>;

    /// Creates a 2D slice using ranges for each dimension.
    fn slice_2d(
        &self,
        row_range: impl RangeBounds<usize>,
        col_range: impl RangeBounds<usize>,
    ) -> CoreResult<MemoryMappedSlice<A, crate::ndarray::Ix2>>;
}

impl<A: Clone + Copy + 'static + Send + Sync> MemoryMappedSlicing<A> for MemoryMappedArray<A> {
    fn slice<I, E>(&self, sliceinfo: I) -> CoreResult<MemoryMappedSlice<A, E>>
    where
        I: crate::ndarray::SliceArg<E>,
        E: Dimension,
    {
        // The slice has to keep the number of dimensions, because its type does.
        let elements = resolve(sliceinfo.as_ref(), &self.shape)?
            .into_iter()
            .map(SliceInfoElem::from)
            .collect();
        let slice = MemoryMappedSlice::new(self.clone_ref()?, slice_info(elements)?);
        slice.calculatedshape()?;
        Ok(slice)
    }

    fn slice_1d(
        &self,
        range: impl RangeBounds<usize>,
    ) -> CoreResult<MemoryMappedSlice<A, crate::ndarray::Ix1>> {
        if self.shape.len() != 1 {
            return Err(CoreError::ShapeError(ErrorContext::new(format!(
                "Expected 1D array, got {}D",
                self.shape.len()
            ))));
        }

        // Convert to explicit range
        let start = match range.start_bound() {
            std::ops::Bound::Included(&n) => n,
            std::ops::Bound::Excluded(&n) => n + 1,
            std::ops::Bound::Unbounded => 0,
        };

        let end = match range.end_bound() {
            std::ops::Bound::Included(&n) => n + 1,
            std::ops::Bound::Excluded(&n) => n,
            std::ops::Bound::Unbounded => self.shape[0],
        };

        if start >= end || end > self.shape[0] {
            return Err(CoreError::ShapeError(ErrorContext::new(format!(
                "Invalid slice range {}..{} for array of shape {:?}",
                start, end, self.shape
            ))));
        }

        // Create SliceInfo for 1D array
        let slice_info = slice_info(vec![SliceInfoElem::Slice {
            start: start as isize,
            end: Some(end as isize),
            step: 1,
        }])?;

        // Create a new reference to the same memory-mapped file
        let source = self.clone_ref()?;
        Ok(MemoryMappedSlice::new(source, slice_info))
    }

    fn slice_2d(
        &self,
        row_range: impl RangeBounds<usize>,
        col_range: impl RangeBounds<usize>,
    ) -> CoreResult<MemoryMappedSlice<A, crate::ndarray::Ix2>> {
        // Ensure we're working with a 2D array
        if self.shape.len() != 2 {
            return Err(CoreError::ShapeError(ErrorContext::new(format!(
                "Expected 2D array, got {}D",
                self.shape.len()
            ))));
        }

        // Convert row _range to explicit _range
        let row_start = match row_range.start_bound() {
            std::ops::Bound::Included(&n) => n,
            std::ops::Bound::Excluded(&n) => n + 1,
            std::ops::Bound::Unbounded => 0,
        };

        let row_end = match row_range.end_bound() {
            std::ops::Bound::Included(&n) => n + 1,
            std::ops::Bound::Excluded(&n) => n,
            std::ops::Bound::Unbounded => self.shape[0],
        };

        // Convert column _range to explicit _range
        let col_start = match col_range.start_bound() {
            std::ops::Bound::Included(&n) => n,
            std::ops::Bound::Excluded(&n) => n + 1,
            std::ops::Bound::Unbounded => 0,
        };

        let col_end = match col_range.end_bound() {
            std::ops::Bound::Included(&n) => n + 1,
            std::ops::Bound::Excluded(&n) => n,
            std::ops::Bound::Unbounded => self.shape[1],
        };

        // Validate ranges
        if row_start >= row_end || row_end > self.shape[0] {
            return Err(CoreError::ShapeError(ErrorContext::new(format!(
                "Invalid row slice _range {}..{} for array of shape {:?}",
                row_start, row_end, self.shape
            ))));
        }

        if col_start >= col_end || col_end > self.shape[1] {
            return Err(CoreError::ShapeError(ErrorContext::new(format!(
                "Invalid column slice _range {}..{} for array of shape {:?}",
                col_start, col_end, self.shape
            ))));
        }

        // Create SliceInfo for 2D array
        let slice_info = slice_info(vec![
            SliceInfoElem::Slice {
                start: row_start as isize,
                end: Some(row_end as isize),
                step: 1,
            },
            SliceInfoElem::Slice {
                start: col_start as isize,
                end: Some(col_end as isize),
                step: 1,
            },
        ])?;

        // Create a new reference to the same memory-mapped file
        let source = self.clone_ref()?;
        Ok(MemoryMappedSlice::new(source, slice_info))
    }
}
