//! Memory-mapped array implementation for efficient handling of large datasets.
//!
//! This module provides a `MemoryMappedArray` type that uses memory mapping to efficiently
//! access large datasets stored on disk. Memory mapping allows the operating system to
//! page in data as needed, reducing memory usage for very large arrays.
//!
//! Based on `NumPy`'s memmap implementation, this provides similar functionality in Rust.

use super::validation;
use crate::error::{CoreError, CoreResult, ErrorContext, ErrorLocation};
use ::ndarray::{Array, ArrayBase, Data, Dimension, IxDyn};
use ::serde::{Deserialize, Serialize};
use memmap2::{Mmap, MmapMut, MmapOptions};
use oxicode::{config, serde as oxicode_serde};
use std::fs::{File, OpenOptions};
use std::io::{Read, Write};
use std::marker::PhantomData;
use std::mem;
use std::path::{Path, PathBuf};
use std::slice;
use tempfile::NamedTempFile;

/// Access mode for memory-mapped arrays
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AccessMode {
    /// Read-only access
    ReadOnly,
    /// Read-write access
    ReadWrite,
    /// Write access (creates a new file or overwrites existing one)
    Write,
    /// Copy-on-write access (changes not saved to disk)
    CopyOnWrite,
}

impl AccessMode {
    /// Convert to string representation
    pub const fn as_str(&self) -> &'static str {
        match self {
            AccessMode::ReadOnly => "r",
            AccessMode::ReadWrite => "r+",
            AccessMode::Write => "w+",
            AccessMode::CopyOnWrite => "c",
        }
    }
}

/// Implement FromStr for AccessMode to allow parsing from string
impl std::str::FromStr for AccessMode {
    type Err = CoreError;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        match s {
            "r" => Ok(AccessMode::ReadOnly),
            "r+" => Ok(AccessMode::ReadWrite),
            "w+" => Ok(AccessMode::Write),
            "c" => Ok(AccessMode::CopyOnWrite),
            _ => Err(CoreError::ValidationError(
                ErrorContext::new(format!("Invalid access mode: {s}"))
                    .with_location(ErrorLocation::new(file!(), line!())),
            )),
        }
    }
}

/// Memory-mapped array that efficiently maps file data directly into memory
#[derive(Debug)]
pub struct MemoryMappedArray<A>
where
    A: Clone + Copy + 'static + Send + Sync + Send + Sync,
{
    /// The shape of the array
    pub shape: Vec<usize>,
    /// The path to the mapped file
    pub file_path: PathBuf,
    /// The access mode
    pub mode: AccessMode,
    /// The offset in the file where the data starts (in bytes)
    pub offset: usize,
    /// The total number of elements
    pub size: usize,
    /// The memory-mapped data (read-only)
    pub(crate) mmap_view: Option<Mmap>,
    /// The memory-mapped data (mutable)
    pub(crate) mmap_view_mut: Option<MmapMut>,
    /// Whether the file is temporary and should be deleted on drop
    pub(crate) is_temp: bool,
    /// Phantom data for type parameters
    pub(crate) phantom: PhantomData<A>,
}

/// Header information stored at the beginning of the file
#[derive(Serialize, Deserialize, Debug, Clone)]
struct MemoryMappedHeader {
    /// Element type size in bytes
    element_size: usize,
    /// Shape of the array
    shape: Vec<usize>,
    /// Total number of elements
    total_elements: usize,
}

fn io_error(error: std::io::Error) -> CoreError {
    CoreError::IoError(
        ErrorContext::new(error.to_string()).with_location(ErrorLocation::new(file!(), line!())),
    )
}

fn invalid(message: String) -> CoreError {
    CoreError::ValidationError(
        ErrorContext::new(message).with_location(ErrorLocation::new(file!(), line!())),
    )
}

/// The mapping of a part of a file; the second one is set if the mode allows changes
fn map_file(
    path: &Path,
    mode: AccessMode,
    offset: usize,
    bytes: usize,
    align: usize,
) -> Result<(Option<Mmap>, Option<MmapMut>), CoreError> {
    // The mapping begins at a page, so that the offset alone decides about the alignment.
    if offset % align != 0 {
        return Err(invalid(format!(
            "The data begin at the byte {offset} of the file, which is not a multiple of their \
             alignment {align}"
        )));
    }
    let writable = matches!(mode, AccessMode::ReadWrite | AccessMode::Write);
    let file = OpenOptions::new()
        .read(true)
        .write(writable)
        .open(path)
        .map_err(io_error)?;
    let available = file.metadata().map_err(io_error)?.len() as usize;
    let needed = offset
        .checked_add(bytes)
        .ok_or_else(|| invalid("The size of the array overflows".to_string()))?;
    if needed > available {
        // An access behind the end of the file would end the program.
        return Err(invalid(format!(
            "File too small: need {needed} bytes, but file is only {available} bytes"
        )));
    }
    let mut options = MmapOptions::new();
    options.offset(offset as u64).len(bytes);
    // SAFETY: the mapped part lies inside of the file. That no other process makes the file
    // shorter is the condition of every memory mapping.
    unsafe {
        Ok(match mode {
            AccessMode::ReadOnly => (Some(options.map(&file).map_err(io_error)?), None),
            AccessMode::ReadWrite | AccessMode::Write => {
                (None, Some(options.map_mut(&file).map_err(io_error)?))
            }
            AccessMode::CopyOnWrite => (None, Some(options.map_copy(&file).map_err(io_error)?)),
        })
    }
}

impl<A> Clone for MemoryMappedArray<A>
where
    A: Clone + Copy + 'static + Send + Sync,
{
    /// A new mapping of the same file, see [`Self::clone_ref`]
    fn clone(&self) -> Self {
        self.clone_ref()
            .expect("Failed to clone memory mapped array")
    }
}

impl<A> MemoryMappedArray<A>
where
    A: Clone + Copy + 'static + Send + Sync + Send + Sync,
{
    /// Create a new reference to the same memory-mapped file
    ///
    /// Both arrays see the changes of each other, except with `CopyOnWrite`: there the new array
    /// gets a copy of the changes so far. The new array of one that was created with `Write` has
    /// the mode `ReadWrite`.
    pub fn clone_ref(&self) -> CoreResult<Self> {
        let mode = match self.mode {
            AccessMode::Write => AccessMode::ReadWrite,
            mode => mode,
        };
        let bytes = self.size * mem::size_of::<A>();
        let align = mem::align_of::<A>();
        let (mmap_view, mut mmap_view_mut) =
            map_file(&self.file_path, mode, self.offset, bytes, align)?;
        if let (AccessMode::CopyOnWrite, Some(new), Some(old)) =
            (mode, &mut mmap_view_mut, &self.mmap_view_mut)
        {
            // Only a page that was changed needs memory of its own.
            for (new, old) in new.chunks_mut(4096).zip(old.chunks(4096)) {
                if new != old {
                    new.copy_from_slice(old);
                }
            }
        }
        Ok(Self {
            shape: self.shape.clone(),
            file_path: self.file_path.clone(),
            mode,
            offset: self.offset,
            size: self.size,
            mmap_view,
            mmap_view_mut,
            is_temp: false,
            phantom: PhantomData,
        })
    }

    /// Validate safety preconditions and create a slice from raw parts
    ///
    /// # Safety
    /// This method performs comprehensive validation before creating the slice
    fn validate_and_create_slice<'a>(&self, ptr: *const A) -> Result<&'a [A], CoreError> {
        // Validate safety preconditions for from_raw_parts
        if ptr.is_null() {
            return Err(CoreError::MemoryError(
                ErrorContext::new("Memory map pointer is null".to_string())
                    .with_location(ErrorLocation::new(file!(), line!())),
            ));
        }

        // Check alignment
        if (ptr as usize) % std::mem::align_of::<A>() != 0 {
            return Err(CoreError::MemoryError(
                ErrorContext::new(format!(
                    "Memory map pointer is not properly aligned for type {} (alignment: {}, address: 0x{:x})",
                    std::any::type_name::<A>(),
                    std::mem::align_of::<A>(),
                    ptr as usize
                ))
                .with_location(ErrorLocation::new(file!(), line!())),
            ));
        }

        // Check size bounds to prevent overflow
        let element_size = std::mem::size_of::<A>();
        if element_size > 0 && self.size > isize::MAX as usize / element_size {
            return Err(CoreError::MemoryError(
                ErrorContext::new(format!(
                    "Array size {} exceeds maximum safe size for slice creation",
                    self.size
                ))
                .with_location(ErrorLocation::new(file!(), line!())),
            ));
        }

        // Check that we don't exceed the memory map bounds
        let total_bytes = self.size.checked_mul(element_size).ok_or_else(|| {
            CoreError::MemoryError(
                ErrorContext::new("Array size calculation overflows".to_string())
                    .with_location(ErrorLocation::new(file!(), line!())),
            )
        })?;

        let mmap_len = if let Some(ref mmap) = self.mmap_view {
            mmap.len()
        } else if let Some(ref mmap_mut) = self.mmap_view_mut {
            mmap_mut.len()
        } else {
            return Err(CoreError::MemoryError(
                ErrorContext::new("No memory map available".to_string())
                    .with_location(ErrorLocation::new(file!(), line!())),
            ));
        };

        if total_bytes > mmap_len {
            return Err(CoreError::MemoryError(
                ErrorContext::new(format!(
                    "Requested array size {total_bytes} bytes exceeds memory map size {mmap_len} bytes"
                ))
                .with_location(ErrorLocation::new(file!(), line!())),
            ));
        }

        // Now it's safe to create the slice
        // SAFETY: We have validated:
        // 1. ptr is not null
        // 2. ptr is properly aligned for type A
        // 3. self.size * element_size <= isize::MAX
        // 4. the memory region is valid (within the memory map bounds)
        Ok(unsafe { slice::from_raw_parts(ptr, self.size) })
    }

    /// Get the underlying slice of data, in row-major order for more than one dimension
    ///
    /// It is empty if there is no valid mapping, which is so after [`Self::reload`] has failed.
    pub fn as_slice(&self) -> &[A] {
        let ptr = match (&self.mmap_view, &self.mmap_view_mut) {
            (Some(view), _) => view.as_ptr(),
            (_, Some(view)) => view.as_ptr(),
            _ => return &[],
        };
        self.validate_and_create_slice(ptr as *const A)
            .unwrap_or_default()
    }

    /// Open an existing memory-mapped array file
    pub fn path(filepath: &Path, shape: &[usize]) -> Result<Self, CoreError> {
        // Calculate total elements
        let size = shape.iter().product();

        // Open the file for reading
        let file = File::open(filepath)
            .map_err(|e| CoreError::IoError(ErrorContext::new(e.to_string())))?;

        // Get file size
        let file_metadata = file
            .metadata()
            .map_err(|e| CoreError::IoError(ErrorContext::new(e.to_string())))?;
        let file_size = file_metadata.len() as usize;

        // Calculate expected data size
        let element_size = mem::size_of::<A>();
        let data_size = size * element_size;

        // Check if file has enough data
        if data_size > file_size {
            return Err(CoreError::ValidationError(
                ErrorContext::new(format!(
                    "File too small for specified shape: need {data_size} bytes, but file is only {file_size} bytes"
                ))
                .with_location(ErrorLocation::new(file!(), line!())),
            ));
        }

        // Create memory mapping
        let mmap = unsafe {
            MmapOptions::new()
                .len(data_size)
                .map(&file)
                .map_err(|e| CoreError::IoError(ErrorContext::new(e.to_string())))?
        };

        Ok(Self {
            shape: shape.to_vec(),
            file_path: filepath.to_path_buf(),
            mode: AccessMode::ReadOnly,
            offset: 0,
            size,
            mmap_view: Some(mmap),
            mmap_view_mut: None,
            is_temp: false,
            phantom: PhantomData,
        })
    }

    /// Create a new memory-mapped array from an existing array
    ///
    /// # Arguments
    ///
    /// * `data` - The source array to map to a file
    /// * `file_path` - The path to the file to create or open
    /// * `mode` - The access mode
    /// * `offset` - The offset in the file where the data should start (in bytes)
    ///
    /// # Files
    ///
    /// `Write` creates a file with a header (the shape and the size of an element) and the data.
    /// The other modes need a file that exists, with such a header or without one. `ReadWrite`
    /// writes `data` into it. With `ReadOnly` and `CopyOnWrite` the array has the contents of the
    /// file; `data` only says which shape it has, and its elements are not used.
    ///
    /// `offset` counts from the end of the header. Without `data` it can also be a position in the
    /// file behind the header, such as [`Self::offset`] of another array.
    ///
    /// # Returns
    ///
    /// A new `MemoryMappedArray` instance
    pub fn new<S, D>(
        data: Option<&ArrayBase<S, D>>,
        file_path: &Path,
        mode: AccessMode,
        offset: usize,
    ) -> Result<Self, CoreError>
    where
        S: Data<Elem = A>,
        D: Dimension,
    {
        if let Some(array) = data {
            validation::check_not_empty(array)?;
        }
        let element_size = mem::size_of::<A>();
        let align = mem::align_of::<A>();
        let (shape, size, data_offset) = match (data, mode) {
            (_, AccessMode::Write) => {
                let (shape, size) = match data {
                    Some(array) => (array.shape().to_vec(), array.len()),
                    None => {
                        let (header, _) = read_header::<A>(file_path)?;
                        (header.shape, header.total_elements)
                    }
                };
                let header_size = write_header::<A>(file_path, &shape, size, offset)?;
                (shape, size, header_size + offset)
            }
            (Some(array), _) => {
                let (header, header_size) = read_header::<A>(file_path)?;
                let same_shape = header.shape == array.shape();
                let header_size = if header_size == 0 || same_shape {
                    header_size
                } else if mode == AccessMode::ReadWrite {
                    // The old header would describe the new data wrongly.
                    write_header::<A>(file_path, array.shape(), array.len(), offset)?
                } else if header.total_elements == array.len() {
                    header_size
                } else {
                    return Err(invalid(format!(
                        "The file holds an array of the shape {:?}, but the shape {:?} is asked for",
                        header.shape,
                        array.shape()
                    )));
                };
                (array.shape().to_vec(), array.len(), header_size + offset)
            }
            (None, _) => {
                let (header, header_size) = read_header::<A>(file_path)?;
                let start = if offset < header_size {
                    header_size + offset
                } else {
                    offset
                };
                let mut shape = header.shape;
                let mut size = header.total_elements;
                if header_size == 0 {
                    // Without a header the array is what follows the offset.
                    let bytes = std::fs::metadata(file_path).map_err(io_error)?.len() as usize;
                    size = bytes.saturating_sub(start) / element_size.max(1);
                    shape = vec![size];
                }
                (shape, size, start)
            }
        };
        let bytes = size
            .checked_mul(element_size)
            .ok_or_else(|| invalid("The size of the array overflows".to_string()))?;

        if mode == AccessMode::ReadWrite {
            let file = OpenOptions::new()
                .read(true)
                .write(true)
                .open(file_path)
                .map_err(io_error)?;
            let needed = (data_offset + bytes) as u64;
            if data.is_some() && file.metadata().map_err(io_error)?.len() < needed {
                file.set_len(needed).map_err(io_error)?;
            }
        }
        let (mmap_view, mmap_view_mut) = map_file(file_path, mode, data_offset, bytes, align)?;
        let mut result = Self {
            shape,
            file_path: file_path.to_path_buf(),
            mode,
            offset: data_offset,
            size,
            mmap_view,
            mmap_view_mut,
            is_temp: false,
            phantom: PhantomData,
        };
        if let (Some(array), AccessMode::Write | AccessMode::ReadWrite) = (data, mode) {
            result.as_array_mut::<D>()?.assign(array);
        }
        Ok(result)
    }

    /// Create a new memory-mapped array with a temporary file
    ///
    /// # Arguments
    ///
    /// * `data` - The source array to map to a temporary file
    /// * `mode` - The access mode
    /// * `offset` - The offset in the file where the data should start (in bytes)
    ///
    /// # Returns
    ///
    /// A new `MemoryMappedArray` instance backed by a temporary file
    pub fn new_temp<S, D>(
        data: &ArrayBase<S, D>,
        mode: AccessMode,
        offset: usize,
    ) -> Result<Self, CoreError>
    where
        S: Data<Elem = A>,
        D: Dimension,
    {
        let temp_file = NamedTempFile::new()
            .map_err(|e| CoreError::IoError(ErrorContext::new(e.to_string())))?;
        let file_path = temp_file.path().to_path_buf();

        // Manually persist the temp file so it stays around after we return
        let _file = temp_file
            .persist(&file_path)
            .map_err(|e| CoreError::IoError(ErrorContext::new(e.to_string())))?;

        // The file is empty: the data have to be written before they can be mapped for reading.
        let writing = match mode {
            AccessMode::ReadOnly | AccessMode::CopyOnWrite => AccessMode::ReadWrite,
            other => other,
        };

        let mut result = Self::new(Some(data), &file_path, writing, offset).inspect_err(|_| {
            let _ = std::fs::remove_file(&file_path);
        })?;
        result.is_temp = true;
        if writing != mode {
            result.flush()?;
            result.mode = mode;
            result.reload()?;
        }

        Ok(result)
    }

    /// Get a view of the array data as an ndarray Array with the given dimension
    ///
    /// # Returns
    ///
    /// An ndarray Array view of the memory-mapped data
    pub fn as_array<D>(&self) -> Result<Array<A, D>, CoreError>
    where
        D: Dimension,
    {
        // Get a slice to the memory-mapped data
        let data_slice = match (&self.mmap_view, &self.mmap_view_mut) {
            (Some(view), _) => {
                // Read-only view
                let ptr = view.as_ptr() as *const A;
                // Validation: ptr should be within bounds
                // Check that the view has enough bytes for the requested size
                let required_bytes = self.size * std::mem::size_of::<A>();
                if view.len() < required_bytes {
                    return Err(CoreError::ValidationError(
                        ErrorContext::new(format!(
                            "Memory map view too small: {} bytes available, {} bytes required",
                            view.len(),
                            required_bytes
                        ))
                        .with_location(ErrorLocation::new(file!(), line!())),
                    ));
                }
                // Check pointer alignment
                if ptr as usize % std::mem::align_of::<A>() != 0 {
                    return Err(CoreError::ValidationError(
                        ErrorContext::new("Memory map pointer is not properly aligned")
                            .with_location(ErrorLocation::new(file!(), line!())),
                    ));
                }
                unsafe { std::slice::from_raw_parts(ptr, self.size) }
            }
            (_, Some(view)) => {
                // Mutable view
                let ptr = view.as_ptr() as *const A;
                // Validation: ptr should be within bounds
                // Check that the view has enough bytes for the requested size
                let required_bytes = self.size * std::mem::size_of::<A>();
                if view.len() < required_bytes {
                    return Err(CoreError::ValidationError(
                        ErrorContext::new(format!(
                            "Memory map view too small: {} bytes available, {} bytes required",
                            view.len(),
                            required_bytes
                        ))
                        .with_location(ErrorLocation::new(file!(), line!())),
                    ));
                }
                // Check pointer alignment
                if ptr as usize % std::mem::align_of::<A>() != 0 {
                    return Err(CoreError::ValidationError(
                        ErrorContext::new("Memory map pointer is not properly aligned")
                            .with_location(ErrorLocation::new(file!(), line!())),
                    ));
                }
                unsafe { std::slice::from_raw_parts(ptr, self.size) }
            }
            _ => {
                return Err(CoreError::ValidationError(
                    ErrorContext::new("Memory map is not initialized".to_string())
                        .with_location(ErrorLocation::new(file!(), line!())),
                ));
            }
        };

        // No need to create a separate dimension object - use the from_shape_vec method on Array directly
        // This approach works because we're not trying to use the dimension directly
        let shape_vec = self.shape.clone();

        // Create an array from the memory-mapped data
        let array = Array::from_shape_vec(shape_vec, data_slice.to_vec()).map_err(|e| {
            CoreError::ShapeError(
                ErrorContext::new(format!("error: {e}"))
                    .with_location(ErrorLocation::new(file!(), line!())),
            )
        })?;

        // Convert to the requested dimension type
        let array = array.into_dimensionality::<D>().map_err(|e| {
            CoreError::ShapeError(
                ErrorContext::new(format!(
                    "Failed to convert array to requested dimension type: {e}"
                ))
                .with_location(ErrorLocation::new(file!(), line!())),
            )
        })?;

        Ok(array)
    }

    /// Get a mutable view of the array data as an ndarray ArrayViewMut with the given dimension
    ///
    /// # Returns
    ///
    /// A mutable ndarray ArrayViewMut of the memory-mapped data
    ///
    /// # Errors
    ///
    /// Returns an error if the array is in read-only mode
    pub fn as_array_mut<D>(&mut self) -> Result<crate::ndarray::ArrayViewMut<A, D>, CoreError>
    where
        D: Dimension,
    {
        if self.mode == AccessMode::ReadOnly {
            return Err(CoreError::ValidationError(
                ErrorContext::new(
                    "Cannot get mutable view of read-only memory-mapped array".to_string(),
                )
                .with_location(ErrorLocation::new(file!(), line!())),
            ));
        }

        // Get a mutable slice to the memory-mapped data
        let data_slice = if let Some(view) = &mut self.mmap_view_mut {
            let ptr = view.as_mut_ptr() as *mut A;

            // Validate safety preconditions for from_raw_parts_mut
            if ptr.is_null() {
                return Err(CoreError::MemoryError(
                    ErrorContext::new("Memory map pointer is null".to_string())
                        .with_location(ErrorLocation::new(file!(), line!())),
                ));
            }

            // Check alignment
            if (ptr as usize) % std::mem::align_of::<A>() != 0 {
                return Err(CoreError::MemoryError(
                    ErrorContext::new(format!(
                        "Memory map pointer is not properly aligned for type {} (alignment: {}, address: 0x{:x})",
                        std::any::type_name::<A>(),
                        std::mem::align_of::<A>(),
                        ptr as usize
                    ))
                    .with_location(ErrorLocation::new(file!(), line!())),
                ));
            }

            // Check size bounds to prevent overflow
            let element_size = std::mem::size_of::<A>();
            if element_size > 0 && self.size > isize::MAX as usize / element_size {
                return Err(CoreError::MemoryError(
                    ErrorContext::new(format!(
                        "Array size {} exceeds maximum safe size for slice creation",
                        self.size
                    ))
                    .with_location(ErrorLocation::new(file!(), line!())),
                ));
            }

            // Check that we don't exceed the memory map bounds
            let total_bytes = self.size.checked_mul(element_size).ok_or_else(|| {
                CoreError::MemoryError(
                    ErrorContext::new("Array size calculation overflows".to_string())
                        .with_location(ErrorLocation::new(file!(), line!())),
                )
            })?;

            if total_bytes > view.len() {
                return Err(CoreError::MemoryError(
                    ErrorContext::new(format!(
                        "Requested array size {} bytes exceeds memory map size {} bytes",
                        total_bytes,
                        view.len()
                    ))
                    .with_location(ErrorLocation::new(file!(), line!())),
                ));
            }

            // Now it's safe to create the slice
            // SAFETY: We have validated:
            // 1. ptr is not null
            // 2. ptr is properly aligned for type A
            // 3. self.size * element_size <= isize::MAX
            // 4. the memory region is valid (within the memory map bounds)
            unsafe { slice::from_raw_parts_mut(ptr, self.size) }
        } else {
            return Err(CoreError::ValidationError(
                ErrorContext::new("Mutable memory map is not initialized".to_string())
                    .with_location(ErrorLocation::new(file!(), line!())),
            ));
        };

        // Create a mutable array view from the memory-mapped data
        let array_view = crate::ndarray::ArrayViewMut::from_shape(self.shape.clone(), data_slice)
            .map_err(|e| {
            CoreError::ShapeError(
                ErrorContext::new(format!("error: {e}"))
                    .with_location(ErrorLocation::new(file!(), line!())),
            )
        })?;

        // Convert to the requested dimension type
        let array_view = array_view.into_dimensionality::<D>().map_err(|e| {
            CoreError::ShapeError(
                ErrorContext::new(format!(
                    "Failed to convert array to requested dimension type: {e}"
                ))
                .with_location(ErrorLocation::new(file!(), line!())),
            )
        })?;

        Ok(array_view)
    }

    /// Flush changes to disk if the array is writable
    ///
    /// # Returns
    ///
    /// `Ok(())` if the flush succeeded, or an error
    pub fn flush(&mut self) -> Result<(), CoreError> {
        if let Some(view) = &mut self.mmap_view_mut {
            view.flush()
                .map_err(|e| CoreError::IoError(ErrorContext::new(e.to_string())))?;
        }

        Ok(())
    }

    /// Reload the memory mapping from disk
    ///
    /// This function is useful when changes have been made to the underlying file
    /// by other processes or by direct file I/O operations.
    ///
    /// # Returns
    ///
    /// `Ok(())` if the reload succeeded, or an error
    pub fn reload(&mut self) -> Result<(), CoreError> {
        self.flush()?;

        // The old mapping has to go first; some systems do not allow a second one.
        self.mmap_view = None;
        self.mmap_view_mut = None;
        let bytes = self.size * mem::size_of::<A>();
        let align = mem::align_of::<A>();
        (self.mmap_view, self.mmap_view_mut) =
            map_file(&self.file_path, self.mode, self.offset, bytes, align)?;
        Ok(())
    }

    /// Check if the array is temporary
    ///
    /// # Returns
    ///
    /// `true` if the array is backed by a temporary file, `false` otherwise
    pub fn is_temp(&self) -> bool {
        self.is_temp
    }

    /// Get a view of the memory-mapped data as bytes
    ///
    /// # Returns
    ///
    /// A byte slice view of the memory-mapped data
    pub fn as_bytes(&self) -> Result<&[u8], CoreError> {
        match (&self.mmap_view, &self.mmap_view_mut) {
            (Some(view), _) => {
                // Read-only view
                Ok(view)
            }
            (_, Some(view)) => {
                // Mutable view
                Ok(view)
            }
            _ => Err(CoreError::ValidationError(
                ErrorContext::new("Memory map is not initialized".to_string())
                    .with_location(ErrorLocation::new(file!(), line!())),
            )),
        }
    }

    /// Get a mutable view of the memory-mapped data as bytes
    ///
    /// # Returns
    ///
    /// A mutable byte slice view of the memory-mapped data
    pub fn as_bytes_mut(&mut self) -> Result<&mut [u8], CoreError> {
        if self.mode == AccessMode::ReadOnly {
            return Err(CoreError::ValidationError(
                ErrorContext::new(
                    "Cannot get mutable view of read-only memory-mapped array".to_string(),
                )
                .with_location(ErrorLocation::new(file!(), line!())),
            ));
        }

        match &mut self.mmap_view_mut {
            Some(view) => {
                // Mutable view
                Ok(view)
            }
            _ => Err(CoreError::ValidationError(
                ErrorContext::new("Mutable memory map is not initialized".to_string())
                    .with_location(ErrorLocation::new(file!(), line!())),
            )),
        }
    }
}

impl<A> Drop for MemoryMappedArray<A>
where
    A: Clone + Copy + 'static + Send + Sync + Send + Sync,
{
    fn drop(&mut self) {
        // Flush any pending changes
        if let Some(view) = &mut self.mmap_view_mut {
            let _ = view.flush();
        }

        // If temporary, remove the file when done
        if self.is_temp {
            let _ = std::fs::remove_file(&self.file_path);
        }
    }
}

/// Write a new file with a header and room for `size` elements `offset` bytes behind it. Returns the
/// size of the header with the padding that aligns what follows.
fn write_header<A>(
    file_path: &Path,
    shape: &[usize],
    size: usize,
    offset: usize,
) -> Result<usize, CoreError> {
    let align = mem::align_of::<A>();
    if offset % align != 0 {
        return Err(invalid(format!(
            "The offset {offset} is not a multiple of the alignment {align} of the elements"
        )));
    }
    let header = MemoryMappedHeader {
        element_size: mem::size_of::<A>(),
        shape: shape.to_vec(),
        total_elements: size,
    };
    let encoded = oxicode_serde::encode_to_vec(&header, config::standard())
        .map_err(|e| invalid(format!("Failed to serialize header: {e}")))?;
    let mut bytes = (encoded.len() as u64).to_le_bytes().to_vec();
    bytes.extend_from_slice(&encoded);
    bytes.resize(bytes.len().next_multiple_of(align), 0);
    let total = size
        .checked_mul(mem::size_of::<A>())
        .and_then(|data| data.checked_add(bytes.len() + offset))
        .ok_or_else(|| invalid("The size of the array overflows".to_string()))?;

    let mut file = File::create(file_path).map_err(io_error)?;
    file.write_all(&bytes).map_err(io_error)?;
    file.set_len(total as u64).map_err(io_error)?;
    Ok(bytes.len())
}

/// The header of a file and its size with the padding. A file that does not begin with a valid
/// header is taken as plain elements: one axis, and the size 0 of the header.
fn read_header<A: Clone + Copy + 'static + Send + Sync>(
    file_path: &Path,
) -> Result<(MemoryMappedHeader, usize), CoreError> {
    let mut file = File::open(file_path).map_err(io_error)?;
    let file_size = file.metadata().map_err(io_error)?.len() as usize;
    if let Some(found) = parse_header::<A>(&mut file, file_size) {
        return Ok(found);
    }
    let element_size = mem::size_of::<A>();
    let total_elements = file_size / element_size.max(1);
    Ok((
        MemoryMappedHeader {
            element_size,
            shape: vec![total_elements],
            total_elements,
        },
        0,
    ))
}

fn parse_header<A>(file: &mut File, file_size: usize) -> Option<(MemoryMappedHeader, usize)> {
    let mut length = [0u8; 8];
    file.read_exact(&mut length).ok()?;
    let length = usize::try_from(u64::from_le_bytes(length)).ok()?;
    if length > file_size || length > 1024 * 1024 {
        return None;
    }
    let mut encoded = vec![0u8; length];
    file.read_exact(&mut encoded).ok()?;
    let (header, used) = oxicode_serde::decode_owned_from_slice::<MemoryMappedHeader, _>(
        &encoded,
        config::standard(),
    )
    .ok()?;
    let element_size = mem::size_of::<A>();
    let elements = header
        .shape
        .iter()
        .try_fold(1_usize, |product, &axis| product.checked_mul(axis))?;
    if used != length || header.element_size != element_size || header.total_elements != elements {
        return None;
    }

    // Files of old versions have no padding.
    let mut size = 8 + length;
    let mut padding = vec![0u8; size.next_multiple_of(mem::align_of::<A>()) - size];
    if file.read_exact(&mut padding).is_ok() && padding.iter().all(|&b| b == 0) {
        size += padding.len();
    }
    Some((header, size))
}

/// Create a memory-mapped array from an existing file
///
/// # Arguments
///
/// * `file_path` - Path to the file to memory-map
/// * `mode` - Access mode (read-only, read-write, etc.)
/// * `offset` - Offset in bytes from the start of the file
///
/// # Returns
///
/// A new memory-mapped array
#[allow(dead_code)]
pub fn open_mmap<A, D>(
    file_path: &Path,
    mode: AccessMode,
    offset: usize,
) -> Result<MemoryMappedArray<A>, CoreError>
where
    A: Clone + Copy + Send + Sync + 'static,
    D: Dimension,
{
    // Read the header to get shape and element info
    let (header, header_size) = read_header::<A>(file_path)?;

    // Verify element size
    let element_size = std::mem::size_of::<A>();
    if header.element_size != element_size {
        return Err(CoreError::ValidationError(
            ErrorContext::new(format!(
                "Element size mismatch: file has {} bytes, but type requires {} bytes",
                header.element_size, element_size
            ))
            .with_location(ErrorLocation::new(file!(), line!())),
        ));
    }

    // `new` takes a position in the file if it has no data.
    let effective_offset = header_size + offset;

    // Create the array with the header info and effective offset
    MemoryMappedArray::<A>::new::<crate::ndarray::OwnedRepr<A>, D>(
        None,
        file_path,
        mode,
        effective_offset,
    )
}

/// Create a new memory-mapped array file, or map one that exists
///
/// With the modes `ReadOnly` and `CopyOnWrite` the file must exist and the result has its contents,
/// not those of `data`; see [`MemoryMappedArray::new`].
///
/// # Arguments
///
/// * `data` - The array data to write to the file
/// * `file_path` - Path where the memory-mapped file should be created
/// * `mode` - Access mode (should be Write for new files)
/// * `offset` - Offset in bytes from the start of the file
///
/// # Returns
///
/// A new memory-mapped array
#[allow(dead_code)]
pub fn create_mmap<A, S, D>(
    data: &ArrayBase<S, D>,
    file_path: &Path,
    mode: AccessMode,
    offset: usize,
) -> Result<MemoryMappedArray<A>, CoreError>
where
    A: Clone + Copy + 'static + Send + Sync + Send + Sync,
    S: Data<Elem = A>,
    D: Dimension,
{
    MemoryMappedArray::new(Some(data), file_path, mode, offset)
}

/// Create a new temporary memory-mapped array
///
/// # Arguments
///
/// * `data` - The array data to write to the temporary file
/// * `mode` - Access mode
/// * `offset` - Offset in bytes from the start of the file
///
/// # Returns
///
/// A new memory-mapped array backed by a temporary file
#[allow(dead_code)]
pub fn create_temp_mmap<A, S, D>(
    data: &ArrayBase<S, D>,
    mode: AccessMode,
    offset: usize,
) -> Result<MemoryMappedArray<A>, CoreError>
where
    A: Clone + Copy + 'static + Send + Sync + Send + Sync,
    S: Data<Elem = A>,
    D: Dimension,
{
    MemoryMappedArray::new_temp(data, mode, offset)
}
