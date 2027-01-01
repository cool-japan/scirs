//! Erosion and dilation with a structuring element in any number of dimensions

use scirs2_core::ndarray::{Array, ArrayD, Dimension, IxDyn};
use scirs2_core::numeric::Float;

use crate::error::{NdimageError, NdimageResult};
use crate::filters::border::map_windows;
use crate::filters::BorderMode;

/// A structuring element together with the samples that it reaches before and after
/// the position on which its origin lies
pub(crate) struct Element {
    active: ArrayD<bool>,
    reach: Vec<(usize, usize)>,
}

impl Element {
    /// `origin` is the index of the element that lies on the position, without it the
    /// element `n / 2` of each axis
    pub(crate) fn new(active: ArrayD<bool>, origin: Option<&[isize]>) -> NdimageResult<Self> {
        if active.ndim() == 0 {
            return Err(NdimageError::InvalidInput(
                "Structure cannot be 0-dimensional".into(),
            ));
        }
        if active.is_empty() {
            return Err(NdimageError::InvalidInput(
                "Structure cannot be empty".into(),
            ));
        }
        if origin.is_some_and(|origin| origin.len() != active.ndim()) {
            return Err(NdimageError::DimensionError(format!(
                "Origin must have same length as structure dimensions (got {} expected {})",
                origin.map_or(0, <[isize]>::len),
                active.ndim()
            )));
        }
        let reach = active
            .shape()
            .iter()
            .enumerate()
            .map(|(d, &n)| {
                let center = origin.map_or((n / 2) as isize, |origin| origin[d]);
                if center < 0 || center >= n as isize {
                    return Err(NdimageError::InvalidInput(format!(
                        "Origin {center} is out of bounds for dimension {d} of size {n}"
                    )));
                }
                Ok((center as usize, n - 1 - center as usize))
            })
            .collect::<NdimageResult<_>>()?;
        Ok(Self { active, reach })
    }

    /// The given structure, or the default of this rank
    pub(crate) fn from_structure<D: Dimension>(
        structure: Option<&Array<bool, D>>,
        default: impl FnOnce() -> NdimageResult<ArrayD<bool>>,
        rank: usize,
        origin: Option<&[isize]>,
    ) -> NdimageResult<Self> {
        let active = match structure {
            Some(structure) => structure.clone().into_dyn(),
            None => default()?,
        };
        if active.ndim() != rank {
            return Err(NdimageError::DimensionError(format!(
                "Structure must have same rank as input (got {} expected {rank})",
                active.ndim()
            )));
        }
        Self::new(active, origin)
    }

    /// The element turned around its origin, which a dilation takes
    pub(crate) fn reflected(&self) -> Self {
        let mut active = self.active.clone();
        for axis in 0..active.ndim() {
            active.invert_axis(scirs2_core::ndarray::Axis(axis));
        }
        Self {
            active,
            reach: self
                .reach
                .iter()
                .map(|&(before, after)| (after, before))
                .collect(),
        }
    }

    fn not_blank(&self) -> NdimageResult<()> {
        if self.active.iter().any(|&a| a) {
            Ok(())
        } else {
            Err(NdimageError::InvalidInput(
                "Structure must have at least one True value".into(),
            ))
        }
    }

    /// The steps from a position to the samples that its window contains
    pub(crate) fn steps(&self) -> Vec<Vec<isize>> {
        self.active
            .indexed_iter()
            .filter(|(_, &active)| active)
            .map(|(position, _)| {
                (0..position.ndim())
                    .map(|d| position[d] as isize - self.reach[d].0 as isize)
                    .collect()
            })
            .collect()
    }

    fn windows<T, D>(
        &self,
        input: &Array<T, D>,
        mode: BorderMode,
        fill: T,
        function: impl Fn(&mut [T]) -> T + Sync,
    ) -> NdimageResult<Array<T, D>>
    where
        T: Copy + Send + Sync,
        D: Dimension,
    {
        if input.ndim() == 0 {
            return Err(NdimageError::InvalidInput(
                "Input array cannot be 0-dimensional".into(),
            ));
        }
        map_windows(
            input,
            self.active.shape(),
            Some(self.active.view()),
            &self.reach,
            mode,
            fill,
            function,
        )?
        .into_dimensionality()
        .map_err(|e| NdimageError::DimensionError(e.to_string()))
    }

    /// Smallest sample under the element, at every position
    pub(crate) fn minimum<T, D>(
        &self,
        input: &Array<T, D>,
        mode: BorderMode,
        fill: T,
    ) -> NdimageResult<Array<T, D>>
    where
        T: Float + Send + Sync,
        D: Dimension,
    {
        self.not_blank()?;
        self.windows(input, mode, fill, |window| {
            window.iter().copied().fold(T::infinity(), T::min)
        })
    }

    /// Largest sample under the element, at every position
    pub(crate) fn maximum<T, D>(
        &self,
        input: &Array<T, D>,
        mode: BorderMode,
        fill: T,
    ) -> NdimageResult<Array<T, D>>
    where
        T: Float + Send + Sync,
        D: Dimension,
    {
        self.not_blank()?;
        self.windows(input, mode, fill, |window| {
            window.iter().copied().fold(T::neg_infinity(), T::max)
        })
    }

    /// Whether all samples under the element have the given value; always true for a
    /// structure without true values
    pub(crate) fn all_equal<D: Dimension>(
        &self,
        input: &Array<bool, D>,
        value: bool,
        border_value: bool,
    ) -> NdimageResult<Array<bool, D>> {
        self.windows(input, BorderMode::Constant, border_value, |window| {
            window.iter().all(|&sample| sample == value)
        })
    }

    /// Replace every element by the answer of `step`, as often as asked for. Elements that
    /// the mask leaves out keep their value.
    pub(crate) fn iterate<D: Dimension>(
        &self,
        input: &Array<bool, D>,
        iterations: usize,
        mask: Option<&Array<bool, D>>,
        step: impl Fn(&Self, &Array<bool, D>) -> NdimageResult<Array<bool, D>>,
    ) -> NdimageResult<Array<bool, D>> {
        self.not_blank()?;
        if let Some(mask) = mask {
            if mask.shape() != input.shape() {
                return Err(NdimageError::DimensionError(format!(
                    "Mask must have the shape of the input (got {:?} expected {:?})",
                    mask.shape(),
                    input.shape()
                )));
            }
        }
        let mut current = input.clone();
        for _ in 0..iterations {
            let mut next = step(self, &current)?;
            if let Some(mask) = mask {
                scirs2_core::ndarray::Zip::from(&mut next)
                    .and(mask)
                    .and(&current)
                    .for_each(|new, &inside, &old| {
                        if !inside {
                            *new = old;
                        }
                    });
            }
            if next == current {
                break;
            }
            current = next;
        }
        Ok(current)
    }
}

/// A box of true values
pub(crate) fn full_box(shape: &[usize]) -> ArrayD<bool> {
    ArrayD::from_elem(IxDyn(shape), true)
}

/// Mark everything that can be reached from `seeds` by steps to elements that are `open`
///
/// All arrays are flat, in row-major order.
pub(crate) fn flood(
    shape: &[usize],
    steps: &[Vec<isize>],
    seeds: Vec<usize>,
    open: impl Fn(usize) -> bool,
    mark: &mut [usize],
    label: usize,
) {
    let mut strides = vec![1_usize; shape.len()];
    for d in (1..shape.len()).rev() {
        strides[d - 1] = strides[d] * shape[d];
    }
    for &seed in &seeds {
        mark[seed] = label;
    }
    let mut pending = seeds;
    while let Some(at) = pending.pop() {
        'steps: for step in steps {
            let mut target = 0;
            for d in 0..shape.len() {
                let position = ((at / strides[d]) % shape[d]) as isize + step[d];
                if position < 0 || position >= shape[d] as isize {
                    continue 'steps;
                }
                target += position as usize * strides[d];
            }
            if mark[target] == 0 && open(target) {
                mark[target] = label;
                pending.push(target);
            }
        }
    }
}
