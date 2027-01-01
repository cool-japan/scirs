//! Distributed FFT Computation Support
//!
//! Every process transforms a block of the array along the axes that are not divided.
//! The process with rank 0 collects the blocks and transforms the divided axes. So a
//! one-dimensional array is transformed by rank 0 alone.

use crate::error::{FFTError, FFTResult};
use crate::fft::fft;
use scirs2_core::ndarray::{ArrayBase, ArrayD, Axis, Data, Dimension, IxDyn, Slice};
use scirs2_core::numeric::Complex64;
use scirs2_core::numeric::NumCast;
use std::fmt::Debug;
use std::ops::Range;
use std::sync::Arc;

/// Domain decomposition strategy for distributed FFT
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DecompositionStrategy {
    /// Slab decomposition (1D partitioning)
    Slab,
    /// Pencil decomposition (2D partitioning)
    Pencil,
    /// Volumetric decomposition (3D partitioning)
    Volumetric,
    /// Adaptive decomposition based on data and node count
    Adaptive,
}

/// Communication pattern for distributed FFT
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CommunicationPattern {
    /// All-to-all communication
    AllToAll,
    /// Point-to-point communication
    PointToPoint,
    /// Neighbor communication
    Neighbor,
    /// Hybrid communication
    Hybrid,
}

/// Configuration for distributed FFT computation
#[derive(Debug, Clone)]
pub struct DistributedConfig {
    /// Number of compute nodes/processes
    pub node_count: usize,
    /// Current node/process rank
    pub rank: usize,
    /// Domain decomposition strategy
    pub decomposition: DecompositionStrategy,
    /// Communication pattern
    pub communication: CommunicationPattern,
    /// Process grid dimensions
    pub process_grid: Vec<usize>,
    /// Local data size per node
    pub local_size: Vec<usize>,
    /// Largest length of an axis; longer ones return an error. No limit by default.
    pub max_local_size: usize,
}

impl Default for DistributedConfig {
    fn default() -> Self {
        Self {
            node_count: 1,
            rank: 0,
            decomposition: DecompositionStrategy::Slab,
            communication: CommunicationPattern::AllToAll,
            process_grid: vec![1],
            local_size: vec![],
            max_local_size: usize::MAX,
        }
    }
}

/// Manager for distributed FFT computation
pub struct DistributedFFT {
    /// Configuration
    config: DistributedConfig,
    /// Communicator (interface to MPI or similar)
    communicator: Arc<dyn Communicator>,
}

/// Trait for communication between processes
pub trait Communicator: Send + Sync + Debug {
    /// Send data to another process
    fn send(&self, data: &[Complex64], dest: usize, tag: usize) -> FFTResult<()>;

    /// Receive data from another process
    fn recv(&self, src: usize, tag: usize, size: usize) -> FFTResult<Vec<Complex64>>;

    /// Collect data from all processes
    ///
    /// Returns the data of all processes, one after the other in the order of the
    /// ranks. The lengths can be different, also zero.
    fn all_to_all(&self, senddata: &[Complex64]) -> FFTResult<Vec<Complex64>>;

    /// Barrier synchronization
    fn barrier(&self) -> FFTResult<()>;

    /// Get the number of processes
    fn size(&self) -> usize;

    /// Get the current process rank
    fn rank(&self) -> usize;
}

impl DistributedFFT {
    /// Create a new distributed FFT manager
    pub fn new(config: DistributedConfig, communicator: Arc<dyn Communicator>) -> Self {
        Self {
            config,
            communicator,
        }
    }

    /// Transform an array along all axes
    ///
    /// All processes must call this with the same array. The result is the one of
    /// [`crate::fftn`], without normalization.
    ///
    /// # Errors
    ///
    /// Returns an error on all processes but the one with rank 0, after they have sent
    /// their part, and if the communicator cannot exchange the data, if an axis is longer
    /// than `max_local_size`, or if the configuration does not fit the array.
    pub fn distributed_fft<S, D>(&self, input: &ArrayBase<S, D>) -> FFTResult<ArrayD<Complex64>>
    where
        S: Data,
        D: Dimension,
        S::Elem: Into<Complex64> + Copy + Debug + NumCast,
    {
        let shape = input.shape();
        if let Some(size) = shape.iter().find(|&&d| d > self.config.max_local_size) {
            return Err(FFTError::ValueError(format!(
                "An axis of length {size} is longer than max_local_size = {}",
                self.config.max_local_size
            )));
        }
        let grid = self.grid(shape)?;
        let mut local = self.decompose_data(&input.to_owned().into_dyn())?;
        if !local.is_empty() {
            transform_axes(&mut local, grid.len()..shape.len())?;
        }
        let mut output = self.collect(local, shape, &grid)?;
        transform_axes(&mut output, 0..grid.len())?;
        Ok(output)
    }

    /// Get the part of the input that belongs to this process
    ///
    /// A process without a part gets an array of the shape `[0]`.
    pub fn decompose_data<T>(&self, input: &ArrayD<T>) -> FFTResult<ArrayD<Complex64>>
    where
        T: Into<Complex64> + Copy + NumCast,
    {
        let grid = self.grid(input.shape())?;
        let block = block(input.shape(), &grid, self.config.rank);
        if block.iter().any(Range::is_empty) {
            return Ok(ArrayD::zeros(IxDyn(&[0])));
        }
        let part = input.slice_each_axis(|axis| match block.get(axis.axis.index()) {
            Some(range) => Slice::from(range.clone()),
            None => Slice::from(..),
        });
        Ok(part.mapv(Into::into))
    }

    /// Put the blocks of all processes together on rank 0
    fn collect(
        &self,
        local: ArrayD<Complex64>,
        shape: &[usize],
        grid: &[usize],
    ) -> FFTResult<ArrayD<Complex64>> {
        let nodes = self.config.node_count;
        if nodes == 1 {
            return Ok(local);
        }
        let values: Vec<Complex64> = local.iter().copied().collect();
        let blocks: Vec<_> = (0..nodes).map(|rank| block(shape, grid, rank)).collect();
        let sizes: Vec<usize> = blocks
            .iter()
            .map(|block| {
                let divided: usize = block.iter().map(ExactSizeIterator::len).product();
                divided * shape[grid.len()..].iter().product::<usize>()
            })
            .collect();

        let gathered = match self.config.communication {
            CommunicationPattern::AllToAll => self.communicator.all_to_all(&values)?,
            CommunicationPattern::PointToPoint if self.config.rank == 0 => {
                let mut gathered = values;
                for (rank, &size) in sizes.iter().enumerate().skip(1) {
                    if size > 0 {
                        gathered.extend(self.communicator.recv(rank, 0, size)?);
                    }
                }
                gathered
            }
            CommunicationPattern::PointToPoint => {
                if !values.is_empty() {
                    self.communicator.send(&values, 0, 0)?;
                }
                Vec::new()
            }
            CommunicationPattern::Neighbor | CommunicationPattern::Hybrid => {
                return Err(FFTError::NotImplementedError(format!(
                    "Communication pattern {:?} for {nodes} processes",
                    self.config.communication
                )));
            }
        };
        if self.config.rank != 0 {
            return Err(FFTError::ValueError(
                "Only the root node (rank 0) produces the final output".to_string(),
            ));
        }
        let total: usize = sizes.iter().sum();
        if gathered.len() != total {
            return Err(FFTError::ComputationError(format!(
                "The communicator returned {} values of {total}",
                gathered.len()
            )));
        }

        let mut output = ArrayD::zeros(IxDyn(shape));
        let mut rest = gathered.as_slice();
        for (block, size) in blocks.iter().zip(sizes) {
            let (values, others) = rest.split_at(size);
            rest = others;
            let mut part = output.slice_each_axis_mut(|axis| match block.get(axis.axis.index()) {
                Some(range) => Slice::from(range.clone()),
                None => Slice::from(..),
            });
            part.iter_mut().zip(values).for_each(|(o, &v)| *o = v);
        }
        Ok(output)
    }

    /// The number of parts for each of the leading axes
    fn grid(&self, shape: &[usize]) -> FFTResult<Vec<usize>> {
        let nodes = self.config.node_count;
        if self.config.rank >= nodes {
            return Err(FFTError::ValueError(format!(
                "The rank {} is not below the number of processes {nodes}",
                self.config.rank
            )));
        }
        if shape.is_empty() || shape.contains(&0) {
            return Err(FFTError::DimensionError(
                "Cannot perform FFT on empty array".to_string(),
            ));
        }
        let (strategy, own_grid) = match self.config.decomposition {
            DecompositionStrategy::Adaptive if nodes >= 8 && shape.len() == 3 => {
                (DecompositionStrategy::Pencil, false)
            }
            DecompositionStrategy::Adaptive if nodes >= 27 && shape.len() > 3 => {
                (DecompositionStrategy::Volumetric, false)
            }
            DecompositionStrategy::Adaptive => (DecompositionStrategy::Slab, false),
            given => (given, true),
        };
        let (name, axes) = match strategy {
            DecompositionStrategy::Pencil => ("Pencil", 2),
            DecompositionStrategy::Volumetric => ("Volumetric", 3),
            _ => return Ok(vec![nodes]),
        };
        if shape.len() < axes {
            return Err(FFTError::DimensionError(format!(
                "{name} decomposition requires at least {axes}D input"
            )));
        }
        let given = &self.config.process_grid;
        if given.len() < axes {
            if own_grid {
                return Err(FFTError::ValueError(format!(
                    "{name} decomposition requires a {axes}D process grid"
                )));
            }
            // The factors of the number of processes that are closest to each other
            let mut rest = nodes;
            return Ok((0..axes)
                .map(|i| {
                    let missing = (axes - i) as u32;
                    let small = |f: usize| f.checked_pow(missing).is_some_and(|p| p <= rest);
                    let factor = if missing == 1 {
                        rest
                    } else {
                        (1..=rest)
                            .take_while(|&f| small(f))
                            .filter(|&f| rest % f == 0)
                            .last()
                            .unwrap_or(1)
                    };
                    rest /= factor;
                    factor
                })
                .collect());
        }
        let grid = given[..axes].to_vec();
        if grid.iter().product::<usize>() != nodes {
            return Err(FFTError::ValueError(format!(
                "Process grid {grid:?} doesn't match node count ({nodes})"
            )));
        }
        Ok(grid)
    }

    /// Create a mock instance for testing
    #[cfg(test)]
    pub fn new_mock(config: DistributedConfig) -> Self {
        let communicator = Arc::new(MockCommunicator::new(config.node_count, config.rank));
        Self {
            config,
            communicator,
        }
    }
}

/// The ranges of the leading axes that belong to a process, the last rank index running
/// fastest
fn block(shape: &[usize], grid: &[usize], rank: usize) -> Vec<Range<usize>> {
    let mut rest = rank;
    let mut ranges: Vec<Range<usize>> = grid
        .iter()
        .zip(shape)
        .rev()
        .map(|(&parts, &size)| {
            let position = rest % parts;
            rest /= parts;
            let length = size.div_ceil(parts);
            (position * length).min(size)..((position + 1) * length).min(size)
        })
        .collect();
    ranges.reverse();
    ranges
}

fn transform_axes(data: &mut ArrayD<Complex64>, axes: Range<usize>) -> FFTResult<()> {
    for axis in axes {
        for mut lane in data.lanes_mut(Axis(axis)) {
            let transformed = fft(&lane.to_vec(), None)?;
            lane.iter_mut().zip(transformed).for_each(|(o, v)| *o = v);
        }
    }
    Ok(())
}

/// Basic MPI-like communicator implementation
#[derive(Debug)]
pub struct BasicCommunicator {
    /// Total number of processes
    size: usize,
    /// Current process rank
    rank: usize,
}

impl BasicCommunicator {
    /// Create a new basic communicator
    pub fn new(size: usize, rank: usize) -> Self {
        Self { size, rank }
    }
}

impl Communicator for BasicCommunicator {
    fn send(&self, data: &[Complex64], dest: usize, tag: usize) -> FFTResult<()> {
        let _ = tag;
        if dest >= self.size {
            return Err(FFTError::ValueError(format!(
                "Invalid destination rank: {} (size: {})",
                dest, self.size
            )));
        }
        if data.is_empty() {
            return Err(FFTError::ValueError("Cannot send empty data".to_string()));
        }

        // This communicator has no real inter-process transport wired up. Sending
        // to a peer other than ourselves cannot succeed, so we report that
        // honestly instead of silently pretending the message was delivered. A
        // self-send (dest == rank) is a no-op and is allowed.
        if dest != self.rank {
            return Err(FFTError::NotImplementedError(format!(
                "BasicCommunicator has no inter-process transport: cannot send from \
                 rank {} to rank {}. Use a real MPI-backed communicator for \
                 multi-process runs.",
                self.rank, dest
            )));
        }

        Ok(())
    }

    fn recv(&self, src: usize, tag: usize, size: usize) -> FFTResult<Vec<Complex64>> {
        let _ = (tag, size);
        if src >= self.size {
            return Err(FFTError::ValueError(format!(
                "Invalid source rank: {} (size: {})",
                src, self.size
            )));
        }

        // No real transport exists, so we cannot receive genuine data from a peer.
        // Returning fabricated zeros here would silently corrupt a distributed
        // computation, so we return an explicit error instead.
        Err(FFTError::NotImplementedError(format!(
            "BasicCommunicator has no inter-process transport: cannot receive on \
             rank {} from rank {}. Use a real MPI-backed communicator for \
             multi-process runs.",
            self.rank, src
        )))
    }

    fn all_to_all(&self, senddata: &[Complex64]) -> FFTResult<Vec<Complex64>> {
        // With a single process, an all-to-all exchange is the identity: the only
        // participant both sends and receives its own data. This is a correct
        // result, not a placeholder.
        if self.size <= 1 {
            return Ok(senddata.to_vec());
        }

        // For more than one process there is no real transport to gather peer
        // contributions, so we must not fabricate a result.
        Err(FFTError::NotImplementedError(format!(
            "BasicCommunicator has no inter-process transport: all-to-all across \
             {} processes is unavailable. Use a real MPI-backed communicator.",
            self.size
        )))
    }

    fn barrier(&self) -> FFTResult<()> {
        // A barrier over a single process is trivially satisfied. With multiple
        // processes there is nothing to synchronize against, so report honestly.
        if self.size <= 1 {
            Ok(())
        } else {
            Err(FFTError::NotImplementedError(format!(
                "BasicCommunicator has no inter-process transport: barrier across \
                 {} processes is unavailable. Use a real MPI-backed communicator.",
                self.size
            )))
        }
    }

    fn size(&self) -> usize {
        self.size
    }

    fn rank(&self) -> usize {
        self.rank
    }
}

/// Mock communicator for testing
#[derive(Debug)]
pub struct MockCommunicator {
    size: usize,
    rank: usize,
}

impl MockCommunicator {
    /// Create a new mock communicator
    pub fn new(size: usize, rank: usize) -> Self {
        Self { size, rank }
    }
}

impl Communicator for MockCommunicator {
    fn send(&self, data: &[Complex64], dest: usize, tag: usize) -> FFTResult<()> {
        let _ = tag; // Unused in this simplified implementation
        if dest >= self.size {
            return Err(FFTError::ValueError(format!(
                "Invalid destination rank: {} (size: {})",
                dest, self.size
            )));
        }

        // Mock implementation, just return success
        Ok(())
    }

    fn recv(&self, src: usize, tag: usize, size: usize) -> FFTResult<Vec<Complex64>> {
        let _ = tag; // Unused in this simplified implementation
        if src >= self.size {
            return Err(FFTError::ValueError(format!(
                "Invalid source rank: {} (size: {})",
                src, self.size
            )));
        }

        // Mock implementation, return zeros
        Ok(vec![Complex64::new(0.0, 0.0); size])
    }

    fn all_to_all(&self, senddata: &[Complex64]) -> FFTResult<Vec<Complex64>> {
        // Mock implementation, return a copy
        Ok(senddata.to_vec())
    }

    fn barrier(&self) -> FFTResult<()> {
        // Mock implementation, no-op
        Ok(())
    }

    fn size(&self) -> usize {
        self.size
    }

    fn rank(&self) -> usize {
        self.rank
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use scirs2_core::ndarray::{Array1, Array2};

    #[test]
    fn test_distributed_config_default() {
        let config = DistributedConfig::default();
        assert_eq!(config.node_count, 1);
        assert_eq!(config.rank, 0);
        assert_eq!(config.decomposition, DecompositionStrategy::Slab);
    }

    #[test]
    fn test_mock_communicator() {
        let comm = MockCommunicator::new(4, 0);
        assert_eq!(comm.size(), 4);
        assert_eq!(comm.rank(), 0);

        // Test send to valid destination
        let data = vec![Complex64::new(1.0, 0.0), Complex64::new(2.0, 0.0)];
        let result = comm.send(&data, 1, 0);
        assert!(result.is_ok());

        // Test send to invalid destination
        let result = comm.send(&data, 4, 0);
        assert!(result.is_err());

        // Test receive from valid source
        let result = comm.recv(1, 0, 2);
        assert!(result.is_ok());
        assert_eq!(result.expect("Operation failed").len(), 2);

        // Test receive from invalid source
        let result = comm.recv(4, 0, 2);
        assert!(result.is_err());

        // Test all_to_all
        let result = comm.all_to_all(&data);
        assert!(result.is_ok());
        assert_eq!(result.expect("Operation failed"), data);

        // Test barrier
        let result = comm.barrier();
        assert!(result.is_ok());
    }

    #[test]
    fn test_slab_decomposition_1d() {
        let config = DistributedConfig {
            node_count: 2,
            rank: 0,
            decomposition: DecompositionStrategy::Slab,
            communication: CommunicationPattern::AllToAll,
            process_grid: vec![2],
            local_size: vec![],
            max_local_size: 16,
        };

        let dfft = DistributedFFT::new_mock(config);

        let input = Array1::from_vec(vec![1.0, 2.0, 3.0, 4.0]).into_dyn();
        let result = dfft.decompose_data(&input);
        assert!(result.is_ok());

        let local_data = result.expect("Operation failed");
        assert_eq!(local_data.ndim(), 1);
        assert_eq!(local_data.shape()[0], 2); // First half of the array
    }

    #[test]
    fn test_slab_decomposition_2d() {
        let config = DistributedConfig {
            node_count: 2,
            rank: 0,
            decomposition: DecompositionStrategy::Slab,
            communication: CommunicationPattern::AllToAll,
            process_grid: vec![2],
            local_size: vec![],
            max_local_size: 16,
        };

        let dfft = DistributedFFT::new_mock(config);

        let input = Array2::from_shape_vec((4, 2), vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0])
            .expect("Operation failed")
            .into_dyn();
        let result = dfft.decompose_data(&input);
        assert!(result.is_ok());

        let local_data = result.expect("Operation failed");
        assert_eq!(local_data.ndim(), 2);
        assert_eq!(local_data.shape()[0], 2); // First half of the rows
        assert_eq!(local_data.shape()[1], 2); // All columns
    }

    #[test]
    fn test_pencil_decomposition_2d() {
        let config = DistributedConfig {
            node_count: 4,
            rank: 0,
            decomposition: DecompositionStrategy::Pencil,
            communication: CommunicationPattern::AllToAll,
            process_grid: vec![2, 2],
            local_size: vec![],
            max_local_size: 16,
        };

        let dfft = DistributedFFT::new_mock(config);

        let input = Array2::from_shape_vec((4, 4), (1..=16).map(|x| x as f64).collect())
            .expect("Operation failed")
            .into_dyn();
        let result = dfft.decompose_data(&input);
        assert!(result.is_ok());

        let local_data = result.expect("Operation failed");
        assert_eq!(local_data.ndim(), 2);
        assert_eq!(local_data.shape()[0], 2); // Half of the rows
        assert_eq!(local_data.shape()[1], 2); // Half of the columns
    }

    #[test]
    fn test_adaptive_decomposition() {
        // Test 1D case
        let config1 = DistributedConfig {
            node_count: 4,
            rank: 0,
            decomposition: DecompositionStrategy::Adaptive,
            communication: CommunicationPattern::AllToAll,
            process_grid: vec![4],
            local_size: vec![],
            max_local_size: 16,
        };

        let dfft1 = DistributedFFT::new_mock(config1);
        let input1 = Array1::from_vec((1..=16).map(|x| x as f64).collect()).into_dyn();
        let result1 = dfft1.decompose_data(&input1);
        assert!(result1.is_ok());

        // Test 2D case
        let config2 = DistributedConfig {
            node_count: 4,
            rank: 0,
            decomposition: DecompositionStrategy::Adaptive,
            communication: CommunicationPattern::AllToAll,
            process_grid: vec![2, 2],
            local_size: vec![],
            max_local_size: 16,
        };

        let dfft2 = DistributedFFT::new_mock(config2);
        let input2 = Array2::from_shape_vec((4, 4), (1..=16).map(|x| x as f64).collect())
            .expect("Operation failed")
            .into_dyn();
        let result2 = dfft2.decompose_data(&input2);
        assert!(result2.is_ok());
    }

    /// Processes as threads
    #[derive(Debug)]
    struct Threads {
        rank: usize,
        to_root: Vec<std::sync::mpsc::Sender<(usize, Vec<Complex64>)>>,
        from_all: std::sync::Mutex<std::sync::mpsc::Receiver<(usize, Vec<Complex64>)>>,
        waiting: std::sync::Mutex<std::collections::HashMap<usize, Vec<Complex64>>>,
    }

    impl Communicator for Threads {
        fn send(&self, data: &[Complex64], dest: usize, _tag: usize) -> FFTResult<()> {
            self.to_root[dest]
                .send((self.rank, data.to_vec()))
                .map_err(|e| FFTError::ComputationError(e.to_string()))
        }

        fn recv(&self, src: usize, _tag: usize, _size: usize) -> FFTResult<Vec<Complex64>> {
            let mut waiting = self.waiting.lock().expect("lock");
            loop {
                if let Some(data) = waiting.remove(&src) {
                    return Ok(data);
                }
                let (rank, data) = self.from_all.lock().expect("lock").recv().expect("open");
                waiting.insert(rank, data);
            }
        }

        fn all_to_all(&self, data: &[Complex64]) -> FFTResult<Vec<Complex64>> {
            for dest in 0..self.size() {
                self.send(data, dest, 0)?;
            }
            let mut all = Vec::new();
            for src in 0..self.size() {
                all.extend(self.recv(src, 0, 0)?);
            }
            Ok(all)
        }

        fn barrier(&self) -> FFTResult<()> {
            Ok(())
        }

        fn size(&self) -> usize {
            self.to_root.len()
        }

        fn rank(&self) -> usize {
            self.rank
        }
    }

    fn run(config: &DistributedConfig, input: &ArrayD<Complex64>) -> FFTResult<ArrayD<Complex64>> {
        let channels: Vec<_> = (0..config.node_count)
            .map(|_| std::sync::mpsc::channel())
            .collect();
        let senders: Vec<_> = channels.iter().map(|c| c.0.clone()).collect();
        let threads: Vec<_> = channels
            .into_iter()
            .enumerate()
            .map(|(rank, (_, receiver))| {
                let communicator = Arc::new(Threads {
                    rank,
                    to_root: senders.clone(),
                    from_all: std::sync::Mutex::new(receiver),
                    waiting: Default::default(),
                });
                let config = DistributedConfig {
                    rank,
                    ..config.clone()
                };
                let input = input.clone();
                std::thread::spawn(move || {
                    DistributedFFT::new(config, communicator).distributed_fft(&input)
                })
            })
            .collect();
        let mut results: Vec<_> = threads
            .into_iter()
            .map(|t| t.join().expect("no panic"))
            .collect();
        assert!(results[1..].iter().all(Result::is_err));
        results.swap_remove(0)
    }

    #[test]
    fn test_result_is_fftn() {
        for shape in [
            &[1500][..],
            &[7],
            &[1100, 3],
            &[5, 6],
            &[4, 5, 6],
            &[3, 4, 2, 5],
        ] {
            let input = ArrayD::from_shape_fn(IxDyn(shape), |i| {
                let sum: usize = i
                    .slice()
                    .iter()
                    .enumerate()
                    .map(|(a, j)| (a + 2) * j * j)
                    .sum();
                Complex64::new((sum as f64).sin(), (0.3 * sum as f64).cos())
            });
            let expected =
                crate::fft::fftn(&input, None, None, None, None, None).expect("valid input");
            use DecompositionStrategy::{Adaptive, Pencil, Slab, Volumetric};
            for (decomposition, node_count, process_grid) in [
                (Slab, 1, vec![1]),
                (Slab, 3, vec![]),
                (Slab, 8, vec![]),
                (Pencil, 1, vec![1, 1]),
                (Pencil, 6, vec![2, 3]),
                (Volumetric, 12, vec![2, 3, 2]),
                (Adaptive, 1, vec![]),
                (Adaptive, 11, vec![]),
                (Adaptive, 30, vec![]),
            ] {
                let axes = match decomposition {
                    Pencil => 2,
                    Volumetric => 3,
                    _ => 1,
                };
                for communication in [
                    CommunicationPattern::AllToAll,
                    CommunicationPattern::PointToPoint,
                ] {
                    let config = DistributedConfig {
                        node_count,
                        decomposition,
                        process_grid: process_grid.clone(),
                        communication,
                        ..DistributedConfig::default()
                    };
                    let result = run(&config, &input);
                    if shape.len() < axes {
                        assert!(result.is_err());
                        continue;
                    }
                    let result = result.expect("valid configuration");
                    assert_eq!(result.shape(), shape);
                    for (a, b) in result.iter().zip(&expected) {
                        assert!((a - b).norm() < 1e-9, "{shape:?} {config:?}: {a} {b}");
                    }
                }
            }
        }
    }

    #[test]
    fn test_no_invented_results() {
        let input = Array2::from_elem((4, 4), 1.0);
        let config = DistributedConfig {
            node_count: 2,
            ..DistributedConfig::default()
        };
        // Neither communicator has the data of the second process.
        assert!(DistributedFFT::new_mock(config.clone())
            .distributed_fft(&input)
            .is_err());
        let basic = DistributedFFT::new(config, Arc::new(BasicCommunicator::new(2, 0)));
        assert!(basic.distributed_fft(&input).is_err());

        let limited = DistributedFFT::new_mock(DistributedConfig {
            max_local_size: 3,
            ..DistributedConfig::default()
        });
        assert!(limited.distributed_fft(&input).is_err());
    }
}
