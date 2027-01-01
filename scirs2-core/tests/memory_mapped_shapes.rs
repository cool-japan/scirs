//! Memory-mapped arrays with more than one axis, other memory layouts, steps and access modes
#![cfg(feature = "memory_efficient")]

use scirs2_core::memory_efficient::{
    create_mmap, create_temp_mmap, open_mmap, AccessMode, ChunkingStrategy, MemoryMappedArray,
    MemoryMappedChunkIter, MemoryMappedChunks, MemoryMappedSlicing,
};
use scirs2_core::ndarray::{s, Array1, Array2, Array3, Ix1, Ix2, IxDyn};
use tempfile::tempdir;

fn numbers(rows: usize, columns: usize) -> Array2<f64> {
    Array2::from_shape_fn((rows, columns), |(i, j)| (i * 100 + j) as f64)
}

const STRATEGIES: [ChunkingStrategy; 7] = [
    ChunkingStrategy::Auto,
    ChunkingStrategy::Fixed(7),
    ChunkingStrategy::Fixed(1000),
    ChunkingStrategy::FixedBytes(50),
    ChunkingStrategy::FixedBytes(1),
    ChunkingStrategy::NumChunks(7),
    ChunkingStrategy::NumChunks(130),
];

#[test]
fn chunks_of_arrays_with_several_axes() {
    let dir = tempdir().expect("a temporary directory");
    let data = Array3::<i32>::from_shape_fn((5, 6, 4), |(i, j, k)| (i * 100 + j * 10 + k) as i32);
    let ordered: Vec<i32> = data.iter().copied().collect();
    for (number, strategy) in STRATEGIES.into_iter().enumerate() {
        let path = dir.path().join(format!("{number}.bin"));
        let mut mmap = create_mmap(&data, &path, AccessMode::Write, 0).expect("created");
        let chunks = mmap.process_chunks(strategy, |chunk, index| (index, chunk.to_vec()));
        assert_eq!(chunks.len(), mmap.chunk_count(strategy), "{strategy:?}");
        assert!(chunks.iter().enumerate().all(|(i, chunk)| i == chunk.0));
        assert!(
            chunks.iter().all(|chunk| !chunk.1.is_empty()),
            "{strategy:?}"
        );
        let joined: Vec<i32> = chunks.into_iter().flat_map(|chunk| chunk.1).collect();
        assert_eq!(joined, ordered, "{strategy:?}");
        let joined: Vec<i32> = mmap.chunks(strategy).flatten().collect();
        assert_eq!(joined, ordered, "{strategy:?}");

        mmap.process_chunks_mut(strategy, |chunk, index| {
            chunk.iter_mut().for_each(|x| *x = *x * 2 + index as i32)
        });
        let changed = mmap.as_array::<IxDyn>().expect("values");
        // The file has the changes, too.
        let opened = open_mmap::<i32, IxDyn>(&path, AccessMode::ReadOnly, 0).expect("opened");
        assert_eq!(opened.as_array::<IxDyn>().expect("values"), changed);
        assert_eq!(changed.shape(), [5, 6, 4]);
        for (new, old) in changed.iter().zip(&ordered) {
            let index = new - 2 * old;
            assert!((0..mmap.chunk_count(strategy) as i32).contains(&index));
        }
    }
}

#[cfg(feature = "parallel")]
#[test]
fn parallel_chunks_of_a_matrix() {
    use scirs2_core::memory_efficient::MemoryMappedChunksParallel;
    let data = numbers(9, 11);
    let mut mmap = create_temp_mmap(&data, AccessMode::ReadWrite, 0).expect("created");
    for strategy in STRATEGIES {
        let sums = mmap.process_chunks_parallel(strategy, |chunk, _| chunk.iter().sum::<f64>());
        assert_eq!(
            sums,
            mmap.process_chunks(strategy, |chunk, _| chunk.iter().sum::<f64>())
        );
    }
    mmap.process_chunks_mut_parallel(ChunkingStrategy::Fixed(10), |chunk, _| {
        chunk.iter_mut().for_each(|x| *x += 1.0)
    });
    assert_eq!(mmap.as_array::<Ix2>().expect("values"), &data + 1.0);
}

#[test]
#[should_panic(expected = "cannot be changed")]
fn chunks_of_a_read_only_array_cannot_be_changed() {
    let mut mmap = create_temp_mmap(&numbers(2, 2), AccessMode::ReadOnly, 0).expect("created");
    mmap.process_chunks_mut(ChunkingStrategy::Auto, |chunk, _| chunk.fill(0.0));
}

#[test]
fn slices_are_those_of_ndarray() {
    let dir = tempdir().expect("a temporary directory");
    let path = dir.path().join("slices.bin");
    let data = numbers(15, 17);
    let created = create_mmap(&data, &path, AccessMode::Write, 0).expect("created");
    let opened = open_mmap::<f64, Ix2>(&path, AccessMode::ReadOnly, 0).expect("opened");
    for mmap in [&created, &opened] {
        macro_rules! check {
            ($($slice:expr),*) => {$(
                let slice = mmap.slice($slice).expect("a valid slice");
                let expected = data.slice($slice);
                assert_eq!(slice.load().expect("values"), expected);
                assert_eq!(slice.shape(), expected.raw_dim());
            )*};
        }
        check!(
            s![2..12;2, 4..14;2],
            s![.., 3..],
            s![..;3, ..-2],
            s![1..14;-4, ..;-1],
            s![-5.., -3..-1],
            s![4..4, ..]
        );
        let row = mmap
            .slice(s![3, 1..4])
            .expect("a row")
            .load()
            .expect("values");
        assert_eq!(row, data.slice(s![3..4, 1..4]));
        let part = mmap
            .slice_2d(2..5, ..=3)
            .expect("a part")
            .load()
            .expect("values");
        assert_eq!(part, data.slice(s![2..5, 0..4]));
        assert!(mmap.slice::<_, Ix2>(s![0..16, ..]).is_err());
        assert!(mmap.slice::<_, Ix2>(s![.., 17]).is_err());
        assert!(mmap.slice::<_, Ix1>(s![..]).is_err());
        assert!(mmap.slice_1d(0..3).is_err());
    }

    let deep = Array3::<u16>::from_shape_fn((4, 5, 6), |(i, j, k)| (i * 100 + j * 10 + k) as u16);
    let mmap = create_temp_mmap(&deep, AccessMode::ReadOnly, 0).expect("created");
    let part = mmap
        .slice(s![1..;2, .., 1..6;-2])
        .expect("a slice")
        .load()
        .expect("values");
    assert_eq!(part, deep.slice(s![1..;2, .., 1..6;-2]));
}

#[test]
fn existing_files_are_read_behind_their_header() {
    let dir = tempdir().expect("a temporary directory");
    let path = dir.path().join("data.bin");
    let data = numbers(3, 4);
    for offset in [0, 64] {
        drop(create_mmap(&data, &path, AccessMode::Write, offset).expect("created"));
        for mode in [AccessMode::ReadOnly, AccessMode::CopyOnWrite] {
            let same = create_mmap(&data, &path, mode, offset).expect("mapped");
            assert_eq!(same.as_array::<Ix2>().expect("values"), data);
            let opened = open_mmap::<f64, Ix2>(&path, mode, offset).expect("opened");
            assert_eq!(opened.as_array::<Ix2>().expect("values"), data);
            assert_eq!(opened.clone().as_slice(), opened.as_slice());
        }
    }
    drop(create_mmap(&data, &path, AccessMode::Write, 0).expect("created"));
    // The contents are those of the file, in the shape that is asked for.
    let zeros = Array2::<f64>::zeros((4, 3));
    let other = create_mmap(&zeros, &path, AccessMode::ReadOnly, 0).expect("mapped");
    assert_eq!(other.shape, [4, 3]);
    assert!(other.as_slice().iter().eq(data.iter()));
    let wrong = Array1::<f64>::zeros(5);
    assert!(create_mmap(&wrong, &path, AccessMode::ReadOnly, 0).is_err());

    // Writing keeps the header right.
    for new in [numbers(3, 4) * 2.0, numbers(2, 5)] {
        drop(create_mmap(&new, &path, AccessMode::ReadWrite, 0).expect("mapped"));
        let opened = open_mmap::<f64, Ix2>(&path, AccessMode::ReadOnly, 0).expect("opened");
        assert_eq!(opened.as_array::<Ix2>().expect("values"), new);
    }
}

#[test]
fn files_without_a_header() {
    let dir = tempdir().expect("a temporary directory");
    let path = dir.path().join("raw.bin");
    let values: Vec<f64> = (0..12).map(|i| i as f64 + 0.5).collect();
    let bytes: Vec<u8> = values.iter().flat_map(|x| x.to_ne_bytes()).collect();
    std::fs::write(&path, bytes).expect("written");
    let shape = Array2::<f64>::zeros((3, 4));
    let mmap = create_mmap(&shape, &path, AccessMode::ReadOnly, 0).expect("mapped");
    assert_eq!(mmap.as_slice(), values);
    let tail = open_mmap::<f64, IxDyn>(&path, AccessMode::ReadOnly, 32).expect("opened");
    assert_eq!(tail.as_slice(), &values[4..]);
    assert!(create_mmap(&shape, &path, AccessMode::ReadOnly, 8).is_err());
    assert!(create_mmap(&shape, &path, AccessMode::CopyOnWrite, 8).is_err());
    assert!(open_mmap::<f64, IxDyn>(&path, AccessMode::ReadOnly, 3).is_err());
}

#[test]
fn every_memory_layout_is_written_in_row_major_order() {
    let data = numbers(6, 5);
    let parts = [data.t().to_owned(), data.slice(s![..;2, ..;-1]).to_owned()];
    for mode in [
        AccessMode::ReadOnly,
        AccessMode::ReadWrite,
        AccessMode::Write,
        AccessMode::CopyOnWrite,
    ] {
        for part in &parts {
            let mmap = create_temp_mmap(part, mode, 0).expect("created");
            assert_eq!(mmap.mode, mode);
            assert_eq!(&mmap.as_array::<Ix2>().expect("values"), part);
        }
        let mmap = create_temp_mmap(&data.slice(s![1..;2, ..;-2]), mode, 0).expect("created");
        let expected = data.slice(s![1..;2, ..;-2]);
        assert_eq!(mmap.as_array::<Ix2>().expect("values"), expected);
    }
}

#[test]
fn clones_see_the_same_data() {
    let dir = tempdir().expect("a temporary directory");
    let path = dir.path().join("clone.bin");
    let data = numbers(3, 4);
    let mut first = create_mmap(&data, &path, AccessMode::Write, 0).expect("created");
    let second = first.clone();
    assert_eq!(second.as_array::<Ix2>().expect("values"), data);
    first.as_array_mut::<Ix2>().expect("writable")[[1, 1]] = -1.0;
    assert_eq!(second.as_array::<Ix2>().expect("values")[[1, 1]], -1.0);

    let mut private: MemoryMappedArray<f64> =
        open_mmap::<f64, Ix2>(&path, AccessMode::CopyOnWrite, 0).expect("opened");
    private.process_chunks_mut(ChunkingStrategy::Auto, |chunk, _| chunk.fill(7.0));
    let copy = private.clone();
    private.as_array_mut::<Ix2>().expect("writable").fill(8.0);
    assert!(copy.as_slice().iter().all(|&x| x == 7.0));
    assert_eq!(second.as_array::<Ix2>().expect("values")[[1, 1]], -1.0);
}
