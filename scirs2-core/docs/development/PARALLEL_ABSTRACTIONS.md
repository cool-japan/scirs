# Parallel Abstractions in scirs2-core

## Overview

The `scirs2-core::parallel_ops` module provides a unified interface for parallel operations across the SciRS2 project. It wraps Rayon functionality when the `parallel` feature is enabled and provides sequential fallbacks when it's disabled.

## Purpose

This abstraction layer serves several purposes:

1. **Policy Compliance**: Enforces the project policy that modules should use core abstractions rather than direct dependencies
2. **Feature Flexibility**: Allows parallel processing to be toggled via feature flags
3. **Graceful Degradation**: Provides sequential fallbacks when parallel processing is disabled
4. **Consistent API**: Ensures consistent parallel patterns across all SciRS2 modules

## Design Approach

The module takes a pragmatic approach:

- When `parallel` feature is enabled: Directly re-exports `rayon::prelude::*`
- When `parallel` feature is disabled: The same names are sequential stand-ins
  built on `std` iterators. The module is compiled in both cases (it was gated
  on `parallel` until 0.6.6, which left the fallbacks unbuilt and broken).

This design ensures:
- Zero overhead when using parallel features
- Full compatibility with existing Rayon code when `parallel` is on
- The same source compiling and giving the same results with `parallel` off,
  for the subset below

### What the sequential stand-ins cover

- Entry points: `into_par_iter()`, `par_iter()`, `par_iter_mut()`,
  `par_chunks()`, `par_chunks_mut()`, `par_windows()`, `par_bridge()` return the
  corresponding `std` iterator; `par_sort*` sorts in place.
- Every adapter `std::iter::Iterator` has under the same name and shape (`map`,
  `filter`, `enumerate`, `zip`, `for_each`, `sum`, `collect`, …).
- Rayon-only adapters with a sequential meaning: `reduce_with`, `find_any`,
  `find_first`, `position_any`, `flat_map_iter`, `flatten_iter`, `map_with`,
  `map_init`, `for_each_with`, `for_each_init`, `with_min_len`, `with_max_len`,
  `collect_into_vec`.
- All free functions of the module; `num_threads()` is 1.

### What they do not cover

Code using these compiles only with `parallel`, and the crate that writes it
gates it on the feature:

- `fold`, `reduce`, `try_fold`, `try_reduce` — Rayon's take an identity closure,
  `std`'s do not, so they fail to compile rather than change meaning. Use
  `reduce_with`, `sum` or `parallel_tree_reduce` in code meant for both.
- Rayon adapters with no stand-in (`chunks`, `update`, `while_some`, …).
- `ThreadPool` / `ThreadPoolBuilder`.
- `ndarray`'s own parallel methods (`par_mapv_inplace`, `Zip::par_for_each`,
  `par_azip!`).

The stand-in traits deliberately declare no method that `Iterator` declares:
a trait that re-declared `map` would make every `.map(…)` ambiguous in a file
that glob-imports the module. The module's unit tests run with the same
expected values in both configurations
(`cargo nextest run -p scirs2-core --lib parallel_ops` with and without
`--features parallel`).

## Usage

### For Module Authors

Replace direct Rayon imports:
```rust
// Old - direct dependency
use rayon::prelude::*;

// New - use core abstractions
use scirs2_core::parallel_ops::*;
```

### In Cargo.toml

Remove direct rayon dependency:
```toml
[dependencies]
# Remove this:
# rayon = { workspace = true }

# Keep this:
scirs2-core = { workspace = true, features = ["parallel"] }
```

### Code Example

```rust
use scirs2_core::parallel_ops::*;

// Works with or without the parallel feature
let results: Vec<i32> = (0..1000)
    .into_par_iter()
    .map(|x| x * x)
    .collect();

// Check if parallel is enabled
if is_parallel_enabled() {
    println!("Using {} threads", num_threads());
}
```

## Helper Functions

The module provides additional helper functions:

- `par_range(start, end)` - Create a parallel iterator from a range
- `par_chunks(slice, size)` - Process slices in parallel chunks
- `par_scope(closure)` - Execute in a parallel scope
- `par_join(a, b)` - Execute two closures in parallel
- `is_parallel_enabled()` - Check if parallel processing is available
- `num_threads()` - Get the number of threads used for parallel operations

## Migration Status

### Completed Modules
- ✅ scirs2-spatial - Successfully migrated to use core parallel abstractions
- ✅ scirs2-core - Provides the parallel abstractions

### Pending Modules
- 🔄 scirs2-optimize - Already migrated SIMD, parallel migration pending
- 🔄 scirs2-fft - Already migrated SIMD, parallel migration pending
- 🔄 Other modules - To be migrated as needed

## Benefits

1. **Simplified Dependencies**: Modules no longer need direct rayon dependency
2. **Consistent Behavior**: All modules behave consistently with feature flags
3. **Future Flexibility**: Easy to switch parallel backends if needed
4. **Testing**: Easier to test both parallel and sequential code paths
5. **Policy Compliance**: Follows the strict project policy for using core abstractions