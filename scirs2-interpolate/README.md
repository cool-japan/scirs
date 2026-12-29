# scirs2-interpolate

[![crates.io](https://img.shields.io/crates/v/scirs2-interpolate.svg)](https://crates.io/crates/scirs2-interpolate)
[![License](https://img.shields.io/badge/license-Apache--2.0-blue.svg)](../LICENSE)
[![Documentation](https://img.shields.io/docsrs/scirs2-interpolate)](https://docs.rs/scirs2-interpolate)
[![Status](https://img.shields.io/badge/status-stable-brightgreen)]()

**Advanced interpolation and approximation for the SciRS2 scientific computing library (v0.6.8).**

`scirs2-interpolate` provides comprehensive interpolation methods for 1D, 2D, and N-dimensional data. It covers standard spline families (cubic, Akima, PCHIP, B-splines, NURBS), scattered-data methods (RBF, Kriging, Moving Least Squares, Natural Neighbor, Barycentric Rational, Thin-Plate Splines, Shepard's method), and advanced features including adaptive B-spline refinement, sparse grids, resampling, streaming interpolation and subdivision surfaces — all as pure Rust.

**0.6.8:** the truncated SVD of tensor trains is repaired. Known issue: the natural neighbour interpolation returns wrong values; use the RBF interpolation. See CHANGELOG.md `[0.6.8]`.

**0.6.6:** the largest hardening pass of the release, measured against SciPy 1.17.0 for the first time: `KrigingInterpolator`, `EnhancedKriging` and `FastKriging` now solve real kriging systems; `CubicSpline`, B-splines, PCHIP, Akima (incl. `makima`) and `BarycentricInterpolator` match SciPy and are safe over the whole floating-point range (`InterpolateError::Overflow`); `RBFInterpolator` interpolates its own data and smoothing works for every kernel; `constrained` splines enforce their constraints; bivariate splines, `RegularGridInterpolator` extrapolation, Delaunay scattered-data interpolation, `KdTree` neighbour searches, moving least squares, `numerical_stability` condition estimates and the streaming / online interpolators are fixed or rewritten; all 29 examples run to completion. Several changes are marked **BREAKING** in CHANGELOG.md `[0.6.6]`.

## Features (v0.6.8)

### 1D Interpolation
- **Linear / nearest-neighbor**: Basic 1D interpolation with boundary handling
- **Cubic spline**: Natural, not-a-knot, clamped, and periodic boundary conditions
- **Akima spline**: Outlier-robust local spline; resists oscillation from rogue data points
- **PCHIP**: Piecewise Cubic Hermite Interpolating Polynomial; shape- and monotonicity-preserving
- **B-splines**: Arbitrary-order B-spline basis with de Boor evaluation; interpolating, least-squares and smoothing fits
- **NURBS**: Non-Uniform Rational B-Splines for exact conic sections and free-form curves
- **Bezier curves**: Rational and polynomial Bezier; de Casteljau evaluation
- **Tension splines**: Splines under tension for feature-preserving interpolation
- **Penalized splines (P-splines)**: Regularized B-spline fitting for noisy data
- **Monotone splines**: Constrained splines preserving monotonicity
- **Hermite splines**: Specified derivative values at knots
- **Floater-Hormann barycentric rational**: Stable barycentric rational interpolation of arbitrary order

### Scattered Data Interpolation
- **RBF (Radial Basis Function)**: Multiquadric, thin-plate spline, Gaussian, inverse multiquadric, linear; parameter optimization included
- **Kriging**: Ordinary and universal kriging with prediction variances; spherical, exponential, Gaussian and power variograms; fast kriging for large data (`advanced`)
- **Moving Least Squares (MLS)**: Weighted polynomial fitting for scattered point clouds; LOESS
- **Natural Neighbor**: Sibson and Laplace interpolation on the Voronoi diagram; gradients and extrapolation
- **Thin-Plate Spline (TPS)**: Global scattered-data interpolant; bending energy minimization
- **Shepard's method**: Inverse distance weighting (`make_shepard_interpolator`), nearest and k nearest neighbours
- **Scattered 2D interpolation**: Delaunay triangulation with linear and Clough-Tocher interpolation, `griddata`

### Spherical and Parametric Interpolation

- **Geospatial interpolation**: Data on the sphere with great-circle distances (`geospatial`)
- **Barycentric interpolation on triangulations** (`BarycentricTriangulation`)
- **Lie groups**: Interpolation of rotations and rigid motions (`lie_group`)
- **Subdivision surfaces**: Loop and Catmull-Clark schemes (`subdivision`)

### Multidimensional Grid Interpolation
- **Regular grid (N-D)**: `RegularGridInterpolator` for arbitrary-dimensional rectilinear grids; linear and cubic
- **Tensor product interpolation**: Bilinear, bicubic, trilinear and N-dimensional grids; tensor B-splines
- **Bivariate splines**: Smoothing and interpolating splines on 2D rectangular grids

### Adaptive Interpolation

- **Multiscale B-splines**: Knots are added where the error or the curvature is large (`make_adaptive_bspline`)
- **Sparse grids**: Smolyak grids and adaptive sparse grids for higher dimensions (`sparse_grid`)

### Performance and Accuracy
- **SIMD-accelerated B-spline evaluation**: Vectorized de Boor algorithm (`simd`)
- **Parallel interpolation**: Multi-threaded batch evaluation for large point clouds
- **Fast Kriging**: O(k^3) local Kriging; fixed-rank approximation; sparse tapering; HODLR
- **Spatial data structures**: K-d trees and ball trees for O(log n) neighbor queries

## Quick Start

Add to your `Cargo.toml`:

```toml
[dependencies]
scirs2-interpolate = "0.6.8"
```

With optional performance features:

```toml
[dependencies]
scirs2-interpolate = { version = "0.6.8", features = ["simd", "linalg"] }
```

### Cubic spline interpolation

```rust
use scirs2_core::ndarray::array;
use scirs2_interpolate::spline::{CubicSpline, SplineBoundaryCondition};

let x = array![0.0f64, 1.0, 2.0, 3.0, 4.0];
let y = array![0.0f64, 1.0, 4.0, 9.0, 16.0];

// `CubicSpline::new` has natural boundary conditions; SciPy's default is not-a-knot
let spline = CubicSpline::with_boundary_condition(
    &x.view(),
    &y.view(),
    SplineBoundaryCondition::NotAKnot,
)?;

let y_interp = spline.evaluate(2.5)?;
println!("spline(2.5) = {}", y_interp); // 6.25
```

### PCHIP (shape-preserving)

```rust
use scirs2_core::ndarray::array;
use scirs2_interpolate::interp1d::{pchip_interpolate, PchipInterpolator};

let x = array![0.0f64, 1.0, 2.0, 3.0, 4.0];
let y = array![0.0f64, 1.0, 4.0, 9.0, 16.0];

// Convenience function
let x_new = array![0.5f64, 1.5, 2.5, 3.5];
let y_new = pchip_interpolate(&x.view(), &y.view(), &x_new.view(), true)?;

// Or create an object for repeated evaluation
let interp = PchipInterpolator::new(&x.view(), &y.view(), true)?;
println!("PCHIP(2.5) = {}", interp.evaluate(2.5)?);
```

### RBF interpolation of scattered 2D data

```rust
use scirs2_core::ndarray::{array, Array2};
use scirs2_interpolate::advanced::rbf::{RBFInterpolator, RBFKernel};

// Scattered points (x,y) in 2D
let pts = Array2::from_shape_vec((5, 2), vec![
    0.0, 0.0,  1.0, 0.0,  0.0, 1.0,  1.0, 1.0,  0.5, 0.5,
])?;
let vals = array![0.0f64, 1.0, 1.0, 2.0, 0.5];

let interp = RBFInterpolator::new(&pts.view(), &vals.view(), RBFKernel::ThinPlateSpline, 1.0)?;

let query = Array2::from_shape_vec((1, 2), vec![0.25, 0.75])?;
let result = interp.interpolate(&query.view())?;
println!("RBF(0.25, 0.75) = {}", result[0]);
```

### Kriging with uncertainty

```rust
use scirs2_interpolate::kriging::{GaussianVariogram, OrdinaryKriging};

let points = vec![
    vec![0.0, 0.0], vec![1.0, 0.0], vec![0.0, 1.0], vec![1.0, 1.0], vec![0.5, 0.5],
];
let values = vec![0.0, 1.0, 1.0, 2.0, 0.5];

let variogram = GaussianVariogram { nugget: 0.0, sill: 1.0, range: 1.0 };
let kriging = OrdinaryKriging::fit(points, values, Box::new(variogram))?;

let (prediction, variance) = kriging.predict(&[0.3, 0.7])?;
println!("prediction = {}, standard deviation = {}", prediction, variance.sqrt());
```

### Natural Neighbor interpolation

Known issue in 0.6.8: the values between the points are wrong (a plane is not reproduced); use the RBF interpolation.

```rust
use scirs2_core::ndarray::{array, Array2};
use scirs2_interpolate::voronoi::make_sibson_interpolator;

let pts = Array2::from_shape_vec((6, 2), vec![
    0.0, 0.0,  2.0, 0.0,  1.0, 1.5,
    0.0, 3.0,  2.0, 3.0,  1.0, 1.0,
])?;
let vals = array![0.0f64, 1.0, 2.0, 3.0, 4.0, 5.0];

let interp = make_sibson_interpolator(pts, vals)?;
println!("NN(1.0, 1.0) = {}", interp.interpolate(&array![1.0, 1.0].view())?); // 5
```

### Barycentric rational interpolation (Floater-Hormann)

```rust
use scirs2_core::ndarray::array;
use scirs2_interpolate::rational_interpolation::FloaterHormann;

let x = array![0.0f64, 1.0, 2.0, 3.0, 4.0];
let y = array![0.0f64, 0.841, 0.909, 0.141, -0.757];

// d=3 blending parameter
let interp = FloaterHormann::new(&x.view(), &y.view(), 3)?;
println!("FH(1.5) = {}", interp.evaluate(1.5)?);
```

### Adaptive refinement of a B-spline

```rust
use scirs2_core::ndarray::{array, Array1};
use scirs2_interpolate::multiscale::{MultiscaleBSpline, RefinementCriterion};
use scirs2_interpolate::ExtrapolateMode;

let x = Array1::linspace(0.0, 1.0, 101);
let y = x.mapv(|x: f64| (12.0 * x * x).sin());

// 6 initial knots, degree 3, at most 8 levels, error at most 1e-3
let mut spline =
    MultiscaleBSpline::new(&x.view(), &y.view(), 6, 3, 8, 1e-3, ExtrapolateMode::Extrapolate)?;
spline.auto_refine(RefinementCriterion::AbsoluteError, 5)?;
println!("{}", spline.evaluate(&array![0.5].view())?[0]); // sin(3) = 0.1411
```

## API Overview

| Module | Description |
|--------|-------------|
| `interp1d` | 1D interpolation: linear, nearest, cubic, PCHIP |
| `spline` | Cubic splines with multiple boundary conditions |
| `bspline` | B-spline basis and fitting |
| `nurbs` | NURBS curves and surfaces |
| `bezier` | Rational and polynomial Bezier |
| `rational_interpolation` | Floater-Hormann barycentric rational interpolation |
| `advanced::rbf`, `rbf_interpolation` | Radial Basis Function interpolation, thin-plate splines |
| `kriging`, `advanced` | Ordinary and universal kriging, fast kriging |
| `local` | Moving Least Squares, local polynomials (LOESS) |
| `voronoi` | Natural neighbor (Sibson, Laplace) interpolation |
| `polyharmonic` | Polyharmonic and thin-plate splines |
| `scattered_nd` | Shepard, nearest and k nearest neighbours |
| `triangulation_interp`, `griddata` | Delaunay-based scattered interpolation |
| `geospatial` | Interpolation on the sphere |
| `tensor_product` | Tensor product N-D grid interpolation |
| `interpnd` | Regular grid N-D interpolation |
| `polynomial_interpolation` | Lagrange, Newton polynomial interpolation |
| `multiscale` | Adaptive B-spline refinement |
| `sparse_grid` | Smolyak and adaptive sparse grids |
| `utils` | Differentiation, integration, error estimation helpers |

## Feature Flags

| Feature | Description |
|---------|-------------|
| `simd` | SIMD-accelerated B-spline and distance computations (`scirs2-core/simd`) |
| `linalg` | Advanced linear algebra via OxiBLAS (pure Rust) |
| `parallel` | Multi-threaded batch evaluation via Rayon (`scirs2-core/parallel`) |
| `scipy-comparison` | SciPy comparison benchmarks, requires Python with scipy/numpy (`pyo3`) |

`default = []` — no features are enabled by default; core interpolation methods are always available regardless.

## Documentation

Full API documentation is available at [docs.rs/scirs2-interpolate](https://docs.rs/scirs2-interpolate).

## License

Licensed under the Apache License 2.0. See [LICENSE](../LICENSE) for details.
