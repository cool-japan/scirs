# SciRS2-WASM: Scientific Computing in WebAssembly

High-performance scientific computing for JavaScript and TypeScript environments, powered by Rust compiled to WebAssembly. Part of the [SciRS2](https://github.com/cool-japan/scirs) ecosystem.

[![License](https://img.shields.io/badge/license-Apache--2.0-blue)](../LICENSE)
[![Version](https://img.shields.io/badge/version-0.6.8-green)]()
[![Status](https://img.shields.io/badge/status-stable-brightgreen)]()

**0.6.8:** `fft` and `ifft` return as many values as the input has; results with several values can be read as properties (`result.slope`); `set_random_seed` works; `minimize`, `minimize_scalar`, `find_root` and `solve_ivp` take JavaScript functions; transposed arrays are read and written in the right order. This document described many functions that the package never had; they are removed from it. See CHANGELOG.md `[0.6.8]`.

**0.6.6:** `js/react-hooks/package.json` license corrected to `Apache-2.0` (it was `MIT`); the library crates it re-exports are checked for `wasm32-unknown-unknown` by `scripts/check-wasm32.sh`. See CHANGELOG.md `[0.6.6]`.

## Overview

`scirs2-wasm` brings the full power of SciRS2's scientific computing capabilities to the browser and Node.js through WebAssembly. It exposes a `wasm-bindgen`-based interface with TypeScript type definitions, SIMD-accelerated operations (where supported by the runtime), and utilities for linear algebra, signal processing, statistics, machine learning, and streaming data processing.

**v0.6.4:** resumes publishing after being skipped at 0.6.3 — `oxifft` 0.4.1 added a hard `compile_error!` for its `threading` (rayon) feature on `wasm32` targets, which `scirs2-fft`/`scirs2-signal` didn't gate for wasm32. Both now declare `oxifft` via target-gated dependencies, so this crate builds again.

## Features

- **Arrays**: `WasmArray` with any number of dimensions, arithmetic, reductions, reshape, transpose
- **Linear algebra**: determinant, inverse, rank, singular values, linear systems
- **FFT**: complex and real transforms, power spectrum, frequencies
- **Signal processing**: Butterworth and FIR filters, convolution, correlation, windows
- **Statistics**: mean, variance, median, percentiles, correlation, cumulative sums
- **Optimization and equations**: minimizers and root finders for JavaScript functions, linear regression, polynomial fits
- **Integration**: rules for samples (trapezoid, Simpson, Romberg), differential equations
- **Interpolation**: linear, cubic spline, Lagrange, PCHIP, Akima
- **Random numbers**: uniform, normal, integer, exponential, with a seed
- TypeScript definitions of all functions come with the package (`scirs2_wasm.d.ts`)
- No JavaScript dependencies

## Installation

### NPM

```bash
npm install scirs2-wasm
```

### Yarn

```bash
yarn add scirs2-wasm
```

### PNPM

```bash
pnpm add scirs2-wasm
```

## Quick Start

### Browser (ES Modules)

```javascript
import init, * as scirs2 from 'scirs2-wasm';

async function main() {
  await init();

  const a = new scirs2.WasmArray([1, 2, 3, 4]);
  const b = new scirs2.WasmArray([5, 6, 7, 8]);

  const sum  = scirs2.add(a, b);
  const mean = scirs2.mean(a);
  const std  = scirs2.std(a);

  console.log('Sum:', sum.to_array());
  console.log('Mean:', mean, 'Std:', std);
}

main();
```

### Node.js

```javascript
const scirs2 = require('scirs2-wasm');

async function main() {
  const matrix = scirs2.WasmArray.from_shape([2, 2], [1, 2, 3, 4]);

  const det   = scirs2.det(matrix);
  const trace = scirs2.trace(matrix);

  console.log('Determinant:', det);
  console.log('Trace:', trace);
}

main();
```

## API Reference

The examples run in Node.js with `const scirs2 = require('scirs2-wasm')`.

### Arrays

```javascript
const arr      = new scirs2.WasmArray([1, 2, 3, 4]);
const typed    = new scirs2.WasmArray(new Float64Array([1, 2, 3, 4]));
const matrix   = scirs2.WasmArray.from_shape([2, 2], [1, 2, 3, 4]);
const zeros    = scirs2.WasmArray.zeros([3, 3]);
const linspace = scirs2.WasmArray.linspace(0, 1, 50);
const arange   = scirs2.WasmArray.arange(0, 10, 0.5);

const sum     = scirs2.add(arr, typed);            // also subtract, multiply, divide
const product = scirs2.dot(matrix, matrix);        // matrix product
const turned  = matrix.transpose().reshape([4]);
console.log(sum.to_array(), product.to_nested_array(), turned.get(1));
```

### Linear Algebra

```javascript
const A = scirs2.WasmArray.from_shape([2, 2], [4, 1, 2, 3]);
const b = new scirs2.WasmArray([1, 2]);

console.log(scirs2.det(A), scirs2.trace(A), scirs2.rank(A), scirs2.norm_frobenius(A));
console.log(scirs2.inv(A).to_nested_array());
console.log(scirs2.solve(A, b).to_array());        // A x = b
console.log(scirs2.svd(A));                        // decomposition as an object
```

### FFT and Signal Processing

```javascript
const signal = [1, 2, 3, 4, 3, 2, 1, 0];

// Complex numbers are interleaved: [re, im, re, im, ...]
const spectrum = scirs2.rfft(signal);
const back     = scirs2.irfft(spectrum, 8);
const power    = scirs2.power_spectrum(signal);
const freqs    = scirs2.rfftfreq(8, 1 / 100);      // sampling interval 1/100

// 2nd order Butterworth low-pass at 10 Hz for a sampling rate of 100 Hz
const { b: num, a: den } = scirs2.butter(2, 10, 'low', 100);
const filtered = scirs2.lfilter(num, den, signal);

const smooth = scirs2.convolve(signal, [0.25, 0.5, 0.25], 'same');
console.log(back, power, freqs, filtered, smooth);
```

### Statistics

```javascript
const data = new scirs2.WasmArray([1, 2, 3, 4, 5, 6, 7, 8, 9, 10]);
console.log(scirs2.mean(data), scirs2.std(data), scirs2.variance(data), scirs2.median(data));
console.log(scirs2.percentile(data, 25), scirs2.percentile(data, 75));

const x = new scirs2.WasmArray([1, 2, 3, 4, 5]);
const y = new scirs2.WasmArray([2, 4, 6, 8, 11]);
console.log(scirs2.corrcoef(x, y));

const line = scirs2.linear_regression([1, 2, 3, 4, 5], [2, 4, 6, 8, 11]);
console.log(line.slope, line.intercept, line.r_squared);
```

### Functions as Arguments

```javascript
// minimum of (x - 2)^2 + 1 between 0 and 5: tolerance, number of steps
console.log(scirs2.minimize_scalar((x) => (x - 2) ** 2 + 1, 0, 5, 1e-10, 200));

// cos x = x
console.log(scirs2.find_root((x) => Math.cos(x) - x, 0, 1, 1e-14, 100));

// Rosenbrock's function from [-1.2, 1]
const rosenbrock = (x) => (1 - x[0]) ** 2 + 100 * (x[1] - x[0] ** 2) ** 2;
console.log(scirs2.minimize(rosenbrock, [-1.2, 1], 1e-12, 2000));

// y'' = -y with y(0) = 0, y'(0) = 1
const orbit = scirs2.solve_ivp((t, y) => [y[1], -y[0]], [0, 1], [0, Math.PI / 2], 200);
console.log(orbit.y[200]);
```

### Random Numbers

```javascript
scirs2.set_random_seed(5n);                        // a BigInt
const uniform = scirs2.random_uniform([2, 3]);
const normal  = scirs2.random_normal([100], 0, 1); // mean, standard deviation
console.log(uniform.to_nested_array(), scirs2.mean(normal));
```

## Building from Source

### Prerequisites

- Rust 1.75+ with `wasm32-unknown-unknown` target
- `wasm-pack` 0.12+
- Node.js 18+

### Build Steps

```bash
# Install Rust WASM target
rustup target add wasm32-unknown-unknown

# Install wasm-pack
curl https://wasm-bindgen.github.io/wasm-pack/installer/init.sh -sSf | sh

# Build for bundlers (webpack, rollup, Vite)
npm run build

# Build for web (plain ES modules, no bundler needed)
npm run build:web

# Build for Node.js (CommonJS)
npm run build:nodejs

# Build with SIMD acceleration
npm run build:simd

# Optimize binary with wasm-opt
npm run optimize
```

### Testing

```bash
# Run tests in headless Firefox
npm test

# Run tests in headless Chrome
npm run test:chrome

# Run tests in Node.js
npm run test:node

# Run Rust unit tests (non-WASM)
cargo test --lib
```

## SIMD

Build with `--features simd` for `wasm32-simd128` vectorization:

```bash
RUSTFLAGS="-C target-feature=+simd128" wasm-pack build --release
```

SIMD is supported in Chrome 91+, Firefox 89+, Safari 16.4+, Edge 91+, and Node.js 20+.

## Browser Compatibility

| Browser | Baseline | With SIMD |
|---------|----------|-----------|
| Chrome  | 91+      | 91+       |
| Firefox | 89+      | 89+       |
| Safari  | 16.4+    | Limited   |
| Edge    | 91+      | 91+       |
| Node.js | 18+      | 20+       |

## Memory Management

WASM uses a linear memory model. Best practices:

1. **Reuse arrays** when possible to reduce allocation overhead
2. **Process in chunks** for datasets larger than a few hundred MB
3. **Monitor memory** with browser DevTools Performance panel
4. **Free large temporaries** with `array.free()` when done

## Module Architecture

```
scirs2-wasm/
├── src/
│   ├── lib.rs           - WASM entry point, init, version
│   ├── array.rs         - WasmArray type and array operations
│   ├── linalg.rs        - Decompositions, solvers
│   ├── stats.rs         - Descriptive statistics
│   ├── fft.rs           - FFT, power spectrum
│   ├── signal.rs        - Filters, convolution, windows
│   ├── optimize.rs      - Regression, minimizers for samples
│   ├── callbacks.rs     - Minimizers, roots and ODEs for JavaScript functions
│   ├── integrate.rs     - Numerical integration
│   ├── interpolate.rs   - Interpolation methods
│   ├── random.rs        - RNG and distributions
│   ├── utils.rs         - Performance timer, capabilities
│   └── error.rs         - WASM-friendly error types
└── Cargo.toml
```

## Related Projects

- [SciRS2](https://github.com/cool-japan/scirs) - Core Rust library
- [scirs2-python](../scirs2-python/) - Python/PyO3 bindings
- [wasm-bindgen](https://github.com/rustwasm/wasm-bindgen) - WASM-JS interop framework

## License

Licensed under the Apache License 2.0. See [LICENSE](../LICENSE) for details.

## Authors

COOLJAPAN OU (Team KitaSan)
