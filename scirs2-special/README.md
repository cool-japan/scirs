# scirs2-special

[![crates.io](https://img.shields.io/crates/v/scirs2-special.svg)](https://crates.io/crates/scirs2-special)
[![License](https://img.shields.io/badge/license-Apache--2.0-blue.svg)](../LICENSE)
[![Documentation](https://img.shields.io/docsrs/scirs2-special)](https://docs.rs/scirs2-special)
[![Status](https://img.shields.io/badge/status-stable-brightgreen)]()

**Special mathematical functions for the SciRS2 scientific computing library (v0.6.8).**

`scirs2-special` provides special mathematical functions modeled after SciPy's `special` module: the gamma, error, Bessel, elliptic, Airy, hypergeometric and zeta families, orthogonal polynomials, Mathieu, spheroidal, Coulomb and parabolic cylinder functions, Jacobi theta functions, spherical harmonics with Wigner symbols, polylogarithms, and several functions that SciPy does not have (Painlevé transcendents, Schur and Hall polynomials, L-functions, Tutte polynomials). All of it is pure Rust.

**Accuracy, measured for 0.6.8:** of 2,948 calls compared with SciPy and mpmath, 2,407 agree to 1e-6 or better, about 120 follow another convention (`betainc` is not regularized, `kolmogorov` is the distribution function), and about 420 are wrong or fail. Some of these are for ordinary arguments: the Kelvin functions, `pbdv`, `pbvv`, `pbwa`, `mathieu_a`, `mathieu_b`, `wright_bessel`, `aip`, `bip`; and `iv`, `ai`, `bi`, `hyp1f1`, `hyperu`, `struve` and the spherical Bessel functions for large arguments. The full list is under "Known issues" of version 0.6.8 in the CHANGELOG. The gamma, beta and error functions, `jv`, the elliptic, exponential and logarithmic integrals, `ellipj`, `ndtr`, `chdtr` and `stdtr` agree.

**0.6.8:** exponential and elliptic integrals, `ellipj`, `gegenbauer`, `jacobi`, `legendre_assoc`, Chebyshev polynomials of the second kind, `wright_omega` and `kolmogorov` were wrong for ordinary arguments and are repaired. Known issue: about 420 of 2,948 compared calls are wrong or fail, among them the Kelvin, parabolic cylinder and Mathieu functions. See CHANGELOG.md `[0.6.8]`.

**0.6.6:** the real-argument Bessel family (`j0`, `j1`, `jn`, `jv`, `y0`, `y1`, `yn` and the `*e` variants), the error-function family (`erf`/`erfc` were the Abramowitz-Stegun 7.1.26 approximation), the zeta family (including exact `zeta` at the negative odd integers -1 ... -29), the real gamma family (`src/gamma/real_kernels.rs`) and the incomplete-gamma family (`gammainc`/`gammaincc`, `chdtr`/`chdtrc`/`gdtr`/`gdtrc`, which returned `inf`/NaN from shape ~139 / 300 degrees of freedom) are rebuilt as double-precision kernels on the shared `scirs2_core::numeric::{erf, gammainc}`. `gammaln`/`loggamma` return log|Gamma(x)| for negative non-integer x. `statrs` moved to dev-dependencies and `libm` was added. See CHANGELOG.md `[0.6.6]`.

## Features (v0.6.8)

### Classical Special Functions

#### Gamma and Related
- Gamma function `Γ(z)`, log-gamma `ln Γ(z)`
- Digamma `ψ(z)`, trigamma `ψ'(z)`, polygamma `ψ^(n)(z)`
- Beta function `B(a,b)`, log-beta
- Incomplete gamma: lower `γ(a,x)` and upper `Γ(a,x)`
- Regularized incomplete gamma `P(a,x)`, `Q(a,x)`
- Incomplete beta `I_x(a,b)` and its inverse
- Factorial `n!`, log-factorial, binomial coefficient `C(n,k)`
- Pochhammer symbol (rising factorial)

#### Error Functions
- Error function `erf(x)`, complementary `erfc(x)`
- Scaled complementary `erfcx(x)` (stable for large x)
- Imaginary error function `erfi(x)`
- Dawson integral `F(x)`
- Inverse error function `erfinv(x)`, inverse complementary `erfcinv(x)`

#### Bessel Functions
- First kind `J_n(x)`: orders 0, 1, n (integer and real)
- Second kind `Y_n(x)`: orders 0, 1, n
- Modified first kind `I_n(x)`: exponentially scaled variant
- Modified second kind `K_n(x)`: exponentially scaled variant
- Spherical Bessel: `j_n(x)`, `y_n(x)`
- Hankel functions `H_n^(1)(x)`, `H_n^(2)(x)` (complex)
- Bessel function zeros

#### Elliptic Integrals and Functions
- Complete integrals `ellipk(m)`, `ellipe(m)`, `ellipkm1(m)`, `elliptic_pi`, and incomplete ones `ellipkinc(phi, m)`, `ellipeinc(phi, m)`; the parameter is `m = k^2`, as in SciPy
- Jacobi elliptic functions `sn`, `cn`, `dn` (`ellipj`)
- Carlson symmetric forms `R_F`, `R_D`, `R_G`, `R_J`, `R_C`
- Weierstrass `p`, `p'`, `zeta`, `sigma` (`elliptic::weierstrass_p` and others)

#### Orthogonal Polynomials
- Legendre: `P_n(x)`, associated `P_n^m(x)`
- Chebyshev first kind `T_n(x)` and second kind `U_n(x)`
- Hermite: physicist's `H_n(x)` and probabilist's `He_n(x)`
- Laguerre: `L_n(x)` and associated `L_n^alpha(x)`
- Gegenbauer (ultraspherical): `C_n^lambda(x)`
- Jacobi: `P_n^(alpha,beta)(x)`

#### Airy Functions
- `Ai(x)`, `Bi(x)` and their derivatives `Ai'(x)`, `Bi'(x)`
- Exponentially scaled variants for large |x|, zeros, integrals (`itairy`)

#### Hypergeometric Functions
- Confluent hypergeometric limit `_0F_1(b; z)`
- Kummer's confluent `_1F_1(a; b; z)` and Tricomi's `U(a,b,z)`
- Gauss hypergeometric `_2F_1(a,b; c; z)`: analytic continuation for |z| >= 1
- Regularized variants and the Whittaker functions `M` and `W` (`hypergeometric_enhanced`)

#### Zeta and Related
- Riemann zeta `ζ(s)`, Hurwitz zeta `ζ(s,a)`, Dirichlet eta `η(s)`
- Lerch transcendent `Φ(z,s,a)`
- Lambert W function: real branches W_0 and W_{-1}

#### Other Classical Functions
- Struve functions `H_v(x)` and `L_v(x)`, Anger and Weber functions, Lommel functions
- Kelvin functions: `ber`, `bei`, `ker`, `kei` and derivatives
- Fresnel integrals `S(x)` and `C(x)`
- Parabolic cylinder functions: `D_v(x)` and `V_v(x)` (`pbdv`, `pbvv`), `W(a,x)` (`pbwa`), with derivatives
- Spheroidal wave functions: prolate and oblate, angular and radial
- Wright functions: Wright Omega `omega(z)`, Wright Bessel generalizations
- Coulomb wave functions: regular `F_l(eta,rho)`, irregular `G_l(eta,rho)`, `H_l^+/-`
- Logarithmic integral `li(x)`, sine, cosine and hyperbolic integrals
- Exponential integrals `Ei(x)`, `E_n(x)`, `E_1(x)`

### Advanced Special Functions

#### Mathieu Functions
- Characteristic values of even functions `a_r(q)` and odd functions `b_r(q)`
- Even (cosine-elliptic) functions `ce_r(q, x)` with Fourier coefficients
- Odd (sine-elliptic) functions `se_r(q, x)` with Fourier coefficients
- Modified Mathieu functions of the first kind

#### Spherical Harmonics and Angular Momentum
- Real and complex spherical harmonics, regular and irregular solid harmonics
- Wigner 3-j and 6-j symbols, Clebsch-Gordan coefficients (`clebsch_gordan`), also for SU(3) and SO(5) (`clebsch_gordan_lie`)

#### Jacobi Theta Functions
- `theta_1(z, q)`, `theta_2(z, q)`, `theta_3(z, q)`, `theta_4(z, q)`
- Derivatives with respect to `z`, conversion between nome and modulus

#### Polylogarithm
- `Li_s(z)` for real `s` and complex `z`, dilogarithm, Nielsen's polylogarithm, Lerch's `Phi(z, s, a)`
- Clausen function, Debye functions `D_1` to `D_5`

#### Modular Forms and L-Functions
- Eisenstein series `E_2`, `E_4`, `E_6`, Dedekind `eta`, Klein's `j`, modular `lambda`, Ramanujan `tau(n)` (`elliptic_modular`)
- Dirichlet L-functions, L-functions of Hecke eigenforms and elliptic curves, Dedekind and Selberg zeta functions

#### Combinatorics and Symmetric Functions
- Factorials, binomial and multinomial coefficients, permutations, Bell, Bernoulli, Euler and Stirling numbers of both kinds
- Partitions, Schur polynomials, Littlewood-Richardson coefficients, Hall polynomials
- Chromatic and Tutte polynomials of small graphs

#### Differential Equations of Mathematical Physics
- Painlevé equations, Hill's equation, Lamé and ellipsoidal functions, Nield-Kuznetsov functions

#### Information Theory and Statistics
- `entr`, `rel_entr`, `kl_div`, entropy, binary entropy, cross-entropy, Huber and pseudo-Huber loss
- Distribution functions and their inverses under SciPy's names (`ndtr`, `bdtr`, `stdtr`, `fdtr` and others)
- Logistic function, softmax, logsumexp (numerically stable), sinc

## Quick Start

Add to your `Cargo.toml`:

```toml
[dependencies]
scirs2-special = "0.6.8"
```

With parallel processing:

```toml
[dependencies]
scirs2-special = { version = "0.6.8", features = ["parallel"] }
```

### Classical functions

```rust
use scirs2_special::{ellipk, erf, gamma, j0, legendre};

// Gamma(5) = 4! = 24
assert!((gamma(5.0_f64) - 24.0).abs() < 1e-10);

println!("J_0(2) = {}", j0(2.0_f64)); // 0.22389...
println!("erf(1) = {}", erf(1.0_f64)); // 0.84270...

// Complete elliptic integral K(m = 0.5)
println!("K(0.5) = {}", ellipk(0.5_f64)); // 1.85407...

// Legendre polynomial P_3(0.5) = -0.4375
println!("P_3(0.5) = {}", legendre(3, 0.5_f64));
```

### Mathieu functions

```rust
use scirs2_special::{mathieu_a, mathieu_cem};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    // Characteristic value a_0(q = 1)
    println!("a_0(1) = {}", mathieu_a(0, 1.0_f64)?); // -0.45513...

    // Even Mathieu function ce_0(x = 0.5 radians, q = 1) and its derivative
    let (value, derivative) = mathieu_cem(0, 1.0_f64, 0.5)?;
    println!("ce_0 = {value}, derivative {derivative}");
    Ok(())
}
```

### Wigner symbols and theta functions

```rust
use scirs2_special::clebsch_gordan::wigner_3j;
use scirs2_special::theta_functions::theta3;

println!("{}", wigner_3j(1.0, -1.0, 1.0, 0.0, 2.0, 1.0)); // (j1, m1, j2, m2, j3, m3): -0.31622...

// theta_3(z = 0, q = 0.5)
println!("{}", theta3(0.0, 0.5)); // 2.12893...
```

### Polylogarithm

```rust
use scirs2_core::numeric::Complex64;
use scirs2_special::polylogarithm::dilogarithm;

// Li_2(0.5) = pi^2/12 - (ln 0.5)^2 / 2
println!("Li_2(0.5) = {:?}", dilogarithm(Complex64::new(0.5, 0.0))); // 0.58224...
```

## API Overview

| Module | Description |
|--------|-------------|
| `gamma`, `incomplete_gamma` | Gamma, log-gamma, digamma, polygamma, beta, incomplete variants and inverses |
| `erf` | Error, complementary error, scaled, imaginary, Dawson, inverses |
| `bessel`, `bessel_zeros`, `spherical_bessel_extended` | J, Y, I, K, Hankel, spherical and Riccati-Bessel functions; zeros |
| `elliptic`, `elliptic_ext`, `carlson`, `legendre_elliptic` | Integrals, Jacobi and Weierstrass functions, Carlson forms |
| `orthogonal` | Legendre, Chebyshev, Hermite, Laguerre, Gegenbauer, Jacobi |
| `airy`, `nield_kuznetsov` | Ai, Bi, derivatives, zeros, related integrals |
| `hypergeometric`, `hypergeometric_enhanced` | 0F1, 1F1, 2F1, U, Whittaker |
| `mathieu`, `mathieu_hill`, `hill` | Characteristic values, even and odd functions, stability |
| `spheroidal`, `parabolic`, `coulomb`, `kelvin`, `struve`, `anger_weber` | Functions of mathematical physics |
| `spherical_harmonics`, `clebsch_gordan`, `clebsch_gordan_lie` | Spherical and solid harmonics; Wigner 3j and 6j; Clebsch-Gordan |
| `theta_functions`, `elliptic_modular` | Jacobi theta functions, modular forms |
| `polylogarithm`, `clausen`, `debye`, `lambert` | Polylogarithms, Clausen, Debye, Lambert W |
| `zeta`, `zeta_ext`, `dedekind_zeta`, `selberg_zeta`, `l_functions`, `hecke_l`, `elliptic_l` | Zeta and L-functions |
| `combinatorial`, `schur`, `hall_polynomials`, `chromatic`, `tutte` | Combinatorial numbers and polynomials |
| `information_theory`, `statistical`, `distributions` | Entropies, softmax, distribution functions |
| `painleve`, `lame` | Painlevé and Lamé equations |
| `wright`, `wright_bessel` | Wright Omega and Wright's generalized Bessel function |

## Feature Flags

| Feature | Description |
|---------|-------------|
| `default` | All core and advanced special functions, plus `python-interop` |
| `parallel` | Rayon-based parallel array evaluation |
| `simd` | SIMD-accelerated batch computation via scirs2-core |
| `gpu` | GPU dispatch through the `scirs2-core` GPU abstraction |
| `wgpu` | Pure-Rust `wgpu` compute kernels for special functions |
| `cuda` | Direct oxicuda (COOLJAPAN Pure Rust CUDA) backend, NVIDIA-only, runtime-probed |
| `cuda_kernels` | Legacy PTX-source CUDA/ROCm kernel dispatch (off by default; requires C toolchain) |
| `high-precision` / `arbitrary_precision` | Arbitrary-precision gamma/erf/Bessel/etc. via `oxinum-float` (pure Rust, no MPFR/GMP) |
| `plotting` | Chart rendering via `plotters` |
| `pdf` | PDF export support via `printpdf` (default: off) |

### Dependency and security hygiene

- `printpdf` (used by the optional `pdf` feature) is pinned to `0.11.1`, fixing two CVEs present in `0.9.1` (a stack-overflow bug and an unmaintained-crate advisory in a transitive dependency). The upgrade required no source changes — the low-level PDF API this crate uses (`printpdf::Op` codes for lines/text) was stable across the version jump.
- Arbitrary-precision support (`high-precision`/`arbitrary_precision`) is implemented entirely on `oxinum-float` (dashu-based), not `rug`/MPFR — no C/Fortran dependency is pulled in even at maximum precision, consistent with the workspace's Pure Rust policy.

## Testing

1,313 tests passing (default features) / 1,462 tests passing (`cargo test -p scirs2-special --all-features`), plus 362 documentation examples (2026-12-28). 0 `todo!()`/`unimplemented!()` markers in `src/`.

## Documentation

Full API documentation is available at [docs.rs/scirs2-special](https://docs.rs/scirs2-special).

## License

Licensed under the Apache License 2.0. See [LICENSE](../LICENSE) for details.
