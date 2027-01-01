//! Gamma function and related implementations
//!
//! This module provides enhanced implementations of the gamma function, beta function,
//! and related special functions with better handling of edge cases and numerical stability.
//!
//! ## Mathematical Theory
//!
//! ### The Gamma Function
//!
//! The gamma function Γ(z) is one of the most important special functions in mathematics,
//! extending the factorial function to complex numbers. It is defined by the integral:
//!
//! **Definition (Euler's Integral of the Second Kind)**:
//! ```text
//! Γ(z) = ∫₀^∞ t^(z-1) e^(-t) dt,    Re(z) > 0
//! ```
//!
//! **Fundamental Properties**:
//!
//! 1. **Functional Equation**: Γ(z+1) = z·Γ(z)
//!    - **Proof**: Integration by parts on the defining integral
//!    - **Consequence**: For positive integers n, Γ(n) = (n-1)!
//!
//! 2. **Reflection Formula** (Euler): Γ(z)Γ(1-z) = π/sin(πz)
//!    - **Proof**: Contour integration using the residue theorem
//!    - **Application**: Extends Γ(z) to the entire complex plane except negative integers
//!
//! 3. **Multiplication Formula** (Legendre):
//!    ```text
//!    Γ(z)Γ(z+1/n)...Γ(z+(n-1)/n) = (2π)^((n-1)/2) n^(1/2-nz) Γ(nz)
//!    ```
//!
//! ### Alternative Representations
//!
//! **Weierstrass Product Formula**:
//! ```text
//! 1/Γ(z) = z e^(γz) ∏_{n=1}^∞ [(1 + z/n) e^(-z/n)]
//! ```
//! where γ is the Euler-Mascheroni constant.
//!
//! **Euler's Infinite Product**:
//! ```text
//! Γ(z) = lim_{n→∞} n^z n! / [z(z+1)(z+2)...(z+n)]
//! ```
//!
//! ### Asymptotic Behavior
//!
//! **Stirling's Formula** (for large |z|, |arg(z)| < π):
//! ```text
//! Γ(z) ~ √(2π/z) (z/e)^z [1 + 1/(12z) + 1/(288z²) - 139/(51840z³) + ...]
//! ```
//!
//! The error in truncating after the k-th term is bounded by the (k+1)-th term
//! when |arg(z)| ≤ π - δ for any δ > 0.
//!
//! ### Computational Methods
//!
//! Every real function of this module (Γ, ln|Γ|, 1/Γ, sign Γ, ψ, B, ln B and
//! the enhanced/safe variants) evaluates through the double-precision kernels
//! of the private `real_kernels` module — one algorithm per function — and
//! rounds the result to the caller's float type:
//!
//! 1. **Γ(x)**: Lanczos approximation (g ≈ 6.0247, 13 terms) with compensated
//!    shift, overflow-safe power and exactly reduced reflection
//! 2. **ln|Γ(x)|**: minimax pieces around the zeros at 1 and 2, Stirling's
//!    series for large x, exactly reduced reflection
//! 3. **ψ(x)**: Taylor series about the positive root, recurrence, asymptotic
//!    series, exactly reduced cotangent reflection
//! 4. **B(a, b)**: Γ quotients for small arguments, otherwise Stirling's form
//!    with the exponent assembled in double-double arithmetic; negative
//!    non-integer arguments by reflection onto positive arguments, SciPy's
//!    conventions at the poles
//!
//! The accuracy is verified against mpmath in `tests/gamma_reference.rs`.

pub mod beta;
pub mod complex;
pub mod constants;
pub mod core;
pub mod digamma;
pub mod enhanced;
pub(crate) mod incomplete_beta;
pub(crate) mod real_kernels;
pub mod utils;

// Re-export all public functions for backward compatibility
pub use beta::{beta, beta_safe, betainc, betainc_regularized, betaincinv};
pub use complex::{beta_complex, digamma_complex, gamma_complex, loggamma_complex};
pub use core::{gamma, gamma_safe, gammaln, loggamma};
pub use digamma::{digamma, digamma_safe};
pub use utils::polygamma;

// Also re-export betaln which is defined in core
pub use core::betaln;

// Re-export enhanced gamma functions
pub use enhanced::{
    gamma_enhanced, gamma_ratio, gammaln_enhanced, lgamma_with_sign, pochhammer_enhanced, rgamma,
};
