//! Circular distributions module
//!
//! This module provides implementations of probability distributions on the circle,
//! such as the von Mises, wrapped Cauchy, and wrapped normal distributions.
//!
//! Circular distributions are probability distributions on the circle - specialized
//! continuous distributions for periodic phenomena like angles, directions, and
//! cyclic processes.

pub mod von_mises;
pub mod wrapped_cauchy;

pub use von_mises::*;
pub use wrapped_cauchy::*;

/// The angle equivalent to `x` in `[-π, π]`
fn wrap_to_pi(x: f64) -> f64 {
    use std::f64::consts::PI;
    if x.abs() <= PI {
        return x;
    }
    let wrapped = x - 2.0 * PI * (x / (2.0 * PI)).round();
    wrapped.clamp(-PI, PI)
}
