// IIR (Infinite Impulse Response) filter design functions
//
// This module provides comprehensive IIR filter design capabilities including
// classic analog filter prototypes (Butterworth, Chebyshev, Elliptic, Bessel)
// and specialized IIR design methods. All filters use the bilinear transform
// for analog-to-digital conversion.
//
// Split by filter family (each family's lowpass/highpass design and its
// bandpass/bandstop companion are kept together in the same submodule) to
// stay under the workspace's per-file line-count policy:
// - `butterworth`: Butterworth filter design.
// - `chebyshev`: Chebyshev Type I and Type II filter design.
// - `elliptic`: Elliptic (Cauer) filter design, including the genuine
//   Jacobi-elliptic-function-based analog prototype.
// - `bessel`: Bessel (maximally-flat-group-delay) filter design.

use crate::error::{SignalError, SignalResult};
use crate::filter::common::FilterCoefficients;
#[allow(unused_imports)]
use crate::lti::design::tf as design_tf;
use crate::lti::TransferFunction;
use scirs2_core::numeric::Complex64;

#[allow(unused_imports)]
// Helper enum for handling either single values or slices
#[derive(Debug, Clone)]
pub enum Either<A, B> {
    Left(A),
    Right(B),
}

pub mod bessel;
pub mod butterworth;
pub mod chebyshev;
pub(crate) mod design;
pub mod elliptic;

pub use bessel::{bessel, bessel_bandpass_bandstop};
pub use butterworth::{butter, butter_bandpass_bandstop};
pub use chebyshev::{cheby1, cheby1_bandpass_bandstop, cheby2, cheby2_bandpass_bandstop};
pub use elliptic::{ellip, ellip_bandpass_bandstop};

#[allow(dead_code)]
fn tf(num: Vec<f64>, den: Vec<f64>) -> TransferFunction {
    TransferFunction::new(num, den, None).expect("Operation failed")
}
