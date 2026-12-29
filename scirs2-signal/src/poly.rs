//! Roots of polynomials and polynomials from roots, for all modules of the crate

use crate::error::{SignalError, SignalResult};
use scirs2_core::numeric::matrix_functions::{
    polynomial_roots, polynomial_roots_complex, MatrixFunctionError,
};
use scirs2_core::numeric::Complex64;

fn error(e: MatrixFunctionError) -> SignalError {
    SignalError::ComputationError(format!("Roots of a polynomial: {e}"))
}

/// All roots of `c[0] x^n + ... + c[n]`; zeros at the beginning are ignored
pub(crate) fn roots(coefficients: &[f64]) -> SignalResult<Vec<Complex64>> {
    polynomial_roots(coefficients).map_err(error)
}

/// All roots of a polynomial with complex coefficients, the highest power first
pub(crate) fn roots_complex(coefficients: &[Complex64]) -> SignalResult<Vec<Complex64>> {
    polynomial_roots_complex(coefficients).map_err(error)
}

/// Coefficients of `(x - r[0]) (x - r[1]) ...`, the highest power first; complex roots must come
/// with their conjugates
///
/// The factors are multiplied in Leja order, each root as far as possible from the ones before it.
/// In the order of the angle the partial products of many roots near the unit circle become large,
/// and all digits of the result can be lost (D. Calvetti and L. Reichel, *BIT* 43 (2003)).
pub(crate) fn from_roots(roots: &[Complex64]) -> Vec<f64> {
    let mut rest: Vec<(Complex64, f64)> = roots.iter().map(|z| (*z, z.norm().ln())).collect();
    let mut coefficients = vec![Complex64::new(1.0, 0.0)];
    while let Some(next) = (0..rest.len()).max_by(|a, b| rest[*a].1.total_cmp(&rest[*b].1)) {
        let (root, _) = rest.swap_remove(next);
        if coefficients.len() == 1 {
            rest.iter_mut().for_each(|(_, distance)| *distance = 0.0);
        }
        for (z, distance) in &mut rest {
            *distance += (*z - root).norm().ln();
        }
        coefficients.push(Complex64::new(0.0, 0.0));
        for i in (1..coefficients.len()).rev() {
            let previous = coefficients[i - 1];
            coefficients[i] -= root * previous;
        }
    }
    coefficients.iter().map(|c| c.re).collect()
}
