//! Higher-order DCT and DST implementations (Types V-VIII)
//!
//! The transforms with an odd period of S. A. Martucci, "Symmetric convolution
//! and the discrete sine and cosine transforms", IEEE Trans. Signal Process. 42
//! (1994) 1038-1051, as orthogonal matrices: the inverse is the transpose.
//! Types V and VIII are their own inverses, and VI and VII those of each other.
//! All sums are computed directly, in a time that grows with the square of the
//! length.

use crate::error::{FFTError, FFTResult};
use scirs2_core::ndarray::{Array1, ArrayBase, Data, Dimension, Ix1};
use std::f64::consts::{FRAC_1_SQRT_2, PI};

/// A row or column that has the factor `1/sqrt(2)`
#[derive(Clone, Copy, PartialEq)]
enum Halved {
    None,
    First,
    Last,
}

impl Halved {
    fn factor(self, i: usize, n: usize) -> f64 {
        match self {
            Halved::First if i == 0 => FRAC_1_SQRT_2,
            Halved::Last if i + 1 == n => FRAC_1_SQRT_2,
            _ => 1.0,
        }
    }
}

/// The matrix with the elements `f(2π (k + row/2) (j + column/2) / period)`,
/// where `period` is `2n - 1` if a row or a column is halved and `2n + 1`
/// otherwise.
struct Kernel {
    function: fn(f64) -> f64,
    row: usize,
    column: usize,
    halved_row: Halved,
    halved_column: Halved,
}

impl Kernel {
    fn apply<'a>(&self, x: impl ExactSizeIterator<Item = &'a f64>) -> FFTResult<Array1<f64>> {
        let n = x.len();
        if n == 0 {
            return Err(FFTError::ValueError("empty array".to_string()));
        }
        let even_ends = self.halved_row != Halved::None;
        let period = if even_ends { 2 * n - 1 } else { 2 * n + 1 };
        let scale = 2.0 / (period as f64).sqrt();
        let x: Vec<f64> = x
            .enumerate()
            .map(|(j, v)| v * self.halved_column.factor(j, n) * scale)
            .collect();
        // All angles are multiples of π / (2 period).
        let values: Vec<f64> = (0..4 * period)
            .map(|i| (self.function)(PI * i as f64 / (2 * period) as f64))
            .collect();
        Ok(Array1::from_shape_fn(n, |k| {
            let row = (2 * k + self.row) % (4 * period);
            let sum: f64 = x
                .iter()
                .enumerate()
                .map(|(j, v)| v * values[row * (2 * j + self.column) % (4 * period)])
                .sum();
            sum * self.halved_row.factor(k, n)
        }))
    }
}

const DCT_V: Kernel = Kernel {
    function: f64::cos,
    row: 0,
    column: 0,
    halved_row: Halved::First,
    halved_column: Halved::First,
};

/// Discrete cosine transform of type V
///
/// The elements of the matrix are `2/sqrt(2n-1) cos(2π k j / (2n-1))`.
///
/// The first row and the first column have the additional factor `1/sqrt(2)`.
pub fn dct_v<S, D>(x: &ArrayBase<S, D>) -> FFTResult<Array1<f64>>
where
    S: Data<Elem = f64>,
    D: Dimension,
{
    DCT_V.apply(x.iter())
}

/// Inverse of [`dct_v`]
pub fn idct_v<S>(x: &ArrayBase<S, Ix1>) -> FFTResult<Array1<f64>>
where
    S: Data<Elem = f64>,
{
    DCT_V.apply(x.iter())
}

const DCT_VI: Kernel = Kernel {
    function: f64::cos,
    row: 0,
    column: 1,
    halved_row: Halved::First,
    halved_column: Halved::Last,
};

/// Discrete cosine transform of type VI
///
/// The elements of the matrix are `2/sqrt(2n-1) cos(2π k (j+1/2) / (2n-1))`.
///
/// The first row and the last column have the additional factor `1/sqrt(2)`.
pub fn dct_vi<S, D>(x: &ArrayBase<S, D>) -> FFTResult<Array1<f64>>
where
    S: Data<Elem = f64>,
    D: Dimension,
{
    DCT_VI.apply(x.iter())
}

/// Inverse of [`dct_vi`]
pub fn idct_vi<S>(x: &ArrayBase<S, Ix1>) -> FFTResult<Array1<f64>>
where
    S: Data<Elem = f64>,
{
    DCT_VII.apply(x.iter())
}

const DCT_VII: Kernel = Kernel {
    function: f64::cos,
    row: 1,
    column: 0,
    halved_row: Halved::Last,
    halved_column: Halved::First,
};

/// Discrete cosine transform of type VII
///
/// The elements of the matrix are `2/sqrt(2n-1) cos(2π (k+1/2) j / (2n-1))`.
///
/// The last row and the first column have the additional factor `1/sqrt(2)`.
pub fn dct_vii<S, D>(x: &ArrayBase<S, D>) -> FFTResult<Array1<f64>>
where
    S: Data<Elem = f64>,
    D: Dimension,
{
    DCT_VII.apply(x.iter())
}

/// Inverse of [`dct_vii`]
pub fn idct_vii<S>(x: &ArrayBase<S, Ix1>) -> FFTResult<Array1<f64>>
where
    S: Data<Elem = f64>,
{
    DCT_VI.apply(x.iter())
}

const DCT_VIII: Kernel = Kernel {
    function: f64::cos,
    row: 1,
    column: 1,
    halved_row: Halved::None,
    halved_column: Halved::None,
};

/// Discrete cosine transform of type VIII
///
/// The elements of the matrix are `2/sqrt(2n+1) cos(2π (k+1/2) (j+1/2) / (2n+1))`.
pub fn dct_viii<S, D>(x: &ArrayBase<S, D>) -> FFTResult<Array1<f64>>
where
    S: Data<Elem = f64>,
    D: Dimension,
{
    DCT_VIII.apply(x.iter())
}

/// Inverse of [`dct_viii`]
pub fn idct_viii<S>(x: &ArrayBase<S, Ix1>) -> FFTResult<Array1<f64>>
where
    S: Data<Elem = f64>,
{
    DCT_VIII.apply(x.iter())
}

const DST_V: Kernel = Kernel {
    function: f64::sin,
    row: 2,
    column: 2,
    halved_row: Halved::None,
    halved_column: Halved::None,
};

/// Discrete sine transform of type V
///
/// The elements of the matrix are `2/sqrt(2n+1) sin(2π (k+1) (j+1) / (2n+1))`.
pub fn dst_v<S, D>(x: &ArrayBase<S, D>) -> FFTResult<Array1<f64>>
where
    S: Data<Elem = f64>,
    D: Dimension,
{
    DST_V.apply(x.iter())
}

/// Inverse of [`dst_v`]
pub fn idst_v<S>(x: &ArrayBase<S, Ix1>) -> FFTResult<Array1<f64>>
where
    S: Data<Elem = f64>,
{
    DST_V.apply(x.iter())
}

const DST_VI: Kernel = Kernel {
    function: f64::sin,
    row: 2,
    column: 1,
    halved_row: Halved::None,
    halved_column: Halved::None,
};

/// Discrete sine transform of type VI
///
/// The elements of the matrix are `2/sqrt(2n+1) sin(2π (k+1) (j+1/2) / (2n+1))`.
pub fn dst_vi<S, D>(x: &ArrayBase<S, D>) -> FFTResult<Array1<f64>>
where
    S: Data<Elem = f64>,
    D: Dimension,
{
    DST_VI.apply(x.iter())
}

/// Inverse of [`dst_vi`]
pub fn idst_vi<S>(x: &ArrayBase<S, Ix1>) -> FFTResult<Array1<f64>>
where
    S: Data<Elem = f64>,
{
    DST_VII.apply(x.iter())
}

const DST_VII: Kernel = Kernel {
    function: f64::sin,
    row: 1,
    column: 2,
    halved_row: Halved::None,
    halved_column: Halved::None,
};

/// Discrete sine transform of type VII
///
/// The elements of the matrix are `2/sqrt(2n+1) sin(2π (k+1/2) (j+1) / (2n+1))`.
pub fn dst_vii<S, D>(x: &ArrayBase<S, D>) -> FFTResult<Array1<f64>>
where
    S: Data<Elem = f64>,
    D: Dimension,
{
    DST_VII.apply(x.iter())
}

/// Inverse of [`dst_vii`]
pub fn idst_vii<S>(x: &ArrayBase<S, Ix1>) -> FFTResult<Array1<f64>>
where
    S: Data<Elem = f64>,
{
    DST_VI.apply(x.iter())
}

const DST_VIII: Kernel = Kernel {
    function: f64::sin,
    row: 1,
    column: 1,
    halved_row: Halved::Last,
    halved_column: Halved::Last,
};

/// Discrete sine transform of type VIII
///
/// The elements of the matrix are `2/sqrt(2n-1) sin(2π (k+1/2) (j+1/2) / (2n-1))`.
///
/// The last row and the last column have the additional factor `1/sqrt(2)`.
pub fn dst_viii<S, D>(x: &ArrayBase<S, D>) -> FFTResult<Array1<f64>>
where
    S: Data<Elem = f64>,
    D: Dimension,
{
    DST_VIII.apply(x.iter())
}

/// Inverse of [`dst_viii`]
pub fn idst_viii<S>(x: &ArrayBase<S, Ix1>) -> FFTResult<Array1<f64>>
where
    S: Data<Elem = f64>,
{
    DST_VIII.apply(x.iter())
}

#[cfg(test)]
mod tests {
    use super::*;
    use scirs2_core::ndarray::array;

    type Transform = fn(&Array1<f64>) -> FFTResult<Array1<f64>>;

    const ALL: [(&str, Transform, Transform); 8] = [
        ("dct_v", dct_v, idct_v),
        ("dct_vi", dct_vi, idct_vi),
        ("dct_vii", dct_vii, idct_vii),
        ("dct_viii", dct_viii, idct_viii),
        ("dst_v", dst_v, idst_v),
        ("dst_vi", dst_vi, idst_vi),
        ("dst_vii", dst_vii, idst_vii),
        ("dst_viii", dst_viii, idst_viii),
    ];

    #[test]
    fn inverses_and_energy() {
        for n in [1, 2, 3, 5, 8, 31, 64] {
            let x = Array1::from_shape_fn(n, |i| ((i * i) as f64 * 0.7).sin() + 0.3);
            for (name, forward, inverse) in ALL {
                let y = forward(&x).expect(name);
                assert!(
                    (y.dot(&y) - x.dot(&x)).abs() < 1e-12 * n as f64,
                    "{name} {n}"
                );
                for z in [inverse(&y), inverse(&x).and_then(|v| forward(&v))] {
                    for (f, e) in z.expect(name).iter().zip(&x) {
                        assert!((f - e).abs() < 1e-13 * n as f64, "{name} {n}: {f} {e}");
                    }
                }
            }
        }
    }

    /// Values of the definitions, computed with mpmath
    #[test]
    fn values_for_four() {
        let x = array![1.0, 2.0, 3.0, 4.0];
        let exact: [[f64; 4]; 8] = [
            [
                5.188666827432865,
                -1.7517533706840756,
                0.04015306864213283,
                -0.08651250356655527,
            ],
            [
                4.718992794986001,
                -2.5345434247621834,
                0.7426369854359739,
                -0.8693025576446625,
            ],
            [
                3.9834414038502186,
                -3.057518781245931,
                1.8115382478979414,
                -1.225602978465319,
            ],
            [
                4.008867975295585,
                -3.464101615137754,
                1.215938256126326,
                -0.6711718959684921,
            ],
            [
                4.385706600244631,
                -2.3335857402906184,
                1.7320508075688785,
                -1.5231399178286171,
            ],
            [
                5.066429765784885,
                -1.7269686831802815,
                1.1547005383792515,
                -0.12464053253314884,
            ],
            [
                5.44326839073393,
                -0.5773502691896246,
                0.1825611291691403,
                -0.06455483885815486,
            ],
            [
                5.292133268043436,
                -0.8092690983271509,
                1.0687963855460512,
                -0.44281292438721115,
            ],
        ];

        for ((name, forward, _), exact) in ALL.into_iter().zip(exact) {
            for (f, e) in forward(&x).expect(name).iter().zip(exact) {
                assert!((f - e).abs() < 1e-14, "{name}: {f} instead of {e}");
            }
        }
    }

    #[test]
    fn empty_input_is_an_error() {
        let x = Array1::<f64>::zeros(0);
        for (_, forward, inverse) in ALL {
            assert!(forward(&x).is_err() && inverse(&x).is_err());
        }
    }
}
