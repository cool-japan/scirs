//! Digital nets and sequences in base 2: the Sobol' and the Niederreiter sequence
//!
//! This is the one implementation of these sequences in the SciRS2 crates. A
//! point with the index `n` is computed from the binary digits of `n` and one
//! generating matrix per coordinate; [`DigitalNet::point`] gives the points in
//! the natural order and [`DigitalNet::gray_point`] in the order of the Gray
//! code, which visits the same `2^m` points first for every `m`.
//!
//! Randomisation is by a random linear scramble (Matoušek), a random digital
//! shift, or both. Each of them keeps the net property: every elementary
//! interval that holds the right number of points before holds it afterwards.
//!
//! # Example
//!
//! ```rust
//! use scirs2_core::random::digital_net::DigitalNet;
//!
//! let net = DigitalNet::sobol(2)?;
//! // The first four points hit each quarter of the unit square once.
//! let mut hit = [false; 4];
//! for n in 0..4 {
//!     let p = net.point(n);
//!     hit[(p[0] * 2.0) as usize + 2 * (p[1] * 2.0) as usize] = true;
//! }
//! assert_eq!(hit, [true; 4]);
//! # Ok::<(), scirs2_core::random::QmcError>(())
//! ```

use super::digital_net_table::SEARCHED;
use super::qmc::QmcError;
use rand::{Rng, RngExt};

/// Number of binary digits of a coordinate, and of index digits that are used.
pub const DIGITS: usize = 32;

/// Largest dimension of the Sobol' sequence.
pub const MAX_SOBOL_DIMENSION: usize = 21_201;

/// Largest dimension of the Niederreiter sequence.
pub const MAX_NIEDERREITER_DIMENSION: usize = 1_000;

/// Generating matrices of a digital sequence in base 2, one per coordinate
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DigitalNet {
    /// `columns[d][k]`: the digits that digit `k` of the index contributes to
    /// coordinate `d`; the highest bit is the first digit after the point.
    columns: Vec<[u32; DIGITS]>,
    shift: Vec<u32>,
}

impl DigitalNet {
    /// Sobol' sequence
    ///
    /// Dimensions up to 128 use direction numbers that were found by a search
    /// for good plane projections. Beyond that the sequence is still a Sobol'
    /// sequence (each coordinate has its own primitive polynomial), with
    /// initial numbers from a fixed pseudorandom generator, so that its plane
    /// projections are those of an average choice.
    ///
    /// # Errors
    ///
    /// [`QmcError::InvalidDimension`] if `dimension` is zero or larger than
    /// [`MAX_SOBOL_DIMENSION`].
    pub fn sobol(dimension: usize) -> Result<Self, QmcError> {
        check_dimension(dimension, MAX_SOBOL_DIMENSION)?;
        let mut columns = Vec::with_capacity(dimension);
        columns.push(identity());
        for &(polynomial, initial) in SEARCHED.iter().take(dimension - 1) {
            columns.push(sobol_columns(polynomial, initial));
        }
        if columns.len() < dimension {
            let mut candidate = SEARCHED[SEARCHED.len() - 1].0;
            let mut state = 0x5363_6952_5332_u64;
            while columns.len() < dimension {
                candidate += 2;
                let degree = candidate.ilog2();
                if !is_primitive(candidate, degree) {
                    continue;
                }
                let initial: Vec<u32> = (0..degree)
                    .map(|k| ((split_mix(&mut state) >> 32) as u32 & ((1 << k) - 1)) << 1 | 1)
                    .collect();
                columns.push(sobol_columns(candidate, &initial));
            }
        }
        Ok(Self::from_columns(columns))
    }

    /// Niederreiter sequence
    ///
    /// Coordinate `i` belongs to the `i`-th irreducible polynomial `p` over
    /// GF(2) (`x`, `x + 1`, `x^2 + x + 1`, ...). Row `e (q - 1) + u + 1` of its
    /// matrix, with `e` the degree of `p`, holds the coefficients of the
    /// expansion of `x^r / p^q` in powers of `1/x`. The quality parameter of
    /// the sequence is at most the sum of `e - 1` over the coordinates.
    ///
    /// With `triangular`, `r = e - 1 - u`: the matrices are upper triangular
    /// and every single coordinate is perfectly stratified. Without it,
    /// `r = u`, and a coordinate of degree `e` alone has the quality `e - 1`.
    ///
    /// # Errors
    ///
    /// [`QmcError::InvalidDimension`] if `dimension` is zero or larger than
    /// [`MAX_NIEDERREITER_DIMENSION`].
    pub fn niederreiter(dimension: usize, triangular: bool) -> Result<Self, QmcError> {
        check_dimension(dimension, MAX_NIEDERREITER_DIMENSION)?;
        let mut columns = Vec::with_capacity(dimension);
        let mut candidate = 1_u32;
        while columns.len() < dimension {
            candidate += 1;
            if is_irreducible(candidate) {
                columns.push(niederreiter_columns(candidate, triangular));
            }
        }
        Ok(Self::from_columns(columns))
    }

    /// Digital sequence with given generating matrices
    ///
    /// `columns[d][k]` holds the digits that digit `k` of the index contributes
    /// to coordinate `d`, the first digit after the point in the highest bit.
    pub fn from_columns(columns: Vec<[u32; DIGITS]>) -> Self {
        let shift = vec![0; columns.len()];
        Self { columns, shift }
    }

    /// Number of coordinates
    pub fn dimension(&self) -> usize {
        self.columns.len()
    }

    /// Generating matrices, see [`DigitalNet::from_columns`]
    pub fn columns(&self) -> &[[u32; DIGITS]] {
        &self.columns
    }

    /// Multiply each generating matrix by a random lower triangular matrix with
    /// a unit diagonal (random linear scramble)
    pub fn scramble_matrices<R: Rng + ?Sized>(&mut self, rng: &mut R) {
        for columns in &mut self.columns {
            let lower = random_lower_triangular(rng);
            for column in columns.iter_mut() {
                *column = multiply(&lower, *column);
            }
        }
        for shift in &mut self.shift {
            *shift = 0;
        }
    }

    /// Add random digits, the same ones for all points (random digital shift)
    ///
    /// A shift makes each point uniformly distributed on the unit cube.
    pub fn shift_digits<R: Rng + ?Sized>(&mut self, rng: &mut R) {
        for shift in &mut self.shift {
            *shift ^= rng.random::<u32>();
        }
    }

    /// Random linear scramble followed by a random digital shift
    pub fn scramble<R: Rng + ?Sized>(&mut self, rng: &mut R) {
        self.scramble_matrices(rng);
        self.shift_digits(rng);
    }

    /// Binary digits of one coordinate of the point `index` (natural order)
    ///
    /// The sequence repeats itself after `2^32` points.
    pub fn digits(&self, index: u64, coordinate: usize) -> u32 {
        let mut rest = index as u32;
        let mut digits = self.shift[coordinate];
        let columns = &self.columns[coordinate];
        while rest != 0 {
            digits ^= columns[rest.trailing_zeros() as usize];
            rest &= rest - 1;
        }
        digits
    }

    /// The point with the given index, in the natural order
    pub fn point(&self, index: u64) -> Vec<f64> {
        (0..self.dimension())
            .map(|d| digits_to_unit(self.digits(index, d)))
            .collect()
    }

    /// The point with the given index, in the order of the Gray code
    pub fn gray_point(&self, index: u64) -> Vec<f64> {
        self.point(index ^ (index >> 1))
    }
}

/// The number in `[0, 1)` with the given binary digits
pub fn digits_to_unit(digits: u32) -> f64 {
    f64::from(digits) / 4_294_967_296.0
}

/// Columns of a random lower triangular matrix with a unit diagonal
///
/// Column `j` holds the output digits that input digit `j` contributes to, the
/// first digit in the highest bit; see [`multiply`].
pub fn random_lower_triangular<R: Rng + ?Sized>(rng: &mut R) -> [u32; DIGITS] {
    std::array::from_fn(|j| {
        let diagonal = 1_u32 << (DIGITS - 1 - j);
        diagonal | (rng.random::<u32>() & (diagonal - 1))
    })
}

/// Product of a matrix over GF(2), given by its columns, with a digit vector
pub fn multiply(matrix: &[u32; DIGITS], digits: u32) -> u32 {
    matrix
        .iter()
        .enumerate()
        .filter(|(j, _)| digits >> (DIGITS - 1 - j) & 1 == 1)
        .fold(0, |sum, (_, column)| sum ^ column)
}

fn check_dimension(dimension: usize, largest: usize) -> Result<(), QmcError> {
    if dimension == 0 || dimension > largest {
        return Err(QmcError::InvalidDimension(dimension, largest));
    }
    Ok(())
}

fn identity() -> [u32; DIGITS] {
    std::array::from_fn(|k| 1 << (DIGITS - 1 - k))
}

fn split_mix(state: &mut u64) -> u64 {
    *state = state.wrapping_add(0x9e37_79b9_7f4a_7c15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    z ^ (z >> 31)
}

/// Direction numbers from Sobol's recurrence
fn sobol_columns(polynomial: u32, initial: &[u32]) -> [u32; DIGITS] {
    let degree = initial.len();
    let mut v = [0_u32; DIGITS];
    for k in 0..DIGITS {
        v[k] = if k < degree {
            initial[k] << (DIGITS - 1 - k)
        } else {
            (1..degree)
                .filter(|i| polynomial >> (degree - i) & 1 == 1)
                .fold(v[k - degree] ^ (v[k - degree] >> degree), |sum, i| {
                    sum ^ v[k - i]
                })
        };
    }
    v
}

fn niederreiter_columns(polynomial: u32, triangular: bool) -> [u32; DIGITS] {
    let degree = polynomial.ilog2() as usize;
    let mut columns = [0_u32; DIGITS];
    let mut power = 1_u64;
    let mut power_degree = 0;
    for row in 0..DIGITS {
        let u = row % degree;
        if u == 0 {
            power = polynomial_product(power, u64::from(polynomial));
            power_degree += degree;
        }
        let numerator = if triangular { degree - 1 - u } else { u };
        // Long division of x^numerator by the power, in powers of 1/x. The
        // coefficient of x^-(r+1) is the entry in the column r.
        let mut remainder = 1_u64 << numerator;
        for column in columns.iter_mut() {
            remainder <<= 1;
            if remainder >> power_degree & 1 == 1 {
                remainder ^= power;
                *column |= 1 << (DIGITS - 1 - row);
            }
        }
    }
    columns
}

/// Product of two polynomials over GF(2)
fn polynomial_product(a: u64, b: u64) -> u64 {
    (0..64)
        .filter(|i| b >> i & 1 == 1)
        .fold(0, |sum, i| sum ^ (a << i))
}

fn is_irreducible(polynomial: u32) -> bool {
    let degree = polynomial.ilog2();
    (2..1_u32 << (degree / 2 + 1)).all(|divisor| {
        let shift = divisor.ilog2();
        let mut rest = polynomial;
        while rest != 0 && rest.ilog2() >= shift {
            rest ^= divisor << (rest.ilog2() - shift);
        }
        rest != 0
    })
}

/// Whether `x` generates all non-zero elements modulo the polynomial
fn is_primitive(polynomial: u32, degree: u32) -> bool {
    let product = |a: u64, b: u64| {
        let (mut a, mut b, mut sum) = (a, b, 0);
        while b != 0 {
            if b & 1 == 1 {
                sum ^= a;
            }
            b >>= 1;
            a <<= 1;
            if a >> degree & 1 == 1 {
                a ^= u64::from(polynomial);
            }
        }
        sum
    };
    let power_of_x = |mut exponent: u64| {
        let (mut base, mut value) = (2_u64, 1_u64);
        while exponent != 0 {
            if exponent & 1 == 1 {
                value = product(value, base);
            }
            base = product(base, base);
            exponent >>= 1;
        }
        value
    };
    let order = (1_u64 << degree) - 1;
    if power_of_x(order) != 1 {
        return false;
    }
    let mut rest = order;
    let mut factor = 2;
    while rest > 1 {
        if factor * factor > rest {
            factor = rest;
        }
        if rest % factor == 0 {
            if power_of_x(order / factor) == 1 {
                return false;
            }
            while rest % factor == 0 {
                rest /= factor;
            }
        }
        factor += 1;
    }
    true
}

#[cfg(test)]
#[path = "digital_net_tests.rs"]
mod tests;
