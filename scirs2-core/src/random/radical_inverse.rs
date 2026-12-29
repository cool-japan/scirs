//! Radical inverses with permuted digits: Halton sequences and their scrambles

use super::qmc::digits_in_base;
use rand::{Rng, RngExt};

/// Radical inverses in one base per coordinate, with permuted digits
#[derive(Debug, Clone)]
pub struct RadicalInverse {
    bases: Vec<u32>,
    /// One permutation per digit for each coordinate; digits behind the last
    /// permutation stay as they are. Empty for the plain radical inverse.
    permutations: Vec<Vec<Vec<u32>>>,
}

impl RadicalInverse {
    /// The digits as they are: the Halton sequence, if the bases are different
    /// primes
    ///
    /// Bases must be 2 or larger; this holds for all constructors.
    pub fn plain(bases: Vec<u32>) -> Self {
        Self {
            bases,
            permutations: Vec::new(),
        }
    }

    /// Independent random permutations for all digits that a number in
    /// double precision has
    pub fn scrambled<R: Rng + ?Sized>(bases: Vec<u32>, rng: &mut R) -> Self {
        let permutations = bases
            .iter()
            .map(|&base| {
                let digits = (53.0 / f64::from(base).log2()).ceil() as usize;
                (0..digits)
                    .map(|_| {
                        let mut permutation: Vec<u32> = (0..base).collect();
                        for i in (1..base as usize).rev() {
                            permutation.swap(i, rng.random_range(0..=i));
                        }
                        permutation
                    })
                    .collect()
            })
            .collect();
        Self {
            bases,
            permutations,
        }
    }

    /// All digits of a coordinate multiplied by a number that is close to the
    /// base over the golden ratio and has no common factor with the base
    ///
    /// This breaks the long runs in which neighbouring coordinates with large
    /// bases rise together.
    pub fn multiplied(bases: Vec<u32>) -> Self {
        let permutations = bases
            .iter()
            .map(|&base| {
                let start = (f64::from(base) * 0.618_033_988_749_894_9).round() as u32;
                let factor = (start.max(1)..=base).find(|f| gcd(*f, base) == 1);
                let factor = u64::from(factor.unwrap_or(1));
                let digits = (64.0 / f64::from(base).log2()).ceil() as usize;
                let permutation: Vec<u32> = (0..u64::from(base))
                    .map(|digit| (digit * factor % u64::from(base)) as u32)
                    .collect();
                vec![permutation; digits]
            })
            .collect();
        Self {
            bases,
            permutations,
        }
    }

    /// Number of coordinates
    pub fn dimension(&self) -> usize {
        self.bases.len()
    }

    /// One coordinate of the point with the given index
    pub fn value(&self, index: u64, coordinate: usize) -> f64 {
        let base = self.bases[coordinate];
        let permutations = self.permutations.get(coordinate).map_or(&[][..], |p| p);
        let mut rest = index;
        let mut digits = Vec::with_capacity(permutations.len());
        while rest > 0 || digits.len() < permutations.len() {
            let digit = (rest % u64::from(base)) as u32;
            rest /= u64::from(base);
            digits.push(match permutations.get(digits.len()) {
                Some(permutation) => permutation[digit as usize],
                None => digit,
            });
        }
        digits_in_base(&digits, base)
    }

    /// The point with the given index
    pub fn point(&self, index: u64) -> Vec<f64> {
        (0..self.dimension())
            .map(|d| self.value(index, d))
            .collect()
    }
}

fn gcd(a: u32, b: u32) -> u32 {
    if b == 0 {
        a
    } else {
        gcd(b, a % b)
    }
}
