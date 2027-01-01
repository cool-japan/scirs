//! The random numbers of a generator that is usual on GPUs
//!
//! [`GpuRng`] is Philox4x32-10 (Salmon et al., "Parallel random numbers: as easy as 1, 2, 3",
//! 2011), whose blocks are a function of a key and a counter. Everything here runs on the CPU, and
//! no GPU is used.

use crate::error::{CoreError, CoreResult, ErrorContext};
use ::ndarray::{Array, IxDyn};

/// Philox4x32-10 with a 64-bit key, computed on the CPU
///
/// Equal keys give equal sequences.
#[derive(Debug, Clone)]
pub struct GpuRng {
    key: [u32; 2],
    counter: u128,
    block: [u32; 4],
    /// Numbers of the block that were used
    used: usize,
}

impl Default for GpuRng {
    fn default() -> Self {
        Self::new()
    }
}

/// Ten rounds of Philox4x32
fn philox(mut c: [u32; 4], mut key: [u32; 2]) -> [u32; 4] {
    for _ in 0..10 {
        let a = 0xD251_1F53 * u64::from(c[0]);
        let b = 0xCD9E_8D57 * u64::from(c[2]);
        c = [
            (b >> 32) as u32 ^ c[1] ^ key[0],
            b as u32,
            (a >> 32) as u32 ^ c[3] ^ key[1],
            a as u32,
        ];
        key = [
            key[0].wrapping_add(0x9E37_79B9),
            key[1].wrapping_add(0xBB67_AE85),
        ];
    }
    c
}

fn check(valid: bool, what: &str) -> CoreResult<()> {
    if valid {
        Ok(())
    } else {
        Err(CoreError::InvalidArgument(ErrorContext::new(
            what.to_string(),
        )))
    }
}

impl GpuRng {
    /// A generator with a random key
    pub fn new() -> Self {
        Self::with_seed(rand::random())
    }

    /// The generator with the given key
    pub fn with_seed(seed: u64) -> Self {
        Self {
            key: [seed as u32, (seed >> 32) as u32],
            counter: 0,
            block: [0; 4],
            used: 4,
        }
    }

    /// The next 32 random bits
    pub fn next_u32(&mut self) -> u32 {
        if self.used == 4 {
            let counter = self.counter;
            self.block = philox(
                [0, 32, 64, 96].map(|shift| (counter >> shift) as u32),
                self.key,
            );
            self.counter = counter.wrapping_add(1);
            self.used = 0;
        }
        self.used += 1;
        self.block[self.used - 1]
    }

    /// A multiple of 2⁻²⁴ in `[0, 1)`
    fn unit(&mut self) -> f32 {
        (self.next_u32() >> 8) as f32 / 16_777_216.0
    }

    /// Uniformly distributed numbers in `[0, 1)`
    pub fn uniform(&mut self, shape: &[usize]) -> Array<f32, IxDyn> {
        Array::from_shape_simple_fn(IxDyn(shape), || self.unit())
    }

    /// Normally distributed numbers, by the transform of Box and Muller (1958)
    ///
    /// # Errors
    ///
    /// For parameters that are not finite, and a negative standard deviation.
    pub fn normal(
        &mut self,
        shape: &[usize],
        mean: f32,
        std_dev: f32,
    ) -> CoreResult<Array<f32, IxDyn>> {
        check(
            mean.is_finite() && std_dev.is_finite() && std_dev >= 0.0,
            "The mean must be finite, and the standard deviation finite and not negative",
        )?;
        let mut second = None;
        Ok(Array::from_shape_simple_fn(IxDyn(shape), || {
            let z = second.take().unwrap_or_else(|| {
                let radius = (-2.0 * (1.0 - self.unit()).ln()).sqrt();
                let (sin, cos) = (std::f32::consts::TAU * self.unit()).sin_cos();
                second = Some(radius * sin);
                radius * cos
            });
            mean + std_dev * z
        }))
    }

    /// Exponentially distributed numbers with the given rate
    ///
    /// # Errors
    ///
    /// For a rate that is not positive and finite.
    pub fn exponential(&mut self, shape: &[usize], rate: f32) -> CoreResult<Array<f32, IxDyn>> {
        check(
            rate.is_finite() && rate > 0.0,
            "The rate must be positive and finite",
        )?;
        Ok(Array::from_shape_simple_fn(IxDyn(shape), || {
            -(1.0 - self.unit()).ln() / rate
        }))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn known_answers() {
        // From the known answers of Random123, the library of the authors
        assert_eq!(
            philox([0; 4], [0; 2]),
            [0x6627_e8d5, 0xe169_c58d, 0xbc57_ac4c, 0x9b00_dbd8]
        );
        let mut rng = GpuRng::with_seed(0);
        let first: Vec<u32> = (0..5).map(|_| rng.next_u32()).collect();
        assert_eq!(first[..4], philox([0; 4], [0; 2]));
        assert_eq!(first[4], philox([1, 0, 0, 0], [0; 2])[0]);
    }

    /// Mean, variance and the share of values up to `x`
    fn moments(values: &Array<f32, IxDyn>, x: f32) -> (f64, f64, f64) {
        let n = values.len() as f64;
        let mean = values.iter().map(|&v| f64::from(v)).sum::<f64>() / n;
        let square = values.iter().map(|&v| (f64::from(v) - mean).powi(2));
        let below = values.iter().filter(|&&v| v <= x).count() as f64;
        (mean, square.sum::<f64>() / n, below / n)
    }

    #[test]
    fn distributions() {
        let near = |(a, b, c): (f64, f64, f64), (x, y, z): (f64, f64, f64)| {
            assert!(
                (a - x).abs() < 0.02 && (b - y).abs() < 0.05 && (c - z).abs() < 0.01,
                "{a} {b} {c}"
            );
        };
        let mut rng = GpuRng::with_seed(2024);
        let shape = [3, 33_333];
        let uniform = rng.uniform(&shape);
        assert_eq!(uniform.shape(), shape);
        assert!(uniform.iter().all(|u| (0.0..1.0).contains(u)));
        near(moments(&uniform, 0.3), (0.5, 1.0 / 12.0, 0.3));
        // scipy.stats.norm.cdf(1)
        let normal = rng.normal(&shape, 1.0, 2.0).expect("normal");
        near(
            moments(&normal.mapv(|z| 0.5 * (z - 1.0)), 1.0),
            (0.0, 1.0, 0.8413447460685429),
        );
        let exponential = rng.exponential(&shape, 2.0).expect("exponential");
        assert!(exponential.iter().all(|e| *e >= 0.0 && e.is_finite()));
        near(moments(&exponential, 0.5), (0.5, 0.25, 0.6321205588285577));

        assert_eq!(
            GpuRng::with_seed(5).uniform(&[9]),
            GpuRng::with_seed(5).uniform(&[9])
        );
        assert!(rng.normal(&[2], 0.0, -1.0).is_err());
        assert!(rng.exponential(&[2], 0.0).is_err());
    }
}
