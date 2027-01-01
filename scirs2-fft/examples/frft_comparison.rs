//! Energy and additivity of the two algorithms for the fractional Fourier transform
//!
//! `frft` and `frft_stable` need `O(n log n)` and agree with the continuous transform
//! for signals that vanish at the ends in time and frequency. The transform from the
//! eigenvectors of the DFT (`frft_dft`, and `dfrft` for complex input) needs `O(n³)`,
//! and its orders add up for every signal.

use scirs2_core::Complex64;
use scirs2_fft::fractional::dfrft;
use scirs2_fft::{frft_complex, FFTResult};
use std::f64::consts::PI;

fn energy(x: &[Complex64]) -> f64 {
    x.iter().map(|v| v.norm_sqr()).sum()
}

fn distance(a: &[Complex64], b: &[Complex64]) -> f64 {
    let difference: Vec<Complex64> = a.iter().zip(b).map(|(a, b)| a - b).collect();
    (energy(&difference) / energy(a)).sqrt()
}

fn main() -> FFTResult<()> {
    let n = 64;
    let sines: Vec<Complex64> = (0..n)
        .map(|i| {
            let t = 2.0 * PI * i as f64 / n as f64;
            Complex64::new((5.0 * t).sin() + (12.0 * t).sin(), 0.0)
        })
        .collect();
    // Time 0 is at the index 0.
    let pulse: Vec<Complex64> = (0..n)
        .map(|i| {
            let t = if i < n / 2 {
                i as f64
            } else {
                i as f64 - n as f64
            };
            Complex64::new((-PI * (t - 4.0).powi(2) / n as f64).exp(), 0.0)
        })
        .collect();

    for (name, signal) in [("two sines", &sines), ("a pulse", &pulse)] {
        println!("{name}, energy {:.6}", energy(signal));
        println!("  order   energy (fast)   energy (eigenvectors)");
        for order in [0.1, 0.5, 1.0, 1.5, 2.0, 2.5, 3.5] {
            println!(
                "  {order:5.1}   {:13.6}   {:21.6}",
                energy(&frft_complex(signal, order, None)?),
                energy(&dfrft(signal, order)?)
            );
        }
        println!("  orders      distance of F(a) F(b) x from F(a + b) x");
        for (a, b) in [(0.3, 0.4), (0.5, 0.7), (1.2, 0.6)] {
            let fast = distance(
                &frft_complex(signal, a + b, None)?,
                &frft_complex(&frft_complex(signal, b, None)?, a, None)?,
            );
            let exact = distance(&dfrft(signal, a + b)?, &dfrft(&dfrft(signal, b)?, a)?);
            println!("  {a} + {b}   fast {fast:.1e}, eigenvectors {exact:.1e}");
        }
        println!();
    }
    Ok(())
}
