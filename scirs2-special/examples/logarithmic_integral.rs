use scirs2_core::Complex64;
use scirs2_special::{e1, expint, li, li_complex};

#[allow(dead_code)]
fn main() {
    println!("Logarithmic Integral Function Examples");
    println!("=====================================");

    // Real logarithmic integral examples
    println!("\nReal Logarithmic Integral (li(x)):");
    for x in [0.5, 1.5, 2.0, 5.0, 10.0, 100.0] {
        match li(x) {
            Ok(result) => println!("li({:.1}) = {:.10}", x, result),
            Err(e) => println!("li({:.1}) = Error: {}", x, e),
        }
    }

    // Error case - singularity at x=1
    match li(1.0) {
        Ok(result) => println!("li(1.0) = {:.10}", result),
        Err(e) => println!("li(1.0) = Error: {}", e),
    }

    // Complex logarithmic integral examples
    println!("\nComplex Logarithmic Integral (li(z)):");
    let complex_values = [
        Complex64::new(2.0, 0.0),
        Complex64::new(2.0, 1.0),
        Complex64::new(0.5, 0.5),
        Complex64::new(-1.0, 0.0),
    ];

    for z in complex_values {
        match li_complex(z) {
            Ok(result) => println!(
                "li({:.1}+{:.1}i) = {:.6}+{:.6}i",
                z.re, z.im, result.re, result.im
            ),
            Err(e) => println!("li({:.1}+{:.1}i) = Error: {}", z.re, z.im, e),
        }
    }

    // Exponential integral examples
    println!("\nExponential Integral E₁(x):");
    for x in [0.1, 0.5, 1.0, 2.0, 5.0, 10.0] {
        match e1(x) {
            Ok(result) => println!("E₁({:.1}) = {:.10}", x, result),
            Err(e) => println!("E₁({:.1}) = Error: {}", x, e),
        }
    }

    // Exponential integral of different orders
    println!("\nExponential Integral Eₙ(x) for different n:");
    for n in 1..=5 {
        match expint(n, 1.0) {
            Ok(result) => println!("E₍{}₎(1.0) = {:.10}", n, result),
            Err(e) => println!("E₍{}₎(1.0) = Error: {}", n, e),
        }
    }

    // For 0 < x < 1 the logarithmic integral is an exponential integral
    println!("\nli(x) = -E₁(-ln(x)) for x < 1:");
    for x in [0.1_f64, 0.5, 0.9] {
        if let (Ok(li_x), Ok(e1_x)) = (li(x), e1(-x.ln())) {
            println!(
                "x = {x:.1}: li(x) = {li_x:.10}, -E₁(-ln(x)) = {:.10}",
                -e1_x
            );
        }
    }
}
