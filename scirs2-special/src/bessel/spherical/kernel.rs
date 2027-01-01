//! Double-precision kernels of the spherical Bessel functions.

/// `j_n(x)`, n ≥ 0.
pub(crate) fn jn(n: i32, x: f64) -> f64 {
    let magnitude = x.abs();
    let value = jn_positive(n, magnitude);
    if x < 0.0 && n % 2 == 1 {
        -value
    } else {
        value
    }
}

fn jn_positive(n: i32, x: f64) -> f64 {
    if x.is_nan() {
        return f64::NAN;
    }
    if x.is_infinite() {
        return 0.0;
    }
    let order = f64::from(n);
    let square = x * x;
    if square < 2.0 * order + 3.0 {
        // DLMF 10.53.1; the terms fall from the start
        let mut prefix = 1.0;
        for k in 1..=n {
            prefix *= x / (2.0 * f64::from(k) + 1.0);
            if prefix == 0.0 {
                return 0.0;
            }
        }
        let (mut term, mut sum, mut k) = (1.0, 1.0, 1.0);
        while f64::abs(term) > 1e-18 {
            term *= -0.5 * square / (k * (2.0 * (order + k) + 1.0));
            sum += term;
            k += 1.0;
        }
        return prefix * sum;
    }
    let (sine, cosine) = x.sin_cos();
    let j0 = sine / x;
    let j1 = (sine / x - cosine) / x;
    match n {
        0 => return j0,
        1 => return j1,
        _ => {}
    }
    if order <= x {
        // Upward recurrence is stable up to the turning point
        let (mut lower, mut upper) = (j0, j1);
        for k in 1..n {
            (lower, upper) = (upper, (2.0 * f64::from(k) + 1.0) / x * upper - lower);
        }
        return upper;
    }
    // Miller's algorithm (DLMF 3.6(iii)).  The solution has decayed by more than e^{-40} at
    // the start.
    const BIG: f64 = 1e200;
    let mut k = (order.max(x) + 13.0 * x.cbrt() + 20.0).ceil();
    let (mut above, mut here) = (0.0_f64, 1e-200_f64);
    let (mut wanted, mut shrunk) = (0.0, 0);
    while k > 0.0 {
        let below = (2.0 * k + 1.0) / x * here - above;
        (above, here) = (here, below);
        k -= 1.0;
        if k == order {
            wanted = here;
        }
        if here.abs() > BIG {
            above /= BIG;
            here /= BIG;
            if k <= order {
                shrunk += 1;
            }
        }
    }
    // Normalise with the larger of j₀ and j₁, which have no common zero
    let scale = if j0.abs() > j1.abs() {
        j0 / here
    } else {
        j1 / above
    };
    let mut value = wanted * scale;
    for _ in 0..shrunk {
        value /= BIG;
    }
    value
}

/// `y_n(x)`, n ≥ 0; −∞ at the origin.
pub(crate) fn yn(n: i32, x: f64) -> f64 {
    if x.is_nan() {
        return f64::NAN;
    }
    if x.is_infinite() {
        return 0.0;
    }
    if x == 0.0 {
        return f64::NEG_INFINITY;
    }
    let magnitude = x.abs();
    let (sine, cosine) = magnitude.sin_cos();
    let mut lower = -cosine / magnitude;
    let mut upper = (lower - sine) / magnitude;
    let mut value = if n == 0 { lower } else { upper };
    for k in 1..n {
        (lower, upper) = (
            upper,
            (2.0 * f64::from(k) + 1.0) / magnitude * upper - lower,
        );
        value = upper;
        if !upper.is_finite() {
            value = f64::NEG_INFINITY;
            break;
        }
    }
    if x < 0.0 && n % 2 == 0 {
        -value
    } else {
        value
    }
}
