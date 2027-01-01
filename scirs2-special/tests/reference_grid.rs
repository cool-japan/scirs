//! Special functions against reference values on a grid of arguments.
//!
//! The files in `tests/data/reference_grid` hold lines
//! `function|arguments|values|scales`. The values were computed with mpmath at
//! 30 to 700 digits (defining series, differential equations or mpmath's own
//! functions) and, for the Carlson integrals, the distributions and the
//! ellipsoidal harmonics, with SciPy. The scale is the magnitude to which an
//! error is compared: the value itself, except near the zeros of oscillating
//! functions.

use scirs2_core::numeric::Complex64;
use scirs2_special::*;

/// Largest accepted error relative to the scale.
const TOLERANCE: f64 = 1e-10;

fn one(r: SpecialResult<f64>) -> Vec<f64> {
    r.map_or_else(|_| Vec::new(), |v| vec![v])
}

fn two(r: SpecialResult<(f64, f64)>) -> Vec<f64> {
    r.map_or_else(|_| Vec::new(), |(a, b)| vec![a, b])
}

fn complex(z: Complex64) -> Vec<f64> {
    vec![z.re, z.im]
}

fn evaluate(name: &str, a: &[f64]) -> Option<Vec<f64>> {
    Some(match name {
        "ber" => one(ber(a[0])),
        "bei" => one(bei(a[0])),
        "berp" => one(berp(a[0])),
        "beip" => one(beip(a[0])),
        "ker" => one(ker(a[0])),
        "kei" => one(kei(a[0])),
        "kerp" => one(kerp(a[0])),
        "keip" => one(keip(a[0])),
        "pbdv" => two(pbdv(a[0], a[1])),
        "pbvv" => two(pbvv(a[0], a[1])),
        "pbwa" => two(pbwa(a[0], a[1])),
        "elliprc" => one(elliprc(a[0], a[1])),
        "elliprd" => one(elliprd(a[0], a[1], a[2])),
        "elliprf" => one(elliprf(a[0], a[1], a[2])),
        "elliprg" => one(elliprg(a[0], a[1], a[2])),
        "elliprj" => one(elliprj(a[0], a[1], a[2], a[3])),
        "ai" => vec![ai(a[0])],
        "aip" => vec![aip(a[0])],
        "bi" => vec![bi(a[0])],
        "bip" => vec![bip(a[0])],
        "airye" => {
            let (p, q, r, s) = airye(a[0]);
            vec![p, q, r, s]
        }
        "itairy" => {
            let (p, q) = itairy(a[0]);
            vec![p, q]
        }
        "ai_zeros" => one(ai_zeros(a[0] as usize)),
        "bi_zeros" => one(bi_zeros(a[0] as usize)),
        "ai_complex" => complex(ai_complex(Complex64::new(a[0], a[1]))),
        "aip_complex" => complex(aip_complex(Complex64::new(a[0], a[1]))),
        "bi_complex" => complex(bi_complex(Complex64::new(a[0], a[1]))),
        "bip_complex" => complex(bip_complex(Complex64::new(a[0], a[1]))),
        "iv" => vec![iv(a[0], a[1])],
        "ive" => vec![ive(a[0], a[1])],
        "kv" => vec![kv(a[0], a[1])],
        "kve" => vec![kve(a[0], a[1])],
        "i0" => vec![i0(a[0])],
        "i0e" => vec![i0e(a[0])],
        "i1" => vec![i1(a[0])],
        "i1e" => vec![i1e(a[0])],
        "k0" => vec![k0(a[0])],
        "k0e" => vec![k0e(a[0])],
        "k1" => vec![k1(a[0])],
        "k1e" => vec![k1e(a[0])],
        "mathieu_a" => one(mathieu_a(a[0] as usize, a[1])),
        "mathieu_b" => one(mathieu_b(a[0] as usize, a[1])),
        "mathieu_cem" => two(mathieu_cem(a[0] as usize, a[1], a[2])),
        "mathieu_sem" => two(mathieu_sem(a[0] as usize, a[1], a[2])),
        // SciPy's sign convention
        "wright_bessel" => one(wright_bessel(a[0], a[1], -a[2])),
        "itj0y0" => two(itj0y0(a[0], 0)),
        "nbdtri" => one(nbdtri(a[0], a[1], a[2])),
        "btdtria" => one(btdtria(a[0], a[1], a[2])),
        "btdtrib" => one(btdtrib(a[0], a[1], a[2])),
        "bdtrin" => one(bdtrin(a[0], a[1], a[2])),
        "bdtrik" => one(bdtrik(a[0], a[1], a[2])),
        "betaincinv" => one(betaincinv(a[0], a[1], a[2])),
        "ellip_harm" => one(ellip_harm(a[0], a[1], a[2] as usize, a[3] as usize, a[4])),
        "ellip_harm_2" => one(ellip_harm_2(a[0], a[1], a[2] as usize, a[3] as usize, a[4])),
        "ellip_normal" => one(ellip_normal(a[0], a[1], a[2] as usize, a[3] as usize)),
        "jvp" => vec![jvp(a[0], a[1], Some(a[2] as i32))],
        "yvp" => vec![yvp(a[0], a[1], Some(a[2] as i32))],
        "ivp" => vec![ivp(a[0], a[1], Some(a[2] as i32))],
        "kvp" => vec![kvp(a[0], a[1], Some(a[2] as i32))],
        "h1vp" => complex(h1vp_complex(a[0], a[1], Some(a[2] as i32))),
        "spherical_jn" => vec![spherical_jn(a[0] as i32, a[1])],
        "spherical_yn" => vec![spherical_yn(a[0] as i32, a[1])],
        "spherical_in" => one(spherical_in(a[0] as i32, a[1])),
        "spherical_kn" => one(spherical_kn(a[0] as i32, a[1])),
        "hyp0f1" => one(hyp0f1(a[0], a[1])),
        "hyp1f1" => one(hyp1f1(a[0], a[1], a[2])),
        "hyp1f1_regularized" => one(hyp1f1_regularized(a[0], a[1], a[2])),
        "hyperu" => one(hyperu(a[0], a[1], a[2])),
        "whittaker_m" => one(whittaker_m(a[0], a[1], a[2])),
        "whittaker_w" => one(whittaker_w(a[0], a[1], a[2])),
        "sici" => sici(a[0]).map_or_else(|_| Vec::new(), |(s, c)| vec![s, c]),
        "shichi" => shichi(a[0]).map_or_else(|_| Vec::new(), |(s, c)| vec![s, c]),
        _ => return None,
    })
}

fn check(data: &str) {
    let numbers = |field: Option<&str>| -> Vec<f64> {
        field
            .unwrap_or("")
            .split_whitespace()
            .map(|t| t.parse().expect("number in the reference file"))
            .collect()
    };
    let mut failures = Vec::new();
    for line in data.lines() {
        let mut fields = line.split('|');
        let name = fields.next().unwrap_or("");
        let (arguments, values, scales) = (
            numbers(fields.next()),
            numbers(fields.next()),
            numbers(fields.next()),
        );
        let got = evaluate(name, &arguments).unwrap_or_else(|| panic!("unknown function {name}"));
        let good = got.len() == values.len()
            && got
                .iter()
                .zip(&values)
                .zip(&scales)
                .all(|((g, v), s)| (g - v).abs() <= TOLERANCE * s);
        if !good {
            failures.push(format!("{name}{arguments:?} = {got:?}, want {values:?}"));
        }
    }
    assert!(
        failures.is_empty(),
        "{} deviations:\n{}",
        failures.len(),
        failures.join("\n")
    );
}

#[test]
fn kelvin_functions() {
    check(include_str!("data/reference_grid/kelvin.txt"));
}

#[test]
fn parabolic_cylinder_functions() {
    check(include_str!("data/reference_grid/parabolic.txt"));
    check(include_str!("data/reference_grid/pbwa.txt"));
}

#[test]
fn carlson_integrals() {
    check(include_str!("data/reference_grid/carlson.txt"));
}

#[test]
fn airy_functions() {
    check(include_str!("data/reference_grid/airy.txt"));
}

#[test]
fn modified_bessel_functions() {
    check(include_str!("data/reference_grid/iv.txt"));
}

#[test]
fn bessel_integrals() {
    check(include_str!("data/reference_grid/itj0y0.txt"));
}

#[test]
fn mathieu_functions() {
    check(include_str!("data/reference_grid/mathieu.txt"));
}

#[test]
fn wright_bessel_function() {
    check(include_str!("data/reference_grid/wright.txt"));
}

#[test]
fn inverses_of_the_incomplete_beta_function() {
    check(include_str!("data/reference_grid/inverses.txt"));
}

#[test]
fn ellipsoidal_harmonics() {
    check(include_str!("data/reference_grid/ellharm.txt"));
}

#[test]
fn derivatives_of_bessel_functions() {
    check(include_str!("data/reference_grid/bessel.txt"));
}

#[test]
fn spherical_bessel_functions() {
    check(include_str!("data/reference_grid/spherical.txt"));
}

#[test]
fn confluent_hypergeometric_functions() {
    check(include_str!("data/reference_grid/hyp.txt"));
    check(include_str!("data/reference_grid/confluent.txt"));
}

#[test]
fn sine_and_cosine_integrals() {
    check(include_str!("data/reference_grid/sici.txt"));
}
