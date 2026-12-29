//! Gauss rules against mpmath, and every rule of up to 64 points against the exact moments of its
//! weight function
//!
//! The nodes and weights of the tables are eigenvalues and eigenvectors of the Jacobi matrices,
//! computed by mpmath with 60 digits outside of this workspace.

use scirs2_integrate::gaussian::{gauss_legendre, multi_gauss_legendre, GaussLegendreQuadrature};
use scirs2_integrate::polynomial_chaos::basis::gauss_quadrature;
use scirs2_integrate::polynomial_chaos::PolynomialBasis;
use scirs2_integrate::quadrature::gaussian as rules;
use scirs2_integrate::uncertainty::PolynomialChaos;

type Rule = (Vec<f64>, Vec<f64>);

/// The rule must reproduce the moments of the normalized Jacobi matrix: the orthonormal
/// polynomials p_0 ... p_(n-1), built by their recurrence, have to be orthonormal under it
fn check_orthonormal(
    name: &str,
    rule: &Rule,
    alpha: impl Fn(usize) -> f64,
    beta: impl Fn(usize) -> f64,
    mu0: f64,
) {
    let (nodes, weights) = rule;
    let n = nodes.len();
    assert_eq!(n, weights.len(), "{name}");
    assert!(
        nodes.windows(2).all(|pair| pair[0] < pair[1]),
        "{name}: order of the nodes"
    );
    assert!(
        weights.iter().all(|&weight| weight > 0.0),
        "{name}: sign of the weights"
    );
    // values[k][i] = p_k(x_i) sqrt(w_i / mu0)
    let mut values = vec![weights
        .iter()
        .map(|w| (w / mu0).sqrt())
        .collect::<Vec<f64>>()];
    for k in 0..n - 1 {
        let next = (0..n)
            .map(|i| {
                let before = if k > 0 {
                    beta(k - 1) * values[k - 1][i]
                } else {
                    0.0
                };
                ((nodes[i] - alpha(k)) * values[k][i] - before) / beta(k)
            })
            .collect();
        values.push(next);
    }
    for j in 0..n {
        for k in 0..=j {
            let product: f64 = values[j].iter().zip(&values[k]).map(|(x, y)| x * y).sum();
            let expected = if j == k { 1.0 } else { 0.0 };
            assert!(
                (product - expected).abs() < 1e-11,
                "{name}, n = {n}: <p_{j}, p_{k}> = {product}"
            );
        }
    }
}

fn legendre_beta(k: usize) -> f64 {
    let k = (k + 1) as f64;
    k / (4.0 * k * k - 1.0).sqrt()
}

#[test]
fn legendre_rules_up_to_64_points() {
    for n in 1..=64 {
        check_orthonormal(
            "quadrature",
            &rules::gauss_legendre(n).unwrap(),
            |_| 0.0,
            legendre_beta,
            2.0,
        );
        check_orthonormal(
            "PolynomialChaos",
            &PolynomialChaos::gauss_legendre(n),
            |_| 0.0,
            legendre_beta,
            2.0,
        );
        let basis = gauss_quadrature(&PolynomialBasis::Legendre, n).unwrap();
        check_orthonormal("basis", &basis, |_| 0.0, legendre_beta, 1.0);
        let quadrature = GaussLegendreQuadrature::<f64>::new(n).unwrap();
        let rule = (quadrature.nodes.to_vec(), quadrature.weights.to_vec());
        check_orthonormal(
            "GaussLegendreQuadrature",
            &rule,
            |_| 0.0,
            legendre_beta,
            2.0,
        );
    }
}

#[test]
fn hermite_rules_up_to_64_points() {
    let probabilist = |k: usize| ((k + 1) as f64).sqrt();
    let physicist = |k: usize| ((k + 1) as f64 / 2.0).sqrt();
    let root_pi = std::f64::consts::PI.sqrt();
    for n in 1..=64 {
        check_orthonormal(
            "quadrature",
            &rules::gauss_hermite(n).unwrap(),
            |_| 0.0,
            physicist,
            root_pi,
        );
        check_orthonormal(
            "PolynomialChaos",
            &PolynomialChaos::gauss_hermite(n),
            |_| 0.0,
            probabilist,
            1.0,
        );
        let basis = gauss_quadrature(&PolynomialBasis::Hermite, n).unwrap();
        check_orthonormal("basis", &basis, |_| 0.0, probabilist, 1.0);
    }
}

#[test]
fn laguerre_rules_up_to_64_points() {
    let alpha = |k: usize| (2 * k + 1) as f64;
    let beta = |k: usize| (k + 1) as f64;
    for n in 1..=64 {
        check_orthonormal(
            "quadrature",
            &rules::gauss_laguerre(n).unwrap(),
            alpha,
            beta,
            1.0,
        );
        check_orthonormal(
            "PolynomialChaos",
            &PolynomialChaos::gauss_laguerre(n),
            alpha,
            beta,
            1.0,
        );
        let basis = gauss_quadrature(&PolynomialBasis::Laguerre, n).unwrap();
        check_orthonormal("basis", &basis, alpha, beta, 1.0);
    }
}

#[test]
fn jacobi_rules_up_to_64_points() {
    // (1/2, 1/2) and (-1/2, -1/2) are the Chebyshev rules, whose nodes and weights are elementary
    for n in 1..=64 {
        let second = rules::gauss_chebyshev_t2(n);
        let first = rules::gauss_chebyshev_t1(n);
        for (parameter, reference) in [(0.5, second), (-0.5, first)] {
            let total: f64 = reference.1.iter().sum();
            let direct = rules::gauss_jacobi(n, parameter, parameter).unwrap();
            let family = PolynomialBasis::Jacobi {
                alpha: parameter,
                beta: parameter,
            };
            let basis = gauss_quadrature(&family, n).unwrap();
            for i in 0..n {
                let name = format!("Jacobi({parameter}), n = {n}, i = {i}");
                assert!((direct.0[i] - reference.0[i]).abs() < 1e-14, "{name}");
                assert!((direct.1[i] - reference.1[i]).abs() < 1e-13, "{name}");
                assert!((basis.0[i] - reference.0[i]).abs() < 1e-14, "{name}");
                assert!(
                    (basis.1[i] - reference.1[i] / total).abs() < 1e-13,
                    "{name}"
                );
            }
        }
    }
}

#[test]
fn legendre_rule_with_40_points() {
    let table = [
        (0, -0.9982377097105593, 0.004521277098533191),
        (1, -0.990726238699457, 0.010498284531152813),
        (13, -0.4830758016861787, 0.0679120458152339),
        (20, 0.03877241750605082, 0.0775059479784248),
        (38, 0.990726238699457, 0.010498284531152813),
        (39, 0.9982377097105593, 0.004521277098533191),
    ];
    let (nodes, weights) = rules::gauss_legendre(40).unwrap();
    for (i, node, weight) in table {
        assert!(
            (nodes[i] / node - 1.0).abs() < 1e-13,
            "node {i}: {}",
            nodes[i]
        );
        assert!(
            (weights[i] / weight - 1.0).abs() < 1e-12,
            "weight {i}: {:e}",
            weights[i]
        );
    }
}

#[test]
fn hermite_rule_with_40_points() {
    let table = [
        (0, -8.09876113925085, 2.591043713847081e-29),
        (1, -7.411582531485469, 8.54405696377551e-25),
        (13, -2.293917141875083, 0.0018714968295979529),
        (20, 0.1745372145975824, 0.3386432774255892),
        (38, 7.411582531485469, 8.54405696377551e-25),
        (39, 8.09876113925085, 2.591043713847081e-29),
    ];
    let (nodes, weights) = rules::gauss_hermite(40).unwrap();
    for (i, node, weight) in table {
        assert!(
            (nodes[i] / node - 1.0).abs() < 1e-13,
            "node {i}: {}",
            nodes[i]
        );
        assert!(
            (weights[i] / weight - 1.0).abs() < 1e-12,
            "weight {i}: {:e}",
            weights[i]
        );
    }
}

#[test]
fn laguerre_rule_with_40_points() {
    let table = [
        (0, 0.035700394308888383, 0.08841210619034244),
        (1, 0.1881622831586985, 0.1768147390957223),
        (13, 11.807892294004585, 1.3116069073267784e-05),
        (20, 27.847480009168862, 2.305381544916822e-12),
        (38, 128.20184198825564, 2.5666336050123722e-55),
        (39, 142.28004446916, 2.7003609402170338e-61),
    ];
    let (nodes, weights) = rules::gauss_laguerre(40).unwrap();
    for (i, node, weight) in table {
        assert!(
            (nodes[i] / node - 1.0).abs() < 1e-13,
            "node {i}: {}",
            nodes[i]
        );
        assert!(
            (weights[i] / weight - 1.0).abs() < 1e-12,
            "weight {i}: {:e}",
            weights[i]
        );
    }
}

#[test]
fn integrals_with_the_general_legendre_rule() {
    let exact = 1.0_f64.exp() - 1.0;
    for n in [6, 7, 9, 11, 20, 33, 50, 200] {
        let one = gauss_legendre(|x: f64| x.exp(), 0.0, 1.0, n).unwrap();
        assert!((one - exact).abs() < 1e-13, "n = {n}: {one}");
        if n <= 20 {
            let ranges = [(0.0, 1.0), (0.0, 1.0)];
            let two = multi_gauss_legendre(|x| f64::exp(x[0] + x[1]), &ranges, n).unwrap();
            assert!((two - exact * exact).abs() < 1e-13, "n = {n}: {two}");
        }
    }
    let single = gauss_legendre(|x: f32| x.exp(), 0.0, 1.0, 12).unwrap();
    assert!((f64::from(single) - exact).abs() < 1e-6);
}

#[test]
fn rules_with_very_many_points() {
    // The outer weights are below the smallest positive number: they are 0, and nothing is NaN
    for n in [150, 400] {
        for (rule, second_moment) in [
            (PolynomialChaos::gauss_hermite(n), 1.0),
            (PolynomialChaos::gauss_laguerre(n), 2.0),
        ] {
            let moment = |power: i32| -> f64 {
                rule.0
                    .iter()
                    .zip(&rule.1)
                    .map(|(x, w)| w * x.powi(power))
                    .sum()
            };
            assert!((moment(0) - 1.0).abs() < 1e-11, "{n}: {}", moment(0));
            assert!(
                (moment(2) - second_moment).abs() < 1e-11,
                "{n}: {}",
                moment(2)
            );
        }
    }
}
