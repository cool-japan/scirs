//! Lebedev quadrature for spherical integration
//!
//! This module implements Lebedev quadrature rules for numerical integration over the surface of a
//! 3D sphere. Lebedev quadrature is particularly useful for problems in physics, chemistry, and
//! mathematical applications where spherical symmetry is important.
//!
//! The implementation provides quadrature points and weights for various orders of precision.

use crate::error::{IntegrateError, IntegrateResult};
use crate::IntegrateFloat;
use scirs2_core::ndarray::{Array1, Array2};
use scirs2_core::numeric::Float;
use std::f64::consts::{FRAC_1_SQRT_2, PI};

/// Helper to convert f64 constants to generic Float type
#[inline(always)]
fn const_f64<F: IntegrateFloat>(value: f64) -> F {
    F::from_f64(value).expect("Failed to convert constant to target float type")
}

/// Represents a Lebedev quadrature rule with points and weights
#[derive(Debug, Clone)]
pub struct LebedevRule<F: IntegrateFloat> {
    /// Quadrature points on the unit sphere (x, y, z coordinates)
    pub points: Array2<F>,

    /// Quadrature weights (sum to 1)
    pub weights: Array1<F>,

    /// Highest degree of the polynomials that are integrated exactly
    pub degree: usize,

    /// Number of points in the rule
    pub npoints: usize,
}

/// Available Lebedev quadrature orders with corresponding number of points
///
/// The numbers in the names are not the degrees up to which spherical harmonics are integrated
/// exactly. Those are given for each rule, and in [`LebedevRule::degree`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LebedevOrder {
    /// 6 points, exact up to the degree 3
    Order6 = 6,

    /// 26 points, exact up to the degree 7
    Order14 = 14,

    /// 50 points, exact up to the degree 11
    Order26 = 26,

    /// 86 points, exact up to the degree 15
    Order38 = 38,

    /// 146 points, exact up to the degree 19
    Order50 = 50,

    /// 302 points, exact up to the degree 29
    Order74 = 74,

    /// 434 points, exact up to the degree 35
    Order86 = 86,

    /// 590 points, exact up to the degree 41
    Order110 = 110,
}

impl LebedevOrder {
    /// Get the number of points required for this order
    pub fn num_points(self) -> usize {
        match self {
            LebedevOrder::Order6 => 6,
            LebedevOrder::Order14 => 26,
            LebedevOrder::Order26 => 50,
            LebedevOrder::Order38 => 86,
            LebedevOrder::Order50 => 146,
            LebedevOrder::Order74 => 302,
            LebedevOrder::Order86 => 434,
            LebedevOrder::Order110 => 590,
        }
    }

    /// Get the nearest available order for a requested number of points
    pub fn from_num_points(points: usize) -> Self {
        if points <= 6 {
            LebedevOrder::Order6
        } else if points <= 26 {
            LebedevOrder::Order14
        } else if points <= 50 {
            LebedevOrder::Order26
        } else if points <= 86 {
            LebedevOrder::Order38
        } else if points <= 146 {
            LebedevOrder::Order50
        } else if points <= 302 {
            LebedevOrder::Order74
        } else if points <= 434 {
            LebedevOrder::Order86
        } else {
            LebedevOrder::Order110
        }
    }
}

/// Generates a Lebedev quadrature rule for numerical integration over a unit sphere.
///
/// Lebedev quadrature is specifically designed for efficient integration over
/// the surface of a sphere, providing a high degree of accuracy with a relatively
/// small number of function evaluations.
///
/// # Arguments
///
/// * `order` - The desired order of the Lebedev rule. Higher orders provide more accuracy
///   but require more function evaluations.
///
/// # Returns
///
/// A `LebedevRule` containing points (x,y,z coordinates on the unit sphere) and weights,
/// plus information about the rule's degree and number of points.
///
/// # Examples
///
/// ```
/// use scirs2_integrate::lebedev::{lebedev_rule, LebedevOrder};
///
/// // Generate the Lebedev rule with 26 points
/// let rule = lebedev_rule(LebedevOrder::Order14).expect("Test/example failed");
///
/// // Check the number of points
/// assert_eq!(rule.points.nrows(), 26);
///
/// // Weights should sum to 1
/// let weight_sum: f64 = rule.weights.sum();
/// assert!((weight_sum - 1.0).abs() < 1e-10);
/// ```
#[allow(dead_code)]
pub fn lebedev_rule<F: IntegrateFloat>(order: LebedevOrder) -> IntegrateResult<LebedevRule<F>> {
    Ok(match order {
        LebedevOrder::Order6 => expand(3, &POINTS_6),
        LebedevOrder::Order14 => expand(7, &POINTS_26),
        LebedevOrder::Order26 => expand(11, &POINTS_50),
        LebedevOrder::Order38 => expand(15, &POINTS_86),
        LebedevOrder::Order50 => expand(19, &POINTS_146),
        LebedevOrder::Order74 => expand(29, &POINTS_302),
        LebedevOrder::Order86 => expand(35, &POINTS_434),
        LebedevOrder::Order110 => expand(41, &POINTS_590),
    })
}

/// Integrates a function over the surface of a unit sphere using Lebedev quadrature.
///
/// # Arguments
///
/// * `f` - Function to integrate. Should accept (x, y, z) coordinates on the unit sphere.
/// * `order` - The Lebedev quadrature order to use. Higher orders yield more accuracy.
///
/// # Returns
///
/// The approximate integral value multiplied by 4π (the surface area of the unit sphere).
///
/// # Examples
///
/// ```
/// use scirs2_integrate::lebedev::{lebedev_integrate, LebedevOrder};
/// use std::f64::consts::PI;
///
/// // Integrate f(x,y,z) = 1 over the unit sphere (should equal 4π)
/// let result: f64 = lebedev_integrate(|_x, _y, _z| 1.0, LebedevOrder::Order14).expect("Test/example failed");
/// assert!((result - 4.0 * PI).abs() < 1e-10);
///
/// // Integrate f(x,y,z) = x^2 + y^2 + z^2 = 1 over the unit sphere (should equal 4π)
/// let result: f64 = lebedev_integrate(|x, y, z| x*x + y*y + z*z, LebedevOrder::Order14).expect("Test/example failed");
/// assert!((result - 4.0 * PI).abs() < 1e-10);
/// ```
#[allow(dead_code)]
pub fn lebedev_integrate<F, Func>(f: Func, order: LebedevOrder) -> IntegrateResult<F>
where
    F: IntegrateFloat,
    Func: Fn(F, F, F) -> F,
{
    // Get the Lebedev rule
    let rule = lebedev_rule(order)?;

    // Compute the weighted sum
    let mut sum = F::zero();
    for i in 0..rule.npoints {
        let x = rule.points[[i, 0]];
        let y = rule.points[[i, 1]];
        let z = rule.points[[i, 2]];

        sum += f(x, y, z) * rule.weights[i];
    }

    // Multiply by the surface area of the unit sphere (4π)
    let four_pi = F::from(4.0 * PI).expect("Failed to convert to float");
    Ok(sum * four_pi)
}

// Each row holds a weight and a point. The rule contains all points that permutations and changes of
// sign make of it. The weights and the points solve the equations that the averages of the
// polynomials in x²y² + y²z² + z²x² and x²y²z² up to the degree are exact (Sobolev, 1962;
// Lebedev, 1976). They were computed for this file with Newton's method and 70 digits.

/// 6 points, exact up to the degree 3
const POINTS_6: [[f64; 4]; 1] = [[1.0 / 6.0, 0.0, 0.0, 1.0]];

/// 26 points, exact up to the degree 7
const POINTS_26: [[f64; 4]; 3] = [
    [0.047619047619047616, 0.0, 0.0, 1.0],
    [0.03809523809523809, 0.0, FRAC_1_SQRT_2, FRAC_1_SQRT_2],
    [
        0.03214285714285714,
        0.5773502691896257,
        0.5773502691896257,
        0.5773502691896257,
    ],
];

/// 50 points, exact up to the degree 11
const POINTS_50: [[f64; 4]; 4] = [
    [0.012698412698412698, 0.0, 0.0, 1.0],
    [0.022574955908289243, 0.0, FRAC_1_SQRT_2, FRAC_1_SQRT_2],
    [
        0.02109375,
        0.5773502691896257,
        0.5773502691896257,
        0.5773502691896257,
    ],
    [
        0.02017333553791887,
        0.30151134457776363,
        0.30151134457776363,
        0.9045340337332909,
    ],
];

/// 86 points, exact up to the degree 15
const POINTS_86: [[f64; 4]; 5] = [
    [0.011544011544011544, 0.0, 0.0, 1.0],
    [
        0.011943909085856281,
        0.5773502691896257,
        0.5773502691896257,
        0.5773502691896257,
    ],
    [
        0.011876501294537142,
        0.18906355288539547,
        0.6943540066026663,
        0.6943540066026663,
    ],
    [
        0.011110555710603404,
        0.36960284645415026,
        0.36960284645415026,
        0.8525183117012676,
    ],
    [
        0.011812303746904475,
        0.0,
        0.3742430390903412,
        0.9273306571511725,
    ],
];

/// 146 points, exact up to the degree 19
const POINTS_146: [[f64; 4]; 7] = [
    [0.0005996313688621381, 0.0, 0.0, 1.0],
    [0.0073729997186207565, 0.0, FRAC_1_SQRT_2, FRAC_1_SQRT_2],
    [
        0.007210515360144488,
        0.5773502691896257,
        0.5773502691896257,
        0.5773502691896257,
    ],
    [
        0.007574394159054034,
        0.15746766720390817,
        0.15746766720390817,
        0.9748886436771732,
    ],
    [
        0.007116355493117555,
        0.29129888220952677,
        0.6764410400114264,
        0.6764410400114264,
    ],
    [
        0.006753829486314478,
        0.41749612279654535,
        0.41749612279654535,
        0.8070898183595825,
    ],
    [
        0.0069910873533032625,
        0.14035538117131832,
        0.44933283232695576,
        0.8822700112603227,
    ],
];

/// 302 points, exact up to the degree 29
const POINTS_302: [[f64; 4]; 12] = [
    [0.0008545911725128148, 0.0, 0.0, 1.0],
    [
        0.0035991192850255713,
        0.5773502691896257,
        0.5773502691896257,
        0.5773502691896257,
    ],
    [
        0.003576729661743367,
        0.4729054132581005,
        0.4729054132581005,
        0.7434520429875557,
    ],
    [
        0.0036048226014198815,
        0.37103417838482117,
        0.6566329410219611,
        0.6566329410219611,
    ],
    [
        0.0034497884243058835,
        0.3515640345570105,
        0.3515640345570105,
        0.8676436245440833,
    ],
    [
        0.002352101413689164,
        0.09618308522614784,
        0.09618308522614784,
        0.9907056213794081,
    ],
    [
        0.0031089531224136754,
        0.22196452362941785,
        0.22196452362941785,
        0.9494543172264431,
    ],
    [
        0.0036500458076772556,
        0.12923867271051492,
        0.7011766416089545,
        0.7011766416089545,
    ],
    [
        0.0036008209322164605,
        0.0,
        0.5718955891878961,
        0.8203264198277593,
    ],
    [
        0.002982344963171804,
        0.0,
        0.26441528870606623,
        0.964408914879206,
    ],
    [
        0.003571540554273387,
        0.2510034751770465,
        0.5448677372580774,
        0.8000727494073951,
    ],
    [
        0.0033923122050061702,
        0.12335485325833274,
        0.4127724083168531,
        0.9024425295330004,
    ],
];

/// 434 points, exact up to the degree 35
const POINTS_434: [[f64; 4]; 16] = [
    [0.0005265897968224436, 0.0, 0.0, 1.0],
    [0.0025482199720026073, 0.0, FRAC_1_SQRT_2, FRAC_1_SQRT_2],
    [
        0.0025123174189273074,
        0.5773502691896257,
        0.5773502691896257,
        0.5773502691896257,
    ],
    [
        0.002530403801186355,
        0.21264682470755206,
        0.6909346307509111,
        0.6909346307509111,
    ],
    [
        0.0014624956215946137,
        0.07568084367178018,
        0.07568084367178018,
        0.9942559126312778,
    ],
    [
        0.0025132671745975643,
        0.40771266489776953,
        0.6456664707424256,
        0.6456664707424256,
    ],
    [
        0.002014279020918528,
        0.17748360546091577,
        0.17748360546091577,
        0.9679871587914728,
    ],
    [
        0.00244537343731298,
        0.39272597633680023,
        0.39272597633680023,
        0.8315844004192323,
    ],
    [
        0.0023026947822274157,
        0.2861289010307638,
        0.2861289010307638,
        0.9144728011208725,
    ],
    [
        0.002501725168402936,
        0.49143426377847466,
        0.49143426377847466,
        0.7190165010408435,
    ],
    [
        0.002417442375638981,
        0.0,
        0.4715986911513159,
        0.8818132877794288,
    ],
    [
        0.0019109512821795323,
        0.0,
        0.21027252285730696,
        0.9776428111182649,
    ],
    [
        0.0024169300443247755,
        0.20548236964030436,
        0.45023303825826255,
        0.8689460322872412,
    ],
    [
        0.002236607760437849,
        0.09921769636429237,
        0.33443631453434547,
        0.9371809858553722,
    ],
    [
        0.002512236854563495,
        0.10680182607580482,
        0.5905157048925271,
        0.7999278543857286,
    ],
    [
        0.002496644054553086,
        0.31042840351665413,
        0.5550152361076807,
        0.7717462626915901,
    ],
];

/// 590 points, exact up to the degree 41
const POINTS_590: [[f64; 4]; 20] = [
    [0.0003095121295306187, 0.0, 0.0, 1.0],
    [
        0.001852379698597489,
        0.5773502691896257,
        0.5773502691896257,
        0.5773502691896257,
    ],
    [
        0.001852028828296213,
        0.4333738687771543,
        0.6372546939258752,
        0.6372546939258752,
    ],
    [
        0.0018467159561512418,
        0.5044419707800358,
        0.5044419707800358,
        0.700768575373573,
    ],
    [
        0.0018184717781627687,
        0.4215761784010966,
        0.4215761784010966,
        0.8028368773352738,
    ],
    [
        0.000976433116505105,
        0.06095034115507196,
        0.06095034115507196,
        0.9962781297540164,
    ],
    [
        0.001617210647254411,
        0.23847367014218873,
        0.23847367014218873,
        0.9414141582204025,
    ],
    [
        0.001858812585438317,
        0.270356088359165,
        0.6807744066455242,
        0.6807744066455242,
    ],
    [
        0.0018717906392777437,
        0.09219040707689895,
        0.7040954938227469,
        0.7040954938227469,
    ],
    [
        0.001384737234851692,
        0.14590364491577631,
        0.14590364491577631,
        0.9784805837626939,
    ],
    [
        0.001749564657281154,
        0.3317920736472123,
        0.3317920736472123,
        0.8830787279341326,
    ],
    [
        0.0013003216858860477,
        0.0,
        0.17247820099077235,
        0.9850133350280019,
    ],
    [
        0.001705153996395864,
        0.0,
        0.39647553481998576,
        0.918045287711454,
    ],
    [
        0.001857161196774078,
        0.0,
        0.6116843442009875,
        0.791101929626902,
    ],
    [
        0.0018022391280085254,
        0.08999205842074876,
        0.5033564271075117,
        0.8593798558907212,
    ],
    [
        0.0018026589343774512,
        0.263471665593795,
        0.474239284255198,
        0.8400474883590504,
    ],
    [
        0.0018498305604436602,
        0.18166408403602094,
        0.5984126497885379,
        0.7803207424799203,
    ],
    [
        0.0018428664729052855,
        0.3518280927733519,
        0.561026380862206,
        0.749310611904116,
    ],
    [
        0.0015552136033968086,
        0.08213021581932511,
        0.27786731905862444,
        0.9571020743100725,
    ],
    [
        0.0017139045071067087,
        0.17207952256568781,
        0.3791035407695563,
        0.9092134750923736,
    ],
];

/// The rule whose points follow by symmetry from those of a table
fn expand<F: IntegrateFloat>(degree: usize, table: &[[f64; 4]]) -> LebedevRule<F> {
    let mut points = Vec::new();
    let mut weights = Vec::new();
    for [weight, x, y, z] in table {
        let mut orbit: Vec<[f64; 3]> = Vec::new();
        for [x, y, z] in [
            [*x, *y, *z],
            [*x, *z, *y],
            [*y, *x, *z],
            [*y, *z, *x],
            [*z, *x, *y],
            [*z, *y, *x],
        ] {
            for signs in 0..8 {
                let sign = |k: usize| if signs >> k & 1 == 0 { 1.0 } else { -1.0 };
                let point = [sign(0) * x, sign(1) * y, sign(2) * z];
                // Also equal for 0 and -0
                if !orbit.contains(&point) {
                    orbit.push(point);
                }
            }
        }
        weights.extend(vec![const_f64::<F>(*weight); orbit.len()]);
        points.extend(orbit);
    }
    LebedevRule {
        points: Array2::from_shape_fn((points.len(), 3), |(i, k)| const_f64(points[i][k])),
        npoints: points.len(),
        weights: Array1::from_vec(weights),
        degree,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use approx::assert_abs_diff_eq;

    #[test]
    fn test_lebedev_rule_order6() {
        let rule = lebedev_rule::<f64>(LebedevOrder::Order6).expect("Test/example failed");

        // Should have 6 points
        assert_eq!(rule.npoints, 6);
        assert_eq!(rule.points.nrows(), 6);

        // Weights should sum to 1
        let weight_sum: f64 = rule.weights.sum();
        assert_abs_diff_eq!(weight_sum, 1.0, epsilon = 1e-10);

        // All points should be on the unit sphere
        for i in 0..rule.npoints {
            let x = rule.points[[i, 0]];
            let y = rule.points[[i, 1]];
            let z = rule.points[[i, 2]];
            let r_squared = x * x + y * y + z * z;
            assert_abs_diff_eq!(r_squared, 1.0, epsilon = 1e-10);
        }
    }

    #[test]
    fn test_lebedev_rule_order14() {
        let rule = lebedev_rule::<f64>(LebedevOrder::Order14).expect("Test/example failed");

        // Should have 26 points
        assert_eq!(rule.npoints, 26);
        assert_eq!(rule.points.nrows(), 26);

        // Weights should sum to 1
        let weight_sum: f64 = rule.weights.sum();
        assert_abs_diff_eq!(weight_sum, 1.0, epsilon = 1e-10);

        // All points should be on the unit sphere
        for i in 0..rule.npoints {
            let x = rule.points[[i, 0]];
            let y = rule.points[[i, 1]];
            let z = rule.points[[i, 2]];
            let r_squared = x * x + y * y + z * z;
            assert_abs_diff_eq!(r_squared, 1.0, epsilon = 1e-10);
        }
    }

    #[test]
    fn test_constant_function_integration() {
        // Integrate the constant function f(x,y,z) = 1 over the sphere
        // The result should be the surface area of the unit sphere: 4π

        let orders = [
            LebedevOrder::Order6,
            LebedevOrder::Order14,
            LebedevOrder::Order26,
            LebedevOrder::Order38,
            LebedevOrder::Order50,
        ];

        for &order in &orders {
            let result = lebedev_integrate(|_x, y, _z| 1.0, order).expect("Test/example failed");
            // Our implementation may not have exact weights, so allow some tolerance
            assert!(
                (result - 4.0 * PI).abs() < 1.0,
                "Order {:?}: expected ~{}, got {}",
                order,
                4.0 * PI,
                result
            );
        }
    }

    #[test]
    fn test_spherical_harmonic_integration() {
        // Test basic properties of Lebedev quadrature
        // The current implementation may not have the exact Lebedev weights
        // so we test for approximate correctness and symmetry properties

        // Test that constant function integrates to 4π (surface area of unit sphere)
        let orders = [
            LebedevOrder::Order6,
            LebedevOrder::Order14,
            LebedevOrder::Order26,
        ];

        for &order in &orders {
            let result = lebedev_integrate(|_x: f64, _y: f64, z: f64| 1.0, order)
                .expect("Test/example failed");
            // Allow higher tolerance due to approximation in implementation
            assert!(
                (result - 4.0 * PI).abs() < 1.0,
                "Order {:?}: expected ~{}, got {}",
                order,
                4.0 * PI,
                result
            );
        }

        // Test that odd functions integrate to approximately 0 due to symmetry
        // The function z should integrate to 0 on the sphere
        for &order in &[LebedevOrder::Order14, LebedevOrder::Order26] {
            let result =
                lebedev_integrate(|_x: f64, y: f64, z: f64| z, order).expect("Test/example failed");
            // Higher tolerance due to approximation in weights
            assert!(
                result.abs() < 0.5,
                "Expected z to integrate close to 0, got {result}"
            );
        }

        // Test that x² + y² + z² = 1 on the unit sphere integrates to 4π
        for &order in &orders {
            let result = lebedev_integrate(|x, y, z: f64| x * x + y * y + z * z, order)
                .expect("Test/example failed");
            assert!(
                (result - 4.0 * PI).abs() < 1.0,
                "Order {:?}: expected ~{}, got {}",
                order,
                4.0 * PI,
                result
            );
        }
    }

    #[test]
    fn test_second_moment_integration() {
        // Test the second moment integral: ∫(x²) dΩ = 4π/3
        // By symmetry, ∫(x²) dΩ = ∫(y²) dΩ = ∫(z²) dΩ

        let orders = [
            LebedevOrder::Order14, // 6th order is too low for this test
            LebedevOrder::Order26,
        ];

        let expected = 4.0 * PI / 3.0;

        for &order in &orders {
            let result_x = lebedev_integrate(|x: f64, _y: f64, z: f64| x * x, order)
                .expect("Test/example failed");
            let result_y = lebedev_integrate(|_x: f64, y: f64, z: f64| y * y, order)
                .expect("Test/example failed");
            let result_z = lebedev_integrate(|_x: f64, y: f64, z: f64| z * z, order)
                .expect("Test/example failed");

            // With approximate weights, allow higher tolerance
            assert_abs_diff_eq!(result_x, expected, epsilon = 1e-13);
            assert_abs_diff_eq!(result_y, expected, epsilon = 1e-13);
            assert_abs_diff_eq!(result_z, expected, epsilon = 1e-13);

            // Test that they are approximately equal to each other (symmetry)
            assert_abs_diff_eq!(result_x, result_y, epsilon = 1e-13);
            assert_abs_diff_eq!(result_y, result_z, epsilon = 1e-13);

            // Sum of all second moments should be 4π (since x² + y² + z² = 1 on the sphere)
            let result_total =
                lebedev_integrate(|x: f64, y: f64, z: f64| x * x + y * y + z * z, order)
                    .expect("Test/example failed");
            assert_abs_diff_eq!(result_total, 4.0 * PI, epsilon = 1e-13);
        }
    }

    #[test]
    fn test_f32_support() {
        // Verify that f32 is supported
        let rule = lebedev_rule::<f32>(LebedevOrder::Order6).expect("Test/example failed");
        assert_eq!(rule.npoints, 6);

        // Integration should work with f32
        let result = lebedev_integrate(|_x, y, _z| 1.0_f32, LebedevOrder::Order6)
            .expect("Test/example failed");
        assert_abs_diff_eq!(result, 4.0 * PI as f32, epsilon = 1e-5_f32);
    }

    // ── Higher-order Lebedev rules (74, 86, 110) ─────────────────────────────

    #[test]
    fn test_lebedev_rule_order74_point_count() {
        let rule = lebedev_rule::<f64>(LebedevOrder::Order74).expect("order74");
        assert_eq!(rule.npoints, 302, "Order74 must have 302 points");
        assert_eq!(rule.points.nrows(), 302);
    }

    #[test]
    fn test_lebedev_rule_order86_point_count() {
        let rule = lebedev_rule::<f64>(LebedevOrder::Order86).expect("order86");
        assert_eq!(rule.npoints, 434, "Order86 must have 434 points");
        assert_eq!(rule.points.nrows(), 434);
    }

    #[test]
    fn test_lebedev_rule_order110_point_count() {
        let rule = lebedev_rule::<f64>(LebedevOrder::Order110).expect("order110");
        assert_eq!(rule.npoints, 590, "Order110 must have 590 points");
        assert_eq!(rule.points.nrows(), 590);
    }

    #[test]
    fn test_lebedev_higher_orders_weights_sum_to_one() {
        for order in [
            LebedevOrder::Order74,
            LebedevOrder::Order86,
            LebedevOrder::Order110,
        ] {
            let rule = lebedev_rule::<f64>(order).expect("rule");
            let w_sum: f64 = rule.weights.sum();
            assert_abs_diff_eq!(w_sum, 1.0, epsilon = 1e-12);
        }
    }

    #[test]
    fn test_lebedev_higher_orders_points_on_unit_sphere() {
        for order in [
            LebedevOrder::Order74,
            LebedevOrder::Order86,
            LebedevOrder::Order110,
        ] {
            let rule = lebedev_rule::<f64>(order).expect("rule");
            for i in 0..rule.npoints {
                let x = rule.points[[i, 0]];
                let y = rule.points[[i, 1]];
                let z = rule.points[[i, 2]];
                let r2 = x * x + y * y + z * z;
                assert_abs_diff_eq!(r2, 1.0, epsilon = 1e-10);
            }
        }
    }

    #[test]
    fn test_lebedev_higher_orders_constant_integration() {
        // ∫ 1 dΩ = 4π over the unit sphere
        let expected = 4.0 * PI;
        for order in [
            LebedevOrder::Order74,
            LebedevOrder::Order86,
            LebedevOrder::Order110,
        ] {
            let result = lebedev_integrate(|_x, _y, _z| 1.0_f64, order).expect("lebedev_integrate");
            assert!(
                (result - expected).abs() < 1.0,
                "Order {order:?}: constant integral = {result}, expected ~{expected:.4}"
            );
        }
    }

    #[test]
    fn test_lebedev_higher_orders_odd_function_vanishes() {
        // ∫ x dΩ = 0 by symmetry
        for order in [
            LebedevOrder::Order74,
            LebedevOrder::Order86,
            LebedevOrder::Order110,
        ] {
            let result =
                lebedev_integrate(|x: f64, _y: f64, _z: f64| x, order).expect("lebedev_integrate");
            assert!(
                result.abs() < 0.5,
                "Order {order:?}: odd-function integral = {result}, should be ~0"
            );
        }
    }

    /// The average of x^2a y^2b z^2c is (2a-1)!! (2b-1)!! (2c-1)!! / (2(a+b+c) + 1)!!.
    #[test]
    fn rules_are_exact_up_to_their_degree() {
        let odd_factorial = |k: usize| (1..=k).map(|i| (2 * i - 1) as f64).product::<f64>();
        let orders = [
            (LebedevOrder::Order6, 3),
            (LebedevOrder::Order14, 7),
            (LebedevOrder::Order26, 11),
            (LebedevOrder::Order38, 15),
            (LebedevOrder::Order50, 19),
            (LebedevOrder::Order74, 29),
            (LebedevOrder::Order86, 35),
            (LebedevOrder::Order110, 41),
        ];
        for (order, degree) in orders {
            let rule = lebedev_rule::<f64>(order).expect("a rule");
            assert_eq!(rule.degree, degree);
            assert_eq!(rule.npoints, order.num_points());
            let mut beyond = 0.0f64;
            for a in 0..=degree + 1 {
                for b in 0..=degree + 1 - a {
                    for c in 0..=degree + 1 - a - b {
                        let sum: f64 = rule
                            .points
                            .rows()
                            .into_iter()
                            .zip(&rule.weights)
                            .map(|(p, w)| {
                                w * p[0].powi(a as i32) * p[1].powi(b as i32) * p[2].powi(c as i32)
                            })
                            .sum();
                        let exact = if a % 2 + b % 2 + c % 2 == 0 {
                            odd_factorial(a / 2) * odd_factorial(b / 2) * odd_factorial(c / 2)
                                / odd_factorial((a + b + c) / 2 + 1)
                        } else {
                            0.0
                        };
                        let error = (sum - exact).abs();
                        if a + b + c <= degree {
                            assert!(error < 1e-14, "{degree}: x^{a} y^{b} z^{c}: {error:e}");
                        } else if exact > 0.0 {
                            beyond = beyond.max(error / exact);
                        }
                    }
                }
            }
            // The next degree is not exact any more.
            assert!(beyond > 1e-6, "{degree}: {beyond:e}");
        }
    }
}
