//! The unit the data are in has no influence on a condition number or on the refusal rule.
//!
//! `κ₁(2^k A) = κ₁(A)`, so a system that is accepted in ordinary units must be accepted, with
//! the same condition number bit for bit, when every entry of its matrix is multiplied by a
//! power of two — on both sides of the size (128 unknowns) where the inverse norm changes from
//! all columns of the inverse to a search over a few of them.
//!
//! These cases are the reproducers of a verification pass that found the opposite: the search
//! squared the scale of the inverse in an intermediate vector, so a tridiagonal matrix of
//! condition number 3 was refused as "numerically singular" at 129 unknowns for entries around
//! `1e-160` and `1e162` (in single precision: `1e-20` and `1e22`) while it was accepted at 128;
//! kriging in single precision was refused for a variance of `1e-24` at 130 points; a thin
//! plate spline was refused at 130 points for coordinates in units of `2^-260`.
//!
//! No reference table: the expected value of every scaled case is the value of the unscaled
//! case, and the condition number of the unscaled tridiagonal matrix is known to approach 3
//! from below (`‖A‖₁ = 6`, the row sums of the inverse tend to 1/2).

use scirs2_core::ndarray::{Array1, Array2};
use scirs2_interpolate::advanced::kriging::{CovarianceFunction, KrigingInterpolator};
use scirs2_interpolate::numerical_stability_modules::dense::{HouseholderQr, LuFactorization};
use scirs2_interpolate::numerical_stability_modules::norm_estimate::{
    inverse_one_norm_estimate, inverse_one_norm_lower_bound, one_norm_condition,
    EXACT_DIMENSION_LIMIT,
};
use scirs2_interpolate::{RbfKernel, ScatteredRbf};

/// `scale · tridiag(−1, 4, −1)` of order `n`: strictly diagonally dominant, `κ₁` just below 3.
fn tridiagonal_f64(n: usize, scale: f64) -> Array2<f64> {
    Array2::from_shape_fn((n, n), |(i, j)| {
        if i == j {
            4.0 * scale
        } else if i.abs_diff(j) == 1 {
            -scale
        } else {
            0.0
        }
    })
}

fn tridiagonal_f32(n: usize, scale: f32) -> Array2<f32> {
    Array2::from_shape_fn((n, n), |(i, j)| {
        if i == j {
            4.0 * scale
        } else if i.abs_diff(j) == 1 {
            -scale
        } else {
            0.0
        }
    })
}

/// The van der Corput sequence in base `base`: deterministic, well spread points.
fn van_der_corput(mut index: usize, base: usize) -> f64 {
    let mut value = 0.0;
    let mut scale = 1.0 / base as f64;
    while index > 0 {
        value += (index % base) as f64 * scale;
        index /= base;
        scale /= base as f64;
    }
    value
}

#[test]
fn a_well_conditioned_matrix_is_accepted_in_any_unit_on_both_sides_of_the_exact_limit() {
    for n in [
        EXACT_DIMENSION_LIMIT,
        EXACT_DIMENSION_LIMIT + 1,
        EXACT_DIMENSION_LIMIT + 2,
        200,
    ] {
        let (_, reference) = LuFactorization::factor_checked(&tridiagonal_f64(n, 1.0).view())
            .unwrap_or_else(|e| panic!("n = {n}, unit scale: {e}"));
        assert!(
            reference > 1.0 && reference <= 3.0 + 1e-6,
            "n = {n}: condition number {reference}"
        );
        for exponent in [-1000, -600, -200, -60, 60, 200, 600, 1000] {
            let scale = 2.0_f64.powi(exponent);
            let (_, condition) = LuFactorization::factor_checked(&tridiagonal_f64(n, scale).view())
                .unwrap_or_else(|e| panic!("n = {n}, scale 2^{exponent}: refused: {e}"));
            assert_eq!(
                condition.to_bits(),
                reference.to_bits(),
                "n = {n}, scale 2^{exponent}: {condition} against {reference}"
            );
        }

        let (_, reference) = LuFactorization::factor_checked(&tridiagonal_f32(n, 1.0).view())
            .unwrap_or_else(|e| panic!("f32, n = {n}, unit scale: {e}"));
        assert!(
            reference > 1.0 && reference <= 3.0 + 1e-6,
            "f32, n = {n}: condition number {reference}"
        );
        for exponent in [-120, -70, -30, 30, 70, 120] {
            let scale = 2.0_f32.powi(exponent);
            let (_, condition) = LuFactorization::factor_checked(&tridiagonal_f32(n, scale).view())
                .unwrap_or_else(|e| panic!("f32, n = {n}, scale 2^{exponent}: refused: {e}"));
            assert_eq!(
                condition.to_bits(),
                reference.to_bits(),
                "f32, n = {n}, scale 2^{exponent}: {condition} against {reference}"
            );
        }
    }
}

/// The search itself, on the multiples of the identity that it returned `+∞` for.
#[test]
fn the_search_follows_the_scale_of_the_inverse() {
    let n = EXACT_DIMENSION_LIMIT + 1;
    for factor in [1e-300_f64, 1e-200, 1e-150, 1.0, 1e150, 1e200, 1e300] {
        let scaled = |x: &[f64]| Ok(x.iter().map(|v| v * factor).collect::<Vec<f64>>());
        for (what, found) in [
            (
                "search",
                inverse_one_norm_lower_bound(n, scaled, scaled, &[0]).expect("closures"),
            ),
            (
                "dispatcher",
                inverse_one_norm_estimate(n, scaled, scaled, &[0]).expect("closures"),
            ),
        ] {
            assert!(
                (found / factor - 1.0).abs() <= 8.0 * f64::EPSILON,
                "{what}: inverse {factor:e} I of order {n}: found {found:e}"
            );
        }
        // the condition number of (1 / factor) I is 1 whatever the factor
        let condition =
            one_norm_condition(n, 1.0 / factor, scaled, scaled, &[0]).expect("closures");
        assert!(
            (condition - 1.0).abs() <= 8.0 * f64::EPSILON,
            "condition of {:e} I: {condition}",
            1.0 / factor
        );
    }
}

/// A matrix of subnormal entries: its inverse is not representable, its condition number is.
#[test]
fn a_matrix_of_subnormal_entries_has_a_condition_number() {
    let tiny = Array2::from_elem((1, 1), 1e-320_f64);
    let (_, condition) = LuFactorization::factor_checked(&tiny.view()).expect("1 x 1 system");
    // the right-hand side of the scaled solve is a subnormal number of 11 significant bits
    assert!((condition - 1.0).abs() < 1e-2, "condition {condition}");
    let tiny = Array2::from_elem((1, 1), 1e-44_f32);
    let (_, condition) = LuFactorization::factor_checked(&tiny.view()).expect("1 x 1 system");
    assert!((condition - 1.0).abs() < 0.2, "f32 condition {condition}");
}

#[test]
fn kriging_in_single_precision_does_not_depend_on_the_variance_scale() {
    for n in [EXACT_DIMENSION_LIMIT, 130, 200] {
        let points = Array2::from_shape_fn((n, 2), |(i, d)| {
            van_der_corput(i + 1, if d == 0 { 2 } else { 3 }) as f32
        });
        let values = Array1::from_shape_fn(n, |i| (points[[i, 0]] * 3.0).sin() + points[[i, 1]]);
        let fit = |sigma_sq: f32| {
            KrigingInterpolator::<f32>::new(
                &points.view(),
                &values.view(),
                CovarianceFunction::Exponential,
                sigma_sq,
                0.3,
                0.0,
                1.0,
            )
        };
        let reference = fit(1.0)
            .unwrap_or_else(|e| panic!("{n} points, variance 1: {e}"))
            .condition_number();
        assert!(
            reference.is_finite() && reference > 1.0,
            "{n} points: condition number {reference}"
        );
        for exponent in [-100, -80, -40, 40, 80, 100] {
            let model = fit(2.0_f32.powi(exponent))
                .unwrap_or_else(|e| panic!("{n} points, variance 2^{exponent}: refused: {e}"));
            assert_eq!(
                model.condition_number().to_bits(),
                reference.to_bits(),
                "{n} points, variance 2^{exponent}"
            );
        }
    }
}

/// The thin plate kernel `r² ln r` is not homogeneous, so the condition number changes with
/// the unit of the coordinates — but smoothly, not into a refusal at 129 unknowns.
#[test]
fn a_thin_plate_spline_is_fitted_in_any_coordinate_unit() {
    for n in [125usize, 126, 130, 160] {
        for exponent in [-300, -270, -260, 0, 260, 300] {
            let unit = 2.0_f64.powi(exponent);
            let points = Array2::from_shape_fn((n, 2), |(i, d)| {
                van_der_corput(i + 1, if d == 0 { 2 } else { 3 }) * unit
            });
            let values = Array1::from_shape_fn(n, |i| {
                let (x, y) = (points[[i, 0]] / unit, points[[i, 1]] / unit);
                (3.0 * x).sin() + y * y
            });
            let model = ScatteredRbf::new(&points, &values, RbfKernel::ThinPlateSpline, None)
                .unwrap_or_else(|e| panic!("{n} points, unit 2^{exponent}: refused: {e}"));
            let condition = model.condition_number();
            assert!(
                (1.0..1e12).contains(&condition),
                "{n} points, unit 2^{exponent}: condition number {condition:e}"
            );
        }
    }
}

/// A matrix of finite entries whose 1-norm is not representable — the column sums of
/// `s · tridiag(−1, 4, −1)` are `6 s` — has the condition number of the matrix in ordinary
/// units.  (A verification pass found it refused as "numerically singular" for `s = 4e307`,
/// in single precision `8e37`: the norm was formed as a number.)
#[test]
fn a_matrix_whose_one_norm_exceeds_the_range_has_its_condition_number() {
    for n in [
        5usize,
        EXACT_DIMENSION_LIMIT,
        EXACT_DIMENSION_LIMIT + 1,
        200,
    ] {
        let (_, reference) = LuFactorization::factor_checked(&tridiagonal_f64(n, 1.0).view())
            .unwrap_or_else(|e| panic!("n = {n}, unit scale: {e}"));
        // −s and 4 s are doubles, 6 s is not
        let s = 1.5 * 2.0_f64.powi(1021);
        assert!((4.0 * s).is_finite() && (6.0 * s).is_infinite());
        let (_, condition) = LuFactorization::factor_checked(&tridiagonal_f64(n, s).view())
            .unwrap_or_else(|e| panic!("n = {n}, s = {s:e}: refused: {e}"));
        assert!(
            (condition / reference - 1.0).abs() <= 1e-12,
            "n = {n}: {condition} against {reference}"
        );

        let (_, reference) = LuFactorization::factor_checked(&tridiagonal_f32(n, 1.0).view())
            .unwrap_or_else(|e| panic!("f32, n = {n}, unit scale: {e}"));
        let s = 1.5 * 2.0_f32.powi(125);
        assert!((4.0 * s).is_finite() && (6.0 * s).is_infinite());
        let (_, condition) = LuFactorization::factor_checked(&tridiagonal_f32(n, s).view())
            .unwrap_or_else(|e| panic!("f32, n = {n}, s = {s:e}: refused: {e}"));
        assert!(
            (condition / reference - 1.0).abs() <= 1e-4,
            "f32, n = {n}: {condition} against {reference}"
        );
    }
}

/// The Sylvester Hadamard matrix of order 8 times `s`: `κ₁ = 8`, and Gaussian elimination grows
/// its entries by a factor 8.
fn hadamard_8(s: f64) -> Array2<f64> {
    Array2::from_shape_fn(
        (8, 8),
        |(i, j)| {
            if (i & j).count_ones() % 2 == 0 {
                s
            } else {
                -s
            }
        },
    )
}

/// The elimination itself must not leave the range.  (A verification pass:
/// `[[1e308, 1e308], [1e308, −1e308]]` was accepted with the factor entry `u₂₂ = −∞` and a
/// condition number of 2, and its solve returned `[0.5, 0]` for `[0, 0.5]`; a 6 × 6 matrix of
/// entries `±1.2e308` was refused as numerically singular.)  A matrix whose largest entry is
/// within `1/ε` of an end of the range is factorized after division by a power of two.
#[test]
fn matrices_at_the_ends_of_the_range_are_factorized_and_solved() {
    let a = Array2::from_shape_vec((2, 2), vec![1e308, 1e308, 1e308, -1e308]).expect("shape");
    let (lu, condition) = LuFactorization::factor_checked(&a.view()).expect("condition 2");
    assert_eq!(condition, 2.0);
    assert_eq!(lu.scale(), 2.0_f64.powi(1023));
    assert!(lu.factors().iter().all(|v| v.is_finite()));
    for solution in [
        lu.solve(&Array1::from(vec![5e307, -5e307]).view())
            .expect("solve"),
        lu.solve_transposed(&Array1::from(vec![5e307, -5e307]).view())
            .expect("transposed solve"),
    ] {
        assert!(
            solution[0].abs() <= 1e-16 && (solution[1] - 0.5).abs() <= 1e-15,
            "{solution:?}"
        );
    }

    let (_, reference) =
        LuFactorization::factor_checked(&hadamard_8(1.0).view()).expect("unit scale");
    assert!((reference - 8.0).abs() <= 1e-12, "condition {reference}");
    // 1.2e308: growth 8 in the elimination; 2^-1070 (written as 2^-1022 · 2^-48): subnormal
    // entries; 1e200 and 1e-200: squares over- and underflow
    for s in [
        1.2e308,
        f64::MIN_POSITIVE * 2.0_f64.powi(-48),
        1e200,
        1e-200,
        1.0,
    ] {
        let matrix = hadamard_8(s);
        // the solution (1/8, ..., 1/8) has the right-hand side (s, 0, ..., 0)
        let rhs = Array1::from_shape_fn(8, |i| if i == 0 { s } else { 0.0 });
        let (lu, condition) = LuFactorization::factor_checked(&matrix.view())
            .unwrap_or_else(|e| panic!("s = {s:e}: refused: {e}"));
        assert!(
            (condition / reference - 1.0).abs() <= 1e-12,
            "s = {s:e}: condition {condition} against {reference}"
        );
        let x = lu.solve(&rhs.view()).expect("solve");
        let least_squares = HouseholderQr::factor(&matrix.view())
            .and_then(|qr| qr.solve(&rhs.view()))
            .unwrap_or_else(|e| panic!("s = {s:e}: QR: {e}"));
        for i in 0..8 {
            assert!(
                (x[i] - 0.125).abs() <= 1e-14,
                "s = {s:e}: LU solution {x:?}"
            );
            assert!(
                (least_squares[i] - 0.125).abs() <= 1e-14,
                "s = {s:e}: QR solution {least_squares:?}"
            );
        }
    }
    // an ordinary matrix is factorized as it is
    let (lu, _) = LuFactorization::factor_checked(&hadamard_8(3.0).view()).expect("ordinary");
    assert_eq!(lu.scale(), 1.0);
}

/// The solves keep the digits of every component and say so when a solution does not exist in
/// the type.  (The third verification pass, on the first form of the scaling: a right-hand
/// side was divided as a whole by the power of two of its largest entry, which turned
/// `[1.7e308, 1e-10]` into a solution with `1.000000083e-10`; a solution beyond the range came
/// back as `Ok([inf, inf])`; `apply_qt` overflowed for a representable product; an elimination
/// whose growth exceeded the margin of the scaling was refused; `solve_refined` returned NaN.)
#[test]
fn solves_keep_every_component_and_report_what_does_not_fit() {
    use scirs2_interpolate::error::InterpolateError;

    let identity = Array2::from_shape_vec((2, 2), vec![1.0, 0.0, 0.0, 1.0]).expect("shape");
    let upper = Array2::from_shape_vec((2, 2), vec![1.0, 1.0, 0.0, 1.0]).expect("shape");
    let lu = LuFactorization::factor(&identity.view()).expect("identity");
    let qr = HouseholderQr::factor(&identity.view()).expect("identity");
    let right_hand_sides: [[f64; 2]; 5] = [
        [1.7e308, 1e-10],
        [1e300, 1e-20],
        [5e292, 1e-30],
        [1e140, 1e-180],
        [1e-300, 5e-324],
    ];
    for rhs in right_hand_sides {
        let b = Array1::from(rhs.to_vec());
        for (what, x) in [
            ("LU", lu.solve(&b.view()).expect("solve")),
            (
                "LU transposed",
                lu.solve_transposed(&b.view()).expect("solve"),
            ),
            ("QR", qr.solve(&b.view()).expect("solve")),
        ] {
            // the reflections of the identity change signs only: exact in magnitude
            assert_eq!(
                x[0].abs().to_bits(),
                rhs[0].to_bits(),
                "{what}, {rhs:?}: {x:?}"
            );
            assert_eq!(
                x[1].abs().to_bits(),
                rhs[1].to_bits(),
                "{what}, {rhs:?}: {x:?}"
            );
        }
    }
    // coupled: x = [1.7e308 - 1e-10, 1e-10]
    let x = LuFactorization::factor(&upper.view())
        .and_then(|lu| lu.solve(&Array1::from(vec![1.7e308, 1e-10]).view()))
        .expect("upper triangular");
    assert_eq!((x[0], x[1]), (1.7e308, 1e-10));
    // single precision
    let identity32 = Array2::from_shape_vec((2, 2), vec![1.0_f32, 0.0, 0.0, 1.0]).expect("shape");
    let lu32 = LuFactorization::factor(&identity32.view()).expect("identity");
    for rhs in [[5e31_f32, 1e-10], [3e38, 1e-7], [1e13, 1e-30]] {
        let x = lu32
            .solve(&Array1::from(rhs.to_vec()).view())
            .expect("solve");
        assert_eq!((x[0], x[1]), (rhs[0], rhs[1]), "f32 {rhs:?}");
    }

    // a solution beyond the range is an error, and so is its inverse
    let tiny = 2.0_f64.powi(-1000) * 2.0_f64.powi(-60);
    let small = Array2::from_shape_vec((2, 2), vec![tiny, 0.5 * tiny, 0.25 * tiny, -1.5 * tiny])
        .expect("shape");
    let lu = LuFactorization::factor(&small.view()).expect("a matrix of subnormal entries");
    for outcome in [
        lu.solve(&Array1::from(vec![1.0, -0.5]).view()).map(|_| ()),
        lu.inverse().map(|_| ()),
    ] {
        assert!(
            matches!(outcome, Err(InterpolateError::Overflow { .. })),
            "expected Overflow, got {outcome:?}"
        );
    }
    // ... while a right-hand side of its own size is solved: (1, 1) solves (1.5, -1.25) tiny
    let x = lu
        .solve(&Array1::from(vec![1.5 * tiny, -1.25 * tiny]).view())
        .expect("solution of order one");
    assert!(
        (x[0] - 1.0).abs() <= 1e-12 && (x[1] - 1.0).abs() <= 1e-12,
        "{x:?}"
    );
    // neither the matrix nor the right-hand side is scaled, the solution is 2^1200
    let a = Array2::from_shape_vec(
        (2, 2),
        vec![1.0, 0.5, 0.25, -1.5]
            .into_iter()
            .map(|v| v * 2.0_f64.powi(-600))
            .collect(),
    )
    .expect("shape");
    let b = Array1::from(vec![2.0_f64.powi(600), -0.5 * 2.0_f64.powi(600)]);
    let lu = LuFactorization::factor(&a.view()).expect("factor");
    assert!(matches!(
        lu.solve(&b.view()),
        Err(InterpolateError::Overflow { .. })
    ));
    assert!(matches!(
        HouseholderQr::factor(&a.view()).and_then(|qr| qr.solve(&b.view())),
        Err(InterpolateError::Overflow { .. })
    ));

    // Q^T b of a vector next to the largest number: an orthogonal map keeps the length
    let tall = Array2::from_shape_vec((3, 2), vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0]).expect("shape");
    let qr = HouseholderQr::factor(&tall.view()).expect("QR");
    let qt_b = qr
        .apply_qt(&Array1::from(vec![1e308, 1e308, 1e308]).view())
        .expect("a representable product");
    let length = qt_b
        .iter()
        .map(|&v: &f64| (v / 1e308) * (v / 1e308))
        .sum::<f64>()
        .sqrt();
    assert!((length - 3.0_f64.sqrt()).abs() <= 1e-14, "{qt_b:?}");

    // growth 2^59 in the elimination of a matrix that is not scaled beforehand
    let n = 60;
    let wilkinson = |s: f64| {
        Array2::from_shape_fn((n, n), |(i, j)| {
            if i == j || j == n - 1 {
                s
            } else if i > j {
                -s
            } else {
                0.0
            }
        })
    };
    let (_, reference) =
        LuFactorization::factor_checked(&wilkinson(1.0).view()).expect("unit scale");
    assert!((reference - 60.0).abs() <= 1e-9, "condition {reference}");
    // powers of two: 2^970 is below the bound of the scaling, so the first elimination
    // overflows (2^970 · 2^59) and is repeated at order one; 2^980 and 2^-990 are scaled at once
    for exponent in [970, 980, -990] {
        let (_, condition) =
            LuFactorization::factor_checked(&wilkinson(2.0_f64.powi(exponent)).view())
                .unwrap_or_else(|e| panic!("2^{exponent}: refused: {e}"));
        assert_eq!(condition.to_bits(), reference.to_bits(), "2^{exponent}");
    }
    // the verifier's scale: accepted (with a factor that is not a power of two the solves of
    // this matrix carry the element growth 2^59 as rounding error, so only the order is checked)
    let (_, condition) = LuFactorization::factor_checked(&wilkinson(3e292).view())
        .unwrap_or_else(|e| panic!("3e292: refused: {e}"));
    assert!((30.0..1e6).contains(&condition), "condition {condition}");

    // refinement where the residual is not representable returns the plain solution
    let top = hadamard_8(2.0_f64.powi(1021));
    let rhs = Array1::from_shape_fn(8, |i| if i == 0 { 2.0_f64.powi(1021) } else { 0.0 });
    let lu = LuFactorization::factor(&top.view()).expect("factor");
    let refined = lu
        .solve_refined(&top.view(), &rhs.view(), 3)
        .expect("refined");
    for v in refined.iter() {
        assert!((v - 0.125).abs() <= 1e-14, "{refined:?}");
    }
    // ... and a matrix of subnormal entries is refined with the residual of the scaled system:
    // formed with the entries as they are, every product is a whole multiple of 2^-1074 and
    // the "refinement" replaced a correct solution by [0.48, 0.50, 0.03]
    let quantum = f64::from_bits(1);
    let entries = [37.0, -15.0, -9.0, -10.0, 10.0, -7.0, 13.0, -11.0, 9.0];
    let a = Array2::from_shape_vec((3, 3), entries.iter().map(|v| v * quantum).collect())
        .expect("shape");
    let b = Array1::from(vec![10.0 * quantum, 0.0, 0.0]);
    let lu = LuFactorization::factor(&a.view()).expect("factor");
    let plain = lu.solve(&b.view()).expect("solve");
    let refined = lu.solve_refined(&a.view(), &b.view(), 5).expect("refined");
    // the solution of the system in whole numbers, by Cramer's rule: 26, -2, -40 over 135.2 ...
    let whole = Array2::from_shape_vec((3, 3), entries.to_vec()).expect("shape");
    let expected = LuFactorization::factor(&whole.view())
        .and_then(|lu| lu.solve(&Array1::from(vec![10.0, 0.0, 0.0]).view()))
        .expect("the same system in ordinary units");
    for i in 0..3 {
        assert!(
            (plain[i] - expected[i]).abs() <= 1e-15 && (refined[i] - expected[i]).abs() <= 1e-15,
            "component {i}: plain {}, refined {}, expected {}",
            plain[i],
            refined[i],
            expected[i]
        );
    }
}
