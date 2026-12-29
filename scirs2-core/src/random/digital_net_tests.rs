use super::*;
use rand::{rngs::StdRng, SeedableRng};

/// Quality parameter of the first `2^m` points of the coordinates: the smallest
/// `t` so that all elementary boxes with a volume of `2^(t-m)` hold `2^t` points
fn quality(net: &DigitalNet, coordinates: &[usize], m: u32) -> u32 {
    let points: Vec<Vec<u32>> = (0..1_u64 << m)
        .map(|n| coordinates.iter().map(|&d| net.digits(n, d)).collect())
        .collect();
    (0..=m)
        .find(|t| {
            let mut shape = vec![0; coordinates.len()];
            shapes_are_fair(&points, &mut shape, 0, m - t, *t)
        })
        .expect("t = m always holds")
}

fn shapes_are_fair(points: &[Vec<u32>], shape: &mut [u32], at: usize, rest: u32, t: u32) -> bool {
    if at + 1 == shape.len() {
        shape[at] = rest;
        let total: u32 = shape.iter().sum();
        let mut count = vec![0_u32; 1 << total];
        for p in points {
            let mut cell = 0_u64;
            for (&digits, &k) in p.iter().zip(shape.iter()) {
                cell = cell << k | u64::from(digits) >> (32 - k);
            }
            count[cell as usize] += 1;
        }
        return count.iter().all(|&c| c == 1 << t);
    }
    (0..=rest).all(|k| {
        shape[at] = k;
        shapes_are_fair(points, shape, at + 1, rest - k, t)
    })
}

#[test]
fn single_coordinates_are_stratified_in_all_dimensions() {
    let net = DigitalNet::sobol(400).expect("valid dimension");
    for d in 0..400 {
        assert_eq!(quality(&net, &[d], 8), 0, "coordinate {d}");
    }
}

#[test]
fn sobol_polynomials_are_distinct_and_the_largest_dimension_works() {
    let mut polynomials: Vec<u32> = SEARCHED.iter().map(|row| row.0).collect();
    for (polynomial, initial) in SEARCHED {
        assert!(is_primitive(polynomial, polynomial.ilog2()));
        assert_eq!(initial.len() as u32, polynomial.ilog2());
        for (k, m) in initial.iter().enumerate() {
            assert!(m % 2 == 1 && *m < 2 << k);
        }
    }
    polynomials.dedup();
    assert_eq!(polynomials.len(), 127);
    // 1, 1, 2, 2, 6, 6, 18, 16, 48: the number of primitive polynomials
    for (degree, count) in [
        (1, 1),
        (2, 1),
        (3, 2),
        (4, 2),
        (5, 6),
        (6, 6),
        (7, 18),
        (8, 16),
    ] {
        assert_eq!(
            polynomials.iter().filter(|p| p.ilog2() == degree).count(),
            count
        );
    }
    let largest = DigitalNet::sobol(MAX_SOBOL_DIMENSION).expect("largest dimension");
    assert_eq!(quality(&largest, &[MAX_SOBOL_DIMENSION - 1], 8), 0);
    assert!(DigitalNet::sobol(MAX_SOBOL_DIMENSION + 1).is_err());
    assert!(DigitalNet::sobol(0).is_err());
}

#[test]
fn plane_projections_of_the_sobol_sequence() {
    let net = DigitalNet::sobol(32).expect("valid dimension");
    let mut sum = 0;
    for i in 0..32 {
        for j in 0..i {
            let t = quality(&net, &[i, j], 8);
            assert!(t <= 5, "coordinates {i} and {j}: t = {t}");
            sum += t;
        }
    }
    // SciPy 1.16 (`qmc.Sobol`, the same count): 2.175 on average
    assert!(f64::from(sum) / 496.0 < 2.2, "{sum}");
}

#[test]
fn scrambling_keeps_the_net() {
    let plain = DigitalNet::sobol(5).expect("valid dimension");
    let mut rng = StdRng::seed_from_u64(1);
    let mut scrambled = plain.clone();
    scrambled.scramble(&mut rng);
    assert_ne!(plain, scrambled);
    for i in 0..5 {
        for j in 0..i {
            for m in 1..=9 {
                assert_eq!(
                    quality(&plain, &[i, j], m),
                    quality(&scrambled, &[i, j], m),
                    "coordinates {i} and {j}, m = {m}"
                );
            }
        }
    }
    assert_eq!(
        quality(&plain, &[0, 1, 2], 8),
        quality(&scrambled, &[0, 1, 2], 8)
    );
}

#[test]
fn niederreiter_sequence_reaches_its_bound() {
    // Degrees of the irreducible polynomials: 1, 1, 2, 3, 3, 4. The quality is
    // at most the sum of the degrees less the number of coordinates.
    let degrees = [1, 1, 2, 3, 3, 4];
    for triangular in [true, false] {
        let net = DigitalNet::niederreiter(6, triangular).expect("valid dimension");
        for coordinates in [
            &[0, 1][..],
            &[1, 2],
            &[0, 1, 2],
            &[3, 4],
            &[1, 2, 3],
            &[0, 5],
        ] {
            let bound: u32 = coordinates.iter().map(|&d| degrees[d] - 1).sum();
            for m in 2..=9 {
                let t = quality(&net, coordinates, m);
                assert!(t <= bound, "{coordinates:?}, m = {m}: {t} > {bound}");
            }
        }
        for d in 0..6 {
            let bound = if triangular { 0 } else { degrees[d] - 1 };
            assert!(quality(&net, &[d], 8) <= bound);
        }
    }
}

#[test]
fn gray_order_visits_the_same_points() {
    let net = DigitalNet::sobol(3).expect("valid dimension");
    let sorted = |points: Vec<Vec<f64>>| {
        let mut bits: Vec<Vec<u64>> = points
            .iter()
            .map(|p| p.iter().map(|x| x.to_bits()).collect())
            .collect();
        bits.sort();
        bits
    };
    assert_eq!(
        sorted((64..128).map(|n| net.point(n)).collect()),
        sorted((64..128).map(|n| net.gray_point(n)).collect())
    );
}
