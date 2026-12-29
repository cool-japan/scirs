//! Discrepancy of point sets in the unit cube
//!
//! The discrepancy measures how far the share of the points in a box
//! `[0, x_1) x ... x [0, x_d)` is from the volume of the box.

use ::ndarray::ArrayView2;

/// Work (number of visited points) up to which [`star_discrepancy`] is exact
const EXACT_WORK: f64 = 2.0e8;

/// Star discrepancy of the points in the rows of a matrix
///
/// The largest difference, over all boxes with a corner in the origin, between
/// the share of the points in the box and its volume.
///
/// The second value is `true` if the first one is exact. The exact value takes
/// about `n^d` steps. If these are more than 200 million, the function returns
/// the largest difference that an ascent from 64 points of the set finds: a lower
/// bound, with `false`.
///
/// The result is `(1.0, true)` for a matrix without rows or columns.
pub fn star_discrepancy(points: &ArrayView2<f64>) -> (f64, bool) {
    let (n, d) = points.dim();
    if n == 0 || d == 0 {
        return (1.0, true);
    }
    if (n as f64 + 1.0).powi(d as i32 - 1) * n as f64 <= EXACT_WORK {
        let mut order: Vec<usize> = (0..n).collect();
        order.sort_by(|&a, &b| points[[a, d - 1]].total_cmp(&points[[b, d - 1]]));
        let mut worst = 0.0;
        exact(points, 0, &order, 1.0, &vec![true; n], &mut worst);
        (worst, true)
    } else {
        (lower_bound(points), false)
    }
}

/// Visit all corners `x` with coordinates of the points (or 1). `inside` holds
/// the points with `p_j <= x_j` for the coordinates chosen so far; `open` tells
/// for them whether `p_j < x_j` in all of these.
fn exact(
    points: &ArrayView2<f64>,
    coordinate: usize,
    inside: &[usize],
    volume: f64,
    open: &[bool],
    worst: &mut f64,
) {
    let (n, d) = points.dim();
    if coordinate + 1 == d {
        *worst = worst.max(sweep(points, coordinate, inside, volume, open).0);
        return;
    }
    let mut corners: Vec<f64> = (0..n).map(|i| points[[i, coordinate]]).collect();
    corners.push(1.0);
    corners.sort_by(f64::total_cmp);
    corners.dedup();
    let mut next = Vec::with_capacity(inside.len());
    let mut next_open = Vec::with_capacity(inside.len());
    for corner in corners {
        next.clear();
        next_open.clear();
        for (&i, &is_open) in inside.iter().zip(open) {
            if points[[i, coordinate]] <= corner {
                next.push(i);
                next_open.push(is_open && points[[i, coordinate]] < corner);
            }
        }
        exact(
            points,
            coordinate + 1,
            &next,
            volume * corner,
            &next_open,
            worst,
        );
    }
}

/// Largest difference over the corners in one coordinate, with the corner
/// `inside` must be sorted by the coordinate.
fn sweep(
    points: &ArrayView2<f64>,
    coordinate: usize,
    inside: &[usize],
    volume: f64,
    open: &[bool],
) -> (f64, f64) {
    let n = points.nrows() as f64;
    let (mut open_count, mut closed_count) = (0_usize, 0_usize);
    let mut best = (0.0, 1.0);
    let mut start = 0;
    while start < inside.len() {
        let corner = points[[inside[start], coordinate]];
        let mut end = start;
        while end < inside.len() && points[[inside[end], coordinate]] == corner {
            end += 1;
        }
        closed_count += end - start;
        let box_volume = volume * corner;
        let gap = (closed_count as f64 / n - box_volume).max(box_volume - open_count as f64 / n);
        if gap > best.0 {
            best = (gap, corner);
        }
        open_count += open[start..end].iter().filter(|&&is_open| is_open).count();
        start = end;
    }
    let gap = volume - open_count as f64 / n;
    if gap > best.0 {
        best = (gap, 1.0);
    }
    best
}

fn lower_bound(points: &ArrayView2<f64>) -> f64 {
    let (n, d) = points.dim();
    let orders: Vec<Vec<usize>> = (0..d)
        .map(|j| {
            let mut order: Vec<usize> = (0..n).collect();
            order.sort_by(|&a, &b| points[[a, j]].total_cmp(&points[[b, j]]));
            order
        })
        .collect();
    let mut worst: f64 = 0.0;
    let starts = n.min(63);
    for start in 0..=starts {
        // The last start is the whole cube: it leads to the single coordinates.
        let mut corner: Vec<f64> = if start == starts {
            vec![1.0; d]
        } else {
            points.row(start * n / starts).to_vec()
        };
        let mut reached = 0.0;
        for _ in 0..20 {
            let before = reached;
            for j in 0..d {
                let mut inside = Vec::new();
                let mut open = Vec::new();
                for &i in &orders[j] {
                    let mut others = (0..d).filter(|&k| k != j);
                    if others.all(|k| points[[i, k]] <= corner[k]) {
                        inside.push(i);
                        open.push((0..d).all(|k| k == j || points[[i, k]] < corner[k]));
                    }
                }
                let volume = (0..d).filter(|&k| k != j).map(|k| corner[k]).product();
                let (gap, at) = sweep(points, j, &inside, volume, &open);
                if gap > reached {
                    reached = gap;
                    corner[j] = at;
                }
            }
            if reached <= before {
                break;
            }
        }
        worst = worst.max(reached);
    }
    worst
}

/// Star discrepancy in the L2 norm, with Warnock's formula
///
/// The square root of the mean, over all boxes with a corner in the origin, of
/// the squared difference between the share of the points in the box and its
/// volume. The result is infinite for a matrix without rows.
pub fn l2_star_discrepancy(points: &ArrayView2<f64>) -> f64 {
    let (n, d) = points.dim();
    if n == 0 {
        return f64::INFINITY;
    }
    let single: f64 = points
        .rows()
        .into_iter()
        .map(|p| p.iter().map(|x| 1.0 - x * x).product::<f64>())
        .sum();
    let mut pairs = 0.0;
    for (i, p) in points.rows().into_iter().enumerate() {
        pairs += p.iter().map(|x| 1.0 - x).product::<f64>();
        for q in points.rows().into_iter().skip(i + 1) {
            pairs += 2.0
                * p.iter()
                    .zip(q)
                    .map(|(x, y)| 1.0 - x.max(*y))
                    .product::<f64>();
        }
    }
    let n = n as f64;
    let squared =
        3.0_f64.powi(-(d as i32)) - 2.0_f64.powi(1 - d as i32) / n * single + pairs / (n * n);
    squared.max(0.0).sqrt()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::random::digital_net::DigitalNet;
    use ::ndarray::{array, Array2};

    fn sobol(n: usize, d: usize) -> Array2<f64> {
        let net = DigitalNet::sobol(d).expect("valid dimension");
        Array2::from_shape_fn((n, d), |(i, j)| net.point(i as u64)[j])
    }

    /// Values of a Python program that visits all corners with NumPy, and of
    /// `scipy.stats.qmc.discrepancy(method="L2-star")`
    #[test]
    fn values_of_independent_programs() {
        let ties = array![[0.1, 0.5], [0.7, 0.5], [1.0, 0.2]];
        for (points, star, l2) in [
            (sobol(10, 1), 0.175, 0.095_470_326_978_246_4),
            (sobol(50, 2), 0.079_306_640_625, 0.023_121_881_933_466_547),
            (sobol(20, 3), 0.233_789_062_5, 0.058_535_425_353_741_885),
            (ties, 0.5, 0.153_659_074_288_214_85),
        ] {
            let (value, is_exact) = star_discrepancy(&points.view());
            assert!(is_exact && (value - star).abs() < 1e-14, "{value}");
            assert!((l2_star_discrepancy(&points.view()) - l2).abs() < 1e-14);
        }
    }

    #[test]
    fn lower_bound_is_close_to_the_exact_value() {
        for (n, d) in [(50, 2), (300, 2), (60, 3), (100, 3)] {
            let points = sobol(n, d);
            let (value, is_exact) = star_discrepancy(&points.view());
            assert!(is_exact);
            let bound = lower_bound(&points.view());
            assert!(
                bound <= value + 1e-14 && bound > 0.8 * value,
                "{bound} {value}"
            );
        }
    }
}
