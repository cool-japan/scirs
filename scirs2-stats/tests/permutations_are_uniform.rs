//! All orders of a random permutation have the same probability

use scirs2_core::ndarray::array;
use scirs2_stats::random::{permutation, permutation_int};
use std::collections::HashMap;

#[test]
fn all_six_orders_of_three_numbers() {
    let mut count: HashMap<Vec<usize>, u32> = HashMap::new();
    let mut fixed = 0;
    for seed in 0..6000 {
        let order = permutation_int(3, Some(seed)).expect("permutation");
        *count.entry(order.to_vec()).or_default() += 1;
        let pair = permutation(&array![1.0, 2.0].view(), Some(seed)).expect("permutation");
        fixed += u32::from(pair[0] == 1.0);
    }
    // Standard deviation of a count: 29
    assert_eq!(count.len(), 6, "{count:?}");
    assert!(count.values().all(|c| c.abs_diff(1000) < 150), "{count:?}");
    assert!(fixed.abs_diff(3000) < 200, "{fixed}");
}
