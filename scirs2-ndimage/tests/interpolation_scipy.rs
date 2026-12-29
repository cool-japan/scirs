//! References from SciPy 1.x (`scipy.ndimage`, and `RBFInterpolator` for the thin-plate spline). The
//! functions once interpolated linearly for every order above one, with coefficients of the spline that
//! were wrong, and `geometric_transform` and `thin_plate_spline_transform` returned their input.

use scirs2_core::ndarray::{array, Array, Array2, IxDyn};
use scirs2_ndimage::interpolation::{
    geometric_transform, map_coordinates, rotate, spline_filter, thin_plate_spline_transform,
    BoundaryMode, InterpolationOrder,
};
use scirs2_ndimage::scipy_compat;

#[rustfmt::skip]
const MAPPED: &[(usize, BoundaryMode, &[f64])] = &[
    (0, BoundaryMode::Constant, &[1.0, 1.0, 1.0, -1.0, 1.0, -1.0]),
    (0, BoundaryMode::Nearest, &[1.0, 1.0, 1.0, 3.0, 1.0, 1.0]),
    (0, BoundaryMode::Reflect, &[1.0, 1.0, 1.0, 3.0, 1.0, 1.0]),
    (0, BoundaryMode::Mirror, &[1.0, 1.0, 1.0, 2.0, 1.0, 9.0]),
    (0, BoundaryMode::Wrap, &[1.0, 1.0, 1.0, 5.0, 1.0, 2.0]),
    (1, BoundaryMode::Constant, &[3.22, 1.0, 1.0, -1.0, 3.48, -1.0]),
    (1, BoundaryMode::Nearest, &[3.22, 1.0, 1.0, 2.8, 3.48, 1.0]),
    (1, BoundaryMode::Reflect, &[3.22, 1.0, 1.0, 2.8, 3.48, 1.0]),
    (1, BoundaryMode::Mirror, &[3.22, 1.0, 1.0, 2.92, 3.48, 5.48]),
    (1, BoundaryMode::Wrap, &[3.22, 1.0, 1.0, 3.88, 3.48, 1.78]),
    (2, BoundaryMode::Constant, &[2.643416918768, 1.0, 1.0, -1.0, 2.289124705882, -1.0]),
    (2, BoundaryMode::Nearest, &[2.777438410627, 1.0, 1.0, 2.935962466429, 3.315303818005, 1.0]),
    (2, BoundaryMode::Reflect, &[2.799918092317, 1.0, 1.0, 2.833514035522, 3.474750328996, -1.990261791916]),
    (2, BoundaryMode::Mirror, &[2.643416918768, 1.0, 1.0, 3.300501960784, 2.289124705882, 6.418356638655]),
    (2, BoundaryMode::Wrap, &[2.776068965517, 1.0, 1.0, 4.444524137931, 3.002, 0.527595402299]),
    (3, BoundaryMode::Constant, &[2.587355028571, 1.0, 1.0, -1.0, 2.505232189286, -1.0]),
    (3, BoundaryMode::Nearest, &[2.846559520584, 1.0, 1.0, 2.870952866822, 3.611148956957, 1.0]),
    (3, BoundaryMode::Reflect, &[2.913372583732, 1.0, 1.0, 2.630969460014, 3.873508019139, -2.829284688995]),
    (3, BoundaryMode::Mirror, &[2.587355028571, 1.0, 1.0, 3.409951085714, 2.505232189286, 6.2673146]),
    (3, BoundaryMode::Wrap, &[2.827801272727, 1.0, 1.0, 4.211339636364, 3.272597386364, 0.238518181818]),
    (4, BoundaryMode::Constant, &[2.396701866785, 1.0, 1.0, -1.0, 2.380578333816, -1.0]),
    (4, BoundaryMode::Nearest, &[2.798332752184, 1.0, 1.0, 2.865253415319, 3.672316613534, 1.0]),
    (4, BoundaryMode::Reflect, &[2.936691054446, 1.0, 1.0, 2.498981605387, 4.055613781453, -3.640902249285]),
    (4, BoundaryMode::Mirror, &[2.396701866785, 1.0, 1.0, 3.505018016107, 2.380578333816, 6.338136525908]),
    (4, BoundaryMode::Wrap, &[2.781768932012, 1.0, 1.0, 4.151357218322, 3.26567878498, -0.114020793412]),
    (5, BoundaryMode::Constant, &[2.314031566079, 1.0, 1.0, -1.0, 2.391430764813, -1.0]),
    (5, BoundaryMode::Nearest, &[2.794274427765, 1.0, 1.0, 2.847728047064, 3.746782956567, 1.0]),
    (5, BoundaryMode::Reflect, &[2.990383613083, 1.0, 1.0, 2.39808581016, 4.19013317475, -4.078321499498]),
    (5, BoundaryMode::Mirror, &[2.314031566079, 1.0, 1.0, 3.537169362492, 2.391430764813, 6.321166727502]),
    (5, BoundaryMode::Wrap, &[2.770887940118, 1.0, 1.0, 4.05040972881, 3.31424839515, -0.300119752544]),
];

#[rustfmt::skip]
const FILTERED: &[(usize, &[f64])] = &[
    (2, &[0.98431372549, 4.647058823529, -2.580952380952, 8.667226890756, 3.606162464986, -2.707843137255, 1.323529411765, 11.909523809524, -2.266386554622, 2.603081232493, 12.105882352941, -3.117647058824, 5.457142857143, -2.539495798319, 15.265546218487, -3.339215686275, 9.617647058824, -0.652380952381, 17.268067226891, -8.784593837535]),
    (3, &[1.522619047619, 6.554761904762, -8.141666666667, 12.811904761905, 2.894047619048, -5.563095238095, 0.92619047619, 16.658333333333, -5.159523809524, 1.979761904762, 19.979761904762, -8.759523809524, 8.258333333333, -8.67380952381, 24.436904761905, -11.570238095238, 16.540476190476, -6.191666666667, 27.42619047619, -21.513095238095]),
    (4, &[3.499173049545, 9.736802790739, -18.72360999735, 20.176174815604, 1.923613215378, -11.97553370155, 1.344341378083, 24.337935283403, -8.999682640271, -0.624841311843, 38.037686556596, -22.342935109213, 16.289962893412, -23.043553693958, 44.854604521469, -31.95732345651, 33.787220310488, -20.179554777332, 49.783462213888, -49.554558095651]),
    (5, &[9.178843730338, 12.97306018715, -34.432177197802, 30.029000252411, 2.324246929003, -25.67402414912, 5.34251538242, 33.337396978022, -11.262158239563, -8.705440136594, 73.847984509665, -50.480101165479, 35.114526098901, -52.177179054301, 84.166095160665, -73.988981495369, 69.874348396278, -50.096668956044, 92.777437318008, -102.533339933203]),
];

/// Shape and elements
#[rustfmt::skip]
const TRANSFORMED: &[(&str, [usize; 2], &[f64])] = &[
    ("turned", [4, 5], &[0.0, 0.0, 3.898316684934, 2.875558020886, 0.0, 1.968911086754, 3.355290418778, 5.366025403784, 2.062177826491, 7.440226909317, 0.10288568297, 1.686619805605, 3.417468245269, 4.468911086754, 5.12676038879, 0.0, 3.802558883258, 3.947354790611, 0.0, 0.0]),
    ("turned, large", [6, 6], &[0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 3.621689222131, 0.0, 0.0, 0.0, 2.81934293241, 6.19660888748, 1.821459322985, 5.237171916477, 0.0, 0.0, 0.651866716811, 1.954852086317, 3.556558022831, 7.727642199632, 0.0, 0.0, 0.0, 3.773177313017, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]),
    ("quarter turn", [5, 4], &[4.0, 3.0, 8.0, 1.0, 5.0, 1.0, 2.0, 9.0, 2.0, 7.0, 4.0, 3.0, 3.0, 2.0, 1.0, 5.0, 1.0, 0.0, 6.0, 2.0]),
    ("zoom", [6, 4], &[1.0, 2.732804232804, 4.119047619048, 4.0, -0.1664, 3.849528042328, 3.666857142857, 2.8336, 1.0656, 3.825972486772, 2.27382010582, 4.0576, 5.4144, 1.735191534392, 1.523534391534, 7.9024, 4.6784, 2.48044021164, 4.876952380952, 5.1904, 2.0, 4.187830687831, 8.071428571429, 1.0]),
    ("shift", [4, 5], &[0.0, 0.0, 0.0, 0.0, 0.0, 3.437109375, 4.127790178571, 3.309151785714, 0.0, 0.0, 2.121337890625, 5.101178850446, 1.126290457589, 0.0, 0.0, 2.984521484375, 3.920026506696, 6.066231863839, 0.0, 0.0]),
    ("mapping", [4, 5], &[0.675, 2.946875, 2.66875, 4.5625, 3.675, -0.31520625, 2.9655875, 5.726271875, 2.021996875, 0.0, 1.266483928571, 2.632128571429, 6.176951785714, 0.494064285714, 0.0, 4.171848046875, 1.663342578125, 3.920934765625, 2.506043359375, 0.0]),
    ("thin plate", [4, 5], &[1.0, 2.56330398688, 2.60951114072, 4.643047197566, 4.0, 0.010450695931, 1.591532324598, 4.83539786561, 1.98795817958, 3.300682258561, 5.706198643001, 2.499787262951, 3.284484149052, 3.549437236072, 7.584415241862, 2.024662291105, 4.721537598292, 3.312815025977, 8.281035575207, 1.0]),
];

fn image() -> Array2<f64> {
    array![
        [1.0, 3.0, 2.0, 5.0, 4.0],
        [0.0, 2.0, 7.0, 1.0, 3.0],
        [6.0, 1.0, 4.0, 2.0, 8.0],
        [2.0, 5.0, 3.0, 9.0, 1.0]
    ]
}

fn close(name: &str, found: impl IntoIterator<Item = f64>, expected: &[f64]) {
    let found: Vec<f64> = found.into_iter().collect();
    assert_eq!(found.len(), expected.len(), "{name}");
    for (i, (x, y)) in found.iter().zip(expected).enumerate() {
        assert!((x - y).abs() < 1e-9, "{name}, element {i}: {x}, not {y}");
    }
}

fn check(name: &str, found: Array2<f64>) {
    let reference = TRANSFORMED.iter().find(|r| r.0 == name).expect("name");
    assert_eq!(found.shape(), reference.1, "{name}");
    close(name, found, reference.2);
}

#[test]
fn mapped_coordinates() {
    let places = array![
        [1.3, 0.0, 3.0, -0.6, 2.7, 3.4],
        [2.6, 0.0, 4.0, 1.2, 3.9, 4.7]
    ];
    for &(order, mode, expected) in MAPPED {
        let name = format!("order {order}, {mode:?}");
        let dynamic: Array<f64, IxDyn> = places.clone().into_dyn();
        let found = map_coordinates(
            &image(),
            &dynamic,
            Some(order),
            Some(mode),
            Some(-1.0),
            None,
        );
        close(&name, found.expect("map_coordinates"), expected);
        let mode = format!("{mode:?}").to_lowercase();
        let found = scipy_compat::map_coordinates(
            &image(),
            &places,
            Some(order),
            Some(&mode),
            Some(-1.0),
            None,
        );
        close(&name, found.expect("map_coordinates"), expected);
    }
}

#[test]
fn coefficients_of_splines() {
    for &(order, expected) in FILTERED {
        let found = spline_filter(&image(), Some(order)).expect("spline_filter");
        close(&format!("order {order}"), found, expected);
    }
    // A line, too: it was returned as it was
    let line = array![1.0_f64, 4.0, 2.0, 8.0];
    let found = spline_filter(&line, Some(3)).expect("spline_filter");
    for i in 1..3 {
        let value = (found[i - 1] + 4.0 * found[i] + found[i + 1]) / 6.0;
        assert!((value - line[i]).abs() < 1e-12);
    }
}

#[test]
fn transformations() {
    let a = image();
    let linear = Some(InterpolationOrder::Linear);
    let cubic = Some(InterpolationOrder::Cubic);
    let turned = rotate(&a, 30.0, None, None, linear, None, None, None);
    check("turned", turned.expect("rotate"));
    let turned = rotate(&a, 30.0, None, Some(true), cubic, None, None, None);
    check("turned, large", turned.expect("rotate"));
    let turned = scipy_compat::rotate(&a.view(), 90.0, None, None, None, None, None);
    check("quarter turn", turned.expect("rotate"));
    let larger = scipy_compat::zoom(&a, vec![1.5, 0.7], None, None, None, None);
    check("zoom", larger.expect("zoom"));
    let shifted = scipy_compat::shift(&a, vec![0.5, -1.25], None, None, None, None);
    check("shift", shifted.expect("shift"));

    let place = |i: &[usize]| {
        let (y, x) = (i[0] as f64, i[1] as f64);
        vec![0.5 * y + 0.25, x + 0.1 * y]
    };
    let mapped = geometric_transform(&a, place, None, cubic, None, None, None);
    check("mapping", mapped.expect("geometric_transform"));

    // Points as (x, y); the output has at `target` what the input has at `source`
    let source = array![[0.0, 0.0], [4.0, 0.0], [0.0, 3.0], [4.0, 3.0], [2.0, 1.5]];
    let target = array![[0.2, 0.1], [3.8, 0.0], [0.0, 2.9], [4.0, 3.0], [2.3, 1.2]];
    let nearest = Some(BoundaryMode::Nearest);
    let bent = thin_plate_spline_transform(&a, &source, &target, None, linear, nearest, None, None);
    check("thin plate", bent.expect("thin_plate_spline_transform"));
}

/// `scipy.ndimage.affine_transform(a, m, offset=(0.3, -0.2), output_shape=(3, 4), order=order)`
#[test]
#[rustfmt::skip]
fn affine_transform_like_scipy() {
    let a = image();
    let matrix = array![[0.9, 0.2], [-0.1, 0.8]];
    let cases: [(usize, [f64; 12]); 3] = [
        (1, [0.0, 1.7, 3.58, 5.48, 0.0, 2.0, 2.54, 4.32, 0.0, 3.76, 3.1, 3.3]),
        (3, [0.0, 1.366828571429, 4.335014628571, 6.038810514286, 0.0, 1.391417857143, 2.1155504,
            4.687279742857, 0.0, 4.370006971429, 3.056171428571, 2.9892]),
        (4, [0.0, 1.362272083339, 4.455878819716, 6.022754930578, 0.0, 1.284222540492,
            2.05629497919, 4.727701956411, 0.0, 4.453307384464, 3.048427421055, 2.967288254581]),
    ];
    for (order, expected) in cases {
        let found = scipy_compat::affine_transform(
            &a, &matrix, Some(vec![0.3, -0.2]), Some(vec![3, 4]), Some(order), None, None, None,
        )
        .expect("a valid matrix");
        assert_eq!(found.shape(), [3, 4]);
        close("affine", found, &expected);
    }
    // A singular matrix is a projection.
    let column = scipy_compat::affine_transform(
        &a, &array![[1.0, 0.0], [0.0, 0.0]], Some(vec![0.0, 2.0]), None, Some(1), None, None, None,
    )
    .expect("a valid matrix");
    for (row, value) in column.rows().into_iter().zip([2.0, 7.0, 4.0, 3.0]) {
        assert!(row.iter().all(|x| *x == value));
    }
}
