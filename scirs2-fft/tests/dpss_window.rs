//! The first Slepian window, compared with `scipy.signal.windows.dpss(n, nw)` of length one.
//!
//! The window came from 200 steps of a power iteration, which finds the eigenvalue with the
//! largest absolute value (often a negative one) and rarely converges.

use scirs2_fft::stft_enhanced::dpss_window;

#[test]
fn agrees_with_scipy() {
    let cases = [
        (
            64,
            2.5,
            [
                0.0012289709940492685,
                0.01082397004858804,
                0.13694675697782843,
                0.2189945064542667,
            ],
        ),
        (
            200,
            4.0,
            [
                8.606914803896575e-06,
                6.673388065190702e-05,
                0.001452385935884691,
                0.1402479815634176,
            ],
        ),
    ];
    for (n, nw, expected) in cases {
        let window = dpss_window(n, nw).expect("valid parameters");
        for (i, value) in [0, 5, 20, n / 2].into_iter().zip(expected) {
            assert!(
                (window[i] - value).abs() < 1e-11,
                "n = {n}, {i}: {} {value}",
                window[i]
            );
        }
    }
}
