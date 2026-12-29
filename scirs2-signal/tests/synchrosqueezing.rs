//! Synchrosqueezing against its definition: the frequency of tones and the way back
use scirs2_signal::synchrosqueezing::*;
use std::f64::consts::PI;

fn tone(n: usize, frequency: f64, fs: f64) -> Vec<f64> {
    let angle = |i: usize| 2.0 * PI * frequency * i as f64 / fs;
    (0..n).map(|i| 0.8 * (angle(i) + 0.4).cos()).collect()
}

#[test]
fn inverse_gives_the_tone_back() {
    for (frequency, fs) in [
        (440.0, 8000.0),
        (880.0, 8000.0),
        (2000.0, 8000.0),
        (0.1, 1.0),
    ] {
        for voices in [8, 16, 32] {
            let x = tone(2048, frequency, fs);
            let sst = cwt_synchrosqueeze(&x, voices, None, Some(fs), None).expect("transform");
            let y = synchrosqueeze_invert(&sst.mapv(|c| c.re), voices).expect("inverse");
            let error = (500..1500).map(|i| (x[i] - y[i]).abs()).fold(0.0, f64::max);
            assert!(error < 0.01, "{frequency} of {fs}, {voices}: {error:.1e}");
        }
    }
}

#[test]
fn frequencies_of_tones() {
    let fs = 8000.0;
    for frequency in [440.0, 1230.0, 3000.0] {
        // Column of the squeezed transform in the middle: all of it in the bin of the tone
        let x = tone(1024, frequency, fs);
        let window: Vec<f64> = (0..256)
            .map(|i| (PI * i as f64 / 255.0).sin().powi(2))
            .collect();
        let sst = stft_synchrosqueeze(&x, &window, 64, None, fs, Some(1e-3)).expect("transform");
        let column = sst.column(sst.ncols() / 2);
        let bin = (frequency * 256.0 / fs).round() as usize;
        let share = column[bin] / column.sum();
        assert!(share > 0.99, "{frequency}: {share}");

        let sst = cwt_synchrosqueeze(&x, 16, None, Some(fs), Some(1e-6)).expect("transform");
        let column = sst.column(512).mapv(|c| c.norm());
        let (low, high) = (3800.0 / 16.0, 3800.0);
        let bin = (frequency - low) / (high - low) * (column.len() - 1) as f64;
        let share = column[bin.round() as usize] / column.sum();
        assert!(share > 0.99, "{frequency}: {share}");
    }
}
