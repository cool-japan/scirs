//! Alignment of embeddings, compared with `scipy.linalg.orthogonal_procrustes`

use scirs2_text::embeddings::crosslingual::{
    align_embeddings, AlignmentMethod, CrossLingualConfig,
};

#[test]
fn procrustes_agrees_with_scipy() {
    let expected = [
        [
            -0.002803389799499465,
            0.03319283394316329,
            0.08209955817590298,
            0.996067286546333,
        ],
        [
            0.9494819145448568,
            0.26490034802834744,
            0.16707734583795905,
            -0.019926366312926876,
        ],
        [
            -0.28308086030844953,
            0.9538705444263669,
            0.09157344833760805,
            -0.0401312168060475,
        ],
        [
            -0.13543065194000126,
            -0.13732088648500831,
            0.9782428771090663,
            -0.07643550245438156,
        ],
    ];
    let x: Vec<Vec<f64>> = (0..20)
        .map(|i| {
            (0..4)
                .map(|j| (1.1 * (i * i) as f64 + 0.9 * (j * j * i) as f64).sin())
                .collect()
        })
        .collect();
    let y: Vec<Vec<f64>> = (0..20)
        .map(|i| {
            (0..4)
                .map(|j| (0.7 * (i * (j + 1)) as f64).cos() + x[i][(j + 1) % 4])
                .collect()
        })
        .collect();
    let pairs: Vec<_> = (0..20).map(|i| (i, i)).collect();
    let config = CrossLingualConfig {
        alignment: AlignmentMethod::Procrustes,
        ..Default::default()
    };
    // The rotation does not depend on the unit of the vectors
    for unit in [1.0, 1e-6, 1e6] {
        let scaled = |rows: &[Vec<f64>]| -> Vec<Vec<f64>> {
            let row = |row: &Vec<f64>| row.iter().map(|v| v * unit).collect();
            rows.iter().map(row).collect()
        };
        let w = align_embeddings(&scaled(&x), &scaled(&y), &pairs, &config)
            .expect("twenty pairs")
            .w;
        for (value, expected) in w.iter().flatten().zip(expected.iter().flatten()) {
            assert!((value - expected).abs() < 1e-12, "{unit}: {w:?}");
        }
    }
}
