use super::*;
use scirs2_core::ndarray::array;

/// The gradient of every parameter against central differences
fn check_gradient(name: &str, network: &dyn Network, mut parameters: Vec<Matrix>, horizon: usize) {
    let x = Matrix::from_shape_fn((3, 5), |(i, j)| ((i * 5 + j * 3) as f64).sin());
    let y = Matrix::from_shape_fn((3, horizon), |(i, j)| ((i * 2 + j) as f64).cos());
    let loss = |parameters: &[Matrix]| {
        let mut tape = Tape::new(parameters);
        // The same seed gives the same dropout.
        let mut rng = SmallRng::seed_from_u64(5);
        let output = network
            .forward(&mut tape, x.view(), Some(&mut rng))
            .expect("a result");
        let (loss, seed) = squared_error(tape.value(output), &y);
        (loss, tape.backward(output, seed, parameters.len()))
    };
    let (_, gradients) = loss(&parameters);
    assert!(gradients.iter().any(|g| g.iter().any(|x| x.abs() > 1e-3)));
    let step = 1e-5;
    for p in 0..parameters.len() {
        let count = parameters[p].len();
        for place in (0..count).step_by(count.div_ceil(7)) {
            let index = (place / parameters[p].ncols(), place % parameters[p].ncols());
            let old = parameters[p][index];
            parameters[p][index] = old + step;
            let above = loss(&parameters).0;
            parameters[p][index] = old - step;
            let below = loss(&parameters).0;
            parameters[p][index] = old;
            let expected = (above - below) / (2.0 * step);
            let found = gradients[p][index];
            assert!(
                (found - expected).abs() < 1e-7 + 1e-5 * expected.abs(),
                "{name}: {found} instead of {expected} at {index:?} of {p}"
            );
        }
    }
}

fn base(horizon: usize) -> NeuralConfig {
    NeuralConfig {
        lookback_window: 5,
        forecast_horizon: horizon,
        ..Default::default()
    }
}

#[test]
fn gradients_are_those_of_finite_differences() {
    for bidirectional in [false, true] {
        let config = LSTMConfig {
            base: base(2),
            num_layers: 2,
            hidden_size: 3,
            dropout: 0.2,
            bidirectional,
        };
        let mut parameters = Parameters::new(1);
        let network = Lstm::new(&config, &mut parameters).expect("a network");
        check_gradient("LSTM", &network, parameters.values, 2);
    }
    for (encoder, decoder) in [(1, 2), (2, 0), (0, 1)] {
        let config = TransformerConfig {
            base: base(3),
            d_model: 4,
            num_heads: 2,
            num_encoder_layers: encoder,
            num_decoder_layers: decoder,
            d_ff: 6,
            dropout: 0.1,
            use_positional_encoding: true,
        };
        let mut parameters = Parameters::new(2);
        let network = Transformer::new(&config, &mut parameters).expect("a network");
        check_gradient("Transformer", &network, parameters.values, 3);
    }
    for (generic, shared) in [(true, false), (false, false), (true, true), (false, true)] {
        let config = NBeatsConfig {
            base: base(4),
            num_stacks: 2,
            num_blocks_per_stack: 2,
            num_layers_per_block: 2,
            layer_width: 6,
            expansion_coefficient_dim: 3,
            share_weights_in_stack: shared,
            generic_architecture: generic,
        };
        let mut parameters = Parameters::new(3);
        let network = NBeats::new(&config, &mut parameters).expect("a network");
        check_gradient("N-BEATS", &network, parameters.values, 4);
    }
}

/// numpy: softmax(q k^T / sqrt(2)) v for each head
#[test]
fn attention_of_two_heads() {
    let none: [Matrix; 0] = [];
    let mut tape = Tape::new(&none);
    let q = tape.leaf(array![[1.0, 0.0, 0.5, -0.5]]);
    let k = tape.leaf(array![[1.0, 1.0, 0.0, 2.0], [-1.0, 0.5, 1.0, 0.0]]);
    let v = tape.leaf(array![[1.0, 2.0, 3.0, 4.0], [5.0, 6.0, 7.0, 8.0]]);
    let out = tape.attention((q, k, v), 1, 2);
    let expected = array![[
        1.7822812699721726,
        2.7822812699721724,
        5.971266739092772,
        6.971266739092772
    ]];
    assert!((&tape.value(out) - &expected)
        .iter()
        .all(|d| d.abs() < 1e-12));
}

#[test]
fn bases_of_the_interpretable_blocks() {
    assert_eq!(
        trend_basis(3, 4).row(2).to_vec(),
        [0.0, 0.0625, 0.25, 0.5625]
    );
    let basis = seasonality_basis(6);
    assert_eq!(basis.dim(), (5, 6));
    // Different frequencies are orthogonal.
    let products = basis.dot(&basis.t());
    for ((i, j), x) in products.indexed_iter() {
        let expected = match (i, j) {
            (0, 0) => 6.0,
            _ if i == j => 3.0,
            _ => 0.0,
        };
        assert!((x - expected).abs() < 1e-12, "{products}");
    }
    assert_eq!(seasonality_basis(1), array![[1.0]]);
}

/// Determinant of the first three rows and columns, divided by the cube of the size
fn volume(w: impl Fn(usize, usize) -> f64) -> f64 {
    let minor = |a: usize, b: usize| w(1, a) * w(2, b) - w(1, b) * w(2, a);
    let det = w(0, 0) * minor(1, 2) - w(0, 1) * minor(0, 2) + w(0, 2) * minor(0, 1);
    let squares: f64 = (0..9).map(|k| w(k / 3, k % 3).powi(2)).sum();
    det.abs() / squares.sqrt().powi(3)
}

/// The weights once were a matrix of the rank two, and tanh gave NaN for large arguments.
#[test]
fn weights_and_activation_of_the_dense_layer() {
    let mut parameters = Parameters::new(42);
    let layer = parameters.dense(5, 4);
    let found = volume(|i, j| parameters.values[layer.weights][[i, j]]);
    assert!(found > 1e-4, "{found}");
    let none: [Matrix; 0] = [];
    let mut tape = Tape::new(&none);
    let large = tape.leaf(array![[-800.0]]);
    let squashed = tape.tanh(large);
    assert_eq!(tape.value(squashed), array![[-1.0]]);
}
