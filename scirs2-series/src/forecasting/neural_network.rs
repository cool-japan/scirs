//! The networks behind [`super::neural`] and their training
//!
//! A [`Tape`] records the operations of a forward pass over matrices, and its
//! [`Tape::backward`] gives the gradient of every parameter (reverse accumulation). The networks
//! are trained with Adam on the mean squared error.
//!
//! * LSTM: Hochreiter & Schmidhuber (1997), with the forget gate of Gers et al. (2000)
//! * Transformer: Vaswani et al. (2017), with the normalization before each sublayer of
//!   Xiong et al. (2020)
//! * N-BEATS: Oreshkin et al. (2020)
//! * Adam: Kingma & Ba (2015)

use scirs2_core::ndarray::{concatenate, s, Array2, ArrayView2, Axis, CowArray, Ix2, Zip};
use scirs2_core::random::rngs::SmallRng;
use scirs2_core::random::{RngExt, SeedableRng, SliceRandom};
use std::f64::consts::PI;
use std::fmt::Debug;

use super::neural::{LSTMConfig, NBeatsConfig, NeuralConfig, TransformerConfig};
use crate::error::{Result, TimeSeriesError};

type Matrix = Array2<f64>;
/// Index of a value on the tape
type Node = usize;

fn invalid(message: impl Into<String>) -> TimeSeriesError {
    TimeSeriesError::InvalidInput(message.into())
}

// ---------------------------------------------------------------------------
// Automatic differentiation
// ---------------------------------------------------------------------------

enum Op {
    Leaf,
    MatMul(Node, Node),
    Add(Node, Node),
    /// Adds a matrix of one row to every row.
    AddRow(Node, Node),
    Sub(Node, Node),
    Mul(Node, Node),
    Mask(Node, Matrix),
    Tanh(Node),
    Sigmoid(Node),
    Relu(Node),
    /// Some adjacent columns from the given one on
    Columns(Node, usize),
    /// Two matrices side by side
    Beside(Node, Node),
    /// Every `step`-th row, from the last of the first `step` rows on
    LastRows(Node, usize),
    LayerNorm {
        input: Node,
        gain: Node,
        bias: Node,
    },
    Attention {
        query: Node,
        key: Node,
        value: Node,
        batch: usize,
        /// Attention weights for each item of the batch and each head
        weights: Vec<Matrix>,
    },
}

const NORM_EPSILON: f64 = 1e-5;

/// Values of a forward pass. The first ones are the parameters.
pub(super) struct Tape<'a> {
    values: Vec<CowArray<'a, f64, Ix2>>,
    ops: Vec<Op>,
}

impl<'a> Tape<'a> {
    pub(super) fn new(parameters: &'a [Matrix]) -> Self {
        Self {
            values: parameters.iter().map(CowArray::from).collect(),
            ops: parameters.iter().map(|_| Op::Leaf).collect(),
        }
    }

    pub(super) fn value(&self, node: Node) -> ArrayView2<'_, f64> {
        self.values[node].view()
    }

    fn push(&mut self, value: Matrix, op: Op) -> Node {
        self.values.push(CowArray::from(value));
        self.ops.push(op);
        self.ops.len() - 1
    }

    pub(super) fn leaf(&mut self, value: Matrix) -> Node {
        self.push(value, Op::Leaf)
    }

    fn matmul(&mut self, a: Node, b: Node) -> Node {
        let value = self.values[a].dot(&self.values[b]);
        self.push(value, Op::MatMul(a, b))
    }

    fn add(&mut self, a: Node, b: Node) -> Node {
        let value = &self.values[a] + &self.values[b];
        self.push(value, Op::Add(a, b))
    }

    fn add_row(&mut self, a: Node, row: Node) -> Node {
        let value = &self.values[a] + &self.values[row];
        self.push(value, Op::AddRow(a, row))
    }

    fn sub(&mut self, a: Node, b: Node) -> Node {
        let value = &self.values[a] - &self.values[b];
        self.push(value, Op::Sub(a, b))
    }

    fn mul(&mut self, a: Node, b: Node) -> Node {
        let value = &self.values[a] * &self.values[b];
        self.push(value, Op::Mul(a, b))
    }

    pub(super) fn tanh(&mut self, a: Node) -> Node {
        let value = self.values[a].mapv(f64::tanh);
        self.push(value, Op::Tanh(a))
    }

    fn sigmoid(&mut self, a: Node) -> Node {
        let value = self.values[a].mapv(|x| 1.0 / (1.0 + (-x).exp()));
        self.push(value, Op::Sigmoid(a))
    }

    fn relu(&mut self, a: Node) -> Node {
        let value = self.values[a].mapv(|x| x.max(0.0));
        self.push(value, Op::Relu(a))
    }

    fn columns(&mut self, a: Node, start: usize, count: usize) -> Node {
        let value = self.values[a]
            .slice(s![.., start..start + count])
            .to_owned();
        self.push(value, Op::Columns(a, start))
    }

    fn beside(&mut self, a: Node, b: Node) -> Result<Node> {
        let value = concatenate(Axis(1), &[self.value(a), self.value(b)])
            .map_err(|e| TimeSeriesError::ComputationError(e.to_string()))?;
        Ok(self.push(value, Op::Beside(a, b)))
    }

    fn last_rows(&mut self, a: Node, step: usize) -> Node {
        let value = self.values[a].slice(s![step - 1..;step, ..]).to_owned();
        self.push(value, Op::LastRows(a, step))
    }

    /// Dropout (Srivastava et al. 2014); the kept values grow, so that the mean stays. Without a
    /// generator, which is the case outside of the training, it does nothing.
    fn dropout(&mut self, a: Node, rate: f64, rng: &mut Option<&mut SmallRng>) -> Node {
        let Some(rng) = rng.as_mut().filter(|_| rate > 0.0) else {
            return a;
        };
        let mask = Matrix::from_shape_simple_fn(self.values[a].raw_dim(), || {
            if rng.random::<f64>() < rate {
                0.0
            } else {
                1.0 / (1.0 - rate)
            }
        });
        let value = &self.values[a] * &mask;
        self.push(value, Op::Mask(a, mask))
    }

    /// Each row with the mean zero and the variance one
    fn normalized(&self, input: Node) -> (Matrix, Vec<f64>) {
        let mut value = self.values[input].to_owned();
        let deviations = value
            .rows_mut()
            .into_iter()
            .map(|mut row| {
                let n = row.len() as f64;
                let mean = row.sum() / n;
                let variance = row.iter().map(|x| (x - mean).powi(2)).sum::<f64>() / n;
                let deviation = (variance + NORM_EPSILON).sqrt();
                row.mapv_inplace(|x| (x - mean) / deviation);
                deviation
            })
            .collect();
        (value, deviations)
    }

    fn layer_norm(&mut self, input: Node, gain: Node, bias: Node) -> Node {
        let value = self.normalized(input).0 * &self.values[gain] + &self.values[bias];
        self.push(value, Op::LayerNorm { input, gain, bias })
    }

    /// Scaled dot-product attention of several heads. The rows are the tokens of all items of the
    /// batch, one item after the other; each head has its own part of the columns.
    fn attention(
        &mut self,
        (query, key, value): (Node, Node, Node),
        batch: usize,
        heads: usize,
    ) -> Node {
        let width = self.values[query].ncols() / heads;
        let queries = self.values[query].nrows() / batch;
        let keys = self.values[key].nrows() / batch;
        let mut output = Matrix::zeros(self.values[query].raw_dim());
        let mut weights = Vec::with_capacity(batch * heads);
        for item in 0..batch {
            for head in 0..heads {
                let of_queries = part(item, queries, head, width);
                let of_keys = part(item, keys, head, width);
                let k = self.values[key].slice(of_keys);
                let mut scores = self.values[query].slice(of_queries).dot(&k.t());
                for mut row in scores.rows_mut() {
                    row /= (width as f64).sqrt();
                    let max = row.fold(f64::NEG_INFINITY, |a, &b| a.max(b));
                    row.mapv_inplace(|x| (x - max).exp());
                    let sum = row.sum();
                    row /= sum;
                }
                output
                    .slice_mut(of_queries)
                    .assign(&scores.dot(&self.values[value].slice(of_keys)));
                weights.push(scores);
            }
        }
        self.push(
            output,
            Op::Attention {
                query,
                key,
                value,
                batch,
                weights,
            },
        )
    }

    /// Gradients of the first `count` values of the tape, which are the parameters, if that of the
    /// node `output` is `seed`
    pub(super) fn backward(&self, output: Node, seed: Matrix, count: usize) -> Vec<Matrix> {
        let mut gradients: Vec<Option<Matrix>> = self.values.iter().map(|_| None).collect();
        gradients[output] = Some(seed);
        for node in (count..=output).rev() {
            let Some(gradient) = gradients[node].take() else {
                continue;
            };
            self.propagate(node, gradient, &mut |to, part| match &mut gradients[to] {
                Some(sum) => *sum += &part,
                empty => *empty = Some(part),
            });
        }
        gradients.truncate(count);
        gradients
            .into_iter()
            .zip(&self.values)
            .map(|(gradient, value)| gradient.unwrap_or_else(|| Matrix::zeros(value.raw_dim())))
            .collect()
    }

    fn propagate(&self, node: Node, gradient: Matrix, add: &mut dyn FnMut(Node, Matrix)) {
        let zeros = |of: Node| Matrix::zeros(self.values[of].raw_dim());
        let row_of = |sum: &Matrix| sum.sum_axis(Axis(0)).insert_axis(Axis(0));
        match &self.ops[node] {
            Op::Leaf => {}
            Op::MatMul(a, b) => {
                add(*a, gradient.dot(&self.values[*b].t()));
                add(*b, self.values[*a].t().dot(&gradient));
            }
            Op::Add(a, b) => {
                add(*a, gradient.clone());
                add(*b, gradient);
            }
            Op::AddRow(a, row) => {
                add(*row, row_of(&gradient));
                add(*a, gradient);
            }
            Op::Sub(a, b) => {
                add(*b, -&gradient);
                add(*a, gradient);
            }
            Op::Mul(a, b) => {
                add(*a, &gradient * &self.values[*b]);
                add(*b, gradient * &self.values[*a]);
            }
            Op::Mask(a, mask) => add(*a, gradient * mask),
            Op::Tanh(a) => {
                let mut gradient = gradient;
                Zip::from(&mut gradient)
                    .and(&self.values[node])
                    .for_each(|g, y| *g *= 1.0 - y * y);
                add(*a, gradient);
            }
            Op::Sigmoid(a) => {
                let mut gradient = gradient;
                Zip::from(&mut gradient)
                    .and(&self.values[node])
                    .for_each(|g, y| *g *= y * (1.0 - y));
                add(*a, gradient);
            }
            Op::Relu(a) => {
                let mut gradient = gradient;
                Zip::from(&mut gradient)
                    .and(&self.values[node])
                    .for_each(|g, &y| *g = if y > 0.0 { *g } else { 0.0 });
                add(*a, gradient);
            }
            Op::Columns(a, start) => {
                let mut whole = zeros(*a);
                whole
                    .slice_mut(s![.., *start..start + gradient.ncols()])
                    .assign(&gradient);
                add(*a, whole);
            }
            Op::Beside(a, b) => {
                let (left, right) = gradient.view().split_at(Axis(1), self.values[*a].ncols());
                add(*a, left.to_owned());
                add(*b, right.to_owned());
            }
            Op::LastRows(a, step) => {
                let mut whole = zeros(*a);
                whole.slice_mut(s![step - 1..;*step, ..]).assign(&gradient);
                add(*a, whole);
            }
            Op::LayerNorm { input, gain, bias } => {
                let (normalized, deviations) = self.normalized(*input);
                add(*bias, row_of(&gradient));
                add(*gain, row_of(&(&gradient * &normalized)));
                let mut inner = gradient * &self.values[*gain];
                for ((mut row, y), deviation) in inner
                    .rows_mut()
                    .into_iter()
                    .zip(normalized.rows())
                    .zip(deviations)
                {
                    let n = row.len() as f64;
                    let (mean, along) = (row.sum() / n, row.dot(&y) / n);
                    Zip::from(&mut row)
                        .and(&y)
                        .for_each(|g, y| *g = (*g - mean - along * y) / deviation);
                }
                add(*input, inner);
            }
            Op::Attention {
                query,
                key,
                value,
                batch,
                weights,
            } => {
                let heads = weights.len() / batch;
                let width = gradient.ncols() / heads;
                let queries = gradient.nrows() / batch;
                let keys = self.values[*key].nrows() / batch;
                let (mut to_query, mut to_key, mut to_value) =
                    (zeros(*query), zeros(*key), zeros(*value));
                for (i, weight) in weights.iter().enumerate() {
                    let of_queries = part(i / heads, queries, i % heads, width);
                    let of_keys = part(i / heads, keys, i % heads, width);
                    let gradient = gradient.slice(of_queries);
                    to_value
                        .slice_mut(of_keys)
                        .assign(&weight.t().dot(&gradient));
                    let mut scores = gradient.dot(&self.values[*value].slice(of_keys).t());
                    for (mut row, w) in scores.rows_mut().into_iter().zip(weight.rows()) {
                        let mean = row.dot(&w);
                        Zip::from(&mut row)
                            .and(&w)
                            .for_each(|g, w| *g = w * (*g - mean) / (width as f64).sqrt());
                    }
                    to_query
                        .slice_mut(of_queries)
                        .assign(&scores.dot(&self.values[*key].slice(of_keys)));
                    to_key
                        .slice_mut(of_keys)
                        .assign(&scores.t().dot(&self.values[*query].slice(of_queries)));
                }
                // One after the other, as all three can be the same node.
                add(*query, to_query);
                add(*key, to_key);
                add(*value, to_value);
            }
        }
    }
}

type Part = scirs2_core::ndarray::SliceInfo<[scirs2_core::ndarray::SliceInfoElem; 2], Ix2, Ix2>;

/// The tokens of one item of the batch, and of them the columns of one head
fn part(item: usize, tokens: usize, head: usize, width: usize) -> Part {
    s![
        item * tokens..(item + 1) * tokens,
        head * width..(head + 1) * width
    ]
}

// ---------------------------------------------------------------------------
// Parameters and layers
// ---------------------------------------------------------------------------

/// The parameters of a network while it is built
pub(super) struct Parameters {
    pub(super) values: Vec<Matrix>,
    rng: SmallRng,
}

/// A linear function of each row, as the places of its weights and its biases
#[derive(Debug, Clone, Copy)]
pub(super) struct Dense {
    pub(super) weights: Node,
    biases: Node,
}

impl Parameters {
    pub(super) fn new(seed: u64) -> Self {
        Self {
            values: Vec::new(),
            rng: SmallRng::seed_from_u64(seed),
        }
    }

    fn push(&mut self, value: Matrix) -> Node {
        self.values.push(value);
        self.values.len() - 1
    }

    /// Weights with the uniform distribution of Glorot & Bengio (2010)
    fn weights(&mut self, inputs: usize, outputs: usize) -> Node {
        let limit = (6.0 / (inputs + outputs) as f64).sqrt();
        let rng = &mut self.rng;
        let value = Matrix::from_shape_simple_fn((inputs, outputs), || {
            limit * (2.0 * rng.random::<f64>() - 1.0)
        });
        self.push(value)
    }

    pub(super) fn dense(&mut self, inputs: usize, outputs: usize) -> Dense {
        Dense {
            weights: self.weights(inputs, outputs),
            biases: self.push(Matrix::zeros((1, outputs))),
        }
    }
}

impl Dense {
    fn apply(self, tape: &mut Tape, input: Node) -> Node {
        let product = tape.matmul(input, self.weights);
        tape.add_row(product, self.biases)
    }
}

/// A network from windows of a series (one in each row) to the values that follow them
pub(super) trait Network: Debug + Send + Sync {
    /// The result has the values for the first window first, then those for the second, in one or
    /// more columns. Only the training gives a generator.
    fn forward(
        &self,
        tape: &mut Tape,
        windows: ArrayView2<f64>,
        rng: Option<&mut SmallRng>,
    ) -> Result<Node>;
}

fn check_dropout(rate: f64) -> Result<()> {
    if (0.0..1.0).contains(&rate) {
        return Ok(());
    }
    Err(invalid(format!(
        "The dropout rate must be at least 0 and less than 1, not {rate}"
    )))
}

fn check_positive(sizes: &[(&str, usize)]) -> Result<()> {
    match sizes.iter().find(|(_, size)| *size == 0) {
        Some((name, _)) => Err(invalid(format!("{name} must be positive"))),
        None => Ok(()),
    }
}

// ---------------------------------------------------------------------------
// LSTM
// ---------------------------------------------------------------------------

/// The gates and the candidate of one layer in one direction, side by side
#[derive(Debug)]
struct LstmCell {
    from_input: Dense,
    from_state: Node,
    hidden: usize,
}

#[derive(Debug)]
pub(super) struct Lstm {
    /// One or two directions for every layer
    layers: Vec<Vec<LstmCell>>,
    output: Dense,
    dropout: f64,
}

impl Lstm {
    pub(super) fn new(config: &LSTMConfig, parameters: &mut Parameters) -> Result<Self> {
        check_positive(&[
            ("num_layers", config.num_layers),
            ("hidden_size", config.hidden_size),
        ])?;
        check_dropout(config.dropout)?;
        let hidden = config.hidden_size;
        let directions = if config.bidirectional { 2 } else { 1 };
        let layers = (0..config.num_layers)
            .map(|layer| {
                let inputs = if layer == 0 { 1 } else { hidden * directions };
                let mut cell = || {
                    let from_input = parameters.dense(inputs, 4 * hidden);
                    // An open forget gate at the begin (Jozefowicz et al. 2015)
                    parameters.values[from_input.biases]
                        .slice_mut(s![.., hidden..2 * hidden])
                        .fill(1.0);
                    LstmCell {
                        from_input,
                        from_state: parameters.weights(hidden, 4 * hidden),
                        hidden,
                    }
                };
                (0..directions).map(|_| cell()).collect()
            })
            .collect();
        Ok(Self {
            layers,
            output: parameters.dense(hidden * directions, config.base.forecast_horizon),
            dropout: config.dropout,
        })
    }
}

impl LstmCell {
    /// The hidden state after each element of the sequence
    fn run(
        &self,
        tape: &mut Tape,
        sequence: impl Iterator<Item = Node>,
        batch: usize,
    ) -> Vec<Node> {
        let zeros = Matrix::zeros((batch, self.hidden));
        let (mut state, mut memory) = (tape.leaf(zeros.clone()), tape.leaf(zeros));
        sequence
            .map(|input| {
                let from_input = self.from_input.apply(tape, input);
                let from_state = tape.matmul(state, self.from_state);
                let sum = tape.add(from_input, from_state);
                let mut gate = |tape: &mut Tape, i: usize| {
                    let gate = tape.columns(sum, i * self.hidden, self.hidden);
                    tape.sigmoid(gate)
                };
                let (write, keep, read) = (gate(tape, 0), gate(tape, 1), gate(tape, 2));
                let candidate = tape.columns(sum, 3 * self.hidden, self.hidden);
                let candidate = tape.tanh(candidate);
                let (kept, written) = (tape.mul(keep, memory), tape.mul(write, candidate));
                memory = tape.add(kept, written);
                let squashed = tape.tanh(memory);
                state = tape.mul(read, squashed);
                state
            })
            .collect()
    }
}

impl Network for Lstm {
    fn forward(
        &self,
        tape: &mut Tape,
        windows: ArrayView2<f64>,
        mut rng: Option<&mut SmallRng>,
    ) -> Result<Node> {
        let batch = windows.nrows();
        let mut sequence: Vec<Node> = windows
            .axis_iter(Axis(1))
            .map(|column| tape.leaf(column.to_owned().insert_axis(Axis(1))))
            .collect();
        let mut last = None;
        for (i, layer) in self.layers.iter().enumerate() {
            if i > 0 {
                for node in &mut sequence {
                    *node = tape.dropout(*node, self.dropout, &mut rng);
                }
            }
            let mut forward = layer[0].run(tape, sequence.iter().copied(), batch);
            last = forward.last().copied();
            if let Some(cell) = layer.get(1) {
                let backward = cell.run(tape, sequence.iter().rev().copied(), batch);
                if let (Some(a), Some(&b)) = (last, backward.last()) {
                    last = Some(tape.beside(a, b)?);
                }
                for (node, other) in forward.iter_mut().zip(backward.into_iter().rev()) {
                    *node = tape.beside(*node, other)?;
                }
            }
            sequence = forward;
        }
        let last = last.ok_or_else(|| invalid("An LSTM needs a layer and a window"))?;
        Ok(self.output.apply(tape, last))
    }
}

// ---------------------------------------------------------------------------
// Transformer
// ---------------------------------------------------------------------------

#[derive(Debug)]
struct Norm {
    gain: Node,
    bias: Node,
}

#[derive(Debug)]
struct Attention {
    query: Dense,
    key: Dense,
    value: Dense,
    output: Dense,
    norm: Norm,
}

#[derive(Debug)]
struct TransformerLayer {
    self_attention: Attention,
    /// Attention to the encoded window, in the decoder
    cross_attention: Option<Attention>,
    wide: Dense,
    narrow: Dense,
    norm: Norm,
}

/// Each value of the window is a token of the encoder, and each value to forecast one of the
/// decoder. The decoder's tokens are made from the last value of the window, differ by their
/// position, and are all decoded at once.
#[derive(Debug)]
pub(super) struct Transformer {
    embedding: Dense,
    encoder: Vec<TransformerLayer>,
    encoder_norm: Norm,
    decoder: Vec<TransformerLayer>,
    decoder_norm: Norm,
    output: Dense,
    heads: usize,
    width: usize,
    horizon: usize,
    dropout: f64,
    positions: bool,
}

impl Transformer {
    pub(super) fn new(config: &TransformerConfig, parameters: &mut Parameters) -> Result<Self> {
        let width = config.d_model;
        check_positive(&[
            ("d_model", width),
            ("num_heads", config.num_heads),
            ("d_ff", config.d_ff),
        ])?;
        check_dropout(config.dropout)?;
        if width % config.num_heads != 0 {
            return Err(invalid(format!(
                "d_model ({width}) must be a multiple of num_heads ({})",
                config.num_heads
            )));
        }
        if config.num_encoder_layers + config.num_decoder_layers == 0 {
            return Err(invalid("A transformer needs a layer"));
        }
        fn norm(parameters: &mut Parameters, width: usize) -> Norm {
            Norm {
                gain: parameters.push(Matrix::ones((1, width))),
                bias: parameters.push(Matrix::zeros((1, width))),
            }
        }
        fn attention(parameters: &mut Parameters, width: usize) -> Attention {
            Attention {
                query: parameters.dense(width, width),
                key: parameters.dense(width, width),
                value: parameters.dense(width, width),
                output: parameters.dense(width, width),
                norm: norm(parameters, width),
            }
        }
        let mut layer = |cross: bool| TransformerLayer {
            self_attention: attention(parameters, width),
            cross_attention: cross.then(|| attention(parameters, width)),
            wide: parameters.dense(width, config.d_ff),
            narrow: parameters.dense(config.d_ff, width),
            norm: norm(parameters, width),
        };
        let encoder = (0..config.num_encoder_layers)
            .map(|_| layer(false))
            .collect();
        let decoder: Vec<_> = (0..config.num_decoder_layers)
            .map(|_| layer(true))
            .collect();
        // Without a decoder, the last token of the window gives all values.
        let outputs = if decoder.is_empty() {
            config.base.forecast_horizon
        } else {
            1
        };
        Ok(Self {
            embedding: parameters.dense(1, width),
            encoder,
            encoder_norm: norm(parameters, width),
            decoder,
            decoder_norm: norm(parameters, width),
            output: parameters.dense(width, outputs),
            heads: config.num_heads,
            width,
            horizon: config.base.forecast_horizon,
            dropout: config.dropout,
            positions: config.use_positional_encoding,
        })
    }

    /// Embedding of the tokens, and the sinusoidal encoding of their positions from `start` on
    fn embed(&self, tape: &mut Tape, tokens: Matrix, start: usize) -> Node {
        let (batch, count) = tokens.dim();
        let column: Matrix =
            Matrix::from_shape_fn((batch * count, 1), |(i, _)| tokens[[i / count, i % count]]);
        let column = tape.leaf(column);
        let embedded = self.embedding.apply(tape, column);
        if !self.positions {
            return embedded;
        }
        let encoding = Matrix::from_shape_fn((batch * count, self.width), |(i, j)| {
            let position = (start + i % count) as f64;
            let exponent = (j - j % 2) as f64 / self.width as f64;
            let angle = position / 10000.0_f64.powf(exponent);
            if j % 2 == 0 {
                angle.sin()
            } else {
                angle.cos()
            }
        });
        let encoding = tape.leaf(encoding);
        tape.add(embedded, encoding)
    }

    fn attend(
        &self,
        tape: &mut Tape,
        layer: &Attention,
        x: Node,
        memory: Option<Node>,
        batch: usize,
        rng: &mut Option<&mut SmallRng>,
    ) -> Node {
        let normalized = tape.layer_norm(x, layer.norm.gain, layer.norm.bias);
        let memory = memory.unwrap_or(normalized);
        let query = layer.query.apply(tape, normalized);
        let key = layer.key.apply(tape, memory);
        let value = layer.value.apply(tape, memory);
        let attended = tape.attention((query, key, value), batch, self.heads);
        let attended = layer.output.apply(tape, attended);
        let attended = tape.dropout(attended, self.dropout, rng);
        tape.add(x, attended)
    }

    fn run(
        &self,
        tape: &mut Tape,
        layers: &[TransformerLayer],
        mut x: Node,
        memory: Option<Node>,
        batch: usize,
        rng: &mut Option<&mut SmallRng>,
    ) -> Node {
        for layer in layers {
            x = self.attend(tape, &layer.self_attention, x, None, batch, rng);
            if let Some(cross) = &layer.cross_attention {
                x = self.attend(tape, cross, x, memory, batch, rng);
            }
            let y = tape.layer_norm(x, layer.norm.gain, layer.norm.bias);
            let y = layer.wide.apply(tape, y);
            let y = tape.relu(y);
            let y = layer.narrow.apply(tape, y);
            let y = tape.dropout(y, self.dropout, rng);
            x = tape.add(x, y);
        }
        x
    }
}

impl Network for Transformer {
    fn forward(
        &self,
        tape: &mut Tape,
        windows: ArrayView2<f64>,
        mut rng: Option<&mut SmallRng>,
    ) -> Result<Node> {
        let (batch, window) = windows.dim();
        let x = self.embed(tape, windows.to_owned(), 0);
        let x = self.run(tape, &self.encoder, x, None, batch, &mut rng);
        let memory = tape.layer_norm(x, self.encoder_norm.gain, self.encoder_norm.bias);
        if self.decoder.is_empty() {
            let last = tape.last_rows(memory, window);
            return Ok(self.output.apply(tape, last));
        }
        let tokens =
            Matrix::from_shape_fn((batch, self.horizon), |(i, _)| windows[[i, window - 1]]);
        let x = self.embed(tape, tokens, window);
        let x = self.run(tape, &self.decoder, x, Some(memory), batch, &mut rng);
        let x = tape.layer_norm(x, self.decoder_norm.gain, self.decoder_norm.bias);
        Ok(self.output.apply(tape, x))
    }
}

// ---------------------------------------------------------------------------
// N-BEATS
// ---------------------------------------------------------------------------

/// The function from expansion coefficients to values
#[derive(Debug, Clone)]
enum Basis {
    Learned(Dense),
    Fixed(Matrix),
}

#[derive(Debug, Clone)]
struct Block {
    layers: Vec<Dense>,
    /// The window as the block sees it, and its part of the forecast
    backcast: (Node, Basis),
    forecast: (Node, Basis),
}

/// Blocks with doubly residual stacking: each one sees what the blocks before could not explain of
/// the window, and the forecast is the sum of those of all blocks
#[derive(Debug)]
pub(super) struct NBeats {
    blocks: Vec<Block>,
}

/// Powers of the time, 1, t, t², …, in the rows
fn trend_basis(count: usize, length: usize) -> Matrix {
    Matrix::from_shape_fn((count, length), |(power, j)| {
        (j as f64 / length as f64).powi(power as i32)
    })
}

/// The Fourier series 1, cos 2πt, sin 2πt, cos 4πt, … up to the frequency `length / 2 - 1`
fn seasonality_basis(length: usize) -> Matrix {
    let harmonics = (length / 2).max(1);
    Matrix::from_shape_fn((2 * harmonics - 1, length), |(i, j)| {
        let angle = 2.0 * PI * i.div_ceil(2) as f64 * j as f64 / length as f64;
        if i % 2 == 0 && i > 0 {
            angle.sin()
        } else {
            angle.cos()
        }
    })
}

impl NBeats {
    pub(super) fn new(config: &NBeatsConfig, parameters: &mut Parameters) -> Result<Self> {
        check_positive(&[
            ("num_stacks", config.num_stacks),
            ("num_blocks_per_stack", config.num_blocks_per_stack),
            ("num_layers_per_block", config.num_layers_per_block),
            ("layer_width", config.layer_width),
            (
                "expansion_coefficient_dim",
                config.expansion_coefficient_dim,
            ),
        ])?;
        let (window, width) = (config.base.lookback_window, config.layer_width);
        let coefficients = config.expansion_coefficient_dim;
        let mut expansion = |parameters: &mut Parameters, stack: usize, length: usize| {
            let basis = if config.generic_architecture {
                Basis::Learned(parameters.dense(coefficients, length))
            } else if stack % 2 == 0 {
                Basis::Fixed(trend_basis(coefficients, length))
            } else {
                Basis::Fixed(seasonality_basis(length))
            };
            let inputs = match &basis {
                Basis::Learned(_) => coefficients,
                Basis::Fixed(matrix) => matrix.nrows(),
            };
            (parameters.weights(width, inputs), basis)
        };
        let mut blocks: Vec<Block> = Vec::new();
        for stack in 0..config.num_stacks {
            for i in 0..config.num_blocks_per_stack {
                if let Some(block) = blocks
                    .last()
                    .filter(|_| config.share_weights_in_stack && i > 0)
                {
                    blocks.push(block.clone());
                    continue;
                }
                let layers = (0..config.num_layers_per_block)
                    .map(|layer| parameters.dense(if layer == 0 { window } else { width }, width))
                    .collect();
                blocks.push(Block {
                    layers,
                    backcast: expansion(parameters, stack, window),
                    forecast: expansion(parameters, stack, config.base.forecast_horizon),
                });
            }
        }
        Ok(Self { blocks })
    }
}

impl Network for NBeats {
    fn forward(
        &self,
        tape: &mut Tape,
        windows: ArrayView2<f64>,
        _rng: Option<&mut SmallRng>,
    ) -> Result<Node> {
        let mut residual = tape.leaf(windows.to_owned());
        let mut sum = None;
        for block in &self.blocks {
            let mut x = residual;
            for layer in &block.layers {
                x = layer.apply(tape, x);
                x = tape.relu(x);
            }
            let mut expand = |tape: &mut Tape, (weights, basis): &(Node, Basis)| {
                let coefficients = tape.matmul(x, *weights);
                match basis {
                    Basis::Learned(dense) => dense.apply(tape, coefficients),
                    Basis::Fixed(matrix) => {
                        let matrix = tape.leaf(matrix.clone());
                        tape.matmul(coefficients, matrix)
                    }
                }
            };
            let (backcast, forecast) =
                (expand(tape, &block.backcast), expand(tape, &block.forecast));
            residual = tape.sub(residual, backcast);
            sum = Some(sum.map_or(forecast, |sum| tape.add(sum, forecast)));
        }
        sum.ok_or_else(|| invalid("N-BEATS needs a block"))
    }
}

// ---------------------------------------------------------------------------
// Training and forecasts
// ---------------------------------------------------------------------------

/// Mean squared error of the network's output, and its gradient with respect to that output
pub(super) fn squared_error(output: ArrayView2<f64>, targets: &Matrix) -> (f64, Matrix) {
    let n = targets.len() as f64;
    let mut gradient = output.to_owned();
    let mut loss = 0.0;
    for (g, target) in gradient.iter_mut().zip(targets) {
        let error = *g - target;
        loss += error * error / n;
        *g = 2.0 * error / n;
    }
    (loss, gradient)
}

struct Adam {
    moments: Vec<(Matrix, Matrix)>,
    steps: i32,
    rate: f64,
}

impl Adam {
    fn new(parameters: &[Matrix], rate: f64) -> Self {
        let zeros = |value: &Matrix| Matrix::zeros(value.raw_dim());
        Self {
            moments: parameters.iter().map(|p| (zeros(p), zeros(p))).collect(),
            steps: 0,
            rate,
        }
    }

    fn step(&mut self, parameters: &mut [Matrix], gradients: &[Matrix]) {
        const FIRST: f64 = 0.9;
        const SECOND: f64 = 0.999;
        self.steps = self.steps.saturating_add(1);
        let first_scale = 1.0 / (1.0 - FIRST.powi(self.steps));
        let second_scale = 1.0 / (1.0 - SECOND.powi(self.steps));
        for ((parameter, gradient), (first, second)) in
            parameters.iter_mut().zip(gradients).zip(&mut self.moments)
        {
            Zip::from(parameter)
                .and(gradient)
                .and(first)
                .and(second)
                .for_each(|p, g, m, v| {
                    *m = FIRST * *m + (1.0 - FIRST) * g;
                    *v = SECOND * *v + (1.0 - SECOND) * g * g;
                    *p -= self.rate * *m * first_scale / ((*v * second_scale).sqrt() + 1e-8);
                });
        }
    }
}

/// A trained network with the series it was trained on
#[derive(Debug)]
pub(super) struct Fitted {
    network: Box<dyn Network>,
    parameters: Vec<Matrix>,
    /// Values of the training, scaled to lie between zero and one
    series: Vec<f64>,
    window: usize,
    horizon: usize,
    /// Number of windows that the weights were fitted to. The others were for the validation.
    trained_windows: usize,
}

fn windows(series: &[f64], starts: std::ops::Range<usize>, length: usize) -> Matrix {
    Matrix::from_shape_fn((starts.len(), length), |(i, j)| {
        series[starts.start + i + j]
    })
}

/// Forecast errors are estimated from at most this number of windows, the latest ones.
const MAX_ERROR_WINDOWS: usize = 256;
/// Number of windows from the validation that is enough to do without the others
const MIN_ERROR_WINDOWS: usize = 10;

impl Fitted {
    /// Builds a network and trains it on all windows of the series but the last ones, which are
    /// for the validation. Also gives the mean loss of each epoch.
    pub(super) fn train(
        series: Vec<f64>,
        config: &NeuralConfig,
        build: impl FnOnce(&mut Parameters) -> Result<Box<dyn Network>>,
    ) -> Result<(Self, Vec<f64>)> {
        let (window, horizon) = (config.lookback_window, config.forecast_horizon);
        check_positive(&[
            ("lookback_window", window),
            ("forecast_horizon", horizon),
            ("epochs", config.epochs),
            ("batch_size", config.batch_size),
        ])?;
        if !(config.learning_rate > 0.0 && config.learning_rate.is_finite()) {
            return Err(invalid("learning_rate must be positive"));
        }
        if !(0.0..1.0).contains(&config.validation_split) {
            return Err(invalid("validation_split must be between 0 and 1"));
        }
        let count = (series.len() + 1)
            .checked_sub(window + horizon)
            .filter(|&count| count > 0)
            .ok_or_else(|| invalid("The series is shorter than a window and its horizon"))?;
        let validation = ((count as f64 * config.validation_split) as usize).min(count - 1);

        let seed = config
            .random_seed
            .unwrap_or_else(scirs2_core::random::random::<u64>);
        let mut parameters = Parameters::new(seed);
        let network = build(&mut parameters)?;
        let Parameters { values, mut rng } = parameters;
        let mut fitted = Self {
            network,
            parameters: values,
            series,
            window,
            horizon,
            trained_windows: count - validation,
        };

        let x = windows(&fitted.series, 0..count, window);
        let y = windows(&fitted.series, window..window + count, horizon);
        let held_out = s![fitted.trained_windows.., ..];
        let (x_held_out, y_held_out) = (x.slice(held_out), y.slice(held_out).to_owned());
        let mut optimizer = Adam::new(&fitted.parameters, config.learning_rate);
        let mut order: Vec<usize> = (0..fitted.trained_windows).collect();
        let mut losses = Vec::with_capacity(config.epochs);
        let mut best = (f64::INFINITY, 0, Vec::new());
        for epoch in 0..config.epochs {
            order.shuffle(&mut rng);
            let mut loss = 0.0;
            for batch in order.chunks(config.batch_size) {
                let inputs = x.select(Axis(0), batch);
                let targets = y.select(Axis(0), batch);
                let mut tape = Tape::new(&fitted.parameters);
                let output = fitted
                    .network
                    .forward(&mut tape, inputs.view(), Some(&mut rng))?;
                let (error, seed) = squared_error(tape.value(output), &targets);
                let gradients = tape.backward(output, seed, fitted.parameters.len());
                drop(tape);
                optimizer.step(&mut fitted.parameters, &gradients);
                loss += error * batch.len() as f64 / order.len() as f64;
            }
            losses.push(loss);

            let monitored = if validation > 0 {
                let mut tape = Tape::new(&fitted.parameters);
                let output = fitted.network.forward(&mut tape, x_held_out, None)?;
                squared_error(tape.value(output), &y_held_out).0
            } else {
                loss
            };
            if !monitored.is_finite() {
                return Err(TimeSeriesError::NumericalInstability(
                    "The training diverged; a smaller learning rate can help".to_string(),
                ));
            }
            if let Some(patience) = config.early_stopping_patience {
                if monitored < best.0 {
                    best = (monitored, epoch, fitted.parameters.clone());
                } else if epoch - best.1 >= patience {
                    break;
                }
            }
        }
        if !best.2.is_empty() {
            fitted.parameters = best.2;
        }
        Ok((fitted, losses))
    }

    /// Continues every window by `steps` values. Values beyond the horizon of the network follow
    /// from its own forecasts.
    fn continue_windows(&self, mut inputs: Matrix, steps: usize) -> Result<Matrix> {
        let mut result = Matrix::zeros((inputs.nrows(), steps));
        for start in (0..steps).step_by(self.horizon) {
            let mut tape = Tape::new(&self.parameters);
            let output = self.network.forward(&mut tape, inputs.view(), None)?;
            let values: Vec<f64> = tape.value(output).iter().copied().collect();
            drop(tape);
            let forecast = Matrix::from_shape_vec((inputs.nrows(), self.horizon), values)
                .map_err(|e| TimeSeriesError::ComputationError(e.to_string()))?;
            let used = self.horizon.min(steps - start);
            result
                .slice_mut(s![.., start..start + used])
                .assign(&forecast.slice(s![.., ..used]));
            let longer = concatenate(Axis(1), &[inputs.view(), forecast.view()])
                .map_err(|e| TimeSeriesError::ComputationError(e.to_string()))?;
            inputs = longer.slice(s![.., self.horizon..]).to_owned();
        }
        Ok(result)
    }

    /// The next `steps` values after the series, as scaled as it
    pub(super) fn forecast(&self, steps: usize) -> Result<Vec<f64>> {
        let start = self.series.len() - self.window;
        let inputs = windows(&self.series, start..start + 1, self.window);
        Ok(self.continue_windows(inputs, steps)?.into_iter().collect())
    }

    /// Root of the mean squared error of the forecasts for 1, 2, …, `steps` steps ahead, from
    /// windows inside of the series. Those of the validation alone are taken where there are
    /// enough of them, as the errors of the others are too small.
    pub(super) fn errors(&self, steps: usize) -> Result<Vec<f64>> {
        let count = self.series.len() - self.window;
        let first = count.saturating_sub(MAX_ERROR_WINDOWS);
        let inputs = windows(&self.series, first..count, self.window);
        let forecasts = self.continue_windows(inputs, steps.min(count - first))?;
        let mut errors: Vec<f64> = Vec::with_capacity(steps);
        for step in 0..forecasts.ncols() {
            // The value for the window i is that at i + window + step.
            let end = count - step;
            let held_out = self.trained_windows.max(first);
            let start = if end >= held_out + MIN_ERROR_WINDOWS {
                held_out
            } else {
                first
            };
            let squares: f64 = (start..end)
                .map(|i| forecasts[[i - first, step]] - self.series[i + self.window + step])
                .map(|error| error * error)
                .sum();
            errors.push((squares / (end - start) as f64).sqrt());
        }
        // There are no data for errors this far ahead.
        let last = errors.last().copied().unwrap_or(f64::NAN);
        errors.resize(steps, last);
        Ok(errors)
    }
}

#[cfg(test)]
#[path = "neural_network_tests.rs"]
mod tests;
