//! Neural network-based forecasting models
//!
//! This module provides neural network architectures for time series forecasting,
//! including LSTM, Transformer, and N-BEATS models.
//!
//! `fit` scales the series to lie between zero and one and trains the network on its windows with
//! Adam. The last windows are held out: where the error on them stops falling, the training ends,
//! and the best weights are kept. The bounds of a forecast assume normal errors with the standard
//! deviation that the network has, for the same number of steps ahead, inside of the series.

use scirs2_core::ndarray::Array1;
use scirs2_core::numeric::{Float, FromPrimitive};
use std::fmt::Debug;

use super::neural_network::{Fitted, Lstm, NBeats, Network, Parameters, Transformer};
use crate::error::{Result, TimeSeriesError};
use crate::forecasting::ForecastResult;

/// Configuration for neural forecasting models
#[derive(Debug, Clone)]
pub struct NeuralConfig {
    /// Number of past time steps to use as input (lookback window)
    pub lookback_window: usize,
    /// Number of future time steps to forecast
    pub forecast_horizon: usize,
    /// Number of training epochs
    pub epochs: usize,
    /// Learning rate
    pub learning_rate: f64,
    /// Batch size for training
    pub batch_size: usize,
    /// Part of the windows, the last ones, that is for the validation and not for the training
    pub validation_split: f64,
    /// Number of epochs without a smaller error on the validation windows (or, without any, a
    /// smaller loss) after which the training ends with the best weights. `None` runs all epochs
    /// and keeps the last weights.
    pub early_stopping_patience: Option<usize>,
    /// Random seed for reproducibility. `None` takes another one in each training.
    pub random_seed: Option<u64>,
}

impl Default for NeuralConfig {
    fn default() -> Self {
        Self {
            lookback_window: 24,
            forecast_horizon: 1,
            epochs: 100,
            learning_rate: 0.001,
            batch_size: 32,
            validation_split: 0.2,
            early_stopping_patience: Some(10),
            random_seed: Some(42),
        }
    }
}

/// LSTM network configuration
#[derive(Debug, Clone)]
pub struct LSTMConfig {
    /// Base neural network configuration
    pub base: NeuralConfig,
    /// Number of LSTM layers
    pub num_layers: usize,
    /// Hidden size for LSTM layers
    pub hidden_size: usize,
    /// Dropout rate
    pub dropout: f64,
    /// Whether to use bidirectional LSTM
    pub bidirectional: bool,
}

impl Default for LSTMConfig {
    fn default() -> Self {
        Self {
            base: NeuralConfig::default(),
            num_layers: 2,
            hidden_size: 64,
            dropout: 0.2,
            bidirectional: false,
        }
    }
}

/// Transformer network configuration
#[derive(Debug, Clone)]
pub struct TransformerConfig {
    /// Base neural network configuration
    pub base: NeuralConfig,
    /// Model dimension
    pub d_model: usize,
    /// Number of attention heads
    pub num_heads: usize,
    /// Number of encoder layers
    pub num_encoder_layers: usize,
    /// Number of decoder layers
    pub num_decoder_layers: usize,
    /// Feedforward dimension
    pub d_ff: usize,
    /// Dropout rate
    pub dropout: f64,
    /// Use positional encoding
    pub use_positional_encoding: bool,
}

impl Default for TransformerConfig {
    fn default() -> Self {
        Self {
            base: NeuralConfig::default(),
            d_model: 64,
            num_heads: 8,
            num_encoder_layers: 3,
            num_decoder_layers: 3,
            d_ff: 256,
            dropout: 0.1,
            use_positional_encoding: true,
        }
    }
}

/// N-BEATS network configuration
#[derive(Debug, Clone)]
pub struct NBeatsConfig {
    /// Base neural network configuration
    pub base: NeuralConfig,
    /// Number of stacks
    pub num_stacks: usize,
    /// Number of blocks per stack
    pub num_blocks_per_stack: usize,
    /// Number of layers per block
    pub num_layers_per_block: usize,
    /// Layer width
    pub layer_width: usize,
    /// Expansion coefficient dimensions
    pub expansion_coefficient_dim: usize,
    /// Share weights in each stack
    pub share_weights_in_stack: bool,
    /// Generic architecture (if false, uses interpretable architecture)
    pub generic_architecture: bool,
}

impl Default for NBeatsConfig {
    fn default() -> Self {
        Self {
            base: NeuralConfig::default(),
            num_stacks: 30,
            num_blocks_per_stack: 1,
            num_layers_per_block: 4,
            layer_width: 512,
            expansion_coefficient_dim: 5,
            share_weights_in_stack: false,
            generic_architecture: true,
        }
    }
}

/// Neural forecasting model trait
pub trait NeuralForecaster<F: Float + Debug + FromPrimitive> {
    /// Train the model on the given time series data, from new weights on
    fn fit(&mut self, data: &Array1<F>) -> Result<()>;

    /// Make forecasts for the specified number of steps, with bounds for 95 %
    fn predict(&self, steps: usize) -> Result<ForecastResult<F>>;

    /// Make forecasts with confidence intervals
    fn predict_with_uncertainty(
        &self,
        steps: usize,
        confidence_level: f64,
    ) -> Result<ForecastResult<F>>;

    /// Get model configuration
    fn get_config(&self) -> &dyn std::any::Any;

    /// Mean squared error of the scaled series in each epoch of the last training
    fn get_loss_history(&self) -> Option<&[F]>;
}

/// Implements a forecaster whose network is built by `$network`.
macro_rules! forecaster {
    ($(#[$doc:meta])* $name:ident, $config:ident, $network:ident) => {
        $(#[$doc])*
        #[derive(Debug)]
        pub struct $name<F: Float + Debug + FromPrimitive> {
            /// Configuration parameters
            config: $config,
            /// Whether the model has been trained
            trained: bool,
            /// Training loss history
            loss_history: Vec<F>,
            /// The trained network with the scale of its values
            model: Option<Model<F>>,
        }

        impl<F: Float + Debug + FromPrimitive> $name<F> {
            /// Create a new forecaster
            pub fn new(config: $config) -> Self {
                Self {
                    config,
                    trained: false,
                    loss_history: Vec::new(),
                    model: None,
                }
            }

            /// Create with default configuration
            pub fn with_default_config() -> Self {
                Self::new($config::default())
            }

            fn model(&self) -> Result<&Model<F>> {
                self.model.as_ref().ok_or_else(|| {
                    TimeSeriesError::InvalidModel("Model has not been trained".to_string())
                })
            }
        }

        impl<F: Float + Debug + FromPrimitive> NeuralForecaster<F> for $name<F> {
            fn fit(&mut self, data: &Array1<F>) -> Result<()> {
                self.trained = false;
                self.model = None;
                self.loss_history.clear();
                let config = &self.config;
                let (model, losses) = Model::train(data, &config.base, |parameters| {
                    Ok(Box::new($network::new(config, parameters)?))
                })?;
                self.loss_history = losses;
                self.model = Some(model);
                self.trained = true;
                Ok(())
            }

            fn predict(&self, steps: usize) -> Result<ForecastResult<F>> {
                self.predict_with_uncertainty(steps, 0.95)
            }

            fn predict_with_uncertainty(
                &self,
                steps: usize,
                confidence_level: f64,
            ) -> Result<ForecastResult<F>> {
                self.model()?.predict(steps, confidence_level)
            }

            fn get_config(&self) -> &dyn std::any::Any {
                &self.config
            }

            fn get_loss_history(&self) -> Option<&[F]> {
                (!self.loss_history.is_empty()).then_some(self.loss_history.as_slice())
            }
        }
    };
}

/// A trained network and the function from its values to those of the series
#[derive(Debug)]
struct Model<F> {
    fitted: Fitted,
    minimum: F,
    range: F,
}

fn from_f64<F: FromPrimitive>(x: f64) -> Result<F> {
    F::from_f64(x)
        .ok_or_else(|| TimeSeriesError::ComputationError(format!("{x} has no value of this type")))
}

impl<F: Float + Debug + FromPrimitive> Model<F> {
    fn train(
        data: &Array1<F>,
        config: &NeuralConfig,
        build: impl FnOnce(&mut Parameters) -> Result<Box<dyn Network>>,
    ) -> Result<(Self, Vec<F>)> {
        let required = config.lookback_window + config.forecast_horizon;
        if data.len() < required {
            return Err(TimeSeriesError::InsufficientData {
                message: "Not enough data for the training of the network".to_string(),
                required,
                actual: data.len(),
            });
        }
        if data.iter().any(|x| !x.is_finite()) {
            return Err(TimeSeriesError::InvalidInput(
                "The series has values that are not finite".to_string(),
            ));
        }
        let (normalized, minimum, maximum) = utils::normalize_data(data)?;
        let series = normalized
            .iter()
            .map(|x| x.to_f64())
            .collect::<Option<Vec<f64>>>()
            .ok_or_else(|| {
                TimeSeriesError::InvalidInput("The series has values that are no f64".to_string())
            })?;
        let (fitted, losses) = Fitted::train(series, config, build)?;
        let losses = losses.into_iter().map(from_f64).collect::<Result<_>>()?;
        let range = maximum - minimum;
        Ok((
            Self {
                fitted,
                minimum,
                range,
            },
            losses,
        ))
    }

    fn predict(&self, steps: usize, confidence_level: f64) -> Result<ForecastResult<F>> {
        let z = crate::utils::normal_quantile::z_critical_checked_as::<F>(
            "confidence_level",
            confidence_level,
        )?;
        let scaled = |values: Vec<f64>| -> Result<Array1<F>> {
            values
                .into_iter()
                .map(|x| Ok(from_f64::<F>(x)? * self.range))
                .collect::<Result<Vec<F>>>()
                .map(Array1::from_vec)
        };
        let forecast = scaled(self.fitted.forecast(steps)?)?.mapv(|x| x + self.minimum);
        let margin = scaled(self.fitted.errors(steps)?)?.mapv(|x| x * z);
        let bound = |sign: F| {
            forecast
                .iter()
                .zip(&margin)
                .map(|(&x, &m)| x + sign * m)
                .collect()
        };
        Ok(ForecastResult {
            lower_ci: bound(-F::one()),
            upper_ci: bound(F::one()),
            forecast,
        })
    }
}

forecaster!(
    /// LSTM-based forecasting model
    ///
    /// The layers read the window value by value, and a linear layer makes all values of the
    /// horizon from the last hidden state (of both directions, if it is bidirectional). Dropout
    /// is between the layers.
    LSTMForecaster,
    LSTMConfig,
    Lstm
);

forecaster!(
    /// Transformer-based forecasting model
    ///
    /// Encoder and decoder of Vaswani et al. (2017) with the normalization before each sublayer.
    /// The values of the window are the tokens of the encoder; the decoder makes all values of the
    /// horizon at once. Without decoder layers, they come from the last token of the encoder.
    TransformerForecaster,
    TransformerConfig,
    Transformer
);

forecaster!(
    /// N-BEATS forecasting model (Oreshkin et al. 2020)
    ///
    /// In the interpretable architecture the stacks are in turn for the trend (polynomials with
    /// `expansion_coefficient_dim` coefficients) and the seasonality (Fourier series).
    NBeatsForecaster,
    NBeatsConfig,
    NBeats
);

/// Utility functions for neural forecasting
pub mod utils {
    use super::*;
    use scirs2_core::ndarray::{Array2, Axis};

    /// Create sliding windows for time series data  
    pub fn create_sliding_windows<F: Float + Clone>(
        data: &Array1<F>,
        window_size: usize,
        horizon: usize,
    ) -> Result<(Array2<F>, Array2<F>)> {
        if window_size == 0 || horizon == 0 {
            return Err(TimeSeriesError::InvalidInput(
                "Window _size and horizon must be positive".to_string(),
            ));
        }

        if data.len() < window_size + horizon {
            return Err(TimeSeriesError::InvalidInput(
                "Data length is too short for the specified window _size and horizon".to_string(),
            ));
        }

        let num_samples = data.len() - window_size - horizon + 1;
        let mut x = Array2::zeros((num_samples, window_size));
        let mut y = Array2::zeros((num_samples, horizon));

        for i in 0..num_samples {
            for j in 0..window_size {
                x[[i, j]] = data[i + j];
            }
            for j in 0..horizon {
                y[[i, j]] = data[i + window_size + j];
            }
        }

        Ok((x, y))
    }

    /// Normalize data for neural network training
    pub fn normalize_data<F: Float + FromPrimitive>(data: &Array1<F>) -> Result<(Array1<F>, F, F)> {
        if data.is_empty() {
            return Err(TimeSeriesError::InvalidInput(
                "Data cannot be empty".to_string(),
            ));
        }

        let min_val = data.iter().cloned().fold(data[0], F::min);
        let max_val = data.iter().cloned().fold(data[0], F::max);

        if min_val == max_val {
            return Err(TimeSeriesError::InvalidInput(
                "Data has no variance, cannot normalize".to_string(),
            ));
        }

        let range = max_val - min_val;
        let normalized = data.mapv(|x| (x - min_val) / range);

        Ok((normalized, min_val, max_val))
    }

    /// Denormalize predictions back to original scale
    pub fn denormalize_data<F: Float>(
        normalized_data: &Array1<F>,
        min_val: F,
        max_val: F,
    ) -> Array1<F> {
        let range = max_val - min_val;
        normalized_data.mapv(|x| x * range + min_val)
    }

    /// Type alias for train-validation split result
    pub type TrainValSplit<F> = (Array2<F>, Array2<F>, Array2<F>, Array2<F>);

    /// Split data into training and validation sets
    pub fn train_val_split<F: Float + Clone>(
        x: &Array2<F>,
        y: &Array2<F>,
        val_ratio: f64,
    ) -> Result<TrainValSplit<F>> {
        if !(0.0..1.0).contains(&val_ratio) {
            return Err(TimeSeriesError::InvalidInput(
                "Validation _ratio must be between 0 and 1".to_string(),
            ));
        }

        let n_samples = x.nrows();
        let n_val = (n_samples as f64 * val_ratio) as usize;
        let n_train = n_samples - n_val;

        let x_train = x.slice_axis(Axis(0), (0..n_train).into()).to_owned();
        let x_val = x
            .slice_axis(Axis(0), (n_train..n_samples).into())
            .to_owned();
        let y_train = y.slice_axis(Axis(0), (0..n_train).into()).to_owned();
        let y_val = y
            .slice_axis(Axis(0), (n_train..n_samples).into())
            .to_owned();

        Ok((x_train, x_val, y_train, y_val))
    }
}

#[cfg(test)]
#[path = "neural_tests.rs"]
mod tests;
