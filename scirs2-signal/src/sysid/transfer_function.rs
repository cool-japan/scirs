// Transfer function estimation methods for system identification

use super::n4sid_identification;
use super::types::{TfEstimationMethod, TfEstimationResult};
use super::utils::calculate_fit_percentage;
use crate::error::{SignalError, SignalResult};
use crate::prediction_error::{delayed, is_stable, least_squares, rational, stabilised};
use scirs2_core::ndarray::{Array1, Array2};
use scirs2_core::numeric::Complex64;

/// Estimate transfer function from input-output data
///
/// # Arguments
/// * `input` - Input signal
/// * `output` - Output signal
/// * `fs` - Sampling frequency
/// * `num_order` - Numerator order
/// * `den_order` - Denominator order
/// * `method` - Estimation method
///
/// # Returns
/// * Transfer function estimation result. The polynomials belong to powers of the delay operator:
///   `(1 + a1 z^-1 + ...) Y = (b0 + b1 z^-1 + ...) U`.
///
/// `LeastSquares` minimizes the error of the prediction from past outputs, which is right for a disturbance
/// that passes through the same denominator; the fit belongs to this prediction. The other methods are also
/// right for any other disturbance that does not depend on the input; their fit compares the output with
/// the output simulated from the input alone. `InstrumentalVariable` and `Subspace` take the system as at
/// rest before the first sample, `FrequencyDomain` estimates the transient as well.
///
/// # Example
/// ```
/// use scirs2_core::ndarray::Array1;
/// use scirs2_signal::sysid::{estimate_transfer_function, TfEstimationMethod};
/// # fn main() -> Result<(), Box<dyn std::error::Error>> {
///
/// // Create longer test signals to avoid singular matrix
/// let input = Array1::from_vec(vec![1.0, 0.8, 0.6, 0.4, 0.2, 0.1, 0.05, 0.0, 0.0, 0.0]);
/// let output = Array1::from_vec(vec![0.0, 0.5, 0.65, 0.725, 0.7625, 0.68125, 0.540625, 0.2703125, 0.13515625, 0.067578125]);
/// let fs = 1.0;
///
/// let result = estimate_transfer_function(
///     &input, &output, fs, 1, 1, TfEstimationMethod::LeastSquares
/// )?;
///
/// // Should estimate something like H(z) = 0.5 / (z - 0.5)
/// println!("Estimated transfer function with {} numerator and {} denominator coefficients",
///          result.numerator.len(), result.denominator.len());
/// # Ok(())
/// # }
/// ```
#[allow(dead_code)]
pub fn estimate_transfer_function(
    input: &Array1<f64>,
    output: &Array1<f64>,
    fs: f64,
    num_order: usize,
    den_order: usize,
    method: TfEstimationMethod,
) -> SignalResult<TfEstimationResult> {
    if input.len() != output.len() {
        return Err(SignalError::ValueError(
            "Input and output signals must have the same length".to_string(),
        ));
    }

    if input.len() < num_order + den_order + 1 {
        return Err(SignalError::ValueError(
            "Signal length insufficient for specified model orders".to_string(),
        ));
    }

    match method {
        TfEstimationMethod::LeastSquares => {
            estimate_tf_least_squares(input, output, fs, num_order, den_order)
        }
        TfEstimationMethod::FrequencyDomain => {
            estimate_tf_frequency_domain(input, output, fs, num_order, den_order)
        }
        TfEstimationMethod::InstrumentalVariable => {
            estimate_tf_instrumental_variable(input, output, fs, num_order, den_order)
        }
        TfEstimationMethod::Subspace => {
            estimate_tf_subspace(input, output, fs, num_order, den_order)
        }
    }
}

/// Least squares transfer function estimation
#[allow(dead_code)]
fn estimate_tf_least_squares(
    input: &Array1<f64>,
    output: &Array1<f64>,
    _fs: f64,
    num_order: usize,
    den_order: usize,
) -> SignalResult<TfEstimationResult> {
    let n = input.len();
    let total_order = num_order + den_order;

    if n <= total_order {
        return Err(SignalError::ValueError(
            "Insufficient data for specified model orders".to_string(),
        ));
    }

    // Build the regression matrix for ARX model: A(z)y(k) = B(z)u(k) + e(k)
    let data_length = n - total_order;
    let param_count = num_order + den_order + 1;

    let mut phi = Array2::<f64>::zeros((data_length, param_count));
    let mut y_vec = Array1::<f64>::zeros(data_length);

    for i in 0..data_length {
        let t = i + total_order;

        // Output regression vector (negative AR terms)
        for j in 1..=den_order {
            phi[[i, j - 1]] = -output[t - j];
        }

        // Input regression vector
        for j in 0..=num_order {
            if t >= j {
                phi[[i, den_order + j]] = input[t - j];
            }
        }

        y_vec[i] = output[t];
    }

    let columns: Vec<Vec<f64>> = phi.columns().into_iter().map(|c| c.to_vec()).collect();
    let (theta, _) = least_squares(&columns, &y_vec.to_vec());
    let y_pred = phi.dot(&Array1::from(theta.clone()));
    let (denominator, numerator) = theta.split_at(den_order);
    build_result(
        numerator.to_vec(),
        [&[1.0], denominator].concat(),
        &y_vec,
        &y_pred,
    )
}

fn build_result(
    numerator: Vec<f64>,
    denominator: Vec<f64>,
    output: &Array1<f64>,
    predicted: &Array1<f64>,
) -> SignalResult<TfEstimationResult> {
    if numerator.iter().chain(&denominator).any(|c| !c.is_finite()) {
        return Err(SignalError::ComputationError(
            "The estimation of the transfer function did not converge".to_string(),
        ));
    }
    let residuals = output - predicted;
    Ok(TfEstimationResult {
        numerator: Array1::from(numerator),
        denominator: Array1::from(denominator),
        fit_percentage: calculate_fit_percentage(output, predicted),
        error_variance: residuals.mapv(|x| x * x).sum() / residuals.len().max(1) as f64,
        frequency_response: None,
        frequencies: None,
    })
}

/// Result for a system that starts at rest
fn simulated_result(
    input: &Array1<f64>,
    output: &Array1<f64>,
    numerator: Vec<f64>,
    denominator: Vec<f64>,
) -> SignalResult<TfEstimationResult> {
    let predicted = Array1::from(rational(&numerator, &denominator, &input.to_vec()));
    build_result(numerator, denominator, output, &predicted)
}

/// Solution of `Re(Z^H (y - Phi theta)) = 0`, the normal equations with instruments `Z`
fn instrumental_solution(
    instruments: &[Vec<Complex64>],
    columns: &[Vec<Complex64>],
    target: &[Complex64],
) -> SignalResult<Vec<f64>> {
    let product = |a: &[Complex64], b: &[Complex64]| -> f64 {
        a.iter().zip(b).map(|(a, b)| (a.conj() * b).re).sum()
    };
    let norm = |v: &[Complex64]| product(v, v).sqrt();
    let scales = |vs: &[Vec<Complex64>]| -> Vec<f64> {
        vs.iter()
            .map(|v| Some(norm(v)).filter(|n| *n > 0.0).unwrap_or(1.0))
            .collect()
    };
    let (rows, units) = (scales(instruments), scales(columns));
    let size = columns.len();
    let matrix = Array2::from_shape_fn((size, size), |(i, j)| {
        product(&instruments[i], &columns[j]) / (rows[i] * units[j])
    });
    let right = Array1::from_shape_fn(size, |i| product(&instruments[i], target) / rows[i]);
    let solution = scirs2_linalg::solve(&matrix.view(), &right.view(), None).map_err(|e| {
        SignalError::ComputationError(format!("The input does not excite the system enough: {e}"))
    })?;
    Ok(solution.iter().zip(&units).map(|(x, u)| x / u).collect())
}

/// Frequency domain estimation from the discrete Fourier transforms of the whole signals
///
/// For a finite record, `A Y = B U + T` holds exactly, where the polynomial `T` comes from the samples before
/// the first and after the last one (R. Pintelon and J. Schoukens, System Identification, 2nd edition,
/// section 2.5). It is solved by iterated least squares with the weight `1 / |A|` of the last denominator
/// (C. K. Sanathanan and J. Koerner, IEEE Trans. Automat. Contr. 8, 1963), and then with the output of the
/// model as instrument, which removes the bias by a coloured disturbance.
fn estimate_tf_frequency_domain(
    input: &Array1<f64>,
    output: &Array1<f64>,
    fs: f64,
    num_order: usize,
    den_order: usize,
) -> SignalResult<TfEstimationResult> {
    let n = input.len();
    let transient = num_order.max(den_order);
    let count = num_order + den_order + 1 + transient;
    if n <= count {
        return Err(SignalError::ValueError(format!(
            "{n} samples are not enough to estimate {count} parameters"
        )));
    }
    let bins = n / 2 + 1;
    let u = &scirs2_fft::fft(&input.to_vec(), None)?[..bins];
    let y = &scirs2_fft::fft(&output.to_vec(), None)?[..bins];
    let delay = |bin: usize, k: usize| {
        let turns = ((bin * k) % n) as f64 / n as f64;
        Complex64::from_polar(1.0, -2.0 * std::f64::consts::PI * turns)
    };
    let polynomial = |coefficients: &[f64], bin: usize| -> Complex64 {
        let terms = coefficients.iter().enumerate();
        terms.map(|(k, c)| delay(bin, k) * *c).sum()
    };
    // The frequencies 0 and fs / 2 appear once in the spectrum, the others twice
    let weight = |bin: usize| {
        if bin == 0 || 2 * bin == n {
            1.0
        } else {
            2.0_f64.sqrt()
        }
    };
    let regressors = |y: &[Complex64], a: &[f64]| -> Vec<Vec<Complex64>> {
        let scale: Vec<Complex64> = (0..bins).map(|i| weight(i) / polynomial(a, i)).collect();
        let column = |k: usize, signal: &dyn Fn(usize) -> Complex64| -> Vec<Complex64> {
            (0..bins)
                .map(|i| delay(i, k) * signal(i) * scale[i])
                .collect()
        };
        let one = Complex64::new(1.0, 0.0);
        (1..=den_order)
            .map(|k| column(k, &|i| -y[i]))
            .chain((0..=num_order).map(|k| column(k, &|i| u[i])))
            .chain((0..transient).map(|k| column(k, &|_| one)))
            .collect()
    };

    let mut a = vec![1.0];
    let mut theta = vec![0.0; count];
    for iteration in 0..200 {
        let columns = regressors(y, &a);
        let target: Vec<Complex64> = (0..bins)
            .map(|i| y[i] * weight(i) / polynomial(&a, i))
            .collect();
        // The iteration without instruments brings the model close to the system
        let next = if iteration < 10 {
            let split =
                |v: &[Complex64]| -> Vec<f64> { v.iter().flat_map(|z| [z.re, z.im]).collect() };
            let columns: Vec<Vec<f64>> = columns.iter().map(|c| split(c)).collect();
            least_squares(&columns, &split(&target)).0
        } else {
            let clean: Vec<Complex64> = (0..bins)
                .map(|i| {
                    let b = polynomial(&theta[den_order..den_order + num_order + 1], i);
                    let t = polynomial(&theta[den_order + num_order + 1..], i);
                    (b * u[i] + t) / polynomial(&a, i)
                })
                .collect();
            instrumental_solution(&regressors(&clean, &a), &columns, &target)?
        };
        let change = next
            .iter()
            .zip(&theta)
            .fold(0.0, |m: f64, (a, b)| m.max((a - b).abs()));
        let size = next.iter().fold(0.0, |m: f64, a| m.max(a.abs()));
        theta = next;
        a = stabilised([&[1.0], &theta[..den_order]].concat());
        if iteration > 10 && change <= 1e-13 * size {
            break;
        }
    }

    // Output of the model with its transient
    let b = &theta[den_order..den_order + num_order + 1];
    let t = &theta[den_order + num_order + 1..];
    let half: Vec<Complex64> = (0..bins)
        .map(|i| (polynomial(b, i) * u[i] + polynomial(t, i)) / polynomial(&a, i))
        .collect();
    let predicted = Array1::from(scirs2_fft::irfft(&half, Some(n))?);
    let response = (0..bins)
        .map(|i| polynomial(b, i) / polynomial(&a, i))
        .collect();
    let result = build_result(b.to_vec(), a.clone(), output, &predicted)?;
    Ok(TfEstimationResult {
        frequency_response: Some(response),
        frequencies: Some(Array1::from_shape_fn(bins, |i| i as f64 * fs / n as f64)),
        ..result
    })
}

/// Refined instrumental variables (P. C. Young and A. J. Jakeman, Int. J. Control 29, 1979)
///
/// The instruments are the output that the last model makes from the input, free of the disturbance; input,
/// output and instruments pass through the filter `1 / A`. The fixed point is a minimum of the error of the
/// simulated output.
fn estimate_tf_instrumental_variable(
    input: &Array1<f64>,
    output: &Array1<f64>,
    _fs: f64,
    num_order: usize,
    den_order: usize,
) -> SignalResult<TfEstimationResult> {
    let (u, y) = (input.to_vec(), output.to_vec());
    let regressors = |y: &[f64], a: &[f64]| -> Vec<Vec<f64>> {
        let (y, u) = (rational(&[1.0], a, y), rational(&[1.0], a, &u));
        (1..=den_order)
            .map(|k| delayed(&y, k, -1.0))
            .chain((0..=num_order).map(|k| delayed(&u, k, 1.0)))
            .collect()
    };
    let complex = |columns: Vec<Vec<f64>>| -> Vec<Vec<Complex64>> {
        let convert = |c: Vec<f64>| c.into_iter().map(Complex64::from).collect();
        columns.into_iter().map(convert).collect()
    };

    let (mut theta, _) = least_squares(&regressors(&y, &[1.0]), &y);
    let mut a = stabilised([&[1.0], &theta[..den_order]].concat());
    for _ in 0..200 {
        let clean = rational(&theta[den_order..], &a, &u);
        let target = rational(&[1.0], &a, &y);
        let target: Vec<Complex64> = target.into_iter().map(Complex64::from).collect();
        let next = instrumental_solution(
            &complex(regressors(&clean, &a)),
            &complex(regressors(&y, &a)),
            &target,
        )?;
        let change = next
            .iter()
            .zip(&theta)
            .fold(0.0, |m: f64, (a, b)| m.max((a - b).abs()));
        let size = next.iter().fold(0.0, |m: f64, a| m.max(a.abs()));
        theta = next;
        a = stabilised([&[1.0], &theta[..den_order]].concat());
        if change <= 1e-13 * size {
            break;
        }
    }
    simulated_result(input, output, theta[den_order..].to_vec(), a)
}

/// Subspace-based transfer function estimation via the N4SID algorithm
///
/// The denominator is the characteristic polynomial of the state matrix found by [`n4sid_identification`]
/// (recursion of Faddeev and LeVerrier). With it, the numerator is a linear least squares problem for the
/// simulated output, for which any order can be chosen.
fn estimate_tf_subspace(
    input: &Array1<f64>,
    output: &Array1<f64>,
    _fs: f64,
    num_order: usize,
    den_order: usize,
) -> SignalResult<TfEstimationResult> {
    let n_samples = input.len();
    let mut denominator = vec![1.0];
    if den_order > 0 {
        // The effect of the unknown state before the past horizon, which disturbs the estimate for noisy
        // data, decreases with the horizon; the rows of the Hankel matrices must stay less than columns
        let horizon = (den_order + 12).min((n_samples + 1).saturating_sub(den_order) / 6);
        if horizon <= den_order {
            return Err(SignalError::ValueError(format!(
                "Insufficient data for subspace (N4SID) estimation: {n_samples} samples for the order \
                 {den_order}"
            )));
        }
        let (a_mat, ..) = n4sid_identification(input, output, den_order, horizon, horizon)?;
        let mut m = Array2::<f64>::eye(den_order);
        for k in 1..=den_order {
            m = a_mat.dot(&m);
            let coefficient = -m.diag().sum() / k as f64;
            denominator.push(coefficient);
            m.diag_mut().mapv_inplace(|x| x + coefficient);
        }
    }
    if !is_stable(&denominator) {
        return Err(SignalError::ComputationError(format!(
            "The subspace estimate is not stable, denominator {denominator:?}"
        )));
    }
    let filtered = rational(&[1.0], &denominator, &input.to_vec());
    let columns: Vec<Vec<f64>> = (0..=num_order)
        .map(|k| delayed(&filtered, k, 1.0))
        .collect();
    let (numerator, _) = least_squares(&columns, &output.to_vec());
    simulated_result(input, output, numerator, denominator)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Simulate a discrete-time SISO state-space system
    /// `x[k+1] = A x[k] + B u[k]`, `y[k] = C x[k] + D u[k]` given a driving
    /// input sequence, returning the resulting output sequence.
    fn simulate_second_order_system(
        a: [[f64; 2]; 2],
        b: [f64; 2],
        c: [f64; 2],
        d: f64,
        input: &[f64],
    ) -> Vec<f64> {
        let mut x = [0.0_f64, 0.0_f64];
        let mut output = Vec::with_capacity(input.len());
        for &u in input {
            let y = c[0] * x[0] + c[1] * x[1] + d * u;
            output.push(y);
            let x_next = [
                a[0][0] * x[0] + a[0][1] * x[1] + b[0] * u,
                a[1][0] * x[0] + a[1][1] * x[1] + b[1] * u,
            ];
            x = x_next;
        }
        output
    }

    /// Deterministic pseudo-random sequence in `[-0.5, 0.5]` (xorshift64),
    /// used as a persistently-exciting input for identification.
    fn pseudo_random_sequence(n: usize, seed: u64) -> Vec<f64> {
        let mut state = seed;
        (0..n)
            .map(|_| {
                state ^= state << 13;
                state ^= state >> 7;
                state ^= state << 17;
                (state as f64 / u64::MAX as f64) - 0.5
            })
            .collect()
    }

    #[test]
    fn test_estimate_tf_subspace_recovers_known_system() {
        // A known, stable 2nd-order system with characteristic polynomial
        // det(zI-A) = z^2 - 0.8z + 0.16, i.e. denominator [1, -0.8, 0.16]
        // in this module's z^-1 convention.
        let a = [[0.0, 1.0], [-0.16, 0.8]];
        let b = [0.0, 1.0];
        let c = [1.0, 0.0];
        let d = 0.0;

        let n = 400;
        let input = pseudo_random_sequence(n, 12345);
        let output = simulate_second_order_system(a, b, c, d, &input);

        let input = Array1::from_vec(input);
        let output = Array1::from_vec(output);

        let result =
            estimate_transfer_function(&input, &output, 1.0, 2, 2, TfEstimationMethod::Subspace)
                .expect("subspace estimation should succeed");

        // The fabricated implementation always silently aliased to
        // ordinary least squares; a genuine subspace identification should
        // recover the true denominator (up to numerical precision) from
        // this noiseless simulation.
        assert!(
            result.fit_percentage > 95.0,
            "fit_percentage={}",
            result.fit_percentage
        );
        assert!(
            (result.denominator[1] - (-0.8)).abs() < 0.05,
            "denominator={:?}",
            result.denominator
        );
        assert!(
            (result.denominator[2] - 0.16).abs() < 0.05,
            "denominator={:?}",
            result.denominator
        );
    }

    #[test]
    fn test_estimate_tf_subspace_differs_from_least_squares() {
        // On noiseless data both a genuine subspace estimator and ARX
        // least squares are consistent and converge to (numerically) the
        // same truth, so this adds measurement noise on the output (which
        // biases ordinary ARX least squares differently than the subspace
        // approach) to verify the two methods are not simply computing the
        // same thing end-to-end -- the old stub always returned the plain
        // least-squares estimate verbatim for the Subspace method.
        let a = [[0.0, 1.0], [-0.25, 0.6]];
        let b = [0.0, 1.0];
        let c = [1.0, 0.3];
        let d = 0.0;

        let n = 200;
        let input = pseudo_random_sequence(n, 999);
        let clean_output = simulate_second_order_system(a, b, c, d, &input);
        let measurement_noise = pseudo_random_sequence(n, 42);
        let output: Vec<f64> = clean_output
            .iter()
            .zip(measurement_noise.iter())
            .map(|(&y, &noise)| y + 0.3 * noise)
            .collect();

        let input = Array1::from_vec(input);
        let output = Array1::from_vec(output);

        let subspace =
            estimate_transfer_function(&input, &output, 1.0, 2, 2, TfEstimationMethod::Subspace)
                .expect("subspace estimation should succeed");
        let least_squares = estimate_transfer_function(
            &input,
            &output,
            1.0,
            2,
            2,
            TfEstimationMethod::LeastSquares,
        )
        .expect("least squares estimation should succeed");

        let denom_diff: f64 = subspace
            .denominator
            .iter()
            .zip(least_squares.denominator.iter())
            .map(|(&a, &b)| (a - b).abs())
            .sum();
        assert!(
            denom_diff > 1e-6,
            "subspace and least-squares denominators are identical: {:?} vs {:?}",
            subspace.denominator,
            least_squares.denominator
        );
    }

    /// `y = B / A u + H e` with `B = [0, 0.7, 0.3]`, `A = [1, -1.2, 0.5]`
    fn planted(n: usize, h_numerator: &[f64], h_denominator: &[f64]) -> (Array1<f64>, Array1<f64>) {
        let u = pseudo_random_sequence(n, 12345);
        let e: Vec<f64> = pseudo_random_sequence(n, 999)
            .iter()
            .map(|e| 0.3 * e)
            .collect();
        let noise = rational(h_numerator, h_denominator, &e);
        let clean = rational(&[0.0, 0.7, 0.3], &[1.0, -1.2, 0.5], &u);
        let y = clean.iter().zip(&noise).map(|(c, e)| c + e).collect();
        (Array1::from(u), y)
    }

    const ALL: [TfEstimationMethod; 4] = [
        TfEstimationMethod::LeastSquares,
        TfEstimationMethod::FrequencyDomain,
        TfEstimationMethod::InstrumentalVariable,
        TfEstimationMethod::Subspace,
    ];

    fn distance(result: &TfEstimationResult) -> f64 {
        let b = result.numerator.iter().zip([0.0, 0.7, 0.3, 0.0]);
        let a = result.denominator.iter().zip([1.0, -1.2, 0.5, 0.0]);
        b.chain(a).fold(0.0, |m, (x, y)| m.max((x - y).abs()))
    }

    #[test]
    fn exact_data() {
        let (u, y) = planted(300, &[0.0], &[1.0]);
        for method in ALL {
            for numerator in 2..4 {
                let result =
                    estimate_transfer_function(&u, &y, 5.0, numerator, 2, method).expect("tf");
                assert!(distance(&result) < 1e-9, "{method:?} {result:?}");
                assert!(result.fit_percentage > 99.999_999);
            }
        }
        // The middle of a record: only the methods which allow for the state before it
        let cut = |x: &Array1<f64>| x.slice(scirs2_core::ndarray::s![100..]).to_owned();
        for method in [ALL[0], ALL[1]] {
            let result =
                estimate_transfer_function(&cut(&u), &cut(&y), 5.0, 2, 2, method).expect("tf");
            assert!(distance(&result) < 1e-9, "{method:?} {result:?}");
        }
        let result = estimate_transfer_function(&u, &y, 5.0, 2, 2, ALL[1]).expect("tf");
        let (frequencies, response) = (
            result.frequencies.expect("frequencies"),
            result.frequency_response.expect("response"),
        );
        assert!((frequencies[150] - 2.5).abs() < 1e-15);
        // At fs / 2, z = -1
        assert!((response[150] - Complex64::new((-0.7 + 0.3) / 2.7, 0.0)).norm() < 1e-9);
    }

    // Minimum of the error of the simulated output: scipy.optimize.least_squares
    #[test]
    fn instrumental_variables_reach_the_output_error_minimum() {
        let (u, y) = planted(400, &[1.0], &[1.0]);
        let result = estimate_transfer_function(&u, &y, 1.0, 2, 2, ALL[2]).expect("tf");
        let expected = [
            0.013613935650562287,
            0.6924685640212408,
            0.30383181597035297,
            1.0,
            -1.2015151167924503,
            0.5015319044658528,
        ];
        for (found, expected) in result
            .numerator
            .iter()
            .chain(&result.denominator)
            .zip(expected)
        {
            assert!((found - expected).abs() < 1e-8, "{result:?}");
        }
    }

    #[test]
    fn coloured_disturbance() {
        // A moving average at the output, far from the denominator of the system
        let (u, y) = planted(4000, &[1.0, 0.9, 0.8], &[1.0]);
        let error = |method| {
            let result = estimate_transfer_function(&u, &y, 1.0, 2, 2, method).expect("tf");
            distance(&result)
        };
        assert!(error(ALL[0]) > 0.05);
        for (method, limit) in ALL[1..].iter().zip([0.02, 0.02, 0.04]) {
            assert!(error(*method) < limit, "{method:?} {}", error(*method));
        }
    }
}
