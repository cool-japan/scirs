# scirs2-stats

[![crates.io](https://img.shields.io/crates/v/scirs2-stats.svg)](https://crates.io/crates/scirs2-stats)
[![License](https://img.shields.io/badge/license-Apache--2.0-blue.svg)](../LICENSE)
[![Documentation](https://img.shields.io/docsrs/scirs2-stats)](https://docs.rs/scirs2-stats)
[![Status](https://img.shields.io/badge/status-stable-brightgreen)]()

**Comprehensive statistical computing for Rust** — part of the [SciRS2](https://github.com/cool-japan/scirs) scientific computing ecosystem.

`scirs2-stats` is the statistical backbone of SciRS2, providing a production-ready, pure-Rust implementation of probability distributions, hypothesis testing, Bayesian inference, survival analysis, MCMC sampling, Gaussian processes, copulas, and much more. The API mirrors SciPy's `stats` module where sensible, and goes further with causal inference, sequential Monte Carlo and statistics for time series.

---

**0.6.8:** `FactorAnalysis::fit` works; permutations, `chi2`, `t(ν).ppf` far in the tails, `kurtosis` of five numbers, the samples of `BayesianAnalysisWorkflow`, DIC, WAIC, LOO, the Johansen test, VECM, LIML and the Sargan test are repaired; `qmc::sobol` uses the generator of `scirs2-core`. Known issues: `vonmises.cdf`, the p-values of `ks_2samp`, `dagostino_k2`, `anderson_darling` and `tukey_hsd`, `chi2_gof`, `chi2_contingency`, some methods of `quantile`. See CHANGELOG.md `[0.6.8]`.

**0.6.7:** `AdvancedMultivariateAnalysis::fit`, which returned fixed numbers, is an error that names the implementations that exist. `multivariate::PCA`: explained variance ratio relative to the whole data, randomized solver with more samples than features; `IncrementalPCA` rewritten. See CHANGELOG.md `[0.6.7]`.

**0.6.6:** Gamma `ppf`/`cdf`/`sf`/`pdf` rewritten on the shared regularized-incomplete-gamma kernel; `TruncatedNormal` `pdf`/`cdf`/`ppf` hold tail masses relative to a reference density (no `Phi(b) - Phi(a)` cancellation); about 46 private Abramowitz-Stegun / Zelen-Severo erf/Phi approximations and about 30 private inverse-normal approximations replaced by the exact `scirs2_core::numeric::erf` kernels; `linear_regression` takes coefficients, rank and standard errors from one SVD of the column-equilibrated design; `shapiro` / `shapiro_wilk` are Royston's AS R94 (3 <= n <= 5000); a confidence level or alpha outside (0, 1) is rejected instead of clamped. See CHANGELOG.md `[0.6.6]`.

## Overview

Modern statistical workflows demand more than descriptive statistics and p-values. `scirs2-stats` covers:

- **Classical statistics**: descriptive measures, about 40 distributions, hypothesis tests, regression
- **Bayesian inference**: conjugate priors, MCMC (MH, HMC, NUTS, Gibbs, slice), SMC/particle filter, hierarchical models, Bayesian networks
- **Survival analysis**: Kaplan-Meier, Nelson-Aalen, Cox PH, AFT models, competing risks
- **Causal inference**: causal graphs (DAGs), do-calculus queries, cointegration tests
- **Dependence modelling**: copulas (Frank, Clayton, Gumbel, Gaussian, Student-t)
- **Advanced distributions**: GPD, stable, von Mises-Fisher, truncated, Tweedie
- **Multiple testing & effect sizes**: FDR control, Bonferroni, BH, BY, Holm; Cohen's d, eta-squared, omega-squared

---

## Feature List (v0.6.8)

### Descriptive Statistics
- Mean, median, trimmed mean, geometric mean, harmonic mean
- Variance, standard deviation, MAD, IQR, range, coefficient of variation, Gini coefficient
- Skewness, kurtosis (Fisher and Pearson), moments
- Pearson, Spearman, Kendall tau, partial correlation, intraclass correlation (ICC)
- Quantiles, percentiles, box-plot statistics, winsorized statistics

### Probability Distributions
- **Continuous**: Normal, Uniform, Student-t, Chi-square, F, Gamma, Beta, Exponential, Laplace, Logistic, Cauchy, Pareto, Weibull, Lognormal, inverse Gaussian, Gumbel, Fréchet, generalized extreme value
- **Discrete**: Poisson, Bernoulli, Binomial, Geometric, Hypergeometric, Negative Binomial
- **Multivariate**: Multivariate Normal, Lognormal and t, Dirichlet, Wishart, Inverse-Wishart, Multinomial, von Mises-Fisher
- **Circular**: von Mises, wrapped Cauchy
- **Heavy-tailed / special**:
  - Generalized Pareto Distribution (GPD) with MLE and PWM fitting
  - Stable distributions (alpha-stable) with characteristic function
  - von Mises-Fisher distribution on the sphere
  - Truncated normal, exponential, gamma and beta distributions
  - Tweedie distribution (compound Poisson-Gamma, power variance)

### Hypothesis Testing
- **Parametric**: one-/two-/paired-sample t-tests, one-way ANOVA, Tukey HSD
- **Nonparametric**: Mann-Whitney U, Wilcoxon signed-rank, Kruskal-Wallis, Friedman
- **Normality**: Shapiro-Wilk, Anderson-Darling, D'Agostino's K²
- **Goodness-of-fit**: Kolmogorov-Smirnov (one- and two-sample), Chi-square
- **Homogeneity**: Levene, Bartlett, Brown-Forsythe
- **Multiple testing corrections**: Bonferroni, Benjamini-Hochberg (BH), Benjamini-Yekutieli (BY), Holm, Hochberg, Šidák
- **Effect size measures**: Cohen's d, Hedges' g, Glass's delta, eta-squared, partial eta-squared, omega-squared

### Regression Analysis
- Simple and multiple linear regression, polynomial regression
- Ridge (L2), Lasso (L1), Elastic Net regularized regression
- Robust regression: RANSAC, Huber, bisquare, Theil-Sen, least trimmed squares, Passing-Bablok
- Stepwise selection by AIC and BIC, group lasso, orthogonal distance regression

### Bayesian Statistics & MCMC
- Conjugate priors (Beta-Binomial, Gamma-Poisson, Normal-Normal, ...)
- Markov Chain Monte Carlo:
  - Metropolis-Hastings with adaptive proposals
  - Hamiltonian Monte Carlo (HMC)
  - No-U-Turn Sampler (NUTS)
  - Gibbs sampling
  - Slice sampling
- **Sequential Monte Carlo (SMC)**: bootstrap particle filter, SMC sampler with tempering, model comparison
- Hierarchical Bayesian models
- Bayesian networks (DAG structure, exact and approximate inference)
- Variational inference: ADVI, stochastic and black-box variational inference, normalizing flows, Stein variational gradient descent

### Gaussian Processes

- Squared-exponential, Matern (1/2, 3/2, 5/2), periodic, white-noise kernels and sums of them
- GP regression with predicted standard deviation
- Streaming GP regression (`online`)

### Survival Analysis
- Kaplan-Meier estimator with confidence bands
- Nelson-Aalen cumulative hazard estimator
- Cox proportional hazards model (partial likelihood, Breslow baseline)
- Accelerated Failure Time (AFT) models (`survival::AftModel`)
- Competing risks: cumulative incidence, cause-specific hazard, Gray's test, Fine-Gray model
- Log-rank test
- Shared and nested frailty models

### Copulas & Dependence Modelling
- Parametric copulas: Frank, Clayton, Gumbel, Gaussian, Student-t
- Copula fitting by maximum likelihood, tail dependence coefficients
- Sampling from copulas

### Mixture Models

- Gaussian Mixture Models with EM and variational EM, selection of the number of components
- Robust and streaming GMM

### Causal Inference
- Causal graph representation (DAGs) and structure learning (PC, FCI, LiNGAM, score-based search)
- D-separation and Markov blanket queries
- Cointegration testing (Engle-Granger, Johansen trace and eigenvalue tests)
- do-calculus, back-door and front-door criteria, identification algorithm; linear structural equation models
- Effect estimation: instrumental variables, difference in differences, synthetic control, regression discontinuity, inverse probability weighting

### Time-Series-Oriented Statistics
- Dynamic Factor Models (DFM) with EM fitting
- Time-Varying Parameter VAR (TVP-VAR) with Kalman filter
- Hidden Markov Models (HMM) — Baum-Welch, Viterbi
- Stationarity tests: ADF, KPSS, Phillips-Perron, Zivot-Andrews
- Spectral density estimation: periodogram, Bartlett, Welch, coherence, spectral Granger causality

### Compositional & Spatial Data
- Compositional data analysis: Aitchison geometry, ALR/CLR/ILR transforms, Dirichlet MLE
- Spatial statistics: empirical variogram, Moran's I, local Moran statistics, Geary's C, Ripley's functions

### Panel Data & Hierarchical Models
- Panel data models: fixed effects (one- and two-way), random effects, first differences, Arellano-Bond, Blundell-Bond, count data
- Linear mixed models with REML
- Hausman and Sargan tests

### Quasi-Monte Carlo Sampling
- Sobol, Halton, Niederreiter sequences and digital nets
- Latin hypercube sampling
- Scrambling (Owen, digital shift)

---

## Quick Start

Add to your `Cargo.toml`:

```toml
[dependencies]
scirs2-stats = "0.6.8"
```

### Basic Descriptive Statistics

```rust
use scirs2_core::ndarray::array;
use scirs2_stats::{mean, median, std, var, skew, kurtosis, pearson_r};

let data = array![1.0f64, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0];

let m    = mean(&data.view()).unwrap();          // 5.5
let med  = median(&data.view()).unwrap();         // 5.5
let s    = std(&data.view(), 1, None).unwrap();  // sample std dev
let sk   = skew(&data.view(), false, None).unwrap();
let kurt = kurtosis(&data.view(), true, false, None).unwrap();

println!("mean={m:.3}, median={med:.3}, std={s:.3}, skew={sk:.3}, kurtosis={kurt:.3}");
```

### Hypothesis Testing with Multiple Testing Correction

```rust
use scirs2_core::ndarray::array;
use scirs2_stats::tests::ttest::Alternative;
use scirs2_stats::{multiple_testing::benjamini_hochberg, ttest_ind};

let group_a = array![5.1f64, 4.9, 6.2, 5.7, 5.5, 5.0];
let group_b = array![4.8f64, 5.2, 5.1, 4.7, 4.9, 4.6];

let result = ttest_ind(&group_a.view(), &group_b.view(), true, Alternative::TwoSided, "omit").unwrap();
println!("t = {:.4}, p = {:.4}", result.statistic, result.pvalue);

// Multiple testing correction over a collection of p-values
let p_values = vec![0.01, 0.04, 0.20, 0.003, 0.15];
let corrected = benjamini_hochberg(&p_values, 0.05).unwrap();
println!("BH-adjusted p-values: {:?}", corrected.pvalues_corrected);
```

### Sequential Monte Carlo (Particle Filter)

```rust
use scirs2_core::ndarray::array;
use scirs2_core::random::rngs::SmallRng;
use scirs2_core::random::SeedableRng;
use scirs2_stats::mcmc::smc::{effective_sample_size, resample, ResamplingStrategy};

// Particle weights (e.g. from an observation likelihood update)
let weights = array![0.4_f64, 0.3, 0.2, 0.1];
let ess = effective_sample_size(&weights); // diagnostic: resample when ess/n < threshold

let mut rng = SmallRng::seed_from_u64(42);
let parent_indices = resample(&weights, ResamplingStrategy::Systematic, &mut rng).unwrap();
```

The full `ParticleFilter<O, T, P>` struct (bootstrap particle filter) is generic over user-supplied observation-model, transition-kernel, and prior
types — see `scirs2_stats::mcmc::smc` on docs.rs for a complete end-to-end example.

### Survival Analysis

```rust
use scirs2_stats::survival::{KaplanMeier, CoxPH, NelsonAalen};

// Kaplan-Meier estimator (events: true = event occurred, false = censored)
let times  = vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0];
let events = vec![true, true, false, true, false, true, true, false, true];

let km = KaplanMeier::fit(&times, &events).unwrap();
println!("Median survival time: {:?}", km.median_survival());

// Nelson-Aalen cumulative hazard: `cumulative_hazard` is a `Vec<f64>` field
// parallel to `times` (H(t) at each unique event time), not a callable.
let na = NelsonAalen::fit(&times, &events).unwrap();
println!("Cumulative hazard at each event time: {:?}", na.cumulative_hazard);
```

### Copula Modelling

```rust
use scirs2_stats::copulas::{ClaytonCopula, Copula};

let clayton = ClaytonCopula::new(2.0).unwrap(); // theta=2; `new` rejects 0 and values below -1
let (u, v) = (0.3f64, 0.7);
println!("C({u},{v}) = {:.4}", clayton.cdf(u, v));
println!("c({u},{v}) = {:.4}", clayton.pdf(u, v));
```

(`scirs2_stats::copulas` has the bivariate Gaussian, Student-t, Clayton, Gumbel and Frank copulas.
Vine copulas are not available.)

### Gaussian Process Regression

```rust
use scirs2_core::ndarray::array;
use scirs2_stats::gaussian_process::{GaussianProcess, Matern52, ZeroPrior};

// One row per sample, one column per feature
let x_train = array![[0.0_f64], [1.0], [2.0], [3.0]];
let y_train = array![0.0_f64, 0.8, 0.9, 0.1];
let x_test = array![[0.5_f64], [1.5]];

let kernel = Matern52::new(1.0, 1.0);           // length_scale=1.0, signal_variance=1.0
let mut gp = GaussianProcess::new(kernel, ZeroPrior, 1e-6); // (kernel, mean prior, noise)

gp.fit(&x_train, &y_train).unwrap();
let (mean_pred, std_pred) = gp.predict_with_std(&x_test).unwrap();
```

---

## API Overview

| Module | Description |
|---|---|
| crate root (`mean`, `var`, `skew`, …) | Descriptive statistics: mean, variance, skewness, quantiles |
| `distributions` | Probability distributions with pdf/cdf/rvs |
| `distributions::multivariate` | Multivariate Normal, Dirichlet, Wishart, von Mises-Fisher |
| `distributions::generalized_pareto` | GPD fitting and inference |
| `distributions::stable` | Alpha-stable distributions |
| `distributions::truncated` | Truncated normal, exponential, gamma, beta |
| `distributions::tweedie` | Tweedie / compound Poisson-Gamma |
| `tests` | Parametric and nonparametric hypothesis tests |
| `multiple_testing` | Bonferroni, BH, BY, Holm corrections |
| `effect_size` | Cohen's d, eta-squared, omega-squared |
| `regression` | Linear, ridge, lasso, elastic net, robust regression |
| `bayesian` | Conjugate priors, regression, hierarchical models, variational inference |
| `mcmc` | Metropolis-Hastings, HMC, NUTS, Gibbs, slice, SMC |
| `mcmc::smc` | Sequential Monte Carlo / particle filters |
| `gaussian_process` | GP regression |
| `survival` | Kaplan-Meier, Nelson-Aalen, Cox PH, AFT, competing risks |
| `copulas` | Frank, Clayton, Gumbel, Gaussian, Student-t copulas |
| `causal` | do-calculus, identification, instrumental variables, linear SEM |
| `causal_graph` | Causal DAGs, d-separation, structure learning, effect estimators |
| `cointegration` | Engle-Granger, Johansen tests |
| `hmm` | Hidden Markov Models (Baum-Welch, Viterbi) |
| `bayesian_network` | Bayesian network inference |
| `dynamic_factor` | Dynamic factor models (DFM) |
| `tvp_var` | Time-varying parameter VAR |
| `information` | Mutual information, KL divergence, entropy |
| `stationarity` | ADF, KPSS, Phillips-Perron, Zivot-Andrews |
| `spectral_density` | Periodogram, Bartlett, Welch, coherence |
| `compositional` | Aitchison geometry, ALR/CLR/ILR transforms |
| `spatial_stats` | Variogram, Moran's I, Geary's C, Ripley's functions |
| `panel` | Fixed/random effects and dynamic panel models, linear mixed models |
| `extreme_value` | GEV, GPD, block maxima, peaks-over-threshold |
| `nonparametric`, `kde` | Rank tests, kernel density estimation |
| `robust` | Robust location and scale estimators |
| `sampling`, `bootstrap` | Bootstrap (simple, stratified, block), permutation, confidence intervals |
| `qmc` | Sobol, Halton, Latin hypercube, digital nets |
| `random` | Random variate generation utilities |

---

## Feature Flags

| Flag | Description |
|---|---|
| `parallel` | Enable Rayon-based parallel computation (recommended; delegates to `scirs2-core/parallel`) |
| `memmap` | Memory-mapped file support for large datasets |
| `python` | Python interop layer (delegates to `scirs2-core/python`) |
| `symbolic` | Symbolic MLE via `scirs2-symbolic` — exact symbolic gradients for `mle::derive` / `mle_symbolic` |
| `gpu` | GPU abstraction layer (delegates to `scirs2-core/gpu`) |
| `wgpu` | Pure-Rust WebGPU compute kernels for batch distribution evaluation (requires `gpu`) |
| `cuda` | Pure-Rust direct `oxicuda-*` CUDA path (NVIDIA-only, runtime-probed, no C/Fortran) |
| `memory_tracking` | Real RSS-based memory tracking for the SciPy benchmark framework (opt-in) |

SIMD-accelerated inner loops (via `scirs2-core`) and `serde`-based serialization are compiled in
unconditionally — they are dependencies of this crate, not optional Cargo features of it.

Default features: none (pure Rust, no C/Fortran dependencies).

---

## Links

- [SciRS2 project](https://github.com/cool-japan/scirs)
- [docs.rs](https://docs.rs/scirs2-stats)
- [crates.io](https://crates.io/crates/scirs2-stats)
- [TODO.md](./TODO.md)

## License

Apache License 2.0. See [LICENSE](../LICENSE) for details.
