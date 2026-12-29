# scirs2-optimize

[![crates.io](https://img.shields.io/crates/v/scirs2-optimize.svg)](https://crates.io/crates/scirs2-optimize)
[![License](https://img.shields.io/badge/license-Apache--2.0-blue.svg)](../LICENSE)
[![Documentation](https://img.shields.io/docsrs/scirs2-optimize)](https://docs.rs/scirs2-optimize)

**Comprehensive optimization algorithms for Rust** — part of the [SciRS2](https://github.com/cool-japan/scirs) scientific computing ecosystem.

`scirs2-optimize` is a production-ready, pure-Rust optimization library providing classical numerical methods through state-of-the-art algorithms: mixed-integer programming, semidefinite and conic programming, NSGA-III multi-objective optimization, stochastic gradient methods with variance reduction, Bayesian optimization (constrained, multi-fidelity, transfer, warm-start), game-theoretic formulations, bilevel optimization, and combinatorial solvers.

---

**0.6.8:** Hessians by finite differences use the right step, `trust_region_exact` needs fewer steps, and the Sobol points are those of `scirs2-core`. Known issues: `minimize_constrained` violates inequality constraints, `LBFGSB` returns the start with `success: true`, `SR1` and `TrustKrylov` end away from the minimum, and only `NelderMead` respects bounds. See CHANGELOG.md `[0.6.8]`.

**0.6.6:** the Bayesian-optimisation acquisition functions (EI, PI, constrained, multi-fidelity, transfer, SMAC, global, NAS predictor, ...) use the tail-accurate `scirs2_core::numeric::erf` Phi / phi instead of private approximations. See CHANGELOG.md `[0.6.6]`.

## Overview

Optimization problems appear across all of scientific computing: fitting models to data, engineering design, portfolio construction, neural network training, logistics scheduling, and mechanism design. `scirs2-optimize` covers:

- **Continuous optimization**: unconstrained, constrained (equality, inequality, bounds), conic
- **Discrete & combinatorial**: mixed-integer programming, branch-and-bound, matching, knapsack, tours
- **Global optimization**: Bayesian optimization, DIRECT, differential evolution, metaheuristics
- **Multi-objective**: NSGA-II, NSGA-III, scalarization, epsilon-constraint
- **Stochastic & online**: SGD variants, Adam, variance reduction (SVRG, SARAH), schedules
- **Structured problems**: game theory, bilevel, minimax, robust optimization, decomposition, Markov decision processes

---

## Feature List (v0.6.8)

### Unconstrained Optimization
- Nelder-Mead simplex with adaptive parameter selection
- BFGS and L-BFGS (limited-memory) quasi-Newton methods
- L-BFGS-B: L-BFGS extended with bound constraints. Known issue in 0.6.8: it returns the starting point for Rosenbrock's function; use Nelder-Mead for problems with bounds, and Newton-CG or a trust region method without
- Newton-CG (Hessian-free Newton with conjugate gradient inner loop)
- Powell's direction set method with Brent line search
- Conjugate Gradient (Polak-Ribiere, Fletcher-Reeves, Hestenes-Stiefel)
- SR1 and DFP quasi-Newton updates (known issue in 0.6.8: SR1 can stop away from the minimum with `success: true`)
- Hager-Zhang (CG_DESCENT) line search

### Constrained Optimization
Known issue in 0.6.8: `minimize_constrained` does not respect inequality constraints (see "Known issues" in the CHANGELOG), and SLSQP reports success for points that violate them. Check every solution against the constraints.

- SLSQP (Sequential Least Squares Programming) with active-set QP solver
- SQP (Sequential Quadratic Programming)
- Advanced SQP with Hessian regularisation
- Trust Region Constrained (TRCON) algorithm
- Augmented Lagrangian methods with adaptive penalty
- Penalty methods (quadratic penalty, barrier, log-barrier)
- Epsilon-constraint method for generating Pareto fronts

### Conic & Convex Optimization
- **Semidefinite Programming (SDP)**: interior-point solver for SDP in standard form; max-cut and matrix completion relaxations
- **Second-Order Cone Programming (SOCP)**: cone constraints via interior-point methods
- **LP / QP interior point**: primal-dual path-following for linear and quadratic programs
- Proximal gradient methods: gradient descent with proximal operator, ADMM, Douglas-Rachford splitting
- Geometric programming via log-convex reformulation and barrier method

### Mixed Integer Programming (MIP)
- Branch and bound framework with LP relaxation at each node
- Cutting plane methods: Gomory cuts, lift-and-project cuts, column generation
- CDCL-style conflict-driven branching
- Knapsack solvers (0-1, bounded, fractional, multidimensional)

### Multi-Objective Optimization
- NSGA-II: non-dominated sorting + crowding distance selection
- NSGA-III: reference point-based selection for many-objective problems (4+ objectives)
- MOEA/D: decomposition-based multi-objective EA
- Tchebycheff scalarisation (MOEA/D)
- Epsilon-constraint method
- Pareto front approximation quality metrics (hypervolume, generational distance, IGD)

### Global Optimization
- DIRECT (Dividing RECTangles) deterministic global optimizer
- CMA-ES, monotonic basin hopping, stochastic tunnelling
- DIRECT-L (locally biased DIRECT variant)
- Multistart with clustering (systematic basin identification)
- Simulated Annealing with adaptive cooling schedules (geometric, Cauchy, fast)
- Basin-hopping with configurable local search
- Dual Annealing (hybrid fast SA + classical SA)

### Metaheuristics
- Differential Evolution (DE) with strategies: rand/1/bin, best/1/exp, rand-to-best/1; jDE self-adaptive parameter control
- Particle Swarm Optimization (PSO) with inertia weight and constriction factor variants
- Ant Colony Optimization (ACO): Ant System (AS) and Max-Min Ant System (MMAS) for combinatorial problems
- Harmony Search (HS) with dynamic memory consideration and pitch adjustment rates
- Simulated Annealing variants (fast SA, generalized SA)

### Bayesian Optimization
- Gaussian Process surrogate model with squared-exponential, Matern and rational quadratic kernels and their sums and products
- Acquisition functions: Expected Improvement (EI), Lower Confidence Bound (LCB), Probability of Improvement (PI), Thompson sampling
- **Constrained Bayesian optimization**: handles unknown feasibility constraints via separate GP models for each constraint
- **Multi-fidelity Bayesian optimization**: AR(1) coregionalization (Kennedy & O'Hagan 2000) across fidelity levels with cost-normalized Expected Improvement
- **Transfer Bayesian optimization**: task-similarity-weighted GP ensemble across source tasks with adaptively-weighted acquisition and warm-start injection
- **Warm-start BO**: reuse of previous evaluations from prior runs
- Hyperparameter optimization via marginal likelihood maximization
- Parallel / batch acquisition (batch expected improvement, batch upper confidence bound)

### Stochastic Optimization
- SGD with momentum (Polyak heavy ball), Nesterov Accelerated Gradient (NAG)
- Adam, AdamW (decoupled weight decay), AMSGrad
- RMSprop and Adadelta
- **SVRG** (Stochastic Variance Reduced Gradient) for finite-sum problems
- **SARAH / SPIDER** variance reduction with near-optimal convergence
- Learning rate schedules: step decay, cosine annealing with and without restarts, cyclic, one-cycle, polynomial decay, warm-up
- Mini-batch processing and gradient clipping (global norm, value)

### Derivative-Free Optimization
- Nelder-Mead and Powell as derivative-free fallbacks
- COBYLA (Constrained Optimization BY Linear Approximation)
- BOBYQA (Bound Optimization BY Quadratic Approximation)
- Pattern search (`PatternSearchSolver`)

### Root Finding
- Hybrid method (modified Powell / hybrd), Levenberg-Marquardt
- Broyden's good and bad methods
- Anderson acceleration for fixed-point iterations
- Krylov subspace methods (GMRES-based)

### Least Squares Optimization
- Levenberg-Marquardt with adaptive damping and Jacobian scaling
- Trust Region Reflective for bounded least squares
- Robust variants: Huber, Bisquare (Tukey), Cauchy loss functions
- Weighted least squares, total least squares
- Separable least squares (variable projection / VARPRO)
- Bounded nonlinear least squares

### Game Theory & Equilibrium
- Nash equilibrium: pure-strategy enumeration, LP-based solving for 2-player zero-sum games, support enumeration for general-sum games
- Fictitious play and replicator dynamics; dominant strategies; evolutionarily stable strategy (ESS) detection
- Cooperative game theory: Shapley value, Banzhaf power index, core membership, nucleolus, tau-value
- Leader-follower (Stackelberg-style) problems via the generic bilevel KKT reformulation (see Bilevel Optimization)

### Bilevel Optimization

- Single-level reduction of the lower level (`solve_bilevel_single_level`)
- Replacement algorithm (`solve_bilevel_replacement`)
- Penalty-based successive approximation (`solve_bilevel_psoa`)

### Decomposition Methods
- Benders decomposition for structured MIPs
- Proximal bundle method
- Dantzig-Wolfe decomposition (column generation)
- ADMM for distributed optimization

### Minimax & Robust Optimization
- Minimax problems: gradient descent-ascent, extragradient, primal-dual method
- Distributionally robust optimization (DRO): Wasserstein-ball ambiguity sets, including a CVaR (Conditional Value-at-Risk) risk-measure formulation
- Robust linear programming with uncertain right-hand side and constraint matrix
- Worst-case analysis over scenarios, affinely adjustable robust optimization, sample average approximation

### Combinatorial Optimization

- Knapsack by dynamic programming, branch and bound and greedily
- Traveling salesman problem (TSP): nearest-neighbor heuristic, 2-opt, 3-opt, Or-opt segment relocation, MST-based lower bound
- Assignment problem (Hungarian algorithm), minimum-cost matching
- Set cover, vertex cover, hitting set, graph coloring

### Convex Optimization (Proximal Methods)
- Proximal gradient descent (ISTA, FISTA)
- Proximal operators: L1, L2, Linf, nuclear norm, box/simplex projection
- Primal-dual splitting: Chambolle-Pock, Douglas-Rachford, Peaceman-Rachford

### Automatic & Numerical Differentiation
- Forward-mode (dual numbers) for low-dimensional gradient computation
- Reverse-mode AD via a self-contained computation-graph/tape (no external AD crate dependency)
- Sparse numerical differentiation (Jacobian and Hessian with graph-coloring compression)
- Complex-step differentiation for near-machine-precision gradients

### Surrogate Modelling
- Radial Basis Function (RBF) surrogate model (multiquadric, inverse-multiquadric, Gaussian, linear, cubic; optional polynomial tail)
- Kriging / GP surrogate with nugget estimation
- Ensemble surrogate with model-selection criteria

---

## Quick Start

```toml
[dependencies]
scirs2-optimize = "0.6.8"
```

### Unconstrained Minimisation

```rust
use scirs2_core::ndarray::ArrayView1;
use scirs2_optimize::unconstrained::{minimize, Method};

let rosenbrock = |x: &ArrayView1<f64>| (1.0 - x[0]).powi(2) + 100.0 * (x[1] - x[0].powi(2)).powi(2);

let result = minimize(rosenbrock, &[0.0, 0.0], Method::NewtonCG, None)?;
println!("Minimum at {:.4}, success: {}", result.x, result.success);
```

### Mixed Integer Programming

```rust
use scirs2_core::ndarray::array;
use scirs2_optimize::mip::{solve_milp, IntegerConstraint, MilpProblem};

// Minimize -x - 2y subject to x + y <= 5.5 with x binary and y an integer from 0 to 10
let problem = MilpProblem::builder(array![-1.0, -2.0])
    .inequalities(array![[1.0, 1.0]], array![5.5])
    .bounds(array![0.0, 0.0], array![1.0, 10.0])
    .integer_constraints(vec![IntegerConstraint::Binary, IntegerConstraint::Integer])
    .build()
    .unwrap();

let result = solve_milp(&problem).unwrap();
println!("x = {}, objective = {}", result.x, result.objective); // [0, 5], -10
```

### NSGA-III Multi-Objective Optimisation

```rust
use scirs2_optimize::multiobjective::nsga3::{nsga3, Nsga3Config};

// Minimise two conflicting objectives (ZDT1 in two variables)
let objectives = |x: &[f64]| {
    let g = 1.0 + 9.0 * x[1];
    vec![x[0], g * (1.0 - (x[0] / g).sqrt())]
};
let config = Nsga3Config { population_size: 100, n_generations: 200, ..Default::default() };

let result = nsga3(2, &[(0.0, 1.0), (0.0, 1.0)], objectives, config).unwrap();
println!("Pareto front has {} points", result.pareto_front.len());
```

### Constrained Bayesian Optimisation

```rust
use scirs2_optimize::bayesian::constrained_bo::{constrained_optimize, BlackBoxConstraint};

// A constraint is satisfied where its value is <= 0: here x + y >= 1
let constraint = BlackBoxConstraint {
    name: "sum".to_string(),
    evaluate: Box::new(|x: &[f64]| 1.0 - x[0] - x[1]),
};

let result = constrained_optimize(
    |x: &[f64]| x[0].powi(2) + x[1].powi(2),
    vec![constraint],
    vec![(-5.0, 5.0), (-5.0, 5.0)],
    40,       // evaluations
    Some(42), // seed
)
.unwrap();
println!("Best feasible: {:?}, f = {}", result.x_best, result.f_best);
```

### Stochastic Gradient Descent with Variance Reduction (SVRG)

```rust
use scirs2_optimize::stochastic::new_variance_reduction::SvrgOptimizer;

// Mean of (p - t)^2 / 2 over four targets t; the minimum is their mean
let targets = [1.0, 2.0, 3.0, 6.0];
let mut params = vec![0.0];
let mut optimizer = SvrgOptimizer::new(0.1, 40); // learning rate, inner iterations
let mut sample = 0;
for _epoch in 0..20 {
    let full = targets.iter().map(|t| params[0] - t).sum::<f64>() / targets.len() as f64;
    optimizer
        .run_epoch(&mut params, vec![full], |p, snapshot| {
            sample = (sample + 1) % targets.len();
            (vec![p[0] - targets[sample]], vec![snapshot[0] - targets[sample]])
        })
        .unwrap();
}
println!("{}", params[0]); // 3
```

### Semidefinite Programming

```rust
use scirs2_core::ndarray::array;
use scirs2_optimize::conic::{SDPProblem, SDPSolver};

// Minimise trace(C X) subject to X >= 0 (PSD) and trace(A_i X) = b_i
let c = array![[2.0, 0.5], [0.5, 1.0]];
let a = vec![array![[1.0, 0.0], [0.0, 0.0]], array![[0.0, 0.0], [0.0, 1.0]]];
let problem = SDPProblem::new(c, a, array![1.0, 1.0]).unwrap();

let result = SDPSolver::new().solve(&problem).unwrap();
println!("SDP optimal value: {:.4}", result.primal_obj); // 2.0
```

### Nash Equilibrium

```rust
use scirs2_core::ndarray::array;
use scirs2_optimize::game_theory::{find_all_nash_equilibria, NormalFormGame};

// Prisoner's dilemma: the payoffs of both players
let row = array![[-1.0, -3.0], [0.0, -2.0]];
let column = array![[-1.0, 0.0], [-3.0, -2.0]];

let game = NormalFormGame::new(row, column).unwrap();
for equilibrium in find_all_nash_equilibria(&game, 1e-9).unwrap() {
    println!("row = {:?}, column = {:?}", equilibrium.strategy_1, equilibrium.strategy_2);
}
```

---

## API Overview

| Module | Description |
|---|---|
| `unconstrained` | Nelder-Mead, BFGS, L-BFGS, L-BFGS-B, Newton-CG, Powell, CG, SR1, DFP |
| `constrained` | SLSQP, SQP, trust-region constrained, augmented Lagrangian, penalty |
| `constrained::sqp_advanced` | SQP with Hessian regularisation |
| `constrained::trust_constr_advanced` | Advanced trust-region constrained |
| `constrained::epsilon_constraint` | Epsilon-constraint multi-objective |
| `constrained::lp_qp_interior` | LP and QP interior-point |
| `conic` | SDP and SOCP interior-point solvers |
| `mip`, `integer` | Mixed integer programming (branch and bound, cutting planes) |
| `multiobjective` | NSGA-II, NSGA-III, MOEA/D, scalarisation |
| `multi_objective::advanced` | Hypervolume computation, IGD, Pareto pruning |
| `global` | DIRECT, DIRECT-L, dual annealing, basin-hopping |
| `global::direct` | DIRECT algorithm implementation |
| `global::multistart` | Clustering-based multistart |
| `bayesian` | Gaussian Process BO with EI/LCB/PI/Thompson |
| `bayesian::constrained_bo` | BO with unknown feasibility constraints |
| `bayesian::multi_fidelity` | Multi-fidelity BO (AR(1) coregionalization, cost-normalized EI) |
| `bayesian::transfer_bo` | Transfer BO across related tasks |
| `bayesian::warm_start` | Warm-start BO from prior evaluations |
| `metaheuristics` | DE, PSO, SA |
| `metaheuristics::aco` | Ant Colony Optimization |
| `metaheuristics::de` | Differential Evolution (jDE self-adaptive) |
| `metaheuristics::sa` | Simulated Annealing variants |
| `metaheuristics::harmony` | Harmony Search |
| `evolution` | Evolutionary algorithms framework |
| `stochastic` | SGD, Adam, AdamW, RMSprop, Adadelta |
| `stochastic::new_variance_reduction` | SVRG, SARAH, SPIDER |
| `stochastic::schedules` | LR schedules (cosine, cyclic, one-cycle) |
| `proximal` | ISTA, FISTA, ADMM, Chambolle-Pock, Douglas-Rachford/Peaceman-Rachford splitting, proximal operators |
| `convex` | Geometric programming (log-convex reformulation, barrier method) |
| `decomposition` | Benders, Dantzig-Wolfe, ADMM, proximal bundle |
| `bilevel` | Single-level reduction, replacement algorithm, penalty method |
| `minimax` | Gradient descent-ascent, extragradient, primal-dual |
| `robust` | DRO (Wasserstein-ball, CVaR), robust LP/QP |
| `game_theory` | Nash (LP / support enumeration), fictitious play, cooperative games (Shapley/Banzhaf/nucleolus) |
| `combinatorial` | TSP, knapsack, assignment, covering, graph coloring |
| `derivative_free` | BOBYQA, Nelder-Mead, pattern search (COBYLA lives in `constrained::cobyla`) |
| `surrogate` | RBF, Kriging, ensemble surrogate models |
| `hessian` | Hessian approximation and finite-difference utilities |
| `line_search` | Wolfe, strong-Wolfe, Armijo, Hager-Zhang |
| `least_squares` | Levenberg-Marquardt, TRR, robust variants |
| `roots`, `roots_anderson`, `roots_krylov` | Hybrid, Broyden, Anderson acceleration, Krylov-Newton (GMRES) |
| `scalar` | Brent, golden section, bounded scalar optimisation |
| `symbolic` | Symbolic Newton (exact gradient/Hessian via `scirs2-symbolic`), Lagrangian/KKT, L-BFGS symbolic, trust-region symbolic |
| `unconstrained` (`wgpu` feature) | GPU-accelerated dispatch for CG / Newton-CG / L-BFGS via `GpuNdarray`, internal to the existing solvers (see Feature Flags) |

### Symbolic and GPU Optimizers (v0.6.8)

| Path | Description |
|---|---|
| `symbolic::newton` | Newton optimizer with exact symbolic Hessian + gradient via `eml::grad`; Gaussian-elimination linear solve |
| `symbolic::build_kkt` / `symbolic::solve_lagrangian_symbolic` | KKT system construction; Newton on full N×N KKT system |
| `symbolic::lbfgs_symbolic` / `symbolic::trust_region_symbolic` | L-BFGS with symbolic gradient; trust-region symbolic (dogleg) |
| `unconstrained::minimize_conjugate_gradient` (internal `cg_gpu`, `wgpu` feature) | CG solver with GpuNdarray dot/direction-update; `GPU_CG_THRESHOLD=4096` |
| `unconstrained::minimize_newton_cg` (internal `newton_gpu`, `wgpu` feature) | Newton with Hessian-vector matmul via GpuNdarray |
| `unconstrained::minimize_lbfgs` (internal `lbfgs_gpu`, `wgpu` feature) | L-BFGS two-loop recursion via GpuNdarray; `GPU_LBFGS_THRESHOLD=4096`; f64↔f32 boundary |

---

## Feature Flags

| Flag | Description |
|---|---|
| `parallel` (default) | Rayon parallel function evaluation via `scirs2-core/parallel` |
| `async` | Async function evaluation for expensive oracles (pulls in `tokio`) |
| `python` | Python bindings support via `scirs2-core/python` |
| `symbolic` | Symbolic Newton/Lagrangian/KKT/L-BFGS via `scirs2-symbolic` |
| `wgpu` | GPU-accelerated CG/Newton/L-BFGS via wgpu (`scirs2-core` GpuNdarray) |
| `cuda` | Optional NVIDIA-only CUDA Hessian-vector products via the pure-Rust `oxicuda-*` crates |

Serialization support (`serde`) and SIMD-accelerated linear algebra are always available — they come from mandatory `scirs2-core`/`serde` dependencies rather than optional feature flags.

Pure Rust with no C/Fortran dependencies; `cuda` loads the NVIDIA driver at run time through the `oxicuda-*` crates.

---

## Links

- [SciRS2 project](https://github.com/cool-japan/scirs)
- [docs.rs](https://docs.rs/scirs2-optimize)
- [crates.io](https://crates.io/crates/scirs2-optimize)
- [TODO.md](./TODO.md)

## License

Apache License 2.0. See [LICENSE](../LICENSE) for details.
