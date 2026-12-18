# MultiStageDFL.jl

A Julia framework for **Decision-Focused Learning (DFL) in Contextual Two-Stage Stochastic Programming**, built on the [`LearningToOptimize`](https://github.com) ecosystem (`JuMP.jl`, `ParametricOptInterface.jl`, `Flux.jl`, `ChainRulesCore.jl`, and `ExaModels.jl`).

`MultiStageDFL.jl` unifies classical differentiable optimization, regularized interior-point homotopy, and barrier-free convex support-function surrogates under a single GPU-compatible API.

---

## Supported Methodologies

Every method operates on the same `TwoStageDFLProblem` definition via custom `ChainRulesCore.rrule` differentiation layers:

| Method Type | Formulation | Solver Backend | Key Properties |
| :--- | :--- | :--- | :--- |
| **`FenchelYoungDFL()`** | $\mathcal{L}_{\text{FY}}(\hat{h}; \lambda^\star) = V(\hat{h}) - \hat{h}^\top \lambda^\star$ | `HiGHS` (LP) | **Barrier-free.** Convex dual-support surrogate for RHS/demand learning ($\nabla_{\hat{h}} = \lambda^*(\hat{h}) - \lambda^\star$). |
| **`SPOPlusDFL()`** | $\mathcal{L}_{\text{SPO+}}(\hat{q}; \xi) = -V(2\hat{q}-q)+\langle\hat{q},y^\star\rangle-V(q)$ | `HiGHS` (LP) | **Barrier-free.** Convex primal-support surrogate for cost-vector learning ($\nabla_{\hat{q}} = y^\star-y_{\text{SPO+}}^\star$). |
| **`SmoothedDFL(...)`** | Quadratic ($\rho \|x\|^2$) or Log-Barrier ($-\mu \sum \log x_j$) with homotopy schedule | `Clarabel` / `Ipopt` + `DiffOpt` | Eliminates zero-gradient plateaus and active-set kinks via continuation schedules ($\mu_1 > \dots > \mu_S$). |
| **`BatchedBarrierDFL(...)`** | Mini-batch parallel barrier solves + closed-form Schur-complement KKT VJP | `Clarabel` / `ExaModels` + `MadNLP` | GPU-accelerated batched barrier solves with analytical implicit derivatives. |
| **`ExactDiffOptDFL()`** | Unsmoothed KKT implicit differentiation | `HiGHS` + `DiffOpt` | Baseline behavior matching `ApplicationDrivenLearning.jl`. |

---

## Quick Start

```julia
using MultiStageDFL, JuMP, HiGHS, Flux

# 1. Define a parametric two-stage problem once using ParametricOptInterface
plan_m = Model(HiGHS.Optimizer)
set_silent(plan_m)
@variable(plan_m, z[1:4] >= 0)
@variable(plan_m, e[1:4] >= 0)
@variable(plan_m, v[1:4, 1:12] >= 0)
@variable(plan_m, h_hat[1:12] in Parameter(50.0))
@constraint(plan_m, dem[j = 1:12], sum(v[i, j] for i in 1:4) >= h_hat[j])
@constraint(plan_m, [i = 1:4], sum(v[i, j] for j in 1:12) <= z[i] + e[i])
@objective(plan_m, Min, 5.0 * sum(z) + 100.0 * sum(e) + sum(v))

# 2. Wrap in TwoStageDFLProblem & precompute offline primal-dual targets
prob = TwoStageDFLProblem(
    plan_model = plan_m, z_plan = z, y_plan = vcat(e, vec(v)),
    θ_plan = h_hat, h_plan_cons = dem,
    assess_model = assess_m, z_assess = z_assess, ξ_assess = d_real,
    first_stage_cost = fill(5.0, 4),
)
dataset = build_labeled_dataset(prob, X_train, D_train; k = 5)

# 3. Train any Flux neural network (CPU or GPU) with a single line
nn = Chain(Dense(3 => 128, gelu), Dense(128 => 12), softplus)
train_dfl!(nn, prob, dataset, FenchelYoungDFL(); epochs = 80, lr = 1e-3)
```

---

## GPU Acceleration & `ExaModels` Extension

1. **Neural Network on GPU:** Move your `Flux` model and dataset features to GPU (`nn = nn |> gpu`, `X = X |> gpu`). `MultiStageDFL.jl` automatically preserves device array types across custom `rrule` pullbacks.
2. **Batched Barrier Solves on GPU:** Load `ExaModels` and `MadNLP` (with `CUDA` / `MadNLPGPU`) to activate `MultiStageDFLExaModelsExt`, which compiles a single batched nonlinear barrier NLP across all mini-batch elements simultaneously:

```julia
using CUDA, ExaModels, MadNLP, MultiStageDFL

method = BatchedBarrierDFL(schedule = [1.0, 0.1, 0.01], target = :h, backend = CUDABackend())
train_dfl!(nn |> gpu, prob, dataset, method; epochs = 80, batch_size = 32, mats = std_matrices)
```

---

## Benchmarks & Tests

* **Run Unit Tests (Finite-Difference Gradient Verification):**
  ```bash
  julia --project=. -e 'using Pkg; Pkg.test()'
  ```
* **Run All Benchmarks:**
  ```bash
  julia --project=. examples/run_all_benchmarks.jl
  ```
