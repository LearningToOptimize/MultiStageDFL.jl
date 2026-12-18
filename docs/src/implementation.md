# Model and training contracts

## Persistent JuMP models

A [`TwoStageDFLProblem`](@ref) holds a minimization model for planning and a
recourse-only assessment model. List all decision variables in `z_plan` and
`y_plan`, in the order used by the cost and scenario vectors. `θ_plan` gives
the forecast parameter order. Assessment receives `z_assess` and `ξ_assess`,
which can have different meanings from the planning forecast (e.g. synthetic
costs versus realized yields). `first_stage_cost` is added to assessed recourse
exactly once. Use independent wrappers for concurrent solves because parameter
updates and solver results belong to the model.

[`solve_plan!`](@ref) returns the original decisions, duals for `h_plan_cons`
in the supplied order, and the planning objective. FY training reads parameter
sensitivities, which include the RHS chain rule and may differ from individual
row duals. Use JuMP parameters with a backend that provides the required duals.
For parameter–variable products, use a POI optimizer around the LP solver.
DiffOpt methods additionally require a DiffOpt-enabled planner.

## Offline data

Columns of `X` are contexts. Column `i` of `Ξ` is the corresponding realized
planning scenario. [`build_labeled_dataset`](@ref) finds up to `k` Euclidean
nearest neighbors (including the sample itself) and solves one uniform-weight
extensive form per neighborhood using HiGHS. All recourse blocks share the
same first-stage vector. `Z_star` holds that common optimum in original
coordinates. Supplying `h_plan_cons` requests RHS training labels in forecast
order: each is the sum of probability-weighted block duals pulled back through
the affine RHS map. Without RHS labels `Λ_star` has zero rows. Scale contexts
beforehand when feature units should have comparable weight.

For downstream-cost training, realized scenarios can instead follow the assessment
schema. Construct a [`SolverLabeledDataset`](@ref) directly; the downstream loss
only consumes `X` and `Ξ`. For SPO+, `Ξ` must supply true costs on the same fixed
feasible set. A reflected cost can yield an unbounded LP even if the true cost
has a solution.

## Equality-form conversion

[`extract_standard_form`](@ref) accepts continuous minimization LPs with listed
decisions, finite lower bounds (or fixed values), affine equality/inequality
rows and forecast times recourse-variable objective terms. Eliminate free
variables and reformulate nonlinear models before extraction. A finite lower
bound becomes an origin shift, so the barrier acts on distance above that bound.
An upper bound introduces a positive slack. A fixed variable is represented by
a shifted coordinate equal to one. For a less-than row the slack coefficient is
+1 and for a greater-than row it is −1. An interval contributes both rows.
A row involving a forecast or recourse decision goes into the coupling block.
Other first-stage rows enter `A`. Parameter values at extraction time do not
determine which rows or costs move.

The extracted affine maps retain sign, scale, offsets, repeated forecast
coordinates and parameter order. `:h` means RHS only, `:q` means recourse cost
only and `:hq` accepts both. A manually supplied matrix bundle uses coordinate
replacement, with joint predictions ordered RHS then cost. [`solve_batched_barrier`](@ref)
returns extended **canonical** primal coordinates (including slacks) and the
barrier objective in original cost units. The trainer restores the original
first-stage coordinates before assessment.

## Training and evaluation

- [`ExactDiffOptDFL`](@ref) and [`SmoothedDFL`](@ref) seed DiffOpt with the
  assessment parameter dual plus the direct first-stage cost and read the reverse
  sensitivity of each planning parameter. Gradients require a differentiable local
  solution selection and solver support for that model.
- For quadratic continuation, `train_dfl!` can add the squared norm of the
  listed variables to the original planning objective, restoring that objective on exit when no regularization parameter is supplied. A `Ref` denotes the
  coefficient already present in a quadratic objective. A JuMP `reg_param`
  instead updates a regularizer built into the user's model. Supply such a
  parameter for a custom `:log_barrier` objective.
- [`BatchedBarrierDFL`](@ref) uses an explicit barrier in canonical coordinates.
  Each positive schedule entry gets at least one epoch. The default solver runs
  a Clarabel exponential-cone model per column. Loading ExaModels and MadNLP
  activates a joint batch NLP on the requested KernelAbstractions backend. The
  dense Schur-complement adjoint runs on the planning device. Full row rank, strict
  feasibility and a finite attained interior minimum are required.
- [`predict_policy`](@ref) solves the supplied planning model. For evaluation of
  an unsmoothed decision rule, supply the original LP. [`evaluate_regret`](@ref)
  compares mean assessment cost to the oracle on each *same* scenario batch,
  divides by the absolute nonzero oracle value, then averages over batches and
  contexts. The reported standard error is across contexts.
- [`MultiStageDFLProblem`](@ref) uses a single trajectory from the initial
  context. Its hydro example fixes first-stage storage and reoptimizes the
  remaining trajectory with realized inflows. Its metric is a perfect-information
  continuation benchmark. A constant-forecast baseline is reported alongside
  learned forecasts. The [rolling-window tutorial](rolling.md) evaluates full
  policies with the DecisionRules stage-wise simulator.

## Choosing the regularized policy

Three choices can be made independently. The reference experiments retain the
terminal solver coefficient at deployment and evaluate the original physical
cost. Their homotopy protocol uses matched objectives during continuation,
followed by physical-cost fine-tuning. The package exposes the corresponding
policy choices. Reproducing a table also requires its data, output maps,
learning rates and schedule. [Training protocol and inference ablation, Appendices C.3–C.4](https://openreview.net/pdf?id=dPKq7jP43J)

| Choice | Existing default | Option |
|---|---|---|
| Training objective | Physical cost at the regularized decision | `BatchedBarrierDFL(assessment=:matched)` prices realized recourse at the current log-barrier weight. |
| Deployment | Solve the supplied JuMP planner | Pass `method` to `predict_policy` or `evaluate_regret` to deploy with the terminal planning weight. |
| Synthetic coordinates | Network outputs the declared planning parameters | `extract_standard_form(problem; target, full_forecast=true)` supplies a direct map over every canonical coupling RHS or every recourse cost, including slack coordinates. |

For example, with fixed physical technology, use a network with
`length(mats.h_base)` outputs and a map that keeps its forecasts admissible:

```julia
mats = extract_standard_form(problem; target=:h, full_forecast=true)
method = BatchedBarrierDFL(; target=:h, schedule=[0.1, 0.01], assessment=:matched)
train_dfl!(nn, problem, X, Ξ, method; mats, epochs=10, finetune_epochs=2)
z = predict_policy(nn, problem, x; method, mats)
regret, se = evaluate_regret(nn, problem, X_test, eval_scenarios, oracle_costs; method, mats)
```

Here the first eight epochs share the two continuation weights. The last two
retain the same Adam state and terminal planner weight but use the physical
JuMP assessment. Regret uses the physical assessment, including when the
deployed decision comes from a regularized solver. For an exact-LP comparison
with full synthetic coordinates, the comparison LP must accept that same full
forecast; the original restricted POI parameter vector can have a different size.

In matched mode the realized LP is built from `problem.plan_model` at the
**observed** physical parameters, with every canonical first-stage variable
fixed at its planned value. Use this mode when that LP represents actual
recourse. A different physical technology, including a random recourse matrix,
requires a separate assessment. A differentiable `assessment(Z, Ξ, weight)` can
implement the realized solve explicitly on the device and receives zero during
fine-tuning. A two-argument callback retains its original behavior. For a JuMP
assessment with its own smoothing parameter, pass `assessment_reg_param` to
`train_dfl!`. Define the full penalty in the assessment model, including the
first-stage term, and initialize its weight to zero for physical evaluation.
The trainer restores this parameter on exit. A log barrier modeled with strict
domain constraints may require a separate physical assessment to evaluate
boundary solutions at zero weight.

The synthetic map leaves the observation data in their physical coordinate
order. For full `:q` with a varying physical RHS, pass, for example,
`reference=vec(mean(Ξ_train; dims=2))` to freeze that RHS at the training
reference; the same rule applies to full `:h` with varying physical costs.
For `:hq` the outputs are the full RHS followed by the full cost vector.
Select output domains so each synthetic plan is strictly feasible and bounded.
A full vector is a sufficient source of directions for the representability
construction under its hypotheses. A smaller map can also work if it reaches
the required optimality certificate.

## GPU training

Load `ExaModels`, `MadNLP` and the matching solver package. Use `CuMadNLP`
with `CUDA` on NVIDIA GPUs or `MtlMadNLP` with `Metal` on Apple silicon (Julia
1.13 or later). Use `Float32` inputs on Metal. Specify the backend of the
device data when constructing the method. With the default JuMP assessment,
the host receives the first-stage decisions, solves each recourse LP and
returns its parameter sensitivities to the planning device.

For an assessment expressible in differentiable array operations, pass
`assessment(Z, Ξ)`. Its output is a vector of total realized costs, one per
column, including the direct first-stage cost. The trainer takes the mean.
For example, when each column of `Ξ` contains realized unit prices matching
the original decision rows:

```julia
using KernelAbstractions
total_cost(Z, Ξ) = vec(sum(Z .* Ξ; dims = 1))
method = BatchedBarrierDFL(;
    backend = get_backend(dataset.X),
    assessment = total_cost,
)
train_dfl!(nn, prob, dataset, method)
```

Place the network weights and dataset on the same device. The affine forecast
maps, barrier model evaluation, predicted decisions, assessment arithmetic,
adjoint matrices and weight updates then use device arrays. Julia constructs
the model and schedules work from the host, and scalar losses and solver
status are observed there. For direct inspection, `solve_batched_barrier`
returns host arrays by default. Set `device_output=true` for backend-native
primal and objective arrays. Offline labeling, FY and SPO+ planning LPs, DiffOpt and
evaluation through the user-supplied JuMP models use the host. The package has
no separate MadIPM or BatchNLPKernels solver dispatch.

## Residual-support training

Use one column per context and observed scenario. Each row of `Ξ` follows the
declaration order of `problem.θ_plan`. The constructor extracts the fixed
coefficients and the affine RHS map once. Rebuild the method if the planning
model changes. The assessment model is used for evaluation. The bound assumes
that its realized costs agree with the extracted fixed-recourse LP.

```julia
method = ResidualSupportDFL(problem)
train_dfl!(nn, problem, X, Ξ, method; epochs=20, batch_size=16)
loss = residual_support_loss(method, nn(X), Ξ)
```

For one column the joint LP has equality matrix and RHS
```math
E=\begin{bmatrix}A&0&0\\ T&W&0\\ 0&0&W\end{bmatrix},
\qquad d=(b,\ h_0+H\theta,\ H(\xi-\theta)).
```
Its variables are the first-stage decision, planned recourse and signed-error
recourse, all nonnegative. Its objective coefficients are `[c; q; q]`.
The implementation solves its dual, maximizing `dot(d, π)` subject to
`E'π ≤ [c; q; q]`. The last two row blocks of `π` are the two support
multipliers. The CPU method reuses a HiGHS model across samples. The GPU
extension constructs one batched ExaModels dual LP per update and solves it
with MadNLP. The training objective is the original LP value. The interior-point
solver approximates its optimum to its numerical stopping tolerance.

On CUDA load `CUDA, CuMadNLP, ExaModels, MadNLP, KernelAbstractions`. On
Metal load `Metal, MtlMadNLP, ExaModels, MadNLP, KernelAbstractions` and use
Float32. With `nn`, `X` and `Ξ` on the device, use the same calls above with
`ResidualSupportDFL(problem; backend=get_backend(X))`. Forecasts, scenario
columns, dual solutions, subgradients and Flux updates stay on the device.
Model construction, solver control and scalar reporting use the host.

## LearningToOptimize integration

Loading both packages enables
`LearningToOptimize.ProblemIterator(problem, forecasts)`. Each forecast row
corresponds to one planning parameter and each column to one instance. The
iterator uses the existing planning model. The optional integration test exercises
this adapter against LearningToOptimize and its L2OCore subpackage.

For residual-support training, a parameter iterator can supply the realized
scenarios directly. Pass `train_dfl!(nn, problem, X, iterator, method; epochs=20)`.
Context columns must follow `iterator.ids` order. This overload reads the stored
parameter values, orders rows by `problem.θ_plan` and transfers the matrix to
the context device once. Iterator solve hooks do not participate in training.
