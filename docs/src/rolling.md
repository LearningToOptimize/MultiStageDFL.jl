# Learning from rolling windows

## Tutorial 1. From a context process to training examples

A record with 102 consecutive `(context, demand)` observations supplies **100
origins** with two future stages each. A forecast made at origin 17 may use
observations 1 through 17. Days 18 and 19 supply its training outcomes. When day
18 arrives, the same model can update its prediction for day 19 and predict day
20. Time, season, lagged uncertainty, and recurrent memory can all be features.

The inventory example generates context first. A weather regime persists with
probability 0.8. Conditional on the new regime, demand bursts with probability
0.65 in hot weather and 0.15 in cool weather. Demand is one unit plus two for
heat and three for a burst. The observed context drives a temporally correlated
demand distribution. Current weather is sufficient for predicting the next
regime; the optimization additionally needs incoming stock.

In the benchmark environment below, try two adjacent origins:

```julia
include("examples/rolling_inventory/model.jl")
record = sample_record(Xoshiro(41), 102)  # DecisionRules.sample(stage_sampler, 102)
windows = collect(rolling_windows(record, 2))
today, tomorrow = windows[17:18]
@assert today.future[1] == last(tomorrow.history)
@assert today.future[2] == tomorrow.future[1]
```

For a historical record, pass its chronological observation vector directly to
[`rolling_windows`](@ref). With a LearningToOptimize `ProblemIterator`, use
`rolling_windows(iterator, H; context=[weather], rhs=[demand], columns=indices)`.
The references select parameter rows and the indices give one record in
chronological order. Instance IDs alone do not establish chronology. Split
independent records or disjoint time blocks **before** constructing windows.
Exact repetition of a prefix can occur with discrete histories. With continuous
observations it generally has probability zero. None of the updates below
requires waiting for a duplicate history.

## Tutorial 2. Three gradients on the same window

Fix an origin, its observed history and its incoming stock. Let ``a`` predict
tomorrow and ``b`` predict the day after tomorrow. Once tomorrow arrives, let
``d`` revise the forecast for that same second day. Let ``y_1,y_2`` be the two
future realized canonical RHS blocks. The known root RHS is suppressed below.
Write ``J_a=D_\theta a`` for the forecast Jacobian, and similarly for ``b,d``.

**Rolling FY.** The minimum trajectory LP cost ``V(a,b)`` is a maximum of
affine functions of its RHS. The slopes of a maximizing affine function are
optimal planning duals ``(\lambda_1,\lambda_2)``. Let ``(\beta_1,\beta_2)``
be the target duals obtained by solving the realized window LP at the same
initial stock. One can also average labels across comparable origins. Subtract
the corresponding linear function and differentiate:

```math
\ell_{\rm FY}=V(a,b)-\langle\beta_1,a\rangle-\langle\beta_2,b\rangle,\qquad
g_\theta=J_a^\top(\lambda_1-\beta_1)+J_b^\top(\lambda_2-\beta_2).
```

Tomorrow supplies a separate FY example. Distinct actions can share the same
dual, so matching duals need not minimize expected operating cost.

**Cascade.** Let ``\rho_j`` be the homogeneous tail LP starting at stage ``j``
with zero incoming stock. When tomorrow arrives, the tail changes by
``(y_1-a,d-b)``. On the final day it changes by ``y_2-d``. The value and
the forecast gradient are

```math
\begin{aligned}
\ell_{\rm cas} &= V(a,b)+\rho_2(y_1-a,d-b)+\rho_3(y_2-d),\\
g_\theta &= J_a^\top(\lambda_1-\nu_1)+J_b^\top(\lambda_2-\nu_2)
              +J_d^\top(\nu_2-\mu).
\end{aligned}
```

Here ``(\nu_1,\nu_2)`` and ``\mu`` are the selected RHS duals of the two
repairs. Raising ``d`` increases the middle stage's second RHS and decreases
the final stage's RHS. This gives the difference of marginal costs multiplying
``J_d^\top``. At any lookahead, [`cascade_loss`](@ref) solves one root plan
and one tail repair per revision. All revisions within a window share an
endpoint. Forecast Jacobians include recurrent memory when present. An input
derived from an earlier learned decision also needs its state derivative.
The benchmark forecaster uses exogenous observations.

The pathwise sum bounds the fixed-window policy cost. Population calibration
also requires finite repairs, integrability and a forecast class containing
the optimal-policy RHS construction at each history. A restricted demand-only
network need not meet the representability condition. The [theory](theory.md)
gives the construction and the telescoping proof.

**TS-DDR.** At stage ``j`` a rule produces a stock target ``u_j`` from the
observations available then. Fix all targets in the coupled window LP. With
Lagrangian terms ``\gamma_j^\top(u_j-s_j)`` for the target equalities, the
envelope update is

```math
\ell_{\rm TS\text{-}DDR}=Q_\omega(u_1,u_2,u_3),\qquad
g_\theta=\sum_{j=1}^3 (D_\theta u_j)^\top\gamma_j.
```

Each dual prices the effect on the entire window of changing that stage's
target. Future observations can influence this training signal while the
target uses only its own history. The DecisionRules deterministic-equivalent
trainer computes this update. Here the hard targets are feasible and fix all
interstage state, so the window LP value equals the policy's realized cost.
Soft targets would include deviation penalties in the training objective.

**What the average estimates.** For a fixed record, uniform sampling of
origins gives an unbiased gradient of the empirical mean window loss at smooth
points, even for overlapping windows. At LP ties, the formulas use a selected
dual. For a population gradient, differentiation and expectation must also
interchange. The starting stock is supplied independently of the network. A
starting state computed from a learned earlier rollout introduces another
derivative. None of these gradient identities guarantees global convergence of
the neural optimizer.

## Run the comparison

From the repository root with Julia 1.12:

```sh
julia --project=examples/rolling_inventory -e 'using Pkg; Pkg.instantiate()'
julia --project=examples/rolling_inventory examples/rolling_inventory/benchmark.jl
```

The benchmark fixes incoming stock at two for each training window. With
incoming stock ``i``, realized demand ``y``, regular order ``o``, emergency
purchase ``e``, leftover stock kept ``k``, and disposal ``v``, the balances
are ``i+e-v-k=y`` and ``s=k+o``. Orders arrive for the next day. Today's cost
is ``o+4e+0.2s``. All decisions are nonnegative. Terminal stock has zero salvage
value. Emergency purchases and disposal allow signed demand repairs.

The methods receive the same sequence of training origins and held-out
records. FY and cascade start with identical forecast weights. TS-DDR outputs
stock directly. All LPs use CPU HiGHS. Training LP counts include FY label
generation. Reported wall times include compilation.

- **Fixed windows.** Each origin starts with two units and a shrinking horizon.
  Compare against an exact tree policy. Each node chooses one outgoing stock
  before observing its children, whose weights are the conditional weather and
  demand probabilities. Average paired differences over origins within each
  independent record before computing their standard error.
- **Continuous operation.** Each record starts with two units once. Carry
  realized stock forward and append a forecast date at each origin until the
  record ends. Report cost per stage. The reference row now gives a rolling
  finite-lookahead tree policy. The fixed-endpoint calibration proof does not
  establish optimality of this controller on an infinite horizon.

To use a different source, pass `benchmark(; draw_record=my_record)` where
`my_record(rng, n)` returns `n` chronological `(context, demand)` observations.
It can wrap `DecisionRules.sample(stage_sampler, n)` or read a disjoint record.
The first draw supplies training data and subsequent draws supply held-out
records. The built-in exact reference uses the specified weather law and is
omitted for custom sources. Pass `reference_rule` if the new law has its own
reference policy.

Both evaluations use the DecisionRules stage-wise simulator. To change the
lookahead or training record length, include `benchmark.jl` and call, for
example, `benchmark(; H=3, origins=80)`. The exact tree grows exponentially
with lookahead and is intended as a small-instance reference.

### Worked comparison

With seed 41, a two-stage lookahead, 40 training origins, five passes through
the training origins and 12 independent held-out records of 12 stages each,
the default example produced the following costs. Lower is better. The standard
error in parentheses is for the paired fixed-window excess over the tree policy.

| Policy | Training LP solves | Three-stage window cost | Paired excess (SE) | Continuous cost per stage |
|---|---:|---:|---:|---:|
| Rolling FY | 240 | 25.4093 | 9.1010 (2.1923) | 9.7349 |
| Cascade | 600 | 16.7285 | 0.4201 (0.1135) | 4.8529 |
| TS-DDR | 200 | 16.5858 | 0.2775 (0.1212) | 4.9296 |
| Scenario-tree reference | — | 16.3083 | 0 | 4.7667 |

TS-DDR had the smaller fixed-window cost in this run. Cascade had the smaller
continuous cost of the two. The columns answer different questions and these
numbers describe one training seed.

To inspect the three *output* gradients before multiplication by the network
Jacobians, run the following companion example. It prints all three losses and
gradients on the same held-fixed record and origin.

```sh
julia --project=examples/rolling_inventory examples/rolling_inventory/gradients.jl
```

At the example's outputs, the FY gradient in the order `(a,b,d)` is
`(0.2,0,0)`; the cascade gives `(0.2,0,-2.8)`. FY has no term involving the
revised forecast. Cascade has a marginal incentive to raise it. The TS-DDR
gradient `(1.2,-3.8)` prices the two outgoing stock targets; the terminal target
is fixed at zero. The reported FY scalar can be negative because the
target-only normalization constant is omitted; this leaves its gradient intact.
