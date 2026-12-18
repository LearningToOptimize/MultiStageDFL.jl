# MultiStageDFL.jl

Train a contextual scenario generator by solving a JuMP planning model and pricing
its decision under realized uncertainty. Models use one column per sample.

| Method | Forecast and training objective |
|---|---|
| `ResidualSupportDFL(problem)` | RHS forecasts from raw context–scenario pairs, with a signed-error recourse LP and batched CPU or GPU training |
| `FenchelYoungDFL()` | RHS predictions and a convex dual-support loss with offline contextual SAA targets |
| `SPOPlusDFL()` | Direct recourse costs on a fixed feasible set, with a reflected-cost LP and normalized SPO+ loss |
| `ExactDiffOptDFL()` | Realized downstream cost differentiated through the planner with DiffOpt |
| `SmoothedDFL()` | Regularized planning with a continuation schedule and DiffOpt |
| `BatchedBarrierDFL()` | Log-barrier planning, realized-cost assessment and an implicit KKT adjoint |

Start with the [executable inventory example](docs/src/index.md). The
[theory](docs/src/theory.md) derives the losses and gradients, and the
[implementation guide](docs/src/implementation.md) explains parameter maps,
solver requirements, multi-stage trajectory semantics and optional ExaModels
batch solves. Its [GPU training section](docs/src/implementation.md#gpu-training)
shows how to use a differentiable device assessment with CUDA or Metal.
The [held-out inventory results](docs/src/theory.md#held-out-inventory-results) compare
decision regret and training time on the same split. The
[comparison script](examples/residual_support_comparison.jl) reproduces the experiment.
The [regularized policy options](docs/src/implementation.md#choosing-the-regularized-policy)
cover matched training costs, terminal regularization at inference, and full synthetic RHS or cost forecasts.
Dataset generation uses a shared first-stage decision across
nearest neighbors.

```sh
julia --project=. -e 'using Pkg; Pkg.test()'
DFL_SMOKE_TEST=true julia --project=. examples/run_all_benchmarks.jl
```

See [Contributing](CONTRIBUTING.md) for formatting, documentation and extension checks.

The [rolling-window tutorial](docs/src/rolling.md) compares forecast-dual, residual-cascade, and TS-DDR updates on the same inventory records and evaluates all three with DecisionRules.
