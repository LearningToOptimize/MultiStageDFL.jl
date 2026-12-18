# MultiStageDFL.jl

MultiStageDFL trains a scenario generator through a JuMP planning model. The
[mathematical foundations](theory.md) derive the training losses and adjoints.
The [implementation guide](implementation.md) specifies model, solver, label
and batching conventions. The [API reference](api.md) lists the public functions.

## A two-scenario inventory decision

The first-stage capacity costs two per unit and unmet demand costs three.
Both contexts below use the same two neighbors. Their shared optimal capacity
is one half.

```@example inventory
using MultiStageDFL, JuMP, HiGHS
plan = Model(HiGHS.Optimizer)
set_silent(plan)
@variable(plan, 0 <= z <= 1)
@variable(plan, y >= 0)
@variable(plan, h in Parameter(0.0))
demand = @constraint(plan, z + y >= h)
@objective(plan, Min, 2z + 3y)

assess = Model(HiGHS.Optimizer)
set_silent(assess)
@variable(assess, capacity in Parameter(0.0))
@variable(assess, realized in Parameter(0.0))
@variable(assess, shortage >= 0)
@constraint(assess, capacity + shortage >= realized)
@objective(assess, Min, 3shortage)

problem = TwoStageDFLProblem(;
    plan_model=plan, z_plan=[z], y_plan=[y], θ_plan=[h], h_plan_cons=[demand],
    assess_model=assess, z_assess=[capacity], ξ_assess=[realized], first_stage_cost=[2.0],
)
data = build_labeled_dataset(problem, Float32[0 1], [0.5 2.0]; k=2)
@assert all(==(0.5), data.Z_star)
@assert all(==(2.0), data.Λ_star)
data.Z_star
```

The same model accepts raw RHS observations for residual-support training.
At capacity 0.5, the forecast costs 1 and the second observation adds a
shortage of 1.5 at cost 3. The mean upper bound is 3.25.

```@example inventory
method = ResidualSupportDFL(problem)
@assert residual_support_loss(method, [0.5 0.5], [0.5 2.0]) ≈ 3.25
```
