using JuMP, HiGHS, MultiStageDFL
using LinearAlgebra: dot
import ParametricOptInterface as POI

function wrap_plan(model, z, y, θ, rows=ConstraintRef[]; c=[1.0])
    am = Model(HiGHS.Optimizer)
    set_silent(am)
    @variable(am, s in Parameter(1.0))
    @variable(am, d in Parameter(0.0))
    @variable(am, v >= 0)
    @constraint(am, v >= 2s)
    @objective(am, Min, v)
    return TwoStageDFLProblem(;
        plan_model=model,
        z_plan=[z],
        y_plan=y,
        θ_plan=θ,
        h_plan_cons=rows,
        assess_model=am,
        z_assess=[s],
        ξ_assess=[d],
        first_stage_cost=c,
    )
end

function spo_fixture()
    m = Model(() -> POI.Optimizer(HiGHS.Optimizer))
    set_silent(m)
    @variable(m, z >= 0)
    @variable(m, y[1:2] >= 0)
    @variable(m, q[1:2] in Parameter(1.0))
    @constraint(m, z == 1)
    @constraint(m, sum(y) == 1)
    @objective(m, Min, 3z + dot(q, y))
    return wrap_plan(m, z, y, q; c=[3.0])
end

function trajectory_fixture()
    m = Model(HiGHS.Optimizer)
    set_silent(m)
    @variable(m, z[1:3] >= 0)
    @variable(m, h[1:2] in Parameter(0.0))
    @constraint(m, z[1] == 1)
    r = @constraint(m, [i = 1:2], z[i + 1] - z[i] == h[i])
    @objective(m, Min, z[2] + 2z[3])
    return MultiStageDFLProblem(
        3,
        m,
        [[v] for v in z],
        [[v] for v in h],
        [ConstraintRef[v] for v in r],
        Model[],
        Vector{VariableRef}[],
        Vector{VariableRef}[],
        Vector{VariableRef}[],
        [[0.0] for _ in z],
    )
end

# The parameter enters with a non-unit coefficient; both signs of error are feasible.
function residual_fixture()
    model = Model(HiGHS.Optimizer)
    set_silent(model)
    @variable(model, 1 <= z <= 20)
    @variable(model, shortage >= 0)
    @variable(model, spill >= 0)
    @variable(model, h in Parameter(0.0))
    row = @constraint(model, z + shortage - spill == 1 + 2h)
    @objective(model, Min, 4 + z + 3shortage)
    return wrap_plan(model, z, [shortage, spill], [h], [row])
end

function matched_fixture()
    plan = Model(HiGHS.Optimizer)
    set_silent(plan)
    @variable(plan, z >= 1)
    @variable(plan, y >= 1)
    @variable(plan, h in Parameter(1.0))
    row = @constraint(plan, z + y == 2 + h)
    @objective(plan, Min, z + y)
    assess = Model(HiGHS.Optimizer)
    set_silent(assess)
    @variable(assess, s in Parameter(1.0))
    @variable(assess, d in Parameter(1.0))
    @variable(assess, v >= 1)
    @constraint(assess, s + v == 2 + d)
    @objective(assess, Min, v)
    return TwoStageDFLProblem(;
        plan_model=plan,
        z_plan=[z],
        y_plan=[y],
        θ_plan=[h],
        h_plan_cons=[row],
        assess_model=assess,
        z_assess=[s],
        ξ_assess=[d],
        first_stage_cost=[1.0],
    )
end
