"""
    TwoStageDFLProblem

Unified parametric two-stage stochastic program wrapper aligned with
`LearningToOptimize` conventions. Holds persistent `plan_model` and
`assess_model` JuMP instances parameterized with `ParametricOptInterface`.
"""
mutable struct TwoStageDFLProblem{
    M1<:JuMP.AbstractModel,
    M2<:JuMP.AbstractModel,
    VZ<:AbstractVector{<:JuMP.VariableRef},
    VY<:AbstractVector{<:JuMP.VariableRef},
    VΘ<:AbstractVector{<:JuMP.VariableRef},
    VC<:AbstractVector{<:JuMP.ConstraintRef},
}
    plan_model::M1
    z_plan::VZ
    y_plan::VY
    θ_plan::VΘ
    h_plan_cons::VC

    assess_model::M2
    z_assess::VZ
    ξ_assess::VΘ
    first_stage_cost::Vector{Float64}
end

"""
    TwoStageDFLProblem(; plan_model, z_plan, y_plan, θ_plan, h_plan_cons=JuMP.ConstraintRef[], assess_model, z_assess, ξ_assess, first_stage_cost)

Constructs a `TwoStageDFLProblem` from persistent `JuMP` models with POI parameters.
"""
function TwoStageDFLProblem(;
    plan_model::JuMP.AbstractModel,
    z_plan::AbstractVector{<:JuMP.VariableRef},
    y_plan::AbstractVector{<:JuMP.VariableRef},
    θ_plan::AbstractVector{<:JuMP.VariableRef},
    h_plan_cons::AbstractVector{<:JuMP.ConstraintRef} = JuMP.ConstraintRef[],
    assess_model::JuMP.AbstractModel,
    z_assess::AbstractVector{<:JuMP.VariableRef},
    ξ_assess::AbstractVector{<:JuMP.VariableRef},
    first_stage_cost::AbstractVector{<:Real},
)
    length(z_plan) == length(z_assess) == length(first_stage_cost) ||
        throw(DimensionMismatch("first-stage decision and cost dimensions differ"))
    return TwoStageDFLProblem(
        plan_model,
        collect(JuMP.VariableRef, z_plan),
        collect(JuMP.VariableRef, y_plan),
        collect(JuMP.VariableRef, θ_plan),
        collect(JuMP.ConstraintRef, h_plan_cons),
        assess_model,
        collect(JuMP.VariableRef, z_assess),
        collect(JuMP.VariableRef, ξ_assess),
        Float64.(collect(first_stage_cost)),
    )
end

"""
    solve_plan!(prob::TwoStageDFLProblem, θ_hat::AbstractVector)

Updates POI forecast parameters `θ_plan` in `prob.plan_model` to `θ_hat`,
solves the single-scenario problem, and returns `(z*, y*, λ*, obj)`.
"""
function solve_plan!(prob::TwoStageDFLProblem, θ_hat::AbstractVector)
    length(θ_hat) == length(prob.θ_plan) || throw(DimensionMismatch("forecast length"))
    for (p, val) in zip(prob.θ_plan, θ_hat)
        JuMP.set_parameter_value(p, Float64(val))
    end
    _solve_checked!(prob.plan_model; duals = !isempty(prob.h_plan_cons))
    z_val = JuMP.value.(prob.z_plan)
    y_val = JuMP.value.(prob.y_plan)
    λ_val = isempty(prob.h_plan_cons) ? Float64[] : JuMP.dual.(prob.h_plan_cons)
    return z_val, y_val, λ_val, JuMP.objective_value(prob.plan_model)
end

"""
    solve_assess!(prob::TwoStageDFLProblem, z_val::AbstractVector, ξ_real::AbstractVector)

Evaluates the exact downstream objective `c'z + Q(z, ξ_real)` on `prob.assess_model`.
"""
function solve_assess!(
    prob::TwoStageDFLProblem,
    z_val::AbstractVector,
    ξ_real::AbstractVector,
)
    length(z_val) == length(prob.z_assess) && length(ξ_real) == length(prob.ξ_assess) ||
        throw(DimensionMismatch("assessment input lengths"))
    for (p, val) in zip(prob.z_assess, z_val)
        JuMP.set_parameter_value(p, Float64(val))
    end
    for (p, val) in zip(prob.ξ_assess, ξ_real)
        JuMP.set_parameter_value(p, Float64(val))
    end
    _solve_checked!(prob.assess_model)
    return dot(prob.first_stage_cost, z_val) + JuMP.objective_value(prob.assess_model)
end

function _solve_checked!(model; duals = false)
    optimize!(model)
    assert_is_solved_and_feasible(model; dual = duals)
    return
end

_assessment_gradient(prob) = prob.first_stage_cost + dual.(ParameterRef.(prob.z_assess))
