mutable struct TwoStageDFLProblem{M1<:JuMP.AbstractModel, M2<:JuMP.AbstractModel}
    plan_model::M1
    z_plan::Vector{JuMP.VariableRef}
    y_plan::Vector{JuMP.VariableRef}
    θ_plan::Vector{JuMP.VariableRef}
    h_plan_cons::Vector{JuMP.ConstraintRef}

    assess_model::M2
    z_assess::Vector{JuMP.VariableRef}
    ξ_assess::Vector{JuMP.VariableRef}
    first_stage_cost::Vector{Float64}
end

function TwoStageDFLProblem(;
    plan_model::JuMP.AbstractModel,
    z_plan::Vector{JuMP.VariableRef},
    y_plan::Vector{JuMP.VariableRef},
    θ_plan::Vector{JuMP.VariableRef},
    h_plan_cons::Vector{JuMP.ConstraintRef} = JuMP.ConstraintRef[],
    assess_model::JuMP.AbstractModel,
    z_assess::Vector{JuMP.VariableRef},
    ξ_assess::Vector{JuMP.VariableRef},
    first_stage_cost::Vector{Float64},
)
    return TwoStageDFLProblem(
        plan_model,
        z_plan,
        y_plan,
        θ_plan,
        h_plan_cons,
        assess_model,
        z_assess,
        ξ_assess,
        first_stage_cost,
    )
end

function solve_plan!(prob::TwoStageDFLProblem, θ_hat::AbstractVector)
    for (p, val) in zip(prob.θ_plan, θ_hat)
        JuMP.set_parameter_value(p, Float64(val))
    end
    JuMP.optimize!(prob.plan_model)
    z_val = JuMP.value.(prob.z_plan)
    y_val = JuMP.value.(prob.y_plan)
    λ_val = isempty(prob.h_plan_cons) ? Float64[] : JuMP.dual.(prob.h_plan_cons)
    return z_val, y_val, λ_val, JuMP.objective_value(prob.plan_model)
end

function solve_assess!(prob::TwoStageDFLProblem, z_val::AbstractVector, ξ_real::AbstractVector)
    for (p, val) in zip(prob.z_assess, z_val)
        JuMP.set_parameter_value(p, Float64(val))
    end
    for (p, val) in zip(prob.ξ_assess, ξ_real)
        JuMP.set_parameter_value(p, Float64(val))
    end
    JuMP.optimize!(prob.assess_model)
    return dot(prob.first_stage_cost, z_val) + JuMP.objective_value(prob.assess_model)
end
