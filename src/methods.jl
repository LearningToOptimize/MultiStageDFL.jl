"""
AbstractDFLMethod
Abstract supertype for Decision-Focused Learning differentiation strategies.
"""
abstract type AbstractDFLMethod end
"""
ExactDiffOptDFL()
Differentiates through the unsmoothed KKT conditions of prob.plan_model via DiffOpt.jl.
"""
struct ExactDiffOptDFL <: AbstractDFLMethod end
"""
SmoothedDFL(regularizer = :quadratic; schedule = [1e-2])
Differentiates through a regularized plan_model (:quadratic or :log_barrier)
while stepping through continuation parameters in schedule (homotopy).
"""
struct SmoothedDFL <: AbstractDFLMethod
regularizer::Symbol
schedule::Vector{Float64}
end
SmoothedDFL(reg::Symbol = :quadratic; schedule::Vector{Float64} = [1e-2]) = SmoothedDFL(reg, schedule)
"""
FenchelYoungDFL()
Barrier-free convex dual-support surrogate loss for right-hand-side / demand learning:
L_FY(ĥ; λ*) = V(ĥ) - ⟨ĥ, λ*⟩, with analytical subgradient ∂L_FY/∂ĥ = λ*(ĥ) - λ*.
"""
struct FenchelYoungDFL <: AbstractDFLMethod end
"""
SPOPlusDFL()
Barrier-free convex primal-support surrogate loss for second-stage cost learning:
L_SPO+(q̂; ξ) = -V(2q̂ - q) + ⟨q̂, y*⟩ - V(q), with subgradient y* - y*(2q̂ - q).
"""
struct SPOPlusDFL <: AbstractDFLMethod end
_to_device(arr::AbstractArray, ref::AbstractArray) = copyto!(similar(ref, eltype(ref), size(arr)), arr)
"""
dfl_loss(method::AbstractDFLMethod, prob::TwoStageDFLProblem, θ_hat, ξ_real, z_star, λ_star)
Evaluates the decision-focused loss for predicted scenario θ_hat and dispatches
to the corresponding analytical ChainRulesCore.rrule during Flux.withgradient.
"""
function dfl_loss(
::FenchelYoungDFL,
prob::TwoStageDFLProblem,
h_hat::AbstractVector,
ξ_real::AbstractVector,
z_star::AbstractVector,
λ_star::AbstractVector,
)
h_cpu = Array(h_hat)
λ_cpu = Array(λ_star)
_, _, _, V_val = solve_plan!(prob, h_cpu)
return eltype(h_hat)(V_val - dot(h_cpu, λ_cpu))
end
function ChainRulesCore.rrule(
::typeof(dfl_loss),
::FenchelYoungDFL,
prob::TwoStageDFLProblem,
h_hat::AbstractVector,
ξ_real::AbstractVector,
z_star::AbstractVector,
λ_star::AbstractVector,
)
h_cpu = Array(h_hat)
λ_cpu = Array(λ_star)
_, _, λ_pred, V_val = solve_plan!(prob, h_cpu)
loss_val = eltype(h_hat)(V_val - dot(h_cpu, λ_cpu))
grad_h = _to_device(λ_pred .- λ_cpu, h_hat)
function fy_pullback(Δy)
return NoTangent(), NoTangent(), NoTangent(), Δy .* grad_h, NoTangent(), NoTangent(), NoTangent()
end
return loss_val, fy_pullback
end
function dfl_loss(
::SPOPlusDFL,
prob::TwoStageDFLProblem,
q_hat::AbstractVector,
ξ_real::AbstractVector,
z_star::AbstractVector,
λ_star::AbstractVector,
)
q_cpu = Array(q_hat)
q_true = Array(ξ_real)
_, y_spo, _, obj_spo = solve_plan!(prob, 2.0 .* q_cpu .- q_true)
_, y_true, _, obj_true = solve_plan!(prob, q_true)
return eltype(q_hat)(-obj_spo + dot(q_cpu, y_true) - obj_true)
end
function ChainRulesCore.rrule(
::typeof(dfl_loss),
::SPOPlusDFL,
prob::TwoStageDFLProblem,
q_hat::AbstractVector,
ξ_real::AbstractVector,
z_star::AbstractVector,
λ_star::AbstractVector,
)
q_cpu = Array(q_hat)
q_true = Array(ξ_real)
_, y_spo, _, obj_spo = solve_plan!(prob, 2.0 .* q_cpu .- q_true)
_, y_true, _, obj_true = solve_plan!(prob, q_true)
loss_val = eltype(q_hat)(-obj_spo + dot(q_cpu, y_true) - obj_true)
grad_q = _to_device(y_true .- y_spo, q_hat)
function spo_pullback(Δy)
return NoTangent(), NoTangent(), NoTangent(), Δy .* grad_q, NoTangent(), NoTangent(), NoTangent()
end
return loss_val, spo_pullback
end
function _diffopt_forward_backward(prob::TwoStageDFLProblem, θ_hat::AbstractVector, ξ_real::AbstractVector)
θ_cpu = Array(θ_hat)
ξ_cpu = Array(ξ_real)
z_val, _, _, _ = solve_plan!(prob, θ_cpu)
loss_val = solve_assess!(prob, z_val, ξ_cpu)
g_z = [JuMP.dual(JuMP.ParameterRef(p)) for p in prob.z_assess]
for (i, z_var) in enumerate(prob.z_plan)
MOI.set(prob.plan_model, DiffOpt.ReverseVariablePrimal(), z_var, g_z[i])
end
DiffOpt.reverse_differentiate!(prob.plan_model)
grad_θ_cpu = [
MOI.get(prob.plan_model, DiffOpt.ReverseVariablePrimal(), p)
for p in prob.θ_plan
]
return eltype(θ_hat)(loss_val), _to_device(grad_θ_cpu, θ_hat)
end
function ChainRulesCore.rrule(
::typeof(dfl_loss),
method::Union{ExactDiffOptDFL, SmoothedDFL},
prob::TwoStageDFLProblem,
θ_hat::AbstractVector,
ξ_real::AbstractVector,
z_star::AbstractVector,
λ_star::AbstractVector,
)
loss_val, grad_θ = _diffopt_forward_backward(prob, θ_hat, ξ_real)
function diffopt_pullback(Δy)
return NoTangent(), NoTangent(), NoTangent(), Δy .* grad_θ, NoTangent(), NoTangent(), NoTangent()
end
return loss_val, diffopt_pullback
end

struct StandardFormTwoStageMatrices
    A::Matrix{Float64}
    b::Vector{Float64}
    c::Vector{Float64}
    T::Matrix{Float64}
    W::Matrix{Float64}
    h_base::Vector{Float64}
    q_base::Vector{Float64}
    h_param_indices::Vector{Int}
    q_param_indices::Vector{Int}
end

StandardFormTwoStageMatrices(
    A::Matrix{Float64},
    b::Vector{Float64},
    c::Vector{Float64},
    T::Matrix{Float64},
    W::Matrix{Float64},
    h_base::Vector{Float64},
    q_base::Vector{Float64},
) = StandardFormTwoStageMatrices(
    A, b, c, T, W, h_base, q_base,
    collect(eachindex(h_base)),
    collect(eachindex(q_base)),
)

struct BatchedBarrierDFL <: AbstractDFLMethod
    schedule::Vector{Float64}
    target::Symbol
    backend::Any
end

BatchedBarrierDFL(; schedule::Vector{Float64} = [1e-1, 1e-2], target::Symbol = :h, backend = CPU()) =
    BatchedBarrierDFL(schedule, target, backend)

