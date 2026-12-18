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
SmoothedDFL(reg::Symbol=:quadratic; schedule::Vector{Float64}=[1e-2]) = SmoothedDFL(reg, schedule)
"""
FenchelYoungDFL()
Barrier-free convex dual-support surrogate loss for right-hand-side / demand learning:
L_FY(ĥ; λ*) = V(ĥ) - ⟨ĥ, λ*⟩, with analytical subgradient ∂L_FY/∂ĥ = λ*(ĥ) - λ*.
"""
struct FenchelYoungDFL <: AbstractDFLMethod end
"""
SPOPlusDFL()
Barrier-free convex primal-support surrogate loss for second-stage cost learning:
L = V(q) - V(2q̂ - q) + 2⟨q̂ - q, y*(q)⟩, with subgradient 2(y*(q) - y*(2q̂ - q)).
"""
struct SPOPlusDFL <: AbstractDFLMethod end
function _to_device(arr::AbstractArray, ref::AbstractArray)
    return copyto!(similar(ref, eltype(ref), size(arr)), eltype(ref).(arr))
end
_to_device(arr::AbstractArray, ref::Array) = convert(Array{eltype(ref)}, Array(arr))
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
    _, _, _, V_val = solve_plan!(prob, h_cpu)
    λ_pred = dual.(ParameterRef.(prob.θ_plan))
    loss_val = eltype(h_hat)(V_val - dot(h_cpu, λ_cpu))
    grad_h = _to_device(λ_pred .- λ_cpu, h_hat)
    function fy_pullback(Δy)
        return NoTangent(),
        NoTangent(), NoTangent(), Δy .* grad_h, NoTangent(), NoTangent(),
        NoTangent()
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
    return first(_spo_value_gradient(prob, q_hat, ξ_real))
end

function _spo_value_gradient(prob, q_hat, ξ_real)
    q_cpu = Array(q_hat)
    q_true = Array(ξ_real)
    _, y_spo, _, reflected_value = solve_plan!(prob, 2 .* q_cpu .- q_true)
    _, y_true, _, true_value = solve_plan!(prob, q_true)
    # At the true optimizer V(q) - q'y* contains every fixed cost.
    loss = true_value - reflected_value + 2 * dot(q_cpu - q_true, y_true)
    return eltype(q_hat)(loss), 2 .* (y_true - y_spo)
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
    loss_val, gradient = _spo_value_gradient(prob, q_hat, ξ_real)
    grad_q = _to_device(gradient, q_hat)
    function spo_pullback(Δy)
        return NoTangent(),
        NoTangent(), NoTangent(), Δy .* grad_q, NoTangent(), NoTangent(),
        NoTangent()
    end
    return loss_val, spo_pullback
end
function dfl_loss(
    ::Union{ExactDiffOptDFL,SmoothedDFL},
    prob::TwoStageDFLProblem,
    θ_hat::AbstractVector,
    ξ_real::AbstractVector,
    z_star::AbstractVector,
    λ_star::AbstractVector,
)
    z, _, _, _ = solve_plan!(prob, Array(θ_hat))
    return eltype(θ_hat)(solve_assess!(prob, z, Array(ξ_real)))
end
function _diffopt_forward_backward(
    prob::TwoStageDFLProblem, θ_hat::AbstractVector, ξ_real::AbstractVector
)
    θ_cpu = Array(θ_hat)
    ξ_cpu = Array(ξ_real)
    z_val, _, _, _ = solve_plan!(prob, θ_cpu)
    loss_val = solve_assess!(prob, z_val, ξ_cpu)
    g_z = _assessment_gradient(prob)
    for (i, z_var) in enumerate(prob.z_plan)
        MOI.set(prob.plan_model, DiffOpt.ReverseVariablePrimal(), z_var, g_z[i])
    end
    DiffOpt.reverse_differentiate!(prob.plan_model)
    grad_θ_cpu = [MOI.get(prob.plan_model, DiffOpt.ReverseParameterValue(), p) for p in prob.θ_plan]
    return eltype(θ_hat)(loss_val), _to_device(grad_θ_cpu, θ_hat)
end
function ChainRulesCore.rrule(
    ::typeof(dfl_loss),
    method::Union{ExactDiffOptDFL,SmoothedDFL},
    prob::TwoStageDFLProblem,
    θ_hat::AbstractVector,
    ξ_real::AbstractVector,
    z_star::AbstractVector,
    λ_star::AbstractVector,
)
    loss_val, grad_θ = _diffopt_forward_backward(prob, θ_hat, ξ_real)
    function diffopt_pullback(Δy)
        return NoTangent(),
        NoTangent(), NoTangent(), Δy .* grad_θ, NoTangent(), NoTangent(),
        NoTangent()
    end
    return loss_val, diffopt_pullback
end

"""
    StandardFormTwoStageMatrices(A, b, c, T, W, h_base, q_base[, h_indices, q_indices])

Equality-form LP in nonnegative coordinates. Manual indices select forecast coordinates
for replacement in the base vectors. Extracted models carry affine forecast maps and
lower-bound shifts. See the implementation guide for the coordinate convention.
"""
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
    forecast_maps::Union{Nothing,Tuple{Matrix{Float64},Matrix{Float64}}}
    z_shift::Vector{Float64}
    y_shift::Vector{Float64}
    objective_constant::Float64
end

function StandardFormTwoStageMatrices(A, b, c, T, W, h, q, hi, qi)
    size(A) == (length(b), length(c)) &&
    size(T) == (length(h), length(c)) &&
    size(W) == (length(h), length(q)) ||
        throw(DimensionMismatch("incompatible LP matrix and vector dimensions"))
    for (indices, base) in ((hi, h), (qi, q))
        allunique(indices) && all(i -> i in eachindex(base), indices) ||
            throw(ArgumentError("parameter indices must be unique and in bounds"))
    end
    return StandardFormTwoStageMatrices(
        A, b, c, T, W, h, q, hi, qi, nothing, zeros(length(c)), zeros(length(q)), 0.0
    )
end

function StandardFormTwoStageMatrices(
    A::Matrix{Float64},
    b::Vector{Float64},
    c::Vector{Float64},
    T::Matrix{Float64},
    W::Matrix{Float64},
    h_base::Vector{Float64},
    q_base::Vector{Float64},
)
    return StandardFormTwoStageMatrices(
        A, b, c, T, W, h_base, q_base, collect(eachindex(h_base)), collect(eachindex(q_base))
    )
end

"""
    BatchedBarrierDFL(; schedule=[0.1,0.01], target=:h, backend=CPU())

Train with positive log-barrier planning and realized-cost assessment. Use target
`:h`, `:q`, or `:hq` (joint forecast). Columns are independent batch samples.
An optional differentiable assessment(Z, Ξ) returns a vector of total realized
costs, including first-stage costs, for the columns of original decisions and scenarios.
A three-argument assessment also receives the current objective regularization
weight. With `assessment=:matched`, re-solve realized recourse with the same
canonical log barrier on the planning device. This mode assumes the physical
recourse is the original parameterized planning LP with its first stage fixed.
"""
struct BatchedBarrierDFL{B,F} <: AbstractDFLMethod
    schedule::Vector{Float64}
    target::Symbol
    backend::B
    assessment::F
end

BatchedBarrierDFL(schedule, target, backend) = BatchedBarrierDFL(schedule, target, backend, nothing)

function BatchedBarrierDFL(;
    schedule::Vector{Float64}=[1e-1, 1e-2], target::Symbol=:h, backend=CPU(), assessment=nothing
)
    return BatchedBarrierDFL(schedule, target, backend, assessment)
end
