struct StandardFormTwoStageMatrices{TM<:AbstractMatrix, TV<:AbstractVector}
    A::TM
    b::TV
    c::TV
    T::TM
    W::TM
    h_base::TV
    q_base::TV
end

@kernel function _batched_barrier_jacobian_kernel!(
    z_batch,
    y_batch,
)
    b_idx = @index(Global)
    n1 = size(z_batch, 1)
    n2 = size(y_batch, 1)
    @inbounds for j in 1:n1
        z_batch[j, b_idx] = max(z_batch[j, b_idx], 1e-8)
    end
    @inbounds for k in 1:n2
        y_batch[k, b_idx] = max(y_batch[k, b_idx], 1e-8)
    end
end

function closed_form_barrier_vjp(
    mats::StandardFormTwoStageMatrices,
    z_hat::AbstractVector{Float64},
    y_hat::AbstractVector{Float64},
    g_z::AbstractVector{Float64},
    μ::Float64,
    target::Symbol,
)
    z2 = z_hat .^ 2
    y2 = y_hat .^ 2
    Dz2 = Diagonal(z2)
    Dy2 = Diagonal(y2)

    if size(mats.A, 1) > 0
        ADz2 = mats.A * Dz2
        M_A = cholesky(Symmetric(ADz2 * mats.A' + 1e-12I))
        dz_dr = -(1.0 / μ) .* (Dz2 - Dz2 * mats.A' * (M_A \ ADz2))
    else
        dz_dr = -(1.0 / μ) .* Matrix(Dz2)
    end

    WDy2W = (1.0 / μ) .* (mats.W * Dy2 * mats.W')
    S = WDy2W - mats.T * dz_dr * mats.T' + 1e-12I
    S_chol = cholesky(Symmetric(S))

    u = -(S_chol \ (mats.T * (dz_dr * g_z)))
    if target === :h
        return u
    elseif target === :q
        return (1.0 / μ) .* (Dy2 * (mats.W' * u))
    else
        error("Unsupported target :$target; expected :h or :q")
    end
end

function batched_dfl_loss(
    method::BatchedBarrierDFL,
    prob::TwoStageDFLProblem,
    Θ_hat::AbstractMatrix,
    Ξ_batch::AbstractMatrix,
    mats::Union{Nothing, StandardFormTwoStageMatrices} = nothing,
)
    Θ_cpu = Array(Θ_hat)
    Ξ_cpu = Array(Ξ_batch)
    B = size(Θ_cpu, 2)
    losses = Vector{Float64}(undef, B)

    for b in 1:B
        z_val, _, _, _ = solve_plan!(prob, view(Θ_cpu, :, b))
        losses[b] = solve_assess!(prob, z_val, view(Ξ_cpu, :, b))
    end
    return eltype(Θ_hat)(mean(losses))
end

function ChainRulesCore.rrule(
    ::typeof(batched_dfl_loss),
    method::BatchedBarrierDFL,
    prob::TwoStageDFLProblem,
    Θ_hat::AbstractMatrix,
    Ξ_batch::AbstractMatrix,
    mats::Union{Nothing, StandardFormTwoStageMatrices} = nothing,
)
    Θ_cpu = Array(Θ_hat)
    Ξ_cpu = Array(Ξ_batch)
    n_θ, B = size(Θ_cpu)

    losses = Vector{Float64}(undef, B)
    grad_Θ_cpu = zeros(Float64, n_θ, B)

    for b in 1:B
        z_val, y_val, _, _ = solve_plan!(prob, view(Θ_cpu, :, b))
        losses[b] = solve_assess!(prob, z_val, view(Ξ_cpu, :, b))
        g_z = [JuMP.dual(JuMP.ParameterRef(p)) for p in prob.z_assess]

        if mats !== nothing
            grad_Θ_cpu[:, b] .= closed_form_barrier_vjp(
                mats, z_val, y_val, g_z, method.μ_current, method.target
            )
        else
            for (i, z_var) in enumerate(prob.z_plan)
                MOI.set(prob.plan_model, DiffOpt.ReverseVariablePrimal(), z_var, g_z[i])
            end
            DiffOpt.reverse_differentiate!(prob.plan_model)
            grad_Θ_cpu[:, b] .= [
                MOI.get(prob.plan_model, DiffOpt.ReverseVariablePrimal(), p)
                for p in prob.θ_plan
            ]
        end
    end

    mean_loss = eltype(Θ_hat)(mean(losses))
    grad_Θ_dev = _to_device(grad_Θ_cpu ./ B, Θ_hat)

    function batched_pullback(Δy)
        return NoTangent(), NoTangent(), NoTangent(), Δy .* grad_Θ_dev, NoTangent(), NoTangent()
    end
    return mean_loss, batched_pullback
end

"""
    batched_barrier_loss(method::BatchedBarrierDFL, prob, mats, Θ_hat, Ξ_real, μ)

Evaluates the mean downstream cost across a mini-batch of `B` predicted scenarios `Θ_hat`
using `solve_batched_barrier`, and backpropagates through `closed_form_barrier_vjp`.
"""
function batched_barrier_loss(
    method::BatchedBarrierDFL,
    prob::TwoStageDFLProblem,
    mats::Union{Nothing, StandardFormTwoStageMatrices},
    Θ_hat::AbstractMatrix,
    Ξ_real::AbstractMatrix,
    μ::Float64,
)
    m = mats === nothing ? extract_standard_form(prob; target = method.target) : mats
    Θ_cpu = Float64.(Array(Θ_hat))
    Ξ_cpu = Float64.(Array(Ξ_real))
    Z_hat, _, _ = solve_batched_barrier(m, Θ_cpu, μ, method.target, method.backend)
    B = size(Θ_cpu, 2)
    total_cost = sum(solve_assess!(prob, view(Z_hat, :, b), view(Ξ_cpu, :, b)) for b in 1:B)
    return eltype(Θ_hat)(total_cost / B)
end

function ChainRulesCore.rrule(
    ::typeof(batched_barrier_loss),
    method::BatchedBarrierDFL,
    prob::TwoStageDFLProblem,
    mats::Union{Nothing, StandardFormTwoStageMatrices},
    Θ_hat::AbstractMatrix,
    Ξ_real::AbstractMatrix,
    μ::Float64,
)
    m = mats === nothing ? extract_standard_form(prob; target = method.target) : mats
    Θ_cpu = Float64.(Array(Θ_hat))
    Ξ_cpu = Float64.(Array(Ξ_real))
    B = size(Θ_cpu, 2)

    Z_hat, Y_hat, _ = solve_batched_barrier(m, Θ_cpu, μ, method.target, method.backend)

    # Evaluate outer cost & extract ∂Ĝ/∂z for each sample in the batch
    n_z_orig = length(prob.z_plan)
    G_z = zeros(Float64, size(Z_hat))
    total_cost = 0.0
    for b in 1:B
        total_cost += solve_assess!(prob, view(Z_hat, 1:n_z_orig, b), view(Ξ_cpu, :, b))
        for i in 1:n_z_orig
            G_z[i, b] = JuMP.dual(JuMP.ParameterRef(prob.z_assess[i]))
        end
    end

    # Analytical Schur-complement VJP (Proposition 2, Equations 35-40)
    grad_Θ_cpu = closed_form_barrier_vjp(m, Z_hat, Y_hat, G_z, μ; target = method.target) ./ B
    grad_Θ = _to_device(grad_Θ_cpu, Θ_hat)

    function batched_barrier_pullback(Δy)
        return NoTangent(), NoTangent(), NoTangent(), NoTangent(), Δy .* grad_Θ, NoTangent(), NoTangent()
    end

    return eltype(Θ_hat)(total_cost / B), batched_barrier_pullback
end
