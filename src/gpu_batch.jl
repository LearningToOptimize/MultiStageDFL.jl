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
    n_z = length(z_hat)
    n_y = length(y_hat)
    n_h = size(mats.T, 1)
    n_b = size(mats.A, 1)

    H_z = Diagonal(μ ./ (z_hat .^ 2))
    H_y = Diagonal(μ ./ (y_hat .^ 2))
    K = zeros(Float64, n_z + n_y + n_h + n_b, n_z + n_y + n_h + n_b)
    K[1:n_z, 1:n_z] .= H_z
    K[n_z + 1:n_z + n_y, n_z + 1:n_z + n_y] .= H_y
    K[1:n_z, n_z + n_y + 1:n_z + n_y + n_h] .= mats.T'
    K[n_z + n_y + 1:n_z + n_y + n_h, 1:n_z] .= mats.T
    K[n_z + 1:n_z + n_y, n_z + n_y + 1:n_z + n_y + n_h] .= mats.W'
    K[n_z + n_y + 1:n_z + n_y + n_h, n_z + 1:n_z + n_y] .= mats.W
    if n_b > 0
        first_row = n_z + n_y + n_h + 1:n_z + n_y + n_h + n_b
        K[1:n_z, first_row] .= mats.A'
        K[first_row, 1:n_z] .= mats.A
    end

    adj_source = zeros(Float64, size(K, 1))
    adj_source[1:length(g_z)] .= g_z
    adjoint = Symmetric(K) \ adj_source

    if target === :h
        return adjoint[n_z + n_y + 1:n_z + n_y + n_h]
    elseif target === :q
        return .-adjoint[n_z + 1:n_z + n_y]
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
                mats, z_val, y_val, g_z, method.schedule[end], method.target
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
    n_z_orig = length(prob.z_plan)
    total_cost = sum(solve_assess!(prob, view(Z_hat, 1:n_z_orig, b), view(Ξ_cpu, :, b)) for b in 1:B)
    return eltype(Θ_hat)(total_cost / B)
end

"""
    _cpu_fallback_batched_barrier(mats, Θ_batch, μ, target)

Solves each barrier problem independently with Clarabel. This fallback is used
when no accelerator-specific batched extension is loaded.
"""
function _cpu_fallback_batched_barrier(
    mats::StandardFormTwoStageMatrices,
    Θ_batch::AbstractMatrix,
    μ::Float64,
    target::Symbol,
)
    Θ_cpu = Float64.(Array(Θ_batch))
    B = size(Θ_cpu, 2)
    n_z = length(mats.c)
    n_y = length(mats.q_base)
    Z_hat = zeros(Float64, n_z, B)
    Y_hat = zeros(Float64, n_y, B)
    objective_values = zeros(Float64, B)

    for b in 1:B
        model = Model(Clarabel.Optimizer)
        set_silent(model)
        @variable(model, z[1:n_z] >= 1e-8)
        @variable(model, y[1:n_y] >= 1e-8)
        @variable(model, tz[1:n_z])
        @variable(model, ty[1:n_y])

        if size(mats.A, 1) > 0
            @constraint(model, mats.A * z .== mats.b)
        end

        h = copy(mats.h_base)
        if target === :h
            if length(mats.h_param_indices) == size(Θ_cpu, 1)
                h[mats.h_param_indices] .= Θ_cpu[:, b]
            elseif length(Θ_cpu[:, b]) == length(h)
                h .= Θ_cpu[:, b]
            else
                error("Cannot map $(size(Θ_cpu, 1))-dimensional h prediction to $(length(h))-row standard-form recourse")
            end
        end
        q = copy(mats.q_base)
        if target === :q
            if length(mats.q_param_indices) == size(Θ_cpu, 1)
                q[mats.q_param_indices] .= Θ_cpu[:, b]
            elseif length(Θ_cpu[:, b]) == length(q)
                q .= Θ_cpu[:, b]
            else
                error("Cannot map $(size(Θ_cpu, 1))-dimensional q prediction to $(length(q))-row second-stage costs")
            end
        end
        @constraint(model, mats.W * y + mats.T * z .== h)
        @constraint(model, [j = 1:n_z], [tz[j], 1.0, z[j]] in MOI.ExponentialCone())
        @constraint(model, [k = 1:n_y], [ty[k], 1.0, y[k]] in MOI.ExponentialCone())
        @objective(model, Min, dot(mats.c, z) + dot(q, y) - μ * (sum(tz) + sum(ty)))

        optimize!(model)
        Z_hat[:, b] .= value.(z)
        Y_hat[:, b] .= value.(y)
        objective_values[b] = objective_value(model)
    end

    return Z_hat, Y_hat, objective_values
end

"""
    solve_batched_barrier(mats, Θ_batch, μ, target, backend)

CPU fallback implementation. Extensions may overload this method for batched
accelerator backends.
"""
function solve_batched_barrier(
    mats::StandardFormTwoStageMatrices,
    Θ_batch::AbstractMatrix,
    μ::Float64,
    target::Symbol,
    backend,
)
    return _cpu_fallback_batched_barrier(mats, Θ_batch, μ, target)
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

    # Evaluate outer cost and apply the analytical VJP to each sample separately.
    n_z = length(prob.z_plan)
    n_θ, B = size(Θ_cpu)
    grad_Θ_cpu = zeros(Float64, n_θ, B)
    total_cost = 0.0
    for b in 1:B
        total_cost += solve_assess!(prob, view(Z_hat, 1:n_z, b), view(Ξ_cpu, :, b))
        g_z = zeros(Float64, size(Z_hat, 1))
        for i in 1:n_z
            g_z[i] = JuMP.dual(JuMP.ParameterRef(prob.z_assess[i]))
        end
        grad_full = closed_form_barrier_vjp(
            m,
            view(Z_hat, :, b),
            view(Y_hat, :, b),
            g_z,
            μ,
            method.target,
        )
        if method.target === :h
            grad_full = grad_full[m.h_param_indices]
        elseif method.target === :q
            if !isempty(m.q_param_indices)
                grad_full = grad_full[m.q_param_indices]
            end
        end
        grad_Θ_cpu[:, b] .= grad_full
    end
    grad_Θ_cpu ./= B
    grad_Θ = _to_device(grad_Θ_cpu, Θ_hat)

    function batched_barrier_pullback(Δy)
        return NoTangent(), NoTangent(), NoTangent(), NoTangent(), Δy .* grad_Θ, NoTangent(), NoTangent()
    end

    return eltype(Θ_hat)(total_cost / B), batched_barrier_pullback
end
