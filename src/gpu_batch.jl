"""
    closed_form_barrier_vjp(mats, z, y, g_z, μ, target)

Differentiate an interior canonical-coordinate solution by one adjoint KKT solve.
Return the full RHS or cost cotangent; `:hq` concatenates them in that order.
"""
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
    n_z == length(mats.c) && n_y == length(mats.q_base) && length(g_z) <= n_z || throw(
        DimensionMismatch("primal or cotangent dimensions do not match the planning LP"),
    )

    μ > 0 && all(>(0), z_hat) && all(>(0), y_hat) ||
        throw(DomainError(μ, "expected an interior positive-barrier solution"))
    H_z = Diagonal(μ ./ (z_hat .^ 2))
    H_y = Diagonal(μ ./ (y_hat .^ 2))
    K = zeros(Float64, n_z + n_y + n_h + n_b, n_z + n_y + n_h + n_b)
    K[1:n_z, 1:n_z] .= H_z
    K[(n_z+1):(n_z+n_y), (n_z+1):(n_z+n_y)] .= H_y
    K[1:n_z, (n_z+n_y+1):(n_z+n_y+n_h)] .= mats.T'
    K[(n_z+n_y+1):(n_z+n_y+n_h), 1:n_z] .= mats.T
    K[(n_z+1):(n_z+n_y), (n_z+n_y+1):(n_z+n_y+n_h)] .= mats.W'
    K[(n_z+n_y+1):(n_z+n_y+n_h), (n_z+1):(n_z+n_y)] .= mats.W
    if n_b > 0
        first_row = (n_z+n_y+n_h+1):(n_z+n_y+n_h+n_b)
        K[1:n_z, first_row] .= mats.A'
        K[first_row, 1:n_z] .= mats.A
    end

    adj_source = zeros(Float64, size(K, 1))
    adj_source[1:length(g_z)] .= g_z
    adjoint = Symmetric(K) \ adj_source

    if target === :h
        return adjoint[(n_z+n_y+1):(n_z+n_y+n_h)]
    elseif target === :q
        return .-adjoint[(n_z+1):(n_z+n_y)]
    elseif target === :hq
        return [adjoint[(n_z+n_y+1):(n_z+n_y+n_h)]; -adjoint[(n_z+1):(n_z+n_y)]]
    else
        error("Unsupported target :$target; expected :h or :q")
    end
end

"""
    batched_barrier_loss(method::BatchedBarrierDFL, prob, mats, Θ_hat, Ξ_real, μ)

Evaluates the mean downstream cost across a mini-batch of `B` predicted scenarios `Θ_hat`
using `solve_batched_barrier`, and backpropagates through `closed_form_barrier_vjp`.
"""
function batched_barrier_loss(
    method::BatchedBarrierDFL,
    prob::TwoStageDFLProblem,
    mats::Union{Nothing,StandardFormTwoStageMatrices},
    Θ_hat::AbstractMatrix,
    Ξ_real::AbstractMatrix,
    μ::Float64,
)
    m = mats === nothing ? extract_standard_form(prob; target = method.target) : mats
    size(Θ_hat, 2) == size(Ξ_real, 2) && size(Θ_hat, 2)>0 || throw(
        DimensionMismatch("a nonempty batch requires one realized scenario per prediction"),
    )
    Θ_cpu = Float64.(Array(Θ_hat))
    Ξ_cpu = Float64.(Array(Ξ_real))
    Z_hat, _, _ = solve_batched_barrier(m, Θ_cpu, μ, method.target, method.backend)
    B = size(Θ_cpu, 2)
    n_z_orig = length(prob.z_plan)
    total_cost = sum(
        solve_assess!(
            prob,
            view(Z_hat, 1:n_z_orig, b) + view(m.z_shift, 1:n_z_orig),
            view(Ξ_cpu, :, b),
        ) for b = 1:B
    )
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

    μ > 0 || throw(DomainError(μ, "expected positive barrier weight"))
    h0, q0, H, Q = _forecast_maps(mats, target, size(Θ_cpu, 1))
    for b = 1:B
        model = Model(Clarabel.Optimizer)
        set_silent(model)
        @variable(model, z[1:n_z] >= 0)
        @variable(model, y[1:n_y] >= 0)
        @variable(model, tz[1:n_z])
        @variable(model, ty[1:n_y])

        if size(mats.A, 1) > 0
            @constraint(model, mats.A * z .== mats.b)
        end

        h = h0 + H * Θ_cpu[:, b]
        q = q0 + Q * Θ_cpu[:, b]
        @constraint(model, mats.W * y + mats.T * z .== h)
        @constraint(model, [j = 1:n_z], [tz[j], 1.0, z[j]] in MOI.ExponentialCone())
        @constraint(model, [k = 1:n_y], [ty[k], 1.0, y[k]] in MOI.ExponentialCone())
        @objective(model, Min, dot(mats.c, z) + dot(q, y) - μ * (sum(tz) + sum(ty)))

        _solve_checked!(model)
        Z_hat[:, b] .= value.(z)
        Y_hat[:, b] .= value.(y)
        objective_values[b] =
            objective_value(model) +
            mats.objective_constant +
            dot(mats.c, mats.z_shift) +
            dot(q, mats.y_shift)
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
    mats::Union{Nothing,StandardFormTwoStageMatrices},
    Θ_hat::AbstractMatrix,
    Ξ_real::AbstractMatrix,
    μ::Float64,
)
    m = mats === nothing ? extract_standard_form(prob; target = method.target) : mats
    size(Θ_hat, 2) == size(Ξ_real, 2) && size(Θ_hat, 2)>0 || throw(
        DimensionMismatch("a nonempty batch requires one realized scenario per prediction"),
    )
    Θ_cpu = Float64.(Array(Θ_hat))
    Ξ_cpu = Float64.(Array(Ξ_real))
    B = size(Θ_cpu, 2)

    Z_hat, Y_hat, _ = solve_batched_barrier(m, Θ_cpu, μ, method.target, method.backend)

    # Evaluate outer cost and apply the analytical VJP to each sample separately.
    n_z = length(prob.z_plan)
    n_θ, B = size(Θ_cpu)
    _, _, Hmap, Qmap = _forecast_maps(m, method.target, n_θ)
    grad_Θ_cpu = zeros(Float64, n_θ, B)
    total_cost = 0.0
    for b = 1:B
        total_cost += solve_assess!(
            prob,
            view(Z_hat, 1:n_z, b) + view(m.z_shift, 1:n_z),
            view(Ξ_cpu, :, b),
        )
        g_z = zeros(Float64, size(Z_hat, 1))
        g_z[1:n_z] .= _assessment_gradient(prob)
        grad_full = closed_form_barrier_vjp(
            m,
            view(Z_hat, :, b),
            view(Y_hat, :, b),
            g_z,
            μ,
            method.target,
        )
        if method.target === :h
            grad_Θ_cpu[:, b] .= Hmap' * grad_full
        elseif method.target === :q
            grad_Θ_cpu[:, b] .= Qmap' * grad_full
        else
            nh = length(m.h_base)
            grad_Θ_cpu[:, b] .= Hmap' * grad_full[1:nh] + Qmap' * grad_full[(nh+1):end]
        end
    end
    grad_Θ_cpu ./= B
    grad_Θ = _to_device(grad_Θ_cpu, Θ_hat)

    function batched_barrier_pullback(Δy)
        return NoTangent(),
        NoTangent(),
        NoTangent(),
        NoTangent(),
        Δy .* grad_Θ,
        NoTangent(),
        NoTangent()
    end

    return eltype(Θ_hat)(total_cost / B), batched_barrier_pullback
end
