"""
    closed_form_barrier_vjp(mats, z, y, g_z, μ, target)

Differentiate an interior canonical-coordinate solution by one adjoint KKT solve.
Return the full RHS or cost cotangent; `:hq` concatenates them in that order.
"""
function closed_form_barrier_vjp(
    mats::StandardFormTwoStageMatrices,
    z_hat::AbstractVector{<:AbstractFloat},
    y_hat::AbstractVector{<:AbstractFloat},
    g_z::AbstractVector{<:Real},
    μ::Float64,
    target::Symbol,
)
    n_z = length(z_hat)
    n_y = length(y_hat)
    n_h = size(mats.T, 1)
    n_z == length(mats.c) && n_y == length(mats.q_base) && length(g_z) <= n_z ||
        throw(DimensionMismatch("primal or cotangent dimensions do not match the planning LP"))

    μ > 0 && all(>(0), z_hat) && all(>(0), y_hat) ||
        throw(DomainError(μ, "expected an interior positive-barrier solution"))
    target in (:h, :q, :hq) || throw(ArgumentError("unknown forecast target $target"))
    C = _barrier_rows(mats, z_hat)
    x = vcat(z_hat, y_hat)
    seed = similar(x)
    fill!(seed, zero(eltype(x)))
    seed[1:length(g_z)] .= _to_device(g_z, x)
    dh, dq = _barrier_block_vjp(C, x, seed, n_z, n_h, μ)
    target === :h && return dh
    target === :q && return dq
    return vcat(dh, dq)
end

_barrier_rows(m, ref) = _to_device([m.T m.W; m.A zeros(size(m.A, 1), size(m.W, 2))], ref)

function _barrier_block_vjp(C, x, seed, nz, nh, μ)
    d = x .^ 2 ./ eltype(x)(μ)
    dg = d .* seed
    isempty(axes(C, 1)) && return similar(x, 0), -dg[(nz + 1):end]
    CD = C .* transpose(d)
    v = cholesky(Symmetric(CD * C')) \ (C * dg)
    u = dg .- d .* (C' * v)
    return v[1:nh], -u[(nz + 1):end]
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
    μ::Float64;
    assessment_weight=μ,
    matched_mats=nothing,
)
    isfinite(assessment_weight) && assessment_weight >= 0 ||
        throw(ArgumentError("expected a nonnegative finite assessment weight"))
    B = size(Θ_hat, 2)
    size(Ξ_real, 2) == B && B > 0 ||
        throw(DimensionMismatch("expected a realized scenario for each forecast"))
    m = ChainRulesCore.ignore_derivatives() do
        return isnothing(mats) ? extract_standard_form(prob; target=method.target) : mats
    end
    if method.assessment === :matched && assessment_weight > 0
        reference = ChainRulesCore.ignore_derivatives() do
            return isnothing(matched_mats) ? _matched_matrices(prob, m) : matched_mats
        end
        Z = _barrier_decisions(method, m, Θ_hat, μ, length(m.c))
        scenarios = ChainRulesCore.ignore_derivatives() do
            return _to_device(Ξ_real, Z)
        end
        return eltype(Θ_hat)(
            sum(
                _reference_values(method.backend, reference, vcat(Z, scenarios), assessment_weight)
            ) / B,
        )
    end
    nz = length(prob.z_plan)
    Z = _barrier_decisions(method, m, Θ_hat, μ, nz)
    if isnothing(method.assessment) || method.assessment === :matched
        return eltype(Θ_hat)(_jump_batch_cost(prob, Z, Ξ_real))
    end
    scenarios = ChainRulesCore.ignore_derivatives() do
        return _to_device(Ξ_real, Z)
    end
    costs = if applicable(method.assessment, Z, scenarios, assessment_weight)
        method.assessment(Z, scenarios, assessment_weight)
    else
        method.assessment(Z, scenarios)
    end
    size(costs) == (B,) || throw(DimensionMismatch("assessment must return one cost per column"))
    return eltype(Θ_hat)(sum(costs) / B)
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
    target::Symbol;
    coupling_duals=false,
)
    Θ_cpu = Float64.(Array(Θ_batch))
    B = size(Θ_cpu, 2)
    n_z = length(mats.c)
    n_y = length(mats.q_base)
    Z_hat = zeros(Float64, n_z, B)
    Y_hat = zeros(Float64, n_y, B)
    objective_values = zeros(Float64, B)

    multipliers = coupling_duals ? zeros(length(mats.h_base), B) : nothing
    μ > 0 || throw(DomainError(μ, "expected positive barrier weight"))
    h0, q0, H, Q = _forecast_maps(mats, target, size(Θ_cpu, 1))
    for b in 1:B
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
        rows = @constraint(model, mats.W * y + mats.T * z .== h)
        @constraint(model, [j = 1:n_z], [tz[j], 1.0, z[j]] in MOI.ExponentialCone())
        @constraint(model, [k = 1:n_y], [ty[k], 1.0, y[k]] in MOI.ExponentialCone())
        @objective(model, Min, dot(mats.c, z) + dot(q, y) - μ * (sum(tz) + sum(ty)))

        _solve_checked!(model)
        coupling_duals && (multipliers[:, b] .= dual.(rows))
        Z_hat[:, b] .= value.(z)
        Y_hat[:, b] .= value.(y)
        objective_values[b] =
            objective_value(model) +
            mats.objective_constant +
            dot(mats.c, mats.z_shift) +
            dot(q, mats.y_shift)
    end

    coupling_duals && return Z_hat, Y_hat, objective_values, multipliers
    return Z_hat, Y_hat, objective_values
end

"""
    solve_batched_barrier(mats, Θ_batch, μ, target, backend)

Solve a batch of canonical barrier LPs. The ExaModels extension returns backend
arrays when device_output=true. The CPU fallback uses Clarabel.
"""
function solve_batched_barrier(
    mats::StandardFormTwoStageMatrices,
    Θ_batch::AbstractMatrix,
    μ::Float64,
    target::Symbol,
    backend;
    device_output=false,
    coupling_duals=false,
)
    backend isa CPU || throw(
        ArgumentError(
            "load ExaModels, MadNLP and the solver package for the requested accelerator"
        ),
    )
    return _cpu_fallback_batched_barrier(mats, Θ_batch, μ, target; coupling_duals)
end

# Only JuMP assessment consumes host decisions. Snapshot its parameter duals
# immediately after each solve because the next column reuses the same model.
function _jump_batch_cost(prob, Z, Ξ)
    decisions, scenarios = Array(Z), Array(Ξ)
    return sum(
        solve_assess!(prob, view(decisions, :, j), view(scenarios, :, j)) for j in axes(Z, 2)
    ) / size(Z, 2)
end

function ChainRulesCore.rrule(::typeof(_jump_batch_cost), prob, Z, Ξ)
    decisions, scenarios = Array(Z), Array(Ξ)
    B = size(Z, 2)
    grad = zeros(Float64, size(Z))
    cost = 0.0
    for j in axes(Z, 2)
        cost += solve_assess!(prob, view(decisions, :, j), view(scenarios, :, j))
        grad[:, j] .= _assessment_gradient(prob)
    end
    dz = _to_device(grad ./ B, Z)
    return cost / B, Δ -> (NoTangent(), NoTangent(), eltype(dz)(Δ) .* dz, NoTangent())
end

function _barrier_primals(method, m, Θ, μ, nz)
    z, y, _ = solve_batched_barrier(m, Θ, μ, method.target, method.backend; device_output=true)
    return z[1:nz, :] .+ _to_device(m.z_shift[1:nz], z), z, y
end

_barrier_decisions(method, m, Θ, μ, nz) = first(_barrier_primals(method, m, Θ, μ, nz))

function ChainRulesCore.rrule(::typeof(_barrier_decisions), method, m, Θ, μ, nz)
    Z, z, y = _barrier_primals(method, m, Θ, μ, nz)
    function decisions_pullback(seed)
        g = ChainRulesCore.unthunk(seed)
        # C stacks the coupling rows before the first-stage rows. With
        # D = diag(x² / μ), eliminate the primal block from the adjoint KKT
        # system. The SPD solve and forecast pullback use the solver's device.
        _, _, H, Q = _forecast_maps(m, method.target, size(Θ, 1))
        C = _barrier_rows(m, z)
        Hd, Qd = _to_device(H, z), _to_device(Q, z)
        primal = vcat(z, y)
        rhs = similar(primal)
        fill!(rhs, zero(eltype(rhs)))
        rhs[1:nz, :] .= g
        gradient = similar(z, size(Θ))
        nh, ncan = size(m.T)
        for j in axes(primal, 2)
            dh, dq = _barrier_block_vjp(C, primal[:, j], rhs[:, j], ncan, nh, μ)
            gradient[:, j] .= Hd' * dh .+ Qd' * dq
        end
        return NoTangent(),
        NoTangent(), NoTangent(), _to_device(gradient, Θ), NoTangent(),
        NoTangent()
    end
    return Z, decisions_pullback
end

# Fix every planned first-stage coordinate, including canonical slacks. Keeping
# its barrier in the realized solve also includes its contribution to the envelope.
function _matched_matrices(prob, plan)
    m = extract_standard_form(prob; target=:hq)
    m.A == plan.A && m.b == plan.b && m.z_shift == plan.z_shift || throw(
        ArgumentError("matched assessment requires the same canonical first-stage coordinates")
    )
    n = length(m.c)
    h, q, H, Q = _forecast_maps(m, :hq, length(prob.θ_plan))
    identity = Matrix{Float64}(I, n, n)
    return StandardFormTwoStageMatrices(
        zeros(0, n),
        Float64[],
        m.c,
        [identity; m.T],
        [zeros(n, length(q)); m.W],
        [-m.z_shift; h],
        q,
        Int[],
        Int[],
        ([identity zeros(n, size(H, 2)); zeros(length(h), n) H], [zeros(length(q), n) Q]),
        m.z_shift,
        m.y_shift,
        m.objective_constant,
    )
end

function _reference_values(backend, m, θ, μ)
    return solve_batched_barrier(m, θ, μ, :hq, backend; device_output=true)[3]
end

function ChainRulesCore.rrule(::typeof(_reference_values), backend, m, θ, μ)
    _, y, values, λ = solve_batched_barrier(
        m, θ, μ, :hq, backend; device_output=true, coupling_duals=true
    )
    _, _, H, Q = _forecast_maps(m, :hq, size(θ, 1))
    gradient = _to_device(H, y)' * λ + _to_device(Q, y)' * (y .+ _to_device(m.y_shift, y))
    function pullback(seed)
        Δ = ChainRulesCore.unthunk(seed)
        return NoTangent(),
        NoTangent(), NoTangent(), _to_device(gradient .* transpose(Δ), θ),
        NoTangent()
    end
    return values, pullback
end
