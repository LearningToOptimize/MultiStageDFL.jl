"""
    ResidualSupportDFL(prob; backend=CPU())

Prepare the planning and signed-error recourse LPs for RHS-only forecasts.
The planning model must have fixed recourse costs and technology. Prepare a new
method after changing the model. Each CPU training task needs its own instance
because the HiGHS workspace is mutable. For GPU training load ExaModels, MadNLP
and the corresponding device solver and pass the backend of the training arrays.
"""
struct ResidualSupportDFL{P,B,W} <: AbstractDFLMethod
    problem::P
    backend::B
    workspace::W
    H::Matrix{Float64}
    base::Vector{Float64}
    b::Vector{Float64}
    offset::Float64
end

function ResidualSupportDFL(prob::TwoStageDFLProblem; backend=CPU())
    m = extract_standard_form(prob; target=:h)
    base, q, H, _ = _forecast_maps(m, :h, length(prob.θ_plan))
    isempty(H) && throw(ArgumentError("at least one RHS row and forecast coordinate required"))
    a, n = size(m.A)
    r, k = size(m.W)
    # Equality matrix of the joint LP in variables (z, planned y, residual v).
    E = [m.A zeros(a, 2k); m.T m.W zeros(r, k); zeros(r, n + k) m.W]
    costs = [m.c; q; q]
    workspace = _residual_workspace(backend, E, costs)
    offset = m.objective_constant + dot(m.c, m.z_shift) + dot(q, m.y_shift)
    return ResidualSupportDFL(prob, backend, workspace, H, base, m.b, offset)
end

function _residual_workspace(::CPU, E, costs)
    model = Model(HiGHS.Optimizer)
    set_silent(model)
    @variable(model, π[1:size(E, 1)])
    @constraint(model, E' * π .<= costs)
    return (; model, π)
end

_residual_workspace(backend, E, costs) = (; E, costs)

function _residual_multipliers(::CPU, w, rhs)
    π = Matrix{Float64}(undef, size(rhs))
    for j in axes(rhs, 2)
        @objective(w.model, Max, dot(view(rhs, :, j), w.π))
        _solve_checked!(w.model)
        π[:, j] = value.(w.π)
    end
    return π
end

function _residual_multipliers(backend, w, rhs)
    return throw(ArgumentError("load ExaModels, MadNLP and the solver for backend $backend"))
end

function _residual_oracle(method, forecasts, scenarios)
    eltype(forecasts) <: AbstractFloat && eltype(scenarios) <: AbstractFloat ||
        throw(ArgumentError("residual-support inputs must have floating-point coordinates"))
    size(forecasts) == size(scenarios) || throw(DimensionMismatch("forecast and scenario shapes"))
    size(forecasts, 1) == size(method.H, 2) || throw(DimensionMismatch("forecast coordinates"))
    B = size(forecasts, 2)
    B > 0 || throw(ArgumentError("empty residual-support batch"))
    method.backend == get_backend(forecasts) == get_backend(scenarios) ||
        throw(ArgumentError("forecast and scenario arrays must match the method backend"))
    H = _to_device(method.H, forecasts)
    u = _to_device(method.base, forecasts) .+ H * forecasts
    residual = H * (scenarios .- forecasts)
    rhs = if isempty(method.b)
        vcat(u, residual)
    else
        vcat(repeat(_to_device(method.b, forecasts), 1, B), u, residual)
    end
    π = _residual_multipliers(method.backend, method.workspace, rhs)
    start = length(method.b) + 1
    r = size(H, 1)
    plan = π[start:(start + r - 1), :]
    error_dual = π[(start + r):end, :]
    loss = method.offset + sum(rhs .* π) / B
    return eltype(forecasts)(loss),
    _to_device(H' * (plan .- error_dual) / B, forecasts),
    _to_device(H' * error_dual / B, scenarios)
end

"""
    residual_support_loss(method, forecasts, scenarios)

Mean of `V(u) + ρ(h-u)` over the columns of two equally shaped floating-point
matrices on the method's backend. Both arguments use planning parameter order.
The pullback uses optimal planning and residual duals, including at ties where
it selects a subgradient. Both LPs must have finite attained optima.
"""
function residual_support_loss(
    method::ResidualSupportDFL, forecasts::AbstractMatrix, scenarios::AbstractMatrix
)
    return first(_residual_oracle(method, forecasts, scenarios))
end

function ChainRulesCore.rrule(
    ::typeof(residual_support_loss),
    method::ResidualSupportDFL,
    forecasts::AbstractMatrix,
    scenarios::AbstractMatrix,
)
    loss, g, s = _residual_oracle(method, forecasts, scenarios)
    return loss, Δ -> (NoTangent(), NoTangent(), Δ .* g, Δ .* s)
end

function dfl_loss(
    method::ResidualSupportDFL,
    prob::TwoStageDFLProblem,
    θ::AbstractVector,
    ξ::AbstractVector,
    labels...,
)
    prob === method.problem || throw(ArgumentError("method was prepared for a different problem"))
    return residual_support_loss(method, reshape(θ, :, 1), reshape(ξ, :, 1))
end
