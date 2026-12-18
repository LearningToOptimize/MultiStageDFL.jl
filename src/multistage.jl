# ==============================================================================
# Multi-Stage (T >= 3) Support-Function DFL Extension
# ==============================================================================

"""
    MultiStageDFLProblem

Represents a T-stage contextual stochastic linear program via a rolled-out
single-trajectory `plan_model` parameterized by future forecasts `θ_stages[2:T]`,
plus per-stage `assess_models[1:T]` for closed-loop rolling-horizon evaluation.
"""
struct MultiStageDFLProblem{M1<:JuMP.AbstractModel,M2<:JuMP.AbstractModel}
    T::Int
    plan_model::M1
    z_plan::Vector{Vector{JuMP.VariableRef}}          # z_plan[t] for t = 1..T
    θ_plan::Vector{Vector{JuMP.VariableRef}}          # θ_plan[t] for t = 2..T (POI parameters)
    h_plan_cons::Vector{Vector{JuMP.ConstraintRef}}   # h_plan_cons[t] for t = 2..T
    stage_models::Vector{M2}                          # Online stage models t = 1..T for rolling rollout
    z_curr_param::Vector{Vector{JuMP.VariableRef}}    # POI state parameter in stage_models[t]
    z_prev_param::Vector{Vector{JuMP.VariableRef}}    # POI incoming state z_{t-1} in stage_models[t]
    ξ_stage_param::Vector{Vector{JuMP.VariableRef}}   # POI realized scenario ξ_t in stage_models[t]
    stage_costs::Vector{Vector{Float64}}              # Deterministic cost vectors c_t
end

"""
    solve_multistage_plan!(prob::MultiStageDFLProblem, H_hat::AbstractMatrix)

Given predicted trajectory `H_hat` of size `(n_h, T - 1)` for stages `t = 2..T`,
solves the rolled-out single-trajectory LP and returns `(z_1*, Λ_pred, obj_val)`.
"""
function solve_multistage_plan!(prob::MultiStageDFLProblem, H_hat::AbstractMatrix)
    size(H_hat, 2)==prob.T-1 && all(p->length(p)==size(H_hat, 1), prob.θ_plan) ||
        throw(DimensionMismatch("forecast trajectory shape"))
    for t = 2:prob.T
        for (p, val) in zip(prob.θ_plan[t-1], view(H_hat, :, t - 1))
            JuMP.set_parameter_value(p, Float64(val))
        end
    end
    _solve_checked!(prob.plan_model; duals = true)
    z1_val = JuMP.value.(prob.z_plan[1])
    Λ_pred = hcat([JuMP.dual.(ParameterRef.(prob.θ_plan[t-1])) for t = 2:prob.T]...)
    return z1_val, Λ_pred, JuMP.objective_value(prob.plan_model)
end

"""
    MultiStageDataset

Stores initial contexts `X` (`n_feat × N`), realized multi-stage trajectories
`Ξ_traj` (`n_h × (T-1) × N`), and offline target stage duals `Λ_star` (`n_h × (T-1) × N`).
"""
struct MultiStageDataset{
    TX<:AbstractMatrix,
    TΞ<:AbstractArray{<:Real,3},
    TΛ<:AbstractArray{<:Real,3},
}
    X::TX
    Ξ_traj::TΞ
    Λ_star::TΛ
end

"""
    build_multistage_dataset(prob::MultiStageDFLProblem, X, Ξ_traj; k=5)

Computes offline k-NN contextual trajectory duals `Λ_star[:, :, i]` across stages `2..T`.
"""
function build_multistage_dataset(
    prob::MultiStageDFLProblem,
    X::AbstractMatrix,
    Ξ_traj::AbstractArray{<:Real,3};
    k::Int = 5,
)
    X_cpu = Array(X)
    Ξ_cpu = Array(Ξ_traj)
    n_samples = size(X_cpu, 2)
    n_h, n_future, _ = size(Ξ_cpu)
    k>0 && n_samples>0 || throw(ArgumentError("positive k and sample count required"))
    n_future==prob.T-1 && size(Ξ_cpu, 3)==n_samples ||
        throw(DimensionMismatch("trajectory shape"))
    Λ_star = zeros(Float32, n_h, n_future, n_samples)

    for i = 1:n_samples
        dists = [norm(X_cpu[:, i] - X_cpu[:, j]) for j = 1:n_samples]
        nbrs = partialsortperm(dists, 1:min(k, n_samples))
        λ_acc = zeros(Float64, n_h, n_future)
        for nbr in nbrs
            _, Λ_v, _ = solve_multistage_plan!(prob, view(Ξ_cpu, :, :, nbr))
            λ_acc .+= Λ_v
        end
        Λ_star[:, :, i] .= Float32.(λ_acc ./ length(nbrs))
    end
    return MultiStageDataset(X, Ξ_traj, Λ_star)
end

"""
    multistage_fy_loss(prob::MultiStageDFLProblem, h_hat_flat::AbstractVector, λ_star_flat::AbstractVector)

Telescopic T-stage Fenchel–Young support loss:
L_FY(ĥ_{2:T}; λ*_{2:T}) = V(ĥ_{2:T}) - ∑_{t=2}^T ⟨ĥ_t, λ*_t⟩.
"""
function multistage_fy_loss(
    prob::MultiStageDFLProblem,
    h_hat_flat::AbstractVector,
    λ_star_flat::AbstractVector,
)
    n_h = length(prob.θ_plan[1])
    H_hat = reshape(Array(h_hat_flat), n_h, prob.T - 1)
    _, _, V_val = solve_multistage_plan!(prob, H_hat)
    return eltype(h_hat_flat)(V_val - dot(Array(h_hat_flat), Array(λ_star_flat)))
end

function ChainRulesCore.rrule(
    ::typeof(multistage_fy_loss),
    prob::MultiStageDFLProblem,
    h_hat_flat::AbstractVector,
    λ_star_flat::AbstractVector,
)
    n_h = length(prob.θ_plan[1])
    h_cpu = Array(h_hat_flat)
    λ_cpu = Array(λ_star_flat)
    H_hat = reshape(h_cpu, n_h, prob.T - 1)

    _, Λ_pred, V_val = solve_multistage_plan!(prob, H_hat)
    loss_val = eltype(h_hat_flat)(V_val - dot(h_cpu, λ_cpu))
    grad_h = _to_device(vec(Λ_pred) .- λ_cpu, h_hat_flat)

    function ms_fy_pullback(Δy)
        return NoTangent(), NoTangent(), Δy .* grad_h, NoTangent()
    end
    return loss_val, ms_fy_pullback
end

"""
    train_multistage_dfl!(nn, prob::MultiStageDFLProblem, ds::MultiStageDataset; epochs=80, lr=1e-3, batch_size=8)
"""
function train_multistage_dfl!(
    nn,
    prob::MultiStageDFLProblem,
    ds::MultiStageDataset;
    epochs::Int = 80,
    lr::Real = 1e-3,
    batch_size::Int = 8,
    verbose::Bool = true,
)
    opt_state = Flux.setup(Flux.Adam(Float32(lr)), nn)
    n_samples = size(ds.X, 2)

    for epoch = 1:epochs
        perm = randperm(n_samples)
        total_loss = 0.0f0

        for start_idx = 1:batch_size:n_samples
            b_idx = perm[start_idx:min(start_idx+batch_size-1, n_samples)]
            X_b = ds.X[:, b_idx]

            loss, grads = Flux.withgradient(nn) do m
                H_flat_b = m(X_b) # (n_h * (T - 1), batch)
                l_b = zero(eltype(H_flat_b))
                for (col, i) in enumerate(b_idx)
                    λ_flat_i = vec(view(ds.Λ_star, :, :, i))
                    l_b += multistage_fy_loss(prob, view(H_flat_b, :, col), λ_flat_i)
                end
                return l_b / length(b_idx)
            end

            Flux.update!(opt_state, nn, grads[1])
            total_loss += loss * length(b_idx)
        end

        if verbose && (epoch % 20 == 0 || epoch == 1)
            println(
                "MultiStage Epoch $epoch/$epochs | FY Support Loss: $(round(total_loss / n_samples, digits=4))",
            )
        end
    end
    return nn
end
