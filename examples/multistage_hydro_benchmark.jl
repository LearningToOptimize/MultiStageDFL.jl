# ==============================================================================
# 4-Stage Hydro-Thermal Reservoir Dispatch Benchmark (MultiStageDFL.jl)
# ==============================================================================
# Run from package root:
#   julia --project=. examples/multistage_hydro_benchmark.jl

using MultiStageDFL
using JuMP, HiGHS, Flux
using Random, Statistics, LinearAlgebra

const SMOKE_TEST = get(ENV, "DFL_SMOKE_TEST", "false") == "true"
Random.seed!(1)

const T_STAGES = 4
const Z_INIT = 50.0     # Initial reservoir level
const Z_MAX = 100.0     # Reservoir capacity
const U_MAX = 35.0      # Max turbine flow per stage
const C_THERMAL = 40.0  # Thermal generation cost ($/MWh)
const C_SPILL = 5.0     # Environmental spillage penalty
const C_TERMINAL = -15.0 # Terminal water value at t = T

# ==============================================================================
# 1. Contextual Inflow & Demand Generator (3D context -> 3 future stages)
# ==============================================================================
const α_inflow = [18.0, 22.0, 15.0]
const β_inflow = [4.0 2.0 -1.0; 1.5 5.0 2.0; 3.0 1.0 4.0]
const DEMAND_PROFILE = [45.0, 55.0, 50.0, 48.0] # Stages 1..4

function sample_hydro_trajectories(n_samples::Int)
    X = abs.(randn(3, n_samples)) # Seasonal / weather covariates
    # Future uncertain net inflows h_t = inflow_t for t = 2..T
    H_traj = zeros(1, T_STAGES - 1, n_samples)
    for i = 1:n_samples, tau = 1:(T_STAGES-1)
        mean_inf = α_inflow[tau] + dot(β_inflow[tau, :], X[:, i] .^ 2)
        H_traj[1, tau, i] = max(1.0, mean_inf + 4.0 * randn())
    end
    return X, H_traj
end

X_tr, H_tr = sample_hydro_trajectories(SMOKE_TEST ? 8 : 120)
X_te, H_te = sample_hydro_trajectories(SMOKE_TEST ? 4 : 40)

μ_X, σ_X = mean(X_tr, dims = 2), std(X_tr, dims = 2)
X_tr_s = Float32.((X_tr .- μ_X) ./ σ_X)
X_te_s = Float32.((X_te .- μ_X) ./ σ_X)

# ==============================================================================
# 2. Build MultiStageDFLProblem (T = 4)
# ==============================================================================
pm = Model(HiGHS.Optimizer)
set_silent(pm)

@variable(pm, 0 <= z[t=1:T_STAGES] <= Z_MAX) # Reservoir storage at end of stage t
@variable(pm, 0 <= u[t=1:T_STAGES] <= U_MAX) # Hydro turbine release
@variable(pm, s[t=1:T_STAGES] >= 0)          # Spillage
@variable(pm, g[t=1:T_STAGES] >= 0)          # Thermal generation

# POI parameters for predicted future inflows ĥ_2, ĥ_3, ĥ_4
@variable(pm, h_hat[tau=1:(T_STAGES-1)] in Parameter(20.0))

# Stage 1 known inflow = 20.0
@constraint(pm, z[1] + u[1] + s[1] == Z_INIT + 20.0)

# Stages t = 2..T water balance (RHS = ĥ_{t-1})
h_cons = Vector{JuMP.ConstraintRef}[]
for t = 2:T_STAGES
    c_bal = @constraint(pm, z[t] - z[t-1] + u[t] + s[t] == h_hat[t-1])
    push!(h_cons, [c_bal])
end

# Power balance at every stage t = 1..T
@constraint(pm, [t = 1:T_STAGES], u[t] + g[t] >= DEMAND_PROFILE[t])

@objective(
    pm,
    Min,
    sum(C_THERMAL * g[t] + C_SPILL * s[t] for t = 1:T_STAGES) + C_TERMINAL * z[T_STAGES]
)

ms_prob = MultiStageDFLProblem(
    T_STAGES,
    pm,
    [[z[t]] for t = 1:T_STAGES],
    [[h_hat[tau]] for tau = 1:(T_STAGES-1)],
    h_cons,
    JuMP.Model[],
    Vector{JuMP.VariableRef}[],
    Vector{JuMP.VariableRef}[],
    Vector{JuMP.VariableRef}[],
    [[0.0] for _ = 1:T_STAGES],
)

# ==============================================================================
# 3. Offline Dual Target Generation & Barrier-Free Training
# ==============================================================================
println("Building 4-stage offline target duals...")
t_prep = @elapsed ms_ds = build_multistage_dataset(ms_prob, X_tr_s, H_tr; k = 5)
println("Offline duals ready in $(round(t_prep, digits=2))s.")

nn = Chain(Dense(3 => 64, gelu), Dense(64 => 64, gelu), Dense(64 => T_STAGES - 1), softplus)

t_train = @elapsed train_multistage_dfl!(
    nn,
    ms_prob,
    ms_ds;
    epochs = SMOKE_TEST ? 3 : 80,
    lr = 1e-3,
    batch_size = 8,
)
println("4-stage Fenchel-Young training finished in $(round(t_train, digits=2))s!")

# ==============================================================================
# 4. Evaluate Out-of-Sample Trajectory Cost vs. Clairvoyant Oracle
# ==============================================================================
function evaluate_multistage_cost(nn, prob, X_s, H_true)
    n_test = size(X_s, 2)
    regrets = Float64[]
    for i = 1:n_test
        # 1. Predict future inflow trajectory ĥ_{2:T} and induce first-stage z_1
        h_pred = reshape(Array(nn(X_s[:, i:i])), 1, T_STAGES - 1)
        z1_hat, _, _ = solve_multistage_plan!(prob, h_pred)

        # 2. Evaluate recourse across true future inflows H_true[:, :, i] with z[1] fixed to z1_hat[1]
        fix(z[1], z1_hat[1]; force = true)
        _, _, cost_hat = solve_multistage_plan!(prob, H_true[:, :, i])
        unfix(z[1])
        set_lower_bound(z[1], 0.0)
        set_upper_bound(z[1], Z_MAX)

        # 3. Clairvoyant optimal cost on H_true[:, :, i]
        _, _, cost_oracle = solve_multistage_plan!(prob, H_true[:, :, i])

        push!(regrets, 100.0 * (cost_hat - cost_oracle) / abs(cost_oracle))
    end
    return mean(regrets), std(regrets) / sqrt(n_test)
end

mean_reg, se_reg = evaluate_multistage_cost(nn, ms_prob, X_te_s, H_te)
println(
    "4-Stage Out-of-Sample Relative Regret: $(round(mean_reg, digits=3))% (± $(round(se_reg, digits=3))%)",
)

# Compare the learned policy with a context-independent forecast fitted on training data.
constant_inflow = dropdims(mean(H_tr; dims = 3); dims = 3)
baseline_reg, baseline_se =
    evaluate_multistage_cost(_ -> vec(constant_inflow), ms_prob, X_te_s, H_te)
println("Constant mean-inflow forecast: $baseline_reg% (± $baseline_se%)")
