# ==============================================================================
# Example 2: Random Yield Benchmark (Appendix C.2.2, Page 20)
# ==============================================================================
import ParametricOptInterface as POI
using MultiStageDFL
using JuMP, HiGHS, Clarabel, DiffOpt, Flux
using Random, Statistics, LinearAlgebra

const SMOKE_TEST = get(ENV, "DFL_SMOKE_TEST", "false") == "true"
Random.seed!(1)

const n_prod = 5
const n_act = 10
const N_train = SMOKE_TEST ? 4 : 100
const N_test = SMOKE_TEST ? 3 : 30

const Y_base = 0.5 .+ 1.0 .* rand(n_prod, n_act)
const α_reg = randn(5)
const β_reg = randn(3, 5)

function sample_yield_data(n_samples)
    X = randn(3, n_samples)
    Y_list = Vector{Matrix{Float64}}(undef, n_samples)
    for s = 1:n_samples
        logits = [α_reg[r] + 4.0 * dot(β_reg[:, r], X[:, s]) for r = 1:5]
        probs = exp.(logits .- maximum(logits))
        probs ./= sum(probs)
        regime = findfirst(cumsum(probs) .>= rand())
        Y_s = 0.25 .* copy(Y_base)
        Y_s[regime, :] .= 4.0 .* Y_base[regime, :]
        Y_s .*= exp.(0.10 .* randn(n_prod, n_act))
        Y_list[s] = Y_s
    end
    return X, Y_list
end

X_train, Y_train = sample_yield_data(N_train)
X_test, Y_test = sample_yield_data(N_test)
Y_bar = mean(Y_train)

μ_X = mean(X_train, dims = 2)
σ_X = std(X_train, dims = 2)
X_train_std = Float32.((X_train .- μ_X) ./ σ_X)
X_test_std = Float32.((X_test .- μ_X) ./ σ_X)

plan_m = Model(() -> POI.Optimizer(HiGHS.Optimizer))
set_silent(plan_m)

@variable(plan_m, z_plan[1:n_prod] >= 0)
@variable(plan_m, v_plan[1:n_act] >= 0)
@variable(plan_m, sp_plan[1:n_prod] >= 0)
@variable(plan_m, sm_plan[1:n_prod] >= 0)
@variable(plan_m, q_hat[1:20] in Parameter(1.0))

@constraint(plan_m, sum(z_plan) == 5.0)
@constraint(plan_m, Y_bar * v_plan + sp_plan - sm_plan .== 2.0 .- z_plan)

y_all = vcat(v_plan, sp_plan, sm_plan)
@objective(plan_m, Min, sum(z_plan) + dot(q_hat, y_all))

assess_m = Model(() -> POI.Optimizer(HiGHS.Optimizer))
set_silent(assess_m)
@variable(assess_m, z_assess[1:n_prod] in Parameter(1.0))
@variable(assess_m, Y_param[1:n_prod, 1:n_act] in Parameter(1.0))
@variable(assess_m, v_a[1:n_act] >= 0)
@variable(assess_m, sp_a[1:n_prod] >= 0)
@variable(assess_m, sm_a[1:n_prod] >= 0)
@constraint(assess_m, Y_param * v_a + sp_a - sm_a .== 2.0 .- z_assess)
@objective(assess_m, Min, 2.0 * sum(v_a) + 50.0 * sum(sp_a) + 0.1 * sum(sm_a))

prob_yield = TwoStageDFLProblem(
    plan_model = plan_m,
    z_plan = z_plan,
    y_plan = y_all,
    θ_plan = q_hat,
    assess_model = assess_m,
    z_assess = z_assess,
    ξ_assess = vec(Y_param),
    first_stage_cost = ones(n_prod),
)

Ξ_train = hcat([vec(Y_s) for Y_s in Y_train]...)
dataset_yield = SolverLabeledDataset(
    X_train_std,
    Ξ_train,
    zeros(Float32, n_prod, N_train),
    zeros(Float32, 0, N_train),
)

pos_map(t) = 0.5f0 .* (t .+ sqrt.(t .^ 2 .+ 4.0f0))
nn_yield = Chain(
    Dense(3 => 128, gelu),
    Dense(128 => 128, gelu),
    Dense(128 => 128, gelu),
    Dense(128 => 20),
    pos_map,
)

train_dfl!(
    nn_yield,
    prob_yield,
    dataset_yield,
    BatchedBarrierDFL(schedule = [1.0, 0.1, 0.01], target = :q);
    epochs = SMOKE_TEST ? 3 : 80,
    lr = 1e-3,
    batch_size = 10,
)
