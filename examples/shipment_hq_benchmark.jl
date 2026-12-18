# ==============================================================================
# Example 3: Shipment (h, q) Joint Uncertainty Benchmark (Appendix C.2.1, Page 20)
# ==============================================================================
import ParametricOptInterface as POI
using MultiStageDFL
using JuMP, HiGHS, Clarabel, DiffOpt, Flux
using Random, Statistics, LinearAlgebra

const SMOKE_TEST = get(ENV, "DFL_SMOKE_TEST", "false") == "true"
Random.seed!(1)

const n_wh = 4
const n_loc = 12
const N_train = SMOKE_TEST ? 4 : 100
const N_test = SMOKE_TEST ? 3 : 30

wh_coords = rand(n_wh, 2)
loc_coords = rand(n_loc, 2)
const c_ship_base =
    [10.0 * norm(wh_coords[i, :] - loc_coords[j, :]) for i = 1:n_wh, j = 1:n_loc]
const α = 50.0 .+ 5.0 .* randn(n_loc)
const β =
    hcat(6.0 .+ 8.0 .* rand(n_loc), 1.0 .+ 8.0 .* rand(n_loc), -2.0 .+ 8.0 .* rand(n_loc))

const x_bar = fill(sqrt(2 / π), 3)
const L_shock = [cos(2π * (i - 1) / 4 + 2π * (k - 1) / 3) / sqrt(3) for i = 1:n_wh, k = 1:3]

function sample_shipment_hq(n_samples)
    X = abs.(randn(3, n_samples))
    D = zeros(n_loc, n_samples)
    C_real = zeros(n_wh, n_loc, n_samples)

    for s = 1:n_samples
        for j = 1:n_loc
            D[j, s] = max(1e-6, α[j] + dot(β[j, :], X[:, s] .^ 2) + 5.0 * randn())
        end
        for i = 1:n_wh
            prob_shock =
                0.15 + 0.7 / (1.0 + exp(-1.5 * dot(L_shock[i, :], X[:, s] .- x_bar)))
            surcharge = (rand() < prob_shock) ? 20.0 : 0.0
            C_real[i, :, s] .= c_ship_base[i, :] .+ surcharge
        end
    end
    return X, D, C_real
end

X_train, D_train, C_train = sample_shipment_hq(N_train)
X_test, D_test, C_test = sample_shipment_hq(N_test)

μ_X = mean(X_train, dims = 2)
σ_X = std(X_train, dims = 2)
X_train_std = Float32.((X_train .- μ_X) ./ σ_X)
X_test_std = Float32.((X_test .- μ_X) ./ σ_X)

plan_m = Model(() -> POI.Optimizer(HiGHS.Optimizer))
set_silent(plan_m)

@variable(plan_m, z_plan[1:n_wh] >= 0)
@variable(plan_m, e_plan[1:n_wh] >= 0)
@variable(plan_m, v_plan[1:n_wh, 1:n_loc] >= 0)
@variable(plan_m, h_hat[1:n_loc] in Parameter(50.0))
@variable(plan_m, q_ship_hat[1:n_wh, 1:n_loc] in Parameter(5.0))

@constraint(plan_m, dem_con[j=1:n_loc], sum(v_plan[i, j] for i = 1:n_wh) >= h_hat[j])
@constraint(
    plan_m,
    [i = 1:n_wh],
    sum(v_plan[i, j] for j = 1:n_loc) <= z_plan[i] + e_plan[i]
)

@objective(
    plan_m,
    Min,
    5.0 * sum(z_plan) +
    100.0 * sum(e_plan) +
    sum(q_ship_hat[i, j] * v_plan[i, j] for i = 1:n_wh, j = 1:n_loc)
)

assess_m = Model(() -> POI.Optimizer(HiGHS.Optimizer))
set_silent(assess_m)
@variable(assess_m, z_assess[1:n_wh] in Parameter(0.0))
@variable(assess_m, d_real[1:n_loc] in Parameter(50.0))
@variable(assess_m, c_real[1:n_wh, 1:n_loc] in Parameter(5.0))
@variable(assess_m, e_a[1:n_wh] >= 0)
@variable(assess_m, v_a[1:n_wh, 1:n_loc] >= 0)
@constraint(assess_m, [j = 1:n_loc], sum(v_a[i, j] for i = 1:n_wh) >= d_real[j])
@constraint(assess_m, [i = 1:n_wh], sum(v_a[i, j] for j = 1:n_loc) <= z_assess[i] + e_a[i])
@objective(
    assess_m,
    Min,
    100.0 * sum(e_a) + sum(c_real[i, j] * v_a[i, j] for i = 1:n_wh, j = 1:n_loc)
)

prob_hq = TwoStageDFLProblem(
    plan_model = plan_m,
    z_plan = z_plan,
    y_plan = vcat(e_plan, vec(v_plan)),
    θ_plan = vcat(h_hat, vec(q_ship_hat)),
    h_plan_cons = dem_con,
    assess_model = assess_m,
    z_assess = z_assess,
    ξ_assess = vcat(d_real, vec(c_real)),
    first_stage_cost = fill(5.0, n_wh),
)

Ξ_train = vcat(D_train, reshape(C_train, n_wh * n_loc, N_train))
dataset_hq = SolverLabeledDataset(
    X_train_std,
    Ξ_train,
    zeros(Float32, n_wh, N_train),
    zeros(Float32, n_loc, N_train),
)

nn_hq = Chain(
    Dense(3 => 128, gelu),
    Dense(128 => 128, gelu),
    Dense(128 => 128, gelu),
    Dense(128 => n_loc + n_wh * n_loc),
    softplus,
)

train_dfl!(
    nn_hq,
    prob_hq,
    dataset_hq,
    BatchedBarrierDFL(schedule = [1.0, 0.1], target = :hq);
    epochs = SMOKE_TEST ? 3 : 80,
    lr = 1e-4,
    batch_size = 10,
)
