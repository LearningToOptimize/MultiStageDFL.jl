# ==============================================================================
# Example 1: Shipment Planning (h) — Fenchel-Young vs Smoothed QP vs Batched Barrier
# ==============================================================================
using MultiStageDFL
using JuMP, HiGHS, Clarabel, DiffOpt, Flux
using Random, Statistics, LinearAlgebra

Random.seed!(1)

const n_wh = 4
const n_loc = 12
const N_train = 100
const N_test = 30

wh_coords = rand(n_wh, 2)
loc_coords = rand(n_loc, 2)
const c_ship = [10.0 * norm(wh_coords[i, :] - loc_coords[j, :]) for i = 1:n_wh, j = 1:n_loc]

const α = 50.0 .+ 5.0 .* randn(n_loc)
const β =
    hcat(6.0 .+ 8.0 .* rand(n_loc), 1.0 .+ 8.0 .* rand(n_loc), -2.0 .+ 8.0 .* rand(n_loc))

sample_contexts(n) = abs.(randn(3, n))
function sample_demands(X)
    n = size(X, 2)
    D = zeros(n_loc, n)
    for s = 1:n, j = 1:n_loc
        D[j, s] = max(1e-6, α[j] + dot(β[j, :], X[:, s] .^ 2) + 5.0 * randn())
    end
    return D
end

X_train = sample_contexts(N_train)
D_train = sample_demands(X_train)
X_test = sample_contexts(N_test)

μ_X = mean(X_train, dims = 2)
σ_X = std(X_train, dims = 2)
X_train_std = Float32.((X_train .- μ_X) ./ σ_X)
X_test_std = Float32.((X_test .- μ_X) ./ σ_X)

function build_shipment_problem(; smoothed::Bool = false)
    plan_m =
        smoothed ? DiffOpt.conic_diff_model(HiGHS.Optimizer) :
        DiffOpt.diff_model(HiGHS.Optimizer)
    set_silent(plan_m)

    @variable(plan_m, z_plan[1:n_wh] >= 0)
    @variable(plan_m, e_plan[1:n_wh] >= 0)
    @variable(plan_m, v_plan[1:n_wh, 1:n_loc] >= 0)
    @variable(plan_m, h_hat[1:n_loc] in Parameter(50.0))
    ρ = Ref(1.0)

    @constraint(plan_m, dem_con[j=1:n_loc], sum(v_plan[i, j] for i = 1:n_wh) >= h_hat[j])
    @constraint(
        plan_m,
        [i = 1:n_wh],
        sum(v_plan[i, j] for j = 1:n_loc) <= z_plan[i] + e_plan[i]
    )

    base_obj =
        5.0 * sum(z_plan) +
        100.0 * sum(e_plan) +
        sum(c_ship[i, j] * v_plan[i, j] for i = 1:n_wh, j = 1:n_loc)
    @objective(
        plan_m,
        Min,
        base_obj +
        (smoothed ? ρ[] * (sum(z_plan .^ 2) + sum(e_plan .^ 2) + sum(v_plan .^ 2)) : 0.0)
    )

    assess_m = Model(HiGHS.Optimizer)
    set_silent(assess_m)
    @variable(assess_m, z_assess[1:n_wh] in Parameter(0.0))
    @variable(assess_m, d_real[1:n_loc] in Parameter(50.0))
    @variable(assess_m, e_assess[1:n_wh] >= 0)
    @variable(assess_m, v_assess[1:n_wh, 1:n_loc] >= 0)
    @constraint(assess_m, [j = 1:n_loc], sum(v_assess[i, j] for i = 1:n_wh) >= d_real[j])
    @constraint(
        assess_m,
        [i = 1:n_wh],
        sum(v_assess[i, j] for j = 1:n_loc) <= z_assess[i] + e_assess[i]
    )
    @objective(
        assess_m,
        Min,
        100.0 * sum(e_assess) +
        sum(c_ship[i, j] * v_assess[i, j] for i = 1:n_wh, j = 1:n_loc)
    )

    return TwoStageDFLProblem(
        plan_model = plan_m,
        z_plan = z_plan,
        y_plan = vcat(e_plan, vec(v_plan)),
        θ_plan = h_hat,
        h_plan_cons = dem_con,
        assess_model = assess_m,
        z_assess = z_assess,
        ξ_assess = d_real,
        first_stage_cost = fill(5.0, n_wh),
    ),
    ρ
end

prob_lp, _ = build_shipment_problem(smoothed = false)
dataset = build_labeled_dataset(prob_lp, X_train_std, D_train; k = 5)
nn = Chain(
    Dense(3 => 128, gelu),
    Dense(128 => 128, gelu),
    Dense(128 => 128, gelu),
    Dense(128 => n_loc),
    softplus,
)
train_dfl!(nn, prob_lp, dataset, FenchelYoungDFL(); epochs = 80, lr = 1e-3)
