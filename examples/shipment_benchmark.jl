# ==============================================================================
# Shipment Planning (h) Benchmark: Comparing All 3 DFL Paradigms in MultiStageDFL.jl
# ==============================================================================
# Run from package root with:
#   julia --project=. examples/shipment_benchmark.jl

using MultiStageDFL
using JuMP, HiGHS, Clarabel, DiffOpt, Flux
using Random, Statistics, LinearAlgebra

Random.seed!(1)

# 1. Exact Shipment Planning (h) Data Generator (Appendix C.2.1, Page 20)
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

# 2. Helper to build TwoStageDFLProblem with optional Quadratic Regularizer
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
    reg_term =
        smoothed ? ρ[] * (sum(z_plan .^ 2) + sum(e_plan .^ 2) + sum(v_plan .^ 2)) : 0.0
    @objective(plan_m, Min, base_obj + reg_term)

    # Assess model (always unsmoothed exact recourse)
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

    prob = TwoStageDFLProblem(
        plan_model = plan_m,
        z_plan = z_plan,
        y_plan = vcat(e_plan, vec(v_plan)),
        θ_plan = h_hat,
        h_plan_cons = dem_con,
        assess_model = assess_m,
        z_assess = z_assess,
        ξ_assess = d_real,
        first_stage_cost = fill(5.0, n_wh),
    )
    return prob, ρ
end

# 3. Precompute Monte Carlo Test Scenarios & SAA Oracle Costs (30 contexts x 5 batches x 100)
n_batches, batch_size = 5, 100
eval_scenarios = zeros(n_loc, batch_size, n_batches, N_test)
oracle_costs = zeros(n_batches, N_test)

oracle_m = Model(HiGHS.Optimizer)
set_silent(oracle_m)
@variable(oracle_m, z_o[1:n_wh] >= 0)
@variable(oracle_m, e_o[1:batch_size, 1:n_wh] >= 0)
@variable(oracle_m, v_o[1:batch_size, 1:n_wh, 1:n_loc] >= 0)
@constraint(
    oracle_m,
    o_dem[s=1:batch_size, j=1:n_loc],
    sum(v_o[s, i, j] for i = 1:n_wh) >= 0.0
)
@constraint(
    oracle_m,
    [s = 1:batch_size, i = 1:n_wh],
    sum(v_o[s, i, j] for j = 1:n_loc) <= z_o[i] + e_o[s, i]
)
@objective(
    oracle_m,
    Min,
    5.0 * sum(z_o) +
    (1.0 / batch_size) * (
        100.0 * sum(e_o) +
        sum(c_ship[i, j] * v_o[s, i, j] for s = 1:batch_size, i = 1:n_wh, j = 1:n_loc)
    )
)

for ctx = 1:N_test, b = 1:n_batches
    D_b = sample_demands(repeat(X_test[:, ctx:ctx], 1, batch_size))
    eval_scenarios[:, :, b, ctx] .= D_b
    for s = 1:batch_size, j = 1:n_loc
        set_normalized_rhs(o_dem[s, j], D_b[j, s])
    end
    optimize!(oracle_m)
    oracle_costs[b, ctx] = objective_value(oracle_m)
end

# 4. Run Side-by-Side Comparison
make_nn() = Chain(
    Dense(3 => 128, gelu),
    Dense(128 => 128, gelu),
    Dense(128 => 128, gelu),
    Dense(128 => n_loc),
    softplus,
)

# --- A. Barrier-Free Fenchel-Young LP Surrogate ---
println("
=== 1. Barrier-Free Fenchel-Young LP Surrogate ===")
prob_lp, _ = build_shipment_problem(smoothed = false)
dataset = build_labeled_dataset(prob_lp, X_train_std, D_train; k = 5)
Random.seed!(42)
nn_fy = make_nn()
t_fy =
    @elapsed train_dfl!(nn_fy, prob_lp, dataset, FenchelYoungDFL(); epochs = 80, lr = 1e-3)
reg_fy, se_fy = evaluate_regret(nn_fy, prob_lp, X_test_std, eval_scenarios, oracle_costs)
println(
    "Fenchel-Young | Time: $(round(t_fy, digits=2))s | Test Regret: $(round(reg_fy, digits=3))% (±$(round(se_fy, digits=3))%)",
)

# --- B. Quadratic Smoothed DFL with Homotopy (NeurIPS Paper) ---
println("
=== 2. Quadratic Smoothed DFL + Homotopy ===")
prob_qp, ρ_param = build_shipment_problem(smoothed = true)
Random.seed!(42)
nn_qp = make_nn()
t_qp = @elapsed train_dfl!(
    nn_qp,
    prob_qp,
    dataset,
    SmoothedDFL(:quadratic; schedule = [1.0, 0.1, 0.01]);
    epochs = 80,
    lr = 1e-3,
    reg_param = ρ_param,
)
reg_qp, se_qp = evaluate_regret(nn_qp, prob_lp, X_test_std, eval_scenarios, oracle_costs)
println(
    "Smoothed QP   | Time: $(round(t_qp, digits=2))s | Test Regret: $(round(reg_qp, digits=3))% (±$(round(se_qp, digits=3))%)",
)
