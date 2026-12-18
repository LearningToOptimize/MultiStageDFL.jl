# ==============================================================================
# Example 4: Resource Allocation Benchmark (Appendix C.2.1, Page 19-20)
# ==============================================================================
using MultiStageDFL
using JuMP, HiGHS, Clarabel, DiffOpt, Flux
using Random, Statistics, LinearAlgebra

Random.seed!(1)

const n_res = 20
const n_cls = 30
const N_train = 100
const N_test = 30

const c_res = 1.0 .+ 2.0 .* rand(n_res)
const p_unmet = 10.0 .+ 15.0 .* rand(n_cls)
const γ_yield = 0.8 .+ 0.4 .* rand(n_res)
const a_serv = 0.5 .+ 1.0 .* rand(n_res, n_cls)

const L_corr = [1.0 0.0 0.0; 0.5 0.866 0.0; 0.3 0.4 0.866]
const α_d = 20.0 .+ 5.0 .* randn(n_cls)
const β_d = 2.0 .+ 4.0 .* rand(n_cls, 3)

sample_ra_contexts(n_samples) = abs.(L_corr * randn(3, n_samples))

function sample_ra_demands(X)
    n_samples = size(X, 2)
    D = zeros(n_cls, n_samples)
    for s = 1:n_samples, j = 1:n_cls
        D[j, s] = max(1e-6, α_d[j] + dot(β_d[j, :], X[:, s] .^ 2) + 5.0 * randn())
    end
    return D
end

X_train = sample_ra_contexts(N_train)
D_train = sample_ra_demands(X_train)
X_test = sample_ra_contexts(N_test)

μ_X = mean(X_train, dims = 2)
σ_X = std(X_train, dims = 2)
X_train_std = Float32.((X_train .- μ_X) ./ σ_X)
X_test_std = Float32.((X_test .- μ_X) ./ σ_X)

function build_resource_allocation_problem(; smoothed::Bool = false)
    plan_m =
        smoothed ? DiffOpt.conic_diff_model(HiGHS.Optimizer) :
        DiffOpt.diff_model(HiGHS.Optimizer)
    set_silent(plan_m)

    @variable(plan_m, z_plan[1:n_res] >= 0)
    @variable(plan_m, v_plan[1:n_res, 1:n_cls] >= 0)
    @variable(plan_m, u_plan[1:n_cls] >= 0)
    @variable(plan_m, d_hat[1:n_cls] in Parameter(20.0))
    ρ = Ref(1.0)

    @constraint(
        plan_m,
        [i = 1:n_res],
        sum(v_plan[i, j] for j = 1:n_cls) <= γ_yield[i] * z_plan[i]
    )
    @constraint(
        plan_m,
        dem_con[j=1:n_cls],
        u_plan[j] + sum(a_serv[i, j] * v_plan[i, j] for i = 1:n_res) >= d_hat[j]
    )

    base_obj = dot(c_res, z_plan) + dot(p_unmet, u_plan)
    reg_term =
        smoothed ? ρ[] * (sum(z_plan .^ 2) + sum(v_plan .^ 2) + sum(u_plan .^ 2)) : 0.0
    @objective(plan_m, Min, base_obj + reg_term)

    assess_m = Model(HiGHS.Optimizer)
    set_silent(assess_m)
    @variable(assess_m, z_assess[1:n_res] in Parameter(0.0))
    @variable(assess_m, d_real[1:n_cls] in Parameter(20.0))
    @variable(assess_m, v_a[1:n_res, 1:n_cls] >= 0)
    @variable(assess_m, u_a[1:n_cls] >= 0)
    @constraint(
        assess_m,
        [i = 1:n_res],
        sum(v_a[i, j] for j = 1:n_cls) <= γ_yield[i] * z_assess[i]
    )
    @constraint(
        assess_m,
        [j = 1:n_cls],
        u_a[j] + sum(a_serv[i, j] * v_a[i, j] for i = 1:n_res) >= d_real[j]
    )
    @objective(assess_m, Min, dot(p_unmet, u_a))

    return TwoStageDFLProblem(
        plan_model = plan_m,
        z_plan = z_plan,
        y_plan = vcat(vec(v_plan), u_plan),
        θ_plan = d_hat,
        h_plan_cons = dem_con,
        assess_model = assess_m,
        z_assess = z_assess,
        ξ_assess = d_real,
        first_stage_cost = c_res,
    ),
    ρ
end

prob_ra, _ = build_resource_allocation_problem(smoothed = false)
dataset_ra = build_labeled_dataset(prob_ra, X_train_std, D_train; k = 5)

nn_ra = Chain(
    Dense(3 => 128, gelu),
    Dense(128 => 128, gelu),
    Dense(128 => 128, gelu),
    Dense(128 => n_cls),
    softplus,
)

t_ra = @elapsed train_dfl!(
    nn_ra,
    prob_ra,
    dataset_ra,
    FenchelYoungDFL();
    epochs = 80,
    lr = 1e-3,
)
println("Trained Resource Allocation (n_2 = 680) in $(round(t_ra, digits=2))s!")

test_costs = [
    solve_assess!(
        prob_ra,
        predict_policy(nn_ra, prob_ra, X_test_std[:, i]),
        sample_ra_demands(X_test[:, i:i])[:, 1],
    ) for i = 1:N_test
]
println("Resource Allocation Mean Test Cost: $(round(mean(test_costs), digits=3))")
