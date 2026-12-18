# ==============================================================================
# Unified Table 1 Benchmark Runner for MultiStageDFL.jl
# ==============================================================================
# Run full benchmark locally:
#   julia --project=. examples/run_all_benchmarks.jl
#
# Run fast CI smoke test:
#   DFL_SMOKE_TEST=true julia --project=. examples/run_all_benchmarks.jl

using MultiStageDFL
using JuMP, HiGHS, Clarabel, DiffOpt, Flux
using Random, Statistics, LinearAlgebra, Printf

Random.seed!(1)

const SMOKE_TEST = get(ENV, "DFL_SMOKE_TEST", "false") == "true"
const N_TRAIN = SMOKE_TEST ? 6 : 100
const N_TEST = SMOKE_TEST ? 5 : 30
const N_BATCHES = SMOKE_TEST ? 2 : 5
const BATCH_SIZE = SMOKE_TEST ? 6 : 100
const EPOCHS = SMOKE_TEST ? 3 : 80

if SMOKE_TEST
    println("[CI Smoke Mode] Running with N_TRAIN=$N_TRAIN, N_TEST=$N_TEST, EPOCHS=$EPOCHS")
end

make_mlp(in_dim::Int, out_dim::Int; out_act = softplus) = Chain(
    Dense(in_dim => 128, gelu),
    Dense(128 => 128, gelu),
    Dense(128 => 128, gelu),
    Dense(128 => out_dim),
    out_act,
)

pos_map(t) = 0.5f0 .* (t .+ sqrt.(t .^ 2 .+ 4.0f0))

function standardize(X_tr, X_te)
    μ = mean(X_tr, dims = 2)
    σ = std(X_tr, dims = 2)
    return Float32.((X_tr .- μ) ./ σ), Float32.((X_te .- μ) ./ σ)
end

# ==============================================================================
# Benchmark 1: Resource Allocation (n1=20, n2=680, m2=50)
# ==============================================================================
function setup_resource_allocation()
    n_res, n_cls = SMOKE_TEST ? (3, 4) : (20, 30)
    c_res = 1.0 .+ 2.0 .* rand(n_res)
    p_unmet = 10.0 .+ 15.0 .* rand(n_cls)
    γ_yield = 0.8 .+ 0.4 .* rand(n_res)
    a_serv = 0.5 .+ 1.0 .* rand(n_res, n_cls)

    L_corr = [1.0 0.0 0.0; 0.5 0.866 0.0; 0.3 0.4 0.866]
    α_d = 20.0 .+ 5.0 .* randn(n_cls)
    β_d = 2.0 .+ 4.0 .* rand(n_cls, 3)

    sample_x(n) = abs.(L_corr * randn(3, n))
    function sample_d(X)
        n = size(X, 2)
        D = zeros(n_cls, n)
        for s = 1:n, j = 1:n_cls
            D[j, s] = max(1e-6, α_d[j] + dot(β_d[j, :], X[:, s] .^ 2) + 5.0 * randn())
        end
        return D
    end

    X_tr, X_te = sample_x(N_TRAIN), sample_x(N_TEST)
    D_tr = sample_d(X_tr)
    X_tr_s, X_te_s = standardize(X_tr, X_te)

    function build_prob(smoothed::Bool)
        pm =
            smoothed ? DiffOpt.conic_diff_model(HiGHS.Optimizer) :
            DiffOpt.diff_model(HiGHS.Optimizer)
        set_silent(pm)
        @variable(pm, z[1:n_res] >= 0)
        @variable(pm, v[1:n_res, 1:n_cls] >= 0)
        @variable(pm, u[1:n_cls] >= 0)
        @variable(pm, d_hat[1:n_cls] in Parameter(20.0))
        ρ = Ref(1.0)
        @constraint(pm, [i = 1:n_res], sum(v[i, j] for j = 1:n_cls) <= γ_yield[i] * z[i])
        @constraint(
            pm,
            dem[j=1:n_cls],
            u[j] + sum(a_serv[i, j] * v[i, j] for i = 1:n_res) - d_hat[j] >= 0.0
        )
        reg = smoothed ? ρ[] * (sum(z .^ 2) + sum(v .^ 2) + sum(u .^ 2)) : 0.0
        @objective(pm, Min, dot(c_res, z) + dot(p_unmet, u) + reg)

        am = Model(HiGHS.Optimizer)
        set_silent(am)
        @variable(am, za[1:n_res] in Parameter(0.0))
        @variable(am, dr[1:n_cls] in Parameter(20.0))
        @variable(am, va[1:n_res, 1:n_cls] >= 0)
        @variable(am, ua[1:n_cls] >= 0)
        @constraint(am, [i = 1:n_res], sum(va[i, j] for j = 1:n_cls) <= γ_yield[i] * za[i])
        @constraint(
            am,
            [j = 1:n_cls],
            ua[j] + sum(a_serv[i, j] * va[i, j] for i = 1:n_res) >= dr[j]
        )
        @objective(am, Min, dot(p_unmet, ua))

        return TwoStageDFLProblem(
            plan_model = pm,
            z_plan = z,
            y_plan = vcat(vec(v), u),
            θ_plan = d_hat,
            h_plan_cons = dem,
            assess_model = am,
            z_assess = za,
            ξ_assess = dr,
            first_stage_cost = c_res,
        ),
        ρ
    end

    eval_scen = zeros(n_cls, BATCH_SIZE, N_BATCHES, N_TEST)
    oracle_costs = zeros(N_BATCHES, N_TEST)
    om = Model(HiGHS.Optimizer)
    set_silent(om)
    @variable(om, zo[1:n_res] >= 0)
    @variable(om, vo[1:BATCH_SIZE, 1:n_res, 1:n_cls] >= 0)
    @variable(om, uo[1:BATCH_SIZE, 1:n_cls] >= 0)
    @constraint(
        om,
        [s = 1:BATCH_SIZE, i = 1:n_res],
        sum(vo[s, i, j] for j = 1:n_cls) <= γ_yield[i] * zo[i]
    )
    @constraint(
        om,
        odem[s=1:BATCH_SIZE, j=1:n_cls],
        uo[s, j] + sum(a_serv[i, j] * vo[s, i, j] for i = 1:n_res) >= 0.0
    )
    @objective(
        om,
        Min,
        dot(c_res, zo) +
        (1.0 / BATCH_SIZE) * sum(p_unmet[j] * uo[s, j] for s = 1:BATCH_SIZE, j = 1:n_cls)
    )

    check_problem = SMOKE_TEST ? first(build_prob(false)) : nothing
    for ctx = 1:N_TEST, b = 1:N_BATCHES
        Db = sample_d(repeat(X_te[:, ctx:ctx], 1, BATCH_SIZE))
        eval_scen[:, :, b, ctx] .= Db
        for s = 1:BATCH_SIZE, j = 1:n_cls
            set_normalized_rhs(odem[s, j], Db[j, s])
        end
        optimize!(om)
        oracle_costs[b, ctx] = objective_value(om)
        if SMOKE_TEST
            oracle_z = value.(zo)
            assessed = mean(solve_assess!(check_problem, oracle_z, d) for d in eachcol(Db))
            @assert isapprox(assessed, oracle_costs[b, ctx]; rtol = 1e-7)
        end
    end

    return build_prob, X_tr_s, D_tr, X_te_s, eval_scen, oracle_costs, n_cls
end

# ==============================================================================
# Benchmark 2: Shipment Planning (h) (n1=4, n2=68, m2=16)
# ==============================================================================
function setup_shipment_h()
    n_wh, n_loc = SMOKE_TEST ? (2, 3) : (4, 12)
    wh_c, loc_c = rand(n_wh, 2), rand(n_loc, 2)
    c_ship = [10.0 * norm(wh_c[i, :] - loc_c[j, :]) for i = 1:n_wh, j = 1:n_loc]
    α = 50.0 .+ 5.0 .* randn(n_loc)
    β = hcat(
        6.0 .+ 8.0 .* rand(n_loc),
        1.0 .+ 8.0 .* rand(n_loc),
        -2.0 .+ 8.0 .* rand(n_loc),
    )

    sample_x(n) = abs.(randn(3, n))
    function sample_d(X)
        n = size(X, 2)
        D = zeros(n_loc, n)
        for s = 1:n, j = 1:n_loc
            D[j, s] = max(1e-6, α[j] + dot(β[j, :], X[:, s] .^ 2) + 5.0 * randn())
        end
        return D
    end

    X_tr, X_te = sample_x(N_TRAIN), sample_x(N_TEST)
    D_tr = sample_d(X_tr)
    X_tr_s, X_te_s = standardize(X_tr, X_te)

    function build_prob(smoothed::Bool)
        pm =
            smoothed ? DiffOpt.conic_diff_model(HiGHS.Optimizer) :
            DiffOpt.diff_model(HiGHS.Optimizer)
        set_silent(pm)
        @variable(pm, z[1:n_wh] >= 0)
        @variable(pm, e[1:n_wh] >= 0)
        @variable(pm, v[1:n_wh, 1:n_loc] >= 0)
        @variable(pm, h_hat[1:n_loc] in Parameter(50.0))
        ρ = Ref(1.0)
        @constraint(pm, dem[j=1:n_loc], sum(v[i, j] for i = 1:n_wh) - h_hat[j] >= 0.0)
        @constraint(pm, [i = 1:n_wh], sum(v[i, j] for j = 1:n_loc) <= z[i] + e[i])
        base =
            5.0 * sum(z) +
            100.0 * sum(e) +
            sum(c_ship[i, j] * v[i, j] for i = 1:n_wh, j = 1:n_loc)
        reg = smoothed ? ρ[] * (sum(z .^ 2) + sum(e .^ 2) + sum(v .^ 2)) : 0.0
        @objective(pm, Min, base + reg)

        am = Model(HiGHS.Optimizer)
        set_silent(am)
        @variable(am, za[1:n_wh] in Parameter(0.0))
        @variable(am, dr[1:n_loc] in Parameter(50.0))
        @variable(am, ea[1:n_wh] >= 0)
        @variable(am, va[1:n_wh, 1:n_loc] >= 0)
        @constraint(am, [j = 1:n_loc], sum(va[i, j] for i = 1:n_wh) >= dr[j])
        @constraint(am, [i = 1:n_wh], sum(va[i, j] for j = 1:n_loc) <= za[i] + ea[i])
        @objective(
            am,
            Min,
            100.0 * sum(ea) + sum(c_ship[i, j] * va[i, j] for i = 1:n_wh, j = 1:n_loc)
        )

        return TwoStageDFLProblem(
            plan_model = pm,
            z_plan = z,
            y_plan = vcat(e, vec(v)),
            θ_plan = h_hat,
            h_plan_cons = dem,
            assess_model = am,
            z_assess = za,
            ξ_assess = dr,
            first_stage_cost = fill(5.0, n_wh),
        ),
        ρ
    end

    eval_scen = zeros(n_loc, BATCH_SIZE, N_BATCHES, N_TEST)
    oracle_costs = zeros(N_BATCHES, N_TEST)
    om = Model(HiGHS.Optimizer)
    set_silent(om)
    @variable(om, zo[1:n_wh] >= 0)
    @variable(om, eo[1:BATCH_SIZE, 1:n_wh] >= 0)
    @variable(om, vo[1:BATCH_SIZE, 1:n_wh, 1:n_loc] >= 0)
    @constraint(om, odem[s=1:BATCH_SIZE, j=1:n_loc], sum(vo[s, i, j] for i = 1:n_wh) >= 0.0)
    @constraint(
        om,
        [s = 1:BATCH_SIZE, i = 1:n_wh],
        sum(vo[s, i, j] for j = 1:n_loc) <= zo[i] + eo[s, i]
    )
    @objective(
        om,
        Min,
        5.0 * sum(zo) +
        (1.0 / BATCH_SIZE) * (
            100.0 * sum(eo) +
            sum(c_ship[i, j] * vo[s, i, j] for s = 1:BATCH_SIZE, i = 1:n_wh, j = 1:n_loc)
        )
    )

    check_problem = SMOKE_TEST ? first(build_prob(false)) : nothing
    for ctx = 1:N_TEST, b = 1:N_BATCHES
        Db = sample_d(repeat(X_te[:, ctx:ctx], 1, BATCH_SIZE))
        eval_scen[:, :, b, ctx] .= Db
        for s = 1:BATCH_SIZE, j = 1:n_loc
            set_normalized_rhs(odem[s, j], Db[j, s])
        end
        optimize!(om)
        oracle_costs[b, ctx] = objective_value(om)
        if SMOKE_TEST
            oracle_z = value.(zo)
            assessed = mean(solve_assess!(check_problem, oracle_z, d) for d in eachcol(Db))
            @assert isapprox(assessed, oracle_costs[b, ctx]; rtol = 1e-7)
        end
    end

    return build_prob, X_tr_s, D_tr, X_te_s, eval_scen, oracle_costs, n_loc
end

# ==============================================================================
# Run & Format Table 1 Comparison
# ==============================================================================
results = Dict{Tuple{String,String},String}()

for (bname, setup_fn) in
    [("Resource allocation", setup_resource_allocation), ("Shipment h", setup_shipment_h)]
    println("\n>>> Running Benchmark: $bname <<<")
    build_prob, X_tr_s, D_tr, X_te_s, eval_scen, oracle_costs, out_dim = setup_fn()

    prob_lp, _ = build_prob(false)
    ds = build_labeled_dataset(prob_lp, X_tr_s, D_tr; k = min(5, N_TRAIN))

    # 1. Fenchel-Young (Barrier-Free LP)
    Random.seed!(42)
    nn_fy = make_mlp(3, out_dim)
    t_fy = @elapsed train_dfl!(
        nn_fy,
        prob_lp,
        ds,
        FenchelYoungDFL();
        epochs = EPOCHS,
        lr = 1e-3,
        verbose = false,
    )
    reg_fy, se_fy = evaluate_regret(nn_fy, prob_lp, X_te_s, eval_scen, oracle_costs)
    results[("Fenchel-Young / h (LP)", bname)] =
        @sprintf("%.3f (%.3f) [%.1fs]", reg_fy, se_fy, t_fy)

    # 2. Smoothed QP + Homotopy
    prob_qp, ρ_p = build_prob(true)
    Random.seed!(42)
    nn_qp = make_mlp(3, out_dim)
    t_qp = @elapsed train_dfl!(
        nn_qp,
        prob_qp,
        ds,
        SmoothedDFL(:quadratic; schedule = [1.0, 0.1, 0.01]);
        epochs = EPOCHS,
        lr = 1e-3,
        reg_param = ρ_p,
        verbose = false,
    )
    reg_qp, se_qp = evaluate_regret(nn_qp, prob_lp, X_te_s, eval_scen, oracle_costs)
    results[("Quadratic / h (Homotopy)", bname)] =
        @sprintf("%.3f (%.3f) [%.1fs]", reg_qp, se_qp, t_qp)
    # 3. Batched Barrier / QP (Mini-batch = 10)
    Random.seed!(42)
    nn_bb = make_mlp(3, out_dim)
    t_bb = @elapsed train_dfl!(
        nn_bb,
        prob_lp,
        ds,
        BatchedBarrierDFL(schedule = [1.0, 0.1, 0.01], target = :h);
        epochs = EPOCHS,
        lr = 1e-3,
        batch_size = min(10, N_TRAIN),
        verbose = false,
    )
    reg_bb, se_bb = evaluate_regret(nn_bb, prob_lp, X_te_s, eval_scen, oracle_costs)
    results[("Batched Barrier / h", bname)] =
        @sprintf("%.3f (%.3f) [%.1fs]", reg_bb, se_bb, t_bb)
end
println("\n### Benchmark Summary: Test Relative Regret % (SE) [Train Time]\n")
println("| Method | Resource allocation | Shipment h |")
println("| :--- | :---: | :---: |")
for mname in ["Fenchel-Young / h (LP)", "Quadratic / h (Homotopy)", "Batched Barrier / h"]
    r_ra = get(results, (mname, "Resource allocation"), "—")
    r_sh = get(results, (mname, "Shipment h"), "—")
    println("| $mname | $r_ra | $r_sh |")
end
