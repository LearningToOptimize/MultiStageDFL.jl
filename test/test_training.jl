@testset "SPO+ with fixed costs and opposite decisions" begin
    prob = spo_fixture()
    f(x) = dfl_loss(SPOPlusDFL(), prob, x, [1.0, 3.0], [], [])
    @test f([1.0, 3.0]) ≈ 0
    x = [3.0, 1.0]
    @test f(x) ≈ 6
    @test only(Flux.gradient(f, x)) ≈ [2.0, -2.0]
    @test fd_gradient(f, x) ≈ [2.0, -2.0]
end

@testset "DiffOpt chain rule and optimizer updates" begin
    m = DiffOpt.quadratic_diff_model(HiGHS.Optimizer)
    set_silent(m)
    @variable(m, z >= 0)
    @variable(m, y >= 0)
    @variable(m, h in Parameter(1.0))
    @constraint(m, z == h)
    @constraint(m, y == 1)
    @objective(m, Min, z + y)
    prob = wrap_plan(m, z, [y], [h])
    for method in (ExactDiffOptDFL(), SmoothedDFL())
        f(x) = dfl_loss(method, prob, x, [0.0], [], [])
        @test f([1.0]) ≈ 3
        @test only(Flux.gradient(f, [1.0])) ≈ [3.0]
    end
    ds = SolverLabeledDataset(ones(Float32, 1, 2), zeros(1, 2), zeros(1, 2), zeros(0, 2))
    nn = Flux.Dense(ones(Float32, 1, 1), Float32[1])
    before = predict_policy(nn, prob, [1.0f0])
    train_dfl!(
        nn,
        prob,
        ds,
        SmoothedDFL(:quadratic; schedule=[0.1, 0.01]);
        epochs=2,
        batch_size=2,
        verbose=false,
    )
    @test only(predict_policy(nn, prob, [1.0f0])) < only(before)
    @test coefficient(objective_function(m), z) ≈ 1
    @test objective_function(m) isa AffExpr
    @test_throws DimensionMismatch solve_plan!(prob, [])
end

@testset "One shared decision in a contextual SAA" begin
    m = Model(HiGHS.Optimizer)
    set_silent(m)
    @variable(m, 0 <= z <= 1)
    @variable(m, y >= 0)
    @variable(m, h in Parameter(0.0))
    r = @constraint(m, z + y >= h)
    @objective(m, Min, 2z + 3y)
    prob = wrap_plan(m, z, [y], [h], [r]; c=[2.0])
    for (k, Z, L) in [(1, [0.5 1.0], [2.0 3.0]), (2, [0.5 0.5], [2.0 2.0])]
        ds = build_labeled_dataset(prob, [0.0 1.0], [0.5 2.0]; k=k)
        @test ds.Z_star ≈ Z
        @test ds.Λ_star ≈ L
    end
    @test_throws ArgumentError build_labeled_dataset(prob, [0.0 1.0], [0.5 2.0]; k=0)
end

@testset "Canonical coordinates and joint parameter maps" begin
    m = Model(() -> POI.Optimizer(HiGHS.Optimizer))
    set_silent(m)
    @variable(m, z >= 1)
    @variable(m, y >= 0)
    @variable(m, p[1:2] in Parameter(0.0))
    r = @constraint(m, z + y == 4 - 2p[2])
    @objective(m, Min, 7 + z + (1 + p[1]) * y)
    prob = wrap_plan(m, z, [y], p, [r])
    mats = extract_standard_form(prob; target=:hq)
    method = BatchedBarrierDFL(target=:hq)
    X = [0.0 0.0; 1.0 0.5]
    μ = 0.25
    u, v, obj = solve_batched_barrier(mats, X, μ, :hq, method.backend)
    @test vec(u) ≈ [0.5, 1.0] atol = 2e-4
    @test vec(v) ≈ [0.5, 1.0] atol = 2e-4
    @test obj ≈ [9 - 2μ * log(0.5), 10.0] atol = 1e-6
    loss(x) = MultiStageDFL.batched_barrier_loss(method, prob, mats, x, zeros(1, 2), μ)
    @test loss(X) ≈ 5.25 atol = 5e-5
    # At equal costs z-lower=y=a, dz/dq=a²/(2μ), dz/dθ_rhs=-1.
    g = only(Flux.gradient(loss, X))
    @test g ≈ [0.75 3.0; -1.5 -1.5] atol = 5e-4
    @test_throws ArgumentError extract_standard_form(prob; target=:h)
    @test_throws DimensionMismatch solve_batched_barrier(mats, zeros(1, 2), μ, :hq, method.backend)
    @objective(m, Min, z)
    @test extract_standard_form(prob).c[1] == 1
    delete_lower_bound(z)
    @test_throws ArgumentError extract_standard_form(prob)
end

@testset "Trajectory support gradient and training" begin
    prob = trajectory_fixture()
    x = [0.3, 0.5]
    f(v) = multistage_fy_loss(prob, v, [1.0, 1.0])
    @test only(Flux.gradient(f, x)) ≈ [2.0, 1.0]
    @test fd_gradient(f, x) ≈ [2.0, 1.0]
    ds = build_multistage_dataset(prob, ones(1, 2), ones(1, 2, 2))
    @test ds.Λ_star[:, :, 1] ≈ [3.0 2.0]
    train_ds = MultiStageDataset(ones(Float32, 1, 2), ds.Ξ_traj, ones(1, 2, 2))
    nn = Dense(ones(Float32, 2, 1), ones(Float32, 2))
    before = f(nn([1.0f0]))
    train_multistage_dfl!(nn, prob, train_ds; epochs=1, verbose=false)
    @test f(nn([1.0f0])) < before
end

@testset "Independent batch assessment and relative regret" begin
    plan = Model(HiGHS.Optimizer)
    set_silent(plan)
    @variable(plan, z >= 0)
    @variable(plan, y >= 0)
    @variable(plan, h in Parameter(0.0))
    @constraint(plan, z == h)
    @objective(plan, Min, z + y)
    prob = wrap_plan(plan, z, [y], [h])
    # Cost 3z, forecasts 1 and 2, oracle values 2 and 4 in each batch.
    oracle = [2.0 4.0; 2.0 4.0]
    inputs = [1.0 2.0]
    scenarios = zeros(1, 3, 2, 2)
    @test evaluate_regret(identity, prob, inputs, scenarios, oracle) == (50.0, 0.0)
    @test_throws DomainError evaluate_regret(identity, prob, inputs, scenarios, zero(oracle))
    @test_throws DimensionMismatch solve_assess!(prob, Float64[], [1.0])
    @test_throws ErrorException solve_plan!(prob, [-1.0])
end

@testset "Terminal regularization and matched quadratic assessment" begin
    plan = DiffOpt.quadratic_diff_model(HiGHS.Optimizer)
    set_silent(plan)
    @variable(plan, z >= 0)
    @variable(plan, y >= 0)
    @variable(plan, h in Parameter(1.0))
    @constraint(plan, z + y == h)
    @objective(plan, Min, z + y)
    am = Model(() -> POI.Optimizer(Clarabel.Optimizer))
    set_silent(am)
    @variable(am, s in Parameter(1.0))
    @variable(am, d in Parameter(4.0))
    @variable(am, r in Parameter(0.0))
    @variable(am, v >= 0)
    @variable(am, t)
    @constraint(am, s + v == d)
    @constraint(am, [t / 2, 1.0, s, v] in RotatedSecondOrderCone())
    @objective(am, Min, v + r * t)
    p = TwoStageDFLProblem(;
        plan_model=plan,
        z_plan=[z],
        y_plan=[y],
        θ_plan=[h],
        assess_model=am,
        z_assess=[s],
        ξ_assess=[d],
        first_stage_cost=[1.0],
    )
    method = SmoothedDFL(:quadratic; schedule=[0.25])
    @test predict_policy(identity, p, [2.0]; method) ≈ [1] atol = 1e-5
    @test objective_function(plan) isa AffExpr
    @test evaluate_regret(identity, p, [2.0;;], fill(4.0, 1, 1, 1, 1), [4.0;;]; method)[1] ≈ 0 atol =
        1e-5
    nn = Flux.Dense(zeros(Float32, 1, 1), Float32[2])
    X = ones(Float32, 1, 1)
    ds = SolverLabeledDataset(X, fill(4.0f0, 1, 1), X, X)
    train_dfl!(
        nn, p, ds, method; epochs=2, finetune_epochs=1, assessment_reg_param=r, verbose=false
    )
    @test parameter_value(r) == 0
    @test only(nn(X)) > 2
    @test_throws ArgumentError train_dfl!(
        nn, p, ds, method; epochs=1, finetune_epochs=1, verbose=false
    )
end

@testset "Full synthetic blocks and independent physical coordinates" begin
    m = Model(() -> POI.Optimizer(HiGHS.Optimizer))
    @variable(m, z >= 0)
    @variable(m, y[1:2] >= 0)
    @variable(m, h in Parameter(2.0))
    @constraint(m, z + y[1] == 2h + 1)
    @constraint(m, y[2] == 3)
    @objective(m, Min, z + y[1] + 2y[2])
    p = wrap_plan(m, z, y, [h])
    physical = extract_standard_form(p)
    full = extract_standard_form(p; full_forecast=true)
    @test MultiStageDFL._forecast_maps(full, :h, 2)[3] == [1 0; 0 1]
    @test_throws DimensionMismatch MultiStageDFL._forecast_maps(physical, :h, 2)
    # One physical parameter changes the first row; the synthetic network
    # supplies both rows. Realized recourse uses h=1+2ξ in its first row.
    matched = BatchedBarrierDFL(; assessment=:matched, schedule=[0.25])
    X = ones(Float32, 1, 2)
    observations = fill(2.0f0, 1, 2)
    nn = Flux.Dense(zeros(Float32, 2, 1), Float32[2, 3])
    train_dfl!(nn, p, X, observations, matched; mats=full, epochs=1, batch_size=2, verbose=false)
    @test all(nn(X)[1, :] .> 2)
    @test_throws ArgumentError extract_standard_form(p; target=:q, full_forecast=true)
    costs = extract_standard_form(p; target=:q, full_forecast=true, reference=[4.0])
    @test costs.h_base == [9, 3]
    @test MultiStageDFL._forecast_maps(costs, :q, 2)[4] == [1 0; 0 1]
    @test_throws DimensionMismatch extract_standard_form(
        p; target=:q, full_forecast=true, reference=[1.0, 2.0]
    )
end
