using MultiStageDFL, LearningToOptimize, JuMP, HiGHS, Flux, Test

@testset "LearningToOptimize parameter iterator" begin
    plan = Model(HiGHS.Optimizer)
    @variable(plan, z >= 0)
    @variable(plan, y >= 0)
    @variable(plan, h in Parameter(0.0))
    @constraint(plan, z + y >= h)
    @objective(plan, Min, z + 3y)
    assessment = Model(HiGHS.Optimizer)
    @variable(assessment, s in Parameter(0.0))
    @variable(assessment, d in Parameter(0.0))
    problem = TwoStageDFLProblem(
        plan_model=plan,
        z_plan=[z],
        y_plan=[y],
        θ_plan=[h],
        assess_model=assessment,
        z_assess=[s],
        ξ_assess=[d],
        first_stage_cost=[1.0],
    )
    iterator = LearningToOptimize.ProblemIterator(problem, [1.0 2.0])
    @test iterator.model === plan
    @test iterator.pairs[h] == [1.0, 2.0]
    @test_throws DimensionMismatch LearningToOptimize.ProblemIterator(problem, zeros(2, 1))

    scenarios = Float32[3 3 3]
    X = ones(Float32, 1, 3)
    iter = LearningToOptimize.ProblemIterator(problem, scenarios)
    chronological = LearningToOptimize.ProblemIterator(problem, Float32[3 1 2])
    windows = collect(rolling_windows(chronological, 1; context=[h], rhs=[h], columns=[2, 3, 1]))
    @test last(windows).history[end].context == [2]
    @test last(windows).future[1].rhs == [3]
    nn = Flux.Dense(zeros(Float32, 1, 1), Float32[2])
    direct = deepcopy(nn)
    method = ResidualSupportDFL(problem)
    train_dfl!(direct, problem, X, scenarios, method; epochs=1, batch_size=3, verbose=false)
    train_dfl!(nn, problem, X, iter, method; epochs=1, batch_size=3, verbose=false)
    @test nn(X) ≈ direct(X)
    @test all(nn(X) .> 2)
    @test_throws DimensionMismatch train_dfl!(nn, problem, X[:, 1:1], iter, method)
end
