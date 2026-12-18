using MultiStageDFL, LearningToOptimize, JuMP, HiGHS, Test

@testset "LearningToOptimize parameter iterator" begin
    plan=Model(HiGHS.Optimizer)
    @variable(plan, z>=0);
    @variable(plan, y>=0);
    @variable(plan, h in Parameter(0.0))
    assessment=Model(HiGHS.Optimizer)
    @variable(assessment, s in Parameter(0.0));
    @variable(assessment, d in Parameter(0.0))
    problem=TwoStageDFLProblem(
        plan_model = plan,
        z_plan = [z],
        y_plan = [y],
        θ_plan = [h],
        assess_model = assessment,
        z_assess = [s],
        ξ_assess = [d],
        first_stage_cost = [1.0],
    )
    iterator=LearningToOptimize.ProblemIterator(problem, [1.0 2.0])
    @test iterator.model===plan
    @test iterator.pairs[h]==[1.0, 2.0]
    @test_throws DimensionMismatch LearningToOptimize.ProblemIterator(problem, zeros(2, 1))
end
