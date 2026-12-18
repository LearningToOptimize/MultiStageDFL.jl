# Run in an environment with the package, CUDA, MadNLPGPU, ExaModels and MadNLP.
using Test, MultiStageDFL, CUDA, MadNLPGPU, ExaModels, MadNLP
using Flux, HiGHS, JuMP, KernelAbstractions

@testset "CUDA barrier solve and device pullback" begin
    @test CUDA.functional()
    plan = Model(HiGHS.Optimizer)
    @variable(plan, z >= 0)
    @variable(plan, y >= 0)
    @variable(plan, h in Parameter(0.0))
    row = @constraint(plan, z + y == h)
    @objective(plan, Min, z + y)
    assess = Model(HiGHS.Optimizer)
    set_silent(assess)
    @variable(assess, s in Parameter(0.0))
    @variable(assess, d in Parameter(0.0))
    @variable(assess, v >= 0)
    @constraint(assess, v >= 2s)
    @objective(assess, Min, v)
    prob = TwoStageDFLProblem(;
        plan_model = plan,
        z_plan = [z],
        y_plan = [y],
        θ_plan = [h],
        h_plan_cons = [row],
        assess_model = assess,
        z_assess = [s],
        ξ_assess = [d],
        first_stage_cost = [1.0],
    )
    X = CuArray([2.0 4.0])
    method = BatchedBarrierDFL(; backend = KernelAbstractions.get_backend(X))
    loss(x) =
        MultiStageDFL.batched_barrier_loss(method, prob, nothing, x, zeros(1, 2), 0.25)
    @test loss(X) ≈ 4.5 atol=1e-5
    grad = only(Flux.gradient(loss, X))
    @test grad isa CuArray
    @test Array(grad) ≈ [0.75 0.75] atol=1e-5
end
