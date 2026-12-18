using ExaModels, MadNLP, KernelAbstractions

@testset "ExaModels batched solver with rectangular recourse" begin
    @test Base.get_extension(MultiStageDFL, :MultiStageDFLExaModelsExt) !== nothing
    mats=StandardFormTwoStageMatrices(
        [0.0 1.0],
        [1.0],
        [1.0, 0.0],
        [1.0 0.0],
        [1.0;;],
        [1.0],
        [1.0],
    )
    Θ=[2.0 4.0]
    for target in (:h, :q)
        z, y, f=solve_batched_barrier(mats, Θ, 0.25, target, CPU())
        z0, y0, f0=MultiStageDFL._cpu_fallback_batched_barrier(mats, Θ, 0.25, target)
        @test z≈z0 atol=2e-4
        @test y≈y0 atol=2e-4
        @test f≈f0 atol=1e-6
    end
end

include("test_device.jl")
@testset "Batched assessment and device training on CPU" begin
    test_device_training(identity, Float64, 1e-5)
end
