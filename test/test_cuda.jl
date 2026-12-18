using Test, CUDA, CuMadNLP
include("fixtures.jl")
include("test_device.jl")

@testset "CUDA planning and Flux training" begin
    @test CUDA.functional()
    CUDA.allowscalar(false)
    test_device_training(CuArray, Float64, 1e-5)
end
