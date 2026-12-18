using Test, Metal, MtlMadNLP
include("fixtures.jl")
include("test_device.jl")

@testset "Metal planning and Flux training" begin
    @test Metal.functional()
    @test Metal.storagemode(MtlArray(Float32[0])) == Metal.PrivateStorage
    Metal.allowscalar(false)
    test_device_training(MtlArray, Float32, 2.0f-3)
end
