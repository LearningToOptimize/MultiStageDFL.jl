using Aqua, ExplicitImports, JET

@testset "Package quality" begin
    Aqua.test_all(MultiStageDFL)
    @test check_all_qualified_accesses_via_owners(MultiStageDFL) === nothing
    for mod in
        (MultiStageDFL, Base.get_extension(MultiStageDFL, :MultiStageDFLExaModelsExt))
        @test check_no_implicit_imports(mod) === nothing
        @test check_no_stale_explicit_imports(mod) === nothing
        @test check_no_self_qualified_accesses(mod) === nothing
    end
    JET.test_package(MultiStageDFL; target_modules = (MultiStageDFL,))
end
