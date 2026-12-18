using Flux, Test

@testset "Residual support in forecast coordinates" begin
    p = residual_fixture()
    m = ResidualSupportDFL(p)
    u = [2.0 4.0]
    ξ = [3.0 1.0]
    @test dfl_loss(m, p, u[:, 1], ξ[:, 1]) ≈ 15
    # At zero error every supporting dual is valid. The subgradient inequality
    # checks the selection without imposing a solver-specific tie break.
    val, back = Flux.withgradient(f -> residual_support_loss(m, f, u), u)
    @test val ≈ 11
    for v in ([0.5 4.25], [2.5 1.5])
        @test residual_support_loss(m, v, u) >= val + sum(only(back) .* (v - u)) - 1e-9
    end
    @test_throws DimensionMismatch residual_support_loss(m, u, ξ[:, 1:1])
    @test_throws ArgumentError ResidualSupportDFL(spo_fixture())

    plan = Model(HiGHS.Optimizer)
    @variable(plan, z >= 0)
    @variable(plan, y >= 0)
    @variable(plan, h in Parameter(1.0))
    @constraint(plan, z == 1)
    row = @constraint(plan, z + y == h)
    @objective(plan, Min, z + 2y)
    p = wrap_plan(plan, z, [y], [h], [row])
    m = ResidualSupportDFL(p)
    @test residual_support_loss(m, [2.0;;], [3.0;;]) ≈ 5
    # Both scenarios have feasible plans, but Wv=-1 has no v>=0.
    @test_throws ErrorException residual_support_loss(m, [3.0;;], [2.0;;])
end

@testset "Conditional cost bound and calibration" begin
    model = Model(HiGHS.Optimizer)
    set_silent(model)
    @variable(model, 0 <= z <= 2)
    @variable(model, short >= 0)
    @variable(model, spill >= 0)
    @variable(model, h in Parameter(0.0))
    row = @constraint(model, z + short - spill == h)
    @objective(model, Min, z + 3short + spill)
    problem = wrap_plan(model, z, [short, spill], [h], [row])
    method = ResidualSupportDFL(problem)
    demands = [1.0 1.0 3.0 3.0 3.0]
    # The feasible expected cost decreases until the capacity limit z*=2.
    cost(z, h) = z + 3max(h - z, 0) + max(z - h, 0)
    optimum = sum(cost.(2.0, demands)) / length(demands)
    for u in (0.0, 1.0, 1.5, 2.0, 3.0)
        decision = only(first(solve_plan!(problem, [u])))
        actual = cost.(decision, demands)
        bound = residual_support_loss(method, fill(u, size(demands)), demands)
        @test optimum - 1e-9 <= sum(actual) / length(demands) <= bound + 1e-9
        if u == 2
            @test bound ≈ optimum
        elseif u == 3
            @test bound > optimum + 0.5
        end
    end
end
