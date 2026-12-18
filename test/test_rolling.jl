@testset "Rolling histories and cascade duals" begin
    w = collect(rolling_windows(1:6, 2))
    @test length(w) == 4
    @test last(w).history == 1:4
    @test last(w).future == 5:6
    @test first(w).future[2] == w[2].future[1]
    @test_throws ArgumentError rolling_windows(1:2, 2)
    @test_throws ArgumentError rolling_windows(1:2, 0)

    # Root free order with unit purchase cost. Stage 2 may buy, spill, or
    # carry inventory. At stage 3 emergency purchases cost four per unit.
    W = [zeros(1, 1), [-1.0 1 -1], [1.0 -1]]
    links = [ones(1, 1), [1.0 0 0]]
    problem = TrajectorySupport(W, links, [[1.0], [0.2, 2.0, 0.0], [4.0, 0.0]])
    observed = [[0.0], [0.0], [3.0]]
    loss(x) = cascade_loss(problem, observed, (x[1:2], x[3:3]))
    x = [1.2, 2.3, 0.75]
    @test loss(x) ≈ 1.2 + 1.2 * 2.3 + 4 * (3 - 0.75)
    gradient = only(Flux.gradient(loss, x))
    @test gradient ≈ [1.0, 1.2, -4.0]
    @test gradient ≈ fd_gradient(loss, x)
    tie = [1.2, 2.3, 3.0]
    g = only(Flux.gradient(loss, tie))
    for probe in (x, tie .+ [0.1, -0.2, 0.3], tie .+ [-0.2, 0.3, -0.1])
        @test loss(probe) >= loss(tie) + dot(g, probe - tie) - 1e-9
    end
    expected = sum(
        mass * cascade_loss(problem, [[0.0], [h2], [h3]], ([5.0, 0.0], [3.0])) for
        (h2, h3, mass) in ((0.0, 1.0, 0.4), (0.0, 3.0, 0.1), (2.0, 1.0, 0.1), (2.0, 3.0, 0.4))
    )
    @test expected ≈ 5.6
    @test_throws DimensionMismatch cascade_loss(problem, observed, ([1.0], [3.0]))
    @test_throws DimensionMismatch TrajectorySupport(
        W, reverse(links), [[1.0], [0.2, 2.0, 0.0], [4.0, 0.0]]
    )
end
