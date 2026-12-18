using Test
include(joinpath(@__DIR__, "..", "examples", "rolling_inventory", "benchmark.jl"))

@testset "DecisionRules rolling inventory comparison" begin
    first_record = sample_record(Xoshiro(19), 12)
    @test first_record == sample_record(Xoshiro(19), 12)
    @test reference_stock([1.0, 3.0, 1.0, 2.0]) ≈ [6]
    @test reference_stock([0.0, 1.0, 1.0, 2.0]) ≈ [3]
    sim = implementation_models(3; coupled=false)
    first_path = first_record[1:3]
    changed = [
        first_path[1:2];
        [(; context=1 - first_path[3].context, demand=7 - first_path[3].demand)]
    ]
    function trace(path)
        decisions = Float64[]
        rule = function (x)
            s = reference_stock(x)
            push!(decisions, only(s))
            return s
        end
        return rollout(sim, rule, path), decisions
    end
    cost, actions = trace(first_path)
    @test cost >= 0
    @test actions[1:2] == last(trace(changed))[1:2]

    workspace = support(3)
    net = x -> [1.4 + x[1], 2.8 - x[1]]
    for w in rolling_windows(first_record, 2)
        sample = window_data(w)
        actual = rollout(sim, x -> planned_stock(net, workspace, x), sample.stages)
        upper = cascade_loss(workspace, sample.blocks, revisions(net, sample.stages))
        @test actual <= upper + 1e-8
    end

    coupled = implementation_models(3; coupled=true)
    stages = [(; context=1.0, demand=d) for d in (3.0, 1.0, 3.0)]
    path = bind_stages(coupled.parameters, stages)
    function target_cost(u)
        return DecisionRules.simulate_multistage(
            first(coupled.models),
            coupled.inputs,
            coupled.outputs,
            path,
            [[INITIAL], u[1:1], u[2:2], [0.0]],
        )
    end
    u = [2.4, 1.1]
    target_rule(x) = [x[3] == 0 ? 0.0 : u[3 - Int(x[3])]]
    @test target_cost(u) ≈ rollout(sim, target_rule, stages)
    @test only(Flux.gradient(target_cost, u)) ≈ [1.2, -3.8]

    results = benchmark(; origins=4, epochs=1, records=2, test_length=4)
    draws = Int[]
    function historical_record(rng, n)
        push!(draws, n)
        return first_record[(1:n) .+ (length(draws) - 1) * 3]
    end
    empirical = benchmark(;
        H=1, origins=2, epochs=1, records=2, test_length=3, draw_record=historical_record
    )
    @test draws == [3, 3, 3]
    @test keys(empirical) == (:FY, :cascade, :TSDDR)
    @test keys(results) == (:FY, :cascade, :TSDDR, :reference)
    @test all(r -> all(isfinite, r.finite) && all(isfinite, r.long), results)
end
