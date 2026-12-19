using DecisionRules: DecisionRules
using MultiStageDFL, JuMP, HiGHS, Flux, Random, Statistics
using MultiStageDFL: cascade_loss
using LinearAlgebra: dot

# Stock, leftover inventory kept, regular order, emergency purchase, disposal.
const W = [0.0 -1 0 1 -1; 1 -1 -1 0 0]
const LINK = [1.0 0 0 0 0; 0 0 0 0 0]
const COST = [0.2, 0, 1, 4, 0]
const INITIAL = 2.0

function quiet_model()
    model = Model(HiGHS.Optimizer)
    set_silent(model)
    return model
end

# Persistent observed context drives a conditional demand burst.
hot_probability(hot) = hot == 1 ? 0.8 : 0.2
burst_probability(hot) = hot == 1 ? 0.65 : 0.15
demand(hot, burst) = 1.0 + 2hot + 3burst

function sample_record(rng, n)
    tags = Model()
    @variable(tags, context)
    @variable(tags, units)
    raw = DecisionRules.sample(n) do t, past
        p = t == 1 ? 0.5 : hot_probability(past[end][1][2])
        hot = Float64(rand(rng) < p)
        burst = rand(rng) < burst_probability(hot)
        return [(context, hot), (units, demand(hot, burst))]
    end
    return [(; context=stage[1][2], demand=stage[2][2]) for stage in raw]
end

support(K) = TrajectorySupport(fill(W, K), fill(LINK, K - 1), fill(COST, K))
features(obs) = Float32[obs.context, obs.demand / 6]
rhs(d) = [d, zero(d)]
canonical(ds) = vec(vcat(permutedims(ds), permutedims(zero(ds))))

function window_data(window)
    stages = [last(window.history); window.future]
    blocks = [rhs(o.demand - (j == 1 ? INITIAL : 0.0)) for (j, o) in enumerate(stages)]
    return (; stages, blocks)
end

function revisions(net, stages)
    K = length(stages)
    return [canonical(net(features(stages[j]))[1:(K - j)]) for j in 1:(K - 1)]
end

# Shared physical model for the stage simulator, the coupled TS-DDR solve and
# the exact scenario-tree reference. A hard outgoing target is always feasible.
function inventory_stage!(model, incoming, units)
    z = @variable(model, [1:5], lower_bound=0)
    @constraint(model, incoming + z[4] - z[5] - z[2] == units)
    @constraint(model, z[1] == z[2] + z[3])
    return z[1], dot(COST, z)
end

function implementation_models(K; coupled)
    models = coupled ? fill(quiet_model(), K) : [quiet_model() for _ in 1:K]
    inputs = Vector{Any}[]
    outputs = Vector{Tuple{Any,VariableRef}}[]
    parameters = Vector{VariableRef}[]
    total = AffExpr(0.0)
    for (j, m) in enumerate(models)
        incoming = coupled && j > 1 ? outputs[end][1][2] : @variable(m, set=Parameter(0.0))
        hot, units, remaining = [@variable(m, set=Parameter(0.0)) for _ in 1:3]
        target = @variable(m, set=Parameter(0.0))
        stock, cost = inventory_stage!(m, incoming, units)
        @constraint(m, stock == target)
        push!(inputs, Any[incoming])
        push!(outputs, Tuple{Any,VariableRef}[(target, stock)])
        push!(parameters, [hot, units, remaining])
        if coupled
            total += cost
        else
            @objective(m, Min, cost)
        end
    end
    if coupled
        @objective(first(models), Min, total)
    end
    return (; models, inputs, outputs, parameters)
end

function bind_stages(params, stages; remaining=[length(stages) - j for j in eachindex(stages)])
    return [
        collect(zip(params[j], (o.context, o.demand, Float64(remaining[j])))) for
        (j, o) in enumerate(stages)
    ]
end

struct StockPolicy{N}
    net::N
end
Flux.@layer StockPolicy

function (p::StockPolicy)(x)
    hot, units, remaining, incoming = x
    y = p.net(Float32.([hot, units / 6, remaining, incoming / 6]))
    return (remaining > 0) .* y
end

function planned_stock(net, workspace, x)
    hot, units, remaining, incoming = x
    H = Int(remaining)
    forecast = H == 0 ? Float32[] : canonical(net(features((; context=hot, demand=units)))[1:H])
    stage = length(workspace.widths) - H
    return trajectory_plan!(workspace, stage, vcat(rhs(units - incoming), forecast)).decision[1:1]
end

# Enumerate next context and demand conditional on the current context. Each
# history node owns one decision, shared by all its descendant scenarios.
function reference_stock(x)
    hot, units, remaining, incoming = x
    model = quiet_model()
    function node(hot, units, left, incoming)
        stock, cost = inventory_stage!(model, incoming, units)
        if left > 0
            for next_hot in (0, 1), burst in (0, 1)
                p = hot_probability(hot)
                q = burst_probability(next_hot)
                mass = (next_hot == 1 ? p : 1 - p) * (burst == 1 ? q : 1 - q)
                _, tail = node(next_hot, demand(next_hot, burst), left - 1, stock)
                cost += mass * tail
            end
        end
        return stock, cost
    end
    root_stock, expected_cost = node(hot, units, Int(remaining), incoming)
    @objective(model, Min, expected_cost)
    optimize!(model)
    assert_is_solved_and_feasible(model)
    return [value(root_stock)]
end

function rollout(sim, rule, stages; remaining=[length(stages) - j for j in eachindex(stages)])
    path = bind_stages(sim.parameters, stages; remaining)
    return DecisionRules.simulate_multistage(
        sim.models, sim.inputs, sim.outputs, [INITIAL], path, rule
    )
end
