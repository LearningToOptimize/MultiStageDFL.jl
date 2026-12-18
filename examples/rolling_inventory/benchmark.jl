include("model.jl")

function fit_forecasts!(net, loss, samples, schedule, rate)
    opt = Flux.setup(Flux.Adam(rate), net)
    for i in schedule
        grad = Flux.gradient(m -> loss(m, samples[i], i), net)
        Flux.update!(opt, net, grad[1])
    end
end

function fit_targets!(net, implementation, samples, schedule, rate)
    input = [bind_stages(implementation.parameters, w.stages) for w in samples]
    draws = Iterators.Stateful(schedule)
    return DecisionRules.train_multistage(
        net,
        [INITIAL],
        first(implementation.models),
        implementation.inputs,
        implementation.outputs,
        () -> input[popfirst!(draws)];
        num_batches=length(schedule),
        num_train_per_batch=1,
        optimizer=Flux.Adam(rate),
        record=(args...) -> false,
        gradient_fallback=DecisionRules.ErrorGradientFallback(),
    )
end

function benchmark(;
    H=2,
    origins=40,
    epochs=5,
    records=12,
    test_length=12,
    seed=41,
    draw_record=sample_record,
    reference_rule=draw_record === sample_record ? reference_stock : nothing,
)
    H > 0 && origins > 0 && epochs > 0 && records > 1 && test_length > H || throw(
        ArgumentError(
            "need positive training dimensions, multiple test records and test_length > H"
        ),
    )
    rng = Xoshiro(seed)
    train = draw_record(rng, origins + H)
    length(train) == origins + H || throw(DimensionMismatch("training record length"))
    samples = window_data.(collect(rolling_windows(train, H)))
    test = [draw_record(rng, test_length) for _ in 1:records]
    all(path -> length(path) == test_length, test) || throw(DimensionMismatch("test record length"))
    schedule = reduce(vcat, [randperm(rng, origins) for _ in 1:epochs])
    workspace = support(H + 1)
    Random.seed!(seed)
    forecast = Chain(Dense(2 => 12, tanh), Dense(12 => H), x -> 3.0f0 .* Flux.softplus.(x))
    fy, cascade = deepcopy(forecast), deepcopy(forecast)
    tsddr = StockPolicy(
        Chain(Dense(4 => 12, tanh), Dense(12 => 1), x -> 3.0f0 .* Flux.softplus.(x))
    )
    # One pathwise dual label per origin, conditioned on the same incoming stock.
    label_time = @elapsed labels = [
        trajectory_plan!(workspace, 1, vcat(w.blocks...)).dual[3:end] for w in samples
    ]
    function fy_loss(m, w, i)
        f = canonical(m(features(first(w.stages))))
        return trajectory_value(workspace, 1, vcat(first(w.blocks), f)) - dot(labels[i], f)
    end
    residual(m, w, i) = cascade_loss(workspace, w.blocks, revisions(m, w.stages))
    rate = 0.01f0
    fy_time = @elapsed fit_forecasts!(fy, fy_loss, samples, schedule, rate)
    cascade_time = @elapsed fit_forecasts!(cascade, residual, samples, schedule, rate)
    implementation = implementation_models(H + 1; coupled=true)
    ts_time = @elapsed fit_targets!(tsddr, implementation, samples, schedule, rate)
    rules = (
        FY=x -> planned_stock(fy, workspace, x),
        cascade=x -> planned_stock(cascade, workspace, x),
        TSDDR=tsddr,
    )
    println("Training LP solves and elapsed seconds (including compilation)")
    for (name, count, elapsed) in zip(
        keys(rules),
        (origins + length(schedule), (H + 1) * length(schedule), length(schedule)),
        (label_time + fy_time, cascade_time, ts_time),
    )
        println(name, "  ", count, "  ", round(elapsed; digits=2))
    end

    # Paired differences are averaged within independent records before computing uncertainty.
    sim = implementation_models(H + 1; coupled=false)
    long_sim = implementation_models(test_length; coupled=false)
    println("Policy  finite-window cost  paired excess vs tree (SE)  rolling cost per stage")
    if !isnothing(reference_rule)
        rules = merge(rules, (; reference=reference_rule))
    end
    results = map(rules) do rule
        finite = [
            mean(rollout(sim, rule, [last(w.history); w.future]) for w in rolling_windows(path, H))
            for path in test
        ]
        long = [
            rollout(
                long_sim, rule, path; remaining=[min(H, test_length - j) for j in eachindex(path)]
            ) / test_length for path in test
        ]
        return (; finite, long)
    end
    for name in keys(rules)
        r = results[name]
        if isnothing(reference_rule)
            println(
                name, "  ", round(mean(r.finite); digits=4), "  —  ", round(mean(r.long); digits=4)
            )
            continue
        end
        delta = r.finite .- results.reference.finite
        println(
            name,
            "  ",
            round(mean(r.finite); digits=4),
            "  ",
            round(mean(delta); digits=4),
            " (",
            round(std(delta) / sqrt(records); digits=4),
            ")  ",
            round(mean(r.long); digits=4),
        )
    end
    return results
end

if abspath(PROGRAM_FILE) == @__FILE__
    smoke = get(ENV, "DFL_SMOKE_TEST", "false") == "true"
    results = smoke ? benchmark(; origins=4, epochs=1, records=2, test_length=4) : benchmark()
    @assert all(r -> all(isfinite, r.finite) && all(isfinite, r.long), results)
end
