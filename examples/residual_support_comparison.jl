# Run with julia --project=. examples/residual_support_comparison.jl
using MultiStageDFL, Flux, JuMP, HiGHS, Random, Statistics, Printf

function inventory_problem()
    plan = Model(HiGHS.Optimizer)
    set_silent(plan)
    @variable(plan, z >= 0)
    @variable(plan, y >= 0)
    @variable(plan, u in Parameter(1.0))
    demand = @constraint(plan, z + y >= u)
    @objective(plan, Min, z + 3y)
    assessment = Model(HiGHS.Optimizer)
    set_silent(assessment)
    @variable(assessment, fixed_z in Parameter(0.0))
    @variable(assessment, h in Parameter(1.0))
    @variable(assessment, v >= 0)
    @constraint(assessment, fixed_z + v >= h)
    @objective(assessment, Min, 3v)
    return TwoStageDFLProblem(;
        plan_model=plan,
        z_plan=[z],
        y_plan=[y],
        θ_plan=[u],
        h_plan_cons=[demand],
        assess_model=assessment,
        z_assess=[fixed_z],
        ξ_assess=[h],
        first_stage_cost=[1.0],
    )
end

function compare_inventory(epochs)
    prob = inventory_problem()
    # At each context the five observations reproduce the conditional distribution.
    contexts = Float32.(0:0.25:1)
    X = reshape(repeat(contexts; inner=5), 1, :)
    Ξ = X .+ reshape(repeat(Float32[1, 1, 3, 3, 3], length(contexts)), 1, :)
    heldout = Float32.(0.125:0.25:0.875)
    initial = Flux.Dense(zeros(Float32, 1, 1), Float32[2])
    function fit(kind, steps)
        nn = deepcopy(initial)
        Random.seed!(123)
        setup_time = @elapsed begin
            method = kind === :FY ? FenchelYoungDFL() : ResidualSupportDFL(prob)
            data = kind === :FY ? (build_labeled_dataset(prob, X, Ξ; k=5),) : (X, Ξ)
        end
        train_time = @elapsed train_dfl!(
            nn, prob, data..., method; epochs=steps, lr=0.03, batch_size=5, verbose=false
        )
        # For z between the two demands the expected-cost slope is 1-3*0.6.
        # Above the upper demand the slope is 1. The conditional oracle orders x+3.
        regret = mean(heldout) do x
            z = predict_policy(nn, prob, [x])
            realized = 0.4 * solve_assess!(prob, z, [x + 1]) + 0.6 * solve_assess!(prob, z, [x + 3])
            return realized - (x + 3)
        end
        @assert isfinite(regret) && regret >= -1e-6
        return (; regret, setup_time, train_time)
    end
    println("Method     Held-out mean regret   Setup (s)   Train (s)   Total (s)")
    for kind in (:FY, :Residual)
        fit(kind, 1) # Warm up compilation, then reset the network and batch order.
        r = fit(kind, epochs)
        @printf(
            "%-9s  %17.5f  %10.3f  %10.3f  %10.3f\n",
            kind,
            r.regret,
            r.setup_time,
            r.train_time,
            r.setup_time + r.train_time
        )
    end
end

compare_inventory(get(ENV, "DFL_SMOKE_TEST", "false") == "true" ? 2 : 35)
