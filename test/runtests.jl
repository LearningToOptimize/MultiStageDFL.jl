using Test
using MultiStageDFL
using JuMP, HiGHS, Clarabel, DiffOpt, Flux
using LinearAlgebra, Random

Random.seed!(123)

function fd_gradient(f, x::Vector{Float64}; ε::Float64 = 1e-6)
    g = zeros(Float64, length(x))
    for i in eachindex(x)
        xp = copy(x); xp[i] += ε
        xm = copy(x); xm[i] -= ε
        g[i] = (f(xp) - f(xm)) / (2ε)
    end
    return g
end

@testset "MultiStageDFL.jl Gradient & KKT Verification" begin

    @testset "FenchelYoungDFL rrule vs Finite Differences" begin
        plan_m = Model(HiGHS.Optimizer)
        set_silent(plan_m)
        @variable(plan_m, z[1:2] >= 0)
        @variable(plan_m, y[1:2] >= 0)
        @variable(plan_m, h_hat[1:2] in Parameter(1.0))
        @constraint(plan_m, dem[j = 1:2], y[j] + z[j] >= h_hat[j])
        @constraint(plan_m, sum(z) <= 3.0)
        @objective(plan_m, Min, 2.0 * z[1] + 3.0 * z[2] + 10.0 * y[1] + 12.0 * y[2])

        assess_m = Model(HiGHS.Optimizer)
        set_silent(assess_m)
        @variable(assess_m, z_a[1:2] in Parameter(1.0))
        @variable(assess_m, h_r[1:2] in Parameter(1.0))
        @variable(assess_m, y_a[1:2] >= 0)
        @constraint(assess_m, [j = 1:2], y_a[j] + z_a[j] >= h_r[j])
        @objective(assess_m, Min, 10.0 * y_a[1] + 12.0 * y_a[2])

        prob = TwoStageDFLProblem(
            plan_model = plan_m, z_plan = z, y_plan = y, θ_plan = h_hat,
            h_plan_cons = dem, assess_model = assess_m, z_assess = z_a,
            ξ_assess = h_r, first_stage_cost = [2.0, 3.0],
        )

        h_test = [1.2, 2.5]
        λ_target = [4.0, 5.0]
        dummy_ξ = [1.0, 1.0]
        dummy_z = [1.0, 1.0]

        _, grads = Flux.withgradient(h -> dfl_loss(FenchelYoungDFL(), prob, h, dummy_ξ, dummy_z, λ_target), h_test)
        g_ad = grads[1]
        g_fd = fd_gradient(h -> dfl_loss(FenchelYoungDFL(), prob, h, dummy_ξ, dummy_z, λ_target), h_test)

        @test isapprox(g_ad, g_fd; atol = 1e-5)
    end

    @testset "SPOPlusDFL rrule vs Finite Differences" begin
        plan_m = Model(HiGHS.Optimizer)
        set_silent(plan_m)
        @variable(plan_m, 0 <= z[1:2] <= 2.0)
        @variable(plan_m, y[1:2] >= 0)
        @variable(plan_m, q_hat[1:2] in Parameter(1.0))
        @constraint(plan_m, y .>= 1.5 .- z)
        @constraint(plan_m, sum(z) <= 2.5)
        @objective(plan_m, Min, 1.0 * z[1] + 1.5 * z[2] + dot(q_hat, y))

        assess_m = Model(HiGHS.Optimizer)
        set_silent(assess_m)
        @variable(assess_m, z_a[1:2] in Parameter(1.0))
        @variable(assess_m, q_r[1:2] in Parameter(1.0))
        @variable(assess_m, y_a[1:2] >= 0)
        @constraint(assess_m, y_a .>= 1.5 .- z_a)
        @objective(assess_m, Min, dot(q_r, y_a))

        prob = TwoStageDFLProblem(
            plan_model = plan_m, z_plan = z, y_plan = y, θ_plan = q_hat,
            assess_model = assess_m, z_assess = z_a,
            ξ_assess = q_r, first_stage_cost = [1.0, 1.5],
        )

        q_test = [3.2, 4.7]
        q_true = [2.5, 5.0]
        dummy_z = [1.0, 1.0]
        dummy_λ = Float64[]

        _, grads = Flux.withgradient(q -> dfl_loss(SPOPlusDFL(), prob, q, q_true, dummy_z, dummy_λ), q_test)
        g_ad = grads[1]
        g_fd = fd_gradient(q -> dfl_loss(SPOPlusDFL(), prob, q, q_true, dummy_z, dummy_λ), q_test)

        @test isapprox(g_ad, g_fd; atol = 1e-5)
    end

    @testset "closed_form_barrier_vjp (Proposition 2) vs Finite Differences" begin
        A = [1.0 1.0]
        b = [2.0]
        c = [1.5, 2.5]
        T = [-1.0 0.0; 0.0 -1.0]
        W = [1.0 -1.0 0.0; 0.0 1.0 -1.0]
        h_base = [0.5, 0.8]
        q_base = [4.0, 3.0, 2.0]
        μ = 0.25

        mats = StandardFormTwoStageMatrices(A, b, c, T, W, h_base, q_base)

        function solve_barrier_z(h_vec::Vector{Float64}, q_vec::Vector{Float64})
            m = Model(Clarabel.Optimizer)
            set_silent(m)
            @variable(m, z[1:2] >= 1e-8)
            @variable(m, y[1:3] >= 1e-8)
            @variable(m, tz[1:2])
            @variable(m, ty[1:3])
            @constraint(m, A * z .== b)
            @constraint(m, W * y + T * z .== h_vec)
            @constraint(m, [j = 1:2], [tz[j], 1.0, z[j]] in MOI.ExponentialCone())
            @constraint(m, [k = 1:3], [ty[k], 1.0, y[k]] in MOI.ExponentialCone())
            @objective(m, Min, dot(c, z) + dot(q_vec, y) - μ * (sum(tz) + sum(ty)))
            optimize!(m)
            return value.(z), value.(y)
        end

        z_star, y_star = solve_barrier_z(h_base, q_base)
        g_z = [1.3, -0.7]

        vjp_h_exact = closed_form_barrier_vjp(mats, z_star, y_star, g_z, μ, :h)
        vjp_h_fd = fd_gradient(h -> dot(g_z, solve_barrier_z(h, q_base)[1]), h_base; ε = 1e-5)
        @test isapprox(vjp_h_exact, vjp_h_fd; atol = 1e-4)

        vjp_q_exact = closed_form_barrier_vjp(mats, z_star, y_star, g_z, μ, :q)
        vjp_q_fd = fd_gradient(q -> dot(g_z, solve_barrier_z(h_base, q)[1]), q_base; ε = 1e-5)
        @test isapprox(vjp_q_exact, vjp_q_fd; atol = 1e-4)
    end
end
