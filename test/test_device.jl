using Test, MultiStageDFL, ExaModels, MadNLP
using Flux, HiGHS, JuMP, KernelAbstractions

function test_device_training(device, ::Type{T}, tol) where {T}
    plan = Model(HiGHS.Optimizer)
    set_silent(plan)
    @variable(plan, z >= 0)
    @variable(plan, y >= 0)
    @variable(plan, h in Parameter(0.0))
    row = @constraint(plan, z + y == h)
    @objective(plan, Min, z + y)
    assess = Model(HiGHS.Optimizer)
    set_silent(assess)
    @variable(assess, s in Parameter(0.0))
    @variable(assess, d in Parameter(0.0))
    @variable(assess, v >= 0)
    @constraint(assess, v >= 2s)
    @objective(assess, Min, v)
    prob = TwoStageDFLProblem(;
        plan_model=plan,
        z_plan=[z],
        y_plan=[y],
        θ_plan=[h],
        h_plan_cons=[row],
        assess_model=assess,
        z_assess=[s],
        ξ_assess=[d],
        first_stage_cost=[1.0],
    )
    X = device(T[2 4])
    backend = KernelAbstractions.get_backend(X)
    method = BatchedBarrierDFL(; schedule=[0.25], backend=backend)
    loss(x) = MultiStageDFL.batched_barrier_loss(method, prob, nothing, x, zeros(1, 2), 0.25)
    @test loss(X) ≈ 4.5 atol = tol
    grad = only(Flux.gradient(loss, X))
    @test KernelAbstractions.get_backend(grad) == backend
    @test Array(grad) ≈ [0.75 0.75] atol = tol

    m = extract_standard_form(prob)
    u, vplan, values = solve_batched_barrier(m, X, 0.25, :h, backend; device_output=true)
    @test all(a -> KernelAbstractions.get_backend(a) == backend, (u, vplan, values))
    @test Array(u) ≈ [1 2] atol = tol
    @test Array(vplan) ≈ [1 2] atol = tol
    @test Array(values) ≈ [2, 4 - 0.5log(2)] atol = tol

    standalone = closed_form_barrier_vjp(m, u[:, 2], vplan[:, 2], device(T[3]), 0.25, :hq)
    @test KernelAbstractions.get_backend(standalone) == backend
    @test Array(standalone) ≈ [1.5, 24] atol = 5tol

    # A differentiable batch assessment keeps realized scenarios and decisions
    # on the device. Its gradient depends on the realized scenario's column.
    assess_batch(Z, real) = vec(sum(Z .* real; dims=1))
    native = BatchedBarrierDFL(; schedule=[0.25], backend, assessment=assess_batch)
    real = device(T[2 3])
    native_loss(x) = MultiStageDFL.batched_barrier_loss(native, prob, m, x, real, 0.25)
    @test native_loss(X) ≈ 4 atol = tol
    native_grad = only(Flux.gradient(native_loss, X))
    @test KernelAbstractions.get_backend(native_grad) == backend
    @test Array(native_grad) ≈ [0.5 0.75] atol = tol

    # Plan value 5+2u, residual recourse 6 max(h-u,0).
    # The two columns have opposite error signs and distinct sensitivities.
    inventory = residual_fixture()
    support = ResidualSupportDFL(inventory; backend)
    observed = device(T[3 1])
    support_loss(u, h) = residual_support_loss(support, u, h)
    @test support_loss(X, observed) ≈ 14 atol = 2tol
    gu, gh = Flux.gradient(support_loss, X, observed)
    @test all(a -> KernelAbstractions.get_backend(a) == backend, (gu, gh))
    @test Array(gu) ≈ [-2 1] atol = tol
    @test Array(gh) ≈ [3 0] atol = tol
    inventory_nn = Flux.Dense(device(zeros(Float32, 1, 1)), device(Float32[2]))
    features_r = device(ones(Float32, 1, 3))
    # A short final batch exercises the same entry point as a full batch.
    train_dfl!(
        inventory_nn,
        inventory,
        features_r,
        device(fill(3.0f0, 1, 3)),
        support;
        epochs=1,
        batch_size=2,
        verbose=false,
    )
    @test KernelAbstractions.get_backend(inventory_nn.weight) == backend
    @test all(Array(inventory_nn(features_r)) .> 2)

    p = matched_fixture()
    matched = BatchedBarrierDFL(; schedule=[0.25], backend, assessment=:matched)
    mm = extract_standard_form(p; target=:h, full_forecast=true)
    ξ = device(T[3 3])
    # z=1+u/2 and y_real=1+ξ-u/2. The barrier acts on the shifted variables.
    objective(u) = MultiStageDFL.batched_barrier_loss(matched, p, mm, u, ξ, 0.25)
    @test objective(X) ≈ 5 - 0.25log(2) atol = tol
    adj = only(Flux.gradient(objective, X))
    @test KernelAbstractions.get_backend(adj) == backend
    @test Array(adj) ≈ [-0.03125 0.03125] atol = tol
    deployed = predict_policy(identity, p, device(T[2]); method=matched, mats=mm)
    @test KernelAbstractions.get_backend(deployed) == backend
    @test Array(deployed) ≈ [2] atol = tol
    @test MultiStageDFL.batched_barrier_loss(matched, p, mm, X, ξ, 0.25; assessment_weight=0.0) ≈ 5 atol =
        tol

    # Joint parameters are direct (h,q). At c=q=1 the two shares are
    # equal, and dz/dq = (h/2)^2 / (2μ).
    joint_m = StandardFormTwoStageMatrices(
        zeros(0, 1), Float64[], [1.0], [1.0;;], [1.0;;], [1.0], [1.0]
    )
    joint = BatchedBarrierDFL(; target=:hq, backend, assessment=assess_batch)
    joint_x = device(T[2 4; 1 1])
    joint_loss(x) = MultiStageDFL.batched_barrier_loss(joint, prob, joint_m, x, real, 0.25)
    @test Array(only(Flux.gradient(joint_loss, joint_x))) ≈ [0.5 0.75; 2 12] atol = 5tol

    # This LP has value V(h)=h for h>0. Exercise a support loss with a
    # device prediction and an independent zero target dual.
    pred = device(T[2])
    target = device(T[0])
    fy(x) = dfl_loss(FenchelYoungDFL(), prob, x, target, target, target)
    @test fy(pred) ≈ 2
    fy_grad = only(Flux.gradient(fy, pred))
    @test KernelAbstractions.get_backend(fy_grad) == backend
    @test Array(fy_grad) ≈ [1]
    spo_problem = spo_fixture()
    q = device(T[3, 1])
    true_q = device(T[1, 3])
    spo(x) = dfl_loss(SPOPlusDFL(), spo_problem, x, true_q, target, target)
    @test spo(q) ≈ 6
    spo_grad = only(Flux.gradient(spo, q))
    @test KernelAbstractions.get_backend(spo_grad) == backend
    @test Array(spo_grad) ≈ [2, -2]

    trajectory = trajectory_fixture()
    h = device(T[0.3, 0.5])
    dual = device(T[1, 1])
    multi(x) = multistage_fy_loss(trajectory, x, dual)
    multi_grad = only(Flux.gradient(multi, h))
    @test KernelAbstractions.get_backend(multi_grad) == backend
    @test Array(multi_grad) ≈ [2, 1]
    # With c=q=1 and z+y=h, the barrier minimizer has z=y=h/2.
    # Both realized unit prices are positive. An Adam step lowers each forecast.
    features = device(ones(Float32, 1, 2))
    nn = Flux.Dense(device(ones(Float32, 1, 1)), device(ones(Float32, 1)))
    before = Array(nn(features))
    labels = device(zeros(Float32, 1, 2))
    ds = SolverLabeledDataset(features, device(Float32[2 3]), labels, labels)
    train_dfl!(nn, prob, ds, native; epochs=1, batch_size=2, verbose=false)
    @test KernelAbstractions.get_backend(nn.weight) == backend
    @test all(Array(nn(features)) .< before)
end
