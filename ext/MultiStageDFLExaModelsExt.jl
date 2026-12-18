module MultiStageDFLExaModelsExt

using MultiStageDFL: MultiStageDFL
using ExaModels: ExaModels
using MadNLP: MadNLP
using MadNLP: ERROR, SOLVED_TO_ACCEPTABLE_LEVEL, SOLVE_SUCCEEDED
using KernelAbstractions: KernelAbstractions
using KernelAbstractions: CPU

function solve_batched_exa_barrier(
    mats::MultiStageDFL.StandardFormTwoStageMatrices,
    Θ_batch::AbstractMatrix,
    μ::Float64;
    target::Symbol=:h,
    backend=CPU(),
    device_output=false,
    coupling_duals=false,
)
    m1, n1 = size(mats.A)
    m2, n2 = size(mats.W)
    B = size(Θ_batch, 2)

    μ > 0 || throw(DomainError(μ, "expected positive barrier weight"))
    h0, q0, H, Q = MultiStageDFL._forecast_maps(mats, target, size(Θ_batch, 1))
    core = ExaModels.ExaCore(; backend=backend)
    S = eltype(core.x0)
    weight = S(μ)
    storage = core.x0
    to_solver(x) = MultiStageDFL._to_device(x, storage)
    θ = backend isa CPU ? S.(Array(Θ_batch)) : to_solver(Θ_batch)
    H_batch = to_solver(h0) .+ to_solver(H) * θ
    Q_batch = to_solver(q0) .+ to_solver(Q) * θ
    core, z = ExaModels.add_var(core, 1:n1, 1:B; lvar=0.0, start=1.0)
    core, y = ExaModels.add_var(core, 1:n2, 1:B; lvar=0.0, start=1.0)
    core, c_data = ExaModels.add_par(core, mats.c)
    core, q_data = ExaModels.add_par(core, Q_batch)
    core, h_data = ExaModels.add_par(core, H_batch)
    core, W_data = ExaModels.add_par(core, mats.W)
    core, T_data = ExaModels.add_par(core, mats.T)

    core, _ = ExaModels.add_obj(
        core,
        (c_data[j] * z[j, b] - weight * log(z[j, b]) for (j, b) in Iterators.product(1:n1, 1:B)),
    )
    core, _ = ExaModels.add_obj(
        core,
        (q_data[k, b] * y[k, b] - weight * log(y[k, b]) for (k, b) in Iterators.product(1:n2, 1:B)),
    )

    if m1 > 0
        core, b_data = ExaModels.add_par(core, mats.b)
        core, A_data = ExaModels.add_par(core, mats.A)
        core, _ = ExaModels.add_con(
            core,
            (
                ExaModels.exa_sum(j -> A_data[i, j] * z[j, b], 1:n1) - b_data[i] for
                (i, b) in Iterators.product(1:m1, 1:B)
            );
            lcon=0.0,
            ucon=0.0,
        )
    end

    core, coupling = ExaModels.add_con(
        core,
        (
            ExaModels.exa_sum(k -> W_data[i, k] * y[k, b], 1:n2) +
            ExaModels.exa_sum(j -> T_data[i, j] * z[j, b], 1:n1) - h_data[i, b] for
            (i, b) in Iterators.product(1:m2, 1:B)
        );
        lcon=0.0,
        ucon=0.0,
    )

    model = ExaModels.ExaModel(core)
    res = MadNLP.madnlp(model; print_level=ERROR)
    res.status in (SOLVE_SUCCEEDED, SOLVED_TO_ACCEPTABLE_LEVEL) ||
        error("MadNLP barrier solve failed: $(res.status)")
    z_sol = copy(ExaModels.solution(res, z))
    y_sol = copy(ExaModels.solution(res, y))
    objective_values = vec(
        S(mats.objective_constant) .+
        sum(to_solver(mats.c) .* (z_sol .+ to_solver(mats.z_shift)); dims=1) .+
        sum(Q_batch .* (y_sol .+ to_solver(mats.y_shift)); dims=1) .-
        weight .* (sum(log.(z_sol); dims=1) .+ sum(log.(y_sol); dims=1)),
    )
    if coupling_duals
        λ = -copy(ExaModels.multipliers(res, coupling))
        device_output && return z_sol, y_sol, objective_values, λ
        return Array(z_sol), Array(y_sol), Array(objective_values), Array(λ)
    end
    device_output && return z_sol, y_sol, objective_values
    return Array(z_sol), Array(y_sol), Array(objective_values)
end

function MultiStageDFL.solve_batched_barrier(
    mats::MultiStageDFL.StandardFormTwoStageMatrices,
    Θ_hat::AbstractMatrix,
    μ::Float64,
    target::Symbol,
    backend::KernelAbstractions.Backend;
    device_output=false,
    coupling_duals=false,
)
    return solve_batched_exa_barrier(
        mats,
        Θ_hat,
        μ;
        target=target,
        backend=backend,
        device_output=device_output,
        coupling_duals=coupling_duals,
    )
end

# Solve the unsmoothed dual LP for every column. The equality multipliers
# are primal variables of this model, so their sign follows the support formula.
function MultiStageDFL._residual_multipliers(backend::KernelAbstractions.Backend, w, rhs)
    core = ExaModels.ExaCore(; backend)
    S = eltype(core.x0)
    rows, cols = size(w.E)
    batch = 1:size(rhs, 2)
    core, π = ExaModels.add_var(core, 1:rows, batch)
    core, r = ExaModels.add_par(core, MultiStageDFL._to_device(rhs, core.x0))
    core, e = ExaModels.add_par(core, S.(w.E))
    core, c = ExaModels.add_par(core, S.(w.costs))
    core, _ = ExaModels.add_obj(
        core, (-r[i, j] * π[i, j] for (i, j) in Iterators.product(1:rows, batch))
    )
    core, _ = ExaModels.add_con(
        core,
        (
            ExaModels.exa_sum(i -> e[i, k] * π[i, j], 1:rows) - c[k] for
            (k, j) in Iterators.product(1:cols, batch)
        );
        lcon=-Inf,
        ucon=0.0,
    )
    res = MadNLP.madnlp(ExaModels.ExaModel(core); print_level=ERROR)
    res.status in (SOLVE_SUCCEEDED, SOLVED_TO_ACCEPTABLE_LEVEL) ||
        error("MadNLP residual-support solve failed: $(res.status)")
    return MultiStageDFL._to_device(copy(ExaModels.solution(res, π)), rhs)
end

end # module
