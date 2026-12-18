module MultiStageDFLExaModelsExt

using MultiStageDFL
using ExaModels
using MadNLP
using KernelAbstractions
using LinearAlgebra

function solve_batched_exa_barrier(
    mats::MultiStageDFL.StandardFormTwoStageMatrices,
    Θ_batch::AbstractMatrix{Float64},
    μ::Float64;
    target::Symbol = :h,
    backend = CPU(),
)
    m1, n1 = size(mats.A)
    m2, n2 = size(mats.T)
    B = size(Θ_batch, 2)

    H_batch = repeat(reshape(mats.h_base, :, 1), 1, B)
    if target === :h
        if length(mats.h_param_indices) == size(Θ_batch, 1)
            H_batch[mats.h_param_indices, :] .= Θ_batch
        elseif size(Θ_batch, 1) == m2
            H_batch .= Θ_batch
        else
            throw(DimensionMismatch(
                "Cannot map $(size(Θ_batch, 1))-dimensional h prediction to $m2 standard-form rows",
            ))
        end
    end

    Q_batch = repeat(reshape(mats.q_base, :, 1), 1, B)
    if target === :q
        if length(mats.q_param_indices) == size(Θ_batch, 1)
            Q_batch[mats.q_param_indices, :] .= Θ_batch
        elseif size(Θ_batch, 1) == n2
            Q_batch .= Θ_batch
        else
            throw(DimensionMismatch(
                "Cannot map $(size(Θ_batch, 1))-dimensional q prediction to $n2 second-stage variables",
            ))
        end
    elseif target !== :h
        throw(ArgumentError("Unsupported target :$target; expected :h or :q"))
    end

    core = ExaModels.ExaCore(Float64; backend = backend)
    core, z = ExaModels.add_var(core, 1:n1, 1:B; lvar = 1e-8)
    core, y = ExaModels.add_var(core, 1:n2, 1:B; lvar = 1e-8)
    core, c_data = ExaModels.add_par(core, mats.c)
    core, q_data = ExaModels.add_par(core, Q_batch)
    core, h_data = ExaModels.add_par(core, H_batch)
    core, W_data = ExaModels.add_par(core, repeat(reshape(mats.W, m2, n2, 1), 1, 1, B))
    core, T_data = ExaModels.add_par(core, repeat(reshape(mats.T, m2, n1, 1), 1, 1, B))

    core, _ = ExaModels.add_obj(
        core,
        (c_data[j] * z[j, b] - μ * log(z[j, b])
         for (j, b) in Iterators.product(1:n1, 1:B)),
    )
    core, _ = ExaModels.add_obj(
        core,
        (q_data[k, b] * y[k, b] - μ * log(y[k, b])
         for (k, b) in Iterators.product(1:n2, 1:B)),
    )

    if m1 > 0
        core, b_data = ExaModels.add_par(core, mats.b)
        core, A_data = ExaModels.add_par(core, repeat(reshape(mats.A, m1, n1, 1), 1, 1, B))
        core, _ = ExaModels.add_con(
            core,
            (ExaModels.exa_sum(j -> A_data[i, j, b] * z[j, b], 1:n1) - b_data[i]
             for (i, b) in Iterators.product(1:m1, 1:B));
            lcon = 0.0,
            ucon = 0.0,
        )
    end

    core, _ = ExaModels.add_con(
        core,
        (ExaModels.exa_sum(k -> W_data[i, k, b] * y[k, b], 1:n2) +
         ExaModels.exa_sum(j -> T_data[i, j, b] * z[j, b], 1:n1) - h_data[i, b]
         for (i, b) in Iterators.product(1:m2, 1:B));
        lcon = 0.0,
        ucon = 0.0,
    )

    model = ExaModels.ExaModel(core)
    res = MadNLP.madnlp(model; print_level = MadNLP.ERROR)
    z_sol = Array(ExaModels.solution(res, z))
    y_sol = Array(ExaModels.solution(res, y))
    objective_values = [
        dot(mats.c, view(z_sol, :, b)) +
        dot(view(Q_batch, :, b), view(y_sol, :, b)) -
        μ * (sum(log, view(z_sol, :, b)) + sum(log, view(y_sol, :, b)))
        for b in 1:B
    ]
    return z_sol, y_sol, objective_values
end

function MultiStageDFL.solve_batched_barrier(
    mats::MultiStageDFL.StandardFormTwoStageMatrices,
    Θ_hat::AbstractMatrix,
    μ::Float64,
    target::Symbol,
    backend::KernelAbstractions.Backend,
)
    return solve_batched_exa_barrier(
        mats,
        Float64.(Array(Θ_hat)),
        μ;
        target = target,
        backend = backend,
    )
end

end # module
