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

    core = ExaModels.ExaCore(Float64; backend = backend)
    z = ExaModels.variable(core, n1, B; lvar = 1e-8)
    y = ExaModels.variable(core, n2, B; lvar = 1e-8)
    θ_p = ExaModels.parameter(core, Θ_batch)

    ExaModels.objective(core, mats.c[j] * z[j, b] - μ * log(z[j, b]) for j in 1:n1, b in 1:B)

    if target === :q
        ExaModels.objective(core, θ_p[k, b] * y[k, b] - μ * log(y[k, b]) for k in 1:n2, b in 1:B)
    else
        ExaModels.objective(core, mats.q_base[k] * y[k, b] - μ * log(y[k, b]) for k in 1:n2, b in 1:B)
    end

    if m1 > 0
        c1 = ExaModels.constraint(core, -mats.b[i] for i in 1:m1, b in 1:B)
        ExaModels.constraint!(core, c1, (i, b) => mats.A[i, j] * z[j, b] for i in 1:m1, j in 1:n1, b in 1:B)
    end

    if target === :h
        c2 = ExaModels.constraint(core, -θ_p[i, b] for i in 1:m2, b in 1:B)
    else
        c2 = ExaModels.constraint(core, -mats.h_base[i] for i in 1:m2, b in 1:B)
    end
    ExaModels.constraint!(core, c2, (i, b) => mats.W[i, k] * y[k, b] for i in 1:m2, k in 1:n2, b in 1:B)
    ExaModels.constraint!(core, c2, (i, b) => mats.T[i, j] * z[j, b] for i in 1:m2, j in 1:n1, b in 1:B)

    model = ExaModels.ExaModel(core)
    res = MadNLP.madnlp(model; print_level = MadNLP.ERROR)
    z_sol = Array(ExaModels.solution(res, z))
    y_sol = Array(ExaModels.solution(res, y))
    return z_sol, y_sol
end

end # module
