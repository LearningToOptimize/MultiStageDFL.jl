module MultiStageDFLBatchNLPExt

using MultiStageDFL
using BatchNLPKernels
using KernelAbstractions

# Routes BatchedBarrierDFL KKT solves through BatchNLPKernels when loaded
function MultiStageDFL.solve_batched_barrier(
    mats::StandardFormTwoStageMatrices,
    Θ_hat::AbstractMatrix,
    μ::Float64,
    target::Symbol,
    backend::KernelAbstractions.Backend,
)
    # Delegate batched primal-dual barrier system to BatchNLPKernels if available,
    # falling back to MultiStageDFL's analytical Schur-complement solver.
    if isdefined(BatchNLPKernels, :solve_batched_kkt)
        return BatchNLPKernels.solve_batched_kkt(mats, Θ_hat, μ; target = target, backend = backend)
    end
    return MultiStageDFL._cpu_fallback_batched_barrier(mats, Array(Θ_hat), μ, target)
end

end # module
