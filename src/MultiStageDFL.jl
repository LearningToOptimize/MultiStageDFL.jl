module MultiStageDFL

using JuMP
using MathOptInterface
using ParametricOptInterface
using DiffOpt
using ChainRulesCore
using Flux
using KernelAbstractions
using LinearAlgebra
using Statistics
using Random

const MOI = MathOptInterface
const POI = ParametricOptInterface

export TwoStageDFLProblem,
       SolverLabeledDataset,
       AbstractDFLMethod,
       ExactDiffOptDFL,
       SmoothedDFL,
       BatchedBarrierDFL,
       FenchelYoungDFL,
       SPOPlusDFL,
       StandardFormTwoStageMatrices,
       closed_form_barrier_vjp,
       solve_plan!,
       solve_assess!,
       build_labeled_dataset,
       predict_policy,
       dfl_loss,
       batched_dfl_loss,
       train_dfl!,
       evaluate_regret

include("problem.jl")
include("datasets.jl")
include("methods.jl")
include("gpu_batch.jl")
include("train.jl")

end # module
