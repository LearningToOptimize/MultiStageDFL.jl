"""
MultiStageDFL
Decision-Focused Learning (DFL) for Contextual Two-Stage and Multi-Stage
Stochastic Programming in Julia.
Provides unified ParametricOptInterface problem wrappers, offline solver-labeled
dataset generation, barrier-free support-function surrogates (FenchelYoungDFL,
SPOPlusDFL), regularized interior-point homotopy (SmoothedDFL,
BatchedBarrierDFL), and telescopic multi-stage extensions (MultiStageDFLProblem).
"""
module MultiStageDFL
using JuMP
using MathOptInterface
using ParametricOptInterface
using DiffOpt
using ChainRulesCore
using Flux
using Clarabel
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
FenchelYoungDFL,
SPOPlusDFL,
StandardFormTwoStageMatrices,
BatchedBarrierDFL,
MultiStageDFLProblem,
MultiStageDataset,
build_labeled_dataset,
solve_plan!,
solve_assess!,
predict_policy,
dfl_loss,
train_dfl!,
evaluate_regret,
closed_form_barrier_vjp,
solve_batched_barrier,
extract_standard_form,
solve_multistage_plan!,
build_multistage_dataset,
multistage_fy_loss,
train_multistage_dfl!
include("problem.jl")
include("datasets.jl")
include("methods.jl")
include("gpu_batch.jl")
include("standard_form.jl")
include("multistage.jl")
include("train.jl")
end # module
