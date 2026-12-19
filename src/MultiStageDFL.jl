"""
MultiStageDFL
Decision-Focused Learning (DFL) for Contextual Two-Stage and Multi-Stage
Stochastic Programming in Julia.
Provides unified ParametricOptInterface problem wrappers, offline solver-labeled
dataset generation, barrier-free support-function surrogates (FenchelYoungDFL,
ResidualSupportDFL, SPOPlusDFL), regularized interior-point homotopy (SmoothedDFL,
BatchedBarrierDFL), and telescopic multi-stage extensions (MultiStageDFLProblem).
"""
module MultiStageDFL
using HiGHS: HiGHS
using JuMP: JuMP
using JuMP:
    @constraint,
    @objective,
    @variable,
    AffExpr,
    Model,
    ParameterRef,
    QuadExpr,
    VariableRef,
    all_constraints,
    all_variables,
    assert_is_solved_and_feasible,
    constant,
    constraint_object,
    dual,
    fix_value,
    has_lower_bound,
    has_upper_bound,
    is_fixed,
    is_parameter,
    linear_terms,
    list_of_constraint_types,
    lower_bound,
    objective_function,
    objective_sense,
    objective_value,
    optimize!,
    parameter_value,
    quad_terms,
    set_silent,
    upper_bound,
    value
import MathOptInterface as MOI
import ParametricOptInterface as POI
using DiffOpt: DiffOpt
using ChainRulesCore: ChainRulesCore
using ChainRulesCore: NoTangent
using Flux: Adam, setup, update!, withgradient
using Clarabel: Clarabel
using KernelAbstractions: CPU, get_backend
using LinearAlgebra: I, Symmetric, cholesky, dot, norm
using Statistics: mean, std
using Random: randperm
export TwoStageDFLProblem,
    SolverLabeledDataset,
    AbstractDFLMethod,
    ExactDiffOptDFL,
    SmoothedDFL,
    FenchelYoungDFL,
    ResidualSupportDFL,
    residual_support_loss,
    SPOPlusDFL,
    StandardFormTwoStageMatrices,
    BatchedBarrierDFL,
    MultiStageDFLProblem,
    MultiStageDataset,
    rolling_windows,
    TrajectorySupport,
    trajectory_value,
    trajectory_plan!,
    cascade_loss,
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
include("residual_support.jl")
include("multistage.jl")
include("rolling.jl")
include("train.jl")
end # module
