module MultiStageDFLL2OCoreExt

using MultiStageDFL
using LearningToOptimize

# Bridge MultiStageDFL problem & dataset interfaces with L2OCore traits
if isdefined(LearningToOptimize, :L2OCore)
    const L2OCore = LearningToOptimize.L2OCore

    L2OCore.num_features(ds::SolverLabeledDataset) = size(ds.X, 1)
    L2OCore.num_samples(ds::SolverLabeledDataset) = size(ds.X, 2)
    L2OCore.feature_matrix(ds::SolverLabeledDataset) = ds.X
    L2OCore.target_matrix(ds::SolverLabeledDataset) = ds.Z_star

    L2OCore.decision_dim(prob::TwoStageDFLProblem) = length(prob.z_plan)
    L2OCore.parameter_dim(prob::TwoStageDFLProblem) = length(prob.θ_plan)
end

end # module
