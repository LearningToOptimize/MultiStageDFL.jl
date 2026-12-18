module MultiStageDFLL2OCoreExt

using MultiStageDFL: TwoStageDFLProblem
using LearningToOptimize: LearningToOptimize
using JuMP: JuMP

function LearningToOptimize.ProblemIterator(prob::TwoStageDFLProblem, parameters::AbstractMatrix)
    size(parameters, 1) == length(prob.θ_plan) ||
        throw(DimensionMismatch("expected a row per parameter"))
    pairs = Dict{JuMP.VariableRef,Vector{Float64}}(
        prob.θ_plan[i] => Float64.(view(parameters, i, :)) for i in eachindex(prob.θ_plan)
    )
    return LearningToOptimize.ProblemIterator(pairs)
end

end # module
