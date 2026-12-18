module MultiStageDFLL2OCoreExt

using MultiStageDFL
using LearningToOptimize
using JuMP

function LearningToOptimize.ProblemIterator(prob::TwoStageDFLProblem, parameters::AbstractMatrix)
    pairs = Dict{JuMP.VariableRef, Vector{Float64}}(
        prob.θ_plan[i] => Float64.(view(parameters, i, :))
        for i in eachindex(prob.θ_plan)
    )
    return LearningToOptimize.ProblemIterator(pairs)
end

end # module
