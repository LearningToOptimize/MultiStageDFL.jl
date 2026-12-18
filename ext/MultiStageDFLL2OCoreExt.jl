module MultiStageDFLL2OCoreExt

using MultiStageDFL: MultiStageDFL, TwoStageDFLProblem, ResidualSupportDFL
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

# The iterator supplies data in instance order. Reconstruct the forecast rows
# from the model's parameter order, independently of dictionary iteration.
function MultiStageDFL.train_dfl!(
    nn,
    prob::TwoStageDFLProblem,
    X::AbstractMatrix,
    iterator::LearningToOptimize.ProblemIterator,
    method::ResidualSupportDFL;
    kwargs...,
)
    iterator.model === prob.plan_model ||
        throw(ArgumentError("iterator belongs to a different planning model"))
    Set(keys(iterator.pairs)) == Set(prob.θ_plan) ||
        throw(ArgumentError("iterator parameters must match planning forecast parameters"))
    size(X, 2) == length(iterator.ids) || throw(DimensionMismatch("context and iterator columns"))
    scenarios = permutedims(hcat((iterator.pairs[p] for p in prob.θ_plan)...))
    return MultiStageDFL.train_dfl!(
        nn, prob, X, MultiStageDFL._to_device(scenarios, X), method; kwargs...
    )
end

# Column indices are supplied in chronological order for one record. Instance IDs
# identify optimization problems; they do not encode trajectory boundaries.
function MultiStageDFL.rolling_windows(
    iterator::LearningToOptimize.ProblemIterator, H::Integer; context, rhs, columns
)
    path = [
        (;
            context=[iterator.pairs[p][i] for p in context], rhs=[iterator.pairs[p][i] for p in rhs]
        ) for i in columns
    ]
    return MultiStageDFL.rolling_windows(path, H)
end

end # module
