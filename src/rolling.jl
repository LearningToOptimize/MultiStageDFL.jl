"""
    rolling_windows(path, H)

Iterate over all origins in a single chronological record with `H` subsequent
observations. Each item has `history` (through the origin) and `future` (the next
`H` observations), both views of the original vector. Apply separately to each
record and split records before creating training and evaluation windows.
"""
function rolling_windows(path::AbstractVector, H::Integer)
    0 < H < length(path) || throw(ArgumentError("need a positive horizon shorter than the record"))
    return (
        (; history=view(path, firstindex(path):t), future=view(path, (t + 1):(t + H))) for
        t in firstindex(path):(lastindex(path) - H)
    )
end

"""
    TrajectorySupport(W, links, costs; optimizer=HiGHS.Optimizer)

Build a serially reusable LP for each suffix of a fixed-technology trajectory.
Stage `j` has nonnegative decisions `z[j]`, cost `costs[j]'z[j]` and rows
`W[j]*z[j] + links[j-1]*z[j-1] == rhs[j]`. The first stage of a suffix
omits the link. Fold any known incoming decision into its RHS when planning.
Include bounds and inequalities as rows with nonnegative slacks. Include their
fixed offsets when planning and cancel them when computing forecast revisions.
"""
struct TrajectorySupport
    models::Vector{JuMP.Model}
    rows::Vector{Vector{JuMP.ConstraintRef}}
    decisions::Vector{Vector{JuMP.VariableRef}}
    widths::Vector{Int}
end

function TrajectorySupport(W, links, costs; optimizer=HiGHS.Optimizer)
    K = length(W)
    K > 0 && length(links) == K - 1 && length(costs) == K ||
        throw(DimensionMismatch("one cost per stage and one link per transition required"))
    widths = [size(w, 1) for w in W]
    models = JuMP.Model[]
    rows = Vector{JuMP.ConstraintRef}[]
    decisions = Vector{JuMP.VariableRef}[]
    for j in 1:K
        size(W[j], 2) == length(costs[j]) || throw(DimensionMismatch("stage $j cost"))
        if j > 1
            size(links[j - 1]) == (widths[j], length(costs[j - 1])) ||
                throw(DimensionMismatch("incoming link at stage $j"))
        end
    end
    for start in 1:K
        model = Model(optimizer)
        set_silent(model)
        z = [@variable(model, [1:length(costs[j])], lower_bound=0) for j in start:K]
        constraints = JuMP.ConstraintRef[]
        for (i, j) in enumerate(start:K)
            lhs = W[j] * z[i]
            if i > 1
                lhs = lhs + links[j - 1] * z[i - 1]
            end
            append!(constraints, @constraint(model, lhs .== 0))
        end
        @objective(model, Min, sum(dot(costs[j], z[j - start + 1]) for j in start:K))
        push!(models, model)
        push!(rows, constraints)
        push!(decisions, first(z))
    end
    return TrajectorySupport(models, rows, decisions, widths)
end

"""
    trajectory_plan!(problem, stage, rhs)

Solve the suffix beginning at `stage` on a stage-major concatenated RHS.
Return the optimal cost, selected RHS dual and first decision as a named tuple.
"""
function trajectory_plan!(problem::TrajectorySupport, stage::Integer, rhs::AbstractVector)
    rows = problem.rows[stage]
    length(rhs) == length(rows) || throw(DimensionMismatch("tail RHS at stage $stage"))
    JuMP.set_normalized_rhs.(rows, Array(rhs))
    model = problem.models[stage]
    _solve_checked!(model; duals=true)
    return (;
        cost=objective_value(model), dual=dual.(rows), decision=value.(problem.decisions[stage])
    )
end

"""
    trajectory_value(problem, stage, rhs)

Differentiable planning or homogeneous repair value. At an LP tie the pullback
uses one optimal RHS dual. The JuMP models are CPU workspaces; use a separate
workspace per concurrent solve.
"""
function trajectory_value(problem::TrajectorySupport, stage::Integer, rhs::AbstractVector)
    return trajectory_plan!(problem, stage, rhs).cost
end

function ChainRulesCore.rrule(
    ::typeof(trajectory_value), problem::TrajectorySupport, stage::Integer, rhs::AbstractVector
)
    result = trajectory_plan!(problem, stage, rhs)
    sensitivity = _to_device(result.dual, rhs)
    function pullback(scale)
        return NoTangent(), NoTangent(), NoTangent(), scale .* sensitivity
    end
    return result.cost, pullback
end

#     cascade_loss(problem, observed, forecasts)
#
# Evaluate a fixed-endpoint residual cascade on one window. `observed[j]` is the
# realized canonical RHS block, with known initial state folded into block 1.
# `forecasts[j]` concatenates predictions for stages `j+1:K` made with information
# through `j`; supply exactly `K-1` forecasts. Uses one root plan and one signed
# tail repair per revision, and differentiates each prediction through both
# adjacent LP values. All these LPs must have finite attained values.
function cascade_loss(problem::TrajectorySupport, observed, forecasts)
    K = length(problem.widths)
    length(observed) == K && length(forecasts) == K - 1 ||
        throw(DimensionMismatch("expected $K observations and $(K-1) forecasts"))
    all(j -> length(observed[j]) == problem.widths[j], 1:K) ||
        throw(DimensionMismatch("observed RHS blocks"))
    total = zero(eltype(first(observed)))
    for j in 1:K
        revised = j == K ? observed[j] : vcat(observed[j], forecasts[j])
        length(revised) == length(problem.rows[j]) ||
            throw(DimensionMismatch("forecast from stage $j"))
        rhs = j == 1 ? revised : revised - forecasts[j - 1]
        total += trajectory_value(problem, j, rhs)
    end
    return total
end
