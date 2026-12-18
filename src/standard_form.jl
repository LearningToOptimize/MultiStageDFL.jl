"""
    extract_standard_form(prob; target=:h, full_forecast=false, reference=nothing)

Convert a continuous minimization LP to equality form. Decision variables require a
finite lower bound or a fixed value. Affine scalar constraints may depend affinely
on forecast parameters. The objective may include parameter times recourse-variable
terms. Unsupported domains and terms raise an error. The canonical decision is the
original decision minus its stored shift. With `full_forecast=true`, the network
supplies the entire selected canonical RHS or recourse-cost block (or both).
Use `reference` in physical parameter order to freeze a varying complementary block.
"""
function extract_standard_form(
    prob::TwoStageDFLProblem; target::Symbol=:h, full_forecast::Bool=false, reference=nothing
)
    model = prob.plan_model
    objective_sense(model) == MOI.MIN_SENSE || throw(ArgumentError("expected minimization"))
    z, y, θ = prob.z_plan, prob.y_plan, prob.θ_plan
    vars = [z; y]
    index = Dict(v => i for (i, v) in enumerate(vars))
    forecast = Dict(v => i for (i, v) in enumerate(θ))
    all_vars = [vars; θ]
    allunique(all_vars) || throw(ArgumentError("variable blocks must be disjoint and unique"))
    all(v -> haskey(index, v) || is_parameter(v), all_variables(model)) ||
        throw(ArgumentError("unlisted decision variable"))
    # Fixed variables become an equality x = 1 in interior coordinates.
    shift = map(vars) do v
        is_fixed(v) && return fix_value(v) - 1
        has_lower_bound(v) || throw(ArgumentError("a finite lower bound is required for $v"))
        return lower_bound(v)
    end
    n, k, nz = length(vars), length(θ), length(z)
    cost = zeros(n)
    Q = zeros(length(y), k)
    obj = objective_function(model)
    obj isa Union{VariableRef,AffExpr,QuadExpr} ||
        throw(ArgumentError("expected a parametric LP objective"))
    aff = obj isa QuadExpr ? obj.aff : convert(AffExpr, obj)
    offset = constant(aff)
    for (coef, v) in linear_terms(aff)
        if haskey(index, v)
            cost[index[v]] += coef
        elseif is_parameter(v) && !haskey(forecast, v)
            offset += coef * parameter_value(v)
        else
            throw(ArgumentError("unsupported objective term $v"))
        end
    end
    if obj isa QuadExpr
        for (coef, v, w) in quad_terms(obj)
            if haskey(index, v)
                v, w = w, v
            end
            haskey(forecast, v) && haskey(index, w) && index[w] > nz ||
                throw(ArgumentError("expected only forecast times recourse-variable products"))
            Q[index[w] - nz, forecast[v]] += coef
        end
    end
    # Each row stores coefficients, intercept, forecast coefficients and slack sign.
    Row = Tuple{Vector{Float64},Float64,Vector{Float64},Float64}
    first_rows, second_rows = Row[], Row[]
    function add_row!(a, d, H, s)
        entry = (a, d - dot(a, shift), H, s)
        return push!(
            any(!iszero, view(a, (nz + 1):n)) || any(!iszero, H) ? second_rows : first_rows, entry
        )
    end
    for (F, S) in list_of_constraint_types(model)
        if F == VariableRef && S <: Union{MOI.EqualTo,MOI.LessThan,MOI.GreaterThan,MOI.Parameter}
            continue # Bounds and parameter definitions are handled independently.
        end
        F == AffExpr && S <: Union{MOI.EqualTo,MOI.LessThan,MOI.GreaterThan,MOI.Interval} ||
            throw(ArgumentError("unsupported constraint type $F in $S"))
        for ref in all_constraints(model, F, S)
            row = constraint_object(ref)
            f = row.func::AffExpr
            set = row.set
            a, H = zeros(n), zeros(k)
            c = constant(f)
            for (coef, v) in linear_terms(f)
                if haskey(index, v)
                    a[index[v]] += coef
                elseif haskey(forecast, v)
                    H[forecast[v]] -= coef
                else
                    c += coef * parameter_value(v)
                end
            end
            if set isa MOI.EqualTo
                add_row!(a, set.value - c, H, 0.0)
            else
                set isa Union{MOI.GreaterThan,MOI.Interval} && add_row!(a, set.lower - c, H, -1.0)
                set isa Union{MOI.LessThan,MOI.Interval} && add_row!(a, set.upper - c, H, 1.0)
            end
        end
    end
    for (i, v) in enumerate(vars)
        if is_fixed(v) || has_upper_bound(v)
            a = zeros(n)
            a[i] = 1
            if is_fixed(v)
                add_row!(a, fix_value(v), zeros(k), 0.0)
            else
                add_row!(a, upper_bound(v), zeros(k), 1.0)
            end
        end
    end
    ns = count(r -> r[4] != 0, first_rows)
    ms = count(r -> r[4] != 0, second_rows)
    A = zeros(length(first_rows), nz + ns)
    b = zeros(length(first_rows))
    T = zeros(length(second_rows), nz + ns)
    W = zeros(length(second_rows), length(y) + ms)
    h = zeros(length(second_rows))
    H = zeros(length(second_rows), k)
    col = nz
    for (i, (a, d, _, s)) in enumerate(first_rows)
        A[i, 1:nz] .= a[1:nz]
        b[i] = d
        if s != 0
            col += 1
            A[i, col] = s
        end
    end
    col = length(y)
    for (i, (a, d, row, s)) in enumerate(second_rows)
        T[i, 1:nz] .= a[1:nz]
        W[i, 1:length(y)] .= a[(nz + 1):end]
        h[i] = d
        H[i, :] .= row
        if s != 0
            col += 1
            W[i, col] = s
        end
    end
    Q = vcat(Q, zeros(ms, k))
    target in (:h, :q, :hq) || throw(ArgumentError("unknown forecast target $target"))
    if full_forecast
        # Freeze the complementary block at an explicit physical scenario if it varies.
        if reference === nothing
            ((target == :h && any(!iszero, Q)) || (target == :q && any(!iszero, H))) &&
                throw(ArgumentError("supply reference to freeze the complementary forecast block"))
        else
            length(reference) == k || throw(DimensionMismatch("reference scenario"))
            h = h + H * reference
            cost[(nz + 1):end] .+= (Q * reference)[1:length(y)]
        end
        hi = target == :q ? Int[] : collect(eachindex(h))
        qi = target == :h ? Int[] : collect(1:size(Q, 1))
        maps = nothing
    else
        isnothing(reference) || throw(ArgumentError("reference requires full_forecast=true"))
        target == :h && any(!iszero, Q) && throw(ArgumentError("cost parameters require :q or :hq"))
        target == :q && any(!iszero, H) && throw(ArgumentError("RHS parameters require :h or :hq"))
        hi = findall(vec(any(!iszero, H; dims=2)))
        qi = findall(vec(any(!iszero, Q; dims=2)))
        maps = (H, Q)
    end
    return StandardFormTwoStageMatrices(
        A,
        b,
        [cost[1:nz]; zeros(ns)],
        T,
        W,
        h,
        [cost[(nz + 1):end]; zeros(ms)],
        hi,
        qi,
        maps,
        [shift[1:nz]; zeros(ns)],
        [shift[(nz + 1):end]; zeros(ms)],
        offset,
    )
end

# Apply exactly the same map in the forward solve and the adjoint.
function _forecast_maps(m, target, n)
    target in (:h, :q, :hq) || throw(ArgumentError("unknown forecast target $target"))
    if m.forecast_maps !== nothing
        H, Q = m.forecast_maps
        size(H, 2) == n ||
            throw(DimensionMismatch("forecast has $n coordinates, expected $(size(H,2))"))
        target == :h && any(!iszero, Q) && throw(ArgumentError("cost map requires :hq or :q"))
        target == :q && any(!iszero, H) && throw(ArgumentError("RHS map requires :hq or :h"))
        return m.h_base, m.q_base, H, Q
    end
    h, q = copy(m.h_base), copy(m.q_base)
    H, Q = zeros(length(h), n), zeros(length(q), n)
    hi = target == :q ? Int[] : m.h_param_indices
    qi = target == :h ? Int[] : m.q_param_indices
    if target == :h && n == length(h) && n != length(hi)
        hi = collect(eachindex(h))
    elseif target == :q && n == length(q) && n != length(qi)
        qi = collect(eachindex(q))
    end
    length(hi) + length(qi) == n ||
        throw(DimensionMismatch("forecast length differs from parameter indices"))
    for (j, i) in enumerate(hi)
        h[i] = 0
        H[i, j] = 1
    end
    for (j, i) in enumerate(qi)
        q[i] = 0
        Q[i, length(hi) + j] = 1
    end
    return h, q, H, Q
end
