"""
    extract_standard_form(prob::TwoStageDFLProblem; target::Symbol = :h)

Automatically extracts `(A, b, c, T, W, h_base, q_base)` in standard equality form:
    min_{z >= 0, y >= 0} c'z + q'y
    s.t. A z = b
         W y + T z = h
from any linear `TwoStageDFLProblem` (including models with `MOI.Parameter` variables).
"""
function extract_standard_form(prob::TwoStageDFLProblem; target::Symbol = :h)
    m = prob.plan_model
    n_z_orig = length(prob.z_plan)
    n_y_orig = length(prob.y_plan)

    z_idx = Dict(v => i for (i, v) in enumerate(prob.z_plan))
    y_idx = Dict(v => i for (i, v) in enumerate(prob.y_plan))
    θ_set = Set(prob.θ_plan)

    # Extract linear objective coefficients for z and y
    obj_fn = JuMP.objective_function(m)
    aff_obj = obj_fn isa JuMP.QuadExpr ? obj_fn.aff : (obj_fn isa JuMP.AffExpr ? obj_fn : JuMP.AffExpr(0.0))
    c_vec = [Float64(get(aff_obj.terms, v, 0.0)) for v in prob.z_plan]
    q_vec = [Float64(get(aff_obj.terms, v, 0.0)) for v in prob.y_plan]

    # Collect all linear constraints
    first_rows = Tuple{Vector{Float64}, Float64, Float64}[]   # (row_z, rhs, slack_sign)
    second_rows = Tuple{Vector{Float64}, Vector{Float64}, Float64, Float64, Bool}[] # (row_z, row_y, rhs, slack_sign, parameterized)

    for (F, S) in JuMP.list_of_constraint_types(m)
        F == JuMP.AffExpr || continue
        for con in JuMP.all_constraints(m, F, S)
            co = JuMP.constraint_object(con)
            rz = zeros(Float64, n_z_orig)
            ry = zeros(Float64, n_y_orig)
            θ_offset = 0.0
            for (var, coef) in co.func.terms
                if haskey(z_idx, var)
                    rz[z_idx[var]] += coef
                elseif haskey(y_idx, var)
                    ry[y_idx[var]] += coef
                elseif var in θ_set
                    θ_offset += coef * JuMP.parameter_value(var)
                end
            end

            rhs_val, slack_sign = if S <: MOI.EqualTo
                (co.set.value - co.func.constant - θ_offset, 0.0)
            elseif S <: MOI.LessThan
                (co.set.upper - co.func.constant - θ_offset, 1.0)
            elseif S <: MOI.GreaterThan
                (co.set.lower - co.func.constant - θ_offset, -1.0)
            else
                continue
            end

            if any(!iszero, ry)
                parameterized = θ_offset != 0.0
                push!(second_rows, (rz, ry, rhs_val, slack_sign, parameterized))
            elseif any(!iszero, rz)
                push!(first_rows, (rz, rhs_val, slack_sign))
            end
        end
    end

    # Also include upper-bound constraints (z <= u_z, y <= u_y) as inequalities
    for (i, v) in enumerate(prob.z_plan)
        if JuMP.has_upper_bound(v)
            rz = zeros(Float64, n_z_orig); rz[i] = 1.0
            push!(first_rows, (rz, JuMP.upper_bound(v), 1.0))
        end
    end
    for (i, v) in enumerate(prob.y_plan)
        if JuMP.has_upper_bound(v)
            rz = zeros(Float64, n_z_orig)
            ry = zeros(Float64, n_y_orig); ry[i] = 1.0
            push!(second_rows, (rz, ry, JuMP.upper_bound(v), 1.0, false))
        end
    end

    # Build first-stage equality matrices A * z_ext = b
    n_z_slacks = count(r -> r[3] != 0.0, first_rows)
    append!(c_vec, zeros(Float64, n_z_slacks))
    A_mat = zeros(Float64, length(first_rows), n_z_orig + n_z_slacks)
    b_vec = zeros(Float64, length(first_rows))
    zs_col = n_z_orig + 1
    for (idx, (rz, rhs_v, s_sign)) in enumerate(first_rows)
        A_mat[idx, 1:n_z_orig] .= rz
        b_vec[idx] = rhs_v
        if s_sign != 0.0
            A_mat[idx, zs_col] = s_sign
            zs_col += 1
        end
    end

    # Ensure A_mat is non-empty for interior-point Schur complement
    if size(A_mat, 1) == 0
        A_mat = zeros(Float64, 1, length(c_vec) + 1)
        A_mat[1, end] = 1.0
        b_vec = [1.0]
        push!(c_vec, 0.0)
    end

    # Build second-stage equality matrices W * y_ext + T * z_ext = h
    n_y_slacks = count(r -> r[4] != 0.0, second_rows)
    append!(q_vec, zeros(Float64, n_y_slacks))
    W_mat = zeros(Float64, length(second_rows), n_y_orig + n_y_slacks)
    T_mat = zeros(Float64, length(second_rows), length(c_vec))
    h_vec = zeros(Float64, length(second_rows))
    h_param_indices = Int[]
    ys_col = n_y_orig + 1
    for (idx, (rz, ry, rhs_v, s_sign, parameterized)) in enumerate(second_rows)
        T_mat[idx, 1:n_z_orig] .= rz
        W_mat[idx, 1:n_y_orig] .= ry
        h_vec[idx] = rhs_v
        parameterized && push!(h_param_indices, idx)
        if s_sign != 0.0
            W_mat[idx, ys_col] = s_sign
            ys_col += 1
        end
    end

    return StandardFormTwoStageMatrices(
        A_mat, b_vec, c_vec, T_mat, W_mat, h_vec, q_vec,
        h_param_indices, Int[],
    )
end
