"""
    train_dfl!(nn, prob, dataset, method; epochs = 80, lr = 1e-3, batch_size = 1, reg_param = nothing, mats = nothing, verbose = true)

Use `finetune_epochs` to reserve the last epochs for zero-weight assessment at
the terminal planner coefficient. For an explicitly parameterized JuMP assessment
pass its `assessment_reg_param`; its initial value is restored after training.

Trains a `Flux` neural network `nn` (on CPU or GPU) on `dataset` using `method`.
When `method` is `SmoothedDFL` or `BatchedBarrierDFL`, automatically steps through
the continuation schedule `method.schedule`.
"""
function train_dfl!(
    nn,
    prob::TwoStageDFLProblem,
    dataset::SolverLabeledDataset,
    method::AbstractDFLMethod;
    kwargs...,
)
    columns = size(dataset.X, 2)
    all(M -> size(M, 2) == columns, (dataset.Z_star, dataset.Λ_star)) ||
        throw(DimensionMismatch("dataset label columns"))
    return _train_dfl!(nn, prob, dataset, method; kwargs...)
end

"""
    train_dfl!(nn, prob, X, Ξ, method::Union{ResidualSupportDFL,BatchedBarrierDFL}; kwargs...)

Train from raw context and realized scenario columns. Place the model and
both matrices on the selected backend. No offline labeling step is required.
"""
function train_dfl!(
    nn,
    prob::TwoStageDFLProblem,
    X::AbstractMatrix,
    Ξ::AbstractMatrix,
    method::Union{ResidualSupportDFL,BatchedBarrierDFL};
    kwargs...,
)
    return _train_dfl!(nn, prob, (; X, Ξ), method; kwargs...)
end

function _check_plan_regularizer(prob, method::SmoothedDFL, reg_param)
    method.regularizer in (:quadratic, :log_barrier) || throw(ArgumentError("unknown regularizer"))
    if reg_param isa JuMP.VariableRef
        JuMP.owner_model(reg_param) === prob.plan_model &&
        is_parameter(reg_param) &&
        reg_param ∉ prob.θ_plan ||
            throw(ArgumentError("expected a separate planning regularization parameter"))
    elseif method.regularizer === :log_barrier
        throw(ArgumentError("supply the parameter of a log-barrier planning objective"))
    elseif !(isnothing(reg_param) || reg_param isa Base.RefValue{Float64})
        throw(ArgumentError("invalid quadratic coefficient reference"))
    end
    return nothing
end

function _train_dfl!(
    nn,
    prob,
    dataset,
    method::AbstractDFLMethod;
    epochs::Int=80,
    lr::Real=1e-3,
    batch_size::Int=1,
    reg_param::Union{Nothing,JuMP.VariableRef,Base.RefValue{Float64}}=nothing,
    mats::Union{Nothing,StandardFormTwoStageMatrices}=nothing,
    assessment_reg_param::Union{Nothing,JuMP.VariableRef}=nothing,
    finetune_epochs::Int=0,
    verbose::Bool=true,
)
    if method isa ResidualSupportDFL
        prob === method.problem ||
            throw(ArgumentError("method was prepared for a different problem"))
    end
    opt_state = setup(Adam(Float32(lr)), nn)
    n_samples = size(dataset.X, 2)

    schedule = (method isa SmoothedDFL || method isa BatchedBarrierDFL) ? method.schedule : [0.0]
    epochs > 0 && batch_size > 0 && n_samples > 0 ||
        throw(ArgumentError("positive epochs, batch size and sample count required"))
    size(dataset.Ξ, 2) == n_samples || throw(DimensionMismatch("dataset columns"))
    0 <= finetune_epochs < epochs || throw(ArgumentError("finetune_epochs must be in 0:epochs-1"))
    continuation_epochs = epochs - finetune_epochs
    if !isnothing(assessment_reg_param)
        method isa Union{SmoothedDFL,BatchedBarrierDFL} &&
        !(method isa BatchedBarrierDFL && !isnothing(method.assessment)) &&
        JuMP.owner_model(assessment_reg_param) === prob.assess_model &&
        is_parameter(assessment_reg_param) &&
        assessment_reg_param ∉ [prob.z_assess; prob.ξ_assess] ||
            throw(ArgumentError("expected a separate smoothing parameter on the JuMP assessment"))
    end
    if method isa Union{SmoothedDFL,BatchedBarrierDFL}
        !isempty(schedule) && all(x -> isfinite(x) && x > 0, schedule) ||
            throw(ArgumentError("expected positive finite continuation parameters"))
        continuation_epochs >= length(schedule) ||
            throw(ArgumentError("each continuation stage requires an epoch"))
    elseif finetune_epochs > 0
        throw(ArgumentError("fine tuning requires a regularized planner"))
    end
    if method isa BatchedBarrierDFL && isnothing(mats)
        mats = extract_standard_form(prob; target=method.target)
    end
    method isa SmoothedDFL && _check_plan_regularizer(prob, method, reg_param)
    vars = [prob.z_plan; prob.y_plan]
    automatic_qp = method isa SmoothedDFL && !(reg_param isa JuMP.VariableRef)
    base_obj = objective_function(prob.plan_model)
    if automatic_qp
        if reg_param isa Base.RefValue && base_obj isa JuMP.QuadExpr
            base_obj = base_obj - reg_param[] * sum(v^2 for v in vars)
        end
    end
    matched_mats = if method isa BatchedBarrierDFL && method.assessment === :matched
        _matched_matrices(prob, mats)
    else
        nothing
    end
    previous_weight =
        isnothing(assessment_reg_param) ? nothing : parameter_value(assessment_reg_param)
    current_epoch = 0
    try
        for (stage, μ_val) in enumerate(schedule)
            if method isa SmoothedDFL && reg_param isa JuMP.VariableRef
                JuMP.set_parameter_value(reg_param, Float64(μ_val))
            elseif automatic_qp
                @objective(prob.plan_model, Min, base_obj + μ_val * sum(v^2 for v in vars))
                reg_param isa Base.RefValue && (reg_param[] = μ_val)
            end
            stage_epochs =
                div(continuation_epochs, length(schedule)) +
                (stage <= rem(continuation_epochs, length(schedule)))
            stage == length(schedule) && (stage_epochs += finetune_epochs)
            for _ in 1:stage_epochs
                current_epoch += 1
                assessment_weight = current_epoch <= continuation_epochs ? μ_val : 0.0
                isnothing(assessment_reg_param) ||
                    JuMP.set_parameter_value(assessment_reg_param, assessment_weight)
                perm = randperm(n_samples)
                epoch_loss = 0.0f0

                for batch_start in 1:batch_size:n_samples
                    batch_idx = perm[batch_start:min(batch_start + batch_size - 1, n_samples)]
                    X_b = dataset.X[:, batch_idx]

                    loss, grads = withgradient(nn) do model
                        Θ_hat = model(X_b)
                        if method isa ResidualSupportDFL
                            return residual_support_loss(method, Θ_hat, dataset.Ξ[:, batch_idx])
                        elseif method isa BatchedBarrierDFL
                            return batched_barrier_loss(
                                method,
                                prob,
                                mats,
                                Θ_hat,
                                dataset.Ξ[:, batch_idx],
                                μ_val;
                                assessment_weight,
                                matched_mats,
                            )
                        else
                            total_l = zero(eltype(Θ_hat))
                            for (col, sample_i) in enumerate(batch_idx)
                                total_l += dfl_loss(
                                    method,
                                    prob,
                                    view(Θ_hat, :, col),
                                    view(dataset.Ξ, :, sample_i),
                                    view(dataset.Z_star, :, sample_i),
                                    view(dataset.Λ_star, :, sample_i),
                                )
                            end
                            return total_l / length(batch_idx)
                        end
                    end

                    update!(opt_state, nn, grads[1])
                    epoch_loss += loss * length(batch_idx)
                end

                if verbose && (current_epoch % 20 == 0 || current_epoch == 1)
                    println(
                        "Epoch $current_epoch/$epochs | Loss: $(round(epoch_loss / n_samples, digits=4))",
                    )
                end
            end
        end

    finally
        isnothing(assessment_reg_param) ||
            JuMP.set_parameter_value(assessment_reg_param, previous_weight)
        if automatic_qp && isnothing(reg_param)
            JuMP.set_objective_function(prob.plan_model, base_obj)
        end
    end
    return nn
end

"""
    predict_policy(nn, prob::TwoStageDFLProblem, x::AbstractVector)

Predicts a synthetic scenario `θ̂ = nn(x)` and solves `prob.plan_model` to return
the induced first-stage policy `ẑ`. Pass `method` to use its terminal regularizer.
For a batched barrier planner, pass the same `mats` used in training. For a
regularized JuMP objective, pass the same `reg_param` convention as in training.
"""
function predict_policy(
    nn, prob::TwoStageDFLProblem, x::AbstractVector; method=nothing, mats=nothing, reg_param=nothing
)
    Θ = nn(reshape(x, :, 1))
    if method isa Union{SmoothedDFL,BatchedBarrierDFL}
        isempty(method.schedule) && throw(ArgumentError("empty inference schedule"))
        μ = last(method.schedule)
        isfinite(μ) && μ > 0 || throw(ArgumentError("expected positive terminal smoothing"))
        if method isa BatchedBarrierDFL
            isnothing(reg_param) ||
                throw(ArgumentError("batched inference uses the terminal schedule weight"))
            m = isnothing(mats) ? extract_standard_form(prob; target=method.target) : mats
            return vec(_barrier_decisions(method, m, Θ, μ, length(prob.z_plan)))
        end
        isnothing(mats) || throw(ArgumentError("canonical matrices require BatchedBarrierDFL"))
        _check_plan_regularizer(prob, method, reg_param)
        forecast = vec(Array(Θ))
        if reg_param isa JuMP.VariableRef
            old = parameter_value(reg_param)
            try
                JuMP.set_parameter_value(reg_param, μ)
                return first(solve_plan!(prob, forecast))
            finally
                JuMP.set_parameter_value(reg_param, old)
            end
        end
        original = objective_function(prob.plan_model)
        penalty = sum(v^2 for v in [prob.z_plan; prob.y_plan])
        old = isnothing(reg_param) || !(original isa JuMP.QuadExpr) ? 0.0 : reg_param[]
        try
            @objective(prob.plan_model, Min, original + (μ - old) * penalty)
            return first(solve_plan!(prob, forecast))
        finally
            JuMP.set_objective_function(prob.plan_model, original)
        end
    end
    isnothing(method) && isnothing(mats) && isnothing(reg_param) ||
        throw(ArgumentError("expected a regularized inference method"))
    θ_hat = vec(Array(Θ))
    z_hat, _, _, _ = solve_plan!(prob, θ_hat)
    return z_hat
end

"""
    evaluate_regret(nn, prob::TwoStageDFLProblem, X_test, eval_scenarios, oracle_costs)

Computes mean Monte Carlo test relative regret (%) and standard error across
`eval_scenarios` (`n_scen × batch_size × n_batches × n_test`) against precomputed
extensive-form `oracle_costs` (`n_batches × n_test`). Policy keywords are
forwarded to `predict_policy`; scoring always uses the supplied assessment model.
"""
function evaluate_regret(
    nn,
    prob::TwoStageDFLProblem,
    X_test::AbstractMatrix,
    eval_scenarios::AbstractArray{<:Real,4},
    oracle_costs::AbstractMatrix{<:Real};
    policy_kwargs...,
)
    _, _, n_batches, n_test = size(eval_scenarios)
    regrets = zeros(Float64, n_test)
    oracle = Array(oracle_costs)

    for ctx in 1:n_test
        z_hat = Array(predict_policy(nn, prob, view(X_test, :, ctx); policy_kwargs...))
        ctx_reg = 0.0
        for b in 1:n_batches
            scenarios = Array(view(eval_scenarios, :, :, b, ctx))
            F_hat = mean(ξ -> solve_assess!(prob, z_hat, ξ), eachcol(scenarios))
            F_star = oracle[b, ctx]
            iszero(F_star) &&
                throw(DomainError(F_star, "relative regret requires a nonzero oracle cost"))
            ctx_reg += 100.0 * (F_hat - F_star) / abs(F_star)
        end
        regrets[ctx] = ctx_reg / n_batches
    end

    return mean(regrets), std(regrets) / sqrt(n_test)
end
