"""
    train_dfl!(nn, prob, dataset, method; epochs = 80, lr = 1e-3, batch_size = 1, reg_param = nothing, mats = nothing, verbose = true)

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
    train_dfl!(nn, prob, X, Ξ, method::ResidualSupportDFL; kwargs...)

Train from raw context and realized RHS parameter columns. Place the model and
both matrices on the selected backend. No offline labeling step is required.
"""
function train_dfl!(
    nn,
    prob::TwoStageDFLProblem,
    X::AbstractMatrix,
    Ξ::AbstractMatrix,
    method::ResidualSupportDFL;
    kwargs...,
)
    return _train_dfl!(nn, prob, (; X, Ξ), method; kwargs...)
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
    if method isa Union{SmoothedDFL,BatchedBarrierDFL}
        !isempty(schedule) && all(x -> isfinite(x) && x > 0, schedule) ||
            throw(ArgumentError("expected positive finite continuation parameters"))
        epochs >= length(schedule) ||
            throw(ArgumentError("each continuation stage requires an epoch"))
    end
    if method isa BatchedBarrierDFL && isnothing(mats)
        mats = extract_standard_form(prob; target=method.target)
    end
    if method isa SmoothedDFL
        method.regularizer in (:quadratic, :log_barrier) ||
            throw(ArgumentError("unknown regularizer"))
        method.regularizer == :log_barrier &&
            !(reg_param isa JuMP.VariableRef) &&
            throw(ArgumentError("supply the parameter of a log-barrier planning objective"))
    end
    vars = [prob.z_plan; prob.y_plan]
    automatic_qp = method isa SmoothedDFL && !(reg_param isa JuMP.VariableRef)
    base_obj = objective_function(prob.plan_model)
    if automatic_qp
        if reg_param isa Base.RefValue && base_obj isa JuMP.QuadExpr
            base_obj = base_obj - reg_param[] * sum(v^2 for v in vars)
        end
    end
    current_epoch = 0
    try
        for (stage, μ_val) in enumerate(schedule)
            if method isa SmoothedDFL && reg_param isa JuMP.VariableRef
                JuMP.set_parameter_value(reg_param, Float64(μ_val))
            elseif automatic_qp
                @objective(prob.plan_model, Min, base_obj + μ_val * sum(v^2 for v in vars))
                reg_param isa Base.RefValue && (reg_param[] = μ_val)
            end
            stage_epochs = div(epochs, length(schedule)) + (stage <= rem(epochs, length(schedule)))
            for _ in 1:stage_epochs
                current_epoch += 1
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
                                method, prob, mats, Θ_hat, dataset.Ξ[:, batch_idx], μ_val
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
        if automatic_qp && isnothing(reg_param)
            JuMP.set_objective_function(prob.plan_model, base_obj)
        end
    end
    return nn
end

"""
    predict_policy(nn, prob::TwoStageDFLProblem, x::AbstractVector)

Predicts a synthetic scenario `θ̂ = nn(x)` and solves `prob.plan_model` to return
the induced first-stage policy `ẑ`.
"""
function predict_policy(nn, prob::TwoStageDFLProblem, x::AbstractVector)
    θ_hat = Array(nn(reshape(x, :, 1)))[:, 1]
    z_hat, _, _, _ = solve_plan!(prob, θ_hat)
    return z_hat
end

"""
    evaluate_regret(nn, prob::TwoStageDFLProblem, X_test, eval_scenarios, oracle_costs)

Computes mean Monte Carlo test relative regret (%) and standard error across
`eval_scenarios` (`n_scen × batch_size × n_batches × n_test`) against precomputed
extensive-form `oracle_costs` (`n_batches × n_test`).
"""
function evaluate_regret(
    nn,
    prob::TwoStageDFLProblem,
    X_test::AbstractMatrix,
    eval_scenarios::AbstractArray{<:Real,4},
    oracle_costs::AbstractMatrix{<:Real},
)
    _, batch_size, n_batches, n_test = size(eval_scenarios)
    regrets = zeros(Float64, n_test)

    for ctx in 1:n_test
        z_hat = predict_policy(nn, prob, view(X_test, :, ctx))
        ctx_reg = 0.0
        for b in 1:n_batches
            F_hat = mean(
                solve_assess!(prob, z_hat, view(eval_scenarios, :, s, b, ctx)) for s in 1:batch_size
            )
            F_star = oracle_costs[b, ctx]
            iszero(F_star) &&
                throw(DomainError(F_star, "relative regret requires a nonzero oracle cost"))
            ctx_reg += 100.0 * (F_hat - F_star) / abs(F_star)
        end
        regrets[ctx] = ctx_reg / n_batches
    end

    return mean(regrets), std(regrets) / sqrt(n_test)
end
