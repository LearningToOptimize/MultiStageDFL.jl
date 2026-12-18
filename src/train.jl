function train_dfl!(
    nn,
    prob::TwoStageDFLProblem,
    dataset::SolverLabeledDataset,
    method::AbstractDFLMethod;
    epochs::Int = 80,
    lr::Real = 1e-3,
    batch_size::Int = 1,
    reg_param::Union{Nothing, JuMP.VariableRef} = nothing,
    mats::Union{Nothing, StandardFormTwoStageMatrices} = nothing,
    verbose::Bool = true,
)
    opt_state = Flux.setup(Flux.Adam(Float32(lr)), nn)
    n_samples = size(dataset.X, 2)

    schedule = if method isa SmoothedDFL
        method.schedule
    elseif method isa BatchedBarrierDFL
        method.schedule
    else
        [0.0]
    end
    epochs_per_stage = max(1, cld(epochs, length(schedule)))

    current_epoch = 0
    for μ_val in schedule
        if reg_param !== nothing
            JuMP.set_parameter_value(reg_param, Float64(μ_val))
        end
        if method isa BatchedBarrierDFL
            method.μ_current = Float64(μ_val)
        end

        for _ in 1:epochs_per_stage
            current_epoch += 1
            current_epoch > epochs && break

            perm = randperm(n_samples)
            epoch_loss = 0.0f0

            for batch_start in 1:batch_size:n_samples
                batch_idx = perm[batch_start:min(batch_start + batch_size - 1, n_samples)]
                X_b = dataset.X[:, batch_idx]

                loss, grads = Flux.withgradient(nn) do model
                    Θ_hat = model(X_b)
                    if method isa BatchedBarrierDFL
                        return batched_dfl_loss(method, prob, Θ_hat, dataset.Ξ[:, batch_idx], mats)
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

                Flux.update!(opt_state, nn, grads[1])
                epoch_loss += loss * length(batch_idx)
            end

            if verbose && (current_epoch % 20 == 0 || current_epoch == 1)
                println("Epoch $current_epoch/$epochs | Loss: $(round(epoch_loss / n_samples, digits=4))")
            end
        end
    end

    return nn
end

function predict_policy(nn, prob::TwoStageDFLProblem, x::AbstractVector)
    θ_hat = Array(nn(reshape(x, :, 1)))[:, 1]
    z_hat, _, _, _ = solve_plan!(prob, θ_hat)
    return z_hat
end

function evaluate_regret(
    nn,
    prob::TwoStageDFLProblem,
    X_test_std::AbstractMatrix,
    eval_scenarios::Array{Float64, 4},
    oracle_costs::Matrix{Float64},
)
    n_test = size(X_test_std, 2)
    _, batch_size, n_batches, _ = size(eval_scenarios)
    regrets = Float64[]

    for ctx in 1:n_test
        z_hat = predict_policy(nn, prob, view(X_test_std, :, ctx))
        ctx_reg = 0.0
        for b in 1:n_batches
            F_hat = mean(
                solve_assess!(prob, z_hat, view(eval_scenarios, :, s, b, ctx))
                for s in 1:batch_size
            )
            F_star = oracle_costs[b, ctx]
            ctx_reg += 100.0 * (F_hat - F_star) / abs(F_star)
        end
        push!(regrets, ctx_reg / n_batches)
    end
    return mean(regrets), std(regrets) / sqrt(length(regrets))
end
