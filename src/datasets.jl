"""
SolverLabeledDataset
Column-major container storing context features X (n_features × n_samples),
realized scenarios Ξ, offline optimal policies Z_star, and target recourse
dual multipliers Λ_star.
"""
struct SolverLabeledDataset{
    TX<:AbstractMatrix,
    TΞ<:AbstractMatrix,
    TZ<:AbstractMatrix,
    TΛ<:AbstractMatrix,
}
    X::TX
    Ξ::TΞ
    Z_star::TZ
    Λ_star::TΛ
end
"""
build_labeled_dataset(prob::TwoStageDFLProblem, X::AbstractMatrix, Ξ::AbstractMatrix; k::Int = 1)
Precomputes offline target primal-dual pairs (z_i*, λ̄(x_i)) using k-nearest
neighbors in feature space X.
"""
function build_labeled_dataset(
    prob::TwoStageDFLProblem,
    X::AbstractMatrix,
    Ξ::AbstractMatrix;
    k::Int = 1,
)
    X_cpu, Ξ_cpu = Array(X), Array(Ξ)
    N = size(X, 2)
    k > 0 && N > 0 || throw(ArgumentError("k and sample count must be positive"))
    size(Ξ) == (length(prob.θ_plan), N) ||
        throw(DimensionMismatch("expected one planning scenario per context"))
    m = extract_standard_form(prob; target = :hq)
    h0, q0, H, Q = _forecast_maps(m, :hq, size(Ξ, 1))
    has_labels = !isempty(prob.h_plan_cons)
    has_labels &&
        any(!iszero, Q) &&
        throw(ArgumentError("dual labels require RHS-only forecasts"))
    Z_star = zeros(Float32, length(prob.z_plan), N)
    Λ_star = zeros(Float32, has_labels ? size(Ξ, 1) : 0, N)
    count = min(k, N)
    model = Model(() -> POI.Optimizer(HiGHS.Optimizer))
    set_silent(model)
    @variable(model, z[1:length(m.c)] >= 0)
    @variable(model, y[1:length(q0), 1:count] >= 0)
    @variable(model, rhs[i=1:length(h0), 1:count] in JuMP.Parameter(h0[i]))
    @constraint(model, m.A * z .== m.b)
    rows = [@constraint(model, m.T*z + m.W*y[:, s] .== rhs[:, s]) for s = 1:count]
    @objective(model, Min, dot(m.c, z) + sum(dot(q0, y[:, s]) for s = 1:count) / count)
    for i = 1:N
        dists = [norm(X_cpu[:, i] - X_cpu[:, j]) for j = 1:N]
        neighbors = partialsortperm(dists, 1:count)
        scenarios = Ξ_cpu[:, neighbors]
        h = h0 .+ H * scenarios
        q = q0 .+ Q * scenarios
        JuMP.set_parameter_value.(rhs, h)
        for row in m.q_param_indices, sample = 1:count
            JuMP.set_objective_coefficient(model, y[row, sample], q[row, sample] / count)
        end
        _solve_checked!(model; duals = has_labels)
        Z_star[:, i] .= (value.(z)+m.z_shift)[1:length(prob.z_plan)]
        if has_labels
            # Each block dual already includes its probability in the extensive form.
            Λ_star[:, i] .= H' * sum(dual.(row) for row in rows)
        end
    end
    return SolverLabeledDataset(X, Ξ, Z_star, Λ_star)
end
