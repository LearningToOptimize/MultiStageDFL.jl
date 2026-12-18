"""
SolverLabeledDataset
Column-major container storing context features X (n_features × n_samples),
realized scenarios Ξ, offline optimal policies Z_star, and target recourse
dual multipliers Λ_star.
"""
struct SolverLabeledDataset{TX<:AbstractMatrix, TΞ<:AbstractMatrix, TZ<:AbstractMatrix, TΛ<:AbstractMatrix}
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
X_cpu = Array(X)
Ξ_cpu = Array(Ξ)
n_samples = size(X_cpu, 2)
n_z = length(prob.z_plan)
n_h = length(prob.h_plan_cons)
Z_star = zeros(Float32, n_z, n_samples)
Λ_star = zeros(Float32, n_h, n_samples)
for i in 1:n_samples
dists = [norm(X_cpu[:, i] - X_cpu[:, j]) for j in 1:n_samples]
nbrs = partialsortperm(dists, 1:min(k, n_samples))
z_acc = zeros(Float64, n_z)
λ_acc = zeros(Float64, n_h)
for nbr in nbrs
z_v, _, λ_v, _ = solve_plan!(prob, Ξ_cpu[:, nbr])
z_acc .+= z_v
if !isempty(λ_v)
λ_acc .+= λ_v
end
end
Z_star[:, i] .= Float32.(z_acc ./ length(nbrs))
if n_h > 0
Λ_star[:, i] .= Float32.(λ_acc ./ length(nbrs))
end
end
return SolverLabeledDataset(X, Ξ, Z_star, Λ_star)
end
