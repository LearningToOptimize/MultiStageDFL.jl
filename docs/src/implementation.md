
Architecture & Implementation

MultiStageDFL.jl is designed around zero-allocation model updates, custom ChainRulesCore.rrule differentiation layers, and optional GPU batched kernels.

1. Persistent ParametricOptInterface Models (src/problem.jl)

TwoStageDFLProblem wraps two persistent JuMP models parameterized with ParametricOptInterface.jl (POI):
1. plan_model: Holds POI parameters θ_plan representing the neural network's predicted scenario. Calling solve_plan!(prob, θ_hat) mutates θ_plan in place via JuMP.set_parameter_value, warm-starts the solver (HiGHS or Clarabel), and extracts (z*, y*, λ*, obj).
2. assess_model: Holds POI parameters z_assess (first-stage decision) and ξ_assess (realized scenario). During ExactDiffOptDFL or SmoothedDFL training, the subgradient with respect to z is read directly from JuMP.dual(ParameterRef(p)).

2. Custom ChainRulesCore.rrule Dispatch (src/methods.jl)

Each DFL method implements dfl_loss along with an analytical ChainRulesCore.rrule:
-FenchelYoungDFL: Calls solve_plan! once with HiGHS and returns grad_h = λ_pred .- λ_star.
-SPOPlusDFL: Calls solve_plan! at 2q̂ - q_true and q_true, returning grad_q = 2 .* (y_true .- y_spo).
-ExactDiffOptDFL & SmoothedDFL: Runs solve_plan!, evaluates solve_assess!, injects the outer cost subgradient into DiffOpt.ReverseVariablePrimal(), and calls DiffOpt.reverse_differentiate!.
-GPU Device Preservation: All rrule pullbacks accept CPU or GPU vectors (CuArray) and convert gradients back to the exact input device array type via _to_device.

3. Closed-Form Barrier Jacobians & GPU Extension (src/gpu_batch.jl, ext/MultiStageDFLExaModelsExt.jl)

For BatchedBarrierDFL, closed_form_barrier_vjp implements the exact Schur-complement KKT sensitivity equations (Proposition 2, Equations 35–40):
\(\frac{\partial \^{z}}{\partial r}=-\frac{1}{\mu }\Big[\>\mathrm{Diag}\>(\^{z}^{2})-\>\mathrm{Diag}\>(\^{z}^{2})A^{\top }\big(A\>\mathrm{Diag}\>(\^{z}^{2})A^{\top }\big)^{-1}A\>\mathrm{Diag}\>(\^{z}^{2})\Big],\)
\(S=\frac{1}{\mu }\~{W}\>\mathrm{Diag}\>(\^{y}^{2})\~{W}^{\top }-T\frac{\partial \^{z}}{\partial r}T^{\top },\)
\(\frac{\partial \^{z}_{\mu }^{\#}}{\partial \^{h}}=-\frac{\partial \^{z}}{\partial r}T^{\top }S^{-1},\qquad \frac{\partial \^{z}_{\mu }^{\#}}{\partial \^{q}}=-\frac{1}{\mu }\frac{\partial \^{z}}{\partial r}T^{\top }S^{-1}\~{W}\>\mathrm{Diag}\>(\^{y}^{2}).\)
When ExaModels and MadNLP are loaded in the user environment, ext/MultiStageDFLExaModelsExt.jl compiles a single batched barrier NLP across all mini-batch samples simultaneously on CUDABackend() or CPU().
