# Mathematical foundations

## Planning and assessment

Fix a context. Scenario ``s`` occurs with probability ``p_s``. The stochastic LP is

```math
\min_{z\ge0,\,Az=b}\ c^\top z+\sum_s p_s Q_s(z),\qquad
Q_s(z)=\min_{y_s\ge0}\{q_s^\top y_s: W_sy_s=h_s-Tz\}.
```

The common decision ``z\in\mathbb R^{n_1}`` precedes observation of the scenario.
The recourse decision has length ``n_2``. Matrix ``A`` has shape ``m_1\times n_1``,
``T`` has shape ``m_2\times n_1`` and ``W_s`` has shape ``m_2\times n_2``.
The generator supplies a single forecast to a planning LP. Assessment fixes its
first-stage decision and solves recourse under a realized scenario.

Assume finite attained primal and dual optima. Using unrestricted multipliers on
``b-Az`` and ``h-Tz-Wy``, minimization of the Lagrangian over nonnegative variables
yields the dual feasible set
```math
D=\{(\eta,\lambda): A^\top\eta+T^\top\lambda\le c,\ W^\top\lambda\le q\}.
```
Complementarity at the shared stochastic optimum gives compatible multipliers with
```math
0\le z^*\perp c-A^\top\eta-T^\top\bar\lambda\ge0,\qquad
\bar\lambda=\sum_s p_s\lambda_s.
```
The extensive-form row dual is ``p_s\lambda_s`` when the objective is weighted
and the row is unscaled. For a general conditional distribution, replacing sums
by expectations requires measurable integrable selections and interchange of
subdifferentiation and expectation.

## Single-scenario representability

Fix synthetic ``W,h`` admitting recourse at ``z^*``. Taking
``\hat q=W^\top\bar\lambda`` makes all recourse reduced costs zero. The
first-stage certificate and a feasible recourse then satisfy synthetic KKT.
Alternatively, if ``W^\top\bar\lambda\le\hat q``, choose ``\hat h=Tz^*`` and
``y=0``. Both constructions establish membership in an optimal face. Admissible
forecast ranges must include the constructed data, and a solver may select a
different decision on a tied face. [Hornewall, Homem-de-Mello and Leclère](https://openreview.net/forum?id=dPKq7jP43J)

## RHS support loss

Fix costs and matrices. Strong duality gives
``V(h)=\max_D b^\top\eta+h^\top\lambda``. Evaluating an optimal dual at a new
RHS gives a supporting affine lower bound. For ``h=h_0+H\theta`` and target
``t`` in forecast coordinates, the implemented loss and a subgradient are
```math
L(\theta;t)=V(h_0+H\theta)-\theta^\top t,\qquad g=H^\top\lambda-t.
```
The target-only conjugate term of the normalized Fenchel–Young gap is omitted.
Values can be negative. Stationarity matches a target to a member of the value
subdifferential. This need not identify a policy. For instance, with
``0\le z\le1``, first-stage cost ``2z`` and recourse ``3(h-z)_+``, every
``0<h<1`` has slope two and a different optimal decision ``z=h``.

## Residual support from context–scenario pairs

Fix a context and suppose the realized LP and the planner share ``A,b,c,T,W,q``.
Only the right-hand side varies. Write ``Z=\{z\ge0:Az=b\}`` and use canonical
(nonnegative, shifted) decision coordinates. For coupling-row values
``r\in\mathbb R^{m_2}`` define
```math
\rho(r)=\min_{v\ge0,\,Wv=r} q^\top v
       =\max_{W^\top\nu\le q} \nu^\top r,\qquad
V(u)=\min_{z\in Z} c^\top z+\rho(u-Tz).
```
The second expression for ``\rho`` follows from LP duality. Assume finite
attained optima at the arguments used below. A feasible realization and a
feasible forecast can still have an infeasible signed difference. For example,
``W=[1]`` allows positive demands but cannot serve a negative error.

For predicted RHS ``u`` and observed RHS ``h`` use the sample loss
```math
L(u,h)=V(u)+\rho(h-u).
```

For the original formulation and theoretical analysis of the support surrogate,
see Hornewall et al. (2026, in preparation).

Take any planning optimizer ``z_u``. Adding feasible recourse vectors for
``u-Tz_u`` and ``h-u`` gives a feasible vector for ``h-Tz_u``. Adding two
optimal recourse vectors therefore gives
```math
c^\top z_u+\rho(h-Tz_u)
\le c^\top z_u+\rho(u-Tz_u)+\rho(h-u)=L(u,h).
```
The loss is an upper bound in **cost units**. Subtracting a common
forecast-independent benchmark gives the corresponding regret bound.

### Calibration for reachable forecasts

Let ``F(z)=c^\top z+\mathbb E[\rho(h-Tz)\mid x]`` have an optimizer ``z^*``,
with finite conditional expectations. Suppose the allowed forecast set contains
``u^*=Tz^*``. Since ``\rho(0)=0`` (finite homogeneous recourse),
using ``z^*`` in its planning LP gives ``V(u^*)\le c^\top z^*``. Consequently
```math
F(z^*)\le F(z_u)\le\mathbb E[L(u,h)\mid x],\qquad
\mathbb E[L(u^*,h)\mid x]\le F(z^*).
```
The minimum expected bound equals the optimal conditional cost. Excess
surrogate risk bounds excess decision cost with constant one. Every minimizing
forecast induces an optimal decision, including under planning ties. This
certificate requires reachability of the **full canonical RHS**, including
fixed coupling rows. With restricted outputs the sample bound still holds
wherever finite, but tightness needs a separate argument. A shared network
must also be able to realize suitable forecasts across contexts.

### Forecast and observation subgradients

The planning dual gives ``V(u)=\max_{(\eta,\lambda)\in D}(b^\top\eta+u^\top\lambda)``.
Each optimal pair supplies a supporting affine function with slope ``\lambda``.
Likewise an optimal residual dual ``\nu`` supports ``\rho`` at ``h-u``. Adding
the two supporting inequalities proves convexity and gives a subgradient for
any such choices. In coordinates ``u=h_0+H\theta``, ``h=h_0+H\xi`` with
``H\in\mathbb R^{m_2\times d}``, the two partial subgradients are
```math
g_\theta=H^\top(\lambda-\nu),\qquad g_\xi=H^\top\nu.
```
The intercept cancels from the error. A constant objective shift enters the
planning value once. A mean over ``B`` columns scales each gradient by ``1/B``.
At a kink several duals can be optimal. On a convex forecast domain the convex
first-order condition is sufficient for global optimality (include the normal
cone for constrained forecasts). This conclusion follows directly from convexity.
Stationarity in nonlinear network weights has no such guarantee. If ``W`` or
``q`` varies with the realization, the two recourse vectors may use different
technology or prices. The addition argument and calibration proof require a
common recourse support function. For example, fix the decision at zero, let
``W=[1]``, forecast zero and observe one. A planning unit price of 1 gives a
residual loss of 1, while a realized unit price of 3 gives a cost of 3. An
extension to random prices or technology needs an additional bound on realized
recourse costs and a separate calibration argument.

### Comparison with offline FY labels

Consider inventory with cost ``z+3(h-z)_+`` and ``z\ge0``. For positive forecasts
the planner orders ``z=u`` and ``V(u)=u``. With observations ``1,1,3,3,3`` the
shared stochastic order is 3. First-stage stationarity gives an average
compatible recourse dual of 1. The offline FY loss is therefore zero at every
positive forecast. The residual loss is ``u+3(h-u)_+`` and equals the assessed
cost in this example.

| Forecast | Mean offline FY loss | Mean residual loss | Expected cost above optimum |
|---|---:|---:|---:|
| 1 | 0 | 4.6 | 1.6 |
| 2 | 0 | 3.8 | 0.8 |
| 3 | 0 | 3.0 | 0.0 |

FY can reuse existing dual labels across runs and needs only a planning LP
during an update. It can also apply when signed forecast errors have infeasible
recourse. Residual support avoids estimating conditional dual targets and prices
a second recourse block per observation. The example demonstrates different
minimizers on one problem. Runtime and out-of-sample regret depend on the model,
solver, hardware and data.

### Held-out inventory results

In a seeded CPU run, residual support achieved mean held-out decision regret
of **0.00122 cost units**, compared with **1.20000** for offline FY. Both
methods started from the same constant order of 2 and saw the same minibatches.

| Method | Mean held-out regret (cost units) | Setup (s) | Training (s) | Setup + training (s) |
|---|---:|---:|---:|---:|
| Offline FY (`k=5`) | 1.20000 | 0.011 | 0.776 | 0.787 |
| Residual support | 0.00122 | 0.046 | 0.177 | 0.224 |

At context ``x``, demand is ``x+1`` with probability 0.4 and ``x+3`` with
probability 0.6. Each of five training contexts (0, 0.25, 0.5, 0.75, 1)
has two low and three high observations. The four held-out contexts are the
midpoints between adjacent training contexts. The conditional optimum orders
``x+3``. For each held-out context the benchmark solves both realized recourse
problems, averages their costs with the stated probabilities, and subtracts the
conditional optimum cost. The table reports the mean across the four contexts.

With five neighbors per training context, FY receives a target slope of 1
at every sample. Its initial positive forecast already has that slope. Residual
support distinguishes the low and high observations and learns an order close
to the conditional optimum. This example isolates the effect of a flat FY loss.
It measures one small LP on one split.

To reproduce the comparison, run from the repository root:

```sh
julia --project=. examples/residual_support_comparison.jl
```

The default run uses a single affine Flux layer, 35 epochs of Adam with learning
rate 0.03, batch size 5 and shuffle seed 123. Setup includes either the complete
FY labeling pass or construction of the residual LP workspace. Timings follow
one warm-up epoch per method and exclude held-out evaluation. They vary with
hardware and solver versions.

## Cost support loss

Assume a fixed feasible set, objective ``c^\top z+q^\top y`` and a direct cost
forecast for every component of ``y`` in declaration order. Both true and reflected
costs must have finite attained optima. Apply SPO+ to full costs ``(c,q)``
and ``(c,\hat q)``. For ``r=2\hat q-q`` the reflected first-stage cost remains
``c``. Substituting ``V(q)=c^\top z^*+q^\top y^*`` yields
```math
-V(r)+2c^\top z^*+2\hat q^\top y^*-V(q)
=V(q)-V(r)+2(\hat q-q)^\top y^* .
```
The negative of the concave minimum value is convex. Applying its supporting
inequality at a reflected optimizer gives the subgradient ``2(y^*-y_r)``. The
loss is zero at a perfect prediction, including with nonzero first-stage cost.
[Elmachtoub and Grigas](https://arxiv.org/abs/1710.08005)

## Barrier sensitivities

In canonical coordinates ``u=(z,y)`` add ``-\mu\sum_i\log u_i`` to the planning
objective. Assume ``\mu>0``, an attained positive solution and full row rank of
the equality matrix ``B`` with row blocks ``[T\ W]`` and ``[A\ 0]``.
The barrier Hessian is ``D=\mu\operatorname{diag}(u^{-2})``. Differentiate
stationarity using multipliers on ``Bu-(h,b)`` and differentiate feasibility:
```math
K\binom{du}{d\nu}=\binom{-(0,dq)}{(dh,0)},\qquad
K=\begin{bmatrix}D&B^\top\\B&0\end{bmatrix}.
```
These multipliers have the opposite sign to the support-function duals.
For realized cost ``C=c^\top z+Q(z,\xi)``, the seed is ``g=c+\partial_z Q``.
Solve ``K(a_z,a_y,a_h,a_b)^\top=(g,0,0,0)^\top``. By symmetry the RHS
cotangent is ``a_h`` and the cost cotangent is ``-a_y``. Under affine forecast maps
``h=h_0+H\theta,\ q=q_0+R\theta`` the cotangent is ``H^\top a_h-R^\top a_y``.
A batch mean divides each column by its sample count.

Equivalently, set ``D_z=\operatorname{diag}(z^2)/\mu`` and
``D_y=\operatorname{diag}(y^2)/\mu``. Eliminating the first-stage equalities gives
``P=D_z-D_zA^\top(AD_zA^\top)^{-1}AD_z`` and ``dz=-PT^\top d\nu_h``.
Substitute ``dy=-D_y(dq+W^\top d\nu_h)`` into coupling feasibility to obtain
```math
S=WD_yW^\top+TPT^\top,\qquad J_h=PT^\top S^{-1},\qquad J_q=J_hWD_y .
```
The public barrier VJP and batch pullback eliminate the primal block on the planning device. For the
seed ``r=(g,0)`` padded with zeros for canonical slacks, let ``M=D^{-1}``.
The first block equation gives ``a=M(r-B^\top v)``. Substitution in
``Ba=0`` gives ``(BMB^\top)v=BMr``. Positive primal coordinates and full
row rank of ``B`` make this matrix positive definite, so its Cholesky factor
determines ``v``. The first coupling components of ``v`` give the RHS
cotangent and the negative recourse components of ``a`` give the cost
cotangent. Forming the Schur complement can magnify conditioning problems,
especially in single precision as the barrier weight decreases.

For an LP a
stable nondegenerate basis gives a local derivative. Ties can destroy
differentiability, and quadratic regularization can preserve active-set
plateaus. Continuation changes the planning layer. Componentwise invexity
results for a matching barrier-smoothed expected outer objective do not
automatically apply to realized-cost assessment or to network weights.

### Matching the training objective to the planning barrier

Two valid objectives serve different purposes. Physical assessment evaluates
the unregularized realized recourse at the barrier decision. Matched assessment
uses the same positive coefficient in planning and in the realized value
```math
G_\mu(z,\xi)=c^\top z-\mu\sum_i\log z_i+
   \min_{Wy=h(\xi)-Tz,\ y>0}
      \left(q(\xi)^\top y-\mu\sum_j\log y_j\right).
```
These log terms use **canonical** positive coordinates, including slacks and
lower-bound shifts. The optimizer in the minimum is the realized recourse
decision at the planned first stage. Evaluating a penalty on the synthetic
recourse decision gives a different objective. With multiplier ``\lambda`` on
``h-Tz-Wy``, the envelope gradient in the first-stage coordinates is
``c-\mu/z-T^\top\lambda``. Equivalently, fix the full first-stage decision by
extra equalities in the realized LP. Their RHS multipliers give this gradient
directly. For an affine RHS and cost map, the value pullback is
``H^\top\lambda+Q^\top(y+y_{\rm shift})``, including the fixing rows in ``H``.
The planning adjoint then maps this seed back to the synthetic forecast.
The same reasoning with a squared-norm penalty gives a direct term
``2\rho z`` for quadratic smoothing, subject to differentiability of the value.

At deployment the terminal coefficient specifies a policy selection rule. For
``z+y=h>0`` and equal unit costs the exact LP has an optimal segment, while
every positive symmetric log-barrier coefficient selects ``z=y=h/2``.
Comparing deployed policies therefore requires recording the inference
coefficient and evaluating both decisions at the original physical cost.

### Checking the derivative numerically

A centered difference of two independently solved planning problems has a
truncation error of order ``ε^2`` at a smooth solution. An absolute error
``δ`` in either evaluated scalar can add an error of order ``δ/ε`` to the
difference. The Clarabel fixture in `test/runtests.jl` illustrates this tradeoff.
On Julia 1.12.5 with Clarabel 0.11.1, increasing the step from
``10^{-5}`` to ``10^{-4}`` reduced the maximum RHS error from
``1.73\times10^{-3}`` to ``3.17\times10^{-4}`` and the maximum cost error
from ``1.67\times10^{-3}`` to ``9.07\times10^{-5}``. Solver and platform
changes can shift these numbers.

An independent regression uses ``z+y=h`` and equal unit costs. The positive
barrier solution satisfies ``z=y=h/2`` for every ``μ>0``. Differentiating
stationarity at this point gives ``∂z/∂h=1/2`` and
``∂z/∂q=(h/2)^2/(2μ)`` for the recourse unit cost. These identities check the
sign, scale and averaging of the computed gradients without differencing solver
outputs.

### Which stationary-point result applies?

For a smooth *expected* assessment with the same first-stage barrier and
coupling matrix as the synthetic planner, subtract the two first-stage
stationarity expressions at the synthetic solution. The common cost and
barrier gradient cancel. The outer gradient then has the form
``g=T^\top d+A^\top e``, for a difference of recourse multipliers ``d`` and
an equality multiplier ``e``. If the full RHS gradient vanishes,
``J_h^\top g=S^{-1}TPg=0``. Because ``AP=0``, this implies
``g^\top Pg=d^\top TPg=0``. The positive semidefinite projected inverse
Hessian therefore gives ``Pg=0``: the outer gradient vanishes in all feasible
first-stage directions. Convexity gives global optimality in decision space.
Full row rank of ``W`` suffices for the same implication from the full cost
gradient, using ``J_q^\top=D_yW^\top J_h^\top``. The reverse implication
follows because both Jacobians have columns tangent to ``Az=b``.
This argument requires interior, differentiable recourse and admissible free
variation of the entire forecast block. A restricted affine map or neural
output map introduces an additional Jacobian that can lose directions.

## Multiple stages

Stack the transitions ``W_tz_t+T_tz_{t-1}=h_t`` in one trajectory LP. Its dual
objective contains ``\sum_{t=2}^T h_t^\top\lambda_t`` plus terms for fixed rows.
The supporting inequality applied to the stacked RHS gives the stage subgradient
``\lambda_t-t_t`` for direct RHS coordinates. Stage blocks are flattened in Julia
column order. Offline neighbors supply averages of full-information trajectory
sensitivities. Nonanticipative decisions must be shared across paths with the
same observed history. The deterministic trajectory loss imposes no such constraints.

### Residual support with sequential information

The support construction extends to more stages. The choice of residual LP
determines which decision problem is calibrated. If the entire future path is
revealed after the first decision, stack the remaining transitions into one
block lower-bidiagonal recourse matrix. The two-stage derivation then applies
directly. With sequential observations, a correction at stage 2 must use only
information available at stage 2.

For a finite scenario tree conditional on the current context, let node ``n`` at
stage ``t`` have probability ``p_n``, observed RHS ``h_n`` and parent ``a(n)``.
Assume deterministic stage matrices and costs, canonical nonnegative variables,
linear transitions and finite attained optima. Let ``u_t`` be a deterministic
forecast for stage ``t`` and ``V_{\rm plan}(u)`` the deterministic trajectory
planning value. Price the forecast errors with **one correction per history**:
```math
R(h-u)=\min_{e_n\ge0}\sum_{t=2}^T\sum_{n\in N_t}p_n c_t^\top e_n,
\qquad
W_t e_n+T_t e_{a(n)}=h_n-u_t,\quad e_{\rm root}=0.
```
Here ``N_t`` denotes the set of nodes at stage ``t``; the root correction is fixed
at zero so the planned first decision is preserved. Given any optimal plan
``\hat z_{1:T}``, set ``z_n=\hat z_t+e_n``. Adding the two transition equations
gives the realized constraint at each node. Histories that have not branched
share a decision. The constructed policy costs ``V_{\rm plan}(u)+R(h-u)``,
which bounds the optimal expected continuation cost **including the root
cost** for the induced root decision. An arbitrary continuation policy can
cost more.

Calibration follows by the same sandwich argument. For an optimal root decision
``z_1^*`` suppose the forecast family contains ``u_2=T_2z_1^*`` and ``u_t=0``
at all later stages, in full canonical row coordinates. The root decision
``z_1^*`` followed by zero is feasible for this synthetic plan. At that forecast,
the residual LP can use the optimal original continuation at every node.
Their summed cost is at most the stochastic optimum. The preceding upper bound
then gives equality and calibrates the induced **root action**. A guarantee for
an entire rolling policy requires a corresponding optimal continuation at each
visited history and state.

With duals on “RHS minus left-hand side,” let ``\lambda_t`` be a planning row
dual and ``\nu_n`` a dual of the residual tree LP as written. The stage
subgradient of the summed value with respect to ``u_t`` is
```math
\lambda_t-\sum_{n\in N_t}\nu_n .
```
The residual RHS at each stage-``t`` node changes by ``-du_t``. Its dual already
includes probability scaling from the weighted objective. For affine forecast
parameters apply the transpose of the stacked RHS map to these stage blocks.

**Why independent path solves can change the first action.** Pay ``a\ge0`` at
stage 1 for capacity, choose ``s\in[0,1]`` at stage 2, and observe a fair binary
demand ``D`` only at stage 3. The final LP pays ``4v`` with
``v\ge0,\ v\ge D-s-a,\ v\ge s-D-a``. With foresight each path chooses ``s=D``,
so the best root capacity is zero. With sequential information a single ``s``
must serve both outcomes. Since ``\mathbb E|s-D|=1/2``, Jensen's inequality gives
``\mathbb E v\ge(1/2-a)_+``, attained at ``s=1/2``. Minimizing
``a+4(1/2-a)_+`` gives ``a=1/2``. Even the optimal first decision changes.

The package implements `ResidualSupportDFL` for `TwoStageDFLProblem`. Its
`MultiStageDFLProblem` training API currently implements trajectory FY. The
tree residual above specifies a multistage formulation; evaluating it requires
the branching histories and conditional probabilities (or an appropriate
estimator). A batch of independent full-information path LPs computes a
different recourse value.

### Cascading residual supports along a rolling forecast

A second construction uses a deterministic LP for each **revision of the
remaining forecast**. It can be evaluated on a single observed path. Assume
fixed stage costs and technology, linear transitions, canonical nonnegative
variables and finite attained values at every argument below. At stage ``t``,
after observing ``h_t``, let
``u^t=(h_t,\hat h_{t+1|t},\ldots,\hat h_{T|t})``. Predictions must depend
only on the observed history. At the root the planner uses the forecast for
stages 2 through ``T`` and the known root constraints.

Write ``V_t(s;u)`` for the deterministic tail planning value with incoming
decision ``s``. Define the homogeneous residual support ``\rho_t(d)`` by the
same tail LP with zero incoming decision, zero fixed offsets, and RHS ``d``:
```math
\rho_t(d)=\min_{e_{t:T}\ge0}\sum_{k=t}^T c_k^\top e_k,\qquad
W_k e_k+T_k e_{k-1}=d_k,\quad e_{t-1}=0.
```
For any feasible old tail, adding a feasible residual tail gives a feasible
revised tail. Thus ``V_t(s;u+d)-V_t(s;u)\le\rho_t(d)``. In particular the
incoming decision cancels from the residual. Define
``d^t=u^t-u^{t-1}_{t:T}`` by comparing the new forecast with the overlapping
part of the previous forecast; its first block is the newly observed RHS minus
its previous prediction. Let ``z_t`` be the first decision of the stage-``t``
replan. The previous optimal tail, after fixing its first decision, is still
optimal for its own remaining LP. This gives the identity
```math
V_{t-1}(z_{t-2};u^{t-1})
=c_{t-1}^\top z_{t-1}+V_t(z_{t-1};u^{t-1}_{t:T}).
```
Summing the differences cancels those continuation values, so the actual
rolling policy satisfies the **pathwise** bound
```math
\sum_{t=1}^T c_t^\top z_t
\le L_{\rm cascade}=V_1+\sum_{t=2}^T\rho_t(d^t).
```

For the original formulation and theoretical analysis of the multistage support
surrogate, see Hornewall et al. (2026, in preparation).

For three stages the two corrections are especially explicit:
```math
\rho_2(h_2-\hat h_{2|1},\,\hat h_{3|2}-\hat h_{3|1})
+\rho_3(h_3-\hat h_{3|2}).
```
At two stages the formula reduces to ``V(\hat h)+\rho(h-\hat h)``.
Each correction prices the **whole affected tail**. Iterating a one-period
repair would require a separate argument about its effect on later costs.

**Subgradients.** The bound is convex in the free pathwise forecast vectors.
For ``k>t``, let ``\nu^t_k`` be an optimal dual of the stage-``k`` residual row
in the stage-``t`` correction. In the first solve use the planning dual for
``\nu^1_k``. A subgradient with respect to ``\hat h_{k|t}`` is
``\nu^t_k-\nu^{t+1}_k`` because this forecast enters the two adjacent solves
with opposite signs. Apply the transpose of the parameter map for affine
outputs. For a history-only predictor these are direct training signals from
a path; a predictor that uses previous learned decisions also has an indirect
dependence through those decisions.

**Calibration.** Suppose an optimal nonanticipative policy ``z_t^*`` exists
and the forecast class can emit ``\hat h_{t+1|t}=T_{t+1}z_t^*`` and
``\hat h_{k|t}=0`` for ``k>t+1`` at each relevant history. These are full
canonical RHS requirements. The root plan can take ``z_1^*`` and zero
thereafter. At stage ``t`` the residual RHS starts with
``h_t-T_t z_{t-1}^*``, followed, if present, by ``T_{t+1}z_t^*`` and zeros.
The residual choice ``e_t=z_t^*`` and all later corrections zero is feasible
and costs ``c_t^\top z_t^*``. At these forecasts the summed bound is therefore
at most the realized cost of the optimal policy. Taking finite expectations
and using the pathwise upper bound for any admissible rolling policy shows
that the minimum expected surrogate equals the optimal expected policy cost.
It also bounds excess expected policy cost by excess surrogate risk.

**Three-stage inventory check.** A root order ``z`` costs one per unit. At
stage 2, demand ``d_2`` is observed, purchases ``b_2`` cost two per unit,
and stock ``s`` carried to stage 3 costs 0.2 per unit. Stage-3 purchases
``b_3`` cost four per unit. With free disposal ``v_2,v_3``, the balances are
``z+b_2-v_2-s=d_2`` and ``s+b_3-v_3=d_3``; all variables are nonnegative.
Take ``d_2\in\{0,2\}``, ``d_3\in\{1,3\}``, with joint probabilities
``(0.4,0.1;0.1,0.4)`` in row order. Solving a four-path tree with shared
stage-2 decisions gives optimal expected cost 5.6. Independent rolling LP
solves and tail residual LPs give:

| Root forecast for stages 2 and 3 | Revised stage-3 forecasts for the two histories | Expected rolling cost | Expected cascade bound |
|---|---|---:|---:|
| (1.2, 2.3) | (0.75, 2.6) | 6.875 | 7.03 |
| (5, 0) | (3, 3) | 5.60 | 5.60 |

This derivation uses updated forecasts at each stage. The preceding tree
formulation uses a single root forecast and an adapted correction policy. The
pathwise cascade is implemented by [`cascade_loss`](@ref). The tree residual
remains a mathematical construction. See [Learning from rolling windows](@ref)
for a three-method gradient comparison and an executable benchmark.

## Model boundaries

Convex conic programs with attained strong duality admit a similar value-support
argument. Their barriers have cone-specific Hessians. The equality-form solver
and adjoint here use an orthant log barrier. Integer recourse can have a duality
gap and nonlinear coupling changes the first-stage sensitivity. A relaxation
dual is a label for its relaxation. These extensions require separate modeling,
derivations and implementations.
