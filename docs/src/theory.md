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

## Model boundaries

Convex conic programs with attained strong duality admit a similar value-support
argument. Their barriers have cone-specific Hessians. The equality-form solver
and adjoint here use an orthant log barrier. Integer recourse can have a duality
gap and nonlinear coupling changes the first-stage sensitivity. A relaxation
dual is a label for its relaxation. These extensions require separate modeling,
derivations and implementations.
