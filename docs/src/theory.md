
Mathematical Theory

This page summarizes the theoretical foundations implemented in MultiStageDFL.jl, connecting Hornewall, Homem-de-Mello, and Leclère (Decision-focused learning for scenario generation in contextual stochastic programming, NeurIPS 2026) with barrier-free convex support-function surrogates.

1. Contextual Two-Stage Stochastic Linear Programming

Given context \(x \in \mathcal{X} \subseteq \mathbb{R}^{n_x}\), a two-stage stochastic linear program chooses a first-stage decision \(z \in Z := \{ z \in \mathbb{R}_+^{n_1} : Az = b \}\) before uncertainty ξ = (W, h, q) is realized:
\((\mathcal{P}_{0}^{x})\qquad \min _{z\in Z}\left\{c^{\top }z+\mathbb{E}_{\xi \sim P(\cdot \mid x)}\big[Q_{0}(z,\xi )\big]\right\},\)
where the second-stage recourse value function is
\(Q_{0}(z,\xi ):=\min _{y\in \mathbb{R}_{+}^{n_{2}}}\left\{q(\xi )^{\top }y:W(\xi )y=h(\xi )-Tz\right\}.\)
In Decision-Focused Scenario Generation, a neural network \(\phi_w : \mathcal{X} \to \Xi^{\text{synthetic}}\) maps context x to a single synthetic scenario \(\hat{\xi} = \phi_w(x)\), inducing the first-stage decision \(\hat{z}^\#(\hat{\xi}) \in \arg\min_{z \in Z} \{ c^\top z + Q_0(z, \hat{\xi}) \}\).

2. Optimal Policy Realizability via Single Scenarios

Comparing extensive-form stochastic KKT conditions with single-scenario KKT conditions shows that optimal stochastic policies \(z^\#(x)\) are governed entirely by the expected recourse dual multiplier \(\bar{\lambda}(x) := \mathbb{E}_{\xi \sim P(\cdot \mid x)}[\lambda^\star(\xi)]\):
\(c-T^{\top }\={\lambda }(x)+A^{\top }\eta ^{\star }\ge 0,\qquad \big(z^{\#}(x)\big)^{\top }\big(c-T^{\top }\={\lambda }(x)+A^{\top }\eta ^{\star }\big)=0.\)
Consequently (Theorem 1):
1. Cost-Vector Realizability (q̂): Even when true randomness lies in W(ξ) or h(ξ), there exists a synthetic cost vector \(q^\#(x, \xi)\) whose single-scenario LP recovers an optimal first-stage policy \(z^\#(x)\).
2. Demand-Vector Realizability (ĥ): When \(W(\xi) = W_{\text{det}}\) is deterministic, there exists a synthetic right-hand side \(h^\#(x)\) (paired with upper-bound cost \(q_{\delta }^{\max }\)) whose single-scenario LP recovers \(z^\#(x)\).

3. Log-Barrier Smoothing, Invexity, and Homotopy

Adding a log-barrier parameter μ > 0 yields the strictly convex smoothed problem:
\(\^{G}_{\mu }(z,\xi ):=c^{\top }z-\mu \sum _{j=1}^{n_{1}}\log z_{j}+\min _{y>0,\,Wy=h-Tz}\left\{q^{\top }y-\mu \sum _{k=1}^{n_{2}}\log y_{k}\right\}.\)
Theorem 2 proves that the expected barrier-smoothed loss \(L_\mu(\hat{q}, \hat{h}, \tilde{W}, x)\) is componentwise invex on the strictly feasible synthetic domain \(\mathcal{D}_{\mu, x}(\tilde{W})\):
\(\nabla _{\^{q}}L_{\mu }=0\iff \nabla _{\^{h}}L_{\mu }=0\iff \^{z}_{\mu }^{\#}(\~{W},\^{h},\^{q})=z_{\mu }^{\#}(x).\)
Every stationary point in scenario output space is a global minimizer, eliminating spurious local minima. CSP-IPM (Algorithm 1) exploits this by decaying \(\mu_1 > \mu_2 > \dots > \mu_S > 0\) along an interior-point homotopy schedule.

4. Barrier-Free Convex Surrogates via Support Functions


Case A: Demand / RHS Learning (ĥ) — Fenchel–Young Dual Support Loss

By LP strong duality, \(V(\hat{h}) = \max_{(\eta, \lambda) \in \mathcal{D}} \{ b^\top \eta + \hat{h}^\top \lambda \} = \sigma_{\mathcal{D}}(b, \hat{h})\) is the support function of the dual polyhedron. Given an offline target recourse dual \(\lambda _{i}^{\star }\), the Fenchel–Young support loss is:
\(\mathcal{L}_{\text{FY}}(\^{h};\lambda _{i}^{\star }):=V(\^{h})-\^{h}^{\top }\lambda _{i}^{\star },\qquad g_{\^{h}}=\lambda ^{*}(\^{h})-\lambda _{i}^{\star }.\)

Case B: Cost-Vector Learning (q̂) — SPO⁺ Primal Support Loss

For synthetic costs q̂ over a fixed primal polyhedron, the SPO⁺ support loss evaluates the support function at the perturbed cost \(2\hat{q} - q_i\):
\(\mathcal{L}_{\text{SPO+}}(\^{q};\xi _{i}):=-V_{\text{plan}}(2\^{q}-q_{i})+2\^{q}^{\top }y_{i}^{\star }-V_{\text{plan}}(q_{i}),\qquad g_{\^{q}}=2\big(y_{i}^{\star }-y^{*}(2\^{q}-q_{i})\big).\)

5. Multi-Stage Extension (T ≥ 3) via Telescopic Support Functions

For a T-stage problem with state transitions \(W_t z_t + T_t z_{t-1} = \hat{h}_t\) (\(t = 2 \dots T\)), predicting a single synthetic trajectory \(\hat{h}_{2:T} = \phi_w(x_1)\) yields the telescopic multi-stage Fenchel–Young loss:
\(\mathcal{L}_{\text{FY}}^{(1:T)}(\^{h}_{2:T};\lambda _{2:T}^{\star })=V(\^{h}_{2:T})-\sum _{t=2}^{T}\^{h}_{t}^{\top }\lambda _{t}^{\star },\qquad \nabla _{\^{h}_{t}}\mathcal{L}_{\text{FY}}^{(1:T)}=\lambda _{t}^{*}(\^{h}_{2:T})-\lambda _{t}^{\star }.\)
