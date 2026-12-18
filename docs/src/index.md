
MultiStageDFL.jl

Decision-Focused Learning (DFL) for Contextual Two-Stage and Multi-Stage Stochastic Programming.
MultiStageDFL.jl bridges deep neural network scenario generators (Flux.jl, ChainRulesCore.jl) with mathematical programming solvers (JuMP.jl, ParametricOptInterface.jl, HiGHS.jl, Clarabel.jl, DiffOpt.jl, and ExaModels.jl / MadNLP.jl on GPU).

Package Highlights

-Single-Scenario Policy Realizability: Neural networks predict a single decision-optimal synthetic scenario per context rather than expanding exponential scenario trees.
-Barrier-Free Convex Surrogate Losses: Implements Fenchel–Young dual-support losses (for right-hand-side / demand learning) and SPO⁺ primal-support losses (for cost-vector learning), requiring only standard LP solves (HiGHS) during training.
-Interior-Point & Quadratic Smoothing: Implements log-barrier and quadratic regularizations with continuation (homotopy) schedules and closed-form Schur-complement KKT derivatives.
-Telescopic Multi-Stage Extension (T >= 3): Extends support-function DFL across multiple decision stages via rolled-out trajectory duals.
-GPU-Compatible Batched Execution: Preserves device array types (CuArray) across custom reverse-mode rules and supports parallel mini-batch barrier solves via ExaModels.jl and MadNLP.jl.

Contents

-Mathematical Theory: Single-scenario realizability, invexity of barrier-smoothed decision loss, support-function convex surrogates, and multi-stage extensions.
-Architecture & Implementation: How ParametricOptInterface, ChainRulesCore, closed-form KKT Jacobians, and ExaModels extensions map equations to code.
