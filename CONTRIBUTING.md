# Contributing

Use Julia 1.10 or later. Run the package suite from the repository root.

```sh
julia --project=. -e 'using Pkg; Pkg.test()'
julia --project=docs -e 'using Pkg; Pkg.develop(path="."); Pkg.instantiate()'
julia --project=docs docs/make.jl
```

Follow the LearningToOptimize organization conventions. Give exported APIs
docstrings, keep batch samples in columns, and derive each new method in the
theory guide. Include a small seeded mathematical test, an independent solver
or analytic reference, and a public training or inference test. Load optional
solver dependencies in extensions. The package suite includes Aqua, ExplicitImports
and JET. Format Julia sources with JuliaFormatter 2 and the repository configuration.

```julia
using JuliaFormatter
format(["src", "ext", "examples", "test", "docs"])
```

On a CUDA compute node, activate an environment containing this package and its
test dependencies plus CUDA and MadNLPGPU, then run `test/test_cuda.jl`. This
checks the batched forward value, gradient magnitude and gradient device with
real device arrays. The CPU suite compares the ExaModels extension with Clarabel
on a rectangular problem.
