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
and JET. We follow the BlueStyle settings used by L2ODLL.jl, with a 100-column
margin and `in` for loops. To reproduce CI formatting, run the pinned formatter
from the repository root.

```julia
using Pkg
Pkg.activate(; temp = true)
Pkg.add(PackageSpec(name = "JuliaFormatter", version = v"2.14.12"))
using JuliaFormatter
format(["src", "ext", "examples", "test", "docs"])
```

Run the device tests from the repository root in a temporary Julia environment.
For an NVIDIA compute node use

```sh
julia -e 'using Pkg; Pkg.activate(; temp=true); Pkg.develop(path="."); Pkg.add(["CUDA","CuMadNLP","ExaModels","MadNLP","Flux","JuMP","HiGHS","ParametricOptInterface","KernelAbstractions"]); include("test/test_cuda.jl")'
```

For an Apple silicon Mac use Julia 1.13 or later. The isolated environment sets
private Metal storage so host scalar indexing raises an error.

```sh
metal_env=$(mktemp -d)
echo '[Metal]
default_storage = "private"' > "$metal_env/LocalPreferences.toml"
julia +1.13 --project="$metal_env" -e 'using Pkg; Pkg.develop(path="."); Pkg.add(["Metal","MtlMadNLP","ExaModels","MadNLP","Flux","JuMP","HiGHS","ParametricOptInterface","KernelAbstractions"]); include("test/test_metal.jl")'
```

Both scripts disable host scalar indexing and check analytic objectives,
device-resident primal solutions and adjoints, a host-backed JuMP assessment,
a device assessment and a Flux optimizer step. The CPU suite runs the same
fixture and compares the batched ExaModels solver with Clarabel on a rectangular
problem.
