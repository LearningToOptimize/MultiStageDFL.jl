using Documenter
using MultiStageDFL
makedocs(
sitename = "MultiStageDFL.jl",
modules = [$MultiStageDFL],
format = Documenter.HTML(prettyurls = get(ENV, "CI", nothing) == "true"),
pages = [
"Home" => "index.md",
"Mathematical Theory" => "theory.md",
"Architecture & Implementation" => "implementation.md",
],
)
