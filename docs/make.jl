using Documenter
using MultiStageDFL
makedocs(;
    sitename="MultiStageDFL.jl",
    modules=[MultiStageDFL],
    checkdocs=:exports,
    format=Documenter.HTML(; edit_link="main", prettyurls=get(ENV, "CI", nothing) == "true"),
    pages=[
        "Home" => "index.md",
        "Learning from rolling windows" => "rolling.md",
        "API Reference" => "api.md",
        "Mathematical Theory" => "theory.md",
        "Architecture & Implementation" => "implementation.md",
    ],
)

if get(ENV, "DOCUMENTER_DEPLOY", "false") == "true"
    deploydocs(;
        repo="github.com/LearningToOptimize/MultiStageDFL.jl", devbranch="main", push_preview=true
    )
end
