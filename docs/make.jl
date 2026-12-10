using Documenter
using jdl

DocMeta.setdocmeta!(jdl, :DocTestSetup, :(using jdl); recursive = true)

makedocs(
    sitename = "jdl",
    modules = [jdl],
    pages = [
    "Home" => "index.md",
    "Design" => "design.md",
    "Sampling" => "sampling.md",
    "Examples" => "examples.md",
    "API reference" => [
        "Diffusion models and schedules" => "api/models.md",
        "Timers" => "api/timers.md",
        "Prediction types" => "api/predictions.md",
        "Networks" => "api/networks.md",
        "Training building blocks" => "api/training.md",
        "Loops" => "api/loops.md",
        "Noise Sources" => "api/noise.md",
        "Integrators" => "api/integrators.md",
        "Denoisers" => "api/denoisers.md",
        "generate" => "api/generate.md"
    ],
    "Testing utilities" => "testing.md",
    ],
    format = Documenter.HTML(edit_link = "main"),
)

deploydocs(
    repo = "github.com/TUM-PIK-ESM/julia-diffuse.git",
    devbranch = "main",
    push_preview = false,
)