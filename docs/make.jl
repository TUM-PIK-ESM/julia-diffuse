using Documenter
using jdl

DocMeta.setdocmeta!(jdl, :DocTestSetup, :(using jdl); recursive = true)

makedocs(
    sitename = "jdl",
    modules = [jdl],
    pages = [
    "Home" => "index.md",
    "Design" => "design.md",
    "Examples" => "examples.md",
    "API reference" => [
        "Diffusion models and schedules" => "api/models.md",
        "Timers" => "api/timers.md",
        "Prediction types" => "api/predictions.md",
        "Training building blocks" => "api/training.md",
        "Loops" => "api/loops.md",
        "Noise Sources" => "api/noise.md",
        "Integrators" => "api/integrators.md",
        "Denoisers" => "api/denoisers.md",
        "Sampling" => "api/generate.md",
        "Networks" => "api/networks.md",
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