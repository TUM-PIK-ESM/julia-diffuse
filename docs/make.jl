using Documenter
using jdl

makedocs(
    sitename = "jdl",
    modules = [jdl],
    pages = ["Home" => "index.md"],
    remotes = nothing,
)