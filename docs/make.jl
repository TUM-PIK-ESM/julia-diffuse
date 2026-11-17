using Documenter
using jdl

makedocs(
    sitename = "jdl",
    modules = [jdl],
    pages = [
    "Home" => "index.md",
    "Testing utilities" => "testing.md",
    ],
    format = Documenter.HTML(edit_link = "main"),
)