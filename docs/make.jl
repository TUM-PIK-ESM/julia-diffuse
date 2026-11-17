using Documenter
using jdl

makedocs(
    sitename = "jdl",
    modules = [jdl],
    pages = ["Home" => "index.md"],
    format = Documenter.HTML(edit_link = "main"),
)