module Testing

"""
    run_on_reactant(f, args...)

Compile `f(args...)` with Reactant, run it, and return the result as plain
Julia values. All array and number arguments are traced (not compile-time
constants). Requires `using Reactant`.
"""
function run_on_reactant(f::F, args::Vararg{Any, N}) where {F, N}
    ext = Base.get_extension(parentmodule(@__MODULE__), :jdlReactantExt)
    ext === nothing && error("run_on_reactant needs Reactant. Load it with `using Reactant`.")
    return ext.run_on_reactant(f, args...)
end

end