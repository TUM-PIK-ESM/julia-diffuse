module jdlReactantExt

using jdl
using Reactant

function run_on_reactant(f::F, args::Vararg{Any, N}) where {F, N}
    rargs = Reactant.to_rarray(args; track_numbers = Number)
    g = a -> f(a...)
    compiled = Reactant.@compile g(rargs)
    return to_host(compiled(rargs))
end
to_host(x::Reactant.ConcreteRArray) = Array(x)
to_host(x::Reactant.ConcreteRNumber) = Reactant.to_number(x)
to_host(x::Union{Tuple, NamedTuple}) = map(to_host, x)
to_host(x) = x
jdl.number_type(x::Reactant.AnyTracedRArray) = Reactant.unwrapped_eltype(x)

end