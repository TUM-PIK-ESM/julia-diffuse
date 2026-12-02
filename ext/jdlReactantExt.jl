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

# D39: a traced loop writes its results into the buffers of its initial values, so traced
# numbers in the initial state are overwritten like arrays. `copy(::Number)` returns the
# same object, so make a new traced value instead.
jdl.copy_state(x::Reactant.TracedRNumber) = x + zero(x)

# A traced loop needs its initial state traced. Compile-time constants become constants
# in the program: still known to the compiler, never inputs, never differentiated.
jdl.trace_state(x::Array{<:Number}) = Reactant.Ops.constant(x)
jdl.trace_state(x::Number) = Reactant.Ops.constant(x)
jdl.trace_state(x::Reactant.TracedRNumber) = x

end