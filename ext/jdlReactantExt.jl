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

# D68: a traced cursor reads with a dynamic slice of static size. XLA clamps an
# out-of-range start, which would silently repeat values, so a draw that runs past the
# end becomes NaN instead. Multiplying by 1 leaves every recorded value exact.
function jdl.read_recording(recording::AbstractVector, cursor::Reactant.TracedRNumber{<:Integer},
                            m::Int)
    T = Reactant.unwrapped_eltype(recording)
    values = Reactant.Ops.dynamic_slice(recording, [cursor], [m])
    fits = cursor + (m - 1) <= length(recording)
    return values .* ifelse(fits, one(T), T(NaN))
end

# History under a traced loop (D73): the step counter is traced, so write entry i with a
# dynamic update slice of static size. Ops.reshape (not Base.reshape, which returns a lazy
# wrapper) gives the TracedRArray that dynamic_update_slice requires.
function jdl.write_history(h::Reactant.TracedRArray, x::Reactant.TracedRArray,
                           i::Reactant.TracedRNumber{<:Integer})
    update = Reactant.Ops.reshape(x, size(x)..., 1)
    starts = [ntuple(_ -> 1, ndims(x))..., i]
    return Reactant.Ops.dynamic_update_slice(h, update, starts)
end

end