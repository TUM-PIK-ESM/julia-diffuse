module Testing

using Test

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

"""
    for_each_precision(f)

Run `f(T)` once for `T = Float32` and once for `T = Float64`, each in its own
`@testset`. Write the test body as a function of the number type `T`.
"""
function for_each_precision(f::F) where {F}
    for T in (Float32, Float64)
        @testset "$T" begin
            f(T)
        end
    end
    return nothing
end

"""
    check_paths(f, args...; T, rtol = sqrt(eps(T)), atol = zero(T))

Run `f(args...)` on plain Julia and compiled under Reactant (all `args` traced,
see [`run_on_reactant`](@ref)). Test that both results agree within `rtol`/`atol`
and that every floating-point value in both has type `T` (no silent promotion,
D5f). Returns the plain result. Requires `using Reactant`.
"""
function check_paths(f::F, args::Vararg{Any, N}; T::Type{<:AbstractFloat}, rtol = sqrt(eps(T)), atol = zero(T)) where {F, N}
    plain = f(args...)
    compiled = run_on_reactant(f, args...)
    @test all(==(T), float_types(plain))
    @test all(==(T), float_types(compiled))
    @test approx_nested(plain, compiled; rtol, atol)
    return plain
end

float_types(x::AbstractFloat) = (typeof(x),)
float_types(::AbstractArray{T}) where {T<:AbstractFloat} = (T,)
float_types(x::Union{Tuple, NamedTuple}) = foldl((acc, y) -> (acc..., float_types(y)...), values(x); init = ())
float_types(x) = ()

approx_nested(a, b; kw...) = isapprox(a, b; kw...)
approx_nested(a::Tuple, b::Tuple; kw...) = length(a) == length(b) && all(approx_nested(x,y; kw...) for (x,y) in zip(a, b))
approx_nested(a::NamedTuple, b::NamedTuple; kw...) = keys(a) == keys(b) && approx_nested(values(a), values(b); kw...)

end