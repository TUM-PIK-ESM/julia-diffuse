module Testing

using Test

function require_extension(name::Symbol, pkgs::String)
    ext = Base.get_extension(parentmodule(@__MODULE__), name)
    ext === nothing && error("This check needs $pkgs. Load it with `using $pkgs`.")
    return ext
end

"""
    run_on_reactant(f, args...)

Compile `f(args...)` with Reactant, run it, and return the result as plain
Julia values. All array and number arguments are traced (not compile-time
constants). Requires `using Reactant`.
"""
function run_on_reactant(f::F, args::Vararg{Any,N}) where {F,N}
    return require_extension(:jdlReactantExt, "Reactant").run_on_reactant(f, args...)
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
    agree = approx_nested(plain, compiled; rtol, atol)
    agree || @error "check_paths: plain and compiled results differ" args plain compiled
    @test agree
    return plain
end

float_types(x::AbstractFloat) = (typeof(x),)
float_types(::AbstractArray{T}) where {T<:AbstractFloat} = (T,)
float_types(x::Union{Tuple, NamedTuple}) = foldl((acc, y) -> (acc..., float_types(y)...), values(x); init = ())
float_types(x) = ()

approx_nested(a, b; kw...) = isapprox(a, b; kw...)
approx_nested(a::Tuple, b::Tuple; kw...) = length(a) == length(b) && all(approx_nested(x,y; kw...) for (x,y) in zip(a, b))
approx_nested(a::NamedTuple, b::NamedTuple; kw...) = keys(a) == keys(b) && approx_nested(values(a), values(b); kw...)


function finite_difference_gradient(f::F, x::AbstractArray{Float64}) where {F}
    g = similar(x)
    xp = copy(x)
    
    for i in eachindex(x)
        h = 1e-6 * max(1.0, abs(x[i]))
        xp[i] = x[i] + h; fp = f(xp)
        xp[i] = x[i] - h; fm = f(xp)
        xp[i] = x[i]
        g[i] = (fp - fm) / 2h
    end
    return g
end

"""
    check_gradient(f, x; rtol = 1e-6, atol = 0.0)

Test the gradient of the scalar function `f` at `x` (a `Float64` array) computed
with Enzyme on the plain path and compiled under Reactant, against central finite
differences. Returns the plain-path gradient. Requires `using Reactant, Enzyme`.

For array-valued functions, check `x -> sum(w .* g(x))` with a fixed random `w`.
To differentiate with respect to one argument, capture the others in a closure.
"""
function check_gradient(f::F, x::AbstractArray; rtol = 1e-6, atol = 0.0) where {F}
    eltype(x) == Float64 || error("check_gradient needs a Float64 array (finite differences run in Float64); got $(eltype(x)).")

    reference = finite_difference_gradient(f, x)
    plain = require_extension(:jdlEnzymeExt, "Enzyme").enzyme_gradient(f, x)
    compiled = require_extension(:jdlReactantEnzymeExt, "Reactant, Enzyme").reactant_enzyme_gradient(f, x)
    @test isapprox(plain, reference; rtol, atol)
    @test isapprox(compiled, reference; rtol, atol)
    return plain
end

end