using Random: AbstractRNG

"""
    AbstractNoiseSource

Supertype of noise sources: where the random numbers of a sampler come from (D16, D68).
A noise source lives in the loop state; steps draw from it and carry the returned source
forward.

Required methods (see the design specification, D68):
- [`draw`](@ref)`(source, distribution, T, dims)`
- [`copy_state`](@ref)`(source)`
- [`trace_state`](@ref)`(source)`

Noise sources are never differentiated: for automatic differentiation, draws are
constants (D70).
"""
abstract type AbstractNoiseSource end

"""
    AbstractDrawDistribution

Supertype of the distributions a noise source can draw from (D68). Built-in:
[`GaussianDraw`](@ref), [`UniformDraw`](@ref).
"""
abstract type AbstractDrawDistribution end

"""
    GaussianDraw()

Draws from the standard normal distribution.

# Formula
```math
\\xi \\sim \\mathcal{N}(0, 1), \\text{ independently for every element.}
```

# Conventions
- Values have the number type requested from [`draw`](@ref).

# Arguments
None.

# Example
```jldoctest
julia> using Random

julia> ξ, _ = draw(RNGNoise(Xoshiro(1)), GaussianDraw(), Float32, (2, 3));

julia> size(ξ), eltype(ξ)
((2, 3), Float32)
```
"""
struct GaussianDraw <: AbstractDrawDistribution end

"""
    UniformDraw()

Draws from the uniform distribution on ``[0, 1)``.

# Formula
```math
u \\sim \\mathcal{U}[0, 1), \\text{ independently for every element.}
```

# Conventions
- Values have the number type requested from [`draw`](@ref).

# Arguments
None.

# Example
```jldoctest
julia> using Random

julia> u, _ = draw(RNGNoise(Xoshiro(1)), UniformDraw(), Float64, (4,));

julia> all(x -> 0 <= x < 1, u)
true
```
"""
struct UniformDraw <: AbstractDrawDistribution end

"""
    draw(source, distribution, T, dims) -> (values, source′)

Draw an array of number type `T` (a floating-point type) and shape `dims` (a tuple) from
`distribution` ([`GaussianDraw`](@ref) or [`UniformDraw`](@ref)), and return it with the
noise source to use for the next draw (D17, D68). Steps may draw several times, in any
order; always continue with the returned source.
"""
function draw end

"""
    copy_state(state)

Copy of a loop state, made once on entry to [`run_steps`](@ref) so that compiled code
cannot overwrite the caller's values (D39, D67). Arrays are copied; numbers and `nothing`
are returned as they are (traced numbers are copied); tuples and named tuples are copied
element by element. Noise sources define their own method (D68): parts that are meant to
change across calls, such as a generator, and read-only parts are not copied. Other types
raise an error naming the missing method.
"""
function copy_state end

"""
    trace_state(state)

Initial state of a compiled traced loop (D67): compile-time constants (plain arrays and
numbers) become constants inside the compiled program, so the loop can carry them.
Traced values are returned as they are; tuples and named tuples are handled element by
element. Noise sources define their own method (D68). Without Reactant this has no
effect.
"""
function trace_state end

# D68: noise sources state their own copy and lift rules; there is no default.
copy_state(x::AbstractNoiseSource) = throw(ArgumentError(
    "noise source $(nameof(typeof(x))) has no `copy_state` method (D68). Define " *
    "`jdl.copy_state(::$(nameof(typeof(x))))`, stating which parts are copied."))
trace_state(x::AbstractNoiseSource) = throw(ArgumentError(
    "noise source $(nameof(typeof(x))) has no `trace_state` method (D68). Define " *
    "`jdl.trace_state(::$(nameof(typeof(x))))`, stating which parts are lifted."))

"""
    RNGNoise(rng)

Noise source drawing fresh random numbers from the generator `rng`.

# Formula
[`draw`](@ref) returns `randn(rng, T, dims)` for [`GaussianDraw`](@ref) and
`rand(rng, T, dims)` for [`UniformDraw`](@ref).

# Conventions
- The generator advances in place, and `draw` returns the same `RNGNoise` (D16, the
  single exception to functional steps, D17). Repeated calls with the same generator,
  including repeated calls of a compiled function, give different draws; generators
  created from the same seed give identical draws.
- The generator is neither copied by [`run_steps`](@ref) nor lifted (D39, D68).
- Plain Julia: any `AbstractRNG` (e.g. `Xoshiro`). Under Reactant: a `ReactantRNG`,
  created outside the compiled function and passed in (D16). The two produce different
  streams.
- Values have the number type requested from [`draw`](@ref).

# Arguments
- `rng`: the generator. The library never uses the global generator (D16).

# Example
```jldoctest
julia> using Random

julia> noise = RNGNoise(Xoshiro(42));

julia> a, noise = draw(noise, GaussianDraw(), Float64, (3,));

julia> b, noise = draw(noise, GaussianDraw(), Float64, (3,));

julia> a == b
false
```
"""
struct RNGNoise{R<:AbstractRNG} <: AbstractNoiseSource
    rng::R
end

function draw(noise::RNGNoise, ::GaussianDraw, ::Type{T}, dims::Dims) where {T<:AbstractFloat}
    return randn(noise.rng, T, dims), noise
end
function draw(noise::RNGNoise, ::UniformDraw, ::Type{T}, dims::Dims) where {T<:AbstractFloat}
    return rand(noise.rng, T, dims), noise
end

copy_state(noise::RNGNoise) = noise     # the generator's advance is intended (D16, D39)
trace_state(noise::RNGNoise) = noise    # the generator is never a constant (D16)

"""
    RecordedNoise(recording)

Noise source replaying a fixed sequence of values, in order, for exact reproducibility
and tests (D5e, D61, D68).

# Formula
A draw of shape `dims` returns the next ``m = \\prod \\texttt{dims}`` values of the
recording, reshaped to `dims`, and advances the cursor by ``m``:
```math
\\text{values} = \\text{recording}[c : c + m - 1], \\qquad c' = c + m .
```
Gaussian and uniform draws read the same recording; the distribution is not checked.

# Conventions
- The recording is a vector of floating-point values; every draw must request its number
  type, otherwise an `ArgumentError` names both types (D68, as D24).
- Running out: on the plain path an `ArgumentError` names the requested and available
  range; under Reactant the whole draw is NaN (D68).
- [`run_steps`](@ref) copies the cursor but not the read-only recording, and lifts both
  under a compiled `TracedLoop` (D61, D67, D68).
- Functional: `draw` returns a new `RecordedNoise` and leaves the input unchanged (D17).
- Gradients (D70): on the plain path, first-order gradients through
  [`run_steps`](@ref) with a `RecordedNoise` in the state need Enzyme's runtime activity,
  `Enzyme.gradient(set_runtime_activity(Reverse), …)`. On the Reactant path, and with
  [`RNGNoise`](@ref) on either path, no extra setting is needed.

# Arguments
- `recording`: a vector of floating-point values. The cursor starts at 1.

# Example
```jldoctest
julia> noise = RecordedNoise([1.0, 2.0, 3.0, 4.0, 5.0]);

julia> a, noise = draw(noise, GaussianDraw(), Float64, (2,));

julia> b, noise = draw(noise, UniformDraw(), Float64, (1, 3));

julia> a, b
([1.0, 2.0], [3.0 4.0 5.0])
```
"""
struct RecordedNoise{V<:AbstractVector, C} <: AbstractNoiseSource
    recording::V
    cursor::C
end

function RecordedNoise(recording::AbstractVector)
    # number_type, not eltype: traced arrays have traced element types (M1 convention).
    number_type(recording) <: AbstractFloat || throw(ArgumentError(
        "the recording must hold floating-point values, got $(number_type(recording))"))
    return RecordedNoise(recording, 1)
end

function draw(noise::RecordedNoise, ::AbstractDrawDistribution, ::Type{T},
              dims::Dims) where {T<:AbstractFloat}
    S = number_type(noise.recording)
    S === T || throw(ArgumentError(
        "the recording is $S but the draw requests $T; build the recording with " *
        "`$T.(values)` (D68)"))
    m = prod(dims)
    values = read_recording(noise.recording, noise.cursor, m)
    return reshape(values, dims), RecordedNoise(noise.recording, noise.cursor + m)
end

# Plain cursor (plain path, or a compiled UnrolledLoop): a static slice, and running out
# is an error, raised at trace time when compiling (D68).
function read_recording(recording::AbstractVector, cursor::Integer, m::Int)
    last = cursor + m - 1
    last <= length(recording) || throw(ArgumentError(
        "RecordedNoise exhausted: the draw needs values $cursor – $last, the recording " *
        "has $(length(recording)) (D68)"))
    return recording[cursor:last]
end
# Traced cursor: method in jdlReactantExt (dynamic slice, NaN when running out).

copy_state(noise::RecordedNoise) = RecordedNoise(noise.recording, copy_state(noise.cursor))
trace_state(noise::RecordedNoise) =
    RecordedNoise(trace_state(noise.recording), trace_state(noise.cursor))