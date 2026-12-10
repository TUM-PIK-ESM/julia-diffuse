# Internal supertypes: history and start options are chosen by type (D21, D25); they are
# not extension points (D23).
abstract type AbstractHistory end
abstract type AbstractStart end

"""
    NoHistory()

Record no history: [`generate`](@ref) returns `samples` and `state` only (D21). Default.

# Formula
None.

# Conventions
- Costs nothing: no buffer is allocated.

# Arguments
None.

# Example
```jldoctest
julia> NoHistory()
NoHistory()
```
"""
struct NoHistory <: AbstractHistory end

"""
    RecordHistory()

Record the position at every grid time: [`generate`](@ref) also returns `history` (D21, D73).

# Formula
Entry ``k`` is the position at grid time ``\\tau_k``, for ``k = 1, \\dots, n + 1`` (D46).

# Conventions
- Shape `(sample_shape..., n_particles, n + 1)`: step dimension last, so every entry has the
  sample shape (D13, D73).
- Entry 1 is the initial position; entry ``n + 1`` equals `samples`.
- Positions only (D73). Memory grows with the number of steps (D21).

# Arguments
None.

# Example
```jldoctest
julia> RecordHistory()
RecordHistory()
```
"""
struct RecordHistory <: AbstractHistory end

"""
    FromNoise()

Start sampling from noise at the timer's noise end (D25, D72). Default and, for now, only
start option.

# Formula
```math
x = \\sigma(\\tau_1)\\,\\xi, \\qquad \\tau_1 = \\texttt{noise\\_end}(\\text{timer}), \\quad \\xi \\sim \\mathcal{N}(0, I).
```

# Conventions
- ``\\xi`` is the first draw of the run, of shape `(sample_shape..., n_particles)`, in the
  denoiser's number type (D22, D72).
- An approximation: the marginal at ``\\tau_1`` is ``\\alpha(\\tau_1) x_0 + \\sigma(\\tau_1)\\varepsilon``;
  dropping the data term is exact only when ``\\alpha(\\tau_1) = 0``, and the error shrinks with
  ``\\alpha(\\tau_1)/\\sigma(\\tau_1)``. Choose the timer's noise end accordingly (D45, D72).

# Arguments
None.

# Example
```jldoctest
julia> FromNoise()
FromNoise()
```
"""
struct FromNoise <: AbstractStart end

"""
    generate(denoiser, c, θ; n_particles, rng = nothing, noise = nothing,
             history = NoHistory(), start = FromNoise(), strategy = TracedLoop())

Draw `n_particles` samples with `denoiser` (D74).

# Formula
From the initial position of `start` at ``\\tau_1``, `n` = `n_steps(timer)` calls of
[`denoiser_step`](@ref), moving from ``\\tau_k`` to ``\\tau_{k+1}`` (D46); the samples are the
position at the timer's data-end time ``\\tau_{n+1}``.

# Conventions
- Returns a named tuple `(; samples, state)`, plus `history` with [`RecordHistory`](@ref)
  (D21, D73). `samples` has shape `(sample_shape..., n_particles)` (D13) and the
  denoiser's number type (D22); `state` is the final [`DenoiserState`](@ref), with step
  counter ``n + 1`` (D69).
- Randomness: exactly one of `rng` or `noise` (D16, D83). `rng` is the normal way: generators
  created from the same seed give identical samples on the same execution path, and repeated
  calls with the same generator, also of a compiled function, give different samples (D16,
  D76). `noise` takes any noise source, e.g. a `RecordedNoise` for exact replay; its first
  values are the initial draw (D72).
- `c` and `θ` are passed unchanged to every step (D19). `c` must be batched, with last
  dimension `n_particles`, and have the denoiser's number type, or `nothing` for an
  unconditional network (D15, D24); errors are raised at trace time.
- Inputs are not modified (D39). Traceable inside the caller's compiled function; the
  library never compiles (P1).
- `strategy` is experimental (D2a).
- Gradients (D70): with a `RecordedNoise` on the plain path, first-order gradients need
  Enzyme's runtime activity.

# Arguments
- `denoiser`: an [`AbstractDenoiser`](@ref).
- `c`: the conditioning, batched, or `nothing`.
- `θ`: the network parameters.
- `n_particles`: required; the number of samples, an integer ``\\ge 1``.
- `rng`: an `AbstractRNG` (plain Julia) or a `ReactantRNG` (compiled).
- `noise`: an [`AbstractNoiseSource`](@ref).
- `history`: [`NoHistory`](@ref) (default) or [`RecordHistory`](@ref).
- `start`: [`FromNoise`](@ref) (default).
- `strategy`: an [`AbstractLoopStrategy`](@ref). Default [`TracedLoop`](@ref)`()`.

# Example
```jldoctest
julia> using Random

julia> p = Predictor((x, t, c, θ) -> zero(x), NoisePrediction());

julia> d = Denoiser(Flow(), VpTimer(n_steps = 10, eps = 1e-3, tf = 0.99), p, DDIMIntegrator();
                    sample_shape = (2,));

julia> r = generate(d, nothing, nothing; n_particles = 5, rng = Xoshiro(0), history = RecordHistory());

julia> size(r.samples), eltype(r.samples), size(r.history), r.state.integrator_state.step
((2, 5), Float32, (2, 5, 11), 11)
```
"""
function generate(denoiser::AbstractDenoiser, c, θ; n_particles::Integer, rng = nothing,
                  noise = nothing, history::AbstractHistory = NoHistory(),
                  start::AbstractStart = FromNoise(),
                  strategy::AbstractLoopStrategy = TracedLoop())
    n_particles >= 1 || throw(ArgumentError("n_particles must be at least 1, got $n_particles"))
    base = base_denoiser(denoiser)
    T = number_type(base)
    x, source = initial_position(start, base, noise_source(rng, noise), T, Int(n_particles))
    state = DenoiserState(IntegratorState(x, 1, source))
    return run_generate(history, denoiser, state, n_steps(base.timer), c, θ, strategy)
end

# Exactly one of rng / noise (D16, D83).
noise_source(rng::AbstractRNG, ::Nothing) = RNGNoise(rng)
noise_source(::Nothing, noise::AbstractNoiseSource) = noise
noise_source(::Nothing, ::Nothing) = throw(ArgumentError(
    "generate needs exactly one of `rng` or `noise` (D16), got neither; " *
    "e.g. `rng = Xoshiro(0)`"))
function noise_source(rng, noise)
    rng !== nothing && noise !== nothing && throw(ArgumentError(
        "generate needs exactly one of `rng` or `noise` (D16), got both"))
    throw(ArgumentError(
        "`rng` must be an AbstractRNG and `noise` an AbstractNoiseSource (D83); got " *
        "rng::$(typeof(rng)), noise::$(typeof(noise))"))
end

# D72: x = σ(τ₁) ξ, the first draw of the run.
function initial_position(::FromNoise, base::Denoiser, source, ::Type{T}, n_particles::Int) where {T}
    ξ, source = draw(source, GaussianDraw(), T, (base.sample_shape..., n_particles))
    σ = noise_level(base.model, noise_end(base.timer, T))
    return σ .* ξ, source
end

function run_generate(::NoHistory, d, state, n, c, θ, strategy)
    step = (s, k, c, θ, y) -> denoiser_step(d, s, c, θ, y)
    final = run_steps(step, state, n, c, θ, nothing; strategy)   # y = nothing until M4 (D80)
    return (samples = final.integrator_state.position, state = final)
end

function run_generate(::RecordHistory, d, state, n, c, θ, strategy)
    x = state.integrator_state.position
    # Every entry starts as the initial position, so entry 1 is right and the buffer is
    # built from a (possibly traced) value on both paths.
    h = repeat(reshape(x, size(x)..., 1), ntuple(_ -> 1, ndims(x))..., n + 1)
    step = function (s, k, c, θ, y)
        ds = denoiser_step(d, s[1], c, θ, y)
        return (ds, write_history(s[2], ds.integrator_state.position, ds.integrator_state.step))
    end
    final, h = run_steps(step, (state, h), n, c, θ, nothing; strategy)
    return (samples = final.integrator_state.position, state = final, history = h)
end

# Writes x into entry i (the step dimension is last, D73). Plain index: in place into the
# buffer generate allocated (copied once on entry to run_steps, D39); never a caller's
# array. Traced index: method in jdlReactantExt (dynamic update slice).
function write_history(h::AbstractArray, x, i::Integer)
    selectdim(h, ndims(h), i) .= x
    return h
end