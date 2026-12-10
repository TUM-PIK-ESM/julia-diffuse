"""
    AbstractDenoiser

Supertype of denoisers: the orchestration layer of a sampler, one level above the
integrator (D18).

Required methods (see the design specification, D81):
- [`denoiser_step`](@ref)`(denoiser, state, c, θ, y)`
- [`base_denoiser`](@ref)`(denoiser)`

A custom denoiser holds a [`Denoiser`](@ref) (its components, sample shape and number type)
plus its own parts, and returns it from `base_denoiser` (D11, D81). Check a custom denoiser
with `jdl.Testing.test_denoiser_interface` (D82).
"""
abstract type AbstractDenoiser end

"""
    denoiser_step(denoiser, state, c, θ, y) -> state′

One step of `denoiser` from the [`DenoiserState`](@ref) `state` (D18, D80). The step index
is the counter in `state.integrator_state` (D69). `c` is the network conditioning, `θ` the
network parameters, and `y` the measurement (`nothing` for no measurement, D34, D80); all
three are passed unchanged by the loop (D19). Randomness comes only from the noise source in
`state.integrator_state` (D16, D18). Functional: `state` is not modified (D17).
"""
function denoiser_step end

"""
    base_denoiser(denoiser) -> Denoiser

The plain [`Denoiser`](@ref) that `denoiser` is built on: its model, timer, predictor,
integrator, sample shape and number type (D11, D81). A `Denoiser` is its own base.
`generate` reads the setup of a run from it.
"""
function base_denoiser end

"""
    Denoiser(model, timer, predictor, integrator; sample_shape, number_type = Float32)

The unconditional denoiser: the single place where model, timer, predictor and integrator
meet, together with the sample shape and number type (D11, D22, D78).

# Formula
One [`denoiser_step`](@ref) is one [`integrator_step`](@ref):
```math
\\text{state}_{k+1} = \\text{integrator\\_step}(\\text{integrator}, \\text{model}, \\text{timer}, \\text{predictor}, \\text{state}_k, c, \\theta).
```

# Conventions
- Samples have shape `(sample_shape..., n_particles)`, batch dimension last (D13);
  `n_particles` is given per call (D22, D74).
- Everything the denoiser creates (e.g. the initial position) has type `number_type` (D5f, D22).
- The measurement `y` is ignored (D80); the method-specific data of the state stays
  `nothing` (D79).
- A `Denoiser` is its own [`base_denoiser`](@ref) (D81).
- Steps reproduce the bare integrator trajectory bit for bit (D18).

# Arguments
- `model`: an [`AbstractDiffusionModel`](@ref).
- `timer`: an [`AbstractTimer`](@ref).
- `predictor`: a [`Predictor`](@ref) wrapping the network.
- `integrator`: an [`AbstractIntegrator`](@ref).
- `sample_shape`: required; a tuple of positive integers, the data dimensions of one sample.
- `number_type`: an `AbstractFloat` type. Default `Float32` (D5f).

# Example
```jldoctest
julia> p = Predictor((x, t, c, θ) -> one.(x), VelocityPrediction());

julia> d = Denoiser(Flow(), VpTimer(n_steps = 4, eps = 0.0, tf = 1.0), p, EulerIntegrator();
                    sample_shape = (1,), number_type = Float64);

julia> d.sample_shape
(1,)
```
"""
struct Denoiser{T<:AbstractFloat, M<:AbstractDiffusionModel, Ti<:AbstractTimer, P,
                I<:AbstractIntegrator, N} <: AbstractDenoiser
    model::M
    timer::Ti
    predictor::P
    integrator::I
    sample_shape::NTuple{N, Int}
end

function Denoiser(model::AbstractDiffusionModel, timer::AbstractTimer, predictor,
                  integrator::AbstractIntegrator; sample_shape, number_type = Float32)
    (number_type isa Type && number_type <: AbstractFloat) || throw(ArgumentError(
        "number_type must be a floating-point type (e.g. Float32), got $number_type (D78)"))
    (sample_shape isa Tuple && all(d -> d isa Integer && d > 0, sample_shape)) ||
        throw(ArgumentError(
            "sample_shape must be a tuple of positive integers (the data dimensions of " *
            "one sample, without n_particles), got $sample_shape (D78)"))
    shape = map(Int, sample_shape)
    return Denoiser{number_type, typeof(model), typeof(timer), typeof(predictor),
                    typeof(integrator), length(shape)}(model, timer, predictor, integrator, shape)
end

number_type(::Denoiser{T}) where {T} = T      # internal; the denoiser's number type (D22)

base_denoiser(d::Denoiser) = d

"""
    DenoiserState(integrator_state, method_data = nothing)

State of the denoiser layer: the wrapped integrator state plus a slot for data specific to
the denoising method (D18, D79).

# Formula
None.

# Conventions
- `integrator_state`: an [`IntegratorState`](@ref) (position, step counter, noise source,
  D69). Denoiser steps draw from its noise source (D16, D18).
- `method_data`: `nothing` for the unconditional [`Denoiser`](@ref); other denoisers store
  their own data, e.g. a named tuple of arrays (D79).
- Immutable: steps return new states (D17). [`run_steps`](@ref) copies and lifts both
  fields (D39, D67); a custom type in `method_data` needs its own `copy_state` and
  `trace_state` methods.

# Arguments
- `integrator_state`, `method_data`: as above.

# Example
```jldoctest
julia> s = DenoiserState(IntegratorState(zeros(2, 3), 1, RecordedNoise(ones(6))));

julia> s.integrator_state.step, s.method_data
(1, nothing)
```
"""
struct DenoiserState{I<:IntegratorState, D}
    integrator_state::I
    method_data::D
end
DenoiserState(integrator_state::IntegratorState) = DenoiserState(integrator_state, nothing)

copy_state(s::DenoiserState) =
    DenoiserState(copy_state(s.integrator_state), copy_state(s.method_data))
trace_state(s::DenoiserState) =
    DenoiserState(trace_state(s.integrator_state), trace_state(s.method_data))

function denoiser_step(d::Denoiser, state::DenoiserState, c, θ, y)
    s = integrator_step(d.integrator, d.model, d.timer, d.predictor, state.integrator_state, c, θ)
    return DenoiserState(s, state.method_data)
end