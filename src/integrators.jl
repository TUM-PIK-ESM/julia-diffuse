"""
    AbstractIntegrator

Supertype of integrators: the numerical method for one reverse step (D18, D69).

Required method (see the design specification, D69):
- [`integrator_step`](@ref)`(integrator, model, timer, predictor, state, c, θ)`
"""
abstract type AbstractIntegrator end

"""
    integrator_step(integrator, model, timer, predictor, state, c, θ) -> state′

One reverse step of `integrator` from the [`IntegratorState`](@ref) `state` (D69). The step
index is `state.step`: the step moves from `grid_time(timer, state.step, T)` to
`grid_time(timer, state.step + 1, T)` (D46), with `T = number_type(state.position)`, and
returns a new state with the counter incremented by one. Randomness comes only from
`state.noise` (D16, D68). Functional: `state` is not modified (D17).
"""
function integrator_step end

"""
    IntegratorState(position, step, noise)

State of the integrator layer: where the sample is, which step comes next, and where the
noise comes from (D18, D69).

# Formula
None.

# Conventions
- `position`: the sample array, batch (particle) dimension last (D13). Its number type is
  the number type of every step (D69).
- `step`: the step counter, 1 before the first step and ``n + 1`` after the last (D46); an
  `Int`, or traced under Reactant. It is the step index of [`integrator_step`](@ref).
- `noise`: an [`AbstractNoiseSource`](@ref) (D16, D68).
- Immutable: steps return new states (D17). [`run_steps`](@ref) copies the position and the
  counter on entry and leaves the noise source to its own rule (D39, D67, D68).

# Arguments
- `position`, `step`, `noise`: as above.

# Example
```jldoctest
julia> s = IntegratorState(zeros(2, 3), 1, RecordedNoise(ones(6)));

julia> s.step, size(s.position)
(1, (2, 3))
```
"""
struct IntegratorState{X, S, N<:AbstractNoiseSource}
    position::X
    step::S
    noise::N
end

copy_state(s::IntegratorState) =
    IntegratorState(copy_state(s.position), copy_state(s.step), copy_state(s.noise))
trace_state(s::IntegratorState) =
    IntegratorState(trace_state(s.position), trace_state(s.step), trace_state(s.noise))