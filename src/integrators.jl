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

# Churn (D62) is a component of the deterministic integrators. Internal supertype: custom
# churn is not part of D62's interface.
abstract type AbstractChurn end

"""
    NoChurn()

No stochastic churn: a step starts from the current state (D62). Draws no noise, so
deterministic integrators stay deterministic.

# Formula
``\\hat x_k = x_k``, ``\\hat t_k = \\tau_k``.

# Conventions
- Default churn of every deterministic integrator (D44, D62).

# Arguments
None.

# Example
```jldoctest
julia> EulerIntegrator().churn
NoChurn()
```
"""
struct NoChurn <: AbstractChurn end

# The state a step starts from after churn (D62): (x̂, t̂, noise′).
churn_step(::NoChurn, model, timer, state, ::Type{T}) where {T} =
    (state.position, grid_time(timer, state.step, T), state.noise)

"""
    EulerIntegrator(; churn = NoChurn())

Euler's method for the probability-flow ODE (D63).

# Formula
With ``(\\hat x_k, \\hat t_k)`` the state after churn (without churn ``(x_k, \\tau_k)``) and
``u`` the probability-flow velocity ([`VelocityPrediction`](@ref), D48):
```math
x_{k+1} = \\hat x_k + u(\\hat x_k, \\hat t_k)\\,(\\tau_{k+1} - \\hat t_k).
```

# Conventions
- Step ``k = `` `state.step` moves from ``\\tau_k`` to ``\\tau_{k+1}`` (D46, D69); the
  returned state has counter ``k + 1``.
- One network evaluation per step, requesting `VelocityPrediction()`.
- Number type of `state.position` throughout (D5f, D69). Expected order 1.
- Randomness only through `churn` (D62); with `NoChurn()` nothing is drawn.

# Arguments
- `churn`: `NoChurn()` (default).

# Example
```jldoctest
julia> p = Predictor((x, t, c, θ) -> one.(x), VelocityPrediction());

julia> timer = VpTimer(n_steps = 4, eps = 0.0, tf = 1.0);

julia> s = integrator_step(EulerIntegrator(), Flow(), timer, p,
                           IntegratorState([1.0 2.0], 1, RecordedNoise(Float64[])), nothing, nothing);

julia> s.position, s.step
([0.75 1.75], 2)
```
"""
struct EulerIntegrator{C<:AbstractChurn} <: AbstractIntegrator
    churn::C
end
EulerIntegrator(; churn::AbstractChurn = NoChurn()) = EulerIntegrator(churn)

function integrator_step(integrator::EulerIntegrator, model, timer, predictor,
                         state::IntegratorState, c, θ)
    T = number_type(state.position)
    x̂, t̂, noise = churn_step(integrator.churn, model, timer, state, T)
    t_next = grid_time(timer, state.step + 1, T)
    u = predict(VelocityPrediction(), predictor, model, x̂, t̂, c, θ)
    return IntegratorState(x̂ .+ u .* (t_next - t̂), state.step + 1, noise)
end