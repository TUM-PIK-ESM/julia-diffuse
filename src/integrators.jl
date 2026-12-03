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
    StochasticChurn(; rate, t_min = 0, t_max = Inf, noise_inflation = 1)

Stochastic churn: before a deterministic step, move the state forward in time and add
the matching amount of fresh noise (D62, EDM's churn in time units).

# Formula
For step ``k`` at ``t = \\tau_k`` with ``n`` steps:
```math
\\gamma = \\begin{cases} \\min(\\text{rate}/n,\\ \\sqrt 2 - 1) & t_{\\min} \\le t \\le t_{\\max} \\\\ 0 & \\text{otherwise} \\end{cases},
\\qquad \\hat t = \\min\\big(t (1 + \\gamma),\\ \\tau_1\\big),
```
```math
\\hat x = r\\,x + \\text{noise\\_inflation}\\cdot\\sqrt{\\hat\\sigma^2 - (r\\,\\sigma)^2}\\;\\varepsilon,
\\qquad r = \\hat\\alpha / \\alpha,
```
with ``\\alpha, \\sigma`` at ``t``, ``\\hat\\alpha, \\hat\\sigma`` at ``\\hat t``, ``\\tau_1`` the timer's
noise end (`noise_end`, D54) and ``\\varepsilon`` one standard normal draw of the sample's shape.

# Conventions
- Every step draws exactly one Gaussian array of the sample's shape, also outside the
  window, where it is multiplied by zero, so recordings have a predictable size (D62, D68).
- Exact (D45): no clamp. Where ``\\hat t = t`` (outside the window, or at the cap) the
  step is an exact no-op, also for gradients.
- Churn evaluates ``\\alpha`` at ``\\hat t``: the timer's safe range must keep ``\\alpha > 0``
  there (e.g. `Flow` near ``t = 1``).
- For `EDM` (``\\sigma = t``) this is EDM's noise-level churn; for other models, time is
  scaled (D46, D62).

# Arguments
- `rate`: churn strength ``\\ge 0`` (EDM's ``S_\\text{churn}``).
- `t_min`, `t_max`: the time window where churn is active (default: everywhere).
- `noise_inflation`: factor on the added noise ``\\ge 0`` (EDM's ``S_\\text{noise}``).

# Example
```jldoctest
julia> EulerIntegrator(churn = StochasticChurn(rate = 40)).churn.rate
40.0
```
```
"""
struct StochasticChurn{R<:Real} <: AbstractChurn
    rate::R
    t_min::R
    t_max::R
    noise_inflation::R
    function StochasticChurn(rate::R, t_min::R, t_max::R, noise_inflation::R) where {R<:Real}
        rate >= 0 || throw(ArgumentError("rate must be >= 0, got $rate"))
        t_min <= t_max || throw(ArgumentError("t_min must be <= t_max, got $t_min > $t_max"))
        noise_inflation >= 0 || throw(ArgumentError("noise_inflation must be >= 0, got $noise_inflation"))
        return new{R}(rate, t_min, t_max, noise_inflation)
    end
end
StochasticChurn(; rate, t_min = 0, t_max = Inf, noise_inflation = 1) =
    StochasticChurn(promote(float(rate), t_min, t_max, noise_inflation)...)

function churn_step(churn::StochasticChurn, model, timer, state, ::Type{T}) where {T}
    x, t = state.position, grid_time(timer, state.step, T)
    in_window = ifelse(t >= T(churn.t_min), t <= T(churn.t_max), false)
    γ = ifelse(in_window, min(T(churn.rate) / n_steps(timer), sqrt(T(2)) - 1), zero(T))
    t̂ = min(t * (1 + γ), noise_end(timer, T))
    r = signal_level(model, t̂) / signal_level(model, t)
    σ, σ̂ = noise_level(model, t), noise_level(model, t̂)
    ε, noise = draw(state.noise, GaussianDraw(), T, size(x))
    # Exactly zero when t̂ = t (then r = 1 exactly). The square root is taken of 1 there, so
    # the zero amplitude also has a zero gradient (sqrt has an infinite slope at 0).
    churned = t̂ > t
    variance = (σ̂ - r * σ) * (σ̂ + r * σ)
    amplitude = ifelse(churned, sqrt(ifelse(churned, variance, one(T))), zero(T))
    return r .* x .+ (T(churn.noise_inflation) * amplitude) .* ε, t̂, noise
end
    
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
- `churn`: `NoChurn()` (default) or `StochasticChurn`.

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

"""
    HeunIntegrator(; churn = NoChurn())

Heun's method (explicit trapezoidal rule) for the probability-flow ODE (D63).

# Formula
With ``(\\hat x_k, \\hat t_k)`` the state after churn (without churn ``(x_k, \\tau_k)``),
``\\Delta = \\tau_{k+1} - \\hat t_k`` and ``u`` the probability-flow velocity
([`VelocityPrediction`](@ref), D48):
```math
\\tilde x = \\hat x_k + u_1 \\Delta, \\quad u_1 = u(\\hat x_k, \\hat t_k), \\qquad
x_{k+1} = \\hat x_k + \\tfrac12 \\big(u_1 + u(\\tilde x, \\tau_{k+1})\\big)\\,\\Delta.
```

# Conventions
- Step ``k = `` `state.step` moves from ``\\tau_k`` to ``\\tau_{k+1}`` (D46, D69); the
  returned state has counter ``k + 1``.
- Two network evaluations per step, both requesting `VelocityPrediction()`.
- The correction is applied on every step, including the last: the grid never reaches
  ``t = 0`` (D46), so the last step evaluates the velocity at the timer's data-end time
  ``\\tau_{n+1}``, which must lie in the model's valid range (D63).
- Number type of `state.position` throughout (D5f, D69). Expected order 2.
- Randomness only through `churn` (D62); with `NoChurn()` nothing is drawn.

# Arguments
- `churn`: `NoChurn()` (default) or a [`StochasticChurn`](@ref).

# Example
```jldoctest
julia> p = Predictor((x, t, c, θ) -> one.(x), VelocityPrediction());

julia> timer = VpTimer(n_steps = 4, eps = 0.0, tf = 1.0);

julia> s = integrator_step(HeunIntegrator(), Flow(), timer, p,
                           IntegratorState([1.0 2.0], 1, RecordedNoise(Float64[])), nothing, nothing);

julia> s.position, s.step
([0.75 1.75], 2)
```
"""
struct HeunIntegrator{C<:AbstractChurn} <: AbstractIntegrator
    churn::C
end
HeunIntegrator(; churn::AbstractChurn = NoChurn()) = HeunIntegrator(churn)

function integrator_step(integrator::HeunIntegrator, model, timer, predictor,
                         state::IntegratorState, c, θ)
    T = number_type(state.position)
    x̂, t̂, noise = churn_step(integrator.churn, model, timer, state, T)
    t_next = grid_time(timer, state.step + 1, T)
    Δ = t_next - t̂
    u₁ = predict(VelocityPrediction(), predictor, model, x̂, t̂, c, θ)
    x̃ = x̂ .+ u₁ .* Δ
    u₂ = predict(VelocityPrediction(), predictor, model, x̃, t_next, c, θ)
    return IntegratorState(x̂ .+ (u₁ .+ u₂) .* (Δ / 2), state.step + 1, noise)
end

"""
    DDIMIntegrator(; churn = NoChurn())

The deterministic DDIM step: predict the clean sample and the noise once, then re-noise
them to the next time (D64).

# Formula
With ``(\\hat x_k, \\hat t_k)`` the state after churn (without churn ``(x_k, \\tau_k)``) and
``(\\hat x_0, \\hat\\varepsilon)`` predicted at ``(\\hat x_k, \\hat t_k)`` from one network evaluation:
```math
x_{k+1} = \\alpha(\\tau_{k+1})\\,\\hat x_0 + \\sigma(\\tau_{k+1})\\,\\hat\\varepsilon .
```

# Conventions
- Step ``k = `` `state.step` moves from ``\\tau_k`` to ``\\tau_{k+1}`` (D46, D69); the
  returned state has counter ``k + 1``.
- One network evaluation per step, requesting `(X0Prediction(), NoisePrediction())`
  together (D69). The pair is obtained through the conversion hub using only the divisions
  the network's own output type needs (D55, D64): none for a `VPrediction` network, so the
  step is valid on the whole time axis there; ``1/\\alpha`` for a `NoisePrediction` network.
- Number type of `state.position` throughout (D5f, D69). Expected order 1.
- Randomness only through `churn` (D62); with `NoChurn()` nothing is drawn.

# Arguments
- `churn`: `NoChurn()` (default) or a [`StochasticChurn`](@ref).

# Example
```jldoctest
julia> p = Predictor((x, t, c, θ) -> zero(x), NoisePrediction());

julia> timer = VpTimer(n_steps = 2, eps = 0.0, tf = 0.5);

julia> s = integrator_step(DDIMIntegrator(), Flow(), timer, p,
                           IntegratorState([0.5 1.0], 1, RecordedNoise(Float64[])), nothing, nothing);

julia> s.position
1×2 Matrix{Float64}:
 0.75  1.5
```
"""
struct DDIMIntegrator{C<:AbstractChurn} <: AbstractIntegrator
    churn::C
end
DDIMIntegrator(; churn::AbstractChurn = NoChurn()) = DDIMIntegrator(churn)

function integrator_step(integrator::DDIMIntegrator, model, timer, predictor,
                         state::IntegratorState, c, θ)
    T = number_type(state.position)
    x̂, t̂, noise = churn_step(integrator.churn, model, timer, state, T)
    t_next = grid_time(timer, state.step + 1, T)
    x0, ε = predict((X0Prediction(), NoisePrediction()), predictor, model, x̂, t̂, c, θ)
    x_next = signal_level(model, t_next) .* x0 .+ noise_level(model, t_next) .* ε
    return IntegratorState(x_next, state.step + 1, noise)
end