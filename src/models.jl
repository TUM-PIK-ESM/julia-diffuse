# src/models.jl

"""
    AbstractDiffusionModel

Supertype of diffusion models: the forward process ``x_t = \\alpha_t x_0 + \\sigma_t \\varepsilon``.

Required methods (see the design specification, D52):
- [`signal_level`](@ref)`(model, t)`
- [`noise_level`](@ref)`(model, t)`
- [`sde_coefficients`](@ref)`(model, t)`
"""
abstract type AbstractDiffusionModel end

"""
    signal_level(model, t)

Signal level ``\\alpha_t`` of `model` at the scalar time `t`, in the number type of `t`.
"""
function signal_level end

# … the same pattern for noise_level, sde_coefficients,
#   AbstractSchedule, beta, beta_integral

"""
    noise_level(model, t)

Noise level ``\\sigma_t`` of `model` at the scalar time `t`, in the number type of `t`.
"""
function noise_level end

"""
    sde_coefficients(model, t)

Drift and diffusion coefficients `(f, g)` of the forward SDE
``\\mathrm{d}x = f(t)\\, x \\,\\mathrm{d}t + g(t)\\, \\mathrm{d}W`` at the scalar time `t`,
in the number type of `t`.
"""
function sde_coefficients end

"""
    SDE(schedule)

Variance-preserving diffusion model driven by a noise schedule ``\\beta``.

# Formula
```math
\\alpha_t = \\exp\\Big(-\\tfrac12 \\int_0^t \\beta(\\tau)\\, \\mathrm{d}\\tau\\Big), \\qquad
\\sigma_t = \\sqrt{1 - \\alpha_t^2}, \\qquad
f(t) = -\\tfrac12 \\beta(t), \\qquad g(t) = \\sqrt{\\beta(t)} .
```

# Conventions
- Time runs from data to noise: ``t = 0`` is data (``\\alpha_0 = 1``, ``\\sigma_0 = 0``).
- Valid on the schedule's time range; formulas are exact, with no clipping.
- ``\\alpha_t^2 + \\sigma_t^2 = 1`` for all ``t``.
- Results have the number type of ``t``.

# Arguments
- `schedule`: an [`AbstractSchedule`](@ref), e.g. [`LinearSchedule`](@ref).

# Example
```jldoctest
julia> SDE(LinearSchedule(b_min = 0.1, b_max = 20.0))
SDE{LinearSchedule{Float64}}(LinearSchedule{Float64}(0.1, 20.0, 1.0))
```
"""
struct SDE{S<:AbstractSchedule} <: AbstractDiffusionModel
    schedule::S
end

signal_level(m::SDE, t) = exp(-beta_integral(m.schedule, t) / 2)
noise_level(m::SDE, t) = sqrt(-expm1(-beta_integral(m.schedule, t)))

function sde_coefficients(m::SDE, t)
    b = beta(m.schedule, t)
    return (-b / 2, sqrt(b))
end

"""
    Flow()

Rectified-flow diffusion model: data and noise are joined by a straight line.

# Formula
```math
\\alpha_t = 1 - t, \\qquad \\sigma_t = t, \\qquad
f(t) = -\\frac{1}{1 - t}, \\qquad g(t) = \\sqrt{\\frac{2t}{1 - t}} .
```

# Conventions
- Time runs from data to noise: ``t = 0`` is data, ``t = 1`` is pure noise.
- ``\\alpha_t`` and ``\\sigma_t`` are valid for ``t \\in [0, 1]``; ``f`` and ``g`` for
  ``t \\in [0, 1)`` (both are infinite at ``t = 1``). Formulas are exact, with no clipping.
- Results have the number type of ``t``.
- The parameterization is fixed; there is no time-scale parameter.

# Arguments
None.

# Example
```jldoctest
julia> Flow()
Flow()
```
"""
struct Flow <: AbstractDiffusionModel end

signal_level(::Flow, t) = one(t) - t
noise_level(::Flow, t) = t

function sde_coefficients(::Flow, t)
    return (-one(t) / (one(t) - t), sqrt(2t / (one(t) - t)))
end

"""
    EDM()

Variance-exploding diffusion model of Karras et al. (EDM): time is the noise level.

# Formula
```math
\\alpha_t = 1, \\qquad \\sigma_t = t, \\qquad f(t) = 0, \\qquad g(t) = \\sqrt{2t} .
```

# Conventions
- Time runs from data to noise: ``t = 0`` is data. Time *is* the noise level, so the
  noise end (e.g. ``t = 80``) is chosen by the timer, not the model.
- Valid for ``t \\ge 0``. Formulas are exact, with no clipping.
- Results have the number type of ``t``.
- The parameterization is fixed; there is no time-scale parameter.

# Arguments
None.

# Example
```jldoctest
julia> EDM()
EDM()
```
"""
struct EDM <: AbstractDiffusionModel end

signal_level(::EDM, t) = one(t)
noise_level(::EDM, t) = t
sde_coefficients(::EDM, t) = (zero(t), sqrt(2t))

# Scalar parts of sde_coefficients, for broadcasting (Reactant cannot hold arrays of tuples).
drift_coefficient(model, t) = sde_coefficients(model, t)[1]
diffusion_coefficient(model, t) = sde_coefficients(model, t)[2]

# α, σ at a scalar time, or per sample for an array of times shaped (1, …, 1, n).
levels(model, t::Number) = (signal_level(model, t), noise_level(model, t))
levels(model, t::AbstractArray) = (signal_level.(Ref(model), t), noise_level.(Ref(model), t))

# f, g at a scalar time, or per sample.
coefficients(model, t::Number) = sde_coefficients(model, t)
coefficients(model, t::AbstractArray) = (drift_coefficient.(Ref(model), t), diffusion_coefficient.(Ref(model), t))