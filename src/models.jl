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