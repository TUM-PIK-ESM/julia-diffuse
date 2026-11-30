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
    AbstractSchedule

Supertype of noise schedules ``\\beta(t)`` for the variance-preserving [`SDE`].

Required methods (see the design specification, D53):
- [`beta`](@ref)`(schedule, t)`
- [`beta_integral`](@ref)`(schedule, t)`
"""
abstract type AbstractSchedule end

"""
    beta(schedule, t)

Noise rate ``\\beta(t)`` of `schedule` at the scalar time `t`, in the number type of `t`.
"""
function beta end

"""
    beta_integral(schedule, t)

Integrated noise rate ``\\int_0^t \\beta(\\tau)\\, \\mathrm{d}\\tau`` of `schedule` at the
scalar time `t`, in the number type of `t`.
"""
function beta_integral end