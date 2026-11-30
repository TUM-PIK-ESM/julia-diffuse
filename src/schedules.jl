"""
    AbstractSchedule

Supertype of noise schedules ``\\beta(t)`` for the variance-preserving [`SDE`](@ref).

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

"""
    LinearSchedule(; b_min, b_max, T = 1)

Linear noise schedule for the variance-preserving [`SDE`](@ref).

# Formula
````math
\\beta(t) = \\beta_{\\min} + (\\beta_{\\max} - \\beta_{\\min}) \\frac{t}{T}, \\qquad
\\int_0^t \\beta(\\tau)\\, \\mathrm{d}\\tau = \\beta_{\\min} t + (\\beta_{\\max} - \\beta_{\\min}) \\frac{t^2}{2T}.
````

# Conventions
- Time runs from data to noise: ``t = 0`` is data, ``t = T`` is the noise end.
- Defined for ``t \\in [0, T]``; formulas are exact, with no clipping.
- Results have the number type of ``t``.

# Arguments
- `b_min`: noise rate ``\\beta_{\\min} \\ge 0`` at ``t = 0``.
- `b_max`: noise rate ``\\beta_{\\max} \\ge \\beta_{\\min}`` at ``t = T``.
- `T`: end of the time range, ``T > 0``. Default `1`.

# Example
````jldoctest
julia> LinearSchedule(b_min = 0.1, b_max = 20.0)
LinearSchedule{Float64}(0.1, 20.0, 1.0)
````
"""
struct LinearSchedule{R<:Real} <: AbstractSchedule
    b_min::R
    b_max::R
    T::R
end
LinearSchedule(; b_min, b_max, T = 1) = LinearSchedule(promote(b_min, b_max, T)...)

function beta(s::LinearSchedule, t)
    b_min, b_max, T = oftype(t, s.b_min), oftype(t, s.b_max), oftype(t, s.T)
    return b_min + (b_max - b_min) * t / T
end

function beta_integral(s::LinearSchedule, t)
    b_min, b_max, T = oftype(t, s.b_min), oftype(t, s.b_max), oftype(t, s.T)
    return b_min * t + (b_max - b_min) * t^2 / (2T)
end