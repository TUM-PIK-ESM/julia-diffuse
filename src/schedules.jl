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

"""
    CosineSchedule(; s = 0.008, T = 1)

Cosine noise schedule of Nichol & Dhariwal (2021) for the variance-preserving [`SDE`](@ref).

# Formula
With ``u(t) = \\frac{t/T + s}{1 + s} \\cdot \\frac{\\pi}{2}``:
```math
\\alpha_t^2 = \\frac{\\cos^2 u(t)}{\\cos^2 u(0)}, \\qquad
\\beta(t) = \\frac{\\pi \\tan u(t)}{T (1 + s)}, \\qquad
\\int_0^t \\beta(\\tau)\\, \\mathrm{d}\\tau = 2 \\log \\frac{\\cos u(0)}{\\cos u(t)} .
```

# Conventions
- Time runs from data to noise: ``t = 0`` is data, ``t = T`` is pure noise
  (``\\alpha_T = 0``, ``\\sigma_T = 1``).
- ``\\beta`` is valid for ``t \\in [0, T)`` and infinite at ``t = T``; the integral, and
  hence ``\\alpha_t`` and ``\\sigma_t``, are valid on ``[0, T]``. Formulas are exact, with
  no clipping. Samplers must stop short of ``T`` when they need ``\\beta``, ``f`` or ``g``.
- Computed in an equivalent form that is exact at ``t = T`` and accurate near ``t = 0``
  in both precisions.
- Results have the number type of ``t``.

# Arguments
- `s`: offset ``s > 0`` keeping ``\\beta`` small near ``t = 0``. Default `0.008`.
- `T`: end of the time range, ``T > 0``. Default `1`.

# Example
```jldoctest
julia> CosineSchedule()
CosineSchedule{Float64}(0.008, 1.0)
```
"""
struct CosineSchedule{R<:Real} <: AbstractSchedule
    s::R
    T::R
end
CosineSchedule(; s = 0.008, T = 1) = CosineSchedule(promote(s, T)...)

# Angles for the numerically stable form: v(t) = (π/2)(T − t)/(T(1 + s)) is the angle
# remaining to π/2, so cos u(t) = sin v(t). v is computed from T − t so that it is exactly
# 0 at t = T in any evaluation order (XLA may reassociate arithmetic). d = v(0) − v(t).
function cosine_angles(sc::CosineSchedule, t)
    s, T = oftype(t, sc.s), oftype(t, sc.T)
    h = oftype(t, π) / 2
    v0 = h / (1 + s)
    d = h * t / (T * (1 + s))
    v = h * (T - t) / (T * (1 + s))
    return v0, d, v
end

function beta(sc::CosineSchedule, t)
    s, T = oftype(t, sc.s), oftype(t, sc.T)
    _, _, v = cosine_angles(sc, t)
    return oftype(t, π) * cos(v) / (T * (1 + s) * sin(v))
end

function beta_integral(sc::CosineSchedule, t)
    v0, d, v = cosine_angles(sc, t)
    # 2 log(sin v0 / sin v) = 2 log1p((sin v0 − sin v)/sin v), difference written as a product
    return 2 * log1p(2 * cos(v0 - d / 2) * sin(d / 2) / sin(v))
end