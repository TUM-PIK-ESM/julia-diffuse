"""
    AbstractTimer

Supertype of timers: the time grid a sampler steps through, from the noise end to the
data end.

A timer defines ``n + 1`` grid times ``\\tau_1 > \\tau_2 > \\dots > \\tau_{n+1}``; step
``k = 1, \\dots, n`` moves from ``\\tau_k`` to ``\\tau_{k+1}`` (D46).

Required methods (see the design specification, D54):
- [`n_steps`](@ref)`(timer)`
- [`grid_time`](@ref)`(timer, k, T)`

Derived for every timer: [`noise_end`](@ref), [`data_end`](@ref).
"""
abstract type AbstractTimer end

"""
    n_steps(timer)

Number of steps ``n`` of `timer`, as an `Int`. The grid has ``n + 1`` times.
"""
function n_steps end

"""
    grid_time(timer, k, T)

Grid time ``\\tau_k`` of `timer` for ``k = 1, \\dots, n + 1``, as a value of type `T`.
``\\tau_1`` is the noise end, ``\\tau_{n+1}`` the data end. `k` may be traced.
"""
function grid_time end

"""
    noise_end(timer, T)

First grid time ``\\tau_1`` (the noise end) of `timer`, as a value of type `T`.
"""
noise_end(timer, ::Type{T}) where {T} = grid_time(timer, 1, T)

"""
    data_end(timer, T)

Last grid time ``\\tau_{n+1}`` (the data end) of `timer`, as a value of type `T`.
"""
data_end(timer, ::Type{T}) where {T} = grid_time(timer, n_steps(timer) + 1, T)

"""
    VpTimer(; n_steps, eps, tf)

Uniform time grid from the noise end `tf` down to the data end `eps`.

# Formula
```math
\\tau_k = t_f + \\frac{k - 1}{n} (\\varepsilon - t_f), \\qquad k = 1, \\dots, n + 1 .
```

# Conventions
- ``\\tau_1 = t_f`` (noise end) and ``\\tau_{n+1} = \\varepsilon`` (data end), both exactly.
  Step ``k`` moves from ``\\tau_k`` to ``\\tau_{k+1}``.
- Endpoints have no defaults: the safe range depends on the model. Suitable choices:
  `tf = 1` for `SDE(LinearSchedule(…))`; for `SDE(CosineSchedule(…))` and `Flow`,
  `tf < 1` whenever the drift or diffusion coefficients are used (both are infinite at
  ``t = 1``); a small `eps > 0` wherever conversions divide by ``\\sigma_t``.
- Results have the requested number type `T`; `k` may be traced.

# Arguments
- `n_steps`: number of steps ``n \\ge 1``.
- `eps`: data end ``\\varepsilon \\ge 0``.
- `tf`: noise end ``t_f > \\varepsilon``.

# Example
```jldoctest
julia> timer = VpTimer(n_steps = 4, eps = 0.0, tf = 1.0);

julia> [grid_time(timer, k, Float32) for k in 1:5]
5-element Vector{Float32}:
 1.0
 0.75
 0.5
 0.25
 0.0
```
"""
struct VpTimer{R<:Real} <: AbstractTimer
    n_steps::Int
    eps::R
    tf::R
    function VpTimer(n_steps::Integer, eps::R, tf::R) where {R<:Real}
        n_steps >= 1 || throw(ArgumentError("n_steps must be at least 1, got $n_steps"))
        0 <= eps < tf || throw(ArgumentError("need 0 ≤ eps < tf, got eps = $eps, tf = $tf"))
        return new{R}(n_steps, eps, tf)
    end
end
VpTimer(; n_steps, eps, tf) = VpTimer(n_steps, promote(eps, tf)...)

n_steps(timer::VpTimer) = timer.n_steps

function grid_time(timer::VpTimer, k, ::Type{T}) where {T}
    n = timer.n_steps
    tf, eps = T(timer.tf), T(timer.eps)
    τ = tf + (k - 1) * one(T) / n * (eps - tf)
    # Endpoints selected exactly, independent of evaluation order.
    return ifelse(k == 1, tf, ifelse(k == n + 1, eps, τ))
end

"""
    HeunTimer(; n_steps, t_min, t_max, rho = 7)

Time grid with power-law spacing (Karras et al., 2022): uniform in ``t^{1/\\rho}``, so steps
are concentrated near the data end for ``\\rho > 1``.

# Formula
```math
\\tau_k = \\Big( t_{\\max}^{1/\\rho} + \\frac{k - 1}{n}
          \\big( t_{\\min}^{1/\\rho} - t_{\\max}^{1/\\rho} \\big) \\Big)^{\\rho},
\\qquad k = 1, \\dots, n + 1 .
```

# Conventions
- ``\\tau_1 = t_{\\max}`` (noise end) and ``\\tau_{n+1} = t_{\\min}`` (data end), both
  exactly. Step ``k`` moves from ``\\tau_k`` to ``\\tau_{k+1}``.
- A grid of *times*, usable with any model. For [`EDM`](@ref), time is the noise level,
  so these are EDM's noise levels; the standard choice there is `t_min = 0.002`,
  `t_max = 80`. For other models, `t_max` must lie within the model's time range.
- ``\\rho = 1`` gives uniform spacing, like [`VpTimer`](@ref).
- Results have the requested number type `T`; `k` may be traced.

# Arguments
- `n_steps`: number of steps ``n \\ge 1``.
- `t_min`: data end ``t_{\\min} \\ge 0``.
- `t_max`: noise end ``t_{\\max} > t_{\\min}``.
- `rho`: spacing exponent ``\\rho > 0``. Default `7`.

# Example
```jldoctest
julia> timer = HeunTimer(n_steps = 18, t_min = 0.002, t_max = 80.0);

julia> grid_time(timer, 1, Float64), grid_time(timer, 19, Float64)
(80.0, 0.002)
```
"""
struct HeunTimer{R<:Real} <: AbstractTimer
    n_steps::Int
    t_min::R
    t_max::R
    rho::R
    function HeunTimer(n_steps::Integer, t_min::R, t_max::R, rho::R) where {R<:Real}
        n_steps >= 1 || throw(ArgumentError("n_steps must be at least 1, got $n_steps"))
        0 <= t_min < t_max ||
            throw(ArgumentError("need 0 ≤ t_min < t_max, got t_min = $t_min, t_max = $t_max"))
        rho > 0 || throw(ArgumentError("rho must be positive, got $rho"))
        return new{R}(n_steps, t_min, t_max, rho)
    end
end
HeunTimer(; n_steps, t_min, t_max, rho = 7) = HeunTimer(n_steps, promote(t_min, t_max, rho)...)

n_steps(timer::HeunTimer) = timer.n_steps

function grid_time(timer::HeunTimer, k, ::Type{T}) where {T}
    n = timer.n_steps
    t_min, t_max, rho = T(timer.t_min), T(timer.t_max), T(timer.rho)
    a, b = t_max^(1 / rho), t_min^(1 / rho)
    τ = (a + (k - 1) * one(T) / n * (b - a))^rho
    # Endpoints selected exactly: (t^(1/ρ))^ρ is not exactly t in floating point.
    return ifelse(k == 1, t_max, ifelse(k == n + 1, t_min, τ))
end