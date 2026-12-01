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