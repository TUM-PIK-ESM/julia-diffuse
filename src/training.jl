"""
    forward_noise(model, x0, noise, t)

Noise clean data `x0` to times `t` under `model` (D9a).

# Formula
```math
x_t = \\alpha_t x_0 + \\sigma_t \\varepsilon .
```

# Conventions
- Time runs from data to noise: ``t = 0`` is data (D45).
- `x0` and `noise` have the same shape, with the sample dimension last (D13).
- `t` is a vector with one time per sample (length ``n``), never a scalar (D14); it is
  reshaped internally to `(1, …, 1, n)`.
- `noise` is drawn by the caller; no random numbers are generated here (D16).
- Uses the same ``\\alpha_t``, ``\\sigma_t`` as the samplers, so training and sampling
  share one convention.
- Results have the number type of the inputs.

# Arguments
- `model`: an [`AbstractDiffusionModel`](@ref).
- `x0`: clean data, last dimension ``n``.
- `noise`: standard normal noise ``\\varepsilon``, same shape as `x0`.
- `t`: vector of ``n`` times.

# Example
```jldoctest
julia> forward_noise(Flow(), [1.0 1.0], [0.0 2.0], [0.0, 0.5])
1×2 Matrix{Float64}:
 1.0  1.5
```
"""
function forward_noise(model, x0, noise, t)
    check_training_inputs(x0, noise, t)
    α, σ = levels(model, conversion_time(t, x0))
    return @. α * x0 + σ * noise
end

"""
    training_target(type, model, x0, noise, t)

Training target of prediction type `type` for clean data `x0` noised with `noise` to
times `t` under `model` (D9a, D55).

# Formula
With ``x_t`` = [`forward_noise`](@ref)`(model, x0, noise, t)`, the target is
`from_x0_noise(type, x0, noise, model, x_t, t)`: the quantity of type `type` implied
by ``(x_0, \\varepsilon)``, e.g. ``\\varepsilon`` for [`NoisePrediction`](@ref).

# Conventions
- The same formula that sampling uses to convert a network output (D55), so a network
  trained on these targets is sampled with `Predictor(network, type)`.
- Shapes, `t` and `noise` as in [`forward_noise`](@ref).
- Results have the number type of the inputs.

# Arguments
- `type`: the [`AbstractPrediction`](@ref) the network is trained to output.
- `model`, `x0`, `noise`, `t`: as in [`forward_noise`](@ref).

# Example
```jldoctest
julia> training_target(VelocityPrediction(), Flow(), [1.0 1.0], [0.0 2.0], [0.0, 0.5])
1×2 Matrix{Float64}:
 -1.0  1.0
```
"""
function training_target(type::AbstractPrediction, model, x0, noise, t)
    xt = forward_noise(model, x0, noise, t)
    return from_x0_noise(type, x0, noise, model, xt, conversion_time(t, x0))
end

function check_training_inputs(x0, noise, t)
    size(noise) == size(x0) || throw(DimensionMismatch(
        "noise has size $(size(noise)), but x0 has size $(size(x0))"))
    check_training_time(t, size(x0, ndims(x0)))
    return nothing
end

check_training_time(t::Number, n) = throw(ArgumentError(
    "t must be a vector with one time per sample (length $n), not a scalar; " *
    "for one shared time use fill(t, $n)"))
function check_training_time(t::AbstractVector, n)
    length(t) == n || throw(DimensionMismatch(
        "t has length $(length(t)), but x0 has $n samples"))
    return nothing
end