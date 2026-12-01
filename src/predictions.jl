"""
    AbstractPrediction

Supertype of prediction types: the quantity a network outputs, or a caller requests.

Every prediction type is a linear combination of ``\\hat x_0`` and ``\\hat\\varepsilon``
given ``x_t = \\alpha_t \\hat x_0 + \\sigma_t \\hat\\varepsilon``, and converts through that
pair (D55). Required methods:
- [`to_x0_noise`](@ref)`(type, output, model, x, t)`
- [`from_x0_noise`](@ref)`(type, x0, noise, model, x, t)`
"""
abstract type AbstractPrediction end

"""
    to_x0_noise(type, output, model, x, t)

The pair ``(\\hat x_0, \\hat\\varepsilon)`` implied by `output`, a quantity of prediction
type `type`, at state `x` and time `t` under `model`. `t` is a scalar or an array
broadcastable against `x` (shape `(1, …, 1, n)`).
"""
function to_x0_noise end

"""
    from_x0_noise(type, x0, noise, model, x, t)

The quantity of prediction type `type` implied by the pair ``(\\hat x_0, \\hat\\varepsilon)``
= `(x0, noise)` at state `x` and time `t` under `model`. Also the training target for
`type` (D9a, D55). `t` as in [`to_x0_noise`](@ref).
"""
function from_x0_noise end

"""
    X0Prediction()

Prediction of the clean data ``\\hat x_0 = \\mathbb{E}[x_0 \\mid x_t]``.

# Formula
```math
\\hat\\varepsilon = \\frac{x_t - \\alpha_t \\hat x_0}{\\sigma_t} .
```

# Conventions
- Converting to the noise divides by ``\\sigma_t``: valid for ``\\sigma_t > 0``
  (not at the data end ``t = 0``).
- Results have the number type of the inputs.

# Arguments
None.

# Example
```jldoctest
julia> X0Prediction()
X0Prediction()
```
"""
struct X0Prediction <: AbstractPrediction end

from_x0_noise(::X0Prediction, x0, noise, model, x, t) = x0
function to_x0_noise(::X0Prediction, x0, model, x, t)
    α, σ = levels(model, t)
    return x0, @. (x - α * x0) / σ
end

"""
    NoisePrediction()

Prediction of the noise ``\\hat\\varepsilon = \\mathbb{E}[\\varepsilon \\mid x_t]``.

# Formula
```math
\\hat x_0 = \\frac{x_t - \\sigma_t \\hat\\varepsilon}{\\alpha_t} .
```

# Conventions
- Converting to the data divides by ``\\alpha_t``: valid for ``\\alpha_t > 0``
  (e.g. not at ``t = 1`` for [`Flow`](@ref)).
- Results have the number type of the inputs.

# Arguments
None.

# Example
```jldoctest
julia> NoisePrediction()
NoisePrediction()
```
"""
struct NoisePrediction <: AbstractPrediction end

from_x0_noise(::NoisePrediction, x0, noise, model, x, t) = noise
function to_x0_noise(::NoisePrediction, noise, model, x, t)
    α, σ = levels(model, t)
    return (@. (x - σ * noise) / α), noise
end

"""
    ScorePrediction()

Prediction of the score ``s = \\nabla_x \\log p_t(x_t)``.

# Formula
```math
s = -\\frac{\\hat\\varepsilon}{\\sigma_t}, \\qquad
\\hat\\varepsilon = -\\sigma_t s, \\qquad
\\hat x_0 = \\frac{x_t + \\sigma_t^2 s}{\\alpha_t} .
```

# Conventions
- Converting from the noise divides by ``\\sigma_t`` (valid for ``\\sigma_t > 0``);
  converting to the data divides by ``\\alpha_t`` (valid for ``\\alpha_t > 0``).
- Results have the number type of the inputs.

# Arguments
None.

# Example
```jldoctest
julia> ScorePrediction()
ScorePrediction()
```
"""
struct ScorePrediction <: AbstractPrediction end

function from_x0_noise(::ScorePrediction, x0, noise, model, x, t)
    _, σ = levels(model, t)
    return @. -noise / σ
end
function to_x0_noise(::ScorePrediction, score, model, x, t)
    α, σ = levels(model, t)
    noise = @. -σ * score
    return (@. (x - σ * noise) / α), noise
end

"""
    VPrediction()

Prediction of ``v = \\alpha_t \\hat\\varepsilon - \\sigma_t \\hat x_0``
(Salimans & Ho, 2022). Not the flow velocity: see [`VelocityPrediction`](@ref) (D35).

# Formula
```math
v = \\alpha_t \\hat\\varepsilon - \\sigma_t \\hat x_0, \\qquad
\\hat x_0 = \\frac{\\alpha_t x_t - \\sigma_t v}{\\alpha_t^2 + \\sigma_t^2}, \\qquad
\\hat\\varepsilon = \\frac{\\sigma_t x_t + \\alpha_t v}{\\alpha_t^2 + \\sigma_t^2} .
```

# Conventions
- No division by ``\\alpha_t`` or ``\\sigma_t``: the denominator
  ``\\alpha_t^2 + \\sigma_t^2`` is never zero, so conversions are valid on the whole time axis.
- Results have the number type of the inputs.

# Arguments
None.

# Example
```jldoctest
julia> VPrediction()
VPrediction()
```
"""
struct VPrediction <: AbstractPrediction end

function from_x0_noise(::VPrediction, x0, noise, model, x, t)
    α, σ = levels(model, t)
    return @. α * noise - σ * x0
end
function to_x0_noise(::VPrediction, v, model, x, t)
    α, σ = levels(model, t)
    x0 = @. (α * x - σ * v) / (α^2 + σ^2)
    noise = @. (σ * x + α * v) / (α^2 + σ^2)
    return x0, noise
end

"""
    VelocityPrediction()

Prediction of the probability-flow ODE velocity (D48), for every model:

# Formula
```math
u = f(t)\\, x_t - \\tfrac12 g(t)^2 \\nabla_x \\log p_t(x_t)
  = \\mathbb{E}[\\dot\\alpha_t x_0 + \\dot\\sigma_t \\varepsilon \\mid x_t] .
```
Computed through ``f`` and ``g``:
```math
u = f\\, x_t + \\frac{g^2}{2\\sigma_t} \\hat\\varepsilon, \\qquad
\\hat\\varepsilon = \\frac{2\\sigma_t (u - f\\, x_t)}{g^2}, \\qquad
\\hat x_0 = \\frac{x_t - \\sigma_t \\hat\\varepsilon}{\\alpha_t} .
```
For [`Flow`](@ref) this is the rectified-flow velocity ``\\mathbb{E}[\\varepsilon - x_0 \\mid x_t]``.

# Conventions
- Not Salimans–Ho ``v``: see [`VPrediction`](@ref) (D35).
- Conversions divide by ``\\sigma_t`` and ``g^2`` (valid for ``\\sigma_t > 0``, ``g > 0``;
  not at the data end), and converting to the data also by ``\\alpha_t``.
- Results have the number type of the inputs.

# Arguments
None.

# Example
```jldoctest
julia> VelocityPrediction()
VelocityPrediction()
```
"""
struct VelocityPrediction <: AbstractPrediction end

function from_x0_noise(::VelocityPrediction, x0, noise, model, x, t)
    _, σ = levels(model, t)
    f, g = coefficients(model, t)
    return @. f * x + g^2 / (2σ) * noise
end
function to_x0_noise(::VelocityPrediction, u, model, x, t)
    α, σ = levels(model, t)
    f, g = coefficients(model, t)
    noise = @. 2σ * (u - f * x) / g^2
    return (@. (x - σ * noise) / α), noise
end