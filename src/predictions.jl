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
- For [`Flow`](@ref) and [`EDM`](@ref), conversions use the closed forms
  ``u = \\varepsilon - x_0`` and ``u = \\varepsilon``, valid on the whole time axis.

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

# Number type of an array (extended in the Reactant extension for traced arrays).
number_type(x::AbstractArray) = eltype(x)

"""
    Predictor(network, output; trained_under = nothing)

Wraps a network ``f(x, t, c, \\theta)`` and declares what it outputs.

# Formula
The network is called as `network(x, t, c, θ)` with
- `x`: the state, last dimension ``n_{\\text{particles}}`` (D13);
- `t`: a vector of length ``n_{\\text{particles}}`` (D14);
- `c`: the context, `nothing` or an array with last dimension ``n_{\\text{particles}}`` (D15, D26);
- `θ`: the parameters, any nested structure of arrays (D6, P2).

# Conventions
- `output` is the [`AbstractPrediction`](@ref) the network was trained to produce.
- `trained_under`: cross-process sampling is not implemented yet (D27); only the default
  `nothing` (the model used for sampling) is accepted.

# Arguments
- `network`: a function `(x, t, c, θ) -> output`.
- `output`: the network's prediction type, e.g. `NoisePrediction()`.
- `trained_under`: keep the default.

# Example
```jldoctest
julia> p = Predictor((x, t, c, θ) -> θ .* x, NoisePrediction());

julia> p.output
NoisePrediction()
```
"""
struct Predictor{F,P<:AbstractPrediction,M}
    network::F
    output::P
    trained_under::M
end
Predictor(network, output::AbstractPrediction; trained_under = nothing) =
    Predictor(network, output, trained_under)

"""
    predict(target, predictor, model, x, t, c, θ)

Evaluate `predictor`'s network at `(x, t, c, θ)` and return the quantity of prediction
type `target` under `model` (D20).

# Formula
For a network of output type ``A`` and a requested type ``B``: the output unchanged if
``A = B``, otherwise `from_x0_noise(B, to_x0_noise(A, output, …)…)` (D55).

# Conventions
- `t` is a scalar (expanded to a vector of length ``n_{\\text{particles}}`` for the
  network) or a vector of length ``n_{\\text{particles}}``, used as is (D14).
- `c` is `nothing` or an array with last dimension ``n_{\\text{particles}}`` and the number
  type of `x` (D15, D24, D26). Mismatches are errors, never converted silently.
- Checks use only sizes and types: under Reactant they run once, at trace time.
- Domains of validity: see each prediction type.

# Arguments
- `target`: the requested [`AbstractPrediction`](@ref).
- `predictor`: a [`Predictor`](@ref).
- `model`: an [`AbstractDiffusionModel`](@ref).
- `x`, `t`, `c`, `θ`: as described above.

# Example
```jldoctest
julia> p = Predictor((x, t, c, θ) -> zero(x), NoisePrediction());

julia> predict(X0Prediction(), p, Flow(), [0.5 1.0], 0.5, nothing, nothing)
1×2 Matrix{Float64}:
 1.0  2.0
```
"""
function predict(target::AbstractPrediction, predictor::Predictor, model, x, t, c, θ)
    output, tc = network_output(predictor, x, t, c, θ)
    return convert_prediction(target, predictor.output, output, model, x, tc)
end

"""
    predict(targets::Tuple, predictor, model, x, t, c, θ)

Evaluate `predictor`'s network once and return the quantities of all prediction types in
`targets`, as a tuple in the same order (D69).

# Formula
Entry ``i`` is `predict(targets[i], predictor, model, x, t, c, θ)`, computed from a single
network evaluation.

# Conventions
- Each entry goes through exactly the path of a single `predict` call (including
  model-specific conversions, D55), so it is bit-for-bit equal to that call.
- `t`, `c` and the checks are as for a single target.

# Arguments
- `targets`: a non-empty tuple of [`AbstractPrediction`](@ref)s.
- the rest as for a single target.

# Example
```jldoctest
julia> p = Predictor((x, t, c, θ) -> zero(x), NoisePrediction());

julia> x0, noise = predict((X0Prediction(), NoisePrediction()), p, Flow(), [0.5 1.0], 0.5, nothing, nothing);

julia> x0
1×2 Matrix{Float64}:
 1.0  2.0
```
"""
function predict(targets::Tuple{AbstractPrediction, Vararg{AbstractPrediction}},
                 predictor::Predictor, model, x, t, c, θ)
    output, tc = network_output(predictor, x, t, c, θ)
    return map(target -> convert_prediction(target, predictor.output, output, model, x, tc), targets)
end

# One network evaluation with the boundary checks (D14, D15, D24, D27); returns the output
# and `t` shaped for the conversions. Shared by both `predict` methods, so they agree exactly.
function network_output(predictor::Predictor, x, t, c, θ)
    check_trained_under(predictor)
    n = size(x, ndims(x))
    check_context(c, x, n)
    output = predictor.network(x, network_time(t, n), c, θ)
    return output, conversion_time(t, x)
end

# Hub conversion (D55); a method for a specific pair of types overrides it by dispatch.
function convert_prediction(target, source, output, model, x, t)
    x0, noise = to_x0_noise(source, output, model, x, t)
    return from_x0_noise(target, x0, noise, model, x, t)
end
convert_prediction(::P, ::P, output, model, x, t) where {P<:AbstractPrediction} = output

check_trained_under(p::Predictor) = p.trained_under === nothing ||
    throw(ArgumentError("cross-process sampling is not implemented yet (D27): " *
                        "remove the `trained_under` keyword from the Predictor"))

check_context(::Nothing, x, n) = nothing
function check_context(c::AbstractArray, x, n)
    size(c, ndims(c)) == n || throw(DimensionMismatch(
        "the last dimension of c is $(size(c, ndims(c))), but x has $n particles; " *
        "c must have one entry per particle (e.g. repeat(c, 1, …, $n))"))
    Tc, Tx = number_type(c), number_type(x)
    Tc == Tx || throw(ArgumentError(
        "c is $Tc but the state is $Tx; convert with `$Tx.(c)`"))
    return nothing
end

# t as the network sees it: always a vector of length n (D14).
network_time(t::Number, n) = fill(t, n)
function network_time(t::AbstractVector, n)
    length(t) == n || throw(DimensionMismatch(
        "t has length $(length(t)), but x has $n particles"))
    return t
end

# t as the conversions see it: a scalar, or per-sample shaped (1, …, 1, n) to broadcast against x.
conversion_time(t::Number, x) = t
conversion_time(t::AbstractVector, x) = reshape(t, ntuple(_ -> 1, ndims(x) - 1)..., length(t))

# Closed forms for models where the general route through f and g is singular at an end of
# the time axis although the velocity is finite there (determined by the WP6 domain tests).
# Flow: x = (1 − t) x₀ + t ε, u = ε − x₀.
from_x0_noise(::VelocityPrediction, x0, noise, ::Flow, x, t) = @. noise - x0
to_x0_noise(::VelocityPrediction, u, ::Flow, x, t) = ((@. x - t * u), (@. x + (1 - t) * u))
# EDM: x = x₀ + t ε, u = ε.
from_x0_noise(::VelocityPrediction, x0, noise, ::EDM, x, t) = noise
to_x0_noise(::VelocityPrediction, u, ::EDM, x, t) = ((@. x - t * u), u)