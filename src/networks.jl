"""
    LuxNetwork(model, st)

A Lux model as a network `f(x, t, c, θ)`, with θ the model's parameters `ps` (D6, D75, D84).
A convenience: any function with this signature is a network; this one saves Lux users the
wrapper and switches the state to test mode for them.

# Formula
```math
f(x, t, c, \\theta) = \\text{first}\\big(\\text{model}((x, t, c),\\ \\theta,\\ \\text{testmode}(st))\\big).
```

# Conventions
- The model receives the tuple `(x, t, c)`: `x` batched with the particle dimension last
  (D13), `t` a vector of length `n_particles` (D14), `c` batched or `nothing`, passed through
  unchanged (D15, D75). The model decides how to embed `t` and combine `c` (D7).
- `st` is switched to test mode once, at construction, and held constant; the state Lux
  returns is discarded (D6, D75). Dropout is inactive; normalization layers use their
  stored statistics.
- θ = `ps` is passed at every call, never stored (P2). No data is moved (D8, R1).
- Needs `using Lux`; the behavior lives in the Lux extension (D28, D84).

# Arguments
- `model`: a Lux model (`Lux.AbstractLuxLayer`).
- `st`: its state, e.g. from `Lux.setup`.

# Example
```julia
using Lux, Random
mlp = Chain(WrappedFunction(((x, t, c),) -> vcat(x, reshape(t, 1, :))),
            Dense(3 => 32, tanh), Dense(32 => 2))
ps, st = Lux.setup(Xoshiro(0), mlp)
predictor = Predictor(LuxNetwork(mlp, st), NoisePrediction())
# θ = ps in generate(denoiser, nothing, ps; …)
```
"""
struct LuxNetwork{M, S}
    model::M
    st::S
    LuxNetwork{M, S}(model::M, st::S) where {M, S} = new{M, S}(model, st)
end

# The constructor for Lux models is in jdlLuxExt (D84).
LuxNetwork(model, st) = throw(ArgumentError(
    "LuxNetwork needs a Lux model (a `Lux.AbstractLuxLayer`) and `using Lux`; got a " *
    "$(typeof(model)). Any function f(x, t, c, θ) can be used as a network directly (D6)."))