# Examples

Each example lives in its own folder under
[`examples/`](https://github.com/TUM-PIK-ESM/julia-diffuse/tree/main/examples), with its own
environment, runs on CPU, and runs in CI. From the repository root:

    julia --project=examples/<name> -e 'using Pkg; Pkg.develop(path = "."); Pkg.instantiate()'
    julia --project=examples/<name> examples/<name>/main.jl

## Gaussian mixture ("hello world")

[`examples/gaussian_mixture`](https://github.com/TUM-PIK-ESM/julia-diffuse/tree/main/examples/gaussian_mixture):
sampling a 2-D Gaussian mixture with its exact score, no training. Shows the network contract
`f(x, t, c, θ)` with a plain Julia function, and [`generate`](@ref).

## Training with Lux (modes 1 and 2)

[`examples/lux_training`](https://github.com/TUM-PIK-ESM/julia-diffuse/tree/main/examples/lux_training):
training a conditional model with Lux under Reactant, using [`forward_noise`](@ref) and
[`training_target`](@ref), then sampling with [`LuxNetwork`](@ref) conditioned on a live state.

## Sampling inside a compiled simulation step (mode 2)

[`examples/simulation_step`](https://github.com/TUM-PIK-ESM/julia-diffuse/tree/main/examples/simulation_step):
a toy simulation and the sampler compiled into one function by the user; the compiled step is
reused for every time step, and new parameters θ run without recompiling.