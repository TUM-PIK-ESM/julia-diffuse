# jdl

**Diffusion-based generative modeling for Julia, built for Reactant.jl.**

jdl provides the components of score-based diffusion and flow-matching samplers
(diffusion models, noise schedules, time grids, prediction-type conversions,
integrators and noise sources) as small, composable and independently tested parts.
All public functions run on plain Julia arrays and can be traced unchanged by
[Reactant.jl](https://github.com/EnzymeAD/Reactant.jl), so sampling and training can be
compiled into the same XLA program as a physics simulation.

The library follows the concepts and component inventory of
[Diffuse](https://diffuse.readthedocs.io) (JAX/Flax), with an API based on Julia's
types and multiple dispatch. Its primary application is the statistical downscaling of
Earth System Model output, including online training with gradients through the sampler.

> **Note:** jdl is in pre-release development. The package name is provisional, the
> API is not yet stable, and the package is not registered.

## Contents

- [Design principles](#design-principles)
- [Features](#features)
- [Project status](#project-status)
- [Installation](#installation)
- [Usage](#usage)
- [Custom components](#custom-components)
- [Development](#development)
- [Documentation](#documentation)
- [Acknowledgements](#acknowledgements)

## Design principles

1. **The library never owns the compile boundary.** Every public function is traceable
   from within a user's compiled function; the core never calls `@compile`.
2. **Network parameters are explicit inputs.** Parameters are always passed as
   arguments and never captured in closures. This enables gradients with respect to the
   parameters and allows weights to change between calls without recompilation.
3. **Specification before integration.** Each component's docstring states its formula
   and conventions, and each component is tested in isolation against analytical
   references (Gaussian data, exact scores, exact probability-flow solutions) on both
   execution paths and in both Float32 and Float64.

## Features

| Area | Components |
| --- | --- |
| Diffusion models | `SDE` (variance preserving) with `LinearSchedule` or `CosineSchedule`; `Flow` (rectified flow); `EDM` |
| Time grids | `VpTimer` (uniform), `HeunTimer` (Karras spacing) |
| Prediction types | `ScorePrediction`, `NoisePrediction`, `VelocityPrediction`, `VPrediction`, `X0Prediction`; conversion via `predict` |
| Training building blocks | `forward_noise`, `training_target` |
| Integrators | `EulerIntegrator`, `HeunIntegrator`, `DDIMIntegrator`, `DPMpp2sIntegrator` (each with optional `StochasticChurn`); `EulerMaruyamaIntegrator` |
| Noise sources | `RNGNoise` (explicit generator), `RecordedNoise` (exact, ordered replay) |
| Iteration | `run_steps` with `TracedLoop` (a single compiled loop under Reactant) or `UnrolledLoop` |
| Verification | `jdl.Testing`: test harness and conformance tests for custom components |

All models share one time convention: `t = 0` corresponds to data and larger `t` to
noise. Samples are stored with the batch dimension last.

## Project status

| Milestone | Scope | Status |
| --- | --- | --- |
| M0 | Technical risk prototypes (nested automatic differentiation, traced loops) | Complete |
| M1: Foundations | Diffusion models and schedules, time grids, prediction-type conversions, training building blocks, test harness | Complete |
| M2: Stepping | Noise sources, integrator steps, loop primitive, integrator trajectories | Complete |
| M3: Sampling | Denoiser step, `generate`, Lux adapter, first examples | Complete |
| M4: Guidance and release | Linear conditional guidance, examples, GPU validation | Planned |


## Installation

jdl requires Julia 1.12. Until it is registered, install it from a local clone:

```julia
using Pkg
Pkg.develop(path = "path/to/jdl")
```

Reactant.jl, Enzyme.jl and Lux.jl are optional dependencies. Their integrations are
provided as package extensions and load automatically when the corresponding package is
loaded.

## Usage

The following example samples standard normal data under a variance-preserving SDE, for
which every noised marginal is standard normal and the exact score is `-x`.

```julia
using jdl, Random

model     = SDE(LinearSchedule(b_min = 0.1, b_max = 20.0))
timer     = VpTimer(n_steps = 100, eps = 1e-3, tf = 1.0)
predictor = Predictor((x, t, c, θ) -> -x, ScorePrediction())   # network f(x, t, c, θ)
denoiser  = Denoiser(model, timer, predictor, HeunIntegrator(); sample_shape = (2,))

result  = generate(denoiser, nothing, nothing; n_particles = 1000, rng = Xoshiro(0))
samples = result.samples                              # 2 × 1000 Matrix{Float32}
```

The same call is traced as part of your own compiled function. Random number generators
are always explicit; under Reactant, a `ReactantRNG` is created outside the compiled
function and passed in, and parameters θ are inputs, so new θ need no recompilation.

```julia
using Reactant

sample   = (c, θ, rng) -> generate(denoiser, c, θ; n_particles = 1000, rng).samples
rng      = Reactant.ReactantRNG(Reactant.to_rarray(UInt64[1, 0]))
compiled = Reactant.@compile sample(nothing, nothing, rng)
samples  = compiled(nothing, nothing, rng)            # fresh draws on every call
```

See the documentation's "Sampling" page for conditioning, history, gradients and training,
and `examples/` for runnable programs (a Gaussian mixture, Lux training, sampling inside a
compiled simulation step).

## Custom components

Each component kind is defined by an abstract type with a short list of required
methods, for example `AbstractDiffusionModel`, `AbstractSchedule`, `AbstractTimer`,
`AbstractPrediction`, `AbstractNoiseSource`, `AbstractIntegrator` and `AbstractDenoiser`. For each,
`jdl.Testing` provides a conformance test that checks number-type preservation,
functional behavior, traceability under Reactant and differentiability with Enzyme:

```julia
using jdl, Reactant, Enzyme
using jdl.Testing: test_integrator_interface

test_integrator_interface(MyIntegrator())
```

Custom loop strategies are not yet supported; their interface will be defined together
with checkpointed loops.

## Development

Run the test suite (plain Julia and Reactant on CPU, Float32 and Float64):

```sh
julia --project=test -e 'using Pkg; Pkg.test()'
```

Run the sharding tests on four simulated devices:

```sh
JDL_TEST_GROUP=sharding XLA_FLAGS=--xla_force_host_platform_device_count=4 \
    julia --project=. -e 'using Pkg; Pkg.test()'
```

Build the documentation, including doctests:

```sh
julia --project=docs docs/make.jl
```

Reactant, ReactantCore, Enzyme and Lux are pinned to exact versions in `Project.toml`
while the underlying tracing and differentiation features mature.

## Documentation

The API reference is generated from the docstrings with Documenter.jl (`docs/`). Each
docstring specifies the component's formula and conventions, and the test suite checks
the implementation against it. Design decisions and their rationale are recorded as
numbered entries in the project specification, which is maintained together with the
milestone documents.

## Acknowledgements

The concepts and component inventory of jdl follow
[Diffuse](https://diffuse.readthedocs.io). Diffuse serves as a design reference only;
jdl is verified against analytical references rather than against Diffuse's numerical
output.