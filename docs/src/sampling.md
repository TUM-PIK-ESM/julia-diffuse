# Sampling

This page walks from the components of a sampler to a call of [`generate`](@ref). Every
component is documented with its formula in the API reference; the
[examples](examples.md) show complete, runnable programs.

## The pieces

A sampler is built from four components and one network:

| Component | Role | Built-in |
| --- | --- | --- |
| Diffusion model | how data is noised: ``x_t = \alpha_t x_0 + \sigma_t \varepsilon`` | [`SDE`](@ref) with [`LinearSchedule`](@ref) or [`CosineSchedule`](@ref), [`Flow`](@ref), [`EDM`](@ref) |
| Timer | the grid of times the sampler steps through | [`VpTimer`](@ref), [`HeunTimer`](@ref) |
| Predictor | the network plus what it predicts | [`Predictor`](@ref) with a prediction type, e.g. [`VPrediction`](@ref) |
| Integrator | the numerical method for one step | [`EulerIntegrator`](@ref), [`HeunIntegrator`](@ref), [`DDIMIntegrator`](@ref), [`DPMpp2sIntegrator`](@ref), [`EulerMaruyamaIntegrator`](@ref) |

**Time runs from data to noise:** ``t = 0`` is data, the largest time is noise, for every
model. Sampling steps backwards, from the timer's noise end to its data end. Networks
trained with the opposite convention are wrapped once, e.g.
`f′ = (x, t, c, θ) -> f(x, 1 .- t, c, θ)`.

**The network is any function `f(x, t, c, θ)`**: `x` the noisy samples (particles in the
last dimension), `t` one time per particle, `c` the conditioning (or `nothing`), `θ` the
parameters. For Lux models, [`LuxNetwork`](@ref) does the wrapping and switches the model
to test mode.

```julia
model     = SDE(LinearSchedule(b_min = 0.1, b_max = 20.0))
timer     = VpTimer(n_steps = 100, eps = 1e-3, tf = 1.0)   # endpoints are required
predictor = Predictor(LuxNetwork(net, st), VPrediction())
denoiser  = Denoiser(model, timer, predictor, HeunIntegrator(); sample_shape = (64, 64, 1))
```

**Timers own the safe range.** Models are exact: some quantities are infinite at the ends
of the time axis (e.g. `Flow`'s drift at ``t = 1``). Choose `eps` / `tf` (or `t_min` /
`t_max`) inside the range the model's docstring states for your integrator.

**Choosing an integrator.** Deterministic integrators solve the probability-flow ODE:
`EulerIntegrator` and `DDIMIntegrator` (first order, one network call per step),
`HeunIntegrator` and `DPMpp2sIntegrator` (second order, two calls per step).
`EulerMaruyamaIntegrator` solves the reverse SDE (first order, one call, one noise draw per
step). Deterministic integrators accept stochastic churn,
`HeunIntegrator(churn = StochasticChurn(rate = 40))`. First-order methods need noticeably
more steps than second-order ones for the same accuracy, especially with churn.

**The [`Denoiser`](@ref)** is the one place where the components meet. It also fixes the
shape of one sample (without the particle dimension) and the number type, `Float32` by
default (`number_type = Float64` to change it).

## Generating samples

```julia
result = generate(denoiser, c, θ; n_particles = 16, rng = Xoshiro(0))
result.samples          # (sample_shape..., n_particles), the denoiser's number type
result.state            # the final DenoiserState (step counter, noise source, …)
```

Sampling starts from noise at the timer's noise end, ``x = \sigma(\tau_1)\,\xi``, and runs
`n_steps(timer)` denoiser steps. The start drops the (unknown) data term
``\alpha(\tau_1) x_0``; it is exact only where ``\alpha(\tau_1) = 0`` and good when
``\alpha(\tau_1)/\sigma(\tau_1)`` is small, which the timer's noise end controls.

**History.** `history = RecordHistory()` adds `result.history`: the positions at all
``n + 1`` grid times, shape `(sample_shape..., n_particles, n + 1)`, the first entry the
start, the last equal to `samples`. It costs memory proportional to the number of steps.

## Randomness

The generator is passed explicitly, and only to `generate`; the library never uses the
global generator. Exactly one of `rng` or `noise` must be given.

- **Plain Julia:** any `AbstractRNG`, e.g. `Xoshiro(0)`. Generators created from the same
  seed give identical samples; calling again with the same generator object gives new ones.
- **Compiled with Reactant:** a `ReactantRNG`, created *outside* the compiled function and
  passed in like any other input. Its state advances with every call, so repeated calls of
  the compiled function give fresh samples.

  ```julia
  rng = Reactant.ReactantRNG(Reactant.to_rarray(UInt64[1, 0]))
  ```

- Plain and Reactant generators produce different streams: a seed reproduces a run only
  on the same execution path.
- **`noise`** takes any noise source instead: a [`RecordedNoise`](@ref) replays given
  values exactly (e.g. to compare the two paths), custom sources implement
  [`AbstractNoiseSource`](@ref). `jdl.Testing.recorded_noise_for(denoiser, c, θ;
  n_particles, rng)` builds a recording of exactly the right length (it runs the sampler
  once to count).

## Conditioning

`c` is the conditioning passed to the network, e.g. a coarse field from a simulation:

- **Batched by you:** its last dimension is `n_particles`. To use one condition for all
  particles, repeat it, e.g. `repeat(c, 1, 1, n)`.
- **Same number type as the denoiser:** a `Float64` field for a `Float32` denoiser is an
  error with a message saying how to convert; the library never converts silently.
- `c = nothing` for an unconditional network.

`c` is never noised or denoised; it is passed unchanged to every network call.

## Inside compiled code

The library never compiles anything itself: `generate` is traced as part of *your*
compiled function, so a simulation step and the sampler become one program.

```julia
function simulation_step(u, θ, rng)
    x = generate(denoiser, u, θ; n_particles = size(u, ndims(u)), rng).samples
    return advance(u, x), x
end

compiled_step = Reactant.@compile simulation_step(u, θ, rng)
for _ in 1:n_steps_of_simulation
    u, x = compiled_step(u, θ, rng)
end
```

- **θ is an input, never captured:** new parameters (e.g. after a training update, or a
  different model variant) run on the same compiled program.
- **Inputs are not modified**, also under Reactant: the state you pass in is still intact
  after the call.
- **Sharding:** inputs sharded along the particle dimension work as they are; the library
  moves no data and places nothing on devices.
- `strategy` (`TracedLoop()` by default, or `UnrolledLoop()`) chooses how the step loop is
  compiled; it is experimental.

## Gradients

The sampler is differentiable with [Enzyme](https://github.com/EnzymeAD/Enzyme.jl), with
respect to θ and to positions, on both paths (first-order gradients). Noise sources are
never differentiated: draws are constants.

- With `RNGNoise` (the `rng` keyword) and under Reactant, natural annotations work.
- With a `RecordedNoise` **on plain arrays**, use Enzyme's runtime activity:
  `Enzyme.gradient(set_runtime_activity(Reverse), …)`.
- Second derivatives (gradients of gradients) work under Reactant only.

## Training

The library does not train; you write a short loss from [`forward_noise`](@ref) and
[`training_target`](@ref), which share their conventions with the sampler, and train with
Lux's own tools (see the [training example](examples.md)):

```julia
xt = forward_noise(model, x0, noise, t)             # t: one time per sample
target = training_target(VPrediction(), model, x0, noise, t)
out, st = net((xt, t, c), ps, st)
loss = sum(abs2, out .- target) / length(target)
```

Two practical notes for Enzyme:

- **Make globals used in the loss `const`** (or pass them as arguments). Non-constant
  globals make the loss type-unstable, and Enzyme's static analysis then fails with an
  `EnzymeRuntimeActivityError`.
- **Train under Reactant** (Lux's `reactant_device()`). On plain arrays, a model that
  receives `(x, t, c)` puts the training times — constant inputs — next to the
  differentiated `x_t`, which needs Enzyme's runtime activity
  (`AutoEnzyme(; mode = Enzyme.set_runtime_activity(Enzyme.Reverse))`). Under Reactant
  this works with natural annotations.