# Timers

Timers define the time grid a sampler steps through, from the noise end to the data end.

```@meta
CurrentModule = jdl
```

## Interface

```@docs
AbstractTimer
n_steps
grid_time
noise_end
data_end
```

## Timers

```@docs
VpTimer
HeunTimer
```