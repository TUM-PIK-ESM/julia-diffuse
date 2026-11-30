# Diffusion models and schedules

Diffusion models define how data is noised: ``x_t = \alpha_t x_0 + \sigma_t \varepsilon``.

```@meta
CurrentModule = jdl
```

## Interface

```@docs
AbstractDiffusionModel
signal_level
noise_level
sde_coefficients
```

## Schedules

```@docs
AbstractSchedule
beta
beta_integral
LinearSchedule
CosineSchedule
```

## Models

```@docs
SDE
Flow
EDM
```