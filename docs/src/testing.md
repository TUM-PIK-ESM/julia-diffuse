# Testing utilities

Tools in `jdl.Testing` for checking custom components (see the design
specification, D23 and D50). Functions that compile code need Reactant loaded.

```@docs
jdl.Testing.run_on_reactant
```

```@docs
jdl.Testing.for_each_precision
```

```@docs
jdl.Testing.check_paths
```

```@docs
jdl.Testing.check_gradient
```

```@docs
jdl.Testing.test_diffusion_model_interface
jdl.Testing.test_schedule_interface
jdl.Testing.test_timer_interface
jdl.Testing.test_prediction_interface
jdl.Testing.test_noise_source_interface
jdl.Testing.test_integrator_interface
jdl.Testing.test_denoiser_interface
```

## Sizing recorded noise

```@docs
jdl.Testing.count_draws
jdl.Testing.recorded_noise_for
```