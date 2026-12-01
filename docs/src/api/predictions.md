# Prediction types

Prediction types name what a network outputs (score, noise, velocity, v, or x₀), and `predict` converts between them.

```@meta
CurrentModule = jdl
```

## Interface

```@docs
AbstractPrediction
to_x0_noise
from_x0_noise
Predictor
predict
```

## Prediction types

```@docs
X0Prediction
NoisePrediction
ScorePrediction
VPrediction
VelocityPrediction
```