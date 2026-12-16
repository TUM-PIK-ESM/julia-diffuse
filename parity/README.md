# jdl ↔ Diffuse parity harness

**Not part of jdl.** D29 drops numerical parity with Diffuse; this folder is a one-off
cross-check against a working library. It is not in `test/`, not run by CI, and not a
dependency of the package. Delete it or keep it, as you like.

Reference: `diffuse-jax` 0.1.1 (PyPI; the Diffuse at diffuse.readthedocs.io; note that the
PyPI package `diffuse` is an unrelated library), JAX 0.12.1, float64.

## Files

- `diffuse_reference.py`: runs Diffuse and writes all inputs and outputs to `diffuse_refs.jl`
  (Julia literals, jdl layout: batch last, D13).
- `diffuse_refs.jl`: the generated references (so the Julia side runs without Python).
- `parity_tests.jl`: recomputes every case with jdl and compares; prints a summary table.

## Running

```sh
# optional: regenerate the references
pip install diffuse-jax
python parity/diffuse_reference.py parity/diffuse_refs.jl

# jdl side (any environment where `using jdl` works)
julia --project=. parity/parity_tests.jl
```

## What is compared

Only where both libraries implement the same formula and **no clip in Diffuse is active**:
VP `SDE(LinearSchedule(b_min = 0.1, b_max = 10))` on t ∈ [0.01, 1], `Flow` on [0.02, 0.95],
`EDM` on [0.01, 0.9]. The data is a 2-D, two-component Gaussian mixture with an exact score
(`test/references.jl` on the jdl side, an independent JAX implementation on the Diffuse side).

| Area | Cases |
| --- | --- |
| Models, schedules | α, σ, f, g; linear β and ∫β; cosine β |
| Timers | `VpTimer`, `HeunTimer` grids (Diffuse step s ↔ jdl k = s + 1, D46) |
| Conversions | all 16 pairs of score / noise / velocity / x₀, VP and Flow, 3 times each |
| Forward noising | `forward_noise` vs Diffuse's `path`, same noise |
| Trajectories | Euler, Heun, DDIM, DPM++(2S) × score / noise / x₀ networks × VP, Flow; 4 integrators with churn; Euler–Maruyama (50 steps). Same start, and Diffuse's Gaussian draws replayed in jdl through `RecordedNoise` |
| `generate` | jdl `generate` with `RecordHistory` vs Diffuse's `Denoiser.step` loop from the same x_T |

Expected divergences are checked to be *exactly* the documented ones where possible: EDM's
g (Diffuse g = 1; D52's identity gives √(2t)); cosine ∫β (Diffuse = jdl + log 0.9999, D57);
Euler–Maruyama on `Flow` (D66); EDM + Heun (through g); unscaled start of Diffuse's
`generate` (D72). Diffuse configurations that raise errors are recorded, and jdl is run on the
same configuration.

## Not covered

Float32 (Diffuse runs in float64 here); the Reactant path; gradients; conditional guidance
(M4).
