"""Diffuse (diffuse-jax 0.1.1) side of the jdl <-> Diffuse parity harness.

Not part of jdl (D29: no numerical parity). A one-off cross-check, run in isolation.

Runs Diffuse in float64 and writes every input and output to `diffuse_refs.jl`, a Julia
file defining `const REFS = Dict{String,Any}(...)`. Arrays are stored as Julia arrays in
jdl's layout (batch last, D13): a Diffuse array of shape (N, d) is written as (d, N).

Cases are restricted to parameter ranges where *no clip in Diffuse is active*:
  VP:   LinearSchedule(b_min=0.1, b_max=10), t in [0.01, 1]  -> alpha in (0.08, 0.9995),
        sigma in (0.045, 0.997): inside Diffuse's clip ranges [0.001, 0.9999].
  Flow: t in [0.02, 0.95], inside Diffuse's clip range [0.001, 0.999].
  EDM:  t in [0.01, 0.9],  inside Diffuse's sigma clip [0.001, 0.999].
Expected divergences (D45, D57, D66, D72) are run as separate "divergence" cases.
"""
import json
import sys

import jax
import jax.numpy as jnp
import numpy as np

jax.config.update("jax_enable_x64", True)

from diffuse.diffusion.sde import SDE, Flow, EDM, LinearSchedule, CosineSchedule, SDEState
from diffuse.timer.base import VpTimer, HeunTimer
from diffuse.predictor import Predictor
from diffuse.integrator.base import IntegratorState
from diffuse.integrator.deterministic import (EulerIntegrator, HeunIntegrator,
                                              DDIMIntegrator, DPMpp2sIntegrator)
from diffuse.integrator.stochastic import EulerMaruyamaIntegrator
from diffuse.denoisers.denoiser import Denoiser

OUT = sys.argv[1] if len(sys.argv) > 1 else "diffuse_refs.jl"
REFS = {}

# ---------------------------------------------------------------- data: Gaussian mixture
D, N = 2, 16                                  # data dimension, particles
W = np.array([0.3, 0.7])
MU = np.array([[-1.5, 0.5], [1.0, -0.75]])    # (K, d)
S = np.array([0.4, 0.6])
REFS["mixture"] = dict(weights=W, means=MU.T, stds=S)   # means stored (d, K)


def mixture_quantities(x, a, s):
    """Exact score, E[x0|x], E[eps|x] of the noised mixture; x is (N, d), a, s scalars."""
    V = a**2 * S**2 + s**2                                # (K,)
    diff = x[:, None, :] - a * MU[None, :, :]             # (N, K, d)
    logp = jnp.log(W) - D * jnp.log(2 * jnp.pi * V) / 2 - jnp.sum(diff**2, -1) / (2 * V)
    r = jax.nn.softmax(logp, axis=1)[:, :, None]          # (N, K, 1)
    score = jnp.sum(r * (-diff / V[None, :, None]), 1)
    x0 = jnp.sum(r * (MU[None] + (a * S**2 / V)[None, :, None] * diff), 1)
    eps = jnp.sum(r * ((s / V)[None, :, None] * diff), 1)
    return score, x0, eps


def network(model, kind):
    def f(x, t):
        sc, x0, eps = mixture_quantities(x, model.signal_level(t), model.noise_level(t))
        return dict(score=sc, x0=x0, noise=eps)[kind]
    return f


def jl(a):
    """Diffuse layout (N, d, ...) -> jdl layout (d, N) for 2-D arrays."""
    a = np.asarray(a, dtype=np.float64)
    return a.T if a.ndim == 2 else a


key = jax.random.PRNGKey(20261216)
def next_key():
    global key
    key, k = jax.random.split(key)
    return k


# ---------------------------------------------------------------- models
VP = SDE(LinearSchedule(b_min=0.1, b_max=10.0, t0=0.0, T=1.0))
FLOW = Flow(tf=1.0)
EDMM = EDM(tf=1.0)
MODELS = {"vp_linear": (VP, 0.01, 1.0), "flow": (FLOW, 0.02, 0.95), "edm": (EDMM, 0.01, 0.9)}

# ---------------------------------------------------------------- tier-0: pure functions
for name, (m, lo, hi) in MODELS.items():
    ts = np.linspace(lo, hi, 25)
    f, g = m.sde_coefficients(jnp.asarray(ts))
    REFS[f"levels/{name}"] = dict(t=ts, alpha=np.asarray(m.signal_level(jnp.asarray(ts))),
                                  sigma=np.asarray(m.noise_level(jnp.asarray(ts))),
                                  f=np.asarray(f), g=np.asarray(g))

ts = np.linspace(0.0, 1.0, 25)
REFS["schedule/linear"] = dict(t=ts, beta=np.asarray(VP.beta(jnp.asarray(ts))),
                               integral=np.asarray(VP.beta.integrate(jnp.asarray(ts), 0 * jnp.asarray(ts))))

# Cosine: beta unclipped when b_min=0, b_max huge; Diffuse's integral clips alpha_bar to
# [0.001, 0.9999] (incl. alpha_bar(0) = 1 -> 0.9999), so alpha/sigma differ (D57, divergence).
COS = SDE(CosineSchedule(b_min=0.0, b_max=1e12, t0=0.0, T=1.0))
ts = np.linspace(0.05, 0.9, 18)
REFS["schedule/cosine"] = dict(t=ts, beta=np.asarray(COS.beta(jnp.asarray(ts))),
                               integral=np.asarray(COS.beta.integrate(jnp.asarray(ts), 0 * jnp.asarray(ts))),
                               alpha=np.asarray(COS.signal_level(jnp.asarray(ts))),
                               sigma=np.asarray(COS.noise_level(jnp.asarray(ts))))

# Timers: Diffuse step s = 0..n  <->  jdl k = s + 1 (D46)
REFS["timer/vp"] = dict(n=10, eps=1e-2, tf=1.0,
                        grid=np.array([float(VpTimer(n_steps=10, eps=1e-2, tf=1.0)(s)) for s in range(11)]))
REFS["timer/heun"] = dict(n=10, t_min=0.002, t_max=80.0, rho=7.0,
                          grid=np.array([float(HeunTimer(n_steps=10, rho=7.0, sigma_min=0.002, sigma_max=80.0)(s))
                                         for s in range(11)]))

# Prediction conversions: network returns a fixed array; all 4 x 4 pairs, VP and Flow.
DTYPES = ["score", "noise", "velocity", "x0"]
for name in ["vp_linear", "flow"]:
    m, lo, hi = MODELS[name]
    for t in [lo + 0.1 * (hi - lo), 0.5 * (lo + hi), hi - 0.1 * (hi - lo)]:
        x = np.asarray(jax.random.normal(next_key(), (N, D)))
        out = np.asarray(jax.random.normal(next_key(), (N, D)))
        res = {}
        for src in DTYPES:
            p = Predictor(m, lambda x_, t_, out=out: jnp.asarray(out), src)
            for tgt in DTYPES:
                res[f"{src}->{tgt}"] = jl(getattr(p, tgt)(jnp.asarray(x), t))
        REFS[f"convert/{name}/t={t:.4f}"] = dict(t=t, x=jl(x), output=jl(out), results=res)

# Forward noising: x_t = alpha x0 + sigma eps (Diffuse's path, D9a / D60)
for name in ["vp_linear", "flow", "edm"]:
    m, lo, hi = MODELS[name]
    x0 = np.asarray(jax.random.normal(next_key(), (N, D)))
    tvec = np.asarray(jax.random.uniform(next_key(), (N,), minval=lo, maxval=hi))
    st, eps = m.path(next_key(), SDEState(jnp.asarray(x0), jnp.asarray(tvec)[:, None]),
                     jnp.asarray(tvec)[:, None], return_noise=True)
    REFS[f"forward/{name}"] = dict(x0=jl(x0), t=tvec, noise=jl(eps), xt=jl(st.position))


# ---------------------------------------------------------------- trajectories
def run_trajectory(integrator, m, net_kind, x_init, n_steps, draws_per_step):
    """Run Diffuse's integrator step by step on the full (N, d) batch, recording the
    Gaussian draws it makes (regenerated from the state's key, exactly as Diffuse draws)."""
    pred = Predictor(m, network(m, net_kind), net_kind)
    state = IntegratorState(jnp.asarray(x_init), next_key(), 0)
    traj, noise = [np.asarray(x_init)], []
    for _ in range(n_steps):
        if draws_per_step:
            noise.append(np.asarray(jax.random.normal(state.rng_key, state.position.shape)))
        state = integrator(state, pred)
        traj.append(np.asarray(state.position))
    # recording in jdl order: per step, one draw of shape (d, N) column-major
    #   == (N, d) row-major, so C-order flatten of each (N, d) draw.
    rec = np.concatenate([z.reshape(-1) for z in noise]) if noise else np.zeros(0)
    return np.stack([jl(p) for p in traj], axis=-1), rec   # (d, N, n+1)


def traj_case(name, model_name, timer_kind, integ_kind, net_kind, churn=None, n=8):
    m, lo, hi = MODELS[model_name]
    if timer_kind == "vp":
        timer = VpTimer(n_steps=n, eps=lo, tf=hi)
        tparams = dict(kind="vp", n=n, eps=lo, tf=hi)
    else:
        timer = HeunTimer(n_steps=n, rho=7.0, sigma_min=lo, sigma_max=hi)
        tparams = dict(kind="heun", n=n, t_min=lo, t_max=hi, rho=7.0)
    kw = {}
    if churn is not None:
        kw = dict(stochastic_churn_rate=churn, churn_min=0.0, churn_max=10.0, noise_inflation_factor=1.0)
    cls = dict(euler=EulerIntegrator, heun=HeunIntegrator, ddim=DDIMIntegrator,
               dpmpp2s=DPMpp2sIntegrator, em=EulerMaruyamaIntegrator)[integ_kind]
    integ = cls(model=m, timer=timer, **kw)
    x_init = float(m.noise_level(hi)) * np.asarray(jax.random.normal(next_key(), (N, D)))
    draws = (integ_kind == "em") or (churn is not None)
    try:
        traj, rec = run_trajectory(integ, m, net_kind, x_init, n, draws)
    except Exception as e:                      # record Diffuse failures as findings
        REFS[name] = dict(model=model_name, timer=tparams, integrator=integ_kind,
                          diffuse_error=f"{type(e).__name__}: {e}")
        return
    REFS[name] = dict(model=model_name, timer=tparams, integrator=integ_kind, network=net_kind,
                      churn=churn if churn is not None else 0.0, trajectory=traj, recording=rec)


for model_name in ["vp_linear", "flow"]:
    for integ in ["euler", "heun", "ddim", "dpmpp2s"]:
        for net in ["score", "noise", "x0"]:
            traj_case(f"traj/{model_name}/vp_timer/{integ}/{net}", model_name, "vp", integ, net)
    traj_case(f"traj/{model_name}/heun_timer/heun/score", model_name, "heun", "heun", "score")
for integ in ["euler", "heun", "ddim", "dpmpp2s"]:
    traj_case(f"traj/vp_linear/vp_timer/{integ}+churn/score", "vp_linear", "vp", integ, "score", churn=10.0)
traj_case("traj/vp_linear/vp_timer/em/score", "vp_linear", "vp", "em", "score", n=50)
# divergences (expected to differ by design)
traj_case("div/flow/vp_timer/em/score", "flow", "vp", "em", "score", n=50)           # D66
traj_case("div/edm/vp_timer/heun/score", "edm", "vp", "heun", "score")               # EDM g(t)
traj_case("div/edm/heun_timer/heun/score", "edm", "heun", "heun", "score")           # timer.tf

# ---------------------------------------------------------------- denoiser loop (generate)
# Diffuse: Denoiser.step under lax.scan from x_T = sigma(tau_1) * xi (D72's start, so both
# start from the same point); jdl: generate with RecordedNoise([xi]) and RecordHistory.
m = VP
n = 12
timer = VpTimer(n_steps=n, eps=0.01, tf=1.0)
den = Denoiser(integrator=HeunIntegrator(model=m, timer=timer), model=m,
               predictor=Predictor(m, network(m, "score"), "score"), x0_shape=(D,))
xi = np.asarray(jax.random.normal(next_key(), (N, D)))
x_T = float(m.noise_level(1.0)) * xi
st0 = den.init(jnp.asarray(x_T), next_key())
def body(s, _):
    s2 = den.step(s)
    return s2, s2.integrator_state.position
final, hist = jax.lax.scan(body, st0, jnp.arange(n))
REFS["generate/vp_linear/heun"] = dict(n=n, xi=jl(xi), recording=xi.reshape(-1),
                                       samples=jl(final.integrator_state.position),
                                       history=np.stack([jl(h) for h in np.asarray(hist)], axis=-1))


# ---------------------------------------------------------------- write Julia literal file
def lit(v):
    if isinstance(v, dict):
        items = ", ".join(f"{json.dumps(k)} => {lit(x)}" for k, x in v.items())
        return f"Dict{{String,Any}}({items})"
    if isinstance(v, str):
        return json.dumps(v)
    if isinstance(v, (bool, np.bool_)):
        return "true" if v else "false"
    if isinstance(v, (int, np.integer)):
        return str(int(v))
    if isinstance(v, (float, np.floating)):
        return repr(float(v))
    a = np.asarray(v, dtype=np.float64)
    vals = ", ".join(repr(float(z)) for z in a.reshape(-1, order="F"))
    if a.ndim == 1:
        return f"Float64[{vals}]"
    return f"reshape(Float64[{vals}], {', '.join(map(str, a.shape))})"


with open(OUT, "w") as fh:
    fh.write("# Generated by diffuse_reference.py (diffuse-jax 0.1.1, float64). Do not edit.\n")
    fh.write(f"const REFS = {lit(REFS)}\n")
print(f"wrote {len(REFS)} reference entries to {OUT}")
