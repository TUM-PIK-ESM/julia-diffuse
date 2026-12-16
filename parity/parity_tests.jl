# jdl <-> Diffuse (diffuse-jax 0.1.1) parity harness, jdl side.
#
# NOT part of jdl's test suite: D29 drops numerical parity; this is a one-off cross-check
# against a working library, run in isolation. Reference values come from
# diffuse_reference.py (float64), written to diffuse_refs.jl in jdl's layout (batch last).
#
# Two kinds of cases:
#   PARITY      both libraries implement the same formula in this parameter range (no clip
#               active in Diffuse); must agree to floating-point / 1e-8-epsilon accuracy.
#   DIVERGENCE  the libraries differ by design (spec decision cited); the test checks that
#               the difference is exactly the documented one, or reports its size.
#
# Run:  julia --project=<env with jdl> parity/parity_tests.jl   (see README.md)

using Test, Printf, LinearAlgebra
using jdl

include(joinpath(@__DIR__, "diffuse_refs.jl"))
# jdl's own exact references (GaussianMixture, mixture_quantities); JDL_ROOT overrides the repo root.
include(joinpath(get(ENV, "JDL_ROOT", joinpath(@__DIR__, "..")), "test", "references.jl"))

const RESULTS = Tuple{String,String,Float64,Float64,String}[]   # (kind, case, max abs, max rel, status)

relerr(a, b) = maximum(abs.(a .- b) ./ max.(abs.(b), 1e-12))
function compare!(kind, case, jdl_val, ref; rtol = 1e-9, atol = 0.0)
    a, b = Float64.(jdl_val), Float64.(ref)
    @assert size(a) == size(b) "$case: size $(size(a)) vs $(size(b))"
    ea, er = maximum(abs.(a .- b)), relerr(a, b)
    ok = isapprox(a, b; rtol, atol)
    push!(RESULTS, (kind, case, ea, er, ok ? "pass" : "FAIL"))
    @test ok
    return ok
end
note!(kind, case, ea, er, status) = push!(RESULTS, (kind, case, ea, er, status))

# ------------------------------------------------------------------ jdl objects
const MODELS = Dict("vp_linear" => SDE(LinearSchedule(b_min = 0.1, b_max = 10.0)),
                    "flow" => Flow(), "edm" => EDM())
const MIX = let m = REFS["mixture"]
    GaussianMixture(m["weights"], [m["means"][:, i] for i in 1:size(m["means"], 2)], m["stds"])
end
const PRED_TYPES = Dict("score" => ScorePrediction(), "noise" => NoisePrediction(),
                        "velocity" => VelocityPrediction(), "x0" => X0Prediction())

# Exact mixture network f(x, t, c, θ); t arrives batched (length n, D14).
function mixture_network(model, kind)
    return function (x, t, c, θ)
        α = reshape(signal_level.(Ref(model), t), 1, :)
        σ = reshape(noise_level.(Ref(model), t), 1, :)
        q = mixture_quantities(MIX, x, α, σ)
        kind == "score" ? q.score : kind == "x0" ? q.x0 : q.noise
    end
end

make_timer(p) = p["kind"] == "vp" ? VpTimer(n_steps = p["n"], eps = p["eps"], tf = p["tf"]) :
                HeunTimer(n_steps = p["n"], t_min = p["t_min"], t_max = p["t_max"], rho = p["rho"])
function make_integrator(kind, churn)
    c = churn > 0 ? StochasticChurn(rate = churn, t_min = 0.0, t_max = 10.0) : NoChurn()
    kind == "euler" ? EulerIntegrator(churn = c) : kind == "heun" ? HeunIntegrator(churn = c) :
    kind == "ddim" ? DDIMIntegrator(churn = c) : kind == "dpmpp2s" ? DPMpp2sIntegrator(churn = c) :
    EulerMaruyamaIntegrator()
end

function jdl_trajectory(r)
    model, timer = MODELS[r["model"]], make_timer(r["timer"])
    pred = Predictor(mixture_network(model, r["network"]), PRED_TYPES[r["network"]])
    integ = make_integrator(r["integrator"], r["churn"])
    ref = r["trajectory"]
    state = IntegratorState(ref[:, :, 1], 1, RecordedNoise(r["recording"]))
    traj = [state.position]
    for _ in 1:n_steps(timer)
        state = integrator_step(integ, model, timer, pred, state, nothing, nothing)
        push!(traj, state.position)
    end
    @test state.noise.cursor == length(r["recording"]) + 1    # every recorded draw used once
    return cat(traj...; dims = 3)
end

@testset "jdl <-> Diffuse parity" begin

@testset "Tier 0: models and schedules" begin
    for name in ("vp_linear", "flow", "edm")
        r, m = REFS["levels/$name"], MODELS[name]
        t = r["t"]
        compare!("PARITY", "alpha  $name", signal_level.(Ref(m), t), r["alpha"])
        compare!("PARITY", "sigma  $name", noise_level.(Ref(m), t), r["sigma"])
        fg = sde_coefficients.(Ref(m), t)
        compare!("PARITY", "f      $name", first.(fg), r["f"])
        if name == "edm"
            # DIVERGENCE: Diffuse's EDM has g = 1; jdl g = sqrt(2t), the value required by
            # g² = d(σ²)/dt − 2fσ² (D52 conformance identity) for σ = t, f = 0.
            @test all(r["g"] .== 1.0)
            compare!("DIVERGENCE", "g      edm: jdl = sqrt(2t) (D52), Diffuse = 1", last.(fg), sqrt.(2 .* t))
            note!("DIVERGENCE", "g      edm: |jdl − Diffuse|", maximum(abs.(last.(fg) .- r["g"])), relerr(last.(fg), r["g"]), "differs (expected)")
        else
            compare!("PARITY", "g      $name", last.(fg), r["g"])
        end
    end
    r, s = REFS["schedule/linear"], LinearSchedule(b_min = 0.1, b_max = 10.0)
    compare!("PARITY", "beta          linear", beta.(Ref(s), r["t"]), r["beta"])
    compare!("PARITY", "beta_integral linear", beta_integral.(Ref(s), r["t"]), r["integral"]; atol = 1e-15)

    r, cs = REFS["schedule/cosine"], CosineSchedule()
    compare!("PARITY", "beta          cosine (clip inactive)", beta.(Ref(cs), r["t"]), r["beta"])
    # DIVERGENCE (D57): Diffuse clips ᾱ(0) = 1 to 0.9999, so its integral is ours + log(0.9999)
    compare!("DIVERGENCE", "beta_integral cosine = jdl + log(0.9999) (D57)",
             beta_integral.(Ref(cs), r["t"]) .+ log(0.9999), r["integral"])
    note!("DIVERGENCE", "alpha cosine: |jdl − Diffuse| (D57 clip)",
          maximum(abs.(signal_level.(Ref(SDE(cs)), r["t"]) .- r["alpha"])),
          relerr(signal_level.(Ref(SDE(cs)), r["t"]), r["alpha"]), "differs (expected)")
end

@testset "Tier 0: timers (Diffuse step s ↔ jdl k = s + 1, D46)" begin
    r = REFS["timer/vp"]
    t = VpTimer(n_steps = r["n"], eps = r["eps"], tf = r["tf"])
    compare!("PARITY", "VpTimer grid", [grid_time(t, k, Float64) for k in 1:r["n"]+1], r["grid"])
    r = REFS["timer/heun"]
    t = HeunTimer(n_steps = r["n"], t_min = r["t_min"], t_max = r["t_max"], rho = r["rho"])
    compare!("PARITY", "HeunTimer grid (t_min/t_max ↔ sigma_min/sigma_max)",
             [grid_time(t, k, Float64) for k in 1:r["n"]+1], r["grid"])
end

@testset "Tier 0: prediction conversions (4 × 4 pairs)" begin
    for key in sort([k for k in keys(REFS) if startswith(k, "convert/")])
        r = REFS[key]
        mname = split(key, "/")[2]
        m, x, out = MODELS[mname], r["x"], r["output"]
        tvec = fill(r["t"], size(x, 2))
        worst_a, worst_r, allok = 0.0, 0.0, true
        for (pair, ref) in r["results"]
            src, tgt = split(pair, "->")
            p = Predictor((x, t, c, θ) -> θ, PRED_TYPES[src])
            got = predict(PRED_TYPES[tgt], p, m, x, tvec, nothing, out)
            # Diffuse adds 1e-8 to denominators (D48); allow for it.
            ok = isapprox(got, ref; rtol = 1e-6)
            @test ok
            allok &= ok
            worst_a = max(worst_a, maximum(abs.(got .- ref))); worst_r = max(worst_r, relerr(got, ref))
        end
        note!("PARITY", "16 conversions $mname t=$(round(r["t"], digits = 4))", worst_a, worst_r, allok ? "pass" : "FAIL")
    end
end

@testset "Tier 0: forward noising (D9a, D60)" begin
    for name in ("vp_linear", "flow", "edm")
        r = REFS["forward/$name"]
        compare!("PARITY", "forward_noise $name", forward_noise(MODELS[name], r["x0"], r["noise"], r["t"]), r["xt"])
    end
end

@testset "Trajectories (step by step, same start, same draws)" begin
    for key in sort([k for k in keys(REFS) if startswith(k, "traj/") || startswith(k, "div/")])
        r = REFS[key]
        haskey(r, "trajectory") || continue
        traj = jdl_trajectory(r)
        if startswith(key, "traj/")
            compare!("PARITY", key, traj, r["trajectory"]; rtol = 1e-7, atol = 1e-10)
        else
            ea, er = maximum(abs.(traj .- r["trajectory"])), relerr(traj, r["trajectory"])
            note!("DIVERGENCE", key, ea, er, ea > 1e-6 ? "differs (expected)" : "agrees (unexpected)")
            @test ea > 1e-6
        end
    end
    for key in sort(collect(keys(REFS)))
        r = REFS[key]
        haskey(r, "diffuse_error") || continue
        note!("DIFFUSE ERROR", "$key: $(r["diffuse_error"])", NaN, NaN, "Diffuse fails; jdl runs")
        # jdl runs the same configuration (HeunTimer exposes its endpoints, D46/D54)
        model, timer = MODELS[r["model"]], make_timer(r["timer"])
        pred = Predictor(mixture_network(model, "score"), ScorePrediction())
        s = IntegratorState(noise_level(model, noise_end(timer, Float64)) .* ones(2, 4), 1, RecordedNoise(Float64[]))
        for _ in 1:n_steps(timer)
            s = integrator_step(make_integrator(r["integrator"], 0.0), model, timer, pred, s, nothing, nothing)
        end
        @test all(isfinite, s.position)
    end
end

@testset "generate vs Diffuse Denoiser.step loop (VP, Heun, RecordHistory)" begin
    r = REFS["generate/vp_linear/heun"]
    m = MODELS["vp_linear"]
    timer = VpTimer(n_steps = r["n"], eps = 0.01, tf = 1.0)
    d = Denoiser(m, timer, Predictor(mixture_network(m, "score"), ScorePrediction()), HeunIntegrator();
                 sample_shape = (2,), number_type = Float64)
    out = generate(d, nothing, nothing; n_particles = size(r["xi"], 2),
                   noise = RecordedNoise(r["recording"]), history = RecordHistory())
    compare!("PARITY", "generate samples", out.samples, r["samples"]; rtol = 1e-7, atol = 1e-10)
    # D73: jdl history has n + 1 entries (initial included); Diffuse's has the n after each step
    compare!("PARITY", "history[:, :, 2:end] == Diffuse history (D73 layout)", out.history[:, :, 2:end], r["history"]; rtol = 1e-7, atol = 1e-10)
    compare!("PARITY", "history[:, :, 1] == σ(τ₁) ξ (D72 start)", out.history[:, :, 1], noise_level(m, 1.0) .* r["xi"])
    note!("DIVERGENCE", "Diffuse generate starts from N(0, I); jdl from σ(τ₁)·N(0, I) (D72)",
          abs(1 - noise_level(m, 1.0)), abs(1 - noise_level(m, 1.0)), "scale factor σ(τ₁) = $(round(noise_level(m, 1.0), digits = 5))")
end

end  # testset

# ------------------------------------------------------------------ summary table
println("\n", "="^118)
@printf("%-14s %-72s %10s %10s  %s\n", "kind", "case", "max |Δ|", "max rel", "status")
println("-"^118)
for (k, c, a, r, s) in RESULTS
    @printf("%-14s %-72s %10.2e %10.2e  %s\n", k, length(c) > 72 ? c[1:69] * "..." : c, a, r, s)
end
println("="^118)
