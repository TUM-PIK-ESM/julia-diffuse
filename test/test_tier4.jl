using jdl.Testing: for_each_precision
using Random: Xoshiro

# Tier 4 (D5a): sample distributions against the exact noised Gaussian mixture.
# Conventions signed off in milestone 3, §6: N = 10 000 samples per run; per coordinate the
# mean (z-test, exact variance), the variance (z-test, exact 4th central moment) and the
# 1-D marginal (two-sample Kolmogorov–Smirnov against 10 000 exact samples); the mixture
# weights through the mean posterior responsibility, which equals wᵢ exactly under the
# target. z = 4.5 per statistic (two-sided level ≈ 6.8e-6, KS at the same level), ≈ 1 100
# checks, family-wise false-failure rate < 1 %. Fixed seeds.
const T4_N = 10_000
const T4_Z = 4.5
const T4_KS_LEVEL = 6.8e-6
t4_mixture(::Type{T}) where {T} = GaussianMixture(T[0.3, 0.7], [T[-1, 0.5], T[1.5, -0.5]], T[0.4, 0.8])

# (model, timer for n steps, α(τ₁)/σ(τ₁)). D72: starting from σ(τ₁) ξ drops the data term
# α(τ₁) x₀; the mean shifts by about α(τ₁)·E[x₀] ≈ 0.01, well below the mean tolerance
# (≈ 4.5 · 1.3 / √N ≈ 0.06).
const T4_CASES = (
    (SDE(LinearSchedule(b_min = 0.1, b_max = 20.0)), n -> VpTimer(n_steps = n, eps = 1e-3, tf = 1.0), 0.0066),
    (SDE(CosineSchedule()), n -> VpTimer(n_steps = n, eps = 1e-3, tf = 0.99), 0.0156),
    (Flow(), n -> VpTimer(n_steps = n, eps = 1e-3, tf = 0.99), 0.0101),
    (EDM(), n -> HeunTimer(n_steps = n, t_min = 0.002, t_max = 80.0), 0.0125),
)

# Every integrator (D63–D66) and every churned one (D62), with a step count at which the
# discretization error is well below the statistical tolerance (confirmed empirically).
const T4_CHURN = StochasticChurn(rate = 10)
const T4_INTEGRATORS = (
    (EulerIntegrator(), 400), (HeunIntegrator(), 50), (DDIMIntegrator(), 400),
    (DPMpp2sIntegrator(), 100), (EulerMaruyamaIntegrator(), 800),
    (EulerIntegrator(churn = T4_CHURN), 800), (HeunIntegrator(churn = T4_CHURN), 50),
    (DDIMIntegrator(churn = T4_CHURN), 800), (DPMpp2sIntegrator(churn = T4_CHURN), 100),
)

t4_label(i) = string(nameof(typeof(i))) *
    (hasproperty(i, :churn) && i.churn isa StochasticChurn ? " + churn" : "")

t4_denoiser(T, model, timer, integrator) =
    Denoiser(model, timer, Predictor(mixture_score_net(t4_mixture(T), model), ScorePrediction()),
             integrator; sample_shape = (2,), number_type = T)

# Reactant path: its own generator, created outside the compiled function (D16).
function t4_reactant(d, seed)
    rng = Reactant.ReactantRNG(Reactant.to_rarray(UInt64[seed, 0]))
    f = rng -> generate(d, nothing, nothing; n_particles = T4_N, rng).samples
    compiled = Reactant.@compile f(rng)
    return Array(compiled(rng))
end

t4_mean(v) = sum(v) / length(v)
t4_var(v, m = t4_mean(v)) = sum(abs2, v .- m) / (length(v) - 1)

# Two-sample Kolmogorov–Smirnov statistic and its asymptotic critical value.
function ks_statistic(a, b)
    a, b = sort(vec(a)), sort(vec(b))
    na, nb = length(a), length(b)
    i = j = 0
    d = 0.0
    while i < na && j < nb
        v = min(a[i + 1], b[j + 1])
        while i < na && a[i + 1] <= v
            i += 1
        end
        while j < nb && b[j + 1] <= v
            j += 1
        end
        d = max(d, abs(i / na - j / nb))
    end
    return d
end
ks_critical(level, na, nb) = sqrt(-log(level / 2) / 2) * sqrt((na + nb) / (na * nb))

function check_distribution(samples, target, reference, name)
    x = Float64.(samples)
    N = size(x, 2)
    @test all(isfinite, x)
    z_mean, z_var, ks_ratio, z_weight = 0.0, 0.0, 0.0, 0.0
    for k in 1:2
        mo = mixture_moments(target, k)
        m = t4_mean(x[k, :])
        v = t4_var(x[k, :], m)
        zm = (m - mo.mean) / sqrt(mo.var / N)
        zv = (v - mo.var) / sqrt((mo.m4 - mo.var^2) / N)
        ks = ks_statistic(x[k, :], reference[k, :]) / ks_critical(T4_KS_LEVEL, N, size(reference, 2))
        @test abs(zm) < T4_Z
        @test abs(zv) < T4_Z
        @test ks < 1
        z_mean, z_var, ks_ratio = max(z_mean, abs(zm)), max(z_var, abs(zv)), max(ks_ratio, ks)
    end
    r = mixture_quantities(target, x, 1.0, 0.0).responsibilities     # E[p(i | x)] = wᵢ
    for i in eachindex(target.weights)
        ri = vec(r[i])
        m = t4_mean(ri)
        z = (m - target.weights[i]) / sqrt(t4_var(ri, m) / N)
        @test abs(z) < T4_Z
        z_weight = max(z_weight, abs(z))
    end
    @info "Tier 4" name z_mean z_var ks_ratio z_weight     # for tuning step counts
    return nothing
end

@testset "Tier 4: $(t4_label(integrator)), $(nameof(typeof(model)))" for (model, make_timer, ratio) in T4_CASES, (integrator, n) in T4_INTEGRATORS
    timer = make_timer(n)
    τ₁, τₑ = noise_end(timer, Float64), data_end(timer, Float64)
    @test signal_level(model, τ₁) / noise_level(model, τ₁) ≈ ratio rtol = 0.02     # D72, documented
    # The target is the exact noised mixture at the timer's data-end time (D46).
    target = noised_mixture(t4_mixture(Float64), signal_level(model, τₑ), noise_level(model, τₑ))
    reference = sample_mixture(Xoshiro(7), target, T4_N)
    name = "$(t4_label(integrator)), $(nameof(typeof(model))), n = $n"
    for_each_precision() do T
        d = t4_denoiser(T, model, timer, integrator)
        @testset "plain" begin
            s = generate(d, nothing, nothing; n_particles = T4_N, rng = Xoshiro(2024)).samples
            @test eltype(s) == T
            check_distribution(s, target, reference, "$name, plain, $T")
        end
        @testset "Reactant" begin
            s = t4_reactant(d, 2024)
            @test eltype(s) == T
            check_distribution(s, target, reference, "$name, Reactant, $T")
        end
    end
end