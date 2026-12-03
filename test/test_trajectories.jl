using jdl.Testing: check_paths, for_each_precision

# Models with timer factories (number of steps → timer) inside the documented safe ranges.
const TIER2_CASES = (
    (SDE(LinearSchedule(b_min = 0.1, b_max = 20.0)), n -> VpTimer(n_steps = n, eps = 1e-3, tf = 1.0)),
    (SDE(CosineSchedule()), n -> VpTimer(n_steps = n, eps = 1e-3, tf = 0.99)),
    (Flow(), n -> VpTimer(n_steps = n, eps = 1e-3, tf = 0.99)),
    (EDM(), n -> HeunTimer(n_steps = n, t_min = 0.002, t_max = 80.0)),
)

# For order fitting: the same models on intervals away from the data end, where a uniform
# time grid is not coarse in λ (DPM++ 2S) and the asymptotic regime is reachable.
const ORDER_CASES = (
    (SDE(LinearSchedule(b_min = 0.1, b_max = 20.0)), n -> VpTimer(n_steps = n, eps = 0.05, tf = 1.0)),
    (SDE(CosineSchedule()), n -> VpTimer(n_steps = n, eps = 0.05, tf = 0.95)),
    (Flow(), n -> VpTimer(n_steps = n, eps = 0.05, tf = 0.95)),
    (EDM(), n -> HeunTimer(n_steps = n, t_min = 0.002, t_max = 80.0)),
)


# Deterministic integrators with their expected orders (D63–D65).
const TIER2_INTEGRATORS = ((EulerIntegrator(), 1), (HeunIntegrator(), 2),
                           (DPMpp2sIntegrator(), 2), (DDIMIntegrator(), 1))

# Final position of an n-step trajectory from x at τ₁ (integrator steps through run_steps, D18).
function trajectory(integrator, model, timer, x)
    p = Predictor(exact_score_net(model), ScorePrediction())
    T = number_type(x)
    step = (s, k) -> integrator_step(integrator, model, timer, p, s, nothing, nothing)
    return run_steps(step, IntegratorState(x, 1, RecordedNoise(T[])), n_steps(timer)).position
end

# Exact probability-flow solution from τ₁ to τₙ₊₁ (test/references.jl).
function exact_endpoint(model, timer, x)
    T = eltype(x)
    t₀, t₁ = noise_end(timer, T), data_end(timer, T)
    return gaussian_flow(x, signal_level(model, t₀), noise_level(model, t₀),
                         signal_level(model, t₁), noise_level(model, t₁), T(MU_REF), T(S_REF))
end

# Least-squares slope of log(error) against log(n); the order is its negative.
function fitted_order(ns, errors)
    a, b = log.(ns), log.(errors)
    ā, b̄ = sum(a) / length(a), sum(b) / length(b)
    return -sum((a .- ā) .* (b .- b̄)) / sum(abs2, a .- ā)
end

@testset "Tier 2: convergence order (D63–D65)" begin
    # Float64; step counts chosen so every case is in its asymptotic range and errors stay
    # well above rounding. Tolerance on the fitted order: ±0.25 (documented in milestone §6).
    ns = (64, 128, 256, 512)
    x = [0.3 -0.7 1.1; 0.2 0.5 -0.4]
    for (model, make_timer) in ORDER_CASES, (integrator, p) in TIER2_INTEGRATORS        name = "$(nameof(typeof(integrator))), $(nameof(typeof(model)))"
        errors = map(ns) do n
            timer = make_timer(n)
            maximum(abs, trajectory(integrator, model, timer, x) .- exact_endpoint(model, timer, x))
        end
        order = fitted_order(ns, errors)
        @info "Tier 2 order" name order errors
        @testset "$name" begin
            @test all(diff(collect(errors)) .< 0)                 # errors decrease with n
            @test abs(order - p) <= 0.25
        end
    end
end

@testset "Tier 2: both paths and Float32 (D5f)" begin
    for (model, make_timer) in TIER2_CASES, (integrator, _) in TIER2_INTEGRATORS
        timer = make_timer(32)
        reference = trajectory(integrator, model, timer, [0.3 -0.7 1.1; 0.2 0.5 -0.4])
        for_each_precision() do T
            x = T[0.3 -0.7 1.1; 0.2 0.5 -0.4]
            r = check_paths(x -> trajectory(integrator, model, timer, x), x; T)
            @test r ≈ reference rtol = (T == Float32 ? 1e-3 : 1e-12)   # loose agreement in Float32
        end
    end
end

using Random: Xoshiro

# Tier 3 cases: uniform time grids, so the grid with n·m steps contains the grid with n
# steps and coarse Brownian increments are exact sums of fine ones. Intervals away from
# the data end, as for the Tier 2 orders.
const TIER3_CASES = (
    (SDE(LinearSchedule(b_min = 0.1, b_max = 20.0)), n -> VpTimer(n_steps = n, eps = 0.05, tf = 1.0)),
    (SDE(CosineSchedule()), n -> VpTimer(n_steps = n, eps = 0.05, tf = 0.95)),
    (Flow(), n -> VpTimer(n_steps = n, eps = 0.05, tf = 0.9)),
    (EDM(), n -> VpTimer(n_steps = n, eps = 0.1, tf = 5.0)),
)

# Final position of an n-step Euler–Maruyama trajectory, driven by the recording.
function em_trajectory(model, timer, x, recording)
    p = Predictor(exact_score_net(model), ScorePrediction())
    step = (s, k) -> integrator_step(EulerMaruyamaIntegrator(), model, timer, p, s, nothing, nothing)
    return run_steps(step, IntegratorState(x, 1, RecordedNoise(recording)), n_steps(timer)).position
end

# Coarse draws with the same Brownian path: each coarse step of n spans m = n_fine/n fine
# steps of equal length, so its increment is Σ √Δ_fine ξᵢ = √Δ_coarse · (Σ ξᵢ)/√m.
# Draws are stored step by step, P values per step.
function coarsen(ξ_fine, P, n_fine, n)
    m = n_fine ÷ n
    return vec(sum(reshape(ξ_fine, P, m, n); dims = 2)) ./ sqrt(m)
end

@testset "Tier 3: strong convergence of Euler–Maruyama (D66)" begin
    # Float64; P independent paths (one per particle); reference: the same scheme with
    # 2048 steps on the same Brownian paths. Strong error: mean over paths of |x_n - x_ref|.
    P, n_ref, ns = 1000, 2048, (16, 32, 64, 128)
    ξ_ref = randn(Xoshiro(7), P * n_ref)
    x0 = 0.5 .+ randn(Xoshiro(8), 1, P)
    for (model, make_timer) in TIER3_CASES
        name = nameof(typeof(model))
        reference = em_trajectory(model, make_timer(n_ref), x0, ξ_ref)
        errors = map(ns) do n
            x = em_trajectory(model, make_timer(n), x0, coarsen(ξ_ref, P, n_ref, n))
            sum(abs, x .- reference) / P
        end
        order = fitted_order(ns, errors)
        @info "Tier 3 strong order" name order errors
        @testset "$name" begin
            @test all(diff(collect(errors)) .< 0)
            @test abs(order - 1) <= 0.25
        end
    end
end

@testset "Tier 3: both paths with recorded noise" begin
    for (model, make_timer) in TIER3_CASES
        timer = make_timer(8)
        for_each_precision() do T
            x = T[0.3 -0.7 1.1; 0.2 0.5 -0.4]
            v = T.(randn(Xoshiro(9), length(x) * 8))
            check_paths((x, v) -> em_trajectory(model, timer, x, v), x, v; T)
        end
    end
end