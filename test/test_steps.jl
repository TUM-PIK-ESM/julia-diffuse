using jdl.Testing: check_paths, for_each_precision
using jdl: number_type

# Models with timers inside their documented safe ranges (D58, D59).
const TIER1_CASES = (
    (SDE(LinearSchedule(b_min = 0.1, b_max = 20.0)), VpTimer(n_steps = 5, eps = 1e-3, tf = 1.0)),
    (SDE(CosineSchedule()), VpTimer(n_steps = 5, eps = 1e-3, tf = 0.99)),
    (Flow(), VpTimer(n_steps = 5, eps = 1e-3, tf = 0.99)),
    (EDM(), HeunTimer(n_steps = 5, t_min = 0.002, t_max = 80.0)),
)
const MU_REF, S_REF = 0.5, 0.8

# Network returning the exact score of Gaussian data (test reference, references.jl).
function exact_score_net(model)
    return function (x, t, c, θ)
        T = number_type(x)
        tt = reshape(t, 1, :)
        α, σ = signal_level.(Ref(model), tt), noise_level.(Ref(model), tt)
        return gaussian_score(x, α, σ, T(MU_REF), T(S_REF))
    end
end

# Probability-flow velocity of Gaussian data by D48's definition: f x - g²/2 · score.
function exact_velocity(model, x, τ)
    T = eltype(x)
    f, g = sde_coefficients(model, τ)
    α, σ = signal_level(model, τ), noise_level(model, τ)
    return f .* x .- g^2 / 2 .* gaussian_score(x, α, σ, T(MU_REF), T(S_REF))
end

@testset "Tier 1: EulerIntegrator (D63): $(nameof(typeof(model)))" for (model, timer) in TIER1_CASES
    p = Predictor(exact_score_net(model), ScorePrediction())
    for_each_precision() do T
        x = T[0.3 -0.7 1.1; 0.2 0.5 -0.4]
        for k in (1, 3, n_steps(timer))                       # first, middle, last step
            τ, τ_next = grid_time(timer, k, T), grid_time(timer, k + 1, T)
            expected = x .+ exact_velocity(model, x, τ) .* (τ_next - τ)
            st = IntegratorState(x, k, RecordedNoise(T[]))
            r = integrator_step(EulerIntegrator(), model, timer, p, st, nothing, nothing)
            @test r.position ≈ expected
            @test r.step == k + 1
            @test r.noise.cursor == 1                         # NoChurn draws nothing
            @test st.position == x && st.step == k            # functional (D17)
            check_paths((x, k) -> integrator_step(EulerIntegrator(), model, timer, p,
                             IntegratorState(x, k, RecordedNoise(T[])), nothing, nothing).position,
                        x, k; T)
        end
    end
end

# Churn by D62's formula, from the test side.
function expected_churn(model, timer, x, k, ε; rate, t_min = 0, t_max = Inf, inflation = 1)
    T = eltype(x)
    t = grid_time(timer, k, T)
    γ = (t_min <= t <= t_max) ? min(T(rate) / n_steps(timer), sqrt(T(2)) - 1) : zero(T)
    t̂ = min(t * (1 + γ), noise_end(timer, T))
    r = signal_level(model, t̂) / signal_level(model, t)
    amp = sqrt(max(noise_level(model, t̂)^2 - (r * noise_level(model, t))^2, zero(T)))
    return r .* x .+ T(inflation) * amp .* ε, t̂
end

@testset "Tier 1: StochasticChurn with EulerIntegrator (D62): $(nameof(typeof(model)))" for (model, timer) in TIER1_CASES
    p = Predictor(exact_score_net(model), ScorePrediction())
    for_each_precision() do T
        x = T[0.3 -0.7 1.1; 0.2 0.5 -0.4]
        ε = T[0.25 -1.5 0.75; 1.0 -0.5 2.0]
        rec = RecordedNoise(vec(ε))
        step(integ, x, k) = integrator_step(integ, model, timer, p, IntegratorState(x, k, rec), nothing, nothing)
        k = 3                                                   # middle step

        @testset "inside the window" begin
            churned = EulerIntegrator(churn = StochasticChurn(rate = 1, noise_inflation = 1.003))
            x̂, t̂ = expected_churn(model, timer, x, k, ε; rate = 1, inflation = 1.003)
            τ_next = grid_time(timer, k + 1, T)
            r = step(churned, x, k)
            @test t̂ > grid_time(timer, k, T)                    # churn is active here
            @test r.position ≈ x̂ .+ exact_velocity(model, x̂, t̂) .* (τ_next - t̂)
            @test r.noise.cursor == 1 + length(x)              # one draw of the sample's shape
            check_paths((x, k) -> step(churned, x, k).position, x, k; T)
        end

        @testset "outside the window: exact no-op" begin
            outside = EulerIntegrator(churn = StochasticChurn(rate = 1, t_min = 0, t_max = 0))
            r = step(outside, x, k)
            @test r.position == step(EulerIntegrator(), x, k).position   # bit for bit
            @test r.noise.cursor == 1 + length(x)              # still one draw (D62)
        end

        @testset "capped at the noise end: exact no-op at the first step" begin
            capped = EulerIntegrator(churn = StochasticChurn(rate = 100))
            r = step(capped, x, 1)                              # t = noise_end, so t̂ = t
            @test r.position == step(EulerIntegrator(), x, 1).position
            @test r.noise.cursor == 1 + length(x)
        end
    end
end

@testset "churn outside its window is a no-op for gradients (D62)" begin
    using jdl.Testing: check_gradient
    model, timer = TIER1_CASES[1]
    p = Predictor(exact_score_net(model), ScorePrediction())
    # Position (6 values) and recording (6 values) packed into one active vector: a constant
    # recording next to an active position makes Enzyme reject the mixed state
    # (EnzymeRuntimeActivityError), as in M1's prediction conformance test.
    f(integ) = z -> sum(integrator_step(integ, model, timer, p,
                        IntegratorState(reshape(z[1:6], 2, 3), 3, RecordedNoise(z[7:12])),
                        nothing, nothing).position)
    z = [0.3, 0.2, -0.7, 0.5, 1.1, -0.4, 0.25, 1.0, -1.5, -0.5, 0.75, 2.0]
    g_churn = check_gradient(f(EulerIntegrator(churn = StochasticChurn(rate = 1, t_max = 0))), z)
    g_plain = check_gradient(f(EulerIntegrator()), z)
    @test all(isfinite, g_churn)
    @test g_churn == g_plain               # same gradient with respect to the position
    @test all(iszero, g_churn[7:12])       # and exactly zero with respect to the unused noise
end

@testset "Tier 1: HeunIntegrator (D63): $(nameof(typeof(model)))" for (model, timer) in TIER1_CASES
    p = Predictor(exact_score_net(model), ScorePrediction())
    for_each_precision() do T
        x = T[0.3 -0.7 1.1; 0.2 0.5 -0.4]
        for k in (1, 3, n_steps(timer))                       # including the last step
            τ, τ_next = grid_time(timer, k, T), grid_time(timer, k + 1, T)
            Δ = τ_next - τ
            u₁ = exact_velocity(model, x, τ)
            u₂ = exact_velocity(model, x .+ u₁ .* Δ, τ_next)
            expected = x .+ (u₁ .+ u₂) .* (Δ / 2)
            st = IntegratorState(x, k, RecordedNoise(T[]))
            r = integrator_step(HeunIntegrator(), model, timer, p, st, nothing, nothing)
            @test r.position ≈ expected
            @test r.step == k + 1 && r.noise.cursor == 1
            @test st.position == x && st.step == k
            check_paths((x, k) -> integrator_step(HeunIntegrator(), model, timer, p,
                             IntegratorState(x, k, RecordedNoise(T[])), nothing, nothing).position,
                        x, k; T)
        end

        @testset "with churn inside the window" begin
            ε = T[0.25 -1.5 0.75; 1.0 -0.5 2.0]
            k = 3
            x̂, t̂ = expected_churn(model, timer, x, k, ε; rate = 1)
            τ_next = grid_time(timer, k + 1, T)
            Δ = τ_next - t̂
            u₁ = exact_velocity(model, x̂, t̂)
            u₂ = exact_velocity(model, x̂ .+ u₁ .* Δ, τ_next)
            r = integrator_step(HeunIntegrator(churn = StochasticChurn(rate = 1)), model, timer, p,
                                IntegratorState(x, k, RecordedNoise(vec(ε))), nothing, nothing)
            @test r.position ≈ x̂ .+ (u₁ .+ u₂) .* (Δ / 2)
            @test r.noise.cursor == 1 + length(x)
        end
    end
end

# DDIM by D64's formula, from the Gaussian reference's E[x₀|x] and E[ε|x] at (x, t).
function expected_ddim(model, x, t, t_next)
    T = eltype(x)
    α, σ = signal_level(model, t), noise_level(model, t)
    x0 = gaussian_x0_mean(x, α, σ, T(MU_REF), T(S_REF))
    ε = gaussian_eps_mean(x, α, σ, T(MU_REF), T(S_REF))
    return signal_level(model, t_next) .* x0 .+ noise_level(model, t_next) .* ε
end

# Network returning the exact Salimans–Ho v = α E[ε|x] − σ E[x₀|x] for Gaussian data (D35).
function exact_v_net(model)
    return function (x, t, c, θ)
        T = number_type(x)
        tt = reshape(t, 1, :)
        α, σ = signal_level.(Ref(model), tt), noise_level.(Ref(model), tt)
        return α .* gaussian_eps_mean(x, α, σ, T(MU_REF), T(S_REF)) .-
               σ .* gaussian_x0_mean(x, α, σ, T(MU_REF), T(S_REF))
    end
end

@testset "Tier 1: DDIMIntegrator (D64): $(nameof(typeof(model)))" for (model, timer) in TIER1_CASES
    p = Predictor(exact_score_net(model), ScorePrediction())
    for_each_precision() do T
        x = T[0.3 -0.7 1.1; 0.2 0.5 -0.4]
        for k in (1, 3, n_steps(timer))
            τ, τ_next = grid_time(timer, k, T), grid_time(timer, k + 1, T)
            st = IntegratorState(x, k, RecordedNoise(T[]))
            r = integrator_step(DDIMIntegrator(), model, timer, p, st, nothing, nothing)
            @test r.position ≈ expected_ddim(model, x, τ, τ_next)
            @test r.step == k + 1 && r.noise.cursor == 1
            @test st.position == x && st.step == k
            check_paths((x, k) -> integrator_step(DDIMIntegrator(), model, timer, p,
                             IntegratorState(x, k, RecordedNoise(T[])), nothing, nothing).position,
                        x, k; T)
        end

        @testset "with churn inside the window" begin
            ε = T[0.25 -1.5 0.75; 1.0 -0.5 2.0]
            x̂, t̂ = expected_churn(model, timer, x, 3, ε; rate = 1)
            r = integrator_step(DDIMIntegrator(churn = StochasticChurn(rate = 1)), model, timer, p,
                                IntegratorState(x, 3, RecordedNoise(vec(ε))), nothing, nothing)
            @test r.position ≈ expected_ddim(model, x̂, t̂, grid_time(timer, 4, T))
            @test r.noise.cursor == 1 + length(x)
        end
    end
end

@testset "DDIM with a v-network: valid at both ends of the time axis (D64, D35)" begin
    # Flow on the full axis: alpha = 0 at t = 1 (first step), sigma = 0 at t = 0 (last step).
    model, timer = Flow(), VpTimer(n_steps = 4, eps = 0.0, tf = 1.0)
    p = Predictor(exact_v_net(model), VPrediction())
    for_each_precision() do T
        x = T[0.3 -0.7 1.1; 0.2 0.5 -0.4]
        for k in (1, n_steps(timer))
            τ, τ_next = grid_time(timer, k, T), grid_time(timer, k + 1, T)
            r = integrator_step(DDIMIntegrator(), model, timer, p,
                                IntegratorState(x, k, RecordedNoise(T[])), nothing, nothing)
            @test all(isfinite, r.position)
            @test r.position ≈ expected_ddim(model, x, τ, τ_next)
        end
    end
end

# DPM++ 2S by D65's formula, with E[x₀|x] from the Gaussian reference.
function expected_dpmpp2s(model, x, t, t_next)
    T = eltype(x)
    x0(y, s) = gaussian_x0_mean(y, signal_level(model, s), noise_level(model, s), T(MU_REF), T(S_REF))
    λ(s) = log(signal_level(model, s)) - log(noise_level(model, s))   # other form than the library's
    t_mid = (t + t_next) / 2
    h = λ(t_next) - λ(t)
    r = (λ(t_mid) - λ(t)) / h
    u = noise_level(model, t_mid) / noise_level(model, t) .* x .-
        signal_level(model, t_mid) * expm1(-r * h) .* x0(x, t)
    D = (1 - 1 / (2r)) .* x0(x, t) .+ (1 / (2r)) .* x0(u, t_mid)
    return noise_level(model, t_next) / noise_level(model, t) .* x .-
           signal_level(model, t_next) * expm1(-h) .* D
end

@testset "Tier 1: DPMpp2sIntegrator (D65): $(nameof(typeof(model)))" for (model, timer) in TIER1_CASES
    p = Predictor(exact_score_net(model), ScorePrediction())
    for_each_precision() do T
        x = T[0.3 -0.7 1.1; 0.2 0.5 -0.4]
        for k in (1, 3, n_steps(timer))
            τ, τ_next = grid_time(timer, k, T), grid_time(timer, k + 1, T)
            st = IntegratorState(x, k, RecordedNoise(T[]))
            r = integrator_step(DPMpp2sIntegrator(), model, timer, p, st, nothing, nothing)
            @test r.position ≈ expected_dpmpp2s(model, x, τ, τ_next)
            @test r.step == k + 1 && r.noise.cursor == 1
            @test st.position == x && st.step == k
            check_paths((x, k) -> integrator_step(DPMpp2sIntegrator(), model, timer, p,
                             IntegratorState(x, k, RecordedNoise(T[])), nothing, nothing).position,
                        x, k; T)
        end

        @testset "with churn inside the window" begin
            ε = T[0.25 -1.5 0.75; 1.0 -0.5 2.0]
            x̂, t̂ = expected_churn(model, timer, x, 3, ε; rate = 1)
            r = integrator_step(DPMpp2sIntegrator(churn = StochasticChurn(rate = 1)), model, timer, p,
                                IntegratorState(x, 3, RecordedNoise(vec(ε))), nothing, nothing)
            @test r.position ≈ expected_dpmpp2s(model, x̂, t̂, grid_time(timer, 4, T))
            @test r.noise.cursor == 1 + length(x)
        end
    end
end

@testset "DPMpp2s: 0 < r < 1 and h > 0 on every step without clamps (D65)" begin
    for (model, timer) in TIER1_CASES, T in (Float32, Float64)
        λ(s) = jdl.log_snr(model, s)
        for k in 1:n_steps(timer)
            τ, τ_next = grid_time(timer, k, T), grid_time(timer, k + 1, T)
            h = λ(τ_next) - λ(τ)
            r = (λ((τ + τ_next) / 2) - λ(τ)) / h
            @test h > 0 && 0 < r < 1
        end
    end
end

# Euler–Maruyama by D66's formula: general reverse-SDE drift.
function expected_em(model, x, t, t_next, ξ)
    T = eltype(x)
    Δ = t - t_next
    f, g = sde_coefficients(model, t)
    s = gaussian_score(x, signal_level(model, t), noise_level(model, t), T(MU_REF), T(S_REF))
    return x .+ (g^2 .* s .- f .* x) .* Δ .+ g * sqrt(Δ) .* ξ
end

# Diffuse's VP-only drift g²(½x + s), for showing that the test can tell the two apart.
function diffuse_em(model, x, t, t_next, ξ)
    T = eltype(x)
    Δ = t - t_next
    _, g = sde_coefficients(model, t)
    s = gaussian_score(x, signal_level(model, t), noise_level(model, t), T(MU_REF), T(S_REF))
    return x .+ g^2 .* (x ./ 2 .+ s) .* Δ .+ g * sqrt(Δ) .* ξ
end

@testset "Tier 1: EulerMaruyamaIntegrator (D66): $(nameof(typeof(model)))" for (model, timer) in TIER1_CASES
    p = Predictor(exact_score_net(model), ScorePrediction())
    for_each_precision() do T
        x = T[0.3 -0.7 1.1; 0.2 0.5 -0.4]
        ξ = T[0.25 -1.5 0.75; 1.0 -0.5 2.0]
        for k in (1, 3, n_steps(timer))                       # noise also on the last step
            τ, τ_next = grid_time(timer, k, T), grid_time(timer, k + 1, T)
            st = IntegratorState(x, k, RecordedNoise(vec(ξ)))
            r = integrator_step(EulerMaruyamaIntegrator(), model, timer, p, st, nothing, nothing)
            expected = expected_em(model, x, τ, τ_next, ξ)
            @test r.position ≈ expected
            @test r.step == k + 1
            @test r.noise.cursor == 1 + length(x)            # exactly one draw per step
            @test st.position == x && st.step == k && st.noise.cursor == 1
            if !(model isa SDE)                               # VP shortcut is wrong here (D66)
                @test !(r.position ≈ diffuse_em(model, x, τ, τ_next, ξ))
            end
            check_paths((x, k, v) -> integrator_step(EulerMaruyamaIntegrator(), model, timer, p,
                             IntegratorState(x, k, RecordedNoise(v, 1)), nothing, nothing).position,
                        x, k, vec(ξ); T)
        end
    end
end

@testset "EulerMaruyama agrees with Diffuse's drift for the VP SDE (D66)" begin
    model, timer = TIER1_CASES[1]
    x, ξ = [0.3 -0.7 1.1; 0.2 0.5 -0.4], [0.25 -1.5 0.75; 1.0 -0.5 2.0]
    τ, τ_next = grid_time(timer, 2, Float64), grid_time(timer, 3, Float64)
    @test expected_em(model, x, τ, τ_next, ξ) ≈ diffuse_em(model, x, τ, τ_next, ξ)
end