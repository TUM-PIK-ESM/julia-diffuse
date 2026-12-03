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