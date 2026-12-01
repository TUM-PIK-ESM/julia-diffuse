using jdl.Testing: check_paths, for_each_precision

# Exact quantities of every prediction type for Gaussian data N(μ, s²I), at x and t.
function exact_quantities(model, x, t, μ, s)
    α, σ = signal_level(model, t), noise_level(model, t)
    x0 = gaussian_x0_mean(x, α, σ, μ, s)
    noise = gaussian_eps_mean(x, α, σ, μ, s)
    h = 1e-6 * max(1.0, abs(t))
    dα = (signal_level(model, t + h) - signal_level(model, t - h)) / 2h
    dσ = (noise_level(model, t + h) - noise_level(model, t - h)) / 2h
    return (
        x0 = x0,
        noise = noise,
        score = gaussian_score(x, α, σ, μ, s),
        v = α .* noise .- σ .* x0,
        velocity = dα .* x0 .+ dσ .* noise,
    )
end

const PREDICTION_FIELDS = (
    X0Prediction() => :x0,
    NoisePrediction() => :noise,
    ScorePrediction() => :score,
    VPrediction() => :v,
    VelocityPrediction() => :velocity,
)

const PREDICTION_MODELS = (
    (SDE(LinearSchedule(b_min = 0.1, b_max = 20.0)), (0.3, 0.7)),
    (SDE(CosineSchedule()), (0.3, 0.7)),
    (Flow(), (0.3, 0.7)),
    (EDM(), (0.5, 2.0)),
)

@testset "prediction types: exact Gaussian quantities" begin
    μ, s = 0.7, 1.3
    x = [-2.0, 0.5, 3.0]
    for (model, ts) in PREDICTION_MODELS, t in ts
        q = exact_quantities(model, x, t, μ, s)
        for (type, field) in PREDICTION_FIELDS
            @testset "$(nameof(typeof(type))), $(nameof(typeof(model))), t = $t" begin
                exact = getfield(q, field)
                @test from_x0_noise(type, q.x0, q.noise, model, x, t) ≈ exact rtol = 1e-6
                x0, noise = to_x0_noise(type, exact, model, x, t)
                @test x0 ≈ q.x0 rtol = 1e-6
                @test noise ≈ q.noise rtol = 1e-6
            end
        end
    end
end

@testset "prediction types: per-sample t" begin
    model = SDE(LinearSchedule(b_min = 0.1, b_max = 20.0))
    x = [1.0 2.0; 3.0 4.0; 5.0 6.0]              # 3 features × 2 samples
    t = reshape([0.3, 0.7], 1, 2)
    for (type, _) in PREDICTION_FIELDS
        out = from_x0_noise(type, x .* 0.5, x .* 0.1, model, x, t)
        for j in 1:2
            @test out[:, j] ≈ from_x0_noise(type, x[:, j] .* 0.5, x[:, j] .* 0.1, model, x[:, j], t[j])
        end
    end
end

@testset "prediction types: both paths, both precisions" begin
    model = SDE(LinearSchedule(b_min = 0.1, b_max = 20.0))
    for_each_precision() do T
        x = T[-2, 0.5, 3]
        x0, noise = T[0.1, 0.2, 0.3], T[-1, 0, 1]
        t = T(0.4)
        for (type, _) in PREDICTION_FIELDS
            check_paths((x0, noise, x, t) -> from_x0_noise(type, x0, noise, model, x, t), x0, noise, x, t; T)
            check_paths((q, x, t) -> to_x0_noise(type, q, model, x, t), x0, x, t; T)
        end
    end
end