using jdl.Testing: check_paths, for_each_precision

# Exact quantities of every prediction type for Gaussian data N(μ, s²I), at x and t.
function exact_quantities(model, x, t, μ, s)
    α, σ = signal_level.(Ref(model), t), noise_level.(Ref(model), t)
    x0 = gaussian_x0_mean(x, α, σ, μ, s)
    noise = gaussian_eps_mean(x, α, σ, μ, s)
    h = 1e-6
    dα = (signal_level.(Ref(model), t .+ h) .- signal_level.(Ref(model), t .- h)) ./ 2h
    dσ = (noise_level.(Ref(model), t .+ h) .- noise_level.(Ref(model), t .- h)) ./ 2h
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

# A "network" returning the exact quantity `field` for Gaussian data.
exact_network(field, model, μ, s) =
    (x, t, c, θ) -> getfield(exact_quantities(model, x, reshape(t, 1, :), μ, s), field)

@testset "predict: every pair of types, exact quantities" begin
    μ, s = 0.7, 1.3
    x = [-2.0 0.5; 1.0 3.0; 0.2 -0.4]                  # 3 features × 2 particles
    for (model, ts) in PREDICTION_MODELS
        for (source, sfield) in PREDICTION_FIELDS
            p = Predictor(exact_network(sfield, model, μ, s), source)
            for (target, tfield) in PREDICTION_FIELDS
                @testset "$(nameof(typeof(source))) → $(nameof(typeof(target))), $(nameof(typeof(model)))" begin
                    t = ts[1]                                    # scalar t (library-generated)
                    exact = getfield(exact_quantities(model, x, t, μ, s), tfield)
                    @test predict(target, p, model, x, t, nothing, nothing) ≈ exact rtol = 1e-6

                    tv = [ts[1], ts[2]]                          # per-particle t (user-provided)
                    exact_v = getfield(exact_quantities(model, x, reshape(tv, 1, :), μ, s), tfield)
                    @test predict(target, p, model, x, tv, nothing, nothing) ≈ exact_v rtol = 1e-6
                end
            end
        end
    end
end

@testset "predict: same type returns the network output unchanged" begin
    out = [1.0 2.0; 3.0 4.0]
    p = Predictor((x, t, c, θ) -> out, NoisePrediction())
    @test predict(NoisePrediction(), p, Flow(), zeros(2, 2), 0.5, nothing, nothing) === out
end

@testset "predict: network boundary" begin
    seen = Ref{Any}()
    p = Predictor((x, t, c, θ) -> (seen[] = (t, c, θ); zero(x)), NoisePrediction())
    x = zeros(3, 4)
    predict(NoisePrediction(), p, Flow(), x, 0.5, nothing, [1.0])
    @test seen[][1] == fill(0.5, 4)                       # scalar t expanded per particle
    @test seen[][3] == [1.0]                              # θ passed through

    c = ones(2, 4)
    predict(NoisePrediction(), p, Flow(), x, 0.5, c, nothing)
    @test seen[][2] === c                                 # c passed through unchanged
end

@testset "predict: errors" begin
    p = Predictor((x, t, c, θ) -> zero(x), NoisePrediction())
    x = zeros(Float32, 3, 4)
    @test_throws DimensionMismatch predict(NoisePrediction(), p, Flow(), x, [0.5f0, 0.5f0], nothing, nothing)
    @test_throws DimensionMismatch predict(NoisePrediction(), p, Flow(), x, 0.5f0, ones(Float32, 2, 3), nothing)

    err = try
        predict(NoisePrediction(), p, Flow(), x, 0.5f0, ones(Float64, 2, 4), nothing)
    catch e
        e
    end
    @test err isa ArgumentError
    @test occursin("Float32.(c)", err.msg)                # D24: actionable message

    q = Predictor((x, t, c, θ) -> zero(x), NoisePrediction(); trained_under = Flow())
    @test_throws ArgumentError predict(NoisePrediction(), q, Flow(), x, 0.5f0, nothing, nothing)
end

@testset "predict: both paths, both precisions" begin
    model = SDE(LinearSchedule(b_min = 0.1, b_max = 20.0))
    net = (x, t, c, θ) -> θ .* x .+ reshape(t, 1, :) .+ c
    for_each_precision() do T
        x = T[1 2; 3 4]
        c = T[0.5 -0.5; 1 0]
        θ = T[0.1, 0.2]
        for (source, _) in PREDICTION_FIELDS, (target, _) in PREDICTION_FIELDS
            p = Predictor(net, source)
            check_paths((x, t, c, θ) -> predict(target, p, model, x, t, c, θ), x, T(0.4), c, θ; T)
            check_paths((x, t, c, θ) -> predict(target, p, model, x, t, c, θ), x, T[0.3, 0.6], c, θ; T)
        end
    end
end

@testset "predict: conversions at the ends of the time axis" begin
    μ, s = 0.7, 1.3
    x = [-2.0 0.5; 1.0 3.0]
    U, N, X, V = VelocityPrediction(), NoisePrediction(), X0Prediction(), VPrediction()
    field = Dict(U => :velocity, N => :noise, X => :x0, V => :v)
    # Only pairs whose result is mathematically determined at that time.
    cases = (
        (Flow(), 1.0, ((U, X), (U, N), (U, V), (X, U), (V, U))),
        (Flow(), 0.0, ((U, X), (U, N), (N, U), (V, U))),
        (EDM(),  0.0, ((U, X), (U, N), (N, U), (V, U))),
    )
    for (model, t, pairs) in cases
        q = exact_quantities(model, x, t, μ, s)
        for (source, target) in pairs
            @testset "$(nameof(typeof(source))) → $(nameof(typeof(target))), $(nameof(typeof(model))), t = $t" begin
                p = Predictor((x, t, c, θ) -> getfield(q, field[source]), source)
                r = predict(target, p, model, x, t, nothing, nothing)
                @test all(isfinite, r)
                @test r ≈ getfield(q, field[target]) rtol = 1e-6 atol = 1e-8
            end
        end
    end
end

@testset "predict: no NaN gradients from unused hub values (α = 0)" begin
    using jdl.Testing: check_gradient
    x = [0.3 -1.2; 0.8 0.1]
    θ = [0.5 -0.3; 0.2 0.4]
    for (source, target) in ((NoisePrediction(), ScorePrediction()), (ScorePrediction(), NoisePrediction()))
        p = Predictor((x, t, c, θ) -> θ .* x, source)
        check_gradient(θ -> sum(predict(target, p, Flow(), x, 1.0, nothing, θ)), θ)
        check_gradient(x -> sum(predict(target, p, Flow(), x, 1.0, nothing, θ)), x)
    end
end

@testset "predict: first-order gradients with respect to x and θ" begin
    model = SDE(LinearSchedule(b_min = 0.1, b_max = 20.0))
    x = [0.3 -1.2; 0.8 0.1]
    θ = [0.5 -0.3; 0.2 0.4]
    for (source, target) in ((NoisePrediction(), X0Prediction()),
                             (VPrediction(), ScorePrediction()),
                             (VelocityPrediction(), NoisePrediction()))
        p = Predictor((x, t, c, θ) -> tanh.(θ .* x), source)
        check_gradient(θ -> sum(predict(target, p, model, x, 0.4, nothing, θ)), θ)
        check_gradient(x -> sum(predict(target, p, model, x, 0.4, nothing, θ)), x)
    end
end