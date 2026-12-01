using jdl.Testing: check_paths, for_each_precision

@testset "forward_noise: per sample, several ranks" begin
    model = SDE(LinearSchedule(b_min = 0.1, b_max = 20.0))
    t = [0.2, 0.5, 0.9]
    for dims in ((3,), (2, 3), (2, 2, 2, 3))           # batch-last arrays of rank 1, 2, 4
        x0 = reshape(collect(1.0:prod(dims)), dims)
        noise = reshape(collect(prod(dims):-1.0:1.0), dims) ./ 10
        xt = forward_noise(model, x0, noise, t)
        @test size(xt) == dims
        for j in 1:3
            sel = ntuple(i -> i == length(dims) ? j : Colon(), length(dims))
            α, σ = signal_level(model, t[j]), noise_level(model, t[j])
            @test xt[sel...] ≈ α .* x0[sel...] .+ σ .* noise[sel...]
        end
    end
end

@testset "training–sampling agreement (D9a)" begin
    x0 = [0.3 -1.2; 0.8 0.1; -0.5 0.9]
    noise = [-0.5 0.9; 0.1 -0.3; 1.2 0.4]
    for (model, ts) in PREDICTION_MODELS
        t = collect(ts)
        xt = forward_noise(model, x0, noise, t)
        for (A, _) in PREDICTION_FIELDS
            targetA = training_target(A, model, x0, noise, t)
            p = Predictor((x, t, c, θ) -> targetA, A)
            for (B, _) in PREDICTION_FIELDS
                @testset "trained as $(nameof(typeof(A))), sampled as $(nameof(typeof(B))), $(nameof(typeof(model)))" begin
                    @test predict(B, p, model, xt, t, nothing, nothing) ≈
                          training_target(B, model, x0, noise, t) rtol = 1e-8
                end
            end
        end
    end
end

@testset "forward_noise, training_target: errors" begin
    model = Flow()
    x0 = zeros(3, 2)
    @test_throws ArgumentError forward_noise(model, x0, x0, 0.5)
    @test_throws DimensionMismatch forward_noise(model, x0, x0, [0.5])
    @test_throws DimensionMismatch forward_noise(model, x0, zeros(3, 3), [0.5, 0.5])
    @test_throws ArgumentError training_target(NoisePrediction(), model, x0, x0, 0.5)
end

@testset "forward_noise, training_target: both paths, both precisions" begin
    model = SDE(LinearSchedule(b_min = 0.1, b_max = 20.0))
    for_each_precision() do T
        x0 = T[0.3 -1.2; 0.8 0.1]
        noise = T[-0.5 0.9; 0.1 -0.3]
        t = T[0.3, 0.7]
        check_paths((a, b, t) -> forward_noise(model, a, b, t), x0, noise, t; T)
        for (type, _) in PREDICTION_FIELDS
            check_paths((a, b, t) -> training_target(type, model, a, b, t), x0, noise, t; T)
        end
    end
end