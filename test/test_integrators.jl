using jdl.Testing: check_paths, for_each_precision, run_on_reactant

const PREDICTION_TYPES = (ScorePrediction(), NoisePrediction(), VelocityPrediction(),
                          VPrediction(), X0Prediction())
const STEP_MODELS = (SDE(LinearSchedule(b_min = 0.1, b_max = 20.0)), Flow(), EDM())
linear_net(x, t, c, θ) = θ .* x .+ reshape(t, 1, :)

@testset "integrator layer" begin
    @testset "predict with several targets: $(nameof(typeof(model))), $(nameof(typeof(out)))" for model in STEP_MODELS, out in PREDICTION_TYPES
        for_each_precision() do T
            p = Predictor(linear_net, out)
            x, t, θ = T[0.3 -0.7 1.1; 0.2 0.5 -0.4], T(0.4), T(0.8)
            single(tg) = predict(tg, p, model, x, t, nothing, θ)
            pair = predict((X0Prediction(), NoisePrediction()), p, model, x, t, nothing, θ)
            @test pair[1] == single(X0Prediction()) && pair[2] == single(NoisePrediction())   # bit for bit
            all5 = predict(PREDICTION_TYPES, p, model, x, t, nothing, θ)
            @test all(map((r, tg) -> r == single(tg), all5, PREDICTION_TYPES))
            check_paths((x, t, θ) -> predict((X0Prediction(), NoisePrediction()), p, model, x, t, nothing, θ),
                        x, t, θ; T)
        end
    end

    @testset "one network evaluation for several targets (D64, D69)" begin
        calls = Ref(0)
        p = Predictor((x, t, c, θ) -> (calls[] += 1; θ .* x), NoisePrediction())
        predict((X0Prediction(), NoisePrediction(), ScorePrediction()), p, Flow(), [0.5 1.0], 0.5, nothing, 0.8)
        @test calls[] == 1
    end

    @testset "boundary checks apply to several targets (D15, D24)" begin
        p = Predictor(linear_net, NoisePrediction())
        @test_throws DimensionMismatch predict((X0Prediction(), NoisePrediction()), p, Flow(),
                                               [0.5 1.0], 0.5, ones(1, 3), 0.8)
        @test_throws ArgumentError predict((X0Prediction(), NoisePrediction()), p, Flow(),
                                           Float32[0.5 1.0], 0.5f0, ones(1, 2), 0.8f0)
    end

    @testset "IntegratorState through run_steps (D39, D67, D69): $(nameof(typeof(s)))" for s in (TracedLoop(), UnrolledLoop())
        step(st, k) = begin
            ξ, noise = draw(st.noise, GaussianDraw(), Float64, (2,))
            IntegratorState(st.position .+ ξ, st.step + 1, noise)
        end
        st = IntegratorState([0.0, 0.0], 1, RecordedNoise(collect(1.0:6.0)))

        r = run_steps(step, st, 3; strategy = s)
        @test r.position == [9.0, 12.0] && r.step == 4 && r.noise.cursor == 7
        @test st.position == [0.0, 0.0] && st.step == 1               # input unchanged

        rst = Reactant.to_rarray(st; track_numbers = Number)
        g = st -> run_steps(step, st, 3; strategy = s)
        compiled = Reactant.@compile g(rst)
        r1 = compiled(rst)
        r2 = compiled(rst)                                             # same input object again
        @test Array(r1.position) == Array(r2.position) == [9.0, 12.0]
        @test Reactant.to_number(r2.step) == 4
        @test Array(rst.position) == [0.0, 0.0] && Reactant.to_number(rst.step) == 1

        @test run_on_reactant(() -> run_steps(step, st, 3; strategy = s).position) == [9.0, 12.0]   # D67
    end

    @testset "sizing recorded noise (D68, D69)" begin
        using Random: Xoshiro
        using jdl.Testing: count_draws, recorded_noise_for

        # Two draws of different shapes per step, and an invariant.
        function two_draws(st, k, θ)
            a, noise = draw(st.noise, GaussianDraw(), Float32, (2,))
            b, noise = draw(noise, UniformDraw(), Float32, (1, 3))
            IntegratorState(θ .* st.position .+ a .+ sum(b), st.step + 1, noise)
        end
        no_draws(st, k) = IntegratorState(st.position, st.step + 1, st.noise)

        st = IntegratorState(zeros(Float32, 2), 1, RNGNoise(Xoshiro(1)))
        @test count_draws(two_draws, st, 4, 0.5f0) == 4 * (2 + 3)
        @test count_draws(no_draws, st, 4) == 0

        rec = recorded_noise_for(two_draws, st, 4, 0.5f0; rng = Xoshiro(2))
        @test rec isa RecordedNoise && eltype(rec.recording) == Float32
        @test length(rec.recording) == 20

        # Exactly consumed: a run from the recording ends one past its last value.
        r = run_steps(two_draws, IntegratorState(zeros(Float32, 2), 1, rec), 4, 0.5f0)
        @test r.noise.cursor == 21
        @test_throws ArgumentError run_steps(two_draws, IntegratorState(zeros(Float32, 2), 1, rec), 5, 0.5f0)
    end
end