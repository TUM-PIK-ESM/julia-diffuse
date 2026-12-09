using jdl.Testing: test_schedule_interface, test_diffusion_model_interface, test_timer_interface, test_prediction_interface,
                   test_noise_source_interface, test_integrator_interface
# A schedule whose integral disagrees with β (the Diffuse CosineSchedule failure mode).
struct InconsistentSchedule <: AbstractSchedule end
jdl.beta(::InconsistentSchedule, t) = 2 * t
jdl.beta_integral(::InconsistentSchedule, t) = t^2 + t / 10        # true integral: t²

# A model whose g does not match its σ.
struct InconsistentModel <: AbstractDiffusionModel end
jdl.signal_level(::InconsistentModel, t) = one(t)
jdl.noise_level(::InconsistentModel, t) = t
jdl.sde_coefficients(::InconsistentModel, t) = (zero(t), sqrt(3t))   # correct: sqrt(2t)

# A timer whose grid increases instead of decreasing.
struct IncreasingTimer <: AbstractTimer end
jdl.n_steps(::IncreasingTimer) = 4
jdl.grid_time(::IncreasingTimer, k, ::Type{T}) where {T} = k * one(T)

# A prediction type whose conversions are not inverse to each other.
struct BrokenPrediction <: AbstractPrediction end
jdl.from_x0_noise(::BrokenPrediction, x0, noise, model, x, t) = 2 .* x0
jdl.to_x0_noise(::BrokenPrediction, q, model, x, t) = (q, q)

using Random

# A noise source that ignores the requested number type.
struct WrongTypeNoise <: AbstractNoiseSource end
jdl.draw(n::WrongTypeNoise, ::AbstractDrawDistribution, ::Type{T}, dims::Dims) where {T} =
    (zeros(Float64, dims), n)
jdl.copy_state(n::WrongTypeNoise) = n
jdl.trace_state(n::WrongTypeNoise) = n

# A noise source without copy_state / trace_state methods (D68).
struct NoMethodsDrawNoise <: AbstractNoiseSource end
jdl.draw(n::NoMethodsDrawNoise, ::AbstractDrawDistribution, ::Type{T}, dims::Dims) where {T} =
    (zeros(T, dims), n)

# An integrator that ignores the position's number type.
struct WrongTypeIntegrator <: AbstractIntegrator end
jdl.integrator_step(::WrongTypeIntegrator, model, timer, predictor, s, c, θ) =
    IntegratorState(Float64.(s.position), s.step + 1, s.noise)

# An integrator that does not advance the step counter (D69).
struct StuckCounterIntegrator <: AbstractIntegrator end
jdl.integrator_step(::StuckCounterIntegrator, model, timer, predictor, s, c, θ) =
    IntegratorState(s.position, s.step, s.noise)

# An integrator that draws from the global generator (D16).
struct GlobalRNGIntegrator <: AbstractIntegrator end
jdl.integrator_step(::GlobalRNGIntegrator, model, timer, predictor, s, c, θ) =
    IntegratorState(s.position .+ randn(eltype(s.position), size(s.position)) ./ 100, s.step + 1, s.noise)

# An integrator that draws but returns the old noise source, so every step reuses the same values (D68).
struct DroppedNoiseIntegrator <: AbstractIntegrator end
function jdl.integrator_step(::DroppedNoiseIntegrator, model, timer, predictor, s, c, θ)
    z, _ = draw(s.noise, GaussianDraw(), eltype(s.position), size(s.position))
    return IntegratorState(s.position .+ z ./ 100, s.step + 1, s.noise)
end

@testset "conformance: built-in components" begin
    test_schedule_interface(LinearSchedule(b_min = 0.1, b_max = 20.0))
    test_schedule_interface(CosineSchedule())
    test_schedule_interface(CosineSchedule(T = 3.0); t_range = (0.0, 3.0))

    test_diffusion_model_interface(SDE(LinearSchedule(b_min = 0.1, b_max = 20.0)))
    test_diffusion_model_interface(SDE(CosineSchedule()))
    test_diffusion_model_interface(Flow())
    test_diffusion_model_interface(EDM(); t_range = (0.0, 80.0))

    test_timer_interface(VpTimer(n_steps = 49, eps = 1e-5, tf = 1.0))
    test_timer_interface(HeunTimer(n_steps = 18, t_min = 0.002, t_max = 80.0))
    test_timer_interface(HeunTimer(n_steps = 1, t_min = 0.1, t_max = 1.0))

    for model in (SDE(LinearSchedule(b_min = 0.1, b_max = 20.0)), Flow()),
        type in (X0Prediction(), NoisePrediction(), ScorePrediction(), VPrediction(), VelocityPrediction())
        test_prediction_interface(type, model)
    end
    for type in (X0Prediction(), NoisePrediction(), ScorePrediction(), VPrediction(), VelocityPrediction())
        test_prediction_interface(type, EDM(); t_range = (0.0, 2.0))
    end

    test_noise_source_interface(T -> RNGNoise(Xoshiro(1));
        make_reactant_source = T -> RNGNoise(Reactant.ReactantRNG(Reactant.to_rarray(UInt64[1, 0]))))
    test_noise_source_interface(T -> RecordedNoise(T.(collect(1:64)) ./ 8))

    test_integrator_interface(EulerIntegrator())

    test_integrator_interface(EulerIntegrator(churn = StochasticChurn(rate = 1)))
    test_integrator_interface(HeunIntegrator())
    test_integrator_interface(HeunIntegrator(churn = StochasticChurn(rate = 1)))

    test_integrator_interface(DDIMIntegrator())
    test_integrator_interface(DDIMIntegrator(churn = StochasticChurn(rate = 1)))

    test_integrator_interface(DPMpp2sIntegrator())
    test_integrator_interface(DPMpp2sIntegrator(churn = StochasticChurn(rate = 1)))

    test_integrator_interface(EulerMaruyamaIntegrator())

end

@testset "conformance: broken components are caught" begin
    ts = @testset CaptureTestSet "schedule" begin
        test_schedule_interface(InconsistentSchedule())
    end
    @test captured_failures(ts) >= 1
    @test count_errors(ts) == 0 

    ts = @testset CaptureTestSet "model" begin
        test_diffusion_model_interface(InconsistentModel())
    end
    @test captured_failures(ts) >= 1
    @test count_errors(ts) == 0

    ts = @testset CaptureTestSet "timer" begin
        test_timer_interface(IncreasingTimer())
    end
    @test captured_failures(ts) >= 1
    @test count_errors(ts) == 0

    ts = @testset CaptureTestSet "prediction" begin
        test_prediction_interface(BrokenPrediction(), Flow())
    end
    @test captured_failures(ts) >= 1
    @test count_errors(ts) == 0

        ts = @testset CaptureTestSet "noise source: wrong number type" begin
        @test_logs (:error, r"compiled run_steps failed") match_mode = :any test_noise_source_interface(T -> WrongTypeNoise())

    end
    @test captured_failures(ts) >= 1
    @test count_errors(ts) == 0

    ts = @testset CaptureTestSet "noise source: missing methods" begin
        @test_logs (:error, r"compiled run_steps failed") match_mode = :any test_noise_source_interface(T -> NoMethodsDrawNoise())
    end
    @test captured_failures(ts) >= 1
    @test count_errors(ts) == 0

    for broken in (WrongTypeIntegrator(), StuckCounterIntegrator(), GlobalRNGIntegrator(), DroppedNoiseIntegrator())
        ts = @testset CaptureTestSet "integrator: $(nameof(typeof(broken)))" begin
            # attempt logs each exception it catches; capture the logs so they don't print
            @test_logs match_mode = :any test_integrator_interface(broken)
        end
        @test captured_failures(ts) >= 1
        @test count_errors(ts) == 0
    end
end