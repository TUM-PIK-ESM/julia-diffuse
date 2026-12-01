using jdl.Testing: test_schedule_interface, test_diffusion_model_interface, test_timer_interface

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
end