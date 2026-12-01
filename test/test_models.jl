using jdl.Testing: check_paths, for_each_precision, simpson

@testset "LinearSchedule and SDE" begin
    sched = LinearSchedule(b_min = 0.1, b_max = 20.0)
    model = SDE(sched)

    @testset "both paths, both precisions" begin
        for_each_precision() do T
            for t in T.([0.0, 1e-3, 0.3, 1.0])
                check_paths(t -> beta(sched, t), t; T)
                check_paths(t -> beta_integral(sched, t), t; T)
                check_paths(t -> signal_level(model, t), t; T)
                check_paths(t -> noise_level(model, t), t; T)
                check_paths(t -> sde_coefficients(model, t), t; T)
            end
        end
    end

    @testset "endpoint values" begin
        @test beta(sched, 0.0) == 0.1
        @test beta(sched, 1.0) == 20.0
        @test signal_level(model, 0.0) == 1.0
        @test noise_level(model, 0.0) == 0.0
    end

    @testset "integral matches quadrature of beta" begin
        for t in [0.1, 0.5, 1.0]
            @test beta_integral(sched, t) ≈ simpson(τ -> beta(sched, τ), t) rtol = 1e-10
        end
    end

    @testset "variance preserving: α² + σ² = 1" begin
        for t in range(0.0, 1.0; length = 11)
            @test signal_level(model, t)^2 + noise_level(model, t)^2 ≈ 1
        end
    end

    @testset "σ increases with t" begin
        σs = [noise_level(model, t) for t in range(0.0, 1.0; length = 101)]
        @test issorted(σs) && allunique(σs)
    end

    @testset "σ accurate near t = 0 in Float32" begin
        t = 1f-6
        σ32 = noise_level(model, t)
        σ64 = noise_level(model, Float64(t))
        @test σ32 ≈ σ64 rtol = 1e-5
    end
end

@testset "Flow" begin
    model = Flow()

    @testset "both paths, both precisions" begin
        for_each_precision() do T
            for t in T.([0.0, 0.3, 1.0])
                check_paths(t -> signal_level(model, t), t; T)
                check_paths(t -> noise_level(model, t), t; T)
            end
            for t in T.([0.0, 0.3, 0.9])          # f and g are infinite at t = 1
                check_paths(t -> sde_coefficients(model, t), t; T)
            end
        end
    end

    @testset "hand-computed values" begin
        @test signal_level(model, 0.0) == 1.0 && noise_level(model, 0.0) == 0.0
        @test signal_level(model, 1.0) == 0.0 && noise_level(model, 1.0) == 1.0
        f, g = sde_coefficients(model, 0.5)
        @test f ≈ -2.0
        @test g ≈ sqrt(2.0)
    end

    @testset "α + σ = 1" begin
        for t in range(0.0, 1.0; length = 11)
            @test signal_level(model, t) + noise_level(model, t) ≈ 1
        end
    end
end

@testset "EDM" begin
    model = EDM()

    @testset "both paths, both precisions" begin
        for_each_precision() do T
            for t in T.([0.0, 0.5, 80.0])
                check_paths(t -> signal_level(model, t), t; T)
                check_paths(t -> noise_level(model, t), t; T)
                check_paths(t -> sde_coefficients(model, t), t; T)
            end
        end
    end

    @testset "hand-computed values" begin
        @test signal_level(model, 2.0) == 1.0
        @test noise_level(model, 2.0) == 2.0
        f, g = sde_coefficients(model, 2.0)
        @test f == 0.0
        @test g ≈ 2.0
    end
end

@testset "CosineSchedule" begin
    sched = CosineSchedule()
    model = SDE(sched)

    @testset "both paths, both precisions" begin
        for_each_precision() do T
            for t in T.([0.0, 1e-3, 0.5, 0.9, 1.0])
                check_paths(t -> beta(sched, t), t; T)
                check_paths(t -> beta_integral(sched, t), t; T)
                check_paths(t -> signal_level(model, t), t; T)
                check_paths(t -> noise_level(model, t), t; T)
            end
            sched3 = CosineSchedule(T = 3.0)
            for t in T.([0.0, 1.5, 3.0])
                check_paths(t -> beta(sched3, t), t; T)
                check_paths(t -> beta_integral(sched3, t), t; T)
            end
        end
    end

    @testset "exact values at the noise end, both precisions" begin
        for T in (Float32, Float64)
            @test signal_level(model, one(T)) == 0
            @test noise_level(model, one(T)) == 1
            @test beta(sched, one(T)) == Inf
        end
    end

    @testset "integral matches quadrature of beta" begin
        for t in [0.1, 0.5, 0.9]
            @test beta_integral(sched, t) ≈ simpson(τ -> beta(sched, τ), t) rtol = 1e-8
        end
    end

    @testset "matches the published form of α² (Float64, interior)" begin
        s = 0.008
        u(t) = (t + s) / (1 + s) * π / 2
        for t in [0.1, 0.5, 0.9]
            @test signal_level(model, t)^2 ≈ cos(u(t))^2 / cos(u(0))^2 rtol = 1e-12
        end
    end

    @testset "σ accurate near t = 0 in Float32" begin
        @test noise_level(model, 1f-6) ≈ noise_level(model, 1e-6) rtol = 1e-5
    end

    @testset "β positive and increasing on [0, T)" begin
        βs = [beta(sched, t) for t in range(0.0, 0.99; length = 100)]
        @test all(>(0), βs) && issorted(βs)
    end

    @testset "σ increases with t" begin
        σs = [noise_level(model, t) for t in range(0.0, 1.0; length = 101)]
        @test issorted(σs) && allunique(σs)
    end
end