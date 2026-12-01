using jdl.Testing: check_paths, for_each_precision, run_on_reactant

@testset "VpTimer" begin
    timer = VpTimer(n_steps = 49, eps = 1e-5, tf = 1.0)
    n = 49

    @testset "both paths, both precisions, traced k" begin
        for_each_precision() do T
            for k in (1, 2, 25, n, n + 1)
                check_paths(k -> grid_time(timer, k, T), k; T)
            end
        end
    end

    @testset "endpoints exact on both paths (D46)" begin
        for T in (Float32, Float64)
            @test grid_time(timer, 1, T) === T(1.0)
            @test grid_time(timer, n + 1, T) === T(1e-5)
            @test run_on_reactant(k -> grid_time(timer, k, T), 1) === T(1.0)
            @test run_on_reactant(k -> grid_time(timer, k, T), n + 1) === T(1e-5)
            @test noise_end(timer, T) === T(1.0)
            @test data_end(timer, T) === T(1e-5)
        end
    end

    @testset "uniform spacing, strictly decreasing" begin
        τ = [grid_time(timer, k, Float64) for k in 1:n+1]
        @test issorted(τ; rev = true) && allunique(τ)
        @test all(≈((1.0 - 1e-5) / n), -diff(τ))
    end

    @testset "invalid parameters are rejected" begin
        @test_throws ArgumentError VpTimer(n_steps = 0, eps = 0.0, tf = 1.0)
        @test_throws ArgumentError VpTimer(n_steps = 10, eps = 1.0, tf = 0.5)
    end
end

@testset "HeunTimer" begin
    n = 18
    timer = HeunTimer(n_steps = n, t_min = 0.002, t_max = 80.0)

    @testset "both paths, both precisions, traced k" begin
        for_each_precision() do T
            for k in (1, 2, 9, n, n + 1)
                check_paths(k -> grid_time(timer, k, T), k; T)
            end
        end
    end

    @testset "endpoints exact on both paths (D46)" begin
        for T in (Float32, Float64)
            @test grid_time(timer, 1, T) === T(80.0)
            @test grid_time(timer, n + 1, T) === T(0.002)
            @test run_on_reactant(k -> grid_time(timer, k, T), 1) === T(80.0)
            @test run_on_reactant(k -> grid_time(timer, k, T), n + 1) === T(0.002)
        end
    end

    @testset "strictly decreasing, steps shrink towards the data end" begin
        τ = [grid_time(timer, k, Float64) for k in 1:n+1]
        @test issorted(τ; rev = true) && allunique(τ)
        steps = -diff(τ)
        @test issorted(steps; rev = true)
    end

    @testset "ρ = 1 gives uniform spacing (independent identity)" begin
        heun = HeunTimer(n_steps = 10, t_min = 0.1, t_max = 1.0, rho = 1)
        vp = VpTimer(n_steps = 10, eps = 0.1, tf = 1.0)
        for k in 1:11
            @test grid_time(heun, k, Float64) ≈ grid_time(vp, k, Float64)
        end
    end

    @testset "uniform in t^(1/ρ)" begin
        r = [grid_time(timer, k, Float64)^(1 / 7) for k in 1:n+1]
        @test all(≈(-diff(r)[1]), -diff(r))
    end

    @testset "invalid parameters are rejected" begin
        @test_throws ArgumentError HeunTimer(n_steps = 0, t_min = 0.002, t_max = 80.0)
        @test_throws ArgumentError HeunTimer(n_steps = 10, t_min = 80.0, t_max = 0.002)
        @test_throws ArgumentError HeunTimer(n_steps = 10, t_min = 0.002, t_max = 80.0, rho = 0)
    end
end