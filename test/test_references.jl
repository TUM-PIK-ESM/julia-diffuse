function x0_mean_by_quadrature(x, α, σ, μ, s; n = 200_001, width = 12)
    x0s = range(μ - width * s, μ + width * s; length = n)
    w = @. exp(-(x0s - μ)^2 / (2s^2) - (x - α * x0s)^2 / (2σ^2))
    return sum(w .* x0s) / sum(w)
end

marginal_logpdf(x, α, σ, μ, s) = -(x - α * μ)^2 / (2 * gaussian_var(α, σ, s))

@testset "Gaussian references" begin
    μ, s = 0.7, 1.3
    cases = [(0.8, 0.6), (0.3, 1.2), (1.0, 0.5)]
    xs = [-2.0, 0.5, 3.0]

    @testset "E[x_0 | x] matches Bayes by quadrature" begin
        for (α, σ) in cases, x in xs
            @test gaussian_x0_mean(x, α, σ, μ, s) ≈ x0_mean_by_quadrature(x, α, σ, μ, s) rtol = 1e-8
        end
    end

    @testset "score matches finite difference of the log density" begin
        h = 1e-5
        for (α, σ) in cases, x in xs
            fd = (marginal_logpdf(x + h, α, σ, μ, s) - marginal_logpdf(x - h, α, σ, μ, s)) / 2h
            @test gaussian_score(x, α, σ, μ, s) ≈ fd rtol = 1e-6
        end
    end

    @testset "boundary cases" begin
        x = 2.0
        @test gaussian_x0_mean(x, 0.0, 1.0, μ, s) ≈ μ
        @test gaussian_eps_mean(x, 0.0, 1.0, μ, s) ≈ x
    end

    @testset "number type preserved" begin
        r = gaussian_x0_mean(1.5f0, 0.8f0, 0.6f0, 0.7f0, 1.3f0)
        @test r isa Float32
    end

    @testset "per-sample α, σ broadcast over the batch dimension" begin
        x = [1.0 2.0; 3.0 4.0]
        α = reshape([0.8, 0.3], 1, 2)
        σ = reshape([0.6, 1.2], 1, 2)
        r = gaussian_x0_mean(x, α, σ, μ, s)
        @test r[:, 1] ≈ gaussian_x0_mean(x[:, 1], 0.8, 0.6, μ, s)
        @test r[:, 2] ≈ gaussian_x0_mean(x[:, 2], 0.3, 1.2, μ, s)
    end
end