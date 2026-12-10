using Random: Xoshiro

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

@testset "Gaussian-mixture references" begin
    gm = GaussianMixture([0.3, 0.7], [[-1.0, 0.5], [1.5, -0.5]], [0.4, 0.8])
    x = [-1.2 0.3 2.0; 0.4 -0.1 -0.6]                    # d = 2, n = 3
    cases = [(0.8, 0.6), (0.3, 1.2), (1.0, 0.2)]          # (α, σ)

    @testset "score matches finite difference of the log density" begin
        h = 1e-6
        for (α, σ) in cases, k in 1:2
            e = zeros(2); e[k] = h
            fd = (mixture_logpdf(gm, x .+ e, α, σ) .- mixture_logpdf(gm, x .- e, α, σ)) ./ 2h
            @test mixture_quantities(gm, x, α, σ).score[k:k, :] ≈ fd rtol = 1e-6
        end
    end

    @testset "x = α E[x₀|x] + σ E[ε|x], score = −E[ε|x]/σ" begin
        for (α, σ) in cases
            q = mixture_quantities(gm, x, α, σ)
            @test α .* q.x0 .+ σ .* q.noise ≈ x
            @test q.score ≈ .-q.noise ./ σ
        end
    end

    @testset "one component equals the Gaussian reference" begin
        g1 = GaussianMixture([1.0], [[0.7, 0.7]], [1.3])
        for (α, σ) in cases
            q = mixture_quantities(g1, x, α, σ)
            @test q.x0 ≈ gaussian_x0_mean(x, α, σ, 0.7, 1.3)
            @test q.score ≈ gaussian_score(x, α, σ, 0.7, 1.3)
        end
    end

    @testset "E[x₀|x] matches Bayes by quadrature (1D, two components)" begin
        g = GaussianMixture([0.3, 0.7], [[-1.0], [1.5]], [0.4, 0.8])
        α, σ = 0.8, 0.6
        x0s = range(-8.0, 8.0; length = 400_001)
        prior = @. 0.3 * exp(-(x0s + 1)^2 / (2 * 0.4^2)) / 0.4 +
                   0.7 * exp(-(x0s - 1.5)^2 / (2 * 0.8^2)) / 0.8
        for xv in (-2.0, 0.3, 2.5)
            w = @. prior * exp(-(xv - α * x0s)^2 / (2σ^2))
            @test mixture_quantities(g, fill(xv, 1, 1), α, σ).x0[1] ≈ sum(w .* x0s) / sum(w) rtol = 1e-8
        end
    end

    @testset "finite far from all components" begin
        q = mixture_quantities(gm, fill(1e3, 2, 1), 0.8, 0.6)
        @test all(isfinite, q.score) && all(isfinite, q.x0) && all(isfinite, q.noise)
    end

    @testset "number type preserved" begin
        g32 = GaussianMixture(Float32[0.3, 0.7], [Float32[-1, 0.5], Float32[1.5, -0.5]], Float32[0.4, 0.8])
        q = mixture_quantities(g32, Float32.(x), 0.8f0, 0.6f0)
        @test eltype(q.score) == eltype(q.x0) == eltype(q.noise) == Float32
    end

    @testset "noised mixture: density equals the noised density" begin
        for (α, σ) in cases
            @test mixture_logpdf(noised_mixture(gm, α, σ), x, 1.0, 0.0) ≈ mixture_logpdf(gm, x, α, σ)
        end
    end

    @testset "moments match quadrature of the 1-D marginal" begin
        for k in 1:2
            mo = mixture_moments(gm, k)
            xs = range(-15.0, 15.0; length = 600_001)
            p = sum(gm.weights[i] .* exp.(-(xs .- gm.means[i][k]) .^ 2 ./ (2 * gm.stds[i]^2)) ./
                    (sqrt(2π) * gm.stds[i]) for i in 1:2)
            Z = sum(p)
            m = sum(xs .* p) / Z
            @test mo.mean ≈ m rtol = 1e-8
            @test mo.var ≈ sum((xs .- m) .^ 2 .* p) / Z rtol = 1e-8
            @test mo.m4 ≈ sum((xs .- m) .^ 4 .* p) / Z rtol = 1e-8
        end
    end

    @testset "exact sampler: moments and mean responsibility (z = 4.5)" begin
        n = 200_000
        s = sample_mixture(Xoshiro(5), gm, n)
        for k in 1:2
            mo = mixture_moments(gm, k)
            @test abs(sum(s[k, :]) / n - mo.mean) < 4.5 * sqrt(mo.var / n)
        end
        r = mixture_quantities(gm, s, 1.0, 0.0).responsibilities    # E[p(i | x)] = wᵢ
        for i in 1:2
            ri = vec(r[i])
            m = sum(ri) / n
            @test abs(m - gm.weights[i]) < 4.5 * sqrt(sum(abs2, ri .- m) / (n - 1) / n)
        end
    end

    @testset "score network: per-sample t (Tier 4 reference)" begin
        model = SDE(LinearSchedule(b_min = 0.1, b_max = 20.0))
        t = [0.2, 0.5, 0.9]
        net = mixture_score_net(gm, model)
        for j in 1:3
            α, σ = signal_level(model, t[j]), noise_level(model, t[j])
            @test net(x, t, nothing, nothing)[:, j] ≈ mixture_quantities(gm, x[:, j:j], α, σ).score[:, 1]
        end
    end

end

@testset "exact probability-flow solution for Gaussian data" begin
    μ, s = 0.5, 0.8
    x = [0.3 -0.7 1.1; 0.2 0.5 -0.4]
    lv(model, t) = (signal_level(model, t), noise_level(model, t))
    for (model, t₀, t₁) in ((SDE(LinearSchedule(b_min = 0.1, b_max = 20.0)), 0.9, 0.2),
                            (SDE(CosineSchedule()), 0.9, 0.2),
                            (Flow(), 0.9, 0.2), (EDM(), 30.0, 0.5))
        flow(x, a, b) = gaussian_flow(x, lv(model, a)..., lv(model, b)..., μ, s)

        # Identity at equal times, and composition t₀ → t_m → t₁ equals t₀ → t₁.
        @test flow(x, t₀, t₀) ≈ x
        t_m = (t₀ + t₁) / 2
        @test flow(flow(x, t₀, t_m), t_m, t₁) ≈ flow(x, t₀, t₁)

        # It solves the ODE: d/dt of the solution equals D48's velocity f x − g²/2 · score,
        # by central finite differences in t (an independent identity).
        for t in (t₁, t_m)
            y = flow(x, t₀, t)
            h = 1e-6 * max(1, t)
            dy = (flow(x, t₀, t + h) .- flow(x, t₀, t - h)) ./ (2h)
            f, g = sde_coefficients(model, t)
            velocity = f .* y .- g^2 / 2 .* gaussian_score(y, lv(model, t)..., μ, s)
            @test dy ≈ velocity rtol = 1e-6
        end
    end
end