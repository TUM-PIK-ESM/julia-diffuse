# Exact references for Gaussian data x₀ ~ N(μ, s² I), noised as x = α x₀ + σ ε.
# α, σ: scalars or arrays broadcastable against x (e.g. shape (1, …, 1, n)).
# μ: scalar or array broadcastable against x. s: scalar.
# All formulas use only arithmetic on the inputs, so the number type is preserved.

gaussian_var(α, σ, s) = @. α^2 * s^2 + σ^2

gaussian_score(x, α, σ, μ, s) = @. -(x - α * μ) / gaussian_var(α, σ, s)

gaussian_x0_mean(x, α, σ, μ, s) = @. μ + (α * s^2 / gaussian_var(α, σ, s)) * (x - α * μ)

gaussian_eps_mean(x, α, σ, μ, s) = @. (σ / gaussian_var(α, σ, s)) * (x - α * μ)

# Gaussian mixture data x₀ ~ Σᵢ wᵢ N(μᵢ, sᵢ² I) in d dimensions, parameters in number type T.
struct GaussianMixture{T}
    weights::Vector{T}            # wᵢ, summing to 1
    means::Vector{Vector{T}}      # μᵢ, each of length d
    stds::Vector{T}               # sᵢ
end

# Exact score, E[x₀|x] and E[ε|x] for x of shape (d, n), noised as x = α x₀ + σ ε.
# α, σ: scalars or arrays of shape (1, n). Responsibilities via log-sum-exp (finite far
# from all components).
function mixture_quantities(gm::GaussianMixture{T}, x, α, σ) where {T}
    d = size(x, 1)
    K = length(gm.weights)
    V = [@. α^2 * gm.stds[i]^2 + σ^2 for i in 1:K]
    diff = [x .- α .* gm.means[i] for i in 1:K]
    logp = [@. log(gm.weights[i]) - d * log(2 * T(π) * V[i]) / 2 -
           $(sum(abs2, diff[i]; dims = 1)) / (2 * V[i]) for i in 1:K]
    m = reduce((a, b) -> max.(a, b), logp)
    e = [exp.(logp[i] .- m) for i in 1:K]
    total = reduce(+, e)
    r = [e[i] ./ total for i in 1:K]                  # responsibilities, shape (1, n)
    score = sum(r[i] .* (.-diff[i] ./ V[i]) for i in 1:K)
    x0 = sum(r[i] .* (gm.means[i] .+ (α .* gm.stds[i]^2 ./ V[i]) .* diff[i]) for i in 1:K)
    noise = sum(r[i] .* (σ ./ V[i]) .* diff[i] for i in 1:K)
    return (score = score, x0 = x0, noise = noise, responsibilities = r)
end

# Log density of the noised mixture (independent check of the score), x of shape (d, n).
function mixture_logpdf(gm::GaussianMixture, x, α, σ)
    d = size(x, 1)
    dens = sum(gm.weights[i] .* exp.(-sum(abs2, x .- α .* gm.means[i]; dims = 1) ./
                                     (2 * (α^2 * gm.stds[i]^2 + σ^2))) ./
               (2π * (α^2 * gm.stds[i]^2 + σ^2))^(d / 2) for i in eachindex(gm.weights))
    return log.(dens)
end

# Exact probability-flow ODE solution for Gaussian data N(μ, s² I): maps x at a time with
# levels (α′, σ′) to the time with levels (α, σ), for any two times (D48, WP5):
#   x_t − α_t μ = √(V_t / V_t′) (x_t′ − α_t′ μ),  V = α² s² + σ².
gaussian_flow(x, α′, σ′, α, σ, μ, s) =
    @. α * μ + sqrt(gaussian_var(α, σ, s) / gaussian_var(α′, σ′, s)) * (x - α′ * μ)

# The noised mixture at levels (α, σ) is itself a mixture (WP3): weights wᵢ, means α μᵢ,
# standard deviations √(α² sᵢ² + σ²).
noised_mixture(gm::GaussianMixture, α, σ) =
    GaussianMixture(gm.weights, [α .* m for m in gm.means], [sqrt(α^2 * s^2 + σ^2) for s in gm.stds])

# n exact samples of the mixture, shape (d, n), own random numbers (D5a).
function sample_mixture(rng, gm::GaussianMixture{T}, n) where {T}
    d = length(gm.means[1])
    c = cumsum(gm.weights)
    x = Matrix{T}(undef, d, n)
    for j in 1:n
        i = something(findfirst(>=(rand(rng, T)), c), length(c))
        x[:, j] = gm.means[i] .+ gm.stds[i] .* randn(rng, T, d)
    end
    return x
end

# Exact mean, variance and 4th central moment of coordinate k. For a component N(μᵢ, sᵢ²)
# with δᵢ = μᵢ − m: E[(X − m)⁴] = δᵢ⁴ + 6 δᵢ² sᵢ² + 3 sᵢ⁴.
function mixture_moments(gm::GaussianMixture, k)
    w, μ, s = gm.weights, [m[k] for m in gm.means], gm.stds
    m = sum(w .* μ)
    δ = μ .- m
    return (mean = m, var = sum(w .* (s .^ 2 .+ δ .^ 2)),
            m4 = sum(w .* (δ .^ 4 .+ 6 .* δ .^ 2 .* s .^ 2 .+ 3 .* s .^ 4)))
end

# Network returning the exact score of the noised mixture under `model` (per-sample t).
function mixture_score_net(gm::GaussianMixture, model)
    return function (x, t, c, θ)
        tt = reshape(t, 1, :)
        α, σ = signal_level.(Ref(model), tt), noise_level.(Ref(model), tt)
        return mixture_quantities(gm, x, α, σ).score
    end
end