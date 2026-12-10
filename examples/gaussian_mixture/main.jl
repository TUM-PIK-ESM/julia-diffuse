# "Hello world": sampling a 2-D Gaussian mixture with its exact score, no training.
#
#     julia --project=examples/gaussian_mixture -e 'using Pkg; Pkg.develop(path = "."); Pkg.instantiate()'
#
# The network is any function f(x, t, c, θ) (D6). Here it is the exact score of the data
# noised to time t, so the sampler's output can be checked against the known distribution.

using jdl
using Random

# Data: weights, means and standard deviations of two Gaussian components.
const W = (0.3, 0.7)
const MU = ((-1.0, 0.5), (1.5, -0.5))
const S = (0.4, 0.8)

# Exact score at time t. Noising x = α x₀ + σ ε turns component N(μᵢ, sᵢ² I) into
# N(α μᵢ, (α² sᵢ² + σ²) I). Constants are converted to the samples' number type, so a
# Float32 sampler stays Float32 (the library never promotes, D5f).
function mixture_score(model)
    return function (x, t, c, θ)                   # c, θ unused: unconditional, no parameters
        T = eltype(x)
        α = reshape(signal_level.(Ref(model), t), 1, :)    # t: one time per particle (D14)
        σ = reshape(noise_level.(Ref(model), t), 1, :)
        μ = [T.(collect(m)) for m in MU]
        V = [@. α^2 * T(S[i])^2 + σ^2 for i in 1:2]
        logp = [@. log(T(W[i])) - log(V[i]) - $(sum(abs2, x .- α .* μ[i]; dims = 1)) / (2 * V[i])
                for i in 1:2]
        m = max.(logp[1], logp[2])
        e = [exp.(l .- m) for l in logp]
        r = [ei ./ (e[1] .+ e[2]) for ei in e]             # component responsibilities
        return sum(r[i] .* (α .* μ[i] .- x) ./ V[i] for i in 1:2)
    end
end

model = SDE(LinearSchedule(b_min = 0.1, b_max = 20.0))
timer = VpTimer(n_steps = 100, eps = 1e-3, tf = 1.0)   # endpoints required (D58)
predictor = Predictor(mixture_score(model), ScorePrediction())
denoiser = Denoiser(model, timer, predictor, HeunIntegrator(); sample_shape = (2,))   # Float32 by default

result = generate(denoiser, nothing, nothing; n_particles = 5_000, rng = Xoshiro(0))
x = result.samples                                     # 2 × 5000 Float32 matrix

exact_mean = W[1] .* collect(MU[1]) .+ W[2] .* collect(MU[2])     # (0.75, -0.2)
sample_mean = vec(sum(x; dims = 2)) ./ size(x, 2)
println("samples: ", size(x), " ", eltype(x))
println("sample mean: ", round.(sample_mean; digits = 3), "   exact mean: ", exact_mean)
println("fraction with x₁ < 0.25: ", round(count(<(0.25), x[1, :]) / size(x, 2); digits = 3),
        "   expected ≈ 0.341 (left component 0.3, plus the overlap of the right one)")

# Sanity check, so CI notices if the example stops working.
maximum(abs, sample_mean .- exact_mean) < 0.1 ||
    error("sample mean $(sample_mean) is far from the exact mean $(exact_mean)")