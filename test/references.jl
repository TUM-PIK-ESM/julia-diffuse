# Exact references for Gaussian data x₀ ~ N(μ, s² I), noised as x = α x₀ + σ ε.
# α, σ: scalars or arrays broadcastable against x (e.g. shape (1, …, 1, n)).
# μ: scalar or array broadcastable against x. s: scalar.
# All formulas use only arithmetic on the inputs, so the number type is preserved.

gaussian_var(α, σ, s) = @. α^2 * s^2 + σ^2

gaussian_score(x, α, σ, μ, s) = @. -(x - α * μ) / gaussian_var(α, σ, s)

gaussian_x0_mean(x, α, σ, μ, s) = @. μ + (α * s^2 / gaussian_var(α, σ, s)) * (x - α * μ)

gaussian_eps_mean(x, α, σ, μ, s) = @. (σ / gaussian_var(α, σ, s)) * (x - α * μ)