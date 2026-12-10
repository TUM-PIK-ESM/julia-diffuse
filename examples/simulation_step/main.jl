# Sampling inside a compiled simulation step (mode 2, spec §1.1).
#
#     julia --project=examples/simulation_step -e 'using Pkg; Pkg.develop(path = "."); Pkg.instantiate()'
#     julia --project=examples/simulation_step examples/simulation_step/main.jl
#
# A toy simulation advances a coarse state u on a periodic 1-D grid. Every step, a diffusion
# sampler downscales u into a fine field (4 sub-cells per cell), conditioned on the current
# state, and the fine field feeds back into the simulation. Both happen in ONE function that
# the user compiles (P1): the library never calls @compile. The compiled step is then reused
# for every time step; the generator advances with each call (D16), and parameters θ are an
# input, so new θ need no recompilation (P2).

using jdl
using Reactant, Random

# --- The "network": exact score of the fine field given the coarse state -----------------
# Data: x₀ | c ~ N(c, s² I) per cell, where c is the coarse value and s = θ (the spread).
# Noised: x = α x₀ + σ ε ~ N(α c, (α² s² + σ²) I), so the score is known exactly.
function downscaling_score(model)
    return function (x, t, c, θ)                          # the network contract f(x, t, c, θ)
        α = reshape(signal_level.(Ref(model), t), 1, :)   # one time per particle (D14)
        σ = reshape(noise_level.(Ref(model), t), 1, :)
        return @. -(x - α * c) / (α^2 * θ^2 + σ^2)       # θ: a 1-element vector, broadcast
    end
end

const model = SDE(LinearSchedule(b_min = 0.1, b_max = 20.0))
const timer = VpTimer(n_steps = 50, eps = 1e-3, tf = 1.0)
const denoiser = Denoiser(model, timer, Predictor(downscaling_score(model), ScorePrediction()),
                          HeunIntegrator(); sample_shape = (4,))          # 4 sub-cells per cell

# --- The simulation step: coarse dynamics + downscaling + feedback --------------------------
# u has shape (1, n_cells): one coarse value per cell, i.e. already batched as c (D15).
laplacian(u) = hcat(u[:, end:end], u[:, 1:end-1]) .+ hcat(u[:, 2:end], u[:, 1:1]) .- 2 .* u

function simulation_step(u, θ, rng)
    x = generate(denoiser, u, θ; n_particles = size(u, 2), rng).samples   # fine field (4, n_cells)
    fine_mean = sum(x; dims = 1) ./ size(x, 1)
    u_next = u .+ 0.1f0 .* laplacian(u) .+ 0.05f0 .* (fine_mean .- u)     # feedback
    return u_next, x
end

# --- Run: compile once, step many times ------------------------------------------------------
n_cells = 32
u0 = reshape(Float32.(sin.(range(0, 2π; length = n_cells + 1)[1:n_cells])), 1, :)
u = Reactant.to_rarray(u0)
θ = Reactant.to_rarray(Float32[0.2])
rng = Reactant.ReactantRNG(Reactant.to_rarray(UInt64[42, 0]))   # created outside the compiled function (D16)

compiled_step = Reactant.@compile simulation_step(u, θ, rng)

# Runs `steps` simulation steps; returns the final state and the deviations x − c of every
# fine field from the coarse state it was conditioned on.
function run(compiled_step, u, θ, rng; steps = 20)
    deviations = Float32[]
    for _ in 1:steps
        c = Array(u)
        u, x = compiled_step(u, θ, rng)
        append!(deviations, vec(Array(x) .- c))
    end
    return u, deviations
end

spread(d) = sqrt(sum(abs2, d .- sum(d) / length(d)) / (length(d) - 1))

u_end, dev = run(compiled_step, u, θ, rng)
println("θ = 0.2: mean deviation ", round(sum(dev) / length(dev); digits = 4),
        ", spread ", round(spread(dev); digits = 3), "   (exact: 0 and 0.2)")
println("input state unchanged: ", Array(u) == u0)                         # D39

# New parameters, same compiled program (P2): no recompilation.
θ_wide = Reactant.to_rarray(Float32[0.5])
_, dev_wide = run(compiled_step, u, θ_wide, rng)
println("θ = 0.5: spread ", round(spread(dev_wide); digits = 3), "   (exact: 0.5)")

# Sanity checks, so CI notices if the example stops working.
Array(u) == u0 || error("the input state was modified")
all(isfinite, Array(u_end)) || error("the simulation state is not finite")
abs(sum(dev) / length(dev)) < 0.05 || error("fine fields are biased: mean deviation $(sum(dev) / length(dev))")
abs(spread(dev) - 0.2) < 0.03 || error("spread $(spread(dev)) instead of 0.2")
abs(spread(dev_wide) - 0.5) < 0.05 || error("spread $(spread(dev_wide)) instead of 0.5 after changing θ")