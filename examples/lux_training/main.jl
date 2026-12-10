# Training a conditional diffusion model with Lux under Reactant, then sampling conditioned
# on a live state, also compiled.
#
#     julia --project=examples/lux_training -e 'using Pkg; Pkg.develop(path = "."); Pkg.instantiate()'
#     julia --project=examples/lux_training examples/lux_training/main.jl
#
# Modes 1 and 2 (spec §1.1): the model is trained offline (on reanalysis in mode 1, on
# precomputed simulation output in mode 2) and sampled conditioned on a state that is only
# known at run time. The library provides no training code (D9): the loss below is written
# from the public building blocks forward_noise and training_target (D9a), which share their
# conventions with the sampler. Reactant is the main execution path: training steps and
# sampling are compiled (P1: the user owns the compile boundary).

using jdl
using Lux, Optimisers, Enzyme, Reactant, Random

# --- Toy data: context c ∈ [-1, 1] (e.g. a coarse field), x₀ | c ~ N((c, -c), 0.3² I) ---
const SPREAD = 0.3f0
function training_batch(rng, n)
    c = 2 .* rand(rng, Float32, 1, n) .- 1
    x0 = vcat(c, .-c) .+ SPREAD .* randn(rng, Float32, 2, n)
    return x0, c
end

# --- Network: the model gets the tuple (x, t, c) and decides how to combine them (D7, D75) ---
const net = Chain(WrappedFunction(((x, t, c),) -> vcat(x, reshape(t, 1, :), c)),
                  Dense(4 => 64, gelu), Dense(64 => 64, gelu), Dense(64 => 2))

# Constant globals, so the loss is type-stable (Enzyme's static analysis needs this).
const model = SDE(LinearSchedule(b_min = 0.1, b_max = 20.0))
const target_type = VPrediction()               # Salimans–Ho v-prediction (D35)
const t_min = 1.0f-3                            # training times in [t_min, 1], as the sampler's timer

# Denoising loss from the building blocks (D9a, D60). t is a vector of length n (D14).
function loss_fn(net, ps, st, (x0, c, noise, t))
    xt = forward_noise(model, x0, noise, t)
    target = training_target(target_type, model, x0, noise, t)
    out, st = net((xt, t, c), ps, st)
    return sum(abs2, out .- target) / length(target), st, (;)
end

host(x::Reactant.ConcreteRNumber) = Reactant.to_number(x)
host(x) = x

# Training under Reactant: Lux compiles the step on the first call and reuses it.
function train(rng; steps = 3_000, batch = 512)
    dev = reactant_device()
    ps, st = Lux.setup(rng, net) |> dev
    train_state = Training.TrainState(net, ps, st, Adam(1.0f-3))
    running = 0.0f0
    for step in 1:steps
        x0, c = training_batch(rng, batch)
        noise = randn(rng, Float32, size(x0))   # the user draws the noise (D16, D60)
        t = t_min .+ (1 - t_min) .* rand(rng, Float32, size(x0, 2))
        _, loss, _, train_state = Training.single_train_step!(AutoEnzyme(), loss_fn,
                                                              (x0, c, noise, t) |> dev, train_state)
        running += host(loss)
        if step % 500 == 0
            println("steps $(step - 499)–$step: mean loss = ", round(running / 500; digits = 4))
            running = 0.0f0
        end
    end
    return train_state
end

train_state = train(Xoshiro(0))

# --- Sampling conditioned on a live state, compiled ---
ps, st = train_state.parameters, train_state.states          # already on the Reactant device
predictor = Predictor(LuxNetwork(net, st), target_type)      # θ = ps at every call (P2)
timer = VpTimer(n_steps = 100, eps = t_min, tf = 1.0)
denoiser = Denoiser(model, timer, predictor, HeunIntegrator(); sample_shape = (2,))

const n = 2_000
c_live = 0.5f0                                   # e.g. the current simulation state
c = Reactant.to_rarray(fill(c_live, 1, n))       # c is batched by the user (D15)
rng = Reactant.ReactantRNG(Reactant.to_rarray(UInt64[1, 0]))   # created outside the compiled function (D16)

sample(c, ps, rng) = generate(denoiser, c, ps; n_particles = n, rng).samples
compiled_sample = Reactant.@compile sample(c, ps, rng)
x = Array(compiled_sample(c, ps, rng))

mean_x = vec(sum(x; dims = 2)) ./ n
std_x = vec(sqrt.(sum(abs2, x .- mean_x; dims = 2) ./ (n - 1)))
println("conditional mean: ", round.(mean_x; digits = 3), "   exact: ", (c_live, -c_live))
println("conditional std:  ", round.(std_x; digits = 3), "   exact: ", (SPREAD, SPREAD))

# Sanity check, so CI notices if the example stops working.
maximum(abs, mean_x .- [c_live, -c_live]) < 0.1 && maximum(abs, std_x .- SPREAD) < 0.1 ||
    error("conditional samples are off: mean $(mean_x), std $(std_x)")