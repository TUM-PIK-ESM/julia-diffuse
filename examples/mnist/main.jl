# Unconditional MNIST diffusion with jdl + Lux under Reactant.
#
#     julia --project=examples/mnist -e 'using Pkg; Pkg.develop(path = "."); Pkg.instantiate()'
#     julia --project=examples/mnist examples/mnist/main.jl
#
# Same recipe as examples/lux_training, scaled up to images:
#   - forward process:  VP-SDE with a linear β schedule
#   - target:           v-prediction (Salimans & Ho)
#   - network:          small U-Net (28 → 14 → 7 → 14 → 28) with a sinusoidal time embedding
#   - sampler:          Heun probability-flow ODE, compiled with Reactant
# Output: a 8×8 grid of generated digits in mnist_samples.pgm, plus an ASCII preview.
#
# Runs on GPU if Reactant finds one (a few minutes), otherwise on CPU (much slower; lower
# STEPS, e.g. `STEPS=2000 julia ...`, for a quick look).

using jdl
using Lux, Optimisers, Enzyme, Reactant, Random, MLDatasets

const STEPS = parse(Int, get(ENV, "STEPS", "10000"))
const BATCH = 128

# --- Data: MNIST scaled to [-1, 1], shape (28, 28, 1, N), batch dimension last ---
function load_mnist()
    x = MNIST(Float32, :train).features            # (28, 28, 60000) in [0, 1]
    return reshape(2 .* x .- 1, 28, 28, 1, :)
end

# --- Network: the model receives (x, t, c); c is `nothing` here (unconditional) ---
const TEMB = 64
const FREQS = Float32.(exp.(-log(10_000) .* (0:TEMB÷2-1) ./ (TEMB ÷ 2)))

# Sinusoidal embedding of t ∈ [0, 1] → (TEMB, N)
function time_embedding(t)
    a = FREQS .* reshape(t, 1, :) .* 1000.0f0
    return vcat(sin.(a), cos.(a))
end

# Residual block with the time embedding added as a per-channel bias.
resblock(cin, cout, edim) = @compact(
    n1 = GroupNorm(cin, 8, swish), c1 = Conv((3, 3), cin => cout; pad = 1),
    proj = Dense(edim => cout),
    n2 = GroupNorm(cout, 8, swish), c2 = Conv((3, 3), cout => cout; pad = 1),
    skip = cin == cout ? NoOpLayer() : Conv((1, 1), cin => cout)) do inp
    h, e = inp
    y = c1(n1(h)) .+ reshape(proj(e), 1, 1, :, size(h, 4))
    y = c2(n2(y))
    @return y .+ skip(h)
end

function unet(; ch = 32)
    E = 4ch
    return @compact(
        tmlp = Chain(Dense(TEMB => E, swish), Dense(E => E)),
        inc = Conv((3, 3), 1 => ch; pad = 1),
        d1 = resblock(ch, ch, E),
        down1 = Conv((4, 4), ch => 2ch; stride = 2, pad = 1),          # 28 → 14
        d2 = resblock(2ch, 2ch, E),
        down2 = Conv((4, 4), 2ch => 2ch; stride = 2, pad = 1),         # 14 → 7
        mid = resblock(2ch, 2ch, E),
        up2 = ConvTranspose((4, 4), 2ch => 2ch; stride = 2, pad = 1),  # 7 → 14
        u2 = resblock(4ch, 2ch, E),
        up1 = ConvTranspose((4, 4), 2ch => ch; stride = 2, pad = 1),   # 14 → 28
        u1 = resblock(2ch, ch, E),
        outc = Chain(GroupNorm(ch, 8, swish), Conv((3, 3), ch => 1; pad = 1))) do inp
        x, t, _ = inp
        e = tmlp(time_embedding(t))
        h1 = d1((inc(x), e))                 # 28×28×ch
        h2 = d2((down1(h1), e))              # 14×14×2ch
        h = mid((down2(h2), e))              # 7×7×2ch
        h = u2((cat(up2(h), h2; dims = 3), e))
        h = u1((cat(up1(h), h1; dims = 3), e))
        @return outc(h)
    end
end

const net = unet()

# Constant globals keep the loss type-stable for Enzyme.
const model = SDE(LinearSchedule(b_min = 0.1, b_max = 20.0))
const target_type = VPrediction()
const t_min = 1.0f-3

# Denoising loss from jdl's training building blocks.
function loss_fn(net, ps, st, (x0, noise, t))
    xt = forward_noise(model, x0, noise, t)
    target = training_target(target_type, model, x0, noise, t)
    out, st = net((xt, t, nothing), ps, st)
    return sum(abs2, out .- target) / length(target), st, (;)
end

host(x::Reactant.ConcreteRNumber) = Reactant.to_number(x)
host(x) = x

function train(rng, data; steps = STEPS, batch = BATCH)
    dev = reactant_device()
    ps, st = Lux.setup(rng, net) |> dev
    println("parameters: ", Lux.parameterlength(net))
    ts = Training.TrainState(net, ps, st, Adam(3.0f-4))
    N = size(data, 4)
    running = 0.0f0
    for step in 1:steps
        x0 = data[:, :, :, rand(rng, 1:N, batch)]
        noise = randn(rng, Float32, size(x0))
        t = t_min .+ (1 - t_min) .* rand(rng, Float32, batch)
        _, loss, _, ts = Training.single_train_step!(AutoEnzyme(), loss_fn,
                                                     (x0, noise, t) |> dev, ts)
        running += host(loss)
        if step % 500 == 0
            println("step $step: mean loss = ", round(running / 500; digits = 4))
            running = 0.0f0
        end
    end
    return ts
end

# --- Output helpers: PGM image grid and ASCII preview ---
to_u8(v) = round(UInt8, clamp((v + 1) / 2, 0, 1) * 255)

function save_grid(path, x; cols = 8, pad = 2)
    n = size(x, 4)
    rows = cld(n, cols)
    H, W = rows * (28 + pad) + pad, cols * (28 + pad) + pad
    img = zeros(UInt8, H, W)
    for k in 1:n
        r, c = divrem(k - 1, cols)
        y0, x0 = pad + r * (28 + pad), pad + c * (28 + pad)
        # MNIST arrays are (width, height): transpose so digits are upright.
        img[y0+1:y0+28, x0+1:x0+28] .= to_u8.(permutedims(x[:, :, 1, k]))
    end
    open(path, "w") do io
        write(io, "P5\n$W $H\n255\n")
        write(io, permutedims(img))      # row-major bytes
    end
end

function ascii_preview(x; k = 4)
    shades = " .:-=+*#%@"
    for row in 1:2:28
        line = join(join(shades[1 + floor(Int, clamp((x[col, row, 1, i] + 1) / 2, 0, 0.999) *
                                       length(shades))] for col in 1:28) * "   " for i in 1:k)
        println(line)
    end
end

# --- Run ---
data = load_mnist()
ts = train(Xoshiro(0), data)

ps, st = ts.parameters, ts.states
predictor = Predictor(LuxNetwork(net, st), target_type)
timer = VpTimer(n_steps = 50, eps = t_min, tf = 1.0)
denoiser = Denoiser(model, timer, predictor, HeunIntegrator(); sample_shape = (28, 28, 1))

const n = 64
rng = Reactant.ReactantRNG(Reactant.to_rarray(UInt64[1, 0]))
sample(ps, rng) = generate(denoiser, nothing, ps; n_particles = n, rng).samples
compiled_sample = Reactant.@compile sample(ps, rng)
x = Array(compiled_sample(ps, rng))

save_grid("mnist_samples.pgm", x)
println("\nwrote mnist_samples.pgm ($(n) samples). Preview:\n")
ascii_preview(x)