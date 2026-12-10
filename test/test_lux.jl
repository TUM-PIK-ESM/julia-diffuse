using jdl.Testing: check_paths, for_each_precision, run_on_reactant, finite_difference_gradient,
                   recorded_noise_for
using Random: Xoshiro

# Parameters in number type T (Lux initializes in Float32).
to_type(::Type{T}, x::AbstractArray{<:AbstractFloat}) where {T} = T.(x)
to_type(::Type{T}, x::NamedTuple) where {T} = map(v -> to_type(T, v), x)
to_type(::Type{T}, x) where {T} = x

# Probe model: output x .* t .+ c, so the test sees what the model received (D75).
# The Dropout layer makes test mode observable (D6).
c_part(::Nothing) = false
c_part(c::AbstractArray) = c
probe_model() = Chain(WrappedFunction(((x, t, c),) -> x .* reshape(t, 1, :) .+ c_part(c)),
                      Dropout(0.5))

# Small MLP for sampling: the model embeds t itself (D7).
lux_mlp() = Chain(WrappedFunction(((x, t, c),) -> vcat(x, reshape(t, 1, :))),
                  Dense(3 => 16, tanh), Dense(16 => 2))

const LUX_MODEL = SDE(LinearSchedule(b_min = 0.1, b_max = 20.0))
const LUX_TIMER = VpTimer(n_steps = 6, eps = 1e-3, tf = 1.0)
const NP_LUX = 4

function lux_denoiser(T)
    ps, st = Lux.setup(Xoshiro(0), lux_mlp())
    p = Predictor(LuxNetwork(lux_mlp(), st), NoisePrediction())
    d = Denoiser(LUX_MODEL, LUX_TIMER, p, DDIMIntegrator(); sample_shape = (2,), number_type = T)
    return d, to_type(T, ps)
end

@testset "LuxNetwork: the network contract (D14, D15, D75)" begin
    for_each_precision() do T
        m = probe_model()
        ps, st = Lux.setup(Xoshiro(0), m)
        net = LuxNetwork(m, st)
        p = Predictor(net, NoisePrediction())
        x = T[0.3 -0.7 1.1; 0.2 0.5 -0.4]
        c = T[1 2 3; 4 5 6]
        # predict expands the scalar t to a vector of length n_particles (D14); the model
        # receives (x, t, c) with c unchanged, or nothing (D15, D75).
        @test predict(NoisePrediction(), p, LUX_MODEL, x, T(0.5), c, ps) == x .* T(0.5) .+ c
        @test predict(NoisePrediction(), p, LUX_MODEL, x, T(0.5), nothing, ps) == x .* T(0.5)
        @test net(x, T[1, 2, 3], nothing, ps) isa AbstractArray     # output only; state discarded
        check_paths((x, c) -> predict(NoisePrediction(), p, LUX_MODEL, x, T(0.5), c, ps), x, c; T)
    end
end

@testset "LuxNetwork: test mode, state constant (D6, D75)" begin
    m = probe_model()
    ps, st = Lux.setup(Xoshiro(0), m)
    @test st.layer_2.training === Val(true)
    net = LuxNetwork(m, st)
    @test net.st.layer_2.training === Val(false)               # switched once at construction
    @test st.layer_2.training === Val(true)                    # caller's state unchanged
    x, t = [0.3 -0.7 1.1; 0.2 0.5 -0.4], [1.0, 2.0, 3.0]
    a, b = net(x, t, nothing, ps), net(x, t, nothing, ps)
    @test a == b == x .* reshape(t, 1, :)                      # dropout inactive, deterministic
    @test net.st.layer_2.training === Val(false)               # still test mode after calls
end

@testset "LuxNetwork: non-Lux model is an error (D84)" begin
    @test_throws ArgumentError LuxNetwork((x, t, c, θ) -> x, nothing)
end

@testset "generate with a Lux MLP, both paths (D43, D75)" begin
    for_each_precision() do T
        d, ps = lux_denoiser(T)
        v = recorded_noise_for(d, nothing, ps; n_particles = NP_LUX, rng = Xoshiro(3)).recording
        f = (ps, v) -> generate(d, nothing, ps; n_particles = NP_LUX, noise = RecordedNoise(v)).samples
        s = check_paths(f, ps, v; T)
        @test size(s) == (2, NP_LUX) && eltype(s) == T && all(isfinite, s)
        r = generate(d, nothing, ps; n_particles = NP_LUX, rng = Xoshiro(4))
        @test eltype(r.samples) == T && all(isfinite, r.samples)
    end
end

@testset "R2: first-order ∇ps through generate with a Lux MLP (D70, D75)" begin
    d, ps = lux_denoiser(Float64)
    v = recorded_noise_for(d, nothing, ps; n_particles = NP_LUX, rng = Xoshiro(3)).recording
    loss(ps, noise) = sum(abs2, generate(d, nothing, ps; n_particles = NP_LUX, noise).samples)
    # Compare the gradient of the last layer's weight with finite differences.
    with_weight(ps, W) = merge(ps, (layer_3 = merge(ps.layer_3, (weight = W,)),))
    W = ps.layer_3.weight

    f_rng = ps -> loss(ps, RNGNoise(Xoshiro(1)))               # plain path, natural annotations
    g = Enzyme.gradient(Reverse, Const(f_rng), ps)[1]
    @test isapprox(g.layer_3.weight, finite_difference_gradient(W -> f_rng(with_weight(ps, W)), W);
                   rtol = 1e-5)

    f_rec = ps -> loss(ps, RecordedNoise(v))                   # Reactant path, natural annotations
    gradient_of = p -> Enzyme.gradient(Reverse, Const(f_rec), p)
    gr = Reactant.@jit gradient_of(Reactant.to_rarray(ps))
    @test isapprox(Array(gr[1].layer_3.weight),
                   finite_difference_gradient(W -> f_rec(with_weight(ps, W)), W); rtol = 1e-5)
end