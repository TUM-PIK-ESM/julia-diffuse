using jdl.Testing: check_paths, for_each_precision, run_on_reactant, finite_difference_gradient,
                   recorded_noise_for
using jdl: number_type
using Random: Xoshiro

# Euler–Maruyama draws in every step, so the noise source is exercised throughout (D66).
const GEN_MODEL = SDE(LinearSchedule(b_min = 0.1, b_max = 20.0))
const GEN_TIMER = VpTimer(n_steps = 8, eps = 1e-3, tf = 1.0)
const NP = 3                                                   # n_particles

function gen_denoiser(T; integrator = EulerMaruyamaIntegrator())
    score = exact_score_net(GEN_MODEL)
    p = Predictor((x, t, c, θ) -> θ .* score(x, t, c, θ), ScorePrediction())   # depends on θ
    return Denoiser(GEN_MODEL, GEN_TIMER, p, integrator; sample_shape = (2,), number_type = T)
end
gen_recording(d, T; seed = 41) = recorded_noise_for(d, nothing, T[1]; n_particles = NP, rng = Xoshiro(seed))

# The same run written out by hand (D72 + run_steps of denoiser steps, D18).
function manual_generate(d, θ, v)
    T = number_type(d)
    ξ, noise = draw(RecordedNoise(v), GaussianDraw(), T, (d.sample_shape..., NP))
    x = noise_level(d.model, noise_end(d.timer, T)) .* ξ
    step = (s, k, c, θ, y) -> denoiser_step(d, s, c, θ, y)
    s0 = DenoiserState(IntegratorState(x, 1, noise))
    return run_steps(step, s0, n_steps(d.timer), nothing, θ, nothing).integrator_state.position
end

@testset "generate: return structure and number type (D21, D69, D73)" begin
    for_each_precision() do T
        d, θ = gen_denoiser(T), T[1]
        r = generate(d, nothing, θ; n_particles = NP, rng = Xoshiro(1))
        @test keys(r) == (:samples, :state)                    # NoHistory: no history field
        @test size(r.samples) == (2, NP) && eltype(r.samples) == T
        @test r.state isa DenoiserState && r.state.integrator_state.step == n_steps(GEN_TIMER) + 1

        h = generate(d, nothing, θ; n_particles = NP, rng = Xoshiro(1), history = RecordHistory())
        @test keys(h) == (:samples, :state, :history)
        @test size(h.history) == (2, NP, n_steps(GEN_TIMER) + 1) && eltype(h.history) == T
        @test h.history[:, :, end] == h.samples
        @test h.samples == r.samples                           # history does not change the run
    end
end

@testset "generate equals the manual run, bit for bit (D18)" begin
    for_each_precision() do T
        d, θ = gen_denoiser(T), T[1]
        v = gen_recording(d, T).recording
        g = (θ, v) -> generate(d, nothing, θ; n_particles = NP, noise = RecordedNoise(v)).samples
        @test g(θ, v) == manual_generate(d, θ, v)               # plain path
        @test run_on_reactant(g, θ, v) == run_on_reactant((θ, v) -> manual_generate(d, θ, v), θ, v)
    end
end

@testset "initial position: σ(τ₁) times the first draw (D72)" begin
    for_each_precision() do T
        d, θ = gen_denoiser(T), T[1]
        v = gen_recording(d, T).recording
        expected = noise_level(GEN_MODEL, noise_end(GEN_TIMER, T)) .* reshape(v[1:2NP], 2, NP)
        first_entry = (θ, v) -> generate(d, nothing, θ; n_particles = NP, noise = RecordedNoise(v),
                                         history = RecordHistory()).history[:, :, 1]
        @test first_entry(θ, v) == expected
        @test run_on_reactant(first_entry, θ, v) ≈ expected
    end
end

@testset "history entries and loop strategies (D2a, D73)" begin
    for_each_precision() do T
        d, θ = gen_denoiser(T), T[1]
        v = gen_recording(d, T).recording
        run = (θ, v, strategy) -> generate(d, nothing, θ; n_particles = NP, noise = RecordedNoise(v),
                                           history = RecordHistory(), strategy)
        traced = run(θ, v, TracedLoop())
        @test run(θ, v, UnrolledLoop()).history == traced.history          # plain: strategies agree

        # Entry k + 1 is the position after k steps (here k = 3), from the hand-written run.
        T3 = VpTimer(n_steps = 8, eps = 1e-3, tf = 1.0)
        ξ, noise = draw(RecordedNoise(v), GaussianDraw(), T, (2, NP))
        x = noise_level(GEN_MODEL, noise_end(T3, T)) .* ξ
        step = (s, k, c, θ, y) -> denoiser_step(d, s, c, θ, y)
        after3 = run_steps(step, DenoiserState(IntegratorState(x, 1, noise)), 3, nothing, θ, nothing)
        @test traced.history[:, :, 4] == after3.integrator_state.position

        for strategy in (TracedLoop(), UnrolledLoop())                    # both paths, history included
            check_paths((θ, v) -> (s = run(θ, v, strategy); (s.samples, s.history)), θ, v; T)
        end
    end
end

@testset "random numbers (D16, D76, D83)" begin
    for_each_precision() do T
        d, θ = gen_denoiser(T), T[1]
        f = rng -> generate(d, nothing, θ; n_particles = NP, rng).samples

        # Plain path
        rng = Xoshiro(3)
        @test f(rng) != f(rng)                                 # same generator object: fresh draws
        @test f(Xoshiro(3)) == f(Xoshiro(3))                   # same seed: identical
        @test generate(d, nothing, θ; n_particles = NP, noise = RNGNoise(Xoshiro(3))).samples ==
              f(Xoshiro(3))                                    # rng = r ≡ noise = RNGNoise(r) (D83)

        # Reactant path: a ReactantRNG created outside the compiled function (D16)
        θr = Reactant.to_rarray(θ)
        g = (rng, θ) -> generate(d, nothing, θ; n_particles = NP, rng).samples
        make_rng() = Reactant.ReactantRNG(Reactant.to_rarray(UInt64[1, 0]))
        r1 = make_rng()
        compiled = Reactant.@compile g(r1, θr)
        a, b = Array(compiled(r1, θr)), Array(compiled(r1, θr))
        @test a != b                                           # compiled twice, same generator: different
        @test Array(compiled(make_rng(), θr)) == Array(compiled(make_rng(), θr))   # same seed: identical
        @test eltype(a) == T

        # Recorded noise: plain and Reactant agree (D61)
        v = gen_recording(d, T).recording
        check_paths((θ, v) -> generate(d, nothing, θ; n_particles = NP, noise = RecordedNoise(v)).samples,
                    θ, v; T)
    end
end

@testset "inputs unchanged, repeated calls (D39)" begin
    for_each_precision() do T
        d, θ = gen_denoiser(T), T[1]
        c = zeros(T, 1, NP)                                    # the network ignores c; predict checks it
        v = gen_recording(d, T).recording
        θ0, c0, v0 = copy(θ), copy(c), copy(v)
        f = (θ, c, v) -> generate(d, c, θ; n_particles = NP, noise = RecordedNoise(v)).samples

        a, b = f(θ, c, v), f(θ, c, v)                          # plain path
        @test a == b && θ == θ0 && c == c0 && v == v0

        θr, cr, vr = Reactant.to_rarray(θ), Reactant.to_rarray(c), Reactant.to_rarray(v)
        compiled = Reactant.@compile f(θr, cr, vr)
        ra, rb = Array(compiled(θr, cr, vr)), Array(compiled(θr, cr, vr))
        @test ra == rb
        @test Array(θr) == θ0 && Array(cr) == c0 && Array(vr) == v0
    end
end

@testset "errors (D15, D16, D24, D68, D74, D83)" begin
    d, θ = gen_denoiser(Float32), Float32[1]
    @test_throws ArgumentError generate(d, nothing, θ; n_particles = NP)                     # neither
    @test_throws ArgumentError generate(d, nothing, θ; n_particles = NP, rng = Xoshiro(1),
                                        noise = RNGNoise(Xoshiro(1)))                         # both
    @test_throws ArgumentError generate(d, nothing, θ; n_particles = NP, rng = 3)            # wrong type
    @test_throws ArgumentError generate(d, nothing, θ; n_particles = NP, noise = [1.0f0])   # wrong type
    @test_throws ArgumentError generate(d, nothing, θ; n_particles = 0, rng = Xoshiro(1))
    @test_throws UndefKeywordError generate(d, nothing, θ; rng = Xoshiro(1))                # n_particles required

    @test_throws DimensionMismatch generate(d, zeros(Float32, 1, NP + 1), θ; n_particles = NP, rng = Xoshiro(1))
    @test_throws ArgumentError generate(d, zeros(Float64, 1, NP), θ; n_particles = NP, rng = Xoshiro(1))

    # Exhausted recording: the exact size works; one value shorter is an error on the plain
    # path and NaN under Reactant (D68, D76).
    v = gen_recording(d, Float32).recording
    f = (θ, v) -> generate(d, nothing, θ; n_particles = NP, noise = RecordedNoise(v)).samples
    @test all(isfinite, f(θ, v))
    short = v[1:end-1]
    @test_throws ArgumentError f(θ, short)
    @test any(isnan, run_on_reactant(f, θ, short))
end

@testset "R2: first-order ∇θ through generate (D70)" begin
    d = gen_denoiser(Float64)
    θ0 = [0.9]
    v = gen_recording(d, Float64).recording
    loss(θ, noise) = sum(abs2, generate(d, nothing, θ; n_particles = NP, noise).samples)
    matches_fd(g, f, a) = isapprox(g, finite_difference_gradient(f, a); rtol = 1e-5)

    f_rng = θ -> loss(θ, RNGNoise(Xoshiro(1)))                 # fresh generator per call: same noise
    @test matches_fd(Enzyme.gradient(Reverse, Const(f_rng), θ0)[1], f_rng, θ0)

    f_rec = θ -> loss(θ, RecordedNoise(v))
    @test matches_fd(Enzyme.gradient(set_runtime_activity(Reverse), Const(f_rec), θ0)[1], f_rec, θ0)
    @test_broken (Enzyme.gradient(Reverse, Const(f_rec), θ0); true)   # D70 sentinel

    gradient_of = a -> Enzyme.gradient(Reverse, Const(f_rec), a)
    g = Reactant.@jit gradient_of(Reactant.to_rarray(θ0))
    @test matches_fd(Array(g[1]), f_rec, θ0)
end

@testset "traceable inside a user-compiled simulation step (P1)" begin
    for_each_precision() do T
        d, θ = gen_denoiser(T), T[1]
        # Toy simulation: the state u conditions the sampler (c = u) and is nudged by the samples.
        sim_step = (u, θ, rng) -> u .+ sum(generate(d, u, θ; n_particles = NP, rng).samples; dims = 1) ./ 10
        u = T[0.1 0.2 0.3]
        ur, θr = Reactant.to_rarray(u), Reactant.to_rarray(θ)
        rng = Reactant.ReactantRNG(Reactant.to_rarray(UInt64[7, 0]))
        compiled = Reactant.@compile sim_step(ur, θr, rng)
        u1, u2 = Array(compiled(ur, θr, rng)), Array(compiled(ur, θr, rng))
        @test all(isfinite, u1) && eltype(u1) == T && size(u1) == size(u)
        @test u1 != u2                                         # the generator advanced
        @test Array(ur) == u                                   # input unchanged
    end
end

@testset "recorded_noise_for: exact length (D68, D76)" begin
    d = gen_denoiser(Float64)
    rec = recorded_noise_for(d, nothing, [1.0]; n_particles = NP, rng = Xoshiro(2))
    @test length(rec.recording) == 2NP * (1 + n_steps(GEN_TIMER))   # initial draw + one per step
    @test eltype(rec.recording) == Float64

    @test eltype(recorded_noise_for(gen_denoiser(Float32), nothing, Float32[1]; n_particles = NP, rng = Xoshiro(2)).recording) == Float32
    
    r = generate(d, nothing, [1.0]; n_particles = NP, noise = rec)
    @test r.state.integrator_state.noise.cursor == length(rec.recording) + 1   # every value used once
    det = gen_denoiser(Float32; integrator = EulerIntegrator())
    @test length(recorded_noise_for(det, nothing, Float32[1]; n_particles = NP, rng = Xoshiro(2)).recording) == 2NP
end