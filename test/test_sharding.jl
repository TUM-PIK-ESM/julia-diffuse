using Reactant: Sharding
using Random: Xoshiro

@testset "forward_noise on sharded arrays (D8)" begin
    devices = Reactant.devices()
    @test length(devices) >= 4
    mesh = Sharding.Mesh(reshape(devices[1:4], 4), (:batch,))

    n = 8                                               # divisible by the 4 devices
    x0 = reshape(collect(1.0:3n), 3, n) ./ 10
    noise = reshape(collect(3n:-1.0:1.0), 3, n) ./ 10
    t = collect(range(0.1, 0.9; length = n))
    model = SDE(LinearSchedule(b_min = 0.1, b_max = 20.0))

    # Split the sample dimension (the last one, D13) across the devices.
    batch_last = Sharding.NamedSharding(mesh, (nothing, :batch))
    x0_s = Reactant.to_rarray(x0; sharding = batch_last)
    noise_s = Reactant.to_rarray(noise; sharding = batch_last)
    t_s = Reactant.to_rarray(t; sharding = Sharding.NamedSharding(mesh, (:batch,)))

    f = (a, b, t) -> forward_noise(model, a, b, t)
    compiled = Reactant.@compile f(x0_s, noise_s, t_s)
    @test Array(compiled(x0_s, noise_s, t_s)) ≈ forward_noise(model, x0, noise, t)
end

@testset "integrator trajectory on sharded arrays (D8)" begin
    devices = Reactant.devices()
    @test length(devices) >= 4
    mesh = Sharding.Mesh(reshape(devices[1:4], 4), (:batch,))
    batch_last = Sharding.NamedSharding(mesh, (nothing, :batch))
    replicated = Sharding.NamedSharding(mesh, (nothing,))

    n = 8                                               # divisible by the 4 devices
    x = reshape(collect(1.0:3n), 3, n) ./ 10 .- 1
    model = SDE(LinearSchedule(b_min = 0.1, b_max = 20.0))
    timer = VpTimer(n_steps = 4, eps = 0.05, tf = 1.0)
    predictor = Predictor(jdl.Testing.gaussian_score_network(model), ScorePrediction())

    for integrator in (EulerMaruyamaIntegrator(), HeunIntegrator(churn = StochasticChurn(rate = 1)))
        @testset "$(nameof(typeof(integrator)))" begin
            step = (s, k) -> integrator_step(integrator, model, timer, predictor, s, nothing, nothing)
            rec = jdl.Testing.recorded_noise_for(step, IntegratorState(copy(x), 1, RNGNoise(Xoshiro(0))),
                                                 n_steps(timer); rng = Xoshiro(1)).recording
            trajectory = (x, rec) ->
                run_steps(step, IntegratorState(x, 1, RecordedNoise(rec)), n_steps(timer)).position

            # Split the sample dimension (the last one, D13) across the devices; the flat
            # recording has no sample dimension and is replicated.
            x_s = Reactant.to_rarray(x; sharding = batch_last)
            rec_s = Reactant.to_rarray(rec; sharding = replicated)
            compiled = Reactant.@compile trajectory(x_s, rec_s)
            @test Array(compiled(x_s, rec_s)) ≈ trajectory(x, rec)
        end
    end
end

@testset "generate on sharded arrays (D8, D13)" begin
    devices = Reactant.devices()
    @test length(devices) >= 4
    mesh = Sharding.Mesh(reshape(devices[1:4], 4), (:batch,))
    batch_last = Sharding.NamedSharding(mesh, (nothing, :batch))
    replicated = Sharding.NamedSharding(mesh, (nothing,))

    n = 8                                               # divisible by the 4 devices
    model = SDE(LinearSchedule(b_min = 0.1, b_max = 20.0))
    timer = VpTimer(n_steps = 4, eps = 0.05, tf = 1.0)
    # Conditional network: exact score of x₀ | c ~ N(c, θ² I), so c actually reaches the network.
    net = function (x, t, c, θ)
        α = reshape(signal_level.(Ref(model), t), 1, :)
        σ = reshape(noise_level.(Ref(model), t), 1, :)
        return @. -(x - α * c) / (α^2 * θ^2 + σ^2)
    end
    c = reshape(collect(range(-1.0, 1.0; length = n)), 1, n)
    θ = [0.3]

    for integrator in (EulerMaruyamaIntegrator(), HeunIntegrator())
        @testset "$(nameof(typeof(integrator)))" begin
            d = Denoiser(model, timer, Predictor(net, ScorePrediction()), integrator;
                         sample_shape = (2,), number_type = Float64)

            # Recorded noise: sharded and unsharded runs must agree, samples and history.
            rec = jdl.Testing.recorded_noise_for(d, c, θ; n_particles = n, rng = Xoshiro(1)).recording
            run = function (c, θ, rec)
                r = generate(d, c, θ; n_particles = n, noise = RecordedNoise(rec), history = RecordHistory())
                return r.samples, r.history
            end
            c_s = Reactant.to_rarray(c; sharding = batch_last)     # particle dimension split (D13)
            θ_s = Reactant.to_rarray(θ; sharding = replicated)
            rec_s = Reactant.to_rarray(rec; sharding = replicated)
            compiled = Reactant.@compile run(c_s, θ_s, rec_s)
            samples, history = compiled(c_s, θ_s, rec_s)
            samples_ref, history_ref = run(c, θ, rec)
            @test Array(samples) ≈ samples_ref
            @test Array(history) ≈ history_ref

            # A generator on the mesh: compiles, runs, finite.
            rng = Reactant.ReactantRNG(Reactant.to_rarray(UInt64[3, 0]; sharding = replicated))
            g = (c, θ, rng) -> generate(d, c, θ; n_particles = n, rng).samples
            compiled_g = Reactant.@compile g(c_s, θ_s, rng)
            out = Array(compiled_g(c_s, θ_s, rng))
            @test size(out) == (2, n) && all(isfinite, out)
        end
    end
end