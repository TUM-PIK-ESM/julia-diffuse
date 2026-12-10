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