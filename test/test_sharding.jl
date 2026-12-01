using Reactant: Sharding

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