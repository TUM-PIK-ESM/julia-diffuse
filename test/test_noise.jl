using Random
using jdl.Testing: check_paths, for_each_precision, run_on_reactant

const DISTRIBUTIONS = (GaussianDraw(), UniformDraw())
make_reactant_rng(seed) = Reactant.ReactantRNG(Reactant.to_rarray(UInt64[seed, 0]))

# Three draws of different shapes and both distributions from one source, in order
# (6 + 4 + 4 = 14 values).
function three_draws(noise, T)
    a, noise = draw(noise, GaussianDraw(), T, (2, 3))
    b, noise = draw(noise, UniformDraw(), T, (4,))
    c, noise = draw(noise, GaussianDraw(), T, (1, 2, 2))
    return (a, b, c), noise
end

# Distinct values, exactly representable in both precisions.
recording(T, n) = T.(collect(1:n)) ./ 8

# A custom noise source without copy_state / trace_state methods.
struct NoMethodsNoise <: AbstractNoiseSource end

@testset "noise sources" begin
    @testset "RNGNoise, plain path" begin
        for_each_precision() do T
            for d in DISTRIBUTIONS, dims in ((5,), (2, 3), (2, 1, 4))
                x, _ = draw(RNGNoise(Xoshiro(1)), d, T, dims)
                @test x isa Array{T, length(dims)} && size(x) == dims
            end
            u, _ = draw(RNGNoise(Xoshiro(1)), UniformDraw(), T, (1000,))
            @test all(v -> 0 <= v < 1, u)
            ξ, _ = draw(RNGNoise(Xoshiro(1)), GaussianDraw(), T, (10_000,))
            @test abs(sum(ξ) / length(ξ)) < 0.05                       # loose sanity check
            @test abs(sum(abs2, ξ) / length(ξ) - 1) < 0.05

            noise = RNGNoise(Xoshiro(7))
            a, noise2 = draw(noise, GaussianDraw(), T, (8,))
            @test noise2 === noise                                     # same source (D16, D17)
            b, _ = draw(noise2, GaussianDraw(), T, (8,))
            @test a != b                                               # generator advanced

            x1, _ = three_draws(RNGNoise(Xoshiro(3)), T)
            x2, _ = three_draws(RNGNoise(Xoshiro(3)), T)
            @test x1 == x2                                             # same seed, same draws
        end
    end

    @testset "RNGNoise under Reactant (D16)" begin
        for_each_precision() do T
            g = rng -> three_draws(RNGNoise(rng), T)[1]
            rng = make_reactant_rng(42)
            compiled = Reactant.@compile g(rng)
            r1 = map(Array, compiled(rng))
            r2 = map(Array, compiled(rng))                             # same generator object
            @test all(map(!=, r1, r2))
            @test all(x -> eltype(x) == T, r1)
            @test map(size, r1) == ((2, 3), (4,), (1, 2, 2))
            @test all(v -> 0 <= v < 1, r1[2])
            @test map(Array, compiled(make_reactant_rng(42))) == r1    # same seed
        end
    end

    @testset "RecordedNoise replays exactly, in order" begin
        for_each_precision() do T
            r = recording(T, 20)
            (a, b, c), noise = three_draws(RecordedNoise(r), T)
            @test a == reshape(r[1:6], 2, 3)
            @test b == r[7:10]
            @test c == reshape(r[11:14], 1, 2, 2)
            @test noise.cursor == 15

            # Both paths, exact: constant cursor (static slice) and traced cursor.
            exact = zero(T)
            check_paths(r -> three_draws(RecordedNoise(r), T)[1], r; T, rtol = exact)
            check_paths((r, c) -> three_draws(RecordedNoise(r, c), T)[1], r, 1; T, rtol = exact)
            check_paths((r, c) -> three_draws(RecordedNoise(r, c), T)[1], r, 5; T, rtol = exact)
        end
    end

    @testset "running out (D68)" begin
        for_each_precision() do T
            r = recording(T, 12)                                       # three_draws needs 14
            err = try three_draws(RecordedNoise(r), T); nothing catch e; e end
            @test err isa ArgumentError
            @test occursin("exhausted", err.msg) && occursin("11 – 14", err.msg)

            # Traced cursor: draws that fit are exact, the one that runs out is NaN.
            a, b, c = run_on_reactant((r, cur) -> three_draws(RecordedNoise(r, cur), T)[1], r, 1)
            @test a == reshape(r[1:6], 2, 3) && b == r[7:10]
            @test all(isnan, c)

            # Constant cursor: the error is raised while compiling.
            @test_throws ArgumentError run_on_reactant(r -> three_draws(RecordedNoise(r), T)[1], r)
        end
    end

    @testset "draw type must match the recording (D68)" begin
        err = try draw(RecordedNoise([1.0, 2.0]), GaussianDraw(), Float32, (1,)); nothing catch e; e end
        @test err isa ArgumentError
        @test occursin("Float64", err.msg) && occursin("Float32.(values)", err.msg)
    end

    @testset "RecordedNoise is functional (D17)" begin
        noise = RecordedNoise([1.0, 2.0, 3.0])
        _, noise2 = draw(noise, GaussianDraw(), Float64, (2,))
        @test noise.cursor == 1 && noise2.cursor == 3
        @test noise2.recording === noise.recording
    end

    @testset "noise sources need copy_state and trace_state (D68)" begin
        for f in (copy_state, trace_state)
            err = try f(NoMethodsNoise()); nothing catch e; e end
            @test err isa ArgumentError
            @test occursin("jdl.$(nameof(f))(::NoMethodsNoise)", err.msg)
        end
    end

    @testset "run_steps with RecordedNoise (D61, D67): $(nameof(typeof(s)))" for s in (TracedLoop(), UnrolledLoop())
        step(st, k) = begin
            ξ, noise = draw(st.noise, GaussianDraw(), Float64, (3,))
            (x = st.x .+ k .* ξ, noise = noise)
        end
        r = collect(1.0:12.0) ./ 4
        st = (x = zeros(3), noise = RecordedNoise(r))

        expected = run_steps(step, st, 4; strategy = s)
        @test expected.x ≈ sum(k .* r[3k-2:3k] for k in 1:4)
        @test expected.noise.cursor == 13
        @test st.noise.cursor == 1                                     # input unchanged

        # Compiled, same input object twice: recording and cursor unchanged, same result.
        rst = Reactant.to_rarray(st; track_numbers = Number)
        g = st -> run_steps(step, st, 4; strategy = s)
        compiled = Reactant.@compile g(rst)
        r1 = compiled(rst)
        r2 = compiled(rst)
        @test Array(r1.x) ≈ expected.x && Array(r2.x) ≈ expected.x
        @test Array(rst.noise.recording) == r
        @test Reactant.to_number(rst.noise.cursor) == 1

        # Constant initial state, lifted under a compiled TracedLoop (D67).
        @test run_on_reactant(() -> run_steps(step, st, 4; strategy = s).x) ≈ expected.x
    end
end