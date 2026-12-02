using Random
using jdl.Testing: check_paths, for_each_precision, check_gradient, run_on_reactant

# Trivial step functions with closed-form results (D18).
count_step(s, k) = s + one(s)                    # n
sum_k_step(s, k) = s + k * one(s)                # n(n+1)/2: checks k = 1, …, n (D46)
order_step(s, k) = 10 * s + k * one(s)           # digits 1 2 … n: checks the order of k
affine_step(x, k, θ, b) = θ .* x .+ b            # θ, b are invariants

affine_exact(x0, θ, b, n) = θ .^ n .* x0 .+ b .* (θ .^ n .- 1) ./ (θ .- 1)

# Stand-in for a noise source until WP1: the generator is not copied (D39).
struct GeneratorBox{R}
    rng::R
end
jdl.copy_state(b::GeneratorBox) = b
draw_step(st, k) = (prev = st.last, last = randn(st.gen.rng, Float64, 4), gen = st.gen)
draw_init(rng) = (prev = zeros(4), last = zeros(4), gen = GeneratorBox(rng))

const STRATEGIES = (TracedLoop(), UnrolledLoop())

@testset "run_steps" begin
    @testset "closed-form recurrences: $(nameof(typeof(s)))" for s in STRATEGIES
        for_each_precision() do T
            n = 5
            @test check_paths(x -> run_steps(count_step, x, n; strategy = s), zero(T); T) == n
            @test check_paths(x -> run_steps(sum_k_step, x, n; strategy = s), zero(T); T) == n * (n + 1) ÷ 2
            @test check_paths(x -> run_steps(order_step, x, n; strategy = s), zero(T); T) == 12345

            x0, θ, b = T[0.5, -1, 2], T[0.9, 1.1, -0.5], T(0.3)
            x = check_paths((x0, θ, b) -> run_steps(affine_step, x0, n, θ, b; strategy = s),
                            x0, θ, b; T)
            @test x ≈ affine_exact(x0, θ, b, n)
        end
    end

    @testset "nested state: $(nameof(typeof(s)))" for s in STRATEGIES
        step(st, k, θ) = (x = θ .* st.x, count = st.count + one(st.count))
        for_each_precision() do T
            st = (x = T[1, 2], count = zero(T))
            r = check_paths((st, θ) -> run_steps(step, st, 3, θ; strategy = s), st, T[0.5, 2]; T)
            @test r.x == T[0.125, 16] && r.count == 3
        end
    end

    @testset "strategies agree under Reactant" begin
        x0, θ = [0.5, -1.0, 2.0], [0.9, 1.1, -0.5]
        r = [run_on_reactant((x, θ) -> run_steps(affine_step, x, 7, θ, 0.3; strategy = s), x0, θ)
             for s in STRATEGIES]
        @test r[1] ≈ r[2]
    end

    @testset "argument checks" begin
        @test_throws ArgumentError run_steps(count_step, 0.0, 0)
        @test_throws ArgumentError run_steps(count_step, Ref(0.0), 1)   # no copy_state method
    end

    @testset "constant initial state under a compiled TracedLoop (D67)" begin
        x0 = [0.5, -1.0, 2.0]                                         # captured: constant
        θ = [0.9, 1.1, -0.5]
        r = run_on_reactant(θ -> run_steps(affine_step, x0, 4, θ, 0.3), θ)
        @test r ≈ affine_exact(x0, θ, 0.3, 4)
        @test x0 == [0.5, -1.0, 2.0]
    end

    @testset "compiled program: TracedLoop loops, UnrolledLoop unrolls" begin
        x0, θ = Reactant.to_rarray([1.0, 2.0]), Reactant.to_rarray([0.5, 0.25])
        hlo(s) = begin
            g = (x, θ) -> run_steps(affine_step, x, 4, θ, 0.1; strategy = s)
            string(Reactant.@code_hlo optimize = false g(x0, θ))
        end
        @test occursin("stablehlo.while", hlo(TracedLoop()))
        @test !occursin("stablehlo.while", hlo(UnrolledLoop()))
    end

    @testset "invariants are not loop-carried (D19)" begin
        # θ has a shape no carried value has: (5,) vs the state's (5, 4).
        x0, θ = Reactant.to_rarray(ones(5, 4)), Reactant.to_rarray(fill(0.5, 5))
        # Optimized program, as in Milestone 0 (unoptimized, captured values are carried
        # through the loop and removed later); 50 steps so the loop is not unrolled.
        g = (x, θ) -> run_steps(affine_step, x, 50, θ, 0.1)
        hlo = string(Reactant.@code_hlo g(x0, θ))
        while_line = only(filter(l -> occursin("stablehlo.while", l), split(hlo, '\n')))
        @test !occursin("tensor<5xf64>", while_line)

        # P2: a new θ runs on the same compiled program and gives the new result.
        compiled = Reactant.@compile g(x0, θ)
        θ2 = fill(0.25, 5)
        @test Array(compiled(x0, Reactant.to_rarray(θ2))) ≈ affine_exact(ones(5, 4), θ2, 0.1, 50)
    end

    @testset "inputs unchanged, repeated calls (D39): $(nameof(typeof(s)))" for s in STRATEGIES
        step(st, k, θ) = (x = θ .* st.x .+ 1, count = st.count + 1)
        θ = [0.5, 0.5, 0.5]
        st = (x = [1.0, 2.0, 3.0], count = 0.0)

        expected = run_steps(step, st, 3, θ; strategy = s)
        @test st.x == [1.0, 2.0, 3.0] && st.count == 0.0               # plain path

        rst = Reactant.to_rarray(st; track_numbers = Number)
        rθ = Reactant.to_rarray(θ)
        g = (st, θ) -> run_steps(step, st, 3, θ; strategy = s)
        compiled = Reactant.@compile g(rst, rθ)
        r1 = compiled(rst, rθ)
        r2 = compiled(rst, rθ)                                         # same input object again
        @test Array(rst.x) == [1.0, 2.0, 3.0]
        @test Reactant.to_number(rst.count) == 0.0
        @test Array(r1.x) ≈ expected.x && Array(r2.x) ≈ expected.x
        @test Reactant.to_number(r2.count) == 3.0
    end

    @testset "first-order ∇θ, initial state Const (D41): $(nameof(typeof(s)))" for s in STRATEGIES
        x0 = [0.5, -1.0, 2.0]                                         # captured: Const
        check_gradient(θ -> sum(run_steps(affine_step, x0, 4, θ, 0.3; strategy = s)),
                       [0.9, 1.1, -0.5])
    end

    @testset "generator in the state advances (D16)" begin
        @testset "plain path" begin
            r = run_steps(draw_step, draw_init(Xoshiro(1)), 3)
            @test r.prev != r.last                                     # fresh draw per step
        end

        @testset "Reactant: per iteration and across calls" begin
            make_rng() = Reactant.ReactantRNG(Reactant.to_rarray(UInt64[42, 0]))   # ⚠ see below
            g = st -> run_steps(draw_step, st, 3)

            st = Reactant.to_rarray(draw_init(make_rng()))
            compiled = Reactant.@compile g(st)
            r1 = compiled(st)
            r2 = compiled(st)                                          # same generator object
            @test Array(r1.prev) != Array(r1.last)                     # per iteration
            @test Array(r1.last) != Array(r2.last)                     # across calls

            st_same = Reactant.to_rarray(draw_init(make_rng()))        # same seed
            @test Array(compiled(st_same).last) == Array(r1.last)
        end
    end
end