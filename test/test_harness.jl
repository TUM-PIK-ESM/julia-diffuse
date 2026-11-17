using jdl.Testing: run_on_reactant

@testset "run_on_reactant" begin

    @testset "array function matches plain path" begin
        f = x -> 2 .* x .+ 1
        x = Float32[1 2 3; 4 5 6]
        r = run_on_reactant(f, x)
        @test r ≈ f(x)
        @test r isa Matrix{Float32}
    end

    @testset "scalar function matches plain path" begin
        g = t -> exp(-t)
        t = 0.3f0
        r = run_on_reactant(g, t)
        @test r ≈ g(t)
        @test r isa Float32
    end

    @testset "arguments are traced, not constants" begin
        h = (x,t) -> begin
            x isa Reactant.TracedRArray || error("array not traced")
            t isa Reactant.TracedRNumber || error("number not traced")
            x .* t
        end
        x = [1.0, 2.0]
        @test run_on_reactant(h, x, 3.0) ≈ [3.0, 6.0]
    end

    @testset "captured values stay constant" begin
        c = 4.0
        k = t -> begin
            c isa Reactant.TracedRNumber && error("captured value was traced")
            t * c
        end
        @test run_on_reactant(k, 2.0) ≈ 8.0
    end

    @testset "tuple and named-tuple results" begin
        m = x -> (x .* 2, sum(x))
        x = [1.0, 2.0, 3.0]
        a, s = run_on_reactant(m, x)
        @test a ≈ [2.0, 4.0, 6.0] && a isa Vector{Float64}
        @test s ≈ 6.0 && s isa Float64

        n = x -> (double = x .* 2, total = sum(x))
        r = run_on_reactant(n, x)
        @test r.double ≈ [2.0, 4.0, 6.0]
        @test r.total ≈ 6.0 && r.total isa Float64    
    end
end
