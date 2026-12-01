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

using Test
using jdl.Testing: check_paths, for_each_precision

struct CaptureTestSet <: Test.AbstractTestSet
    description::String
    results::Vector{Any}
end

CaptureTestSet(desc; kwargs...) = CaptureTestSet(desc, Any[])
Test.record(ts::CaptureTestSet, r) = (push!(ts.results, r); r)

# Nested @testsets inherit the parent's type, so nested capture sets attach to their
# parent capture set. The outermost one attaches to nothing, keeping captured
# failures out of the real test results.
function Test.finish(ts::CaptureTestSet)
    if Test.get_testset_depth() > 0
        parent = Test.get_testset()
        parent isa CaptureTestSet && Test.record(parent, ts)
    end
    return ts
end

# Count failed tests, including those inside nested test sets.
count_fails(::Test.Fail) = 1
count_fails(ts::Test.AbstractTestSet) = sum(count_fails, ts.results; init = 0)
count_fails(_) = 0

count_errors(::Test.Error) = 1
count_errors(ts::Test.AbstractTestSet) = sum(count_errors, ts.results; init = 0)
count_errors(_) = 0

captured_failures(ts) = count_fails(ts)

@testset "check_paths" begin
    @testset "correct function passes in both precisions" begin
        for_each_precision() do T
            x = T[1, 2, 3]
            r = check_paths(x -> x ./ 2 .+ one(T), x; T)
            @test r ≈ T[1.5, 2, 2.5]
        end
    end

    @testset "Float64 literal is caught (WP2 DoD)" begin
        ts = @testset CaptureTestSet "promotes" begin
            check_paths(x -> 0.5 .* x, Float32[1,2]; T = Float32)
        end
        @test captured_failures(ts) >= 1
    end

    @testset "same function is fine in Float64" begin
        ts = @testset CaptureTestSet "no promotion" begin
            check_paths(x -> 0.5 .* x, [1.0, 2.0]; T = Float64)
        end
        @test all(r -> r isa Test.Pass, ts.results)
    end

    @testset "tuple results are checked element by element" begin
        ts = @testset CaptureTestSet "tuple" begin
            check_paths(x -> (x .* 2, sum(x) * 0.5), Float32[1, 2]; T = Float32)
        end
        @test captured_failures(ts) >= 1
    end
end

using jdl.Testing: check_gradient, finite_difference_gradient

@testset "finite_difference_gradient" begin
    x = [0.3, -1.2, 2.5]
    @test finite_difference_gradient(x -> sum(x .^ 2), x) ≈ 2 .* x rtol = 1e-8
    @test finite_difference_gradient(x -> sum(sin.(x)), x) ≈ cos.(x) rtol = 1e-8
end

@testset "check_gradient" begin
    @testset "simple function passes" begin
        x = [0.3, -1.2, 2.5]
        g = check_gradient(x -> sum(sin.(x) .* x), x)
        @test g ≈ cos.(x) .* x .+ sin.(x)
    end

    @testset "gradient through a closure (θ-style)" begin
        data = [1.0, 2.0, 3.0]
        θ = [0.5, -0.2, 0.1]
        g = check_gradient(θ -> sum(tanh.(θ .* data)), θ)
        @test g ≈ data .* (1 .- tanh.(θ .* data) .^ 2)
    end

    @testset "rejects Float32" begin
        @test_throws ErrorException check_gradient(x -> sum(x), Float32[1, 2])
    end
end