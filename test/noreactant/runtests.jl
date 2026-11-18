using Test
using jdl

@testset "jdl without Reactant" begin
    @testset "Reactant extension is not loaded" begin
        @test Base.get_extension(jdl, :jdlReactantExt) === nothing
    end

    @testset "run_on_reactant raises" begin
        err = try
            jdl.Testing.run_on_reactant(x -> x, 1.0)
            nothing
        catch e
            e
        end
        @test err isa ErrorException
        @test occursin("using Reactant", sprint(showerror, err))
    end
end