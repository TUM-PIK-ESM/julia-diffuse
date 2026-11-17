using Test
using jdl
using Reactant
using Lux
using Enzyme

const GROUP = get(ENV, "JDL_TEST_GROUP", "all")

@testset "jdl" begin
    if GROUP in ("all", "plain", "reactant")
        @testset "extensions load" begin
            @test Base.get_extension(jdl, :jdlReactantExt) !== nothing
            @test Base.get_extension(jdl, :jdlLuxExt) !== nothing
            @test Base.get_extension(jdl, :jdlEnzymeExt) !== nothing
        end
    end
    if GROUP in ("all", "reactant")
        include("test_harness.jl")
    end
    if GROUP == "sharding"
        @testset "simulated devices" begin
            @test length(Reactant.devices()) >= 2
        end
    end
end