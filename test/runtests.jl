using Test
using jdl
using Reactant
using Lux
using Enzyme

const GROUP = get(ENV, "JDL_TEST_GROUP", "all")

@testset "jdl" begin
    if GROUP == "all"
        @testset "extensions load" begin
            @test Base.get_extension(jdl, :jdlReactantExt) !== nothing
            @test Base.get_extension(jdl, :jdlLuxExt) !== nothing
            @test Base.get_extension(jdl, :jdlEnzymeExt) !== nothing
        end
        include("references.jl")
        include("test_references.jl")
        include("test_harness.jl")
        include("test_models.jl")
        include("test_conformance.jl")
        include("test_timers.jl")
        include("test_predictions.jl")
        include("test_training.jl")
        include("test_loops.jl")
        include("test_noise.jl")
        include("test_integrators.jl")
        include("test_steps.jl")
        include("test_trajectories.jl")
        include("test_denoisers.jl")
        include("test_generate.jl")
        include("test_lux.jl")
        include("test_tier4.jl")
    end

    if GROUP == "sharding"
        @testset "simulated devices" begin
            @test length(Reactant.devices()) >= 2
        end
        include("test_sharding.jl")
    end
end