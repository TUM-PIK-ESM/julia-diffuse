using Test
using jdl
using Reactant
using Lux

@testset "jdl" begin
    @testset "extensions load" begin
        @test Base.get_extension(jdl, :jdlReactantExt) !== nothing
        @test Base.get_extension(jdl, :jdlLuxExt) !== nothing
    end
end