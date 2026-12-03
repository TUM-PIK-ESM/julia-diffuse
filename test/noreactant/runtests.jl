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
    
    @testset "models work without Reactant" begin
        model = SDE(LinearSchedule(b_min = 0.1, b_max = 20.0))
        @test noise_level(model, 0.5f0) isa Float32
    end

    @test forward_noise(Flow(), [1f0 1f0], [0f0 2f0], [0f0, 0.5f0]) == Float32[1 1.5]
    @testset "run_steps works without Reactant (D2, D41)" begin
        @test run_steps((s, k) -> s + k, 0f0, 4) === 10f0
        @test run_steps((s, k) -> s + k, 0f0, 4; strategy = UnrolledLoop()) === 10f0
    end

    @testset "noise sources work without Reactant" begin
        x, _ = draw(RecordedNoise([1f0, 2f0, 3f0]), GaussianDraw(), Float32, (2,))
        @test x == Float32[1, 2]
        @test run_steps((s, k) -> (draw(s, GaussianDraw(), Float32, (1,))[2]),
                        RecordedNoise([1f0, 2f0, 3f0]), 3).cursor == 4
    end
end