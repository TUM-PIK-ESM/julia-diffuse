using jdl.Testing: check_paths, for_each_precision, run_on_reactant
using jdl: number_type
using Random: Xoshiro

# Every integrator (D63–D66), and every deterministic one also with churn (D62).
const DENOISER_INTEGRATORS = (
    EulerIntegrator(), HeunIntegrator(), DDIMIntegrator(), DPMpp2sIntegrator(), EulerMaruyamaIntegrator(),
    (I(churn = StochasticChurn(rate = 1)) for I in CHURNED)...,
)

integrator_label(i) = string(nameof(typeof(i))) *
    (hasproperty(i, :churn) && i.churn isa StochasticChurn ? " + churn" : "")

# Denoiser with the exact Gaussian score network (test_steps.jl), two-dimensional samples.
make_denoiser(integrator, model, timer, T) =
    Denoiser(model, timer, Predictor(exact_score_net(model), ScorePrediction()), integrator;
             sample_shape = (2,), number_type = T)

# n integrator steps through run_steps, without a denoiser (D18).
function bare_run(integrator, model, timer, x, recording)
    p = Predictor(exact_score_net(model), ScorePrediction())
    step = (s, k) -> integrator_step(integrator, model, timer, p, s, nothing, nothing)
    s = run_steps(step, IntegratorState(x, 1, RecordedNoise(recording)), n_steps(timer))
    return (position = s.position, step = s.step, cursor = s.noise.cursor)
end

# The same run as denoiser steps, with c, θ and y as invariants (D19, D80).
function denoiser_run(d, x, recording)
    step = (s, k, c, θ, y) -> denoiser_step(d, s, c, θ, y)
    s = run_steps(step, DenoiserState(IntegratorState(x, 1, RecordedNoise(recording))),
                  n_steps(d.timer), nothing, nothing, nothing)
    i = s.integrator_state
    return (position = i.position, step = i.step, cursor = i.noise.cursor)
end

@testset "Denoiser constructor (D78)" begin
    model, timer = Flow(), VpTimer(n_steps = 4, eps = 1e-3, tf = 0.99)
    p = Predictor(exact_score_net(model), ScorePrediction())
    make(; kw...) = Denoiser(model, timer, p, EulerIntegrator(); kw...)

    d = make(sample_shape = (2, 3))
    @test number_type(d) == Float32                                # default (D5f)
    @test d.sample_shape === (2, 3)
    @test number_type(make(sample_shape = (2,), number_type = Float64)) == Float64
    @test make(sample_shape = (Int32(2),)).sample_shape === (2,)   # stored as Int
    @test make(sample_shape = ()).sample_shape === ()              # scalar samples
    @test base_denoiser(d) === d                                   # its own base (D81)

    @test_throws UndefKeywordError make()                          # sample_shape required
    for bad in ((0, 3), (2, -1), (2.0,), [2, 3], 2)
        @test_throws ArgumentError make(sample_shape = bad)
    end
    for bad in (Int, 1.0, ComplexF64, "Float32")
        @test_throws ArgumentError make(sample_shape = (2,), number_type = bad)
    end
    @test_throws MethodError Denoiser(timer, model, p, EulerIntegrator(); sample_shape = (2,))
end

@testset "DenoiserState (D79)" begin
    is = IntegratorState([1.0 2.0], 1, RecordedNoise([0.5, 0.25]))
    s = DenoiserState(is)
    @test s.integrator_state === is && s.method_data === nothing

    c = jdl.copy_state(s)                                          # D39: copied on entry
    @test c.integrator_state.position == is.position
    @test c.integrator_state.position !== is.position
    @test c.integrator_state.noise.recording === is.noise.recording   # read-only, not copied (D61)

    m = DenoiserState(is, (w = [1.0, 2.0],))                       # method data is copied too
    cm = jdl.copy_state(m)
    @test cm.method_data.w == m.method_data.w && cm.method_data.w !== m.method_data.w

    @test_throws ArgumentError jdl.copy_state(DenoiserState(is, Some([1.0])))   # names the missing method
end

@testset "denoiser_step is one integrator step (D18, D80): $(nameof(typeof(model)))" for (model, make_timer) in TIER2_CASES
    timer = make_timer(4)
    for_each_precision() do T
        d = make_denoiser(EulerIntegrator(), model, timer, T)
        x = T[0.3 -0.7 1.1; 0.2 0.5 -0.4]
        st = DenoiserState(IntegratorState(x, 2, RecordedNoise(T[])))
        r = denoiser_step(d, st, nothing, nothing, nothing)
        expected = integrator_step(EulerIntegrator(), model, timer, d.predictor,
                                   st.integrator_state, nothing, nothing)
        @test r isa DenoiserState && r.method_data === nothing
        @test r.integrator_state.position == expected.position
        @test r.integrator_state.step == 3
        @test number_type(r.integrator_state.position) == T          # D5f
        @test st.integrator_state.position == x && st.integrator_state.step == 2   # D17
        @test denoiser_step(d, st, nothing, nothing, T[1]).integrator_state.position ==
              r.integrator_state.position                              # y is ignored (D80)
        with_data = DenoiserState(st.integrator_state, (a = 1,))
        @test denoiser_step(d, with_data, nothing, nothing, nothing).method_data === (a = 1,)
    end
end

@testset "bit for bit with the bare integrator (D18): $(integrator_label(integrator)), $(nameof(typeof(model)))" for (model, make_timer) in TIER2_CASES, integrator in DENOISER_INTEGRATORS
    n = 8
    timer = make_timer(n)
    for_each_precision() do T
        x = T[0.3 -0.7 1.1; 0.2 0.5 -0.4]
        v = T.(randn(Xoshiro(31), n * length(x)))                     # at most one draw of x's shape per step
        d = make_denoiser(integrator, model, timer, T)

        bare, den = bare_run(integrator, model, timer, x, v), denoiser_run(d, x, v)
        @test den.position == bare.position                           # plain path
        @test den.step == bare.step == n + 1
        @test den.cursor == bare.cursor

        bare_c = run_on_reactant((x, v) -> bare_run(integrator, model, timer, x, v).position, x, v)
        den_c = run_on_reactant((x, v) -> denoiser_run(d, x, v).position, x, v)
        @test den_c == bare_c                                         # Reactant path
        @test eltype(den_c) == T
    end
end