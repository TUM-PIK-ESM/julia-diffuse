module Testing

using Test
using ..jdl: beta, beta_integral, signal_level, noise_level, sde_coefficients,
             n_steps, grid_time, noise_end, data_end, drift_coefficient, diffusion_coefficient,
             to_x0_noise, from_x0_noise, number_type,
             AbstractNoiseSource, GaussianDraw, UniformDraw, draw, copy_state, trace_state,
             run_steps,
             IntegratorState, RNGNoise, RecordedNoise, AbstractDrawDistribution,
             levels, integrator_step, AbstractIntegrator, Predictor, ScorePrediction, SDE, LinearSchedule, VpTimer,
             AbstractDenoiser, Denoiser, DenoiserState, denoiser_step, base_denoiser, EulerIntegrator,
             generate

import ..jdl                     # to add methods to jdl's interface functions (CountingNoise)
using Random: AbstractRNG, Xoshiro, default_rng

function require_extension(name::Symbol, pkgs::String)
    ext = Base.get_extension(parentmodule(@__MODULE__), name)
    ext === nothing && error("This check needs $pkgs. Load it with `using $pkgs`.")
    return ext
end

"""
    run_on_reactant(f, args...)

Compile `f(args...)` with Reactant, run it, and return the result as plain
Julia values. All array and number arguments are traced (not compile-time
constants). Requires `using Reactant`.
"""
function run_on_reactant(f::F, args::Vararg{Any,N}) where {F,N}
    return require_extension(:jdlReactantExt, "Reactant").run_on_reactant(f, args...)
end

"""
    for_each_precision(f)

Run `f(T)` once for `T = Float32` and once for `T = Float64`, each in its own
`@testset`. Write the test body as a function of the number type `T`.
"""
function for_each_precision(f::F) where {F}
    for T in (Float32, Float64)
        @testset "$T" begin
            f(T)
        end
    end
    return nothing
end

"""
    check_paths(f, args...; T, rtol = sqrt(eps(T)), atol = zero(T))

Run `f(args...)` on plain Julia and compiled under Reactant (all `args` traced,
see [`run_on_reactant`](@ref)). Test that both results agree within `rtol`/`atol`
and that every floating-point value in both has type `T` (no silent promotion,
D5f). Returns the plain result. Requires `using Reactant`.
"""
function check_paths(f::F, args::Vararg{Any, N}; T::Type{<:AbstractFloat}, rtol = sqrt(eps(T)), atol = zero(T)) where {F, N}
    plain = f(args...)
    compiled = run_on_reactant(f, args...)
    @test all(==(T), float_types(plain))
    @test all(==(T), float_types(compiled))
    agree = approx_nested(plain, compiled; rtol, atol)
    agree || @error "check_paths: plain and compiled results differ" args plain compiled
    @test agree
    return plain
end

float_types(x::AbstractFloat) = (typeof(x),)
float_types(::AbstractArray{T}) where {T<:AbstractFloat} = (T,)
float_types(x::Union{Tuple, NamedTuple}) = foldl((acc, y) -> (acc..., float_types(y)...), values(x); init = ())
float_types(x) = ()

approx_nested(a, b; kw...) = isapprox(a, b; kw...)
approx_nested(a::Tuple, b::Tuple; kw...) = length(a) == length(b) && all(approx_nested(x,y; kw...) for (x,y) in zip(a, b))
approx_nested(a::NamedTuple, b::NamedTuple; kw...) = keys(a) == keys(b) && approx_nested(values(a), values(b); kw...)


function finite_difference_gradient(f::F, x::AbstractArray{Float64}) where {F}
    g = similar(x)
    xp = copy(x)
    
    for i in eachindex(x)
        h = 1e-6 * max(1.0, abs(x[i]))
        xp[i] = x[i] + h; fp = f(xp)
        xp[i] = x[i] - h; fm = f(xp)
        xp[i] = x[i]
        g[i] = (fp - fm) / 2h
    end
    return g
end

"""
    check_gradient(f, x; rtol = 1e-6, atol = 0.0)

Test the gradient of the scalar function `f` at `x` (a `Float64` array) computed
with Enzyme on the plain path and compiled under Reactant, against central finite
differences. Returns the plain-path gradient. Requires `using Reactant, Enzyme`.

For array-valued functions, check `x -> sum(w .* g(x))` with a fixed random `w`.
To differentiate with respect to one argument, capture the others in a closure.
"""
function check_gradient(f::F, x::AbstractArray; rtol = 1e-6, atol = 0.0) where {F}
    eltype(x) == Float64 || error("check_gradient needs a Float64 array (finite differences run in Float64); got $(eltype(x)).")

    reference = finite_difference_gradient(f, x)
    plain = require_extension(:jdlEnzymeExt, "Enzyme").enzyme_gradient(f, x)
    compiled = require_extension(:jdlReactantEnzymeExt, "Reactant, Enzyme").reactant_enzyme_gradient(f, x)
    @test isapprox(plain, reference; rtol, atol)
    @test isapprox(compiled, reference; rtol, atol)
    return plain
end

# Composite Simpson rule on [0, t] (independent check of integrals, D5a).
function simpson(f, t; n = 2000)
    h = t / n
    s = f(0.0) + f(t)
    for i in 1:n-1
        s += (isodd(i) ? 4 : 2) * f(i * h)
    end
    return s * h / 3
end
# Interior evaluation points of a time range: endpoints excluded on purpose.
interior_points((t0, t1)) = [t0 + q * (t1 - t0) for q in (0.1, 0.3, 0.5, 0.7, 0.9)]

"""
    test_schedule_interface(schedule; t_range = (0.0, 1.0), rtol = 1e-6)

Conformance test for a custom [`AbstractSchedule`](@ref jdl.AbstractSchedule) (D53),
evaluated at interior points of `t_range`: traceability and number type on both paths
in both precisions, ``\\beta \\ge 0``, `beta_integral` against numerical quadrature of
`beta`, and first-order gradients. Requires `using Reactant, Enzyme`.
"""
function test_schedule_interface(schedule; t_range = (0.0, 1.0), rtol = 1e-6)
    ts = interior_points(Float64.(t_range))
    @testset "schedule interface: $(nameof(typeof(schedule)))" begin
        @testset "both paths, both precisions" begin
            for_each_precision() do T
                for t in T.(ts)
                    check_paths(t -> beta(schedule, t), t; T)
                    check_paths(t -> beta_integral(schedule, t), t; T)
                end
            end
        end
        @testset "β ≥ 0" begin
            @test all(t -> beta(schedule, t) >= 0, ts)
        end
        @testset "integral matches quadrature of β" begin
            for t in ts
                @test beta_integral(schedule, t) ≈ simpson(τ -> beta(schedule, τ), t) rtol = rtol
            end
        end
        @testset "first-order gradients" begin
            x = collect(ts)
            check_gradient(x -> sum(beta.(Ref(schedule), x)), x)
            check_gradient(x -> sum(beta_integral.(Ref(schedule), x)), x)
        end
    end
    return nothing
end

"""
    test_diffusion_model_interface(model; t_range = (0.0, 1.0), rtol = 1e-6)

Conformance test for a custom [`AbstractDiffusionModel`](@ref jdl.AbstractDiffusionModel)
(D52), evaluated at interior points of `t_range`: traceability and number type on both
paths in both precisions; consistency of `sde_coefficients` with `signal_level` and
`noise_level`, ``f = \\dot\\alpha / \\alpha`` and ``g^2 = \\mathrm{d}(\\sigma^2)/\\mathrm{d}t - 2 f \\sigma^2``,
against finite differences; and first-order gradients. Requires `using Reactant, Enzyme`.
"""
function test_diffusion_model_interface(model; t_range = (0.0, 1.0), rtol = 1e-6)
    ts = interior_points(Float64.(t_range))
    @testset "diffusion model interface: $(nameof(typeof(model)))" begin
        @testset "both paths, both precisions" begin
            for_each_precision() do T
                for t in T.(ts)
                    check_paths(t -> signal_level(model, t), t; T)
                    check_paths(t -> noise_level(model, t), t; T)
                    check_paths(t -> sde_coefficients(model, t), t; T)
                end
            end
        end
        @testset "f and g agree with α and σ" begin
            for t in ts
                h = 1e-6 * max(1.0, abs(t))
                α, σ = signal_level(model, t), noise_level(model, t)
                dα = (signal_level(model, t + h) - signal_level(model, t - h)) / 2h
                dσ² = (noise_level(model, t + h)^2 - noise_level(model, t - h)^2) / 2h
                f, g = sde_coefficients(model, t)
                @test f ≈ dα / α rtol = rtol atol = 1e-8
                @test g^2 ≈ dσ² - 2f * σ^2 rtol = rtol atol = 1e-8
            end
        end
        @testset "first-order gradients" begin
            x = collect(ts)
            check_gradient(x -> sum(signal_level.(Ref(model), x)), x)
            check_gradient(x -> sum(noise_level.(Ref(model), x)), x)
            check_gradient(x -> sum(drift_coefficient.(Ref(model), x)), x)
            check_gradient(x -> sum(diffusion_coefficient.(Ref(model), x)), x)
        end
    end
    return nothing
end


"""
    test_timer_interface(timer)

Conformance test for a custom [`AbstractTimer`](@ref jdl.AbstractTimer) (D54):
`n_steps` is a positive `Int`; `grid_time` agrees on both paths in both precisions with
a traced step index; the grid is strictly decreasing over ``k = 1, \\dots, n + 1``;
`noise_end` and `data_end` agree with the grid. Timers take integer steps, so there is
no gradient check. Requires `using Reactant`.
"""
function test_timer_interface(timer)
    n = n_steps(timer)
    ks = unique([1, 2, (n + 1) ÷ 2 + 1, n, n + 1])
    @testset "timer interface: $(nameof(typeof(timer)))" begin
        @testset "n_steps is a positive Int" begin
            @test n isa Int && n >= 1
        end
        @testset "both paths, both precisions, traced k" begin
            for_each_precision() do T
                for k in ks
                    check_paths(k -> grid_time(timer, k, T), k; T)
                end
            end
        end
        @testset "strictly decreasing grid" begin
            for T in (Float32, Float64)
                τ = [grid_time(timer, k, T) for k in 1:n+1]
                @test all(<(0), diff(τ))
            end
        end
        @testset "endpoints agree with the grid" begin
            for T in (Float32, Float64)
                @test noise_end(timer, T) == grid_time(timer, 1, T)
                @test data_end(timer, T) == grid_time(timer, n + 1, T)
            end
        end
    end
    return nothing
end

"""
    test_prediction_interface(type, model; t_range = (0.0, 1.0), rtol = 1e-8)

Conformance test for a custom [`AbstractPrediction`](@ref jdl.AbstractPrediction) (D55)
under `model`, at interior points of `t_range`: round trips through
``(\\hat x_0, \\hat\\varepsilon)`` in both directions with ``x_t = \\alpha_t \\hat x_0 +
\\sigma_t \\hat\\varepsilon``; both paths in both precisions; first-order gradients of
`to_x0_noise` and `from_x0_noise`. Requires `using Reactant, Enzyme`.
"""
function test_prediction_interface(type, model; t_range = (0.0, 1.0), rtol = 1e-8)
    ts = interior_points(Float64.(t_range))
    x0, noise, q = [0.3, -1.2, 0.8], [-0.5, 0.9, 0.1], [0.7, -0.2, 1.5]
    state(t) = signal_level(model, t) .* x0 .+ noise_level(model, t) .* noise
    @testset "prediction interface: $(nameof(typeof(type))), $(nameof(typeof(model)))" begin
        @testset "round trips through (x̂₀, ε̂)" begin
            for t in ts
                x = state(t)
                y0, ε = to_x0_noise(type, from_x0_noise(type, x0, noise, model, x, t), model, x, t)
                @test y0 ≈ x0 rtol = rtol
                @test ε ≈ noise rtol = rtol
                y0, ε = to_x0_noise(type, q, model, x, t)
                @test from_x0_noise(type, y0, ε, model, x, t) ≈ q rtol = rtol
            end
        end
        @testset "both paths, both precisions" begin
            t = ts[3]
            x = state(t)
            for_each_precision() do T
                check_paths((a, b, x, t) -> from_x0_noise(type, a, b, model, x, t),
                            T.(x0), T.(noise), T.(x), T(t); T)
                check_paths((q, x, t) -> to_x0_noise(type, q, model, x, t), T.(q), T.(x), T(t); T)
            end
        end
        @testset "first-order gradients" begin
            t = ts[3]
            x = state(t)
            n = length(x0)
            # All inputs active together, as in sampling and training. (Holding some inputs
            # constant while others are active makes Enzyme reject results that mix constant
            # and active memory, a pattern that does not occur in real use.)
            check_gradient(z -> sum(from_x0_noise(type, z[1:n], z[n+1:2n], model, z[2n+1:3n], t)),
                        vcat(x0, noise, x))
            check_gradient(z -> sum(sum, to_x0_noise(type, z[1:n], model, z[n+1:2n], t)),
                        vcat(q, x))
        end
    end
    return nothing
end

# Run f(); on an exception, log it and return nothing, so a conformance check reports a
# failure (not an error) for a broken component.
function attempt(f::F, what::String) where {F}
    try
        return f()
    catch e
        @error "$what failed" exception = (e, catch_backtrace())
        return nothing
    end
end

# True if `f` has a method for `S` other than the AbstractNoiseSource fallback (D68).
has_own_method(f, ::Type{S}) where {S} =
    which(f, Tuple{S}) !== which(f, Tuple{AbstractNoiseSource})

"""
    test_noise_source_interface(make_source; make_reactant_source = make_source)

Conformance test for a custom [`AbstractNoiseSource`](@ref jdl.AbstractNoiseSource) (D68).
`make_source(T)` returns a fresh noise source for number type `T` that can supply at least
64 values; `make_reactant_source(T)` does the same for the Reactant path where the two
differ (e.g. an `RNGNoise` holding a `ReactantRNG`, D16).

Checks, in both precisions: draws of the requested number type and shape from both
built-in distributions, on both paths; several draws per step with the source carried
through [`run_steps`](@ref jdl.run_steps), on both paths; own methods of `copy_state` and
`trace_state`; first-order AD on the plain path through a computation using a draw (D42).
Values are not compared between paths, since generators differ there (D16). Requires
`using Reactant, Enzyme`.
"""
function test_noise_source_interface(make_source::F; make_reactant_source::G = make_source) where {F, G}
    S = typeof(make_source(Float64))
    gradient = require_extension(:jdlEnzymeExt, "Enzyme").enzyme_gradient
    @testset "noise source interface: $(nameof(S))" begin
        @testset "draws: number type and shape, both paths" begin
            for_each_precision() do T
                for d in (GaussianDraw(), UniformDraw()), dims in ((5,), (2, 3))
                    f = src -> draw(src, d, T, dims)[1]
                    plain = attempt(() -> f(make_source(T)), "plain draw")
                    @test plain isa AbstractArray && number_type(plain) == T && size(plain) == dims
                    compiled = attempt(() -> run_on_reactant(f, make_reactant_source(T)), "compiled draw")
                    @test compiled isa AbstractArray && eltype(compiled) == T && size(compiled) == dims
                end
            end
        end
        @testset "several draws per step, carried through run_steps" begin
            for_each_precision() do T
                step = (st, k) -> begin
                    a, noise = draw(st.noise, GaussianDraw(), T, (2,))
                    b, noise = draw(noise, UniformDraw(), T, (3,))
                    (x = st.x .+ sum(a) .+ sum(b), noise = noise)
                end
                run = st -> run_steps(step, st, 3).x
                plain = attempt(() -> run((x = zeros(T, 1), noise = make_source(T))), "plain run_steps")
                @test plain isa AbstractArray && eltype(plain) == T
                compiled = attempt(() -> run_on_reactant(run, (x = zeros(T, 1), noise = make_reactant_source(T))),
                                   "compiled run_steps")
                @test compiled isa AbstractArray && eltype(compiled) == T
            end
        end
        @testset "own copy_state and trace_state methods (D68)" begin
            @test has_own_method(copy_state, S)
            @test has_own_method(trace_state, S)
        end
        @testset "first-order AD on the plain path (D42)" begin
            f = θ -> sum(θ .* draw(make_source(Float64), GaussianDraw(), Float64, (3,))[1])
            θ = [0.5, -1.0, 2.0]
            g = attempt(() -> gradient(f, θ), "Enzyme gradient")
            @test g isa AbstractArray && isapprox(g, finite_difference_gradient(f, θ); rtol = 1e-6)
        end
    end
    return nothing
end

# Noise source that returns zeros and counts the values requested (D68, D69). The number
# of values a run draws does not depend on the values drawn (D2, D2b, D62, D66).
struct CountingNoise <: jdl.AbstractNoiseSource
    count::Int
end
jdl.draw(noise::CountingNoise, ::AbstractDrawDistribution, ::Type{T},
         dims::Dims) where {T<:AbstractFloat} = (zeros(T, dims), CountingNoise(noise.count + prod(dims)))
jdl.copy_state(noise::CountingNoise) = noise
jdl.trace_state(noise::CountingNoise) = noise

"""
    count_draws(f, state::IntegratorState, n, invariants...)

Number of noise values a run of `n` steps of `f` from `state` draws, for sizing a
`RecordedNoise` exactly (D68, D69).

Runs [`run_steps`](@ref jdl.run_steps)`(f, state′, n, invariants...)` once on the plain path,
where `state′` is `state` with its noise source replaced by one that returns zeros and
counts the requested values. The count does not depend on the values drawn, because loops
have a fixed number of steps, steps have no data-dependent branches, and integrators draw
a fixed amount per step (D2, D2b, D62, D66). `f` must return an `IntegratorState` and
accept any noise source.
"""
function count_draws(f::F, state::IntegratorState, n::Integer,
                     invariants::Vararg{Any, N}) where {F, N}
    counting = IntegratorState(state.position, state.step, CountingNoise(0))
    return run_steps(f, counting, n, invariants...).noise.count
end

"""
    recorded_noise_for(f, state::IntegratorState, n, invariants...; rng)

A `RecordedNoise` of exactly the length a run of `n` steps of `f` from `state` draws
([`count_draws`](@ref)), filled with standard normal values from `rng` in the number type
of `state.position` (D68, D69).

All values are drawn from the standard normal distribution, including those that the run
will read as uniform draws; build the recording by hand if a test needs uniform values
there. `rng` is required (D16).
"""
function recorded_noise_for(f::F, state::IntegratorState, n::Integer,
                            invariants::Vararg{Any, N}; rng::AbstractRNG) where {F, N}
    T = number_type(state.position)
    return RecordedNoise(randn(rng, T, count_draws(f, state, n, invariants...)))
end

"""
    recorded_noise_for(denoiser, c, θ; n_particles, rng)

A `RecordedNoise` of exactly the length a call of [`generate`](@ref jdl.generate)`(denoiser,
c, θ; n_particles)` draws, including the initial draw (D72), filled with standard normal
values from `rng` in the denoiser's number type (D68, D76).

Counting runs `generate` once on the plain path with a noise source that returns zeros and
counts, so the network is evaluated for every step. The count does not depend on the values
drawn (D2, D2b, D62, D66). `rng` is required (D16).
"""
function recorded_noise_for(denoiser::AbstractDenoiser, c, θ; n_particles::Integer, rng::AbstractRNG)
    counted = generate(denoiser, c, θ; n_particles, noise = CountingNoise(0))
    T = number_type(base_denoiser(denoiser))
    return RecordedNoise(randn(rng, T, counted.state.integrator_state.noise.count))
end

# Network returning the exact score of Gaussian data N(μ, s² I) under `model`, in the number
# type of x (used by the integrator conformance test).
function gaussian_score_network(model; μ = 0.5, s = 0.8)
    return function (x, t, c, θ)
        T = number_type(x)
        α, σ = levels(model, reshape(t, ntuple(_ -> 1, ndims(x) - 1)..., length(t)))
        return @. -(x - α * T(μ)) / (α^2 * T(s)^2 + σ^2)
    end
end

"""
    test_integrator_interface(integrator; model, timer)

Conformance test for a custom [`AbstractIntegrator`](@ref jdl.AbstractIntegrator) (D69).
Runs `integrator` with an exact-score network for Gaussian data under `model` (default
`SDE(LinearSchedule(b_min = 0.1, b_max = 20.0))`) and `timer` (default
`VpTimer(n_steps = 4, eps = 1e-3, tf = 1.0)`); pass a model and a timer whose safe range
suits the integrator.

Checks, in both precisions: a step returns an `IntegratorState` of the position's number
type and shape, with the counter incremented by one, and leaves its input unchanged (D5f,
D17, D69); the same number of noise values is drawn in every step, every value of an
exactly sized recording is used once, the global generator is never touched, and runs are
deterministic given the noise source (D16, D68); both paths agree at the first and the last
step, with a traced step counter and recorded noise (P1, D68); through
[`run_steps`](@ref jdl.run_steps), the counter equals `run_steps`' `k` in every step and
ends at ``n + 1`` (D69). In Float64 on the plain path: first-order gradients of a scalar
function of a trajectory with respect to the network parameters and the initial position,
against finite differences (D42, D70). Requires `using Reactant, Enzyme`.
"""
function test_integrator_interface(integrator::AbstractIntegrator;
        model = SDE(LinearSchedule(b_min = 0.1, b_max = 20.0)),
        timer = VpTimer(n_steps = 4, eps = 1e-3, tf = 1.0))
    gradient = require_extension(:jdlEnzymeExt, "Enzyme").enzyme_gradient
    score = gaussian_score_network(model)
    predictor = Predictor((x, t, c, θ) -> θ .* score(x, t, c, θ), ScorePrediction())
    n = n_steps(timer)
    step = (s, k, θ) -> integrator_step(integrator, model, timer, predictor, s, nothing, θ)
    @testset "integrator interface: $(nameof(typeof(integrator)))" begin
        for_each_precision() do T
            x = T[0.3 -0.7 1.1; 0.2 0.5 -0.4]
            θ = T[1, 1]
            rec = attempt(() -> recorded_noise_for(step, IntegratorState(copy(x), 1, RNGNoise(Xoshiro(0))), n, θ;
                                                   rng = Xoshiro(1)), "sizing the recording")
            @test rec isa RecordedNoise
            rec isa RecordedNoise || return

            st = IntegratorState(copy(x), 1, rec)
            r = attempt(() -> step(st, 1, θ), "plain step")
            @test r isa IntegratorState && number_type(r.position) == T && size(r.position) == size(x)
            @test r isa IntegratorState && r.step == 2
            @test st.position == x && st.step == 1

            # Noise-source use (D16, D68)
            per_step = attempt(() -> [count_draws(step, IntegratorState(copy(x), k, RNGNoise(Xoshiro(0))), 1, θ)
                                      for k in 1:n], "counting draws per step")
            @test per_step isa Vector{Int} && allequal(per_step)
            d = length(rec.recording) ÷ n
            run = () -> run_steps(step, IntegratorState(copy(x), 1, rec), n, θ)
            global_before = copy(default_rng())
            first_run = attempt(run, "plain run_steps")
            @test copy(default_rng()) == global_before
            @test first_run isa IntegratorState && first_run.noise isa RecordedNoise &&
                  first_run.noise.cursor == length(rec.recording) + 1
            second_run = attempt(run, "second plain run_steps")
            @test first_run isa IntegratorState && second_run isa IntegratorState &&
                  first_run.position == second_run.position

            for k in (1, n)
                f = (x, k, v) -> step(IntegratorState(x, k, RecordedNoise(v, 1 + (k - 1) * d)), k, θ).position
                ok = attempt(() -> (check_paths(f, x, k, rec.recording; T); true), "both paths at step $k")
                @test ok === true
            end

            seen = Tuple{Int, Int}[]
            g = (s, k, θ) -> (push!(seen, (s.step, k)); step(s, k, θ))
            final = attempt(() -> run_steps(g, IntegratorState(copy(x), 1, rec), n, θ), "plain run_steps (counter)")
            @test final isa IntegratorState && final.step == n + 1
            @test length(seen) == n && all(p -> p[1] == p[2], seen)
        end

        @testset "first-order AD on the plain path (D42, D70)" begin
            x = [0.3 -0.7 1.1; 0.2 0.5 -0.4]
            θ = [1.0, 0.9]
            loss = (x, θ) -> sum(abs2, run_steps(step, IntegratorState(x, 1, RNGNoise(Xoshiro(2))), n, θ).position)
            for (f, a, what) in ((θ′ -> loss(x, θ′), θ, "∇θ"), (x′ -> loss(x′, θ), x, "∇x"))
                g = attempt(() -> gradient(f, a), "Enzyme gradient $what")
                @test g isa AbstractArray && isapprox(g, finite_difference_gradient(f, a); rtol = 1e-6)
            end
        end
    end
    return nothing
end

# Internal: replace / read the noise source of a loop state, at either step layer.
with_noise(s::IntegratorState, noise) = IntegratorState(s.position, s.step, noise)
with_noise(s::DenoiserState, noise) = DenoiserState(with_noise(s.integrator_state, noise), s.method_data)
noise_of(s::IntegratorState) = s.noise
noise_of(s::DenoiserState) = s.integrator_state.noise

"""
    test_denoiser_interface(make_denoiser; model, timer, integrator,
                            make_measurement = (T, n) -> nothing)

Conformance test for a custom [`AbstractDenoiser`](@ref jdl.AbstractDenoiser) (D82). The
test builds a base [`Denoiser`](@ref jdl.Denoiser) in each precision, with an exact-score
network for Gaussian data under `model` (scaled by an array θ), `timer` and `integrator`
(defaults `SDE(LinearSchedule(b_min = 0.1, b_max = 20.0))`,
`VpTimer(n_steps = 4, eps = 1e-3, tf = 1.0)`, `EulerIntegrator()`), and two-dimensional
samples. `make_denoiser(base)` returns the denoiser under test (`identity` for the built-in
`Denoiser`). `make_measurement(T, n_particles)` returns the measurement `y` passed to every
step (default `nothing`, D80).

Checks, in both precisions: `base_denoiser` returns the base it was built on (D81); a step
returns a `DenoiserState` of the base's number type and the position's shape, with the
counter incremented by one, and leaves its input unchanged (D5f, D17, D79); the same number
of noise values is drawn in every step, every value of an exactly sized recording is used
once, the global generator is never touched, and runs are deterministic given the noise
source (D16, D68); both paths agree at the first and the last step, with a traced step
counter and recorded noise (P1); through [`run_steps`](@ref jdl.run_steps), the counter
equals `run_steps`' `k` in every step and ends at ``n + 1`` (D69). In Float64 on the plain
path: first-order gradients of a scalar function of a trajectory with respect to the
network parameters and the initial position, against finite differences (D42, D70).
Requires `using Reactant, Enzyme`.
"""
function test_denoiser_interface(make_denoiser::F;
        model = SDE(LinearSchedule(b_min = 0.1, b_max = 20.0)),
        timer = VpTimer(n_steps = 4, eps = 1e-3, tf = 1.0),
        integrator = EulerIntegrator(),
        make_measurement::G = (T, n) -> nothing) where {F, G}
    gradient = require_extension(:jdlEnzymeExt, "Enzyme").enzyme_gradient
    score = gaussian_score_network(model)
    predictor = Predictor((x, t, c, θ) -> θ .* score(x, t, c, θ), ScorePrediction())
    n = n_steps(timer)
    make_base(T) = Denoiser(model, timer, predictor, integrator; sample_shape = (2,), number_type = T)
    make_step(d) = (s, k, θ, y) -> denoiser_step(d, s, nothing, θ, y)
    start(x, k, noise) = DenoiserState(IntegratorState(x, k, noise))
    probe = attempt(() -> make_denoiser(make_base(Float64)), "make_denoiser")
    name = probe === nothing ? "make_denoiser failed" : string(nameof(typeof(probe)))

    @testset "denoiser interface: $name" begin
        for_each_precision() do T
            base = make_base(T)
            d = attempt(() -> make_denoiser(base), "make_denoiser")
            @test d isa AbstractDenoiser
            d isa AbstractDenoiser || return
            @test attempt(() -> base_denoiser(d), "base_denoiser") === base

            x = T[0.3 -0.7 1.1; 0.2 0.5 -0.4]
            θ = T[1, 1]
            y = make_measurement(T, size(x, ndims(x)))
            step = make_step(d)
            count_from(k, steps) =
                noise_of(run_steps(step, start(copy(x), k, CountingNoise(0)), steps, θ, y)).count

            total = attempt(() -> count_from(1, n), "counting draws")
            @test total isa Int
            total isa Int || return
            rec = RecordedNoise(randn(Xoshiro(1), T, total))

            st = start(copy(x), 1, rec)
            r = attempt(() -> step(st, 1, θ, y), "plain step")
            @test r isa DenoiserState && number_type(r.integrator_state.position) == T &&
                  size(r.integrator_state.position) == size(x)
            @test r isa DenoiserState && r.integrator_state.step == 2
            @test st.integrator_state.position == x && st.integrator_state.step == 1

            # Noise-source use (D16, D68)
            per_step = attempt(() -> [count_from(k, 1) for k in 1:n], "counting draws per step")
            @test per_step isa Vector{Int} && allequal(per_step)
            run = () -> run_steps(step, start(copy(x), 1, rec), n, θ, y)
            global_before = copy(default_rng())
            first_run = attempt(run, "plain run_steps")
            @test copy(default_rng()) == global_before
            @test first_run isa DenoiserState && noise_of(first_run) isa RecordedNoise &&
                  noise_of(first_run).cursor == total + 1
            second_run = attempt(run, "second plain run_steps")
            @test first_run isa DenoiserState && second_run isa DenoiserState &&
                  first_run.integrator_state.position == second_run.integrator_state.position

            # Both paths (P1), traced counter, recorded noise
            per = total ÷ n
            for k in (1, n)
                f = (x, k, v) -> step(start(x, k, RecordedNoise(v, 1 + (k - 1) * per)), k, θ, y).integrator_state.position
                ok = attempt(() -> (check_paths(f, x, k, rec.recording; T); true), "both paths at step $k")
                @test ok === true
            end

            # Counter and run_steps' k (D69)
            seen = Tuple{Int, Int}[]
            g = (s, k, θ, y) -> (push!(seen, (s.integrator_state.step, k)); step(s, k, θ, y))
            final = attempt(() -> run_steps(g, start(copy(x), 1, rec), n, θ, y), "plain run_steps (counter)")
            @test final isa DenoiserState && final.integrator_state.step == n + 1
            @test length(seen) == n && all(p -> p[1] == p[2], seen)
        end

        @testset "first-order AD on the plain path (D42, D70)" begin
            d = attempt(() -> make_denoiser(make_base(Float64)), "make_denoiser")
            @test d isa AbstractDenoiser
            d isa AbstractDenoiser || return
            step = make_step(d)
            x = [0.3 -0.7 1.1; 0.2 0.5 -0.4]
            θ = [1.0, 0.9]
            y = make_measurement(Float64, size(x, ndims(x)))
            loss = (x, θ) -> sum(abs2,
                run_steps(step, start(x, 1, RNGNoise(Xoshiro(2))), n, θ, y).integrator_state.position)
            for (f, a, what) in ((θ′ -> loss(x, θ′), θ, "∇θ"), (x′ -> loss(x′, θ), x, "∇x"))
                grad = attempt(() -> gradient(f, a), "Enzyme gradient $what")
                @test grad isa AbstractArray && isapprox(grad, finite_difference_gradient(f, a); rtol = 1e-6)
            end
        end
    end
    return nothing
end

end

