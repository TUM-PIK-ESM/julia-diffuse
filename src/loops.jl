using ReactantCore: @trace, within_compile

"""
    AbstractLoopStrategy

Supertype of loop strategies: how [`run_steps`](@ref) iterates (D2a).

Built-in: [`TracedLoop`](@ref), [`UnrolledLoop`](@ref). The interface for custom
strategies is not fixed yet (milestone 2, item T6).
"""
abstract type AbstractLoopStrategy end

"""
    TracedLoop()

Loop strategy that compiles to a single loop under Reactant.

# Formula
Same iteration as [`run_steps`](@ref).

# Conventions
- When compiling with Reactant: a traced loop (one `stablehlo.while`); the step index `k`
  passed to the step function is traced. Otherwise: a plain Julia `for` loop with an `Int`
  step index (D41), debuggable and differentiable with Enzyme on plain arrays.
- Under Reactant, the loop state must keep its types and shapes on every iteration (D2).
- Default strategy of [`run_steps`](@ref). Experimental until benchmarked (D2a).

# Arguments
None.

# Example
```jldoctest
julia> run_steps((s, k) -> s + k, 0.0, 4; strategy = TracedLoop())
10.0
```
"""
struct TracedLoop <: AbstractLoopStrategy end

"""
    UnrolledLoop()

Loop strategy that unrolls the loop: under Reactant, every step is traced separately.

# Formula
Same iteration as [`run_steps`](@ref).

# Conventions
- Always a plain Julia `for` loop with an `Int` step index, also when compiling, so the
  compiled program contains each step separately (no loop). Compile time and program size
  grow with the number of steps.
- Intended for short loops, e.g. a small inner loop inside a traced outer loop (D2a).
- Experimental until benchmarked (D2a).

# Arguments
None.

# Example
```jldoctest
julia> run_steps((s, k) -> s + k, 0.0, 4; strategy = UnrolledLoop())
10.0
```
"""
struct UnrolledLoop <: AbstractLoopStrategy end

"""
    run_steps(f, state, n, invariants...; strategy = TracedLoop())

Apply the step function `f` `n` times, starting from `state`, and return the final state.

# Formula
```math
s_0 = \\text{state}, \\qquad s_k = f(s_{k-1}, k, \\text{invariants}\\dots), \\quad k = 1, \\dots, n,
```
and the result is ``s_n``.

# Conventions
- Step indices are 1-based: the first call receives `k = 1`, the last `k = n` (D46).
- `invariants` (e.g. θ and `c`) are passed unchanged to every call and never carried as
  loop state (D19, P2).
- `state` is not modified: its arrays and numbers are copied once on entry (D39, D67).
  Generators inside noise sources are not copied (D16).
- Under a compiled [`TracedLoop`](@ref), values of the initial state that are compile-time
  constants (e.g. a plain array captured in a closure) become constants inside the
  compiled program, so the loop can carry them; they are not inputs and are not
  differentiated (D67).
- `f` must be functional (D17). Under a compiled [`TracedLoop`](@ref), `k` is traced and
  the returned state must have the same types and shapes as the input state (D2).
- Number types are whatever `f` produces; `run_steps` does no arithmetic of its own.

# Arguments
- `f`: step function `f(state, k, invariants...) -> state`.
- `state`: initial state: an array, a number, `nothing`, or a (nested) tuple / named tuple
  of these. Other types need a method of `jdl.copy_state` (D39).
- `n`: number of steps, an integer ``\\ge 1``.
- `invariants...`: values passed unchanged to every step.
- `strategy`: an [`AbstractLoopStrategy`](@ref). Default [`TracedLoop`](@ref)`()`.

# Example
```jldoctest
julia> run_steps((x, k, θ) -> θ .* x .+ k, [1.0, 2.0], 3, [0.5, 2.0])
2-element Vector{Float64}:
  4.375
 27.0
```
"""
function run_steps(f::F, state, n::Integer, invariants::Vararg{Any, N};
                   strategy::AbstractLoopStrategy = TracedLoop()) where {F, N}
    n >= 1 || throw(ArgumentError("n must be at least 1, got $n"))
    # D39: copy once on entry, so compiled code cannot overwrite the caller's state.
    return iterate_steps(strategy, f, copy_state(state), Int(n), invariants...)
end

# D41: traced loop only when compiling, plain `for` loop otherwise. Separate functions,
# so Enzyme on the plain path never differentiates @trace's expansion.
function iterate_steps(::TracedLoop, f::F, state, n::Int, invariants::Vararg{Any, N}) where {F, N}
    if within_compile()
        return traced_loop(f, state, n, invariants...)
    else
        return plain_loop(f, state, n, invariants...)
    end
end

function iterate_steps(::UnrolledLoop, f::F, state, n::Int, invariants::Vararg{Any, N}) where {F, N}
    return plain_loop(f, state, n, invariants...)
end

# The two loop bodies must stay identical (D41).
function plain_loop(f::F, state, n::Int, invariants::Vararg{Any, N}) where {F, N}
    for k in 1:n
        state = f(state, k, invariants...)
    end
    return state
end

function traced_loop(f::F, state, n::Int, invariants::Vararg{Any, N}) where {F, N}
    # A traced loop carries its state as traced values; values that are compile-time
    # constants (e.g. a plain array captured in a closure) become constants in the program.
    state = trace_state(state)
    @trace for k in 1:n
        state = f(state, k, invariants...)
    end
    return state
end

# Copy of a loop state for run_steps (D39, D67): arrays copied, numbers and `nothing`
# returned as they are (traced numbers are copied in jdlReactantExt), tuples and named
# tuples element by element. Types holding a generator define a method that leaves the
# generator alone (D16); other types raise an error naming the missing method.
copy_state(x::AbstractArray) = copy(x)
copy_state(x::Number) = x
copy_state(::Nothing) = nothing
copy_state(x::Tuple) = map(copy_state, x)
copy_state(x::NamedTuple) = map(copy_state, x)
copy_state(x) = throw(ArgumentError(
    "run_steps cannot copy a loop state of type $(typeof(x)) (D39). " *
    "Define a method `jdl.copy_state(::$(nameof(typeof(x))))`."))


# Initial state of a compiled traced loop (D67): compile-time constants (plain arrays and
# numbers) become constants inside the program, so the loop can carry them. Traced values
# and other types are returned as they are; tuples and named tuples element by element.
# Identity without Reactant; jdlReactantExt adds the methods.
trace_state(x) = x
trace_state(x::Tuple) = map(trace_state, x)
trace_state(x::NamedTuple) = map(trace_state, x)