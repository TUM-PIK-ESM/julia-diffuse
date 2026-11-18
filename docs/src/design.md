# Design principles

jdl is built around three principles.

## The library never owns the compile boundary (P1)

Every public function can be traced when called from inside your own compiled
function, and the core never calls `@compile`. A simulation step, a sampler and a
training step can therefore compile into a single XLA program, with no round trips
between host and device per step.

## Network parameters are explicit inputs (P2)

Parameters are always passed as arguments, never captured in closures. This makes
gradients with respect to the parameters possible, lets weights be updated during
a simulation without recompiling, and lets sharding annotations be placed on them.

## Test-first development (P3)

Every component is specified and tested in isolation against analytical references
before it is combined with others. The docstrings state each component's formula
and conventions; the tests check the code against them.