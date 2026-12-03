module jdlEnzymeExt

using jdl
using Enzyme

enzyme_gradient(f::F, x) where {F} = Enzyme.gradient(Reverse, Const(f), x)[1]
# D70: noise sources are never differentiated; for AD, draws are constants. Declared on the
# abstract type, so custom noise sources are covered too (D23).
Enzyme.EnzymeRules.inactive_type(::Type{<:jdl.AbstractNoiseSource}) = true
end